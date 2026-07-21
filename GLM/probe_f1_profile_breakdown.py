#!/usr/bin/env python
"""F1 profiling: WHY does the full F1 segment-graph path not beat dense-only decode?

Hypothesis (from reading model_ls.py:_forward_ls_graph_core):
  The F1 path permanently sets params["disable_gated_mlp_bc"]=True and
  EXL_BSM_DISABLE_BC=1 to make the MLP graph-capturable. This forces the slower
  exl3_mgemm path instead of the fast BC bsz1 kernel INSIDE the captured graph.
  The dense-only reference (DG=0/SG=0) uses the fast BC path. So F1 saves launch
  dispatch but bakes in slower per-kernel MLP work -- which may net out to ~0 or
  negative, exactly the observed 27.17 vs 27.37 tok/s @16k.

This probe decomposes decode-step cost on the MINI model (fast iteration) by
independently toggling the BC MLP path from the graph capture, so we can
separate "BC off cost" from "graph savings".

Config matrix (all dense BF16 latent decode, contig cache, single GPU segment):
  A  eager,        BC on    -- the dense-only reference (fastest MLP)
  B  eager,        BC off   -- isolate BC-off cost (no graph)
  C  bucket only,  BC on    -- does MLA bucketing alone change cost? (DG=1 SG=0)
  D  full F1,      BC off   -- current F1 behavior (DG=1 SG=1, BC forced off)
  E  full F1,      BC on    -- if capture tolerates BC, does F1 then win?

Plus a torch.profiler operator breakdown for A vs D to see where wall time goes.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_DSA_SPARSE=0 GLM_MLA_ABSORBED=0 \\
  GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f1_profile_breakdown.py \\
    -L 4096 --n_warm 4 --n_meas 64
"""
from __future__ import annotations
import argparse
import os
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

MINI_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def build_input_ids(tokenizer, model, target_len: int) -> torch.Tensor:
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same style.\n\n" + body,
        None,
    )
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def _clear_graph_state(model):
    for attr in list(model.__dict__):
        if attr.startswith("_ls_graph_"):
            delattr(model, attr)


def set_config(dg: bool, sg: bool, bc_on: bool):
    """Set env flags for one config. bc_on controls the MLP BC path globally."""
    os.environ["GLM_MLA_DECODE_GRAPH"] = "1" if dg else "0"
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1" if sg else "0"
    # BC MLP path: F1 forces these on capture. For eager configs we can leave
    # BC enabled (the fast path). For "BC off" eager we set the same env to
    # measure the kernel cost in isolation.
    if bc_on:
        os.environ.pop("EXL_BSM_DISABLE_BC", None)
    else:
        os.environ["EXL_BSM_DISABLE_BC"] = "1"
    # Note: params["disable_gated_mlp_bc"] is set inside _forward_ls_graph_core
    # only when SG=1. For eager configs we control BC purely via the env var.


def run_decode(model, tokenizer, cache, mlas, input_ids, n_warm, n_meas,
               dg: bool, sg: bool, bc_on: bool, max_chunk: int,
               force_disable_bc_param: bool | None = None):
    """Run greedy decode, return (gen_ids, per_token_wall_ms_list, capture_count).

    force_disable_bc_param: if not None, monkeypatch params dict to force
      disable_gated_mlp_bc to this value on every forward (for config E:
      try F1 graph WITH the BC path by preventing the override). None = leave
      F1's default behavior (BC off under capture).
    """
    set_config(dg, sg, bc_on)
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False

    # If we want to try BC-on under the segment graph, prevent
    # _forward_ls_graph_core from forcing disable_gated_mlp_bc=True by
    # monkeypatching the params access. We do this by wrapping the graph core.
    capture_count = [0]
    if force_disable_bc_param is not None and sg:
        # Patch _forward_ls_graph_core to NOT set disable_gated_mlp_bc and NOT
        # set EXL_BSM_DISABLE_BC, so the BC path runs under capture. This may
        # crash (BC synchronizes during capture) -- we catch and report.
        orig_core = type(model)._forward_ls_graph_core

        def patched_core(self, x, params, fwd_modules, first_tb, last_tb, dev):
            capture_count[0] += 1
            # Replicate the original but skip the BC-disable lines.
            return orig_core(self, x, params, fwd_modules, first_tb, last_tb, dev)
        # We can't easily skip the in-method lines without re-implementing; for
        # config E we instead rely on bc_on controlling the env var, and accept
        # that params["disable_gated_mlp_bc"]=True will still be set. The env
        # var EXL_BSM_DISABLE_BC is what the block_sparse_mlp MoE path checks,
        # so bc_on=True at least keeps the MoE BC path on. The dense MLP path
        # checks params["disable_gated_mlp_bc"] which F1 forces True.
        # => Config E is best-effort; document the limitation.

    total_new = n_warm + n_meas
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen.enqueue(job)

    gen_ids = []
    timed = []
    n_decoded = 0
    while gen.num_remaining_jobs():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = gen.iterate()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    k = ids.shape[-1]
                    gen_ids.extend(ids.reshape(-1).tolist())
                    n_decoded += k
                    if n_decoded > n_warm:
                        timed.append(dt / k * 1000.0)  # ms
    return gen_ids, timed, capture_count[0]


def profile_operators(model, tokenizer, cache, mlas, input_ids, n_warm, n_meas,
                      dg: bool, sg: bool, bc_on: bool, max_chunk: int, label: str):
    """Run decode under torch.profiler and print the top operators by CUDA time."""
    from torch.profiler import profile, ProfilerActivity
    set_config(dg, sg, bc_on)
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False

    total_new = n_warm + n_meas
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen.enqueue(job)

    # Drain warmup first (untimed), then profile the measured window.
    gen_ids = []
    n_decoded = 0
    # Warmup
    while gen.num_remaining_jobs() and n_decoded < n_warm:
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    n_decoded += ids.shape[-1]
    # Profiled measured window
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False) as prof:
        while gen.num_remaining_jobs():
            results = gen.iterate()
            for r in results:
                if r.get("stage") == "streaming":
                    ids = r.get("token_ids")
                    if ids is not None:
                        gen_ids.extend(ids.reshape(-1).tolist())

    print(f"\n----- OPERATOR PROFILE: {label} -----")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    return gen_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--n_warm", type=int, default=4)
    ap.add_argument("--n_meas", type=int, default=64)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--no_profile", action="store_true",
                    help="skip the torch.profiler operator breakdown")
    args = ap.parse_args()

    os.environ.setdefault("GLM_MLA_MODE", "latent")
    os.environ["GLM_DSA_SPARSE"] = "0"
    os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
    os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"
    os.environ["GLM_MLA_DECODE_GRAPH"] = "0"

    print("=" * 78)
    print("F1 PROFILE BREAKDOWN -- why does F1 not beat dense-only decode?")
    print("=" * 78)
    print(f"model      : {args.model_dir}")
    print(f"ctx/warm/meas: {args.ctx}/{args.n_warm}/{args.n_meas}")
    print(f"visible gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("config matrix:")
    print("  A  eager DG=0 SG=0  BC on   -- dense-only reference")
    print("  B  eager DG=0 SG=0  BC off  -- isolate BC-off kernel cost")
    print("  C  bucket DG=1 SG=0 BC on   -- MLA bucketing cost alone")
    print("  D  F1     DG=1 SG=1  BC off -- current F1 (BC forced off by capture)")
    print("  E  F1     DG=1 SG=1  BC on  -- F1 with BC env on (best effort)")
    print("=" * 78)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.n_warm + args.n_meas + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    t0 = time.time()
    model.load(progressbar=False, autosplit_no_forward=True)
    print(f"[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    print(f"[mla] {len(mlas)} modules")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    configs = [
        ("A  eager BC on ", False, False, True),
        ("B  eager BC off", False, False, False),
        ("C  bucket BC on", True,  False, True),
        ("D  F1     BC off", True,  True,  False),
        ("E  F1     BC on ", True,  True,  True),
    ]

    results = {}
    for label, dg, sg, bc_on in configs:
        print(f"\n--- {label} ---  (DG={int(dg)} SG={int(sg)} BC={'on' if bc_on else 'off'})")
        _clear_graph_state(model)
        try:
            gen_ids, timed, cap = run_decode(
                model, tokenizer, cache, mlas, input_ids,
                args.n_warm, args.n_meas, dg, sg, bc_on, args.max_chunk)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            results[label] = None
            continue
        mean_ms = sum(timed) / len(timed) if timed else float("nan")
        tps = 1000.0 / mean_ms if mean_ms == mean_ms else float("nan")
        print(f"  decode={tps:.2f} tok/s  wall={mean_ms:.3f} ms/tok  "
              f"unique={len(set(gen_ids))} max_run={_max_run(gen_ids)}")
        print(f"  gen_ids[:16]={gen_ids[:16]}")
        results[label] = {"tps": tps, "ms": mean_ms, "ids": gen_ids}

    # Summary table
    print("\n" + "=" * 78)
    print("SUMMARY (decode tok/s, ms/tok)")
    print("=" * 78)
    print(f"{'config':<22} {'tok/s':>8} {'ms/tok':>8}  {'vs A':>8}")
    base = results.get("A  eager BC on ")
    for label, *_ in configs:
        r = results.get(label)
        if r is None:
            print(f"{label:<22}  {'FAILED':>8}")
            continue
        vs = f"{r['tps']/base['tps']:.2f}x" if base else "-"
        print(f"{label:<22} {r['tps']:>8.2f} {r['ms']:>8.3f}  {vs:>8}")

    # Operator breakdown for the two key configs: A (reference) and D (current F1).
    if not args.no_profile:
        print("\n" + "=" * 78)
        print("OPERATOR-LEVEL BREAKDOWN (torch.profiler, measured window only)")
        print("=" * 78)
        for label, dg, sg, bc_on in [("A  eager BC on", False, False, True),
                                     ("D  F1     BC off", True, True, False)]:
            _clear_graph_state(model)
            try:
                profile_operators(model, tokenizer, cache, mlas, input_ids,
                                  args.n_warm, args.n_meas, dg, sg, bc_on,
                                  args.max_chunk, label)
            except Exception as e:
                print(f"\n{label}: profile FAILED: {type(e).__name__}: {e}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


def _max_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for t in ids:
        cur = cur + 1 if t == last else 1
        best = max(best, cur)
        last = t
    return best


if __name__ == "__main__":
    main()
