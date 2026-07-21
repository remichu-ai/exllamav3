#!/usr/bin/env python
"""Profile GLM-5.2 ExLlamaV3 SPARSE b12x latent decode at a fixed context length.

Sparse counterpart to profile_dense_decode.py. Unlike that script, this one
KEEPS the b12x latent + DSA sparse decode path active (GLM_DSA_SPARSE=1,
GLM_MLA_B12X_LATENT=1) so it profiles the sparse decode regions:
  lat_proj (with nested lat.q_a / lat.q_b / lat.q_abs / lat.kv_a / lat.rope),
  lat_pack, idx_topk (the DSA indexer top-k selection), b12x_kernel
  (run_unified_decode over selected keys), v_decompress, o_proj.

Region timings come from the shared cuda.Event profiler in
exllamav3.modules._region_profiler. Decode-only: prefill + the first `warm`
decodes (incl. the b12x JIT compile) are excluded from the profile window.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("GLM_PROFILE_REGIONS", "1")
# KEEP sparse + b12x ON (do NOT override like profile_dense_decode does).
os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ.setdefault("GLM_MLA_B12X_LATENT", "1")
os.environ.setdefault("GLM_DSA_SPARSE", "1")
os.environ.setdefault("GLM_MLA_ABSORBED", "0")
os.environ.setdefault("GLM_B12X_DECODE_GRAPH", "1")
os.environ.setdefault("GLM_IDX_DECODE_GRAPH", "1")
os.environ.setdefault("GLM_IDX_SCORE_KERNEL", "1")
os.environ.setdefault("GLM_IDX_SCORE_GRAPH", "1")

import torch
from torch.profiler import ProfilerActivity, profile

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules import _region_profiler as _rp
from exllamav3.modules._region_profiler import _REGION_EVENTS
from exllamav3.modules.mla import MLA
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)

# Sparse decode regions (from mla.py forward_cache_latent_b12x).
SPARSE_REGIONS = ["lat_proj", "lat_pack", "idx_topk", "b12x_kernel", "v_decompress", "o_proj"]
LAT_PROJ_SUB = ["lat.q_a", "lat.q_a_norm", "lat.q_b", "lat.q_abs", "lat.kv_a", "lat.kv_norm", "lat.rope"]
IDX_SUB = ["idx.score", "idx.topk", "idx.gather", "idx.build"]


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


def elapsed_ms(entry) -> float:
    return entry[0].elapsed_time(entry[1])


def entry_meta(entry) -> dict:
    return entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else {}


def summarize_regions(names: list[str], n_tok: int, n_layers: int):
    rows = []
    for name in names:
        entries = _REGION_EVENTS.get(name, [])
        ms = sum(elapsed_ms(e) for e in entries)
        rows.append((name, len(entries), ms))
    total = sum(ms for _, _, ms in rows) or 1.0
    print(f"{'region':<16}{'calls':>8}{'self_ms':>12}{'per_tok_ms':>13}{'per_layer_us':>15}{'share':>9}")
    for name, calls, ms in rows:
        print(
            f"{name:<16}{calls:>8}{ms:>12.3f}{ms / n_tok:>13.4f}"
            f"{ms / n_tok / max(1, n_layers) * 1000:>15.1f}{ms / total * 100:>8.1f}%"
        )
    print(
        f"{'TOTAL':<16}{sum(c for _, c, _ in rows):>8}{total:>12.3f}{total / n_tok:>13.4f}"
        f"{total / n_tok / max(1, n_layers) * 1000:>15.1f}{100.0:>8.1f}%"
    )


def token_stats(token_ids: list[int]) -> dict[str, int]:
    max_run = 0
    cur_run = 0
    prev = None
    for t in token_ids:
        if t == prev:
            cur_run += 1
        else:
            cur_run = 1
            prev = t
        max_run = max(max_run, cur_run)
    return {"n": len(token_ids), "unique": len(set(token_ids)), "max_run": max_run}


def summarize_tb_forward(n_tok: int):
    entries = _REGION_EVENTS.get("tb_forward", [])
    by_dev: dict[int, list[float]] = {}
    for e in entries:
        meta = entry_meta(e)
        dev = int(meta.get("dev", -1))
        by_dev.setdefault(dev, []).append(elapsed_ms(e))
    if not by_dev:
        return
    print("\n=== tb_forward by CUDA device (decode window) ===")
    print(f"{'dev':<8}{'calls':>8}{'self_ms':>12}{'ms/tok':>12}{'ms/call':>12}")
    for dev, vals in sorted(by_dev.items()):
        ms = sum(vals)
        print(f"cuda:{dev:<3}{len(vals):>8}{ms:>12.3f}{ms / n_tok:>12.4f}{ms / len(vals):>12.4f}")


def summarize_per_device(mlas, mlps, n_prof):
    """Attribute every MLA/MoE leaf region to its runtime device using the module
    list's own .device (R=0 alignment, see profile_dense_decode.py docstring)."""
    torch.cuda.synchronize()
    if not mlas:
        return
    dev_by_layer = [m.device.index if (m.device is not None and m.device.type == "cuda") else -1 for m in mlas]
    n_layers = len(mlas)
    counts = {}
    for d in dev_by_layer:
        counts[d] = counts.get(d, 0) + 1
    print("\n=== Runtime layer->device map (module .device after warmup) ===")
    start = 0
    for k in range(n_layers):
        if k == n_layers - 1 or dev_by_layer[k + 1] != dev_by_layer[k]:
            print(f"  layers [{start:>3},{k + 1:<3}) -> cuda:{dev_by_layer[start]}  ({k + 1 - start} layers)")
            start = k + 1
    print("  counts: " + " ".join(f"cuda:{d}={c}" for d, c in sorted(counts.items())))

    def bucket(region, mods):
        evs = _REGION_EVENTS.get(region, [])
        N = len(mods)
        by = {}
        for i, e in enumerate(evs):
            m = mods[i % N]
            d = m.device.index if (m.device is not None and m.device.type == "cuda") else -1
            by[d] = by.get(d, 0.0) + elapsed_ms(e)
        return by, len(evs)

    # Sparse-decode MLA regions. idx_topk / b12x_kernel / lat_pack only fire on
    # SM120 b12x layers (cuda:0/1/2); the 4090/3090 tail uses the dense fallback
    # (pf_attn / pf_vdec) so those regions are reported too for completeness.
    mla_regions = SPARSE_REGIONS + ["pf_attn", "pf_vdec", "pf_oproj"]
    moe_regions = ["moe.route", "moe.expert_fused_bsz1", "moe.combine", "moe.shared"]
    devs = sorted(set(dev_by_layer) | {-1})
    hdr = f"{'region':<22}" + "".join(f"{('cuda:' + str(d) if d >= 0 else 'other'):>10}" for d in devs) + f"{'count':>8}"

    def print_block(title, regions, mods, tot):
        print("\n" + title)
        print(hdr)
        for r in regions:
            b, cnt = bucket(r, mods)
            if cnt == 0:
                continue
            row = f"{r:<22}" + "".join(f"{b.get(d, 0.0) / n_prof:>10.4f}" for d in devs) + f"{cnt:>8}"
            print(row)
            for d in devs:
                tot[d] = tot.get(d, 0.0) + b.get(d, 0.0)

    mla_tot = {d: 0.0 for d in devs}
    print_block("=== Per-device MLA compute (ms/tok) ===", mla_regions, mlas, mla_tot)
    print(("MLA_TOTAL" + " " * 11)[:22] + "".join(f"{mla_tot[d] / n_prof:>10.4f}" for d in devs))
    moe_tot = {d: 0.0 for d in devs}
    print_block("=== Per-device MoE compute (ms/tok) ===", moe_regions, mlps, moe_tot)
    print(("MoE_TOTAL" + " " * 11)[:22] + "".join(f"{moe_tot[d] / n_prof:>10.4f}" for d in devs))
    print("\n=== Per-device grand total MLA+MoE (ms/tok) ===")
    grand = 0.0
    for d in devs:
        v = (mla_tot[d] + moe_tot[d]) / n_prof
        grand += v
        print(f"  cuda:{d}: {v:.4f} ms/tok  ({counts.get(d, 0)} layers)")
    print(f"  SUM:   {grand:.4f} ms/tok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--warm", type=int, default=6, help="warmup decode tokens (excluded from profile)")
    ap.add_argument("--prof", type=int, default=16, help="profiled decode tokens")
    ap.add_argument("--cache_size", type=int, default=None)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--torch_profiler", action="store_true")
    args = ap.parse_args()

    if "," in args.reserve:
        reserve_per_device = [float(x) for x in args.reserve.split(",")]
    else:
        reserve_per_device = float(args.reserve)

    print("=" * 78)
    print(f"model      : {args.model_dir}")
    print(f"ctx/warm/prof: {args.ctx}/{args.warm}/{args.prof}")
    print(f"env        : GLM_MLA_MODE={os.environ.get('GLM_MLA_MODE')} SPARSE b12x latent, "
          f"DSA_SPARSE={os.environ.get('GLM_DSA_SPARSE')}, b12x_latent={os.environ.get('GLM_MLA_B12X_LATENT')}, "
          f"b12x_decode_graph={os.environ.get('GLM_B12X_DECODE_GRAPH')}, "
          f"idx_score_kernel={os.environ.get('GLM_IDX_SCORE_KERNEL')}, "
          f"idx_decode_graph={os.environ.get('GLM_IDX_DECODE_GRAPH')}")
    print(f"visible gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("=" * 78)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    min_cache_total = ((args.ctx + args.warm + args.prof + PAGE - 1) // PAGE) * PAGE
    cache_total = args.cache_size or min_cache_total
    if cache_total % PAGE:
        ap.error(f"--cache_size must be a multiple of {PAGE}")
    if cache_total < min_cache_total:
        ap.error(
            f"--cache_size {cache_total} is smaller than the required "
            f"capacity {min_cache_total}"
        )
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    t0 = time.time()
    load_kwargs = dict(progressbar=False, autosplit_no_forward=True, reserve_per_device=reserve_per_device)
    if args.placement_yaml:
        load_kwargs["segment_topology_yaml"] = args.placement_yaml
    if args.tensor_p:
        load_kwargs["tensor_p"] = True
    model.load(**load_kwargs)
    print(f"[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    n_spr = sum(m._b12x_sparse_decode() for m in mlas)
    n_b12 = sum(m._b12x_latent_wanted for m in mlas)
    n_ext = sum(m._b12x_extend_wanted for m in mlas)
    print(f"[mla] modules={len(mlas)}; b12x_latent_wanted={n_b12} b12x_sparse_decode={n_spr} b12x_extend_wanted={n_ext}")
    assert n_spr > 0, "sparse path not engaged (need GLM_DSA_SPARSE=1 + idx6 checkpoint)"
    mlps = [m for m in model if isinstance(m, BlockSparseMLP)]
    print(f"[moe] modules={len(mlps)}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    state = {"decode_count": 0, "started": False}
    first_layer_idx = mlas[0].layer_idx
    orig_forward = MLA.forward
    prof = profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=False)

    def patched_forward(self, x, params, out_dtype=None):
        bsz, seqlen, _ = x.shape
        if seqlen == 1 and self.layer_idx == first_layer_idx:
            state["decode_count"] += 1
            if state["decode_count"] == args.warm + 1 and not state["started"]:
                if args.torch_profiler:
                    prof.start()
                _rp._REGION_RECORDING = True
                state["started"] = True
        return orig_forward(self, x, params, out_dtype)

    MLA.forward = patched_forward
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=args.max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=args.warm + args.prof, sampler=GreedySampler())
    gen.enqueue(job)
    wall_start = None
    wall_end = None
    last_result = {}
    generated_ids: list[int] = []
    while gen.num_remaining_jobs():
        if state["started"] and wall_start is None:
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming":
                last_result = r
                ids = r.get("token_ids")
                if ids is not None:
                    generated_ids.extend(int(t) for t in ids.flatten().tolist())
    if state["started"]:
        torch.cuda.synchronize()
        wall_end = time.perf_counter()
        _rp._REGION_RECORDING = False
        if args.torch_profiler:
            prof.stop()
    MLA.forward = orig_forward

    n_prof = max(1, state["decode_count"] - args.warm)
    wall = (wall_end - wall_start) if wall_start and wall_end else float("nan")
    decode_tps = n_prof / wall if wall == wall else float("nan")
    ttft = last_result.get("time_prefill")
    ttft_ms = ttft * 1000.0 if ttft is not None else float("nan")
    prefill_tps = args.ctx / ttft if ttft and ttft > 0 else float("nan")
    stats = token_stats(generated_ids)
    print(f"\n[done] decoded={state['decode_count']} profiled={n_prof} wall_profile={wall:.4f}s tok/s={decode_tps:.2f}")
    print(f"[prefill] ttft_ms={ttft_ms:.1f} prefill_tok/s={prefill_tps:.2f}")
    print(f"[gen] tokens={stats['n']} unique={stats['unique']} max_run={stats['max_run']} ids={generated_ids[:32]}")
    torch.cuda.synchronize()

    print("\n=== MLA sparse b12x decode regions (decode window) ===")
    summarize_regions(SPARSE_REGIONS, n_prof, len(mlas))

    print("\n=== lat_proj subregions (nested inside lat_proj) ===")
    summarize_regions(LAT_PROJ_SUB, n_prof, len(mlas))

    # idx_topk internal sub-regions, if present
    idx_present = [n for n in IDX_SUB if _REGION_EVENTS.get(n)]
    if idx_present:
        print("\n=== idx_topk internal subregions ===")
        summarize_regions(idx_present, n_prof, len(mlas))

    print("\n=== Transformer / MoE regions (decode window) ===")
    summarize_regions(["tb_forward", "tb_mlp", "tb_moe_route", "tb_moe_experts", "tb_moe_shared"], n_prof, len(mlas))

    print("\n=== MoE subregions (nested inside tb_mlp where available) ===")
    summarize_regions([
        "moe.route", "moe.expert_fused_bsz1", "moe.expert_fused_batch",
        "moe.expert_gate_up", "moe.act", "moe.expert_down", "moe.combine", "moe.shared"
    ], n_prof, len(mlas))
    summarize_tb_forward(n_prof)
    summarize_per_device(mlas, mlps, n_prof)

    # Catch-all: every recorded region sorted by total time, so path variants
    # (e.g. the 32k BF16 gather decode: pf_idx/pf_attn/pf_vdec/pf_oproj,
    # lat_cache, idx.* subregions) are visible even if absent from the fixed
    # lists above.
    print("\n=== ALL regions by total ms (decode window) ===")
    all_rows = []
    for name, entries in _REGION_EVENTS.items():
        if not entries:
            continue
        ms = sum(elapsed_ms(e) for e in entries)
        all_rows.append((ms, name, len(entries)))
    all_rows.sort(reverse=True)
    print(f"{'region':<26}{'calls':>8}{'self_ms':>12}{'per_tok_ms':>13}")
    for ms, name, calls in all_rows:
        print(f"{name:<26}{calls:>8}{ms:>12.3f}{ms / n_prof:>13.4f}")

    if args.torch_profiler:
        print("\n=== top 25 CUDA ops by self device time ===")
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=25))
        print("\n=== top 25 CPU ops by self time ===")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
