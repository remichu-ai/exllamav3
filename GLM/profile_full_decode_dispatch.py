#!/usr/bin/env python
"""Profile the FULL GLM-5.2 model's decode dispatch share on the 5-GPU config.

This is Step 1 of HANDOVER_decode_graph_sizing.md: de-risk the per-segment CUDA
graph estimate by measuring the REAL full-model CPU-dispatch vs GPU-device split.

The mini-model profile (profile_quant_dequant.py, 4 layers, 1 GPU) found decode
is ~69% CPU dispatch / ~31% GPU device time. The full model has 78 layers across
4-5 pipeline segments with inter-segment CPU copies. Those copies are dispatch
overhead too but are NOT removable by a per-segment graph (they sit between
graphs). So the full-model numbers tell us the actual win ceiling.

IMPORTANT: does NOT set GLM_PROFILE_REGIONS (the cuda.Event pairs there are an
artifact of region profiling and absent from the real benchmark). Only
torch.profiler is used, which captures ops without extra event overhead.

Reports per token:
  - wall ms/tok (clean timing, from gen.iterate wall clock)
  - total Self CUDA us/tok (sum of GPU kernel device time across all GPUs)
  - total Self CPU us/tok (sum of CPU dispatch time)
  - dispatch share = 1 - (cuda_total / wall)  [GPU idle fraction]
  - top CPU ops by self CPU time (the dispatch contributors)

Two modes:
  default (dense): GLM_DSA_SPARSE=0, b12x OFF, fp16 einsum + contig cache ON
                   (the 29.74 tok/s target path).
  --sparse       : GLM_DSA_SPARSE=1, b12x latent ON, indexer graphs ON
                   (the sparse b12x decode path; ~13.91 tok/s).

Usage (sparse):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
  GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_full_decode_dispatch.py \
    -L 8192 --warm 6 --prof 24 --max_chunk 512 --sparse \
    --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
"""
from __future__ import annotations
import argparse
import os
import time

import torch
from torch.profiler import ProfilerActivity, profile

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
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
        "Read the following passage carefully, then continue it in the same "
        "style.\n\n" + body, None)
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def _sm120(dev: torch.device) -> bool:
    if dev is None or dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--warm", type=int, default=4, help="untimed warmup decode tokens")
    ap.add_argument("--prof", type=int, default=32, help="decode tokens to profile")
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--trace_out", type=str,
                    default=None,
                    help="Chrome trace output path. Default: "
                         "GLM/logs/full_decode_dispatch_trace_dense.json or "
                         "..._sparse.json depending on --sparse.")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--sparse", action="store_true",
                    help="Profile the SPARSE b12x decode path (GLM_DSA_SPARSE=1, "
                         "b12x latent ON). Default OFF = dense BF16 latent path "
                         "(the 29.74 tok/s target).")
    ap.add_argument("--single_seq_contig_latent_cache", action="store_true",
                    help="Enable GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 (dense path only).")
    args = ap.parse_args()

    if args.single_seq_contig_latent_cache:
        os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"
    if args.trace_out is None:
        args.trace_out = ("GLM/logs/full_decode_dispatch_trace_"
                          f"{'sparse' if args.sparse else 'dense'}.json")

    # Decode path config. Default = dense BF16 latent (the 29.74 tok/s target).
    # --sparse keeps GLM_DSA_SPARSE=1 + b12x latent ON (the 13.91 tok/s path).
    os.environ.setdefault("GLM_MLA_MODE", "latent")
    os.environ.setdefault("GLM_MLA_B12X_LATENT", "1")
    os.environ.setdefault("GLM_MLA_ABSORBED", "0")
    if args.sparse:
        os.environ["GLM_DSA_SPARSE"] = "1"
        # b12x/indexer graph + fused score kernel (the production sparse env).
        os.environ.setdefault("GLM_B12X_DECODE_GRAPH", "1")
        os.environ.setdefault("GLM_IDX_DECODE_GRAPH", "1")
        os.environ.setdefault("GLM_IDX_SCORE_KERNEL", "1")
        os.environ.setdefault("GLM_IDX_SCORE_GRAPH", "1")
        # fp16 einsum + contig cache are dense-path flags; leave unset for sparse.
    else:
        os.environ["GLM_DSA_SPARSE"] = "0"
        os.environ.setdefault("GLM_MLA_DECODE_EINSUM_FP16", "1")

    print("=" * 78)
    print(f"model      : {args.model_dir}")
    print(f"ctx/warm/prof: {args.ctx}/{args.warm}/{args.prof}")
    print(f"visible gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("=" * 78)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.warm + args.prof + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    # Parse reserve
    if "," in args.reserve:
        reserve_per_device = [float(x) for x in args.reserve.split(",")]
    else:
        reserve_per_device = float(args.reserve)

    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=reserve_per_device,
               segment_topology_yaml=args.placement_yaml,
               tensor_p=args.tensor_p)
    print(f"\n[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}")

    # Set MLA module decode config. --sparse keeps b12x latent ON (SM120 only);
    # default forces dense BF16 latent on every layer.
    mlas = [m for m in model if isinstance(m, MLA)]
    if args.sparse:
        for m in mlas:
            m._b12x_latent_wanted = _sm120(m.device)
            m._b12x_extend_wanted = False
        n_spr = sum(m._b12x_sparse_decode() for m in mlas)
        n_b12 = sum(m._b12x_latent_wanted for m in mlas)
        print(f"[mla] {len(mlas)} modules; SPARSE b12x decode ON: "
              f"b12x_latent_wanted={n_b12} b12x_sparse_decode={n_spr}")
        assert n_spr > 0, ("sparse path not engaged (need GLM_DSA_SPARSE=1 + "
                           "idx6 checkpoint + SM120 device)")
    else:
        for m in mlas:
            m._b12x_latent_wanted = False
            m._b12x_extend_wanted = False
        print(f"[mla] {len(mlas)} modules; b12x/sparse decode OFF (dense BF16 latent path)")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    # --- Clean wall-clock decode measurement (no profiler overhead) ---
    total_new = args.warm + args.prof
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=args.max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen.enqueue(job)
    timed = []
    n_decoded = 0
    eos_result = None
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
                    n_decoded += k
                    if n_decoded > args.warm:
                        timed.append(dt / k)
            if r.get("eos"):
                eos_result = r
    mean_dt = sum(timed) / len(timed) if timed else float("nan")
    clean_decode_tps = 1.0 / mean_dt if mean_dt == mean_dt else float("nan")
    clean_wall_ms = mean_dt * 1000.0 if mean_dt == mean_dt else float("nan")
    ttft = eos_result.get("time_prefill") if eos_result else None
    ttft_ms = ttft * 1000.0 if ttft else float("nan")
    prefill_tps = args.ctx / ttft if (ttft and ttft > 0) else float("nan")
    print(f"\n[clean] decode={clean_decode_tps:.2f} tok/s  wall={clean_wall_ms:.2f} ms/tok")
    print(f"[clean] TTFT={ttft_ms:.0f} ms  prefill={prefill_tps:.1f} tok/s")

    # --- Profiled run: measure Self CPU vs Self CUDA per token ---
    # Re-run with the same config; profiler intercepts every op.
    gen2 = Generator(model=model, cache=cache, tokenizer=tokenizer,
                     max_chunk_size=args.max_chunk)
    job2 = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen2.enqueue(job2)

    state = {"decode_count": 0, "started": False}
    first_layer_idx = mlas[0].layer_idx
    orig_forward = MLA.forward
    prof = profile(
        activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
        record_shapes=False,
        with_stack=False,
    )

    def patched_forward(self, x, params, out_dtype=None):
        bsz, seqlen, _ = x.shape
        if seqlen == 1 and self.layer_idx == first_layer_idx:
            state["decode_count"] += 1
            if state["decode_count"] == args.warm + 1 and not state["started"]:
                prof.start()
                state["started"] = True
            elif state["decode_count"] == args.warm + args.prof + 1 and state["started"]:
                prof.stop()
        return orig_forward(self, x, params, out_dtype)

    MLA.forward = patched_forward
    prof_timed = []
    n_decoded2 = 0
    while gen2.num_remaining_jobs():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = gen2.iterate()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    k = ids.shape[-1]
                    n_decoded2 += k
                    if n_decoded2 > args.warm:
                        prof_timed.append(dt / k)
    if state["started"]:
        prof.stop()
    MLA.forward = orig_forward

    n_prof = args.prof
    ka = prof.key_averages()

    # Sum Self CPU and Self CUDA across ALL ops (the dispatch vs device split).
    total_self_cpu_us = sum(e.self_cpu_time_total for e in ka)
    total_self_cuda_us = sum(e.self_device_time_total for e in ka)
    # Also separate the profiler overhead (aten::empty, etc. are real dispatch cost).

    prof_mean_dt = sum(prof_timed) / len(prof_timed) if prof_timed else float("nan")
    prof_wall_ms = prof_mean_dt * 1000.0 if prof_mean_dt == prof_mean_dt else float("nan")

    print("\n" + "=" * 78)
    print("DISPATCH vs DEVICE (per decode token, full 5-GPU model)")
    print("=" * 78)
    print(f"  profiled tokens      : {n_prof}")
    print(f"  wall (profiler ON)   : {prof_wall_ms:.2f} ms/tok")
    print(f"  wall (profiler OFF)  : {clean_wall_ms:.2f} ms/tok")
    print(f"  Self CUDA total      : {total_self_cuda_us / n_prof / 1000:.2f} ms/tok "
          f"({total_self_cuda_us / n_prof:.0f} us/tok)")
    print(f"  Self CPU total       : {total_self_cpu_us / n_prof / 1000:.2f} ms/tok "
          f"({total_self_cpu_us / n_prof:.0f} us/tok)")
    # GPU idle fraction: how much of the wall the GPU is NOT doing work.
    # Using the clean (profiler-off) wall as the denominator for accuracy.
    cuda_ms = total_self_cuda_us / n_prof / 1000.0
    dispatch_share = 1.0 - (cuda_ms / clean_wall_ms) if clean_wall_ms else float("nan")
    print(f"  dispatch share       : {dispatch_share * 100:.1f}% "
          f"(= 1 - Self_CUDA/wall; GPU idle during dispatch)")
    print(f"  Self CPU / Self CUDA : {total_self_cpu_us / max(1, total_self_cuda_us):.2f}x")

    print("\n" + "=" * 78)
    print("TOP 20 CPU OPS BY SELF CPU TIME (the dispatch contributors)")
    print("=" * 78)
    print(ka.table(sort_by="self_cpu_time_total", row_limit=20))

    print("\n" + "=" * 78)
    print("TOP 10 CUDA OPS BY SELF DEVICE TIME (the GPU work)")
    print("=" * 78)
    print(ka.table(sort_by="self_device_time_total", row_limit=10))

    # Bucket CPU ops into families for the dispatch story.
    print("\n" + "=" * 78)
    print("CPU OP FAMILIES BY SELF CPU TIME (dispatch breakdown)")
    print("=" * 78)
    families: dict[str, list[float]] = {}
    for e in ka:
        key = e.key
        cpu_us = e.self_cpu_time_total
        if cpu_us == 0:
            continue
        if "aten::empty" in key or "aten::resize_" in key:
            fam = "aten::empty/resize (allocator dispatch)"
        elif "cudaLaunchKernel" in key or "cudaLaunch" in key:
            fam = "cudaLaunchKernel (kernel dispatch)"
        elif "cudaMemcpyAsync" in key or "memcpy" in key.lower():
            fam = "cudaMemcpyAsync (copy dispatch)"
        elif "GraphLaunch" in key:
            fam = "cudaGraphLaunch (existing graph replay)"
        elif "cudaStreamWait" in key or "StreamWait" in key:
            fam = "cudaStreamWaitEvent (sync dispatch)"
        elif "aten::copy_" in key:
            fam = "aten::copy_ (tensor copy dispatch)"
        elif "aten::cat" in key:
            fam = "aten::cat (concat dispatch)"
        elif "aten::mm" in key or "aten::matmul" in key or "addmm" in key:
            fam = "aten::mm/matmul (GEMM dispatch)"
        elif "einsum" in key:
            fam = "einsum (MLA projection dispatch)"
        elif "softmax" in key.lower() or "_softmax" in key:
            fam = "softmax dispatch"
        elif "norm" in key.lower() or "rms" in key.lower():
            fam = "norm dispatch"
        elif "to" in key or "ScalarType" in key or "contiguous" in key:
            fam = "cast/contiguous dispatch"
        else:
            fam = "other CPU"
        families.setdefault(fam, [0.0, 0])
        families[fam][0] += cpu_us
        families[fam][1] += e.count
    total_cpu = total_self_cpu_us or 1.0
    print(f"{'family':<52}{'count':>10}{'us/tok':>12}{'share':>9}")
    for fam, (us, cnt) in sorted(families.items(), key=lambda kv: -kv[1][0]):
        print(f"{fam:<52}{cnt:>10}{us / n_prof:>12.0f}{us / total_cpu * 100:>8.1f}%")

    if args.trace_out:
        os.makedirs(os.path.dirname(args.trace_out), exist_ok=True)
        prof.export_chrome_trace(args.trace_out)
        print(f"\n[trace] wrote {args.trace_out}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
