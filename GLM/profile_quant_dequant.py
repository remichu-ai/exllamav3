#!/usr/bin/env python
"""Profile EXL3 quant/dequant + GEMM kernels during decode on the GLM-5.2 mini model.

Goal: identify where decode time actually goes inside the quantized-matmul path:
  - the fused exl3_gemm kernel (decode, rows <= 144) that does inline trellis dequant
    + FP16 mma.m16n8k16 tensor-core math,
  - the reconstruct + hgemm fallback (prefill / large batch),
  - exl3_mgemm (MoE batched expert GEMM),
  - attention / MLA latent einsums,
  - everything else.

Runs on a single GPU to keep the profile clean (no NCCL / TP cross-device noise).
Mini model = 4 layers, 3.0 bpw, mcg codebook — small enough to fit one Blackwell.

Outputs:
  1. torch.profiler op table (top CUDA ops by self device time)
  2. per-op aggregate for the exl3_* family specifically
  3. region timings (ms/tok) from the shared _region_profiler
  4. a JSON trace export for chrome://tracing / perfetto inspection
"""
from __future__ import annotations
import argparse
import os
import time

os.environ.setdefault("GLM_PROFILE_REGIONS", "1")
# Decode path we want to isolate: dense BF16 latent attention, no sparse, no b12x.
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_B12X_LATENT"] = "0"
os.environ["GLM_MLA_B12X_EXTEND"] = "0"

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


def elapsed_ms(entry) -> float:
    return entry[0].elapsed_time(entry[1])


def summarize_regions(names: list[str], n_tok: int, n_layers: int):
    rows = []
    for name in names:
        entries = _REGION_EVENTS.get(name, [])
        ms = sum(elapsed_ms(e) for e in entries)
        rows.append((name, len(entries), ms))
    total = sum(ms for _, _, ms in rows) or 1.0
    print(f"{'region':<22}{'calls':>8}{'self_ms':>12}{'per_tok_ms':>13}{'per_layer_us':>15}{'share':>9}")
    for name, calls, ms in rows:
        print(
            f"{name:<22}{calls:>8}{ms:>12.3f}{ms / n_tok:>13.4f}"
            f"{ms / n_tok / max(1, n_layers) * 1000:>15.1f}{ms / total * 100:>8.1f}%"
        )
    print(
        f"{'TOTAL':<22}{sum(c for _, c, _ in rows):>8}{total:>12.3f}{total / n_tok:>13.4f}"
        f"{total / n_tok / max(1, n_layers) * 1000:>15.1f}{100.0:>8.1f}%"
    )


def aggregate_exl3_ops(key_averages) -> dict:
    """Bucket the CUDA ops into meaningful families for the quant/dequant question."""
    buckets = {
        "exl3_gemm (decode fused dequant+GEMM)": 0.0,
        "exl3_mgemm (MoE batched expert GEMM)": 0.0,
        "reconstruct (trellis->FP16 weight materialize)": 0.0,
        "hgemm (FP16 matmul on reconstructed W)": 0.0,
        "had_r_128 / hadamard (inline input rotate)": 0.0,
        "attention / sdpa / softmax": 0.0,
        "einsum (MLA q_abs / v_dec)": 0.0,
        "elementwise / act / silu / norm": 0.0,
        "other": 0.0,
    }
    counts = {k: 0 for k in buckets}
    for e in key_averages:
        key = e.key
        t = e.self_device_time_total  # microseconds
        n = e.count
        if "exl3_gemm" in key and "mgemm" not in key:
            b = "exl3_gemm (decode fused dequant+GEMM)"
        elif "exl3_mgemm" in key or "exl3_moe" in key:
            b = "exl3_mgemm (MoE batched expert GEMM)"
        elif "reconstruct" in key:
            b = "reconstruct (trellis->FP16 weight materialize)"
        elif "hgemm" in key:
            b = "hgemm (FP16 matmul on reconstructed W)"
        elif "had_" in key or "hadamard" in key:
            b = "had_r_128 / hadamard (inline input rotate)"
        elif any(s in key for s in ("_sdpa", "sdpa", "flash", "efficient_attention", "_softmax", "softmax")):
            b = "attention / sdpa / softmax"
        elif "einsum" in key:
            b = "einsum (MLA q_abs / v_dec)"
        elif any(s in key for s in ("silu", "gelu", "act", "rmsnorm", "layernorm", "mul", "add")):
            b = "elementwise / act / silu / norm"
        else:
            b = "other"
        buckets[b] += t
        counts[b] += n
    return buckets, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--prof", type=int, default=32, help="decode tokens to profile")
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--device", type=str, default=None,
                    help="single CUDA ordinal to use (default: free Blackwell)")
    ap.add_argument("--trace_out", type=str, default="GLM/logs/quant_decode_trace.json",
                    help="chrome trace json path")
    args = ap.parse_args()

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

    t0 = time.time()
    # Single-device load: no placement YAML, autosplit onto the one visible GPU.
    model.load(progressbar=False, autosplit_no_forward=True)
    print(f"[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    print(f"[mla] modules={len(mlas)}; b12x/sparse disabled")
    mlps = [m for m in model if isinstance(m, BlockSparseMLP)]
    print(f"[moe] modules={len(mlps)}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    state = {"decode_count": 0, "started": False}
    first_layer_idx = mlas[0].layer_idx
    orig_forward = MLA.forward
    prof = profile(
        activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
        record_shapes=True,
        with_stack=False,
    )

    def patched_forward(self, x, params, out_dtype=None):
        bsz, seqlen, _ = x.shape
        if seqlen == 1 and self.layer_idx == first_layer_idx:
            state["decode_count"] += 1
            if state["decode_count"] == args.warm + 1 and not state["started"]:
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
    while gen.num_remaining_jobs():
        if state["started"] and wall_start is None:
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming":
                last_result = r
    if state["started"]:
        torch.cuda.synchronize()
        wall_end = time.perf_counter()
        _rp._REGION_RECORDING = False
        prof.stop()
    MLA.forward = orig_forward

    n_prof = max(1, state["decode_count"] - args.warm)
    wall = (wall_end - wall_start) if wall_start and wall_end else float("nan")
    decode_tps = n_prof / wall if wall == wall else float("nan")
    ttft = last_result.get("time_prefill")
    ttft_ms = ttft * 1000.0 if ttft is not None else float("nan")
    prefill_tps = args.ctx / ttft if ttft and ttft > 0 else float("nan")
    print(f"\n[done] decoded={state['decode_count']} profiled={n_prof} "
          f"wall={wall:.4f}s tok/s={decode_tps:.2f}")
    print(f"[prefill] ttft_ms={ttft_ms:.1f} prefill_tok/s={prefill_tps:.2f}")

    ka = prof.key_averages()

    print("\n" + "=" * 78)
    print("CUDA op families (self device time, microseconds) — the quant/dequant question")
    print("=" * 78)
    buckets, counts = aggregate_exl3_ops(ka)
    total_us = sum(buckets.values()) or 1.0
    print(f"{'family':<54}{'count':>10}{'us_total':>14}{'us/tok':>12}{'share':>9}")
    for fam, us in sorted(buckets.items(), key=lambda kv: -kv[1]):
        print(f"{fam:<54}{counts[fam]:>10}{us:>14.0f}{us / n_prof:>12.1f}{us / total_us * 100:>8.1f}%")
    print(f"{'CUDA TOTAL':<54}{sum(counts.values()):>10}{total_us:>14.0f}{total_us / n_prof:>12.1f}{100.0:>8.1f}%")

    print("\n=== Top 25 CUDA ops by self device time ===")
    print(ka.table(sort_by="self_device_time_total", row_limit=25))

    print("\n=== Top 15 CPU ops by self time (launch overhead view) ===")
    print(ka.table(sort_by="self_cpu_time_total", row_limit=15))

    print("\n=== MLA dense latent regions (decode window, ms/tok) ===")
    summarize_regions(["lat_proj", "lat_cache", "pf_attn", "pf_vdec", "pf_oproj"], n_prof, len(mlas))
    print("\n=== MLA lat_proj subregions ===")
    summarize_regions([
        "lat.q_a", "lat.q_a_norm", "lat.q_b", "lat.q_abs", "lat.kv_a", "lat.rope"
    ], n_prof, len(mlas))
    print("\n=== Transformer / MoE regions ===")
    summarize_regions(["tb_forward", "tb_mlp", "tb_moe_route", "tb_moe_experts", "tb_moe_shared"], n_prof, len(mlas))

    if args.trace_out:
        os.makedirs(os.path.dirname(args.trace_out), exist_ok=True)
        prof.export_chrome_trace(args.trace_out)
        print(f"\n[trace] wrote {args.trace_out} (load in chrome://tracing or perfetto)")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
