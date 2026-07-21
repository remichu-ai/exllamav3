#!/usr/bin/env python
"""
GLM-5.2 — Prefill per-region profiler (MLA + non-MLA).

Times the seqlen>1 prefill pass to RANK where all prefill time goes.  Previously
this only profiled MLA regions; this version also captures MLP/MoE work via the
_region calls added in transformer.py (tb_mlp_norm, tb_mlp).

Regions recorded:

  MLA regions (from mla.py):
    lat_proj     = q/kv projection + rope (shared; fires every forward)
    pf_idx       = DSA indexer K-cache build (O(N^2) indexer scoring for sparse prefill)
    pf_attn      = sub-chunk matmul+causal+softmax+attn@V loop (O(N^2), dense-only)
    b12x_kernel  = fused b12x sparse prefill kernel (GLM_MLA_B12X_EXTEND=1)
    pf_vdec      = runtime V-decompress einsum + reshape
    pf_oproj     = o_proj forward

  Non-MLA regions (from transformer.py):
    tb_mlp_norm  = post_attention_layernorm (RMSNorm)
    tb_mlp       = MLP/MoE forward (GatedMLP for dense layers, BlockSparseMLP for MoE)

Recording is gated: cuda.Event regions only accrue while _REGION_RECORDING is
True, which we flip ON only during prefill (seqlen>1) and OFF during decode.

Env: exl_glm (CUDA 13.2 / torch 2.12). Requires SM120 + b12x importable.

Run (minimodel, single RTX PRO 6000 Blackwell):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=<worktree> \\
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \\
  GLM_MLA_B12X_EXTEND=1 \\
  exl_glm/python GLM/profile_prefill.py -L 4096 --max_chunk 512

Run (full model, 5-GPU, exact placement):
  CUDA_VISIBLE_DEVICES=0,3,4,2,1 ... same env ... \\
  exl_glm/python GLM/profile_prefill.py -L 8192,16384,32768 --max_chunk 512 \\
    --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
"""
from __future__ import annotations
import argparse
import os
# Enable exclusive per-region cuda.Event timing BEFORE importing anything that
# reads it (mla.py, _region_profiler.py).
os.environ.setdefault("GLM_PROFILE_REGIONS", "1")
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.modules._region_profiler import _REGION_EVENTS

MINI_IDX6 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256

# All region names from mla.py (MLA) + transformer.py (non-MLA).
MLA_REGIONS = ["lat_proj", "pf_idx", "pf_attn", "b12x_kernel", "pf_vdec", "pf_oproj"]
# Non-MLA regions from transformer.py + block_sparse_mlp.py
MLP_REGIONS = ["tb_mlp_norm", "tb_mlp"]
MOE_SUB_REGIONS = ["tb_moe_route", "tb_moe_experts", "tb_moe_shared"]
PER_LAYER_REGIONS = ["tb_forward"]
ALL_REGIONS = MLA_REGIONS + MLP_REGIONS + MOE_SUB_REGIONS + PER_LAYER_REGIONS


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def _summarize(events, region_names, n_tokens, n_chunks, n_layers):
    """Return {name: ms} for each named region from the cuda.Event pairs."""
    region_ms = {name: 0.0 for name in region_names}
    for name in region_names:
        for entry in events.get(name, []):
            s, e = entry[0], entry[1]
            region_ms[name] += s.elapsed_time(e)
    return region_ms


def _summarize_per_device(events, region_name):
    """Return {device_idx: (ms, count)} for tb_forward events."""
    dev_ms: dict[int, float] = {}
    dev_count: dict[int, int] = {}
    entries = events.get(region_name, [])
    for entry in entries:
        s, e = entry[0], entry[1]
        extra = entry[2] if len(entry) > 2 else {}
        dev = extra.get("dev", -1)
        ms = s.elapsed_time(e)
        dev_ms[dev] = dev_ms.get(dev, 0) + ms
        dev_count[dev] = dev_count.get(dev, 0) + 1
    if entries:
        pass  # entries verified; remove this block to re-enable debug
    return dev_ms, dev_count


def _report_table(title, region_ms, n_chunks, n_layers, n_tokens):
    grand = sum(region_ms.values()) or 1.0
    calls_per_region = n_chunks * n_layers
    print(f"\n--- {title} ---")
    print(f"{'region':<12}{'self_ms':>10}{'per_chunk_ms':>14}"
          f"{'per_layer_us':>14}{'per_tok_us':>12}{'share':>8}")
    for name in region_ms:
        ms = region_ms[name]
        per_chunk = ms / n_chunks
        per_layer_us = per_chunk / n_layers * 1000.0
        per_tok_us = ms * 1000.0 / n_tokens
        share = ms / grand * 100
        print(f"{name:<12}{ms:>10.3f}{per_chunk:>14.4f}"
              f"{per_layer_us:>14.1f}{per_tok_us:>12.3f}{share:>7.1f}%")
    print(f"{'TOTAL':<12}{grand:>10.3f}"
          f"{grand / n_chunks:>14.4f}"
          f"{grand / n_chunks / n_layers * 1000:>14.1f}"
          f"{grand * 1000.0 / n_tokens:>12.3f}{100.0:>7.1f}%")
    return grand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=str, default="4096",
                    help="prefill context length(s), comma-separated, e.g. '4096,16384,32768'")
    ap.add_argument("--max_chunk", type=int, default=512, help="prefill chunk size")
    ap.add_argument("--decode", type=int, default=4, help="decode tokens after prefill (not timed)")
    ap.add_argument("--reserve_per_device", type=float, default=4.0,
                    help="uniform reserve in GB (kept for minimodel compatibility)")
    ap.add_argument("--reserve", type=str, default=None,
                    help="GB reserve per device, either a single float or comma list")
    ap.add_argument("--placement_yaml", type=str, default=None,
                    help="segment-topology YAML for exact full-model layer placement")
    ap.add_argument("--tensor_p", action="store_true",
                    help="Enable tensor-parallel segmented loading. Required for "
                         "placement YAMLs containing kind: tp segments.")
    args = ap.parse_args()

    if args.reserve is None:
        reserve_per_device = args.reserve_per_device
    elif "," in args.reserve:
        reserve_per_device = [float(x) for x in args.reserve.split(",")]
    else:
        reserve_per_device = float(args.reserve)

    # Parse context lengths (comma-separated for batch mode)
    lengths = [int(x) for x in args.ctx.split(",")]

    # --- per-length profiling loop ----------------------------------------------
    all_results: list[dict] = []

    for ctx_len in lengths:
        print("=" * 70)
        print(f"model_dir : {args.model_dir}")
        print(f"visible   : {torch.cuda.device_count()} GPU(s)")
        for i in range(torch.cuda.device_count()):
            print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} "
                  f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
        print(f"ctx={ctx_len}  max_chunk={args.max_chunk}  decode_after={args.decode}")
        print(f"reserve={reserve_per_device}  placement_yaml={args.placement_yaml}")
        print(f"MLA mode : latent (b12x={os.environ.get('GLM_MLA_B12X_LATENT','unset')}, "
              f"b12x_extend={os.environ.get('GLM_MLA_B12X_EXTEND','unset')}, "
              f"dsa_sparse={os.environ.get('GLM_DSA_SPARSE','unset')}, "
              f"prefill_sparse={os.environ.get('GLM_DSA_PREFILL_SPARSE','unset')}, "
              f"qsub={os.environ.get('GLM_MLA_LATENT_QSUB','32')})")
        print("=" * 70)

        # Clear any stale events from a previous run.
        for k in list(_REGION_EVENTS.keys()):
            del _REGION_EVENTS[k]

        config = Config.from_directory(args.model_dir)
        model = Model.from_config(config)
        cache_total = ctx_len + args.decode + PAGE
        cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
        cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
        t0 = time.time()
        if args.placement_yaml:
            model.load(progressbar=False, autosplit_no_forward=True,
                       reserve_per_device=reserve_per_device,
                       segment_topology_yaml=args.placement_yaml,
                       tensor_p=args.tensor_p)
        else:
            model.load(progressbar=False, autosplit_no_forward=True,
                       reserve_per_device=reserve_per_device)
        print(f"[load] done in {time.time() - t0:.1f}s; devices: {model.active_devices}")

        mlas = [m for m in model if isinstance(m, MLA)]
        n_layers = len(mlas)
        print(f"[mla] {n_layers} layers; "
              f"b12x_capable={sum(m._b12x_latent_wanted for m in mlas)}")

        tokenizer = Tokenizer.from_config(config)
        input_ids = build_long_prompt(tokenizer, ctx_len)
        n_tokens = input_ids.shape[1]
        print(f"[prompt] {n_tokens} tokens ({(n_tokens + args.max_chunk - 1)//args.max_chunk} chunks)")

        # --- prefill-only profiler gating ---------------------------------------
        first_layer_idx = mlas[0].layer_idx
        _orig_forward = MLA.forward
        state = {"prefill_steps": 0, "in_prefill": False}

        # Import the shared profiler module directly for toggling _REGION_RECORDING
        # (from-import creates a stale local reference, so we must mutate the module attr).
        from exllamav3.modules import _region_profiler as _rp

        def patched_forward(self, x, params, out_dtype=None):
            bsz, seqlen, _ = x.shape
            if self.layer_idx == first_layer_idx:
                if seqlen > 1:
                    if not state["in_prefill"]:
                        _rp._REGION_RECORDING = True
                        state["in_prefill"] = True
                    state["prefill_steps"] += 1
                else:
                    if state["in_prefill"]:
                        _rp._REGION_RECORDING = False
                        state["in_prefill"] = False
            return _orig_forward(self, x, params, out_dtype)

        MLA.forward = patched_forward

        # Pre-set _REGION_RECORDING for the first layer (tb_forward fires
        # before MLA.forward toggles it, so layer 0 would be missed).
        _rp._REGION_RECORDING = True
        state["in_prefill"] = True

        gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                        max_chunk_size=args.max_chunk)
        job = Job(input_ids=input_ids, max_new_tokens=args.decode, sampler=GreedySampler())
        gen.enqueue(job)
        t0 = time.time()
        eos_result = None
        while gen.num_remaining_jobs():
            results = gen.iterate()
            for r in results:
                if r.get("eos"):
                    eos_result = r
        torch.cuda.synchronize()
        wall = time.time() - t0
        ttft = eos_result.get("time_prefill") if eos_result else None
        _rp._REGION_RECORDING = False
        MLA.forward = _orig_forward

        n_chunks = state["prefill_steps"]
        ttft_s = ttft if ttft is not None else float("nan")
        prefill_tok_s = (n_tokens / ttft_s) if ttft_s == ttft_s and ttft_s > 0 else float("nan")
        print(f"\n[done] prefill {n_tokens} tokens in {n_chunks} chunk step(s); "
              f"TTFT/prefill = {ttft_s:.3f}s ({prefill_tok_s:.1f} tok/s); "
              f"total wall (prefill+{args.decode} decode) = {wall:.3f}s")

        # --- region summaries ---------------------------------------------------
        torch.cuda.synchronize()

        mla_ms = _summarize(_REGION_EVENTS, MLA_REGIONS, n_tokens, n_chunks, n_layers)
        mlp_ms = _summarize(_REGION_EVENTS, MLP_REGIONS, n_tokens, n_chunks, n_layers)
        moe_sub_ms = _summarize(_REGION_EVENTS, MOE_SUB_REGIONS, n_tokens, n_chunks, n_layers)
        per_layer_ms = _summarize(_REGION_EVENTS, PER_LAYER_REGIONS, n_tokens, n_chunks, n_layers)
        all_ms = {**mla_ms, **mlp_ms, **moe_sub_ms, **per_layer_ms}

        mla_total = sum(mla_ms.values())
        mlp_total = sum(mlp_ms.values())
        moe_sub_total = sum(moe_sub_ms.values())
        combined_total = mla_total + mlp_total

        _report_table("MLA regions", mla_ms, n_chunks, n_layers, n_tokens)
        _report_table("Non-MLA (MLP/MoE/norm) regions", mlp_ms, n_chunks, n_layers, n_tokens)

        # MoE sub-breakdown (inside tb_mlp)
        if moe_sub_total > 0:
            _report_table("MoE sub-breakdown (inside tb_mlp)", moe_sub_ms, n_chunks, n_layers, n_tokens)
            tb_mlp_val = mlp_ms.get("tb_mlp", 1.0)
            print(f"  (MoE sub-region coverage: {moe_sub_total / tb_mlp_val * 100:.1f}% of tb_mlp; "
                  f"remainder = {'unwrapped non-MoE path' if moe_sub_total < tb_mlp_val * 0.9 else 'timing overlap/overhead'})")

        # Per-layer total (tb_forward) — for pipeline bubble detection
        if sum(per_layer_ms.values()) > 0:
            _report_table("Per-layer total (tb_forward)", per_layer_ms, n_chunks, n_layers, n_tokens)

        # Combined breakdown
        print(f"\n--- COMBINED ---")
        print(f"{'category':<14}{'self_ms':>10}{'share_of_combined':>18}{'share_of_TTFT':>15}")
        print(f"{'MLA':<14}{mla_total:>10.2f}{mla_total / combined_total * 100:>17.1f}%"
              f"{mla_total / (ttft_s * 1000) * 100 if ttft_s == ttft_s else float('nan'):>14.1f}%")
        print(f"{'MLP/MoE':<14}{mlp_total:>10.2f}{mlp_total / combined_total * 100:>17.1f}%"
              f"{mlp_total / (ttft_s * 1000) * 100 if ttft_s == ttft_s else float('nan'):>14.1f}%")
        print(f"{'combined':<14}{combined_total:>10.2f}{100.0:>17.1f}%"
              f"{combined_total / (ttft_s * 1000) * 100 if ttft_s == ttft_s else float('nan'):>14.1f}%")
        # Also report per-layer total vs combined
        per_layer_total = sum(per_layer_ms.values())
        if per_layer_total > 0:
            print(f"{'per-layer':<14}{per_layer_total:>10.2f}{per_layer_total / combined_total * 100:>17.1f}%"
                  f"{per_layer_total / (ttft_s * 1000) * 100 if ttft_s == ttft_s else float('nan'):>14.1f}%")

        # Unaccounted time (TTFT minus timed regions) — pipeline waits, embeddings,
        # head, Python overhead, event/wall skew.
        unaccounted_ms = (ttft_s * 1000 - combined_total) if ttft_s == ttft_s else float("nan")
        unaccounted_pct = (unaccounted_ms / (ttft_s * 1000) * 100) if ttft_s == ttft_s and ttft_s > 0 else float("nan")
        print(f"\n(unaccounted: {unaccounted_ms:.1f} ms = {unaccounted_pct:.1f}% of TTFT — "
              f"pipeline waits, embeddings, lm_head, Python/engine overhead, event/wall skew)")

        # Per-device breakdown from tb_forward events
        dev_ms, dev_count = _summarize_per_device(_REGION_EVENTS, "tb_forward")
        if dev_ms:
            print(f"\n--- per-device tb_forward breakdown ---")
            total_dev = sum(dev_ms.values())
            print(f"{'device':>8}{'ms':>12}{'count':>8}{'pct':>8}{'ms/call':>10}")
            for dev in sorted(dev_ms.keys()):
                ms = dev_ms[dev]
                count = dev_count[dev]
                pct = ms / total_dev * 100 if total_dev > 0 else 0
                print(f"{'cuda:'+str(dev):>8}{ms:>12.1f}{count:>8}{pct:>7.1f}%{ms/count:>10.2f}")

        # Compute per-layer-per-chunk breakdown for the combined view
        print(f"\n--- per-chunk per-layer breakdown (ctx={ctx_len}, {n_layers} layers per chunk) ---")
        print(f"{'region':<16}{'us/layer/chunk':>16}{'us/total/tok':>15}")
        for name in MLA_REGIONS + MLP_REGIONS:
            ms = all_ms.get(name, 0)
            per_layer_us = ms / n_chunks / n_layers * 1000.0
            per_tok_us = ms * 1000.0 / n_tokens
            print(f"{name:<16}{per_layer_us:>16.1f}{per_tok_us:>15.3f}")
        # MoE sub-regions
        for name in MOE_SUB_REGIONS:
            ms = all_ms.get(name, 0)
            if ms > 0:
                per_layer_us = ms / n_chunks / n_layers * 1000.0
                per_tok_us = ms * 1000.0 / n_tokens
                print(f"  {name:<14}{per_layer_us:>16.1f}{per_tok_us:>15.3f}")
        # Per-layer total
        for name in PER_LAYER_REGIONS:
            ms = all_ms.get(name, 0)
            if ms > 0:
                per_layer_us = ms / n_chunks / n_layers * 1000.0
                per_tok_us = ms * 1000.0 / n_tokens
                print(f"{name:<16}{per_layer_us:>16.1f}{per_tok_us:>15.3f}")
        print(f"{'TOTAL':<16}{combined_total / n_chunks / n_layers * 1000:>16.1f}"
              f"{combined_total * 1000.0 / n_tokens:>15.3f}")

        all_results.append({
            "ctx": ctx_len,
            "ttft_s": ttft_s,
            "prefill_tok_s": prefill_tok_s,
            "n_chunks": n_chunks,
            "mla_total_ms": mla_total,
            "mlp_total_ms": mlp_total,
            "combined_ms": combined_total,
            "unaccounted_ms": unaccounted_ms,
            "unaccounted_pct": unaccounted_pct,
        })

        try:
            for mm in model.modules:
                mm.unload()
        except Exception:
            pass
        torch.cuda.empty_cache()

    # --- summary across all lengths ------------------------------------------------
    if len(lengths) > 1:
        print("\n" + "=" * 70)
        print("SUMMARY across context lengths")
        print(f"{'ctx':>6}{'TTFT_s':>10}{'prefill_tok/s':>14}"
              f"{'MLA_ms':>10}{'MLP_ms':>10}{'combined_ms':>12}"
              f"{'unacc_ms':>10}{'unacc_%':>9}")
        for r in all_results:
            print(f"{r['ctx']:>6}{r['ttft_s']:>10.3f}{r['prefill_tok_s']:>14.1f}"
                  f"{r['mla_total_ms']:>10.1f}{r['mlp_total_ms']:>10.1f}{r['combined_ms']:>12.1f}"
                  f"{r['unaccounted_ms']:>10.1f}{r['unaccounted_pct']:>8.1f}%")


if __name__ == "__main__":
    main()
