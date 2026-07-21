#!/usr/bin/env python
"""
GLM-5.2 Phase 3 Step 3 — Step 1: decode-only per-region profiling of the sparse
b12x latent decode path on the MINIMODEL (the fast iteration target).

Goal (handover Step 1): rank the fixed per-token decode cost across the 6 decode
regions (lat_proj, lat_pack, idx_topk = the DSA indexer, b12x_kernel =
run_unified_decode, v_decompress, o_proj) to find the single dominant cost so the
next step can target it. record_function regions were added to
`exllamav3/modules/mla.py` forward_cache_latent / forward_cache_latent_b12x.

Decode-only: torch.profiler is started/stopped around ONLY the profiled decode
tokens (prefill + the first WARM_DECODE warmup decodes are excluded, so the b12x
JIT compile and the expensive L-token prefill do not pollute the breakdown). The
profiler window is gated on layer-0 MLA.forward seeing seqlen==1 (once per decode
token), so the entire prefill (seqlen>1) is skipped automatically.

Env: exl_glm (CUDA 13.2 / torch 2.12). Requires SM120 + b12x importable.

Run (single RTX PRO 6000 Blackwell, minimodel):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_step3_sparse_decode.py \\
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 -L 4096
"""
from __future__ import annotations
import argparse
import os
# Enable exclusive per-region cuda.Event timing BEFORE importing mla.py
# (the flag is read once at module import).
os.environ.setdefault("GLM_PROFILE_REGIONS", "1")
import time
import torch
from torch.profiler import profile, ProfilerActivity

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA, _REGION_EVENTS
from exllamav3.modules._region_profiler import _REGION_TIMING as _RT
from exllamav3.modules import _region_profiler as _rp

MINI_IDX6 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256

# record_function region names added in modules/mla.py (decode path only).
REGIONS = ["lat_proj", "lat_pack", "idx_topk", "b12x_kernel", "v_decompress", "o_proj"]


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=4096, help="prefill context length")
    ap.add_argument("--warm", type=int, default=6, help="warmup decode tokens (excluded from profile)")
    ap.add_argument("--prof", type=int, default=24, help="profiled decode tokens")
    ap.add_argument("--reserve_per_device", type=float, default=4.0)
    args = ap.parse_args()

    print("=" * 70)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} "
              f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
    print(f"ctx={args.ctx}  warm_decode={args.warm}  prof_decode={args.prof}")
    print(f"MLA mode : latent (b12x={os.environ.get('GLM_MLA_B12X_LATENT','unset')}, "
          f"dsa_sparse={os.environ.get('GLM_DSA_SPARSE','unset')})")
    print("=" * 70)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.warm + args.prof + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)
    print(f"[load] autosplit done in {time.time() - t0:.1f}s; devices: {model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    n_spr = sum(m._b12x_sparse_decode() for m in mlas)
    n_b12 = sum(m._b12x_latent_wanted for m in mlas)
    print(f"[mla] {len(mlas)} modules: b12x_latent_wanted={n_b12}  b12x_sparse_decode={n_spr}")
    assert n_spr > 0, "sparse path not engaged (need GLM_DSA_SPARSE=1 + idx6 checkpoint)"

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens")

    # --- decode-only profiler gating -------------------------------------------------
    # Count decode tokens at layer-0 (one MLA.forward(seqlen==1) per decode token).
    # Start the profiler entering the first PROFILED decode token; stop it after the
    # job loop. Prefill (seqlen>1) and the first `warm` decodes (incl. b12x JIT) are
    # excluded automatically because seqlen>1 / count<=warm.
    state = {"decode_count": 0, "started": False}
    first_layer_idx = mlas[0].layer_idx
    _orig_forward = MLA.forward

    prof = profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
                   record_shapes=False)

    def patched_forward(self, x, params, out_dtype=None):
        bsz, seqlen, _ = x.shape
        if seqlen == 1 and self.layer_idx == first_layer_idx:
            state["decode_count"] += 1
            if state["decode_count"] == args.warm + 1 and not state["started"]:
                prof.start()
                _rp._REGION_RECORDING = True
                state["started"] = True
        return _orig_forward(self, x, params, out_dtype)

    MLA.forward = patched_forward
    max_new = args.warm + args.prof
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=max_new, sampler=GreedySampler())
    gen.enqueue(job)
    n_gen = 0
    while gen.num_remaining_jobs():
        gen.iterate()
        n_gen += 1
    if state["started"]:
        _rp._REGION_RECORDING = False
        prof.stop()
    MLA.forward = _orig_forward

    print(f"\n[done] decoded {state['decode_count']} tokens total "
          f"(profiled {state['decode_count'] - args.warm} of {max_new}).")

    # --- exclusive per-region summary (cuda.Event based, sums to real total) ----
    # Main 6 regions + any idx.* sub-regions (nested inside idx_topk, so the
    # idx_topk row already includes them; read the idx.* rows for the breakdown).
    all_names = list(REGIONS) + sorted(
        n for n in _REGION_EVENTS.keys() if n.startswith("idx.") and n not in REGIONS)
    region_ms = {name: 0.0 for name in all_names}
    region_calls = {name: 0 for name in all_names}
    for name in all_names:
        for s, e in _REGION_EVENTS.get(name, []):
            region_ms[name] += s.elapsed_time(e)   # ms, GPU-exclusive per region
            region_calls[name] += 1
    torch.cuda.synchronize()
    grand = sum(region_ms[n] for n in REGIONS) or 1.0
    n_prof_tok = max(1, state["decode_count"] - args.warm)
    n_layers = len(mlas)

    print(f"\n=== decode region breakdown (EXCLUSIVE cuda.Event, minimodel, "
          f"{n_layers} layers x {n_prof_tok} profiled decode tokens, ctx={args.ctx}) ===")
    print(f"{'region':<14}{'calls':>7}{'self_ms':>10}{'per_tok_ms':>12}"
          f"{'per_layer_us':>14}{'share':>9}")
    for name in REGIONS:
        ms = region_ms[name]
        calls = region_calls[name]
        per_tok = ms / n_prof_tok
        per_layer_us = per_tok / n_layers * 1000.0
        share = ms / grand * 100
        print(f"{name:<14}{calls:>7}{ms:>10.3f}{per_tok:>12.4f}{per_layer_us:>14.1f}{share:>8.1f}%")
    print(f"{'TOTAL':<14}{sum(region_calls[n] for n in REGIONS):>7}{grand:>10.3f}"
          f"{grand / n_prof_tok:>12.4f}{grand / n_prof_tok / n_layers * 1000:>14.1f}{100.0:>8.1f}%")
    print(f"\n(exclusive per-token decode time from MLA regions: {grand / n_prof_tok:.3f} ms; "
          f"per-layer: {grand / n_prof_tok / n_layers * 1000:.1f} us)")

    # --- idx_topk internal sub-region breakdown (nested; sums to idx_topk) ---
    idx_sub = [n for n in all_names if n.startswith("idx.")]
    if idx_sub:
        it_ms = region_ms.get("idx_topk", 0.0) or 1.0
        print(f"\n=== idx_topk internal breakdown (shares within idx_topk, ctx={args.ctx}) ===")
        print(f"{'sub-region':<14}{'calls':>7}{'self_ms':>10}{'per_layer_us':>14}{'share':>9}")
        sub_grand = 0.0
        for name in idx_sub:
            ms = region_ms[name]
            sub_grand += ms
            per_layer_us = ms / n_prof_tok / n_layers * 1000.0
            share = ms / it_ms * 100
            print(f"{name:<14}{region_calls[name]:>7}{ms:>10.3f}{per_layer_us:>14.1f}{share:>8.1f}%")
        print(f"{'(idx_topk)':<14}{region_calls.get('idx_topk',0):>7}{it_ms:>10.3f}"
              f"{it_ms / n_prof_tok / n_layers * 1000:>14.1f}{100.0:>8.1f}%")
        print(f"(sum of idx.* sub-regions = {sub_grand:.3f} ms; idx_topk = {it_ms:.3f} ms)")

    print(f"\n=== top 20 CUDA ops by self DEVICE time over profiled decodes ===")
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
    print(f"\n=== top 25 ops by self CPU time over profiled decodes ===")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
