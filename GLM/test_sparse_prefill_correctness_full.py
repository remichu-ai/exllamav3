#!/usr/bin/env python
"""
GLM-5.2 FULL-MODEL — sparse-PREFILL correctness gate.

The model is natively sparse in BOTH prefill and decode (GlmMoeDsa), but the repo
runs prefill DENSE (GLM_DSA_PREFILL_SPARSE defaults off) because an old, never-
debugged note claimed sparse prefill collapsed generation on the quantized model.
Minimodel testing (2026-06-26) showed NO collapse. This script gates the SAME
question on the FULL 5-GPU quantized model: does GLM_DSA_PREFILL_SPARSE=1 still
produce coherent, non-degenerate greedy output, or does it collapse as the note
claims?

Primary gate: NON-DEGENERACY of sparse-prefill output (no NULs, no long
repeated-token runs, no dominant single token). The full model is also non-
deterministic run-to-run (per AGENTS.md), so exact token match vs dense is for
information only; the gate is coherence/non-collapse.

Uses the exact pinned 5-GPU placement YAML (GLM/glm5_2_placement_5gpu.yaml) so
the result is reproducible. Sparse decode (GLM_DSA_SPARSE=1) is ON for both runs
(b12x SM120-gated); only the prefill phase differs.

Run (full model, 5-GPU):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  exl_glm/python GLM/test_sparse_prefill_correctness_full.py \
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    -L 8192 --decode 128 --max_chunk 512 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
    --reserve 16,16,5,2,2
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

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256


def _sm120(dev):
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def build_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def is_degenerate(tokens):
    toks = tokens.tolist()
    if any(t == 0 for t in toks):
        return True, "contains NUL (token 0)"
    longest = run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    n = len(toks)
    if longest > max(4, n // 2):
        return True, f"long repeated-token run ({longest}/{n})"
    from collections import Counter
    c = Counter(toks)
    if n > 8 and c.most_common(1)[0][1] / n > 0.8:
        return True, f"dominant single token {c.most_common(1)} >80%"
    # repeated short-token cycle (e.g. "\n\n" loop)
    if n > 12:
        for pl in (2, 3, 4):
            seg = toks[:pl]
            reps = 0
            i = 0
            while i + pl <= n and toks[i:i + pl] == seg:
                reps += 1
                i += pl
            if reps >= 6:
                return True, f"repeated {pl}-token cycle ({reps}x)"
    return False, ""


def run_once(model, tokenizer, cache, mlas, input_ids, max_new, max_chunk,
             prefill_sparse, label):
    # Sparse decode ON for both; only prefill phase differs.
    os.environ["GLM_DSA_SPARSE"] = "1"
    os.environ["GLM_DSA_PREFILL_SPARSE"] = "1" if prefill_sparse else "0"
    for m in mlas:
        m._b12x_latent_wanted = _sm120(m.device)
    torch.cuda.empty_cache()

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=max_new, sampler=GreedySampler())
    gen.enqueue(job)
    parts = []
    t0 = time.time()
    ttft = None
    eos_r = None
    eos = False
    while gen.num_remaining_jobs() and not eos:
        for r in gen.iterate():
            if "token_ids" in r and r.get("stage") == "streaming":
                parts.append(r["token_ids"].reshape(-1))
                if ttft is None and r.get("eos") is not None:
                    ttft = r.get("time_prefill")
                if r.get("eos"):
                    eos_r = r
                    eos = True
    torch.cuda.synchronize()
    wall = time.time() - t0
    ttft = (eos_r.get("time_prefill") if eos_r else None) or ttft
    out = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
    degen, why = is_degenerate(out)
    n_pre = input_ids.shape[1]
    pre_tps = n_pre / ttft if ttft else float("nan")
    print(f"[{label}] prefill_sparse={prefill_sparse}: decoded {len(out)} tokens; "
          f"TTFT={ttft:.2f}s (prefill {pre_tps:.1f} tok/s) wall={wall:.2f}s; "
          f"degenerate={degen}" + (f" ({why})" if degen else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--reserve", default="16,16,5,2,2")
    args = ap.parse_args()

    reserve = [float(x) for x in args.reserve.split(",")] \
        if "," in args.reserve else float(args.reserve)
    print(f"model={args.model_dir}\nctx={args.ctx} decode={args.decode} max_chunk={args.max_chunk}")
    print(f"placement={args.placement_yaml} reserve={reserve}")
    print(f"env: DSA_SPARSE={os.environ.get('GLM_DSA_SPARSE','?')} "
          f"index_topk=2048 (sparse prefill bites when L>2048)\n")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.decode + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=reserve,
               segment_topology_yaml=args.placement_yaml)
    print(f"[load] in {time.time() - t0:.1f}s; devices {model.active_devices}")
    for d in model.active_devices:
        print(f"        cuda:{d} = {torch.cuda.get_device_name(d)} "
              f"({_sm120(d) and 'SM120' or 'non-SM120'})")

    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    input_ids = build_prompt(tokenizer, args.ctx)
    print(f"prompt {input_ids.shape[1]} tokens; {len(mlas)} MLA layers\n")

    print("=== RUN 1: DENSE prefill (baseline), sparse decode ===")
    dense = run_once(model, tokenizer, cache, mlas, input_ids, args.decode,
                     args.max_chunk, prefill_sparse=False, label="dense_prefill")
    print(f"  dense ids[:24]: {dense[:24].tolist()}\n")

    print("=== RUN 2: SPARSE prefill, sparse decode (the native mode) ===")
    sparse = run_once(model, tokenizer, cache, mlas, input_ids, args.decode,
                      args.max_chunk, prefill_sparse=True, label="sparse_prefill")
    print(f"  sparse ids[:24]: {sparse[:24].tolist()}\n")

    # compare
    n = min(len(dense), len(sparse))
    print("=== comparison ===")
    if n == 0:
        print("!! no tokens from one run; abort")
        return
    match = (dense[:n] == sparse[:n]).sum().item()
    diff = next((i for i in range(n) if dense[i] != sparse[i]), n)
    print(f"tokens compared: {n}")
    print(f"exact match: {match}/{n} = {match/n*100:.1f}%  (info only; full model is run-to-run non-deterministic)")
    print(f"first divergence at decode idx: {diff} (n=identical)")
    print(f"dense  degenerate: {is_degenerate(dense)[0]}")
    print(f"sparse degenerate: {is_degenerate(sparse)[0]}")

    sd, why = is_degenerate(sparse)
    print("\n=== VERDICT ===")
    if sd:
        print(f"FAIL — sparse prefill COLLAPSED on the full model ({why}). "
              "The historical note holds; do NOT enable; root-cause needed.")
    else:
        print("PASS — sparse prefill is NON-DEGENERATE on the full quantized model. "
              "The historical 'collapse' note is STALE (minimodel + full model both "
              "coherent). Safe to proceed: sparse prefill is the NATIVE mode and the "
              "prefill speed fix (enable + wire b12x fused kernel for real speedup).")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
