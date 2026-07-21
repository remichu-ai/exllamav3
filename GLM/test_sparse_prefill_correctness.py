#!/usr/bin/env python
"""
GLM-5.2 — Sparse-PREFILL correctness gate (the risk experiment before wiring
b12x `run_unified_prefill`).

The only lever that fixes the long-context prefill collapse is sparse top-k
prefill (see GLM/experiment_result.md 2026-06-26 Lever 0 finding; b12x
run_unified_prefill is sparse-only, topk<=2048). Sparse prefill is an
APPROXIMATION, and the handover notes it previously collapsed generation on the
quantized model. Before investing in the b12x fused kernel, gate the
APPROXIMATION's correctness with the EXISTING torch-matmul sparse path
(`GLM_DSA_PREFILL_SPARSE=1` already implements top-k masking in
forward_cache_latent; no b12x needed).

Method (minimodel, the clean single-SM120 correctness target): greedy-generate
N tokens from a long prompt with DENSE prefill (baseline token IDs), then again
with sparse prefill (GLM_DSA_PREFILL_SPARSE=1), and compare:
  - exact token match % of the generated sequence
  - degeneracy check (repeated-token runs / NULs / repeated newlines = FAIL)
Both runs use the SAME seed/prompt/sampler (greedy => deterministic).

Env: exl_glm. Run on minimodel, single SM120:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  exl_glm/python GLM/test_sparse_prefill_correctness.py \
    -L 4096 --decode 64 --max_chunk 512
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

MINI_IDX6 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def is_degenerate(tokens):
    """NULs / long repeated-token runs / repeated newlines => degenerate."""
    toks = tokens.tolist()
    if any(t == 0 for t in toks):
        return True, "contains NUL (token 0)"
    # longest run of identical consecutive tokens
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
    # >80% single dominant token
    from collections import Counter
    c = Counter(toks)
    if c.most_common(1)[0][1] / n > 0.8 and n > 8:
        return True, f"dominant single token {c.most_common(1)} >80%"
    return False, ""


def gen_once(model, cache, tokenizer, input_ids, max_new, max_chunk, label):
    # Generator resets cache_seqlens to 0 at prefill start, so the previous run's
    # stale cache rows are overwritten; no explicit cache clear needed.
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=max_new, sampler=GreedySampler())
    gen.enqueue(job)
    t0 = time.time()
    parts = []
    eos = False
    while gen.num_remaining_jobs() and not eos:
        for r in gen.iterate():
            if "token_ids" in r:
                parts.append(r["token_ids"])
            if r.get("stage") == "streaming" and r.get("eos"):
                if "token_ids" in r:
                    parts.append(r["token_ids"])
                eos = True
    torch.cuda.synchronize()
    wall = time.time() - t0
    if not parts:
        print(f"[{label}] !! no token_ids captured")
        return torch.empty(0, dtype=torch.long)
    # streaming results each carry shape (1, n) (n>=1); concatenate along dim 1.
    out_ids = torch.cat([p.reshape(1, -1) for p in parts], dim=1)[0]
    out_ids = out_ids.long()
    degen, why = is_degenerate(out_ids)
    print(f"[{label}] decoded {len(out_ids)} tokens; wall={wall:.2f}s "
          f"(~prefill+decode); degenerate={degen}" + (f" ({why})" if degen else ""))
    return out_ids.clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve_per_device", type=float, default=4.0)
    args = ap.parse_args()

    print(f"model={args.model_dir}  ctx={args.ctx}  decode={args.decode}  max_chunk={args.max_chunk}")
    print(f"(index_topk=2048: sparse prefill bites only when L>2048)")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.decode + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)
    print(f"loaded; devices={model.active_devices}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)
    print(f"prompt {input_ids.shape[1]} tokens\n")

    # --- baseline: DENSE prefill ---
    os.environ["GLM_DSA_PREFILL_SPARSE"] = "0"
    print("=== DENSE prefill (GLM_DSA_PREFILL_SPARSE=0) ===")
    base = gen_once(model, cache, tokenizer, input_ids, args.decode, args.max_chunk, "dense")

    # --- sparse prefill ---
    os.environ["GLM_DSA_PREFILL_SPARSE"] = "1"
    print("\n=== SPARSE prefill (GLM_DSA_PREFILL_SPARSE=1) ===")
    sp = gen_once(model, cache, tokenizer, input_ids, args.decode, args.max_chunk, "sparse")

    # --- compare ---
    n = min(len(base), len(sp))
    if n == 0:
        print("\n!! no tokens generated; abort")
        return
    match = (base[:n] == sp[:n]).sum().item()
    # first divergence
    diff = next((i for i in range(n) if base[i] != sp[i]), n)
    print("\n=== comparison ===")
    print(f"tokens compared: {n}")
    print(f"exact match: {match}/{n} = {match/n*100:.1f}%")
    print(f"first divergence at decode index: {diff} (n means identical)")
    print(f"dense degenerate: {is_degenerate(base)[0]}")
    print(f"sparse degenerate: {is_degenerate(sp)[0]}")
    print(f"\ndense  ids[:16]: {base[:16].tolist()}")
    print(f"sparse ids[:16]: {sp[:16].tolist()}")
    if diff < n:
        lo = max(0, diff - 2)
        print(f"\naround first divergence (idx {lo}..{diff+4}):")
        print(f"  dense : {base[lo:diff+5].tolist()}")
        print(f"  sparse: {sp[lo:diff+5].tolist()}")

    # verdict
    sp_degen = is_degenerate(sp)[0]
    if sp_degen:
        print("\nVERDICT: FAIL — sparse prefill produced degenerate output. "
              "Do NOT enable; needs correctness debug before any b12x wiring.")
    elif match / n >= 0.9:
        print("\nVERDICT: PASS (>=90% match, non-degenerate) — sparse prefill is "
              "approximately correct; safe to proceed to b12x fused wiring + speed.")
    else:
        print("\nVERDICT: PARTIAL — non-degenerate but >10% token divergence; "
              "investigate selection quality before relying on it.")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
