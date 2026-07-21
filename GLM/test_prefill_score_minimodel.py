#!/usr/bin/env python
"""
GLM-5.2 -- fused prefill indexer SCORE kernel correctness gate (minimodel).

Validates the fused prefill indexer score kernel (ext.glm_idx_prefill_score,
gated by GLM_IDX_PREFILL_SCORE_KERNEL) against the torch einsum reference, on
REAL model data, end-to-end via greedy generation.

Both runs use the IDENTICAL full sparse stack:
  - b12x fused sparse PREFILL (extend)   [GLM_MLA_B12X_EXTEND=1]
  - b12x sparse DECODE                    [GLM_B12X_DECODE_GRAPH, GLM_IDX_SCORE_KERNEL]
  - DSA sparse selection
Only the PREFILL INDEXER SCORE differs:
  - BASELINE: GLM_IDX_PREFILL_SCORE_KERNEL=0  (torch einsum "shd,td->sht" + relu + wp)
  - CANDIDATE: GLM_IDX_PREFILL_SCORE_KERNEL=1 (fused CUDA kernel -> [s,T])
The kernel only changes FP32 reduction order (a few ulp) vs the einsum, so the
topk SELECTION (what feeds the MLA kernel) should match -> greedy tokens
bit-close / non-degenerate.

Also confirms the candidate is non-degenerate on its own.

Env: exl_glm. Run on minimodel, single SM120:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
  GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  exl_glm/python GLM/test_prefill_score_minimodel.py -L 4096 --decode 64 --max_chunk 512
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
    if c.most_common(1)[0][1] / n > 0.8 and n > 8:
        return True, f"dominant single token {c.most_common(1)} >80%"
    return False, ""


def gen_once(model, cache, tokenizer, input_ids, max_new, max_chunk, label):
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
        return torch.empty(0, dtype=torch.long), wall
    out_ids = torch.cat([p.reshape(1, -1) for p in parts], dim=1)[0].long()
    degen, why = is_degenerate(out_ids)
    print(f"[{label}] decoded {len(out_ids)} tokens; wall={wall:.2f}s; "
          f"degenerate={degen}" + (f" ({why})" if degen else ""))
    return out_ids.clone(), wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve_per_device", type=float, default=4.0)
    args = ap.parse_args()

    print(f"model={args.model_dir}  ctx={args.ctx}  decode={args.decode}  "
          f"max_chunk={args.max_chunk}")
    print(f"GLM_IDX_PREFILL_SCORE_KERNEL (env at start)="
          f"{os.environ.get('GLM_IDX_PREFILL_SCORE_KERNEL', '0')}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.decode + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)
    print(f"loaded; devices={model.active_devices}\n")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)
    print(f"prompt {input_ids.shape[1]} tokens\n")

    # --- baseline: torch einsum indexer score ---
    os.environ["GLM_IDX_PREFILL_SCORE_KERNEL"] = "0"
    # Reset the indexer K-cache state for a clean run.
    for m in model.modules:
        attn = getattr(m, "attn", None)
        if attn is not None:
            attn._glm_idx_kcache = None
            attn._glm_idx_kcache_len = 0
    print("=== BASELINE: torch einsum prefill indexer score ===")
    base, t_base = gen_once(model, cache, tokenizer, input_ids, args.decode,
                            args.max_chunk, "torch-idxscore")

    # --- candidate: fused CUDA indexer score kernel ---
    os.environ["GLM_IDX_PREFILL_SCORE_KERNEL"] = "1"
    for m in model.modules:
        attn = getattr(m, "attn", None)
        if attn is not None:
            attn._glm_idx_kcache = None
            attn._glm_idx_kcache_len = 0
    print("\n=== CANDIDATE: fused CUDA prefill indexer score ===")
    cand, t_cand = gen_once(model, cache, tokenizer, input_ids, args.decode,
                            args.max_chunk, "kernel-idxscore")

    # --- compare ---
    n = min(len(base), len(cand))
    if n == 0:
        print("\n!! no tokens generated; abort")
        return
    match = (base[:n] == cand[:n]).sum().item()
    diff = next((i for i in range(n) if base[i] != cand[i]), n)
    print("\n=== comparison ===")
    print(f"tokens compared: {n}")
    print(f"exact match: {match}/{n} = {match/n*100:.1f}%")
    print(f"first divergence at decode index: {diff} (n means identical)")
    print(f"baseline wall={t_base:.2f}s  candidate wall={t_cand:.2f}s")
    print(f"baseline degenerate: {is_degenerate(base)[0]}")
    print(f"candidate degenerate: {is_degenerate(cand)[0]}")
    print(f"\nbaseline ids[:16]: {base[:16].tolist()}")
    print(f"candidate ids[:16]: {cand[:16].tolist()}")

    cand_degen = is_degenerate(cand)[0]
    base_degen = is_degenerate(base)[0]
    if cand_degen:
        print("\nVERDICT: FAIL -- fused indexer score produced degenerate output. "
              "Causality / selection mismatch; debug before enabling.")
    elif match / n >= 0.95:
        print("\nVERDICT: PASS (>=95% match, non-degenerate) -- fused prefill "
              "indexer score is bit-close to the torch einsum path.")
    elif match / n >= 0.9 and not base_degen:
        print("\nVERDICT: PARTIAL (90-95%) -- non-degenerate but slightly more "
              "divergence than expected (FP reduction-order). Acceptable; log it.")
    else:
        print("\nVERDICT: FAIL (<90%) -- too much divergence; investigate.")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
