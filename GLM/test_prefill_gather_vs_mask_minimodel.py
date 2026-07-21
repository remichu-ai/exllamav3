#!/usr/bin/env python
"""GLM-5.2 minimodel gate for GLM_DSA_PREFILL_GATHER (sparse prefill via gather).

A/B: mask-based sparse prefill (GLM_DSA_PREFILL_SPARSE=1, the reference sparse
algebra) vs gather-based sparse prefill (GLM_DSA_PREFILL_GATHER=1). Same
selection, softmax(x with -inf at non-sel) == softmax(x[sel]) -> greedy tokens
should match (up to FP reduction-order noise on the quant).
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter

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
        return True, "contains NUL"
    longest = run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    if longest > max(4, len(toks) // 2):
        return True, f"long repeated-token run {longest}/{len(toks)}"
    if toks:
        top = Counter(toks).most_common(1)[0]
        if top[1] / len(toks) > 0.8 and len(toks) > 8:
            return True, f"dominant token {top}"
    return False, ""


def reset_indexer_cache(model):
    for m in model.modules:
        attn = getattr(m, "attn", None)
        if attn is not None:
            attn._glm_idx_kcache = None
            attn._glm_idx_kcache_len = 0


def gen_once(model, cache, tokenizer, input_ids, max_new, max_chunk, mode, label):
    if mode == "mask":
        os.environ["GLM_DSA_PREFILL_SPARSE"] = "1"
        os.environ["GLM_DSA_PREFILL_GATHER"] = "0"
    else:
        os.environ["GLM_DSA_PREFILL_SPARSE"] = "0"
        os.environ["GLM_DSA_PREFILL_GATHER"] = "1"
    reset_indexer_cache(model)
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=max_new, sampler=GreedySampler())
    gen.enqueue(job)
    t0 = time.time()
    parts = []
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if "token_ids" in r:
                parts.append(r["token_ids"])
    torch.cuda.synchronize()
    wall = time.time() - t0
    out = torch.cat([p.reshape(1, -1) for p in parts], dim=1)[0].long()
    degen, why = is_degenerate(out)
    print(f"[{label}] mode={mode} decoded={len(out)} wall={wall:.3f}s "
          f"degenerate={degen}" + (f" ({why})" if degen else ""))
    return out, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve_per_device", type=float, default=4.0)
    args = ap.parse_args()

    print(f"model={args.model_dir} ctx={args.ctx} decode={args.decode} "
          f"max_chunk={args.max_chunk}")
    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.decode + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)

    mask, t_mask = gen_once(model, cache, tokenizer, input_ids, args.decode,
                            args.max_chunk, "mask", "mask-sparse-prefill")
    gath, t_gath = gen_once(model, cache, tokenizer, input_ids, args.decode,
                            args.max_chunk, "gather", "gather-sparse-prefill")

    n = min(mask.numel(), gath.numel())
    match = (mask[:n] == gath[:n]).sum().item() if n else 0
    first_diff = next((i for i in range(n) if mask[i] != gath[i]), n)
    print("\n=== comparison ===")
    print(f"tokens compared: {n}")
    print(f"exact match: {match}/{n} = {(match / n * 100.0) if n else 0.0:.1f}%")
    print(f"first divergence: {first_diff}")
    print(f"mask wall={t_mask:.3f}s gather wall={t_gath:.3f}s")
    print(f"mask ids[:16]:   {mask[:16].tolist()}")
    print(f"gather ids[:16]: {gath[:16].tolist()}")

    if is_degenerate(gath)[0]:
        print("VERDICT: FAIL -- gather sparse prefill degenerated")
        raise SystemExit(1)
    if match / max(n, 1) < 0.90:
        print("VERDICT: FAIL -- gather diverged too much from mask sparse prefill")
        raise SystemExit(1)
    print("VERDICT: PASS")


if __name__ == "__main__":
    main()
