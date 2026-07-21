#!/usr/bin/env python
"""
GLM-5.2 Phase 2.1 Step 4b — long-context DECODE throughput.

The absorbed-MLA win is bandwidth-bound: its KV cache is ~50x smaller per token
(656 B packed vs 32 KB decompressed fp16). At tiny context the absorbed
projection einsums dominate and decompressed wins; at long context the KV
bandwidth saving should let absorbed overtake. This measures decode tok/s as a
function of the active context length L for the current config (env-selected).

Config via env: GLM_MLA_ABSORBED / GLM_MLA_B12X_DECODE (see bench_b12x_decode.py).

Run e.g.:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_B12X_DECODE=1 /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_decode_long_context.py
"""
from __future__ import annotations
import os
import sys
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler

MINI_BF16 = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
DEV = "cuda:0"
PAGE = 256
CACHE_TOKENS = PAGE * 48          # 12288 token cache (large enough for long L)
N_DECODE = 32
CTX_LEVELS = [128, 512, 1024, 2048, 4096, 8192]


def config_name():
    a = os.environ.get("GLM_MLA_ABSORBED", "")
    b = os.environ.get("GLM_MLA_B12X_DECODE", "")
    if a == "0":
        return "decompressed"
    if b == "0":
        return "absorbed-torch"
    return "absorbed-b12x"


def build_long_prompt(tokenizer, n):
    """A repeat-filled prompt of ~n tokens (content is irrelevant for speed)."""
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    long_ids = ids.repeat(1, reps)
    return long_ids[:, :n].contiguous()


def main():
    print("=" * 72)
    print(f"config    : {config_name()}")
    print(f"GPU       : {torch.cuda.get_device_name()}")
    print("=" * 72)

    config = Config.from_directory(MINI_BF16)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=CACHE_TOKENS, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, device=DEV)
    tokenizer = Tokenizer.from_config(config)

    print(f"cache size: {CACHE_TOKENS} tokens   decode batch: {N_DECODE} tok")
    print(f"{'L':>7} {'prefill_ms':>11} {'decode_tok_s':>13}")

    max_ok = max(CTX_LEVELS) + N_DECODE
    for L in CTX_LEVELS:
        if L + N_DECODE > CACHE_TOKENS:
            continue
        input_ids = build_long_prompt(tokenizer, L)
        with torch.no_grad():
            # One job: prefill L then decode N_DECODE. Warmup the path first at L.
            gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
            job = Job(input_ids=input_ids, max_new_tokens=N_DECODE, sampler=GreedySampler())
            gen.enqueue(job)
            results = []
            while gen.num_remaining_jobs():
                results.extend(gen.iterate())
        last = results[-1] if results else {}
        ttft = last.get("time_prefill")
        tgen = last.get("time_generate")
        if tgen is None or tgen <= 0 or ttft is None:
            print(f"{L:>7} {'-':>11} {'-':>13}  (no timing)")
            continue
        rate = N_DECODE / tgen
        print(f"{L:>7} {ttft*1000:>11.1f} {rate:>13.1f}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
