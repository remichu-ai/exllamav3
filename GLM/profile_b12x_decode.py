#!/usr/bin/env python
"""
GLM-5.2 Phase 2.1 Step 4b — profile a burst of absorbed-b12x DECODE iterations to
pinpoint the bottleneck (the absorbed projection einsums vs the b12x kernel).
"""
from __future__ import annotations
import os
import torch
from torch.profiler import profile, ProfilerActivity

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler

MINI_BF16 = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
DEV = "cuda:0"
PAGE = 256
L = 4096
N_DECODE = 16


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def main():
    config = Config.from_directory(MINI_BF16)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=PAGE * 48, layer_type=CacheLayer_fp16)
    os.environ.setdefault("GLM_MLA_B12X_DECODE", "1")
    model.load(progressbar=False, device=DEV)
    tokenizer = Tokenizer.from_config(config)

    input_ids = build_long_prompt(tokenizer, L)
    # Warmup prefill + a few decodes so the kernel is compiled & caches are hot.
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=8, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    print(f"warmed up at L={L}")

    # Profiled burst: decode N_DECODE more tokens under the profiler.
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
                 record_shapes=False) as prof:
        gen2 = Generator(model=model, cache=cache, tokenizer=tokenizer)
        job2 = Job(input_ids=input_ids, max_new_tokens=N_DECODE, sampler=GreedySampler())
        gen2.enqueue(job2)
        while gen2.num_remaining_jobs():
            gen2.iterate()

    print(f"\n=== top CUDA ops over {N_DECODE} decode tokens (L={L}) ===")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
