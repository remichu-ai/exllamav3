#!/usr/bin/env python
"""
GLM-5.2 Phase 2.1 Step 4b — bench steady-state DECODE throughput of the three
absorbed/cache configurations on the minimodel, on an SM120 device.

The b12x cute-DSL kernel JIT-compiles on its FIRST decode launch (can take
~minutes), so each measured run is preceded by a throwaway warmup generation.
Reports decode tok/s = max_new_tokens / time_generate (prefill excluded).

Config is selected by env (so each process is a clean run):
  GLM_MLA_ABSORBED    0 = decompressed baseline; 1 = absorbed (default SM120)
  GLM_MLA_B12X_DECODE 0 = absorbed-torch (4a path); 1 = absorbed-b12x (4b target)

Run e.g. (RTX PRO 6000 Blackwell):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_B12X_DECODE=1 /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_b12x_decode.py
"""
from __future__ import annotations
import itertools
import os
import sys
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

MINI_BF16 = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
DEV = "cuda:0"
PAGE = 256
N_WARM = 4
N_MEASURE = 128


def mla_modules(model):
    return [m for m in model if isinstance(m, MLA)]


def aggregate_token_ids(results):
    ids = []
    for r in results:
        if "token_ids" in r:
            ids.append(r["token_ids"])
        held = r.get("held")
        if held and "token_ids" in held:
            ids.append(held["token_ids"])
    if not ids:
        return None
    return torch.cat(ids, dim=-1)[0]


def degeneracy(token_ids):
    ids = token_ids.tolist()
    n = len(ids)
    return dict(n=n, n_unique=len(set(ids)),
                max_run=max((len(list(g)) for _, g in itertools.groupby(ids)), default=0))


def generate(model, cache, tokenizer, input_ids, n):
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=n, sampler=GreedySampler())
    gen.enqueue(job)
    results = []
    while gen.num_remaining_jobs():
        results.extend(gen.iterate())
    last = results[-1] if results else {}
    ids = aggregate_token_ids(results)
    return ids, last.get("time_prefill"), last.get("time_generate")


def config_name():
    a = os.environ.get("GLM_MLA_ABSORBED", "")
    b = os.environ.get("GLM_MLA_B12X_DECODE", "")
    if a == "0":
        return "decompressed"
    if b == "0":
        return "absorbed-torch (4a)"
    return "absorbed-b12x (4b)"


def main():
    print("=" * 72)
    print(f"config    : {config_name()}")
    print(f"GPU       : {torch.cuda.get_device_name()}")
    print(f"device cap: {torch.cuda.get_device_capability()}")
    print(f"ABSORBED={os.environ.get('GLM_MLA_ABSORBED', 'auto')}  "
          f"B12X_DECODE={os.environ.get('GLM_MLA_B12X_DECODE', 'auto')}")
    print("=" * 72)

    config = Config.from_directory(MINI_BF16)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=PAGE * 16, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, device=DEV)
    tokenizer = Tokenizer.from_config(config)

    mlas = mla_modules(model)
    n_abs = sum(m._absorbed_wanted for m in mlas)
    n_b12 = sum(m._b12x_wanted for m in mlas)
    print(f"MLA modules: {len(mlas)}   absorbed_wanted={n_abs}/{len(mlas)}   "
          f"b12x_wanted={n_b12}/{len(mlas)}")

    prompt = model.default_chat_prompt("Hello")
    input_ids = tokenizer.encode(prompt, encode_special_tokens=True)
    print(f"prompt tokens: {input_ids.shape[1]}")

    with torch.no_grad():
        # Warmup (triggers b12x JIT compile on the first decode, if active).
        w_ids, _, _ = generate(model, cache, tokenizer, input_ids, N_WARM)
        print(f"warmup: {N_WARM} tok, first={int(w_ids[0])} (JIT compile done)")

        # Measured steady-state decode.
        m_ids, ttft, tgen = generate(model, cache, tokenizer, input_ids, N_MEASURE)
    if tgen is None or tgen <= 0:
        print("RESULT: FAIL — no decode timing")
        sys.exit(1)
    rate = m_ids.numel() / tgen
    d = degeneracy(m_ids)
    print(f"measure: {m_ids.numel()} tok in {tgen:.3f}s decode  "
          f"-> {rate:.1f} tok/s   (TTFT={ttft*1000:.2f} ms)")
    print(f"first8 : {m_ids[:8].tolist()}")
    print(f"degen  : n_unique={d['n_unique']}/{d['n']} max_run={d['max_run']}")
    ok = d["n_unique"] >= d["n"] - 4 and d["max_run"] < 4
    print("\nRESULT:", "PASS" if ok else "CHECK",
          f"({config_name()} decode ~{rate:.1f} tok/s, non-degenerate={ok})")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
