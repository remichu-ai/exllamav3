#!/usr/bin/env python
"""
GLM-5.2 Phase 3 Step 3 — correctness probe for the T-dependent idx tail graph.

The tail graph (_glm_indexer_tail_graphed, GLM_IDX_DECODE_GRAPH=1) only engages
when T >= topk during decode. test_step3_b12x_sparse.py uses a short prompt so
decode T stays < 2048 and never exercises it. This probe builds a LONG prompt
so decode T crosses into the graphed steady state, then prints the greedy token
ids. Run twice (GLM_IDX_DECODE_GRAPH=0 vs =1) and diff the ids to prove the
tail graph is bit-exact against the ungraphed path -- across multiple bucket
boundaries if --decode is large enough to cross a pow2 tier.

Run (single SM120 GPU, minimodel):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \\
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/probe_tail_graph_correctness.py \\
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \\
    -L 4096 --decode 40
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

MINI_IDX6 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=40)
    ap.add_argument("--reserve_per_device", type=float, default=4.0)
    args = ap.parse_args()

    print(f"idx_graph = {os.environ.get('GLM_IDX_DECODE_GRAPH', 'unset')}  "
          f"b12x_graph = {os.environ.get('GLM_B12X_DECODE_GRAPH', 'unset')}  "
          f"ctx={args.ctx} decode={args.decode}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.decode + PAGE + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)

    mlas = [m for m in model if isinstance(m, MLA)]
    n_spr = sum(m._b12x_sparse_decode() for m in mlas)
    assert n_spr > 0, "sparse path not engaged"

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=args.decode, sampler=GreedySampler())
    gen.enqueue(job)
    results = []
    t0 = time.time()
    while gen.num_remaining_jobs():
        results.extend(gen.iterate())
    dt = time.time() - t0
    token_ids = aggregate_token_ids(results)
    out_ids = token_ids.tolist() if token_ids is not None else []

    # Report how many decode tokens had T >= topk (tail-graph engaged).
    topk = mlas[0].glm_indexer_topk
    engaged = sum(1 for t in range(args.ctx + 1, args.ctx + 1 + len(out_ids)) if t >= topk)
    print(f"[tail] topk={topk}  decode tokens with T>=topk (tail engaged): "
          f"{engaged}/{len(out_ids)}")
    print(f"[ids] {out_ids}")
    print(f"[time] {dt:.2f}s  decode {len(out_ids)/dt:.1f} tok/s")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
