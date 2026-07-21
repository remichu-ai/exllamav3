#!/usr/bin/env python
"""GLM-5.2 — DSA topk accuracy/speed divergence sweep (INFORMATIONAL ONLY).

Measures how much the greedy decode output changes when the DSA indexer's
selection width (glm_indexer_topk, default 2048) is lowered. The b12x sparse
kernel cost scales ~linearly with topk, so lower topk is faster -- but it drops
attention coverage, which can change generation. This script finds the empirical
divergence curve so the decision can be made with data, NOT by default.

DOES NOT change any saved default. Each topk value is a SEPARATE process (the
b12x cute-DSL kernel specializes on the width -> ~1-2s recompile per width, and
the decode-plan/index-buffer are sized off topk once at first decode). A wrapper
script invokes this once per topk value; this file is the single-topk runner.

Per run: load model, override glm_indexer_topk on EVERY MLA module post-load /
pre-forward, greedy-decode N tokens, record token IDs + degeneration stats +
prefill TTFT + decode tok/s. Outputs a JSON line for the wrapper to collate.

Override mechanism (verified against exllamav3/modules/mla.py):
  - glm_indexer_topk is read lazily at:
      * _ensure_b12x_decode_plan (line ~970): idx_width = topk for sparse decode
      * _b12x_idx buffer alloc (line ~1071): width = topk
      * forward_cache_latent_b12x_extend (line ~1231): width = topk (prefill)
      * _glm_dsa_topk / _glm_indexer_forward (lines ~1818/2029): selection count
      * _b12x_sparse_decode gate (line ~952): requires topk > 0
  All are module attributes set at architecture-build time from config.index_topk
  (glm5_moe_dsa.py:220). Overriding the attr after load but before any forward
  propagates the new width to every consumer consistently.

Env: exl_glm. Same placement / env as the fast-iterate sparse path.
"""
from __future__ import annotations
import argparse
import json
import os
import time

# Keep sparse + b12x ON (this is the sparse path under test).
os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ.setdefault("GLM_MLA_B12X_LATENT", "1")
os.environ.setdefault("GLM_DSA_SPARSE", "1")
os.environ.setdefault("GLM_MLA_ABSORBED", "0")
os.environ.setdefault("GLM_B12X_DECODE_GRAPH", "1")
os.environ.setdefault("GLM_IDX_DECODE_GRAPH", "1")
os.environ.setdefault("GLM_IDX_SCORE_KERNEL", "1")
os.environ.setdefault("GLM_IDX_SCORE_GRAPH", "1")

import torch
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
# Fixed prompt across all topk values so divergence is attributable to topk
# alone. Deterministic by construction (repeated text body -> exact token IDs).
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def build_input_ids(tokenizer, model, target_len: int) -> torch.Tensor:
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same style.\n\n" + body,
        None,
    )
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def token_stats(token_ids: list[int]) -> dict:
    max_run = cur_run = 0
    prev = None
    for t in token_ids:
        if t == prev:
            cur_run += 1
        else:
            cur_run = 1
            prev = t
        max_run = max(max_run, cur_run)
    return {"n": len(token_ids), "unique": len(set(token_ids)), "max_run": max_run}


def token_match_pct(a: list[int], b: list[int]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / n * 100.0


def first_divergence(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--topk", type=int, required=True,
                    help="DSA indexer topk override (e.g. 2048, 1024, 512)")
    ap.add_argument("--decode", type=int, default=48, help="greedy decode tokens")
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--ref_tokens", type=str, default=None,
                    help="comma-separated reference token IDs (from topk=2048 run) to diff against")
    args = ap.parse_args()

    reserve_per_device = [float(x) for x in args.reserve.split(",")] if "," in args.reserve else float(args.reserve)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.decode + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    t0 = time.time()
    load_kwargs = dict(progressbar=False, autosplit_no_forward=True, reserve_per_device=reserve_per_device,
                       segment_topology_yaml=args.placement_yaml)
    model.load(**load_kwargs)
    load_s = time.time() - t0

    # Override topk on EVERY MLA module post-load / pre-forward.
    mlas = [m for m in model if isinstance(m, MLA)]
    n_changed = 0
    for m in mlas:
        if getattr(m, "glm_indexer_topk", 0) > 0:
            m.glm_indexer_topk = args.topk
            n_changed += 1
    # The b12x decode graph is keyed on width and is lazily built on first
    # sparse decode token, so no graph rebuild needed here (it captures with the
    # overridden width). The decode plan + _b12x_idx are likewise lazy.
    print(f"[topk] set glm_indexer_topk={args.topk} on {n_changed}/{len(mlas)} MLA modules "
          f"(load {load_s:.1f}s)", flush=True)

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}", flush=True)

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=args.max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=args.decode, sampler=GreedySampler())
    gen.enqueue(job)
    last_result = {}
    generated_ids: list[int] = []
    while gen.num_remaining_jobs():
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming":
                last_result = r
                ids = r.get("token_ids")
                if ids is not None:
                    generated_ids.extend(int(t) for t in ids.flatten().tolist())
    torch.cuda.synchronize()

    ttft = last_result.get("time_prefill")
    ttft_ms = ttft * 1000.0 if ttft is not None else None
    prefill_tps = (args.ctx / ttft) if ttft and ttft > 0 else None
    stats = token_stats(generated_ids)

    record = {
        "topk": args.topk,
        "ctx": args.ctx,
        "n_decode": len(generated_ids),
        "token_ids": generated_ids,
        "unique": stats["unique"],
        "max_run": stats["max_run"],
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "prefill_tok_s": round(prefill_tps, 1) if prefill_tps is not None else None,
        "load_s": round(load_s, 1),
    }

    if args.ref_tokens is not None:
        ref = [int(x) for x in args.ref_tokens.split(",") if x.strip()]
        record["token_match_pct_vs_ref"] = round(token_match_pct(generated_ids, ref), 1)
        fd = first_divergence(generated_ids, ref)
        record["first_divergence_idx"] = fd
        # Levenshtein-style edit distance is overkill for a divergence probe;
        # prefix match % + first-divergence index is enough to see the cliff.

    print("\n=== RESULT (JSON) ===")
    print(json.dumps(record))
    print(f"[gen] tokens={stats['n']} unique={stats['unique']} max_run={stats['max_run']}")
    if args.ref_tokens is not None:
        print(f"[diff] match={record.get('token_match_pct_vs_ref')}% "
              f"first_divergence={record.get('first_divergence_idx')} "
              f"(prefix of {min(len(generated_ids), len([int(x) for x in args.ref_tokens.split(',') if x.strip()]))})")
    print(f"[speed] ttft_ms={record['ttft_ms']} prefill_tok_s={record['prefill_tok_s']}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
