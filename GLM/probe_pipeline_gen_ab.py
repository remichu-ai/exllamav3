#!/usr/bin/env python3
"""
F7 prefill-pipeline generation A/B probe.

Isolates the "pipeline greedy generation collapses into a `=` run while
teacher-forced NLL matches eager" symptom (see the 2026-07-10 23:50 .. 00:04
experiment_result.md entries).

The R2 gate could only show that:
  - teacher-forced NLL from a pipeline prefill matches eager (KV is
    statistically equivalent), and
  - greedy generation *through the Generator/Job path* collapses.

That leaves the load-bearing question unanswered: is the collapse caused by
Generator/Job prefill bookkeeping, or is it inherent to pipeline-vs-sequential
prefill numerics under an identical decode loop?

This probe answers it directly. In ONE loaded process it runs, per context
offset:

  arm seq0   : sequential prefill (model.prefill per chunk) + manual greedy
  arm seq1   : sequential prefill again + manual greedy   (determinism floor)
  arm pipe   : model.prefill_pipeline + manual greedy      (candidate)

All three arms use the SAME manual argmax-fed decode loop (model.forward,
last_tokens_only=1) and the SAME cache, reset between arms. So:

  * seq0 vs seq1 divergence  = atomic-MoE / nondeterminism noise floor.
  * seq0 vs pipe divergence  = attributable purely to the prefill path
                               (Generator/Job is entirely out of the picture).

It also records the first-decode-token logits for each arm so we can see
whether the very first sampled token already differs and by how much
(max abs logit delta), which localizes the difference to the last prompt
position's hidden state rather than to accumulating decode drift.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch

# Reuse the R2 harness helpers so model load / sparse config / fixture / reset
# are byte-for-byte identical to the gate the collapse was measured on.
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params

import GLM.quality_gate_r2 as r2


def generation_metrics(token_ids, tokenizer):
    text = tokenizer.decode(torch.tensor(token_ids, dtype=torch.long)) if token_ids else ""
    m = r2.generation_metrics(token_ids, text)
    m["text"] = text
    return m


@torch.inference_mode()
def manual_greedy(
    model: Model,
    tokenizer: Tokenizer,
    cache: Cache,
    block_table: torch.Tensor,
    corpus_ids: torch.Tensor,
    context_tokens: int,
    gen_tokens: int,
):
    """Argmax-fed greedy decode starting from the last prompt token.

    Mirrors run_teacher_forced's decode loop exactly, except the previously
    sampled token (not the ground-truth token) is fed back. Prefill of
    [0, context_tokens-1) must already be done by the caller.
    """
    ids = []
    first_logits_row = None
    # Decode step 0 feeds the last prompt token at position context_tokens-1.
    input_token = int(corpus_ids[context_tokens - 1].item())
    pos = context_tokens - 1
    for step in range(gen_tokens):
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
            "last_tokens_only": 1,
        }
        apply_minimax_m3_env_params(params)
        logits = model.forward(
            torch.tensor([[input_token]], dtype=torch.long), params
        )[:, -1, :]
        if step == 0:
            # Keep a cheap fingerprint of the first-token logits so arms can be
            # compared without serializing the whole vocab.
            row = logits[0].float()
            first_logits_row = {
                "argmax": int(row.argmax().item()),
                "max": float(row.max().item()),
                "top1_val": float(row.max().item()),
                "sum": float(row.sum().item()),
                "l2": float(row.norm().item()),
                "row": row.detach().to("cpu"),
            }
        nxt = int(logits.argmax(dim=-1).item())
        ids.append(nxt)
        input_token = nxt
        pos += 1
    return ids, first_logits_row


@torch.inference_mode()
def prefill_ctx(model, cache, block_table, prompt_ids, max_chunk, pipeline: bool):
    """Prefill [0, prompt_end) with either the sequential or pipeline path."""
    prev = os.environ.get("GLM_PREFILL_PIPELINE")
    os.environ["GLM_PREFILL_PIPELINE"] = "1" if pipeline else "0"
    try:
        t0 = time.perf_counter()
        r2.prefill_teacher_context(model, cache, block_table, prompt_ids, max_chunk)
        torch.cuda.synchronize()
        return time.perf_counter() - t0
    finally:
        if prev is None:
            os.environ.pop("GLM_PREFILL_PIPELINE", None)
        else:
            os.environ["GLM_PREFILL_PIPELINE"] = prev


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def run_arm(model, tokenizer, cache, block_table, corpus_ids, ctx, gen, max_chunk,
            pipeline: bool, label: str):
    r2.reset_runtime_state(model)
    prompt_ids = corpus_ids[:ctx].unsqueeze(0)
    prefill_s = prefill_ctx(model, cache, block_table, prompt_ids, max_chunk, pipeline)
    ids, first = manual_greedy(model, tokenizer, cache, block_table, corpus_ids, ctx, gen)
    m = generation_metrics(ids, tokenizer)
    print(
        f"[{label}] pipeline={pipeline} prefill={ (ctx-1)/prefill_s:.1f} tok/s "
        f"d4={m['distinct_4']:.3f} d8={m['distinct_8']:.3f} uniq={m['unique_tokens']} "
        f"maxrun={m['max_identical_token_run']} first_tok={ids[0]}",
        flush=True,
    )
    return {"label": label, "pipeline": pipeline, "ids": ids, "metrics": m,
            "prefill_seconds": prefill_s, "first": first}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("-m", "--model-dir", default=r2.DEFAULT_MODEL)
    ap.add_argument("--context-tokens", type=int, default=65536)
    ap.add_argument("--gen-tokens", type=int, default=192)
    ap.add_argument("--offsets", default="0",
                    help="comma-separated corpus start offsets for the ctx window")
    ap.add_argument("--max-chunk", type=int, default=2048)
    ap.add_argument("--reserve", default="8,8,4,1.5,2")
    ap.add_argument("--placement-yaml", default=r2.DEFAULT_PLACEMENT)
    ap.add_argument("--tensor-p", action="store_true")
    ap.add_argument("--tp-backend", choices=("native", "nccl", "b12x_oneshot"),
                    default="native")
    args = ap.parse_args()

    offsets = [int(x) for x in args.offsets.split(",")]
    ctx = args.context_tokens
    gen = args.gen_tokens

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    # The offset only indexes into the corpus for prompt content; every arm
    # prefills into cache positions [0, ctx). Cache size must NOT include the
    # offset (doing so OOMs at large offsets).
    cache_tokens = r2.round_page(ctx + gen + 2 * r2.PAGE)
    cache = Cache(model, max_num_tokens=cache_tokens,
                  layer_type=CacheLayer_fp16, max_batch_size=1)
    reserve = r2.parse_reserve(args.reserve)
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=reserve,
               segment_topology_yaml=args.placement_yaml,
               tensor_p=args.tensor_p, tp_backend=args.tp_backend)
    tokenizer = Tokenizer.from_config(config)
    r2.configure_sparse_modules(model)
    corpus_ids = r2.load_corpus_ids(tokenizer)
    block_table = r2.make_block_table(cache_tokens)

    all_results = []
    for off in offsets:
        window = corpus_ids[off: off + ctx]
        if window.numel() < ctx:
            print(f"[skip] offset {off}: not enough corpus tokens", flush=True)
            continue
        seq0 = run_arm(model, tokenizer, cache, block_table, window, ctx, gen,
                       args.max_chunk, pipeline=False, label=f"off{off}/seq0")
        seq1 = run_arm(model, tokenizer, cache, block_table, window, ctx, gen,
                       args.max_chunk, pipeline=False, label=f"off{off}/seq1")
        pipe = run_arm(model, tokenizer, cache, block_table, window, ctx, gen,
                       args.max_chunk, pipeline=True, label=f"off{off}/pipe")

        # First-token logit deltas: max abs elementwise delta on the vocab row.
        def logit_delta(a, b):
            ra, rb = a["first"]["row"], b["first"]["row"]
            return float((ra - rb).abs().max().item())

        div_seq = first_divergence(seq0["ids"], seq1["ids"])
        div_pipe = first_divergence(seq0["ids"], pipe["ids"])
        summary = {
            "offset": off,
            "seq0_vs_seq1_first_div": div_seq,
            "seq0_vs_pipe_first_div": div_pipe,
            "seq0_vs_seq1_first_logit_maxabs": logit_delta(seq0, seq1),
            "seq0_vs_pipe_first_logit_maxabs": logit_delta(seq0, pipe),
            "seq0_first_argmax": seq0["first"]["argmax"],
            "seq1_first_argmax": seq1["first"]["argmax"],
            "pipe_first_argmax": pipe["first"]["argmax"],
            "seq0_maxrun": seq0["metrics"]["max_identical_token_run"],
            "seq1_maxrun": seq1["metrics"]["max_identical_token_run"],
            "pipe_maxrun": pipe["metrics"]["max_identical_token_run"],
            "seq0_d4": seq0["metrics"]["distinct_4"],
            "seq1_d4": seq1["metrics"]["distinct_4"],
            "pipe_d4": pipe["metrics"]["distinct_4"],
        }
        print(f"[off{off}] seq0~seq1 diverge@{div_seq} (logitΔ={summary['seq0_vs_seq1_first_logit_maxabs']:.4g})  "
              f"seq0~pipe diverge@{div_pipe} (logitΔ={summary['seq0_vs_pipe_first_logit_maxabs']:.4g})  "
              f"maxrun seq0={summary['seq0_maxrun']} seq1={summary['seq1_maxrun']} "
              f"pipe={summary['pipe_maxrun']}", flush=True)
        all_results.append({"summary": summary,
                            "seq0": _strip(seq0), "seq1": _strip(seq1),
                            "pipe": _strip(pipe)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "context_tokens": ctx, "gen_tokens": gen, "offsets": offsets,
        "model_dir": str(Path(args.model_dir).resolve()),
        "environment": {k: os.environ.get(k, "0") for k in r2.ENV_KEYS},
        "results": all_results,
    }, indent=2))
    print(f"artifact={args.output}", flush=True)
    try:
        model.unload()
    except Exception:
        pass


def _strip(arm):
    m = dict(arm["metrics"])
    first = {k: v for k, v in arm["first"].items() if k != "row"}
    return {"label": arm["label"], "pipeline": arm["pipeline"],
            "ids": arm["ids"], "metrics": m,
            "prefill_seconds": arm["prefill_seconds"], "first": first}


if __name__ == "__main__":
    raise SystemExit(main())
