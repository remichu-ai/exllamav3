#!/usr/bin/env python
"""D5 Step 2: prototype per-segment CUDA graph for decode on the mini model.

Validates that graph-capturing the transformer-layer loop of one ls segment:
  1. Produces BIT-IDENTICAL greedy token IDs vs the eager path (correctness gate).
  2. Speeds up decode (the go/no-go signal).

Runs on the mini model (4 layers, 1 GPU = 1 segment) for the fastest possible
iteration. Tests both a fixed-length bucket and a stream that crosses bucket
boundaries (L growing through powers of 2).

Usage (single GPU):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_DSA_SPARSE=0 GLM_MLA_ABSORBED=0 \
  GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/probe_decode_segment_graph.py \
    -L 4096 --n_warm 4 --n_meas 64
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

MINI_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256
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


def run_decode(model, tokenizer, cache, mlas, input_ids, n_warm, n_meas,
               use_graph: bool, max_chunk: int):
    """Run a greedy decode and return (gen_ids, per_token_wall_ms_list)."""
    if use_graph:
        os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
        os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1"
    else:
        os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
        os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"
    # Force dense BF16 latent decode (no b12x, no sparse).
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False

    total_new = n_warm + n_meas
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen.enqueue(job)

    gen_ids = []
    timed = []
    n_decoded = 0
    while gen.num_remaining_jobs():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = gen.iterate()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    k = ids.shape[-1]
                    gen_ids.extend(ids.reshape(-1).tolist())
                    n_decoded += k
                    if n_decoded > n_warm:
                        timed.append(dt / k * 1000.0)  # ms
    return gen_ids, timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--n_warm", type=int, default=4)
    ap.add_argument("--n_meas", type=int, default=64)
    ap.add_argument("--max_chunk", type=int, default=512)
    args = ap.parse_args()

    # Ensure dense latent decode config.
    os.environ.setdefault("GLM_MLA_MODE", "latent")
    os.environ["GLM_DSA_SPARSE"] = "0"
    os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
    os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"
    os.environ["GLM_MLA_DECODE_GRAPH"] = "0"  # start eager

    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"ctx/warm/meas: {args.ctx}/{args.n_warm}/{args.n_meas}")
    print(f"visible gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("=" * 74)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.n_warm + args.n_meas + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    t0 = time.time()
    model.load(progressbar=False, autosplit_no_forward=True)
    print(f"[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    print(f"[mla] {len(mlas)} modules")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    # --- Run eager (baseline) ---
    print("\n--- EAGER (baseline) ---")
    eager_ids, eager_timed = run_decode(
        model, tokenizer, cache, mlas, input_ids,
        args.n_warm, args.n_meas, use_graph=False, max_chunk=args.max_chunk)
    eager_mean_ms = sum(eager_timed) / len(eager_timed) if eager_timed else float("nan")
    eager_tps = 1000.0 / eager_mean_ms if eager_mean_ms == eager_mean_ms else float("nan")
    print(f"  decode={eager_tps:.2f} tok/s  wall={eager_mean_ms:.2f} ms/tok")
    print(f"  gen_ids[:20]={eager_ids[:20]}")
    print(f"  unique={len(set(eager_ids))} max_run={_max_run(eager_ids)}")

    # Reset graph state between runs (clear any captured graphs).
    _clear_graph_state(model)

    # --- Run graphed ---
    print("\n--- GRAPHED (GLM_MLA_DECODE_GRAPH=1) ---")
    graph_ids, graph_timed = run_decode(
        model, tokenizer, cache, mlas, input_ids,
        args.n_warm, args.n_meas, use_graph=True, max_chunk=args.max_chunk)
    graph_mean_ms = sum(graph_timed) / len(graph_timed) if graph_timed else float("nan")
    graph_tps = 1000.0 / graph_mean_ms if graph_mean_ms == graph_mean_ms else float("nan")
    print(f"  decode={graph_tps:.2f} tok/s  wall={graph_mean_ms:.2f} ms/tok")
    print(f"  gen_ids[:20]={graph_ids[:20]}")
    print(f"  unique={len(set(graph_ids))} max_run={_max_run(graph_ids)}")

    # --- Correctness comparison ---
    print("\n" + "=" * 74)
    print("CORRECTNESS GATE")
    print("=" * 74)
    n = min(len(eager_ids), len(graph_ids))
    diverge = next((i for i in range(n) if eager_ids[i] != graph_ids[i]), None)
    if diverge is None and len(eager_ids) != len(graph_ids):
        diverge = n
    if diverge is None:
        print(f"  PASS: {n} tokens bit-identical to eager path")
    else:
        print(f"  FAIL: diverged at token {diverge}")
        print(f"    eager[:{diverge}+8]  = {eager_ids[diverge:diverge+8]}")
        print(f"    graph[:{diverge}+8]  = {graph_ids[diverge:diverge+8]}")

    # --- Speed comparison ---
    print("\n" + "=" * 74)
    print("SPEED")
    print("=" * 74)
    speedup = eager_mean_ms / graph_mean_ms if graph_mean_ms == graph_mean_ms else float("nan")
    print(f"  eager : {eager_tps:.2f} tok/s  ({eager_mean_ms:.2f} ms/tok)")
    print(f"  graph : {graph_tps:.2f} tok/s  ({graph_mean_ms:.2f} ms/tok)")
    print(f"  speedup: {speedup:.3f}x  ({graph_tps/eager_tps:.3f}x tok/s)")

    # --- Bucket-boundary test: decode across multiple buckets ---
    # Start at a short context so decode crosses several bucket widths.
    short_ctx = min(1024, args.ctx)
    short_ids = build_input_ids(tokenizer, model, short_ctx)
    total_decode = 32  # enough to cross at least one bucket at short ctx
    print(f"\n--- BUCKET CROSSING TEST (ctx={short_ctx}, decode={total_decode}) ---")

    _clear_graph_state(model)
    os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
    eager_ids2, _ = run_decode(model, tokenizer, cache, mlas, short_ids,
                               4, total_decode, use_graph=False, max_chunk=args.max_chunk)
    _clear_graph_state(model)
    os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
    graph_ids2, _ = run_decode(model, tokenizer, cache, mlas, short_ids,
                               4, total_decode, use_graph=True, max_chunk=args.max_chunk)
    n2 = min(len(eager_ids2), len(graph_ids2))
    diverge2 = next((i for i in range(n2) if eager_ids2[i] != graph_ids2[i]), None)
    if diverge2 is None and len(eager_ids2) != len(graph_ids2):
        diverge2 = n2
    if diverge2 is None:
        print(f"  PASS: {n2} tokens bit-identical across bucket boundaries")
    else:
        print(f"  FAIL: diverged at token {diverge2}")
        print(f"    eager[:{diverge2}+8]  = {eager_ids2[diverge2:diverge2+8]}")
        print(f"    graph[:{diverge2}+8]  = {graph_ids2[diverge2:diverge2+8]}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


def _max_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for t in ids:
        cur = cur + 1 if t == last else 1
        best = max(best, cur)
        last = t
    return best


def _clear_graph_state(model):
    """Clear any per-segment graph state attributes set by _forward_ls_graphed."""
    for attr in list(model.__dict__):
        if attr.startswith("_ls_graph_"):
            delattr(model, attr)


if __name__ == "__main__":
    main()
