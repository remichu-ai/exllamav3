#!/usr/bin/env python
"""
GLM-5.2 Phase 3 Step 3 — CUDA-graph FEASIBILITY probe for the b12x sparse MLA
decode region.

The nsys/torch.profiler verdict (2026-06-25): the per-layer decode dispatch is
~376 us/layer INSIDE the b12x custom ops (cute-DSL from_dlpack + arg build for
grid + merge), which Python-memoization cannot touch. Only CUDA-graph capture
can collapse it. This probe answers the gating question BEFORE any wiring:

  *Can torch.cuda.graph capture run_unified_decode (grid + merge custom ops),
   and does replay produce bit-identical output to the non-graph op when the
   per-token inputs (q, selected_indices, active length) are updated in place
   at fixed addresses?*

Minimodel, single SM120 GPU. We load the model, warmup-decode a few tokens so
the FP8 cache / indices buffer are populated and the cute kernel is JIT-compiled,
then for the first sparse MLA layer we:
  1. run run_unified_decode NON-graph twice (two different q / idx sets) -> refs.
  2. capture a torch.cuda.graph around run_unified_decode on static buffers.
  3. replay the graph with the SAME inputs and with DIFFERENT inputs, clone the
     static output each time, and compare to the non-graph refs.

PASS = graph capture succeeds AND both replays match non-graph to the bit
(exact equal). FAIL = capture raises, or output diverges.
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
    ap.add_argument("--warm", type=int, default=6)
    ap.add_argument("--reserve_per_device", type=float, default=4.0)
    args = ap.parse_args()

    print("=" * 70)
    print(f"visible: {torch.cuda.device_count()} GPU(s); dev0 = "
          f"{torch.cuda.get_device_name(0)}")
    print("=" * 70)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.warm + 8 + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)

    mlas = [m for m in model if isinstance(m, MLA)]
    spr = [m for m in mlas if m._b12x_sparse_decode()]
    print(f"[mla] {len(mlas)} MLA modules, {len(spr)} sparse-decode")
    assert spr, "no sparse-decode layers; need GLM_DSA_SPARSE=1 + idx6 checkpoint"
    layer = spr[0]
    print(f"[layer] using layer_idx={layer.layer_idx} on device {layer.device}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)

    # Warmup decode so the FP8 cache + indices buffer populate and the cute
    # kernel JIT-compiles. We do NOT need real per-token q for the graph test --
    # any valid bf16 q of shape [1,H,576] exercises the grid+merge path; the
    # correctness check is graph-vs-non-graph BIT-IDENTICAL on the SAME inputs.
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=args.warm, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()

    dev = torch.device(layer.device)
    H = layer._b12x_idx.shape[0]  # rows
    # q_all shape = [rows, heads, head_dim]; rows==1, heads==H, head_dim==576
    # Derive heads from the latent query dim config instead of idx rows (idx is [1,topk])
    topk = layer._b12x_idx.shape[1]
    n_heads = layer.num_heads
    head_dim = 576
    print(f"[shape] rows=1 heads={n_heads} head_dim={head_dim} topk={topk} "
          f"cache_rows=up to {args.ctx + args.warm}")

    # current L after warmup decode = ctx + warm tokens
    L = args.ctx + args.warm
    k_sel = min(topk, L)

    # --- static input buffers (fixed addresses for graph replay) ---
    static_q = torch.zeros(1, n_heads, head_dim, dtype=torch.bfloat16, device=dev)
    # real-ish indices: use the layer's current selection + a permuted variant
    idx_base = layer._b12x_idx.clone()
    perm = torch.randperm(L, device=dev)[:topk].to(torch.int32).view(1, topk)
    idx_a = idx_base.contiguous()
    idx_b = perm
    # OWNED static buffers (fixed addresses for graph capture/replay). We avoid
    # writing layer._b12x_idx directly here because it is an inference-mode tensor
    # (in real decode the indexer writes it inside forward's inference mode).
    static_q = torch.zeros(1, n_heads, head_dim, dtype=torch.bfloat16, device=dev)
    static_idx = torch.zeros(1, topk, dtype=torch.int32, device=dev)
    static_active = torch.tensor([k_sel], dtype=torch.int32, device=dev)

    # two distinct query tensors
    torch.manual_seed(0)
    q_a = torch.randn(1, n_heads, head_dim, dtype=torch.bfloat16, device=dev)
    q_b = torch.randn(1, n_heads, head_dim, dtype=torch.bfloat16, device=dev)

    sm_scale = layer.sm_scale
    cache_buf = layer._b12x_cache

    from b12x.attention.mla.kernel import run_unified_decode

    def run(q, idx, active):
        binding = layer._b12x_plan.bind(
            scratch=layer._b12x_storage, q=q, selected_indices=idx,
            cache_seqlens_int32=active, nsa_cache_seqlens_int32=active)
        return run_unified_decode(
            q_all=q, swa_k_cache=cache_buf, swa_indices=idx,
            swa_topk_lengths=active, workspace=binding.scratch,
            sm_scale=sm_scale, swa_page_size=64, forced_num_splits=1)

    # --- non-graph references (clone outputs; they alias workspace.output_buffer) ---
    ref_a = run(q_a, idx_a, static_active).clone()
    ref_b = run(q_b, idx_b, static_active).clone()
    print(f"[ref] ref_a {tuple(ref_a.shape)} {ref_a.dtype}; "
          f"ref_b mean={ref_b.float().mean().item():.4f}")

    # --- attempt CUDA-graph capture on static buffers ---
    static_q.copy_(q_a)
    static_idx.copy_(idx_a)

    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = run(static_q, static_idx, static_active)
    torch.cuda.current_stream(dev).wait_stream(side)
    print("[capture] warmup launches on side stream done")

    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pv_g = run(static_q, static_idx, static_active)
    except Exception as e:
        print(f"\nRESULT: FAIL -- graph capture raised: {type(e).__name__}: {e}")
        _cleanup(model)
        return

    print("[capture] torch.cuda.graph captured OK")

    # --- replay A (same inputs as capture) ---
    static_q.copy_(q_a)
    static_idx.copy_(idx_a)
    static_active.copy_(torch.tensor([k_sel], device=dev))
    graph.replay()
    torch.cuda.synchronize(dev)
    out_a = pv_g.clone()
    eq_a = torch.equal(out_a, ref_a)
    maxdiff_a = (out_a.float() - ref_a.float()).abs().max().item()

    # --- replay B (DIFFERENT q + different idx, same active) ---
    static_q.copy_(q_b)
    static_idx.copy_(idx_b)
    graph.replay()
    torch.cuda.synchronize(dev)
    out_b = pv_g.clone()
    eq_b = torch.equal(out_b, ref_b)
    maxdiff_b = (out_b.float() - ref_b.float()).abs().max().item()

    print(f"\n[replay A] exact_equal={eq_a}  max_abs_diff={maxdiff_a:.6g}")
    print(f"[replay B] exact_equal={eq_b}  max_abs_diff={maxdiff_b:.6g} "
          f"(different q + different indices)")

    ok = eq_a and eq_b
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'} -- "
          f"b12x decode region is {'graph-capturable + bit-identical on replay'
          if ok else 'NOT cleanly graph-capturable / diverges'}")

    # --- quick speed sanity: graph replay vs non-graph dispatch, 200 iters ---
    N = 200
    static_q.copy_(q_a); static_idx.copy_(idx_a)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(N):
        graph.replay()
    torch.cuda.synchronize(dev)
    dt_graph = (time.perf_counter() - t0) / N * 1e6

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(N):
        _ = run(q_a, idx_a, static_active)
    torch.cuda.synchronize(dev)
    dt_nongraph = (time.perf_counter() - t0) / N * 1e6
    print(f"[speed] per-call: non-graph={dt_nongraph:.1f} us  graph-replay={dt_graph:.1f} us  "
          f"-> {dt_nongraph/max(dt_graph,1e-9):.2f}x fewer/equal")

    _cleanup(model)


def _cleanup(model):
    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
