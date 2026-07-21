#!/usr/bin/env python
"""
F7_graph Step 1 (de-risk): can we CUDA-graph-capture an SM120 segment's
PREFILL forward (the b12x extend + DSA indexer path) on the mini model?

This is the gating probe for GLM/F7_graph_handover.md §6.2. The decode b12x
kernel is proven graph-capturable (probe_b12x_graph_capture.py), but the prefill
shape is different (seqlen > 1, topk_indices/topk_length vary per chunk, the
CuTeDSL run_unified_prefill JITs on first call). If capture pulls in a host
read or allocation, the whole SM120-segment graphing approach is dead and we'd
pivot to graphing only non-SM120 segments (§7 fallback).

Tests three things, in order of increasing difficulty:
  A. CAPTURE FEASIBILITY: same-input replay is bit-identical to eager
     (tests that run_unified_prefill + indexer are graph-safe: no host reads /
     allocations inside the captured region).
  B. VARYING-x REPLAY: different hidden input x (same cs / shape) produces the
     eager-identical output (tests data-dependent-but-shape-static paths:
     topk_indices values change, topk_length stays the same since cs is fixed).
  C. REPORT: which per-chunk-varying Python ints (cs, _glm_idx_kcache_len)
     would need device-scalar machinery for a real multi-chunk pipeline.

PASS = capture succeeds AND A and B match to atol=1e-2, rtol=1e-2 (the
documented b12x FP8 noise floor). FAIL = capture raises, or output diverges.

Usage (single SM120 GPU):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \\
  GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \\
  GLM_IDX_SCORE_KERNEL=1 GLM_IDX_PREFILL_QUERY_TILE=512 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/probe_f7_prefill_graph.py \\
    -L 4096 --max_chunk 512
"""
from __future__ import annotations
import argparse
import os
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.modules.mla import MLA
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params

MINI_IDX6 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def make_params(seq, cs, generator_cache, alt_rope_freqs):
    """Build a fresh per-chunk params dict (mirrors job.py:_try_prefill_pipeline)."""
    p = {
        "attn_mode": "flash_attn",
        "block_table": seq.block_index_tensor,
        "cache": generator_cache,
        "cache_seqlens": torch.tensor([cs], dtype=torch.int32),
        "recurrent_states": None,
        "indexed_embeddings": None,
        "inv_freq": alt_rope_freqs,
    }
    apply_minimax_m3_env_params(p)
    return p


def _max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def _rel(a, b):
    ref = b.float().abs().mean().item()
    return _max_abs(a, b) / max(ref, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=4096)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve_per_device", type=float, default=8.0)
    args = ap.parse_args()

    print("=" * 74)
    print("F7_graph de-risk probe: SM120 prefill segment CUDA-graph capture")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"ctx        : {args.ctx}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"visible gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("=" * 74)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.max_chunk + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)
    dev = torch.device(model.active_devices[0])
    print(f"[load] done; active devices: {model.active_devices}; dev={dev}")

    mlas = [m for m in model if isinstance(m, MLA)]
    n_extend = sum(1 for m in mlas if getattr(m, "_b12x_extend_wanted", False))
    print(f"[mla] {len(mlas)} MLA modules, {n_extend} with b12x extend ON")
    if n_extend == 0:
        print("\nRESULT: SKIP -- no b12x-extend layers; need GLM_MLA_B12X_EXTEND=1")
        return

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    # We need a Sequence-like object with block_index_tensor for params.
    # Use the Generator/Job to do one real prefill, which allocates pages and
    # populates seq.block_index_tensor. We KEEP a reference to the Job so we can
    # read job.sequences[0] and job.alt_rope_freqs after the job completes (the
    # generator clears its active_jobs list but the Job object itself persists).
    from exllamav3 import Generator, Job
    from exllamav3.generator.sampler import GreedySampler
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=args.max_chunk)
    # Prefill the whole prompt eagerly (one job, sequential chunks) to populate
    # all cache state (paged cache, b12x FP8 cache, indexer K-cache) realistically.
    job = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize(dev)
    print(f"[warmup] eager prefill of {input_ids.shape[1]} tokens done; "
          f"state is now realistic")
    seq = job.sequences[0]
    alt_rope = job.alt_rope_freqs

    # --- Build two distinct chunk inputs at the SAME cs (chunk-shape fixed) ---
    # We test the non-final-segment path: forward_ls over the model's transformer
    # blocks. Embed two different chunks of token ids; both shapes [1, max_chunk, hidden].
    # cs is FIXED (= args.ctx) so topk_length shape/values are identical across A/B;
    # only x (and thus topk_indices VALUES) differ. This isolates "can the graph
    # replay with different data-dependent-but-shape-static inputs".
    chunk_size = args.max_chunk
    # cs_fixed: write the probe chunk at a position whose pages are ALREADY
    # allocated by the warmup prefill (which filled [0, args.ctx)). The chunk
    # writes latent rows [cs_fixed, cs_fixed+chunk_size); those pages must be in
    # the block_table. Pick cs_fixed so cs_fixed+chunk_size <= args.ctx.
    cs_fixed = max(0, args.ctx - chunk_size)
    n_pages_warm = (args.ctx + PAGE - 1) // PAGE
    print(f"[cs] cs_fixed={cs_fixed}; warmup allocated ~{n_pages_warm} pages "
          f"(covers [0,{n_pages_warm * PAGE}))")
    ids_a = input_ids[:, :chunk_size].contiguous()
    # A genuinely different chunk: shifted token window.
    ids_b = input_ids[:, chunk_size:2 * chunk_size].contiguous()
    if ids_b.shape[1] < chunk_size:
        ids_b = torch.cat([ids_b, ids_a[:, :chunk_size - ids_b.shape[1]]], dim=1)

    # Graphing strategy (mirrors _forward_ls_graphed for decode): the Embedding
    # module lives on CPU (prefer_cpu cap) so a CPU->GPU copy inside it CANNOT be
    # captured. Therefore we run the Embedding EAGERLY and capture only the
    # contiguous TransformerBlock slice on the GPU. This is exactly what the real
    # pipeline's per-segment graph will do: embed/norm/lm_head stay eager; only
    # the TransformerBlock run is graphed. The b12x extend + DSA indexer code we
    # want to test lives inside TransformerBlock.attn, so this covers it.
    from exllamav3.modules.transformer import TransformerBlock
    embed_entry = model.fwd_modules[0]  # Embedding (idx=0)
    tb_entries = [e for e in model.fwd_modules if isinstance(e[0], TransformerBlock)]
    layer_start = int(os.environ.get("F7_PROBE_LAYER_START", "0") or "0")
    layer_count = int(os.environ.get("F7_PROBE_N_LAYERS", "0") or "0")
    if layer_start or layer_count:
        layer_end = None if layer_count <= 0 else layer_start + layer_count
        tb_entries = tb_entries[layer_start:layer_end]
    print(f"[slice] embed(eager) + {len(tb_entries)} TransformerBlock(graph)")

    alt_rope = job.alt_rope_freqs
    params_a = make_params(seq, cs_fixed, gen.cache, alt_rope)
    params_b = make_params(seq, cs_fixed, gen.cache, alt_rope)

    # Eager embedding: produce the hidden-state input the graph will consume.
    # The Embedding module has prefer_cpu, so its output is on CPU; the first
    # TransformerBlock's prepare_for_device would move it to GPU. For graphing we
    # need the graph input already on the target GPU, so move it here. This
    # mirrors a non-final segment whose input hidden state arrives on the segment
    # device (after the boundary transfer).
    def embed_eager(ids, params):
        x = model.prepare_inputs(ids, params)
        mod, inst, _ = embed_entry
        params["layer_instance"] = inst
        x = mod.prepare_for_device(x, params)
        x = mod.forward(x, params)
        return x  # [1, chunk_size, hidden] (may be CPU)

    with torch.cuda.device(dev), torch.inference_mode():
        x_a = embed_eager(ids_a, params_a).to(dev).clone()
        x_b = embed_eager(ids_b, params_b).to(dev).clone()
    print(f"[inputs] x_a {tuple(x_a.shape)} {x_a.dtype} dev={x_a.device}")
    print(f"[inputs] x_b {tuple(x_b.shape)} {x_b.dtype} dev={x_b.device}")
    assert x_a.shape == x_b.shape, "A/B chunks must be same shape for one graph"
    assert x_a.is_cuda, "embedded x must be on GPU for graph capture"

    # IMPORTANT: forward_ls mutates MLA layer cache state (b12x FP8 cache writes,
    # indexer K-cache append) as side effects. The side effects are APPEND-ONLY at
    # the same offset (cs_fixed), so eager-then-graphed both overwrite the same
    # slots -> the OUTPUT is determined by x + current attention state, and
    # attention state (the latent read up to cs_fixed) is identical. Re-running
    # with the same x re-packs the same rows -> same output. A is self-consistent.

    # The indexer K-cache (_glm_idx_kcache) is APPEND-ONLY stateful: each forward
    # at cs appends indexer keys at offset _glm_idx_kcache_len, then bumps the
    # length. Re-running at the SAME cs (as this probe does for A/B comparison)
    # would double-append and overflow the buffer. Snapshot the state at
    # cs_fixed, restore before each run so every run starts from the same cache.
    # NOTE: in the real pipeline each chunk has a DIFFERENT cs and the length
    # grows naturally; this restore is ONLY a probe artifact for same-cs replay.
    def _snapshot_side_state():
        snap = {}
        restore_len = cs_fixed + args.max_chunk
        for m in mlas:
            entry = {}
            kc = getattr(m, "_glm_idx_kcache", None)
            if kc is not None:
                entry["idx"] = (kc, m._glm_idx_kcache_len, kc[:m._glm_idx_kcache_len].clone())
            bc = getattr(m, "_b12x_cache", None)
            if bc is not None:
                entry["b12x"] = (bc, bc[:restore_len].clone())
            if entry:
                snap[id(m)] = entry
        return snap

    def _restore_side_state(snap):
        params_a.pop("_glm_dsa_topk", None)
        params_b.pop("_glm_dsa_topk", None)
        for m in mlas:
            entry = snap.get(id(m))
            if not entry:
                continue
            if "idx" in entry:
                _kc, _len, saved = entry["idx"]
                if m._glm_idx_kcache is _kc:
                    m._glm_idx_kcache_len = _len
                    if _len > 0:
                        m._glm_idx_kcache[:_len] = saved
            if "b12x" in entry:
                _bc, saved_b = entry["b12x"]
                if m._b12x_cache is _bc:
                    m._b12x_cache[:saved_b.shape[0]] = saved_b

    with torch.inference_mode():
        snap_state = _snapshot_side_state()
    idx_count = sum(1 for entry in snap_state.values() if "idx" in entry)
    b12x_count = sum(1 for entry in snap_state.values() if "b12x" in entry)
    print(f"[snapshot] side state captured: indexer={idx_count} b12x={b12x_count} MLA layer(s)")

    # _run_tb: run ONLY the TransformerBlock slice (the graphable region). Input
    # is the post-embedding hidden state on GPU; output is the post-blocks hidden.
    def _run_tb(x_in, params):
        for mod, inst, _idx in tb_entries:
            params["layer_instance"] = inst
            x_in = mod.prepare_for_device(x_in, params)
            x_in = mod.forward(x_in, params)
        return x_in

    def _run_entries(entries, x_in, params):
        for mod, inst, _idx in entries:
            params["layer_instance"] = inst
            x_in = mod.prepare_for_device(x_in, params)
            x_in = mod.forward(x_in, params)
        return x_in

    if os.environ.get("F7_PROBE_SPLIT_ONLY", "0") == "1":
        if len(tb_entries) < 2:
            print("\nRESULT: SKIP -- split-only diagnostic needs at least 2 layers")
            _cleanup(model)
            return
        print("\n--- split-only diagnostic: prefix graph replay -> last layer eager (x_a) ---")
        prefix_entries = tb_entries[:-1]
        last_entries = tb_entries[-1:]
        prefix_static_x = torch.empty_like(x_a)

        def _run_prefix_layers(x_in):
            return _run_entries(prefix_entries, x_in, params_a)

        with torch.cuda.device(dev), torch.inference_mode():
            _restore_side_state(snap_state)
            mid_ref = _run_entries(prefix_entries, x_a.clone(), params_a).clone()
            full_ref_split = _run_entries(last_entries, mid_ref.clone(), params_a).clone()

            _restore_side_state(snap_state)
            warm2 = torch.cuda.Stream(device=dev)
            warm2.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(warm2):
                for _ in range(3):
                    _restore_side_state(snap_state)
                    prefix_static_x.copy_(x_a)
                    _run_prefix_layers(prefix_static_x)
            torch.cuda.current_stream(dev).wait_stream(warm2)

            _restore_side_state(snap_state)
            prefix_static_x.copy_(x_a)
            cap2 = torch.cuda.Stream(device=dev)
            cap2.wait_stream(torch.cuda.current_stream(dev))
            prefix_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(prefix_graph, stream=cap2):
                prefix_static_out = _run_prefix_layers(prefix_static_x)
            torch.cuda.current_stream(dev).wait_stream(cap2)

            _restore_side_state(snap_state)
            prefix_static_x.copy_(x_a)
            prefix_graph.replay()
            torch.cuda.synchronize(dev)
            mid_graph = prefix_static_out.clone()
            full_from_mid_graph = _run_entries(last_entries, mid_graph.clone(), params_a).clone()

        mid_max = _max_abs(mid_graph, mid_ref)
        mid_close = torch.allclose(mid_graph.float(), mid_ref.float(), atol=1e-2, rtol=1e-2)
        split_max = _max_abs(full_from_mid_graph, full_ref_split)
        split_close = torch.allclose(
            full_from_mid_graph.float(), full_ref_split.float(), atol=1e-2, rtol=1e-2)
        print(f"[split mid ] prefix graph vs eager: max_abs={mid_max:.4e} "
              f"allclose={mid_close}")
        print(f"[split last] eager last(prefix_graph) vs eager last(prefix_eager): "
              f"max_abs={split_max:.4e} allclose={split_close}")
        print("\n" + "=" * 74)
        print(f"RESULT: {'PASS' if mid_close and split_close else 'FAIL'}")
        _cleanup(model)
        return

    print("\n--- (A) eager reference: TB slice (x_a) ---")
    with torch.cuda.device(dev), torch.inference_mode():
        _restore_side_state(snap_state)
        # TransformerBlock.forward mutates its residual input in place. Keep the
        # embedded probe input pristine so graph replay starts from the same x.
        ref_a = _run_tb(x_a.clone(), params_a)
    ref_a = ref_a.clone()
    print(f"[ref_a] out {tuple(ref_a.shape)} mean={ref_a.float().mean().item():.4f} "
          f"absmax={ref_a.float().abs().max().item():.4f}")

    # --- Attempt graph capture of the TransformerBlock slice on a static input ---
    static_x = torch.empty_like(x_a)

    def _run_layers(x_in):
        # Graphed body = TransformerBlock slice only (embed/epilog stay eager).
        return _run_tb(x_in, params_a)

    # Warm up on a side stream (JIT-compile run_unified_prefill, cuBLAS algo
    # selection, BC_*MLP internal capture if any). Re-copy x each iter because
    # the residual adds mutate static_x in place.
    print("\n--- warmup on side stream (JIT/cublas/BC) ---")
    with torch.cuda.device(dev), torch.inference_mode():
        warm = torch.cuda.Stream(device=dev)
        warm.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(warm):
            for _ in range(3):
                _restore_side_state(snap_state)
                static_x.copy_(x_a)
                _run_layers(static_x)
        torch.cuda.current_stream(dev).wait_stream(warm)
        print("[warmup] done")

    # Capture
    print("\n--- capturing graph ---")
    try:
        with torch.cuda.device(dev), torch.inference_mode():
            _restore_side_state(snap_state)
            static_x.copy_(x_a)
            cap = torch.cuda.Stream(device=dev)
            cap.wait_stream(torch.cuda.current_stream(dev))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap):
                static_out = _run_layers(static_x)
            torch.cuda.current_stream(dev).wait_stream(cap)
    except Exception as e:
        msg = str(e)
        print(f"\nRESULT: FAIL -- graph capture raised: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        # Diagnose the common capture-hostile causes so the next step is clear.
        if "Cannot copy between CPU and CUDA tensors" in msg or "pinned" in msg:
            print("\n[diagnosis] CPU<->CUDA copy during capture. Root causes known:")
            print("  - block_sparse_mlp.py:883 `expert_count.tolist()` (D2H sync) in the")
            print("    routed-MoE prefill path (bsz>1). The per-expert Python loop at")
            print("    :929 (`for expert_idx in range(num_ex)`) is data-dependent on these")
            print("    host ints, so the whole MoE prefill MLP is capture-hostile.")
            print("  - The bsz1 decode path (:1076 bc.run_bsz1) IS capture-safe; prefill is not.")
            print("  => Per-segment PREFILL graphs require a graph-safe MoE prefill kernel")
            print("     (a single fused launch taking expert_count as a GPU tensor, with no")
            print("     Python expert loop). That is NEW kernel work, not a wiring task.")
        elif "Inplace update to inference tensor" in msg:
            print("\n[diagnosis] inference-mode tensor mutated outside InferenceMode.")
        _cleanup(model)
        return
    print("[capture] torch.cuda.graph captured OK")

    # --- Test A: same-input replay ---
    print("\n--- (A) graph replay with same x_a ---")
    with torch.cuda.device(dev), torch.inference_mode():
        _restore_side_state(snap_state)
        static_x.copy_(x_a)
        graph.replay()
        torch.cuda.synchronize(dev)
        out_a = static_out.clone()
    maxdiff_a = _max_abs(out_a, ref_a)
    rel_a = _rel(out_a, ref_a)
    close_a = torch.allclose(out_a.float(), ref_a.float(), atol=1e-2, rtol=1e-2)
    print(f"[A same-x ] max_abs={maxdiff_a:.4e}  rel={rel_a:.4e}  "
          f"allclose(1e-2,1e-2)={close_a}")

    # --- Test B: varying-x replay (different hidden input, same cs/shape) ---
    # First get the eager reference for x_b.
    print("\n--- (B) eager reference: TB slice (x_b) ---")
    with torch.cuda.device(dev), torch.inference_mode():
        _restore_side_state(snap_state)
        # Same in-place residual caveat as A: don't let eager reference mutate
        # the graph replay input.
        ref_b = _run_tb(x_b.clone(), params_b)
    ref_b = ref_b.clone()
    print(f"[ref_b] out {tuple(ref_b.shape)} mean={ref_b.float().mean().item():.4f} "
          f"absmax={ref_b.float().abs().max().item():.4f}")

    print("--- (B) graph replay with different x_b (same cs/shape) ---")
    with torch.cuda.device(dev), torch.inference_mode():
        _restore_side_state(snap_state)
        static_x.copy_(x_b)
        graph.replay()
        torch.cuda.synchronize(dev)
        out_b = static_out.clone()
    maxdiff_b = _max_abs(out_b, ref_b)
    rel_b = _rel(out_b, ref_b)
    close_b = torch.allclose(out_b.float(), ref_b.float(), atol=1e-2, rtol=1e-2)
    print(f"[B diff-x ] max_abs={maxdiff_b:.4e}  rel={rel_b:.4e}  "
          f"allclose(1e-2,1e-2)={close_b}")

    # --- Verdict ---
    print("\n" + "=" * 74)
    ok = close_a and close_b
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    print(f"  A (same-x replay):    allclose={close_a}  max_abs={maxdiff_a:.4e}")
    print(f"  B (diff-x replay):    allclose={close_b}  max_abs={maxdiff_b:.4e}")
    if ok:
        print("  -> SM120 prefill segment (b12x extend + indexer) is graph-capturable")
        print("     and replays bit-identical (within FP8 noise) for same + different x.")
        print("     Next: handle per-chunk-varying cs / idx_kcache_len via device scalars")
        print("     and wire into prefill_segmented_pipeline (§5).")
    else:
        if not close_a:
            print("  -> same-input replay diverged: capture pulled in a stale value or")
            print("     the kernel is not cleanly capturable. Diagnose before proceeding.")
        elif not close_b:
            print("  -> different-x replay diverged: a data-dependent path baked the")
            print("     capture-time value. Likely cs / idx_kcache_len Python ints.")
            print("     Fix: mirror _decode_graph_set_cs (device scalar) for prefill.")

    if os.environ.get("F7_PROBE_SKIP_SPEED", "0") == "1":
        return
    # --- Quick speed sanity ---
    print("\n--- speed sanity (200 replays vs 200 eager) ---")
    N = 200
    with torch.cuda.device(dev), torch.inference_mode():
        static_x.copy_(x_a)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(N):
            graph.replay()
        torch.cuda.synchronize(dev)
        dt_graph = (time.perf_counter() - t0) / N * 1e6

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(N):
            _restore_side_state(snap_state)
            static_x.copy_(x_a)
            _run_layers(static_x)
        torch.cuda.synchronize(dev)
        dt_eager = (time.perf_counter() - t0) / N * 1e6
    print(f"[speed] per-call: eager={dt_eager:.1f} us  graph-replay={dt_graph:.1f} us  "
          f"-> {dt_eager / max(dt_graph, 1e-9):.2f}x")

    _cleanup(model)


def _cleanup(model):
    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
