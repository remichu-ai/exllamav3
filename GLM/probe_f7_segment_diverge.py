#!/usr/bin/env python
"""
F7 full-model per-segment divergence probe: compare graph replay hidden states
vs eager at each segment boundary to pinpoint where graph replay first diverges.
"""
import argparse, os, sys, torch
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params

MODEL_DIR = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MODEL_DIR)
    ap.add_argument("-L", "--ctx", type=int, default=2048)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    reserve = [float(v) for v in args.reserve.split(",")]

    print("=" * 74)
    print("F7 per-segment divergence probe (graph vs eager)")
    print("=" * 74)
    print(f"model:   {args.model_dir}")
    print(f"L:       {args.ctx}")
    print(f"chunk:   {args.max_chunk}")
    print(f"reserve: {reserve}")
    print(f"visible: {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print()

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + 6 * args.max_chunk + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    # F7 flags for graph pipeline
    os.environ.setdefault("GLM_PREFILL_PIPELINE", "1")
    os.environ.setdefault("GLM_MLA_MODE", "latent")
    os.environ.setdefault("GLM_MLA_B12X_LATENT", "1")
    os.environ.setdefault("GLM_MLA_B12X_EXTEND", "1")
    os.environ.setdefault("GLM_DSA_SPARSE", "1")
    os.environ.setdefault("GLM_MLA_ABSORBED", "0")
    os.environ.setdefault("GLM_B12X_DECODE_GRAPH", "1")
    os.environ.setdefault("GLM_IDX_DECODE_GRAPH", "1")
    os.environ.setdefault("GLM_IDX_SCORE_KERNEL", "1")
    os.environ.setdefault("GLM_IDX_SCORE_GRAPH", "1")
    os.environ.setdefault("GLM_IDX_PREFILL_QUERY_TILE", "512")

    model.load(
        progressbar=False,
        segment_topology_yaml=args.placement_yaml if os.path.exists(args.placement_yaml) else None,
        tensor_p=args.placement_yaml is not None,
        autosplit_no_forward=True,
        reserve_per_device=reserve,
    )

    # Collect segment info
    segments = model.segments
    num_segs = len(segments)
    last_i = num_segs - 1

    print(f"[load] segments={num_segs}")
    for s, seg in enumerate(segments):
        devs = [torch.cuda.get_device_name(d) for d in seg.devices]
        print(f"  [s={s}] {seg.name}: layers={seg.layers} devices={devs} is_last={seg.is_last}")

    tok = Tokenizer.from_config(config)
    prompt_base = "The quick brown fox jumps over the lazy dog. " * 32
    all_ids = tok.encode(prompt_base, encode_special_tokens=True)
    input_ids = all_ids[:, :args.ctx].contiguous()
    print(f"[prompt] {input_ids.shape[1]} tokens")

    # Warmup: one full prefill to populate caches
    torch.manual_seed(args.seed)
    os.environ.pop("GLM_PREFILL_PIPELINE_GRAPH", None)
    gen = Generator(model=model, cache=cache, tokenizer=tok, max_chunk_size=args.max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()
    seq = job.sequences[0]
    print("[warmup] eager pipeline prefill done\n")

    # Pick a chunk at the end of the prefill (cs > 0 ensures non-empty kcache)
    cs_test = max(0, args.ctx - args.max_chunk)
    ids_chunk = input_ids[:, cs_test:cs_test + args.max_chunk].contiguous()
    print(f"[test] chunk cs={cs_test} ids={ids_chunk.shape}")

    # --- EAGER run ---
    os.environ.pop("GLM_PREFILL_PIPELINE_GRAPH", None)
    os.environ["GLM_PREFILL_PIPELINE"] = "0"  # force single-GPU non-pipelined for comparison

    # Get segment placement: use the first device in each segment
    seg_devs = [torch.device(seg.devices[0]) for seg in segments]

    # Actually, for per-segment comparison, run the PIPELINED eager (graph=off)
    os.environ["GLM_PREFILL_PIPELINE"] = "1"
    os.environ.pop("GLM_PREFILL_PIPELINE_GRAPH", None)

    # We need a clean cache for the test. Re-create.
    del gen, cache
    torch.cuda.empty_cache()
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    gen = Generator(model=model, cache=cache, tokenizer=tok, max_chunk_size=args.max_chunk)

    # Prefill up to cs_test (using non-pipelined to avoid overhead)
    os.environ["GLM_PREFILL_PIPELINE"] = "0"
    prefix_ids = input_ids[:, :cs_test].contiguous()
    if cs_test > 0:
        job = Job(input_ids=prefix_ids, max_new_tokens=1, sampler=GreedySampler())
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            gen.iterate()
        torch.cuda.synchronize()
        seq = job.sequences[0]
        print(f"[prefix] {cs_test} tokens prefilled")

    # Now test: pipeline=1, graph=0 → eager pipeline
    os.environ["GLM_PREFILL_PIPELINE"] = "1"
    os.environ.pop("GLM_PREFILL_PIPELINE_GRAPH", None)

    # Monkey-patch to collect boundary hidden states
    orig_prefill_segmented_pipeline = model.prefill_segmented_pipeline
    eager_boundaries = []

    def _eager_pipeline_with_trace(chunk_inputs, chunk_params):
        result = orig_prefill_segmented_pipeline(chunk_inputs, chunk_params)
        # Our patched _pipeline_run_ls_segment collected boundaries
        return result

    orig_run_ls = model._pipeline_run_ls_segment
    eager_outs_per_seg = [[] for _ in range(num_segs)]

    def _eager_run_ls_trace(seg, x_chunk, params_chunk):
        out = orig_run_ls(seg, x_chunk, params_chunk)
        eager_outs_per_seg[segments.index(seg)].append(out.clone() if out is not None else None)
        return out

    model._pipeline_run_ls_segment = _eager_run_ls_trace

    # Run one chunk through eager pipeline
    test_ids = input_ids[:, cs_test:cs_test + args.max_chunk].contiguous()
    job = Job(input_ids=test_ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()
    print("[eager] pipeline done. Per-segment outputs:")

    for s in range(num_segs):
        outs = eager_outs_per_seg[s]
        for ci, o in enumerate(outs):
            if o is not None:
                print(f"  seg{s} chunk{ci}: mean={o.float().mean().item():.4f} "
                      f"absmax={o.float().abs().max().item():.4f} shape={list(o.shape)}")
            else:
                print(f"  seg{s} chunk{ci}: None (last segment)")

    # Save eager outputs for comparison
    model._pipeline_run_ls_segment = orig_run_ls

    # --- GRAPH run ---
    # Fresh cache
    del gen, cache
    torch.cuda.empty_cache()
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    gen = Generator(model=model, cache=cache, tokenizer=tok, max_chunk_size=args.max_chunk)

    # Prefill prefix
    os.environ["GLM_PREFILL_PIPELINE"] = "0"
    if cs_test > 0:
        job = Job(input_ids=prefix_ids, max_new_tokens=1, sampler=GreedySampler())
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            gen.iterate()
        torch.cuda.synchronize()
        print("[prefix-graph] prefilled")

    # Enable graph
    os.environ["GLM_PREFILL_PIPELINE"] = "1"
    os.environ["GLM_PREFILL_PIPELINE_GRAPH"] = "1"

    graph_outs_per_seg = [[] for _ in range(num_segs)]

    def _graph_run_ls_trace(seg, x_chunk, params_chunk):
        # Call the graphed variant
        out = model._pipeline_run_ls_segment_graphed(seg, x_chunk, params_chunk)
        graph_outs_per_seg[segments.index(seg)].append(out.clone() if out is not None else None)
        return out

    # We intercept at the worker level. Patch _pipeline_run_ls_segment_graphed
    # so it still returns the graphed output but we also trace it.
    # Actually the pipeline calls _pipeline_run_ls_segment_graphed directly.
    # Let's monkey-patch the pipeline to collect outputs.
    orig_pipeline = model.prefill_segmented_pipeline

    def _graph_pipeline_with_trace(chunk_inputs, chunk_params):
        # Patch inside the worker
        orig_graphed = model._pipeline_run_ls_segment_graphed

        def _traced_graphed(seg, x_chunk, pc):
            out = orig_graphed(seg, x_chunk, pc)
            s_idx = segments.index(seg)
            graph_outs_per_seg[s_idx].append(out.clone() if out is not None else None)
            return out

        model._pipeline_run_ls_segment_graphed = _traced_graphed
        try:
            return orig_pipeline(chunk_inputs, chunk_params)
        finally:
            model._pipeline_run_ls_segment_graphed = orig_graphed

    model.prefill_segmented_pipeline = _graph_pipeline_with_trace

    test_ids = input_ids[:, cs_test:cs_test + args.max_chunk].contiguous()
    job = Job(input_ids=test_ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()

    model.prefill_segmented_pipeline = orig_pipeline

    print("\n[graph] pipeline done. Per-segment outputs:")
    for s in range(num_segs):
        outs = graph_outs_per_seg[s]
        for ci, o in enumerate(outs):
            if o is not None:
                print(f"  seg{s} chunk{ci}: mean={o.float().mean().item():.4f} "
                      f"absmax={o.float().abs().max().item():.4f} shape={list(o.shape)}")
            else:
                print(f"  seg{s} chunk{ci}: None (last segment)")

    # Compare
    print("\n" + "=" * 74)
    print("PER-SEGMENT DIVERGENCE (eager vs graph)")
    print("=" * 74)

    any_bad = False
    max_all = 0.0
    for s in range(num_segs):
        e_outs = eager_outs_per_seg[s]
        g_outs = graph_outs_per_seg[s]
        n = min(len(e_outs), len(g_outs))
        for ci in range(n):
            eo = e_outs[ci]
            go = g_outs[ci]
            if eo is None and go is None:
                print(f"  seg{s} chunk{ci}: [both None — last segment]")
                continue
            if eo is None or go is None:
                print(f"  seg{s} chunk{ci}: ONE IS None! eager={eo is not None} graph={go is not None}")
                any_bad = True
                continue
            diff = max_abs(eo, go)
            max_all = max(max_all, diff)
            e_mean = eo.float().mean().item()
            g_mean = go.float().mean().item()
            flag = "  *** DIVERGED" if diff > 1e-2 else "  OK"
            print(f"  seg{s} chunk{ci}: max_abs={diff:.4e} eager_mean={e_mean:.6f} graph_mean={g_mean:.6f}{flag}")
            if diff > 1e-2:
                any_bad = True

    print(f"\n[worst] max_abs across all segments: {max_all:.4e}")
    if any_bad:
        print("RESULT: DIVERGENCE detected — graph replay hidden states differ from eager")
        print("  The FIRST segment with diff > 1e-2 is the origin of the divergence.")
    else:
        print("RESULT: PASS — all segments agree within 1e-2")

    # Final generation quality check (graph mode)
    print("\n--- Generation quality (graph) ---")
    os.environ["GLM_PREFILL_PIPELINE"] = "1"
    os.environ["GLM_PREFILL_PIPELINE_GRAPH"] = "1"
    gen2 = Generator(model=model, cache=cache, tokenizer=tok, max_chunk_size=args.max_chunk)
    prompt2 = tok.encode("Once upon a time", encode_special_tokens=True)
    job2 = Job(input_ids=prompt2, max_new_tokens=16, sampler=GreedySampler())
    gen2.enqueue(job2)
    while gen2.num_remaining_jobs():
        gen2.iterate()
    print(f"graph gen: '{tok.decode(job2.sequences[0].ids[:, prompt2.shape[1]:])[0]}'")


if __name__ == "__main__":
    main()
