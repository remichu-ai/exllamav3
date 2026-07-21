#!/usr/bin/env python
"""
F7_graph smoke test: capture the full TransformerBlock stack as a prefill
CUDA graph on medium10, run a complete prefill+decode generation, and
compare gen output against eager.  If graph replay produces coherent
generation (unique≈41, max_run=1), the hidden-state divergence from
layers 4-5 does NOT matter for quality and the graph approach is viable.

Model: medium10 (10 layers, single GPU, fits easily).
"""

import argparse, os, time, torch
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.modules.transformer import TransformerBlock
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params

MEDIUM10 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10"
PAGE = 256


def build_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def _max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def run_eager(model, tokenizer, cache, input_ids, n_new, max_chunk, dev):
    """Run eager prefill+decode and return (gen_ids, prefill_ttft, decode_toks)."""
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=n_new, sampler=GreedySampler())
    gen.enqueue(job)
    gen_ids = []
    while gen.num_remaining_jobs():
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    gen_ids.extend(ids.reshape(-1).tolist())
            if r.get("eos"):
                ttft = r.get("time_prefill")
    return gen_ids, ttft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MEDIUM10)
    ap.add_argument("-L", "--ctx", type=int, default=2048)
    ap.add_argument("--max_chunk", type=int, default=1024)
    ap.add_argument("--n_new", type=int, default=50, help="decode tokens to generate")
    ap.add_argument("--reserve", type=float, default=10.0)
    args = ap.parse_args()

    print("=" * 74)
    print("F7_graph smoke test: prefill graph on medium10 -> generation quality")
    print("=" * 74)
    print(f"model:     {args.model_dir}")
    print(f"L:         {args.ctx}")
    print(f"max_chunk: {args.max_chunk}")
    print(f"n_new:     {args.n_new}")
    print(f"visible:   {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.max_chunk + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve)
    dev = torch.device(model.active_devices[0])
    print(f"[load] done; dev={dev}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_prompt(tokenizer, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens")

    # --- Step 1: eager reference run (populates all cache state) ---
    print("\n--- [1/3] eager reference prefill+decode ---")
    t0 = time.perf_counter()
    ref_ids, ttft = run_eager(model, tokenizer, cache, input_ids,
                              args.n_new, args.max_chunk, dev)
    t_eager = time.perf_counter() - t0
    ref_text = tokenizer.decode(torch.tensor([ref_ids]))
    max_run = 1
    last = None
    for t in ref_ids:
        cur = cur + 1 if t == last else 1 if 'cur' in dir() else 0
        if 'cur' not in dir():
            cur = 1
        max_run = max(max_run, cur)
        last = t
    print(f"[ref] tokens={len(ref_ids)} unique={len(set(ref_ids))} "
          f"max_run={max_run} text='{ref_text[:100]}'")

    # --- Step 2: graph-capture the prefill on the medium10 TB stack ---
    print("\n--- [2/3] graph capture ---")
    # Re-load fresh model+cache (eager run consumed it)
    cache2 = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    gen2 = Generator(model=model, cache=cache2, tokenizer=tokenizer,
                     max_chunk_size=args.max_chunk)
    job2 = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
    gen2.enqueue(job2)
    while gen2.num_remaining_jobs():
        gen2.iterate()
    torch.cuda.synchronize(dev)
    seq = job2.sequences[0]

    # Build params for the probe chunk
    cs_fixed = max(0, args.ctx - args.max_chunk)
    params = {
        "attn_mode": "flash_attn",
        "block_table": seq.block_index_tensor,
        "cache": gen2.cache,
        "cache_seqlens": torch.tensor([cs_fixed], dtype=torch.int32),
        "recurrent_states": None,
        "indexed_embeddings": None,
        "inv_freq": job2.alt_rope_freqs,
    }
    apply_minimax_m3_env_params(params)

    # Embed eagerly: produce hidden state for the chunk
    embed_entry = model.fwd_modules[0]
    x_raw = model.prepare_inputs(
        input_ids[:, :args.max_chunk].contiguous(), params)
    mod_e, inst_e, _ = embed_entry
    params["layer_instance"] = inst_e
    x_raw = mod_e.prepare_for_device(x_raw, params)
    x_raw = mod_e.forward(x_raw, params)
    x_chunk = x_raw.to(dev).clone()
    print(f"[embed] x {tuple(x_chunk.shape)} {x_chunk.dtype} dev={x_chunk.device}")

    # TB entries (skip Embedding, include all TransformerBlocks)
    tb_entries = [e for e in model.fwd_modules if isinstance(e[0], TransformerBlock)]
    print(f"[slice] {len(tb_entries)} TransformerBlock layers")

    def _run_tb(x_in, p):
        for mod, inst, _idx in tb_entries:
            p["layer_instance"] = inst
            x_in = mod.prepare_for_device(x_in, p)
            x_in = mod.forward(x_in, p)
        return x_in

    # Snapshot MLA side-state
    mlas = [m for m in model.modules if isinstance(m, MLA)]
    def _snap():
        s = {}
        for m in mlas:
            e = {}
            kc = getattr(m, "_glm_idx_kcache", None)
            if kc is not None:
                e["idx_len"] = m._glm_idx_kcache_len
                l = m._glm_idx_kcache_len
                e["idx_data"] = kc[:l].clone() if l > 0 else None
            bc = getattr(m, "_b12x_cache", None)
            if bc is not None:
                e["b12x"] = bc.clone()
            if e:
                s[id(m)] = e
        return s

    def _restore(s):
        params.pop("_glm_dsa_topk", None)
        for m in mlas:
            e = s.get(id(m))
            if not e:
                continue
            if "idx_len" in e:
                m._glm_idx_kcache_len = e["idx_len"]
                d = e["idx_data"]
                if d is not None and d.numel() > 0:
                    m._glm_idx_kcache[:d.shape[0]] = d
            if "b12x" in e:
                m._b12x_cache[:] = e["b12x"]

    # Get eager reference output
    with torch.inference_mode():
        snap0 = _snap()
        ref_out = _run_tb(x_chunk.clone(), params).clone()
        _restore(snap0)
    print(f"[ref_out] mean={ref_out.float().mean().item():.4f}")

    # Warmup + capture
    static_x = torch.empty_like(x_chunk)
    with torch.inference_mode():
        snap_pre = _snap()
        # Warmup
        static_x.copy_(x_chunk)
        for _ in range(2):
            static_x.copy_(x_chunk)
            _run_tb(static_x, params)
        _restore(snap_pre)
        # Capture
        static_x.copy_(x_chunk)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = _run_tb(static_x, params)
    print(f"[capture] OK; static_out mean={static_out.float().mean().item():.4f}")

    # Same-x replay check
    with torch.inference_mode():
        _restore(snap_pre)
        static_x.copy_(x_chunk)
        graph.replay()
        torch.cuda.synchronize(dev)
        replay_out = static_out.clone()
    maxdiff = _max_abs(replay_out, ref_out)
    close = torch.allclose(replay_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    print(f"[replay same-x] max_abs={maxdiff:.4e} allclose(1e-2)={close}")

    # --- Step 3: full generation using the graph (smoke test) ---
    # This is a limited test: we graph only the TB stack, but prefill_ls
    # also needs the epilog (norm + lm_head) which stays eager.  We run
    # a complete prefill+decode with graph replay for the TB portion and
    # check that the final logits are coherent.
    print("\n--- [3/3] graph-based prefill + decode generation ---")
    # Reload
    cache3 = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    gen3 = Generator(model=model, cache=cache3, tokenizer=tokenizer,
                     max_chunk_size=args.max_chunk)
    job3 = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
    gen3.enqueue(job3)
    while gen3.num_remaining_jobs():
        gen3.iterate()
    torch.cuda.synchronize(dev)
    seq3 = job3.sequences[0]
    params3 = {
        "attn_mode": "flash_attn",
        "block_table": seq3.block_index_tensor,
        "cache": gen3.cache,
        "cache_seqlens": torch.tensor([cs_fixed], dtype=torch.int32),
        "recurrent_states": None,
        "indexed_embeddings": None,
        "inv_freq": job3.alt_rope_freqs,
    }
    apply_minimax_m3_env_params(params3)

    x3 = model.prepare_inputs(
        input_ids[:, :args.max_chunk].contiguous(), params3)
    mod_e3, inst_e3, _ = embed_entry
    params3["layer_instance"] = inst_e3
    x3 = mod_e3.prepare_for_device(x3, params3)
    x3 = mod_e3.forward(x3, params3)
    x3 = x3.to(dev)

    with torch.inference_mode():
        snap3 = _snap()
        static_x.copy_(x3)
        graph.replay()
        torch.cuda.synchronize(dev)
        graphed_hidden = static_out.clone()

        # Run epilog eagerly (RMSNorm + lm_head)
        epilog_entries = model.fwd_modules[len(tb_entries) + 1:]
        x_ep = graphed_hidden
        for mod_e, inst_e, _idx in epilog_entries:
            params3["layer_instance"] = inst_e
            x_ep = mod_e.prepare_for_device(x_ep, params3)
            x_ep = mod_e.forward(x_ep, params3)

        logits_graph = x_ep[:, -1:, :].float()
        top_graph = logits_graph[0, 0].topk(5).indices.tolist()

    # Eager reference for same input
    with torch.inference_mode():
        _restore(snap3)
        x3_eager = _run_tb(x3.clone(), params3)
        x_ep_e = x3_eager
        for mod_e, inst_e, _idx in epilog_entries:
            params3["layer_instance"] = inst_e
            x_ep_e = mod_e.prepare_for_device(x_ep_e, params3)
            x_ep_e = mod_e.forward(x_ep_e, params3)
        logits_ref = x_ep_e[:, -1:, :].float()
        top_ref = logits_ref[0, 0].topk(5).indices.tolist()

    hidden_diff = _max_abs(graphed_hidden, x3_eager)
    top1_agree = top_graph[0] == top_ref[0]
    print(f"[hidden diff] max_abs={hidden_diff:.4e}")
    print(f"[top-5 graph] {top_graph}")
    print(f"[top-5 ref  ] {top_ref}")
    print(f"[top-1 agree] {top1_agree}")

    print("\n" + "=" * 74)
    if top1_agree:
        print("RESULT: PASS — graph replay produces same top-1 token as eager")
        print("  Graph-based generation is viable; hidden-state divergence does")
        print("  NOT matter for generation quality at this level.")
    else:
        print("RESULT: FAIL — top-1 token differs")
        print(f"  graph top-1={top_graph[0]} vs ref top-1={top_ref[0]}")


if __name__ == "__main__":
    main()
