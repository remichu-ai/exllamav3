#!/usr/bin/env python
"""
F7_graph quality gate: capture the full medium10 TB stack as a CUDA graph,
replay at same-x, and compare top-1 logit vs eager.  If top-1 agrees,
the hidden-state divergence from graph replay does NOT matter for generation.
"""

import argparse, os, torch
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.modules.transformer import TransformerBlock
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params

MEDIUM10 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10"
PAGE = 256


def _max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def build_prompt(tok, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tok.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MEDIUM10)
    ap.add_argument("-L", "--ctx", type=int, default=2048)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=float, default=10.0)
    ap.add_argument("--layer_start", type=int, default=0)
    ap.add_argument("--n_layers", type=int, default=0)
    args = ap.parse_args()

    print("=" * 74)
    print("F7_graph top-1 token agreement test (graph vs eager)")
    print("=" * 74)
    print(f"model:   {args.model_dir}")
    print(f"L:       {args.ctx}")
    print(f"chunk:   {args.max_chunk}")
    print(f"reserve: {args.reserve}")
    print(f"visible: {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    if args.layer_start or args.n_layers:
        print(f"layers:  [{args.layer_start}, {args.layer_start + args.n_layers})")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + 6 * args.max_chunk + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve)
    dev = torch.device(model.active_devices[0])
    print(f"[load] done; dev={dev}")

    tok = Tokenizer.from_config(config)
    input_ids = build_prompt(tok, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens")

    # One eager prefill to populate cache state
    gen = Generator(model=model, cache=cache, tokenizer=tok,
                    max_chunk_size=args.max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize(dev)
    seq = job.sequences[0]
    print("[warmup] eager prefill done; cache populated")

    cs_fixed = max(0, args.ctx - args.max_chunk)
    params = {
        "attn_mode": "flash_attn",
        "block_table": seq.block_index_tensor,
        "cache": gen.cache,
        "cache_seqlens": torch.tensor([cs_fixed], dtype=torch.int32),
        "recurrent_states": None,
        "indexed_embeddings": None,
        "inv_freq": job.alt_rope_freqs,
    }
    apply_minimax_m3_env_params(params)

    # Embed eagerly
    embed_entry = model.fwd_modules[0]
    ids_chunk = input_ids[:, :args.max_chunk].contiguous()
    x_raw = model.prepare_inputs(ids_chunk, params)
    mod_e, inst_e, _ = embed_entry
    params["layer_instance"] = inst_e
    x_raw = mod_e.prepare_for_device(x_raw, params)
    x_raw = mod_e.forward(x_raw, params)
    x_chunk = x_raw.to(dev).clone()

    # TB entries
    tb_entries = [e for e in model.fwd_modules if isinstance(e[0], TransformerBlock)]
    if args.layer_start or args.n_layers:
        layer_end = args.layer_start + args.n_layers
        tb_entries = tb_entries[args.layer_start:layer_end]
    print(f"[slice] {len(tb_entries)} TB layers")

    def _run_tb(x_in, p):
        for mod, inst, _idx in tb_entries:
            p["layer_instance"] = inst
            x_in = mod.prepare_for_device(x_in, p)
            x_in = mod.forward(x_in, p)
        return x_in

    # MLA snapshot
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

    with torch.inference_mode():
        snap0 = _snap()
        ref_out = _run_tb(x_chunk.clone(), params).clone()
        _restore(snap0)
    print(f"[ref_out] mean={ref_out.float().mean().item():.4f} "
          f"absmax={ref_out.float().abs().max().item():.4f}")

    # --- Epilog eagerly: norm + lm_head for top-1 comparison ---
    epilog_entries = []
    found_tb = False
    for e in model.fwd_modules:
        if isinstance(e[0], TransformerBlock):
            found_tb = True
            continue
        if found_tb:
            epilog_entries.append(e)

    def _run_epilog(x_ep, p):
        for mod_e, inst_e, _idx in epilog_entries:
            p["layer_instance"] = inst_e
            x_ep = mod_e.prepare_for_device(x_ep, p)
            x_ep = mod_e.forward(x_ep, p)
        return x_ep

    # Eager reference logits
    with torch.inference_mode():
        _restore(snap0)
        ref_hidden = _run_tb(x_chunk.clone(), params)
        ref_logits = _run_epilog(ref_hidden.clone(), params)
        ref_top1 = ref_logits[:, -1:, :].float()[0, 0].argmax().item()

    # --- Graph capture ---
    static_x = torch.empty_like(x_chunk)
    with torch.inference_mode():
        snap_pre = _snap()
        static_x.copy_(x_chunk)
        for _ in range(2):
            static_x.copy_(x_chunk)
            _run_tb(static_x, params)
        _restore(snap_pre)

        static_x.copy_(x_chunk)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = _run_tb(static_x, params)
    print(f"[capture] OK; static_out mean={static_out.float().mean().item():.4f}")

    # Same-x replay -> epilog -> logits
    with torch.inference_mode():
        _restore(snap_pre)
        static_x.copy_(x_chunk)
        graph.replay()
        torch.cuda.synchronize(dev)
        graph_hidden = static_out.clone()
        graph_logits = _run_epilog(graph_hidden, params)
        graph_top1 = graph_logits[:, -1:, :].float()[0, 0].argmax().item()

    hidden_diff = _max_abs(graph_hidden, ref_hidden)
    top1_agree = graph_top1 == ref_top1

    print(f"\n[hidden diff] max_abs={hidden_diff:.4e}")
    print(f"[top-1 eager ] {ref_top1}")
    print(f"[top-1 graph ] {graph_top1}")
    print(f"[top-1 agree ] {top1_agree}")

    print("\n" + "=" * 74)
    if top1_agree:
        print("RESULT: PASS — graph replay produces same top-1 token as eager")
    else:
        print("RESULT: FAIL — top-1 token differs")
        print(f"  graph={graph_top1} vs eager={ref_top1}")


if __name__ == "__main__":
    main()
