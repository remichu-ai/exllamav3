#!/usr/bin/env python
"""Minimal diagnostic: compare eager vs graphed FIRST decode token on the mini model.
Isolates whether the divergence is in attention, the latent write, or elsewhere."""
import os, torch
os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"

def main():
    config = Config.from_directory(MINI)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=4352)
    model.load(progressbar=False, autosplit_no_forward=True)
    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    tokenizer = Tokenizer.from_config(config)
    body = "The quick brown fox jumps over the lazy dog. " * 200
    ids = tokenizer.encode(body, encode_special_tokens=True)[:, :4096].contiguous()

    # Prefill once (shared)
    os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()

    # Read the contig cache state after prefill (the first MLA layer)
    m0 = mlas[0]
    cs_after_prefill = 4096
    cache_snapshot = m0._latent_contig_cache[:cs_after_prefill].clone()
    print(f"contig cache shape: {m0._latent_contig_cache.shape}")
    print(f"cache[:4096] sum={cache_snapshot.sum().item():.4f}, mean={cache_snapshot.mean().item():.6f}")
    print(f"cache row 4095 (last prefill) sum={m0._latent_contig_cache[4095].sum().item():.4f}")
    print(f"cache row 4096 (stale?) sum={m0._latent_contig_cache[4096].sum().item():.4f}")

    # Now do ONE decode token: EAGER
    print("\n=== EAGER decode token (cs=4096) ===")
    os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"
    # Reset graph state
    for attr in list(model.__dict__):
        if attr.startswith("_ls_graph_"):
            delattr(model, attr)
    for m in mlas:
        m._segment_graph_active = False

    gen2 = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job2 = Job(input_ids=ids[:, :1], max_new_tokens=1, sampler=GreedySampler())
    # Actually we need to continue from where we left off. Let me just do a fresh
    # full prefill + 1 decode for each path to avoid cache state confusion.
    pass

    # Simpler: fresh model per path
    print("\n=== Fresh run: EAGER ===")
    eager_tok = run_fresh(MINI, graph=False)
    print(f"eager token: {eager_tok}")

    print("\n=== Fresh run: GRAPHED ===")
    graph_tok = run_fresh(MINI, graph=True)
    print(f"graph token: {graph_tok}")

    print(f"\nMATCH: {eager_tok == graph_tok}")


def run_fresh(model_dir, graph):
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=4352)
    model.load(progressbar=False, autosplit_no_forward=True)
    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    tokenizer = Tokenizer.from_config(config)
    body = "The quick brown fox jumps over the lazy dog. " * 200
    ids = tokenizer.encode(body, encode_special_tokens=True)[:, :4096].contiguous()

    if graph:
        os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
        os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1"
    else:
        os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
        os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=ids, max_new_tokens=1, sampler=GreedySampler())
    gen.enqueue(job)
    tok = None
    while gen.num_remaining_jobs():
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming" and r.get("token_ids") is not None:
                tok = r["token_ids"].reshape(-1).tolist()[0]
    torch.cuda.synchronize()
    return tok


if __name__ == "__main__":
    main()
