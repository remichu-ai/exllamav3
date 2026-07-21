#!/usr/bin/env python
"""F1 deep diagnostic: compare per-layer hidden state between:
  (A) eager bucketed attention (DG=1 SG=0)  -- WORKS
  (B) segment graph          (DG=1 SG=1)  -- FAILS

Both run the SAME first decode token. We hook each MLA's forward_cache_latent
to snapshot the attention output (before o_proj) for the first decode token.

This isolates whether the divergence is in the attention compute, the latent
write, or something in the graph capture/replay mechanics.
"""
import os, sys, torch, traceback

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PREFILL = 4096

os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


def run_and_capture(segment_graph):
    """Prefill, then decode 1 token. Capture per-layer hidden states."""
    dg = 1
    os.environ["GLM_MLA_DECODE_GRAPH"] = str(dg)
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = str(int(segment_graph))

    config = Config.from_directory(MINI)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=4608)
    model.load(progressbar=False, autosplit_no_forward=True)
    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False

    tokenizer = Tokenizer.from_config(config)
    body = "The quick brown fox jumps over the lazy dog. " * 300
    ids = tokenizer.encode(body, encode_special_tokens=True)[:, :PREFILL].contiguous()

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

    # Snapshot contig cache + _decode_graph_T for each MLA
    snapshots = {}
    for i, m in enumerate(mlas):
        c = m._latent_contig_cache
        snapshots[i] = {
            "cache_decode_row": c[PREFILL].clone(),       # row written by decode
            "cache_row_after": c[PREFILL + 1].clone(),    # should be stale
            "T_dev": m._decode_graph_T.clone() if m._decode_graph_T is not None else None,
            "idx": m._latent_graph_idx.clone() if m._latent_graph_idx is not None else None,
            "sg_active": getattr(m, "_segment_graph_active", None),
        }

    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return tok, snapshots


print("=== (A) eager bucketed (DG=1 SG=0) ===")
a_tok, a_snap = run_and_capture(False)
print(f"token: {a_tok}")

print("\n=== (B) segment graph (DG=1 SG=1) ===")
b_tok, b_snap = run_and_capture(True)
print(f"token: {b_tok}")

print(f"\nMATCH: {a_tok == b_tok}")
print(f"  (A) token: {a_tok}")
print(f"  (B) token: {b_tok}")

print("\n=== Per-layer state comparison ===")
for i in a_snap:
    d = (a_snap[i]["cache_decode_row"] - b_snap[i]["cache_decode_row"]).abs()
    a_T = a_snap[i]["T_dev"][0].item() if a_snap[i]["T_dev"] is not None else "None"
    b_T = b_snap[i]["T_dev"][0].item() if b_snap[i]["T_dev"] is not None else "None"
    a_idx = a_snap[i]["idx"][0].item() if a_snap[i]["idx"] is not None else "None"
    b_idx = b_snap[i]["idx"][0].item() if b_snap[i]["idx"] is not None else "None"
    print(f"  layer {i}: decode_row_diff max={d.max():.6f} | "
          f"T(A)={a_T} T(B)={b_T} | idx(A)={a_idx} idx(B)={b_idx} | "
          f"sg_active(A)={a_snap[i]['sg_active']} sg_active(B)={b_snap[i]['sg_active']}")
