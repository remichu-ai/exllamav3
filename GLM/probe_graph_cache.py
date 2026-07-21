#!/usr/bin/env python
"""Compare contig cache state after first decode token: eager vs graphed."""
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

def run_and_snapshot(graph):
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

    # Snapshot contig cache state for each MLA layer
    snapshots = {}
    for i, m in enumerate(mlas):
        c = m._latent_contig_cache
        n = ids.shape[1] + 1  # prefill + 1 decode
        snapshots[i] = {
            "prefill_last": c[ids.shape[1] - 1].clone(),
            "decode_row": c[ids.shape[1]].clone(),   # the decode token's row
            "row_after": c[ids.shape[1] + 1].clone(), # should be stale/unchanged
        }
    return tok, snapshots

print("=== EAGER ===")
e_tok, e_snap = run_and_snapshot(False)
print(f"token: {e_tok}")
for i in e_snap:
    print(f"  layer {i}: prefill_last.sum={e_snap[i]['prefill_last'].sum():.4f} "
          f"decode_row.sum={e_snap[i]['decode_row'].sum():.4f} "
          f"row_after.sum={e_snap[i]['row_after'].sum():.4f}")

print("\n=== GRAPHED ===")
g_tok, g_snap = run_and_snapshot(True)
print(f"token: {g_tok}")
for i in g_snap:
    print(f"  layer {i}: prefill_last.sum={g_snap[i]['prefill_last'].sum():.4f} "
          f"decode_row.sum={g_snap[i]['decode_row'].sum():.4f} "
          f"row_after.sum={g_snap[i]['row_after'].sum():.4f}")

print("\n=== DECODE ROW DIFF ===")
for i in e_snap:
    d = (e_snap[i]["decode_row"] - g_snap[i]["decode_row"]).abs()
    p = (e_snap[i]["prefill_last"] - g_snap[i]["prefill_last"]).abs()
    print(f"  layer {i}: decode_row_diff max={d.max():.6f} mean={d.mean():.6f} | "
          f"prefill_last_diff max={p.max():.6f}")
