#!/usr/bin/env python
"""F1 diagnostic: compare latent cache rows after several replayed tokens."""
import os
import torch

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PREFILL = 4096
N_DECODE = 4

os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


def run(segment_graph):
    os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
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
    ids = tokenizer.encode(
        "The quick brown fox jumps over the lazy dog. " * 300,
        encode_special_tokens=True,
    )[:, :PREFILL].contiguous()
    prompt_len = ids.shape[1]
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=ids, max_new_tokens=N_DECODE, sampler=GreedySampler())
    gen.enqueue(job)
    toks = []
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("stage") == "streaming" and r.get("token_ids") is not None:
                toks.append(r["token_ids"].reshape(-1).tolist()[0])
    torch.cuda.synchronize()
    rows = []
    meta = []
    for m in mlas:
        rows.append(m._latent_contig_cache[prompt_len:prompt_len + N_DECODE].clone())
        meta.append({
            "T": int(m._decode_graph_T[0].item()) if m._decode_graph_T is not None else None,
            "idx": int(m._latent_graph_idx[0].item()) if m._latent_graph_idx is not None else None,
        })
    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return toks, rows, meta, prompt_len


base_toks, base_rows, base_meta, prompt_len = run(False)
graph_toks, graph_rows, graph_meta, graph_prompt_len = run(True)
print(f"prompt_len: bucket={prompt_len} graph={graph_prompt_len}")
print(f"bucket toks: {base_toks}")
print(f"graph toks:  {graph_toks}")
for i, (a, b) in enumerate(zip(base_rows, graph_rows)):
    d = (a - b).abs()
    per_row = d.flatten(1).max(dim=1).values.tolist()
    print(
        f"layer {i}: max={d.max().item():.8f} per_row={per_row} "
        f"bucket_meta={base_meta[i]} graph_meta={graph_meta[i]}"
    )
