#!/usr/bin/env python
"""F1 diagnostic: force the graph-safe non-BC MLP path without segment graphs.

The segment graph core sets params["disable_gated_mlp_bc"] = True before
capturing, because the BC MLP path synchronizes during capture. This probe checks
whether that fallback alone explains the first-token mismatch.
"""
import os
import torch

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PREFILL = 4096
N_DECODE = 8

os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"
os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


def run(force_disable_bc):
    config = Config.from_directory(MINI)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=4608)
    model.load(progressbar=False, autosplit_no_forward=True)
    for m in [m for m in model if isinstance(m, MLA)]:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False

    if force_disable_bc:
        orig_forward_ls = model.forward_ls

        def forced_forward_ls(x, params, fwd_modules=None):
            params["disable_gated_mlp_bc"] = True
            return orig_forward_ls(x, params, fwd_modules)

        model.forward_ls = forced_forward_ls

    tokenizer = Tokenizer.from_config(config)
    body = "The quick brown fox jumps over the lazy dog. " * 300
    ids = tokenizer.encode(body, encode_special_tokens=True)[:, :PREFILL].contiguous()
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=ids, max_new_tokens=N_DECODE, sampler=GreedySampler())
    gen.enqueue(job)
    toks = []
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("stage") == "streaming" and r.get("token_ids") is not None:
                toks.append(r["token_ids"].reshape(-1).tolist()[0])
    torch.cuda.synchronize()
    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return toks


base = run(False)
forced = run(True)
print(f"base:   {base}")
print(f"forced: {forced}")
print(f"first_token_match={base[0] == forced[0]}")
