#!/usr/bin/env python
"""F1 diagnostic: compare segment-graph output to same-slice eager output.

This hooks _forward_ls_graph_core for the first decode token. After the graph
capture path returns static_out, the hook reruns the same TransformerBlock slice
eagerly on a clone of the graph input and compares hidden states.
"""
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
os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


config = Config.from_directory(MINI)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=4608)
model.load(progressbar=False, autosplit_no_forward=True)
for m in [m for m in model if isinstance(m, MLA)]:
    m._b12x_latent_wanted = False
    m._b12x_extend_wanted = False

captured = {"count": 0}
orig_core = model._forward_ls_graph_core


def hooked_core(x, params, fwd_modules, first_tb, last_tb, dev):
    x_in = x.clone()
    graph_out = orig_core(x, params, fwd_modules, first_tb, last_tb, dev)
    if captured["count"] < N_DECODE:
        tb_slice = fwd_modules[first_tb : last_tb + 1]
        eager_x = x_in.clone()
        with torch.cuda.device(dev):
            for mod, inst, idx in tb_slice:
                params["layer_instance"] = inst
                eager_x = mod.prepare_for_device(eager_x, params)
                eager_x = mod.forward(eager_x, params)
        torch.cuda.synchronize(dev)
        d = (graph_out - eager_x).abs()
        print(
            f"graph_vs_eager step={captured['count']} "
            f"max={d.max().item():.8f} mean={d.mean().item():.8f} "
            f"graph_sum={graph_out.float().sum().item():.8f} "
            f"eager_sum={eager_x.float().sum().item():.8f} "
            f"same_ptr={graph_out.data_ptr() == eager_x.data_ptr()}",
            flush=True,
        )
        captured["count"] += 1
    return graph_out


model._forward_ls_graph_core = hooked_core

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
            toks.extend(r["token_ids"].reshape(-1).tolist())
torch.cuda.synchronize()
print(f"tokens={toks}")
