#!/usr/bin/env python
"""F1 root cause: the MLA outputs are bit-identical between eager-bucketed and
segment-graph, yet the final token differs. The bug must be in the segment
graph's x -> static_out -> returned value chain.

This probe captures the FINAL hidden state x (the input to the epilog: norm +
lm_head) for the first decode token in both paths, by hooking the model's
forward to stash the final transformer-block output.

In the segment graph path, _forward_ls_graphed returns gs["static_out"], which
is a static tensor. We check if the returned static_out matches the eager path.
"""
import os, sys, torch

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PREFILL = 3001

os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


def run_and_capture_final(segment_graph):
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

    # Hook _forward_ls_graph_core to stash the returned x for the first decode.
    stash = {"x": None, "graph_meta": []}
    orig_core = model._forward_ls_graph_core

    def hooked_core(x, params, fwd_modules, first_tb, last_tb, dev):
        result = orig_core(x, params, fwd_modules, first_tb, last_tb, dev)
        if stash["x"] is None:
            stash["x"] = result.clone()
            stash["graph_meta"].append({
                "x_device": result.device,
                "x_dtype": result.dtype,
                "x_shape": result.shape,
                "x_data_ptr": result.data_ptr(),
                "is_contiguous": result.is_contiguous(),
            })
        return result
    model._forward_ls_graph_core = hooked_core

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

    # Also stash the final logits before sampling
    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return tok, stash


print("=== (A) eager bucketed (DG=1 SG=0) ===")
a_tok, a_stash = run_and_capture_final(False)
print(f"token: {a_tok}")
print(f"  stash meta: {a_stash['graph_meta']}")

print("\n=== (B) segment graph (DG=1 SG=1) ===")
b_tok, b_stash = run_and_capture_final(True)
print(f"token: {b_tok}")
print(f"  stash meta: {b_stash['graph_meta']}")

# Both stashes should have the final hidden state after the transformer blocks
if a_stash["x"] is not None and b_stash["x"] is not None:
    d = (a_stash["x"] - b_stash["x"]).abs()
    print(f"\nfinal hidden state diff: max={d.max():.6f} mean={d.mean():.6f}")
    print(f"  A ptr: {a_stash['x'].data_ptr()}, B ptr: {b_stash['x'].data_ptr()}")
else:
    print("\nNo stash captured (not in segment graph path?)")
