#!/usr/bin/env python
"""F1 root cause: compare the output of _forward_ls_graph_core (static_out) to
the eager computation, for the SAME first decode token input.

We intercept the segment graph path to capture:
  1. The input x that goes INTO the graph (static_x after copy_)
  2. The static_out returned by the graph (after capture/replay)
  3. The eager output of the same layers on the same input x

If (2) != (3), the graph itself is producing wrong output. If they match, the
bug is elsewhere (epilog, etc.).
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
from exllamav3.modules.transformer import TransformerBlock


def setup_model():
    config = Config.from_directory(MINI)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=4608)
    model.load(progressbar=False, autosplit_no_forward=True)
    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    tokenizer = Tokenizer.from_config(config)
    return model, cache, tokenizer


def run(segment_graph):
    os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = str(int(segment_graph))

    model, cache, tokenizer = setup_model()
    body = "The quick brown fox jumps over the lazy dog. " * 300
    ids = tokenizer.encode(body, encode_special_tokens=True)[:, :PREFILL].contiguous()

    # Hook _forward_ls_graph_core to intercept the returned static_out
    captured = {"static_out": None, "input_x": None}
    if segment_graph:
        orig_core = model._forward_ls_graph_core
        def hooked_core(x, params, fwd_modules, first_tb, last_tb, dev):
            captured["input_x"] = x.clone()
            result = orig_core(x, params, fwd_modules, first_tb, last_tb, dev)
            captured["static_out"] = result.clone()
            return result
        model._forward_ls_graph_core = hooked_core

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
    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return tok, captured


print("=== (B) segment graph (DG=1 SG=1) ===")
b_tok, b_cap = run(True)
print(f"token: {b_tok}")
if b_cap["static_out"] is not None:
    print(f"static_out shape: {b_cap['static_out'].shape}, "
          f"dtype: {b_cap['static_out'].dtype}")
    print(f"static_out sum: {b_cap['static_out'].sum().item():.4f}")
    print(f"static_out abs max: {b_cap['static_out'].abs().max().item():.4f}")

# Now run the EAGER path on a fresh model and capture the final logits
print("\n=== (A) eager bucketed (DG=1 SG=0) ===")
a_tok, _ = run(False)
print(f"token: {a_tok}")

# The divergence is somewhere. Let me check if the graph's static_out is the
# FINAL decode output or the FIRST capture (which might have stale warmup data).
# Key question: does the graph re-run after capture, or is capture itself the
# decode for this token?
print(f"\nTokens: A={a_tok} B={b_tok}")
print(f"Match: {a_tok == b_tok}")
