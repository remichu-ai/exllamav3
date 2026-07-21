#!/usr/bin/env python
"""F1 deep diagnostic: hook MLA forward_cache_latent to capture the attention
output (before o_proj) for the first decode token in both paths.

Compares:
  (A) eager bucketed (DG=1 SG=0)  -- WORKS, token 43433
  (B) segment graph (DG=1 SG=1)   -- FAILS, token 86445

Since the contig cache is bit-identical between paths, the divergence must be
in the attention compute (scores -> softmax -> PV) or in how the graph
captures/replays the matmul. This probe patches forward_cache_latent to stash
the output_pv tensor for the decode token.
"""
import os, sys, torch

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PREFILL = 3001  # actual tokenized length of the body string

os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


def run_and_hook(segment_graph):
    """Prefill, then decode 1 token with per-MLA attention output hooks."""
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

    # Patch each MLA's forward_cache_latent to stash the hidden output.
    # We wrap the original method to capture the return value (the o_proj output).
    stash = {}
    orig_methods = {}
    for i, m in enumerate(mlas):
        orig = m.forward_cache_latent
        orig_methods[i] = orig

        def make_hook(idx, orig_fn):
            def hooked(x, bsz, seqlen, params):
                out = orig_fn(x, bsz, seqlen, params)
                if seqlen == 1 and idx not in stash:
                    stash[idx] = out.clone()
                return out
            return hooked
        m.forward_cache_latent = make_hook(i, orig)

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

    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return tok, stash


print("=== (A) eager bucketed (DG=1 SG=0) ===")
a_tok, a_stash = run_and_hook(False)
print(f"token: {a_tok}")

print("\n=== (B) segment graph (DG=1 SG=1) ===")
b_tok, b_stash = run_and_hook(True)
print(f"token: {b_tok}")

print(f"\nMATCH: {a_tok == b_tok}")

print("\n=== Per-layer MLA output comparison (o_proj output) ===")
for i in a_stash:
    if i in b_stash:
        d = (a_stash[i] - b_stash[i]).abs()
        print(f"  layer {i}: out_diff max={d.max():.6f} mean={d.mean():.6f}")
    else:
        print(f"  layer {i}: NOT in B stash")
