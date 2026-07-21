#!/usr/bin/env python
"""F1 root cause: instrument _decode_graph_latent WITHOUT .item() calls that
would break graph capture. Only read device tensors when NOT capturing."""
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

# Instrument _decode_graph_latent: only record metadata, NEVER call .item()
orig_latent_method = MLA._decode_graph_latent
calls = []

def instrumented_latent(self, latent_contig, L):
    is_cap = torch.cuda.is_current_stream_capturing()
    W = self._decode_graph_bucket(L)
    # Only read T tensor when NOT capturing (avoid .item() in capture)
    T_val = "skip(capture)" if is_cap else (
        self._decode_graph_T[0].item() if self._decode_graph_T is not None else "None")
    calls.append({
        "layer": self.layer_idx,
        "L": L,
        "W": W,
        "capturing": is_cap,
        "T_before": T_val,
        "sg_active": getattr(self, "_segment_graph_active", "N/A"),
    })
    return orig_latent_method(self, latent_contig, L)

MLA._decode_graph_latent = instrumented_latent


def run(segment_graph):
    os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = str(int(segment_graph))
    calls.clear()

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
    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return tok, list(calls)


print("=== (A) eager bucketed (DG=1 SG=0) ===")
a_tok, a_calls = run(False)
print(f"token: {a_tok}")
print(f"_decode_graph_latent calls: {len(a_calls)}")
for c in a_calls[:8]:
    print(f"  {c}")

print(f"\n=== (B) segment graph (DG=1 SG=1) ===")
b_tok, b_calls = run(True)
print(f"token: {b_tok}")
print(f"_decode_graph_latent calls: {len(b_calls)}")
for c in b_calls[:20]:
    print(f"  {c}")
