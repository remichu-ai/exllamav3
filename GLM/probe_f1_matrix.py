#!/usr/bin/env python
"""F1 diagnostic: test all 4 combinations of DECODE_GRAPH x SEGMENT_GRAPH.

Uses a FRESH model per combination (eliminates cache/graph cross-contamination).
This isolates exactly which path introduces the divergence:
  - baseline:   DG=0 SG=0  (pure eager dense decode)
  - bucket-only: DG=1 SG=0  (bucketed attention, no segment graph)
  - seg-only:   DG=0 SG=1  (segment graph, no attention bucketing -- should NOT
                            trigger decode_graph since it requires DG=1)
  - both:       DG=1 SG=1  (the target: bucketed attention + segment graph)

Each path generates N greedy tokens after a fixed prefill. Compares token IDs
to the baseline.
"""
import os, sys, torch

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PREFILL = 4096
N_DECODE = 32

# Force env BEFORE importing exllamav3 (it reads flags at import).
os.environ.setdefault("GLM_MLA_MODE", "latent")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_ABSORBED"] = "0"
os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1"
os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA


def run_combo(decode_graph, segment_graph, n_decode=N_DECODE):
    """Fresh model, prefill PREFILL tokens, decode n_decode greedy tokens."""
    os.environ["GLM_MLA_DECODE_GRAPH"] = str(int(decode_graph))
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
    job = Job(input_ids=ids, max_new_tokens=n_decode, sampler=GreedySampler())
    gen.enqueue(job)
    toks = []
    while gen.num_remaining_jobs():
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming" and r.get("token_ids") is not None:
                toks.append(r["token_ids"].reshape(-1).tolist()[0])
    torch.cuda.synchronize()
    # Free everything
    del model, cache, gen, tokenizer
    torch.cuda.empty_cache()
    return toks


def main():
    combos = [
        (0, 0, "baseline (eager)"),
        (1, 0, "bucket-only (DG=1 SG=0)"),
        (0, 1, "seg-only (DG=0 SG=1)"),
        (1, 1, "both (DG=1 SG=1)"),
    ]
    results = {}
    for dg, sg, label in combos:
        print(f"\n=== {label}  (DG={dg} SG={sg}) ===", flush=True)
        try:
            toks = run_combo(dg, sg)
            results[(dg, sg)] = toks
            print(f"  tokens: {toks}")
        except Exception as e:
            print(f"  ERROR: {e}")
            results[(dg, sg)] = None
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("COMPARISON vs baseline")
    print("=" * 60)
    base = results.get((0, 0), [])
    if base is None:
        print("BASELINE FAILED, cannot compare")
        sys.exit(1)
    print(f"baseline tokens: {base}")
    for dg, sg, label in combos[1:]:
        toks = results.get((dg, sg))
        if toks is None:
            print(f"  {label:30s}: ERROR (skipped)")
        else:
            match = toks == base
            n_match = sum(1 for a, b in zip(toks, base) if a == b)
            print(f"  {label:30s}: {'PASS' if match else 'FAIL'} "
                  f"({n_match}/{len(base)} tokens match)")
            if not match:
                print(f"    got: {toks}")


if __name__ == "__main__":
    main()
