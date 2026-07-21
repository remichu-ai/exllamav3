#!/usr/bin/env python
"""
GLM-5.2 Phase 3, Step 3 — BF16-sparse correctness + decode-cost signature.

This is the FIRST Step-3 task (cheap correctness gate before any b12x kernel
work). The DSA sparse masking is ALREADY wired into the latent decode path
(`forward_cache_latent` -> `_glm_dsa_mask_scores`); it only engages when:
  - GLM_MLA_MODE=latent   (the latent path, not decompressed)
  - GLM_DSA_SPARSE=1      (gate; read live every forward -> flippable at runtime)
  - GLM_MLA_B12X_LATENT=0 (b12x OFF -> pure BF16 SDPA over the selected keys)

It compares dense-latent vs sparse-latent greedy generation on the real
indexer-bearing quant (`-idx6.0`), within ONE loaded model (GLM_DSA_SPARSE is
read from os.environ each call, so we flip it between runs).

Key correctness property: at context <= index_topk (2048) the selection picks
ALL keys (min(2048, T) == T) -> sparse masking is a no-op -> sparse output is
IDENTICAL to dense. Divergence only appears once the running context crosses
2048 tokens. So we test both a short prompt (<2048, expect zero drift) and a
long prompt (>2048, expect graceful drift).

Also records per-token decode timing bucketed by running context length to
reveal the O(N^2) dense vs O(N*2048) sparse cost signature (Step-3 task #2).

Env: exl_glm (CUDA 13.2 / torch 2.12). Run e.g.:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=0 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_step3_bf16_sparse.py
"""
from __future__ import annotations
import argparse
import itertools
import os
import sys
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
INDEX_TOPK = 2048

# A reusable paragraph used to pad a prompt past the index_topk (2048) boundary
# so the sparse selection actually has more keys than it can keep.
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy, and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def make_long_prompt(paragraphs: int) -> str:
    return ("Below is a long passage. Read it carefully, then continue the "
            "story in the same style for as long as you can.\n\n"
            + (PADDING_TEXT * paragraphs).strip())


def _detect_cycle(ids, min_len=2, max_len=8, min_repeats=3):
    n = len(ids)
    for L in range(min_len, max_len + 1):
        need = L * min_repeats
        if n < need:
            continue
        tail = ids[n - need:]
        if all(tail[i] == tail[i % L] for i in range(need)):
            return L
    return 0


def degeneracy_report(token_ids):
    ids = token_ids.tolist()
    n = len(ids)
    n_unique = len(set(ids))
    max_run = max((len(list(g)) for _, g in itertools.groupby(ids)), default=0)
    stuck = n_unique <= 1
    fully_run = (n > 0 and max_run >= n)
    cycle_len = _detect_cycle(ids)
    ok = (not stuck) and (not fully_run) and (cycle_len == 0)
    return ok, {
        "n_tokens": n, "n_unique": n_unique, "max_run": max_run,
        "stuck": stuck, "fully_run": fully_run, "cycle_len": cycle_len,
    }


def run_gen(model, config, tokenizer, cache, prompt_str, max_new_tokens,
            sparse: bool, label: str):
    """Greedy generation of one sequence. Returns dict with token_ids, text,
    ttft, and a list of (context_len_after_step, decode_secs) per decoded token.
    Flips GLM_DSA_SPARSE at runtime (read live in mla.py). Reuses the shared
    cache (created BEFORE model.load so its tensors get alloc'd); a fresh Job
    gets fresh pages + cache_seqlens starting at 0, so there is no cross-run
    bleed (each position is written before it is read)."""
    os.environ["GLM_DSA_SPARSE"] = "1" if sparse else "0"
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer)
    input_ids = tokenizer.encode(prompt_str, encode_special_tokens=True)
    prompt_len = input_ids.shape[1]
    job = Job(input_ids=input_ids, max_new_tokens=max_new_tokens,
              sampler=GreedySampler())
    generator.enqueue(job)

    token_ids = []
    decode_steps = []   # (context_len, secs)
    ttft = None
    t_last = None
    n_gen = 0
    text = ""
    eos = False
    while generator.num_remaining_jobs():
        t0 = time.perf_counter()
        results = generator.iterate()
        dt = time.perf_counter() - t0
        for r in results:
            if r.get("stage") == "streaming":
                if ttft is None:
                    ttft = dt   # first streaming step includes prefill tail timing
                ids = r.get("token_ids")
                if ids is not None:
                    n = ids.shape[-1]
                    token_ids.extend(ids[0].tolist())
                    # context length after this decode step
                    ctx = prompt_len + len(token_ids)
                    decode_steps.append((ctx, dt))
                    n_gen += n
                if r.get("text"):
                    text += r["text"]
                if r.get("eos"):
                    eos = True
                    text = r.get("full_completion", text)
    ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    return {
        "label": label, "sparse": sparse, "prompt_len": prompt_len,
        "token_ids": ids_tensor, "text": text, "eos": eos, "ttft": ttft,
        "decode_steps": decode_steps, "n_gen": len(token_ids),
    }


def drift_report(dense, sparse):
    d = dense["token_ids"].tolist()
    s = sparse["token_ids"].tolist()
    n = min(len(d), len(s))
    match = 0
    for i in range(n):
        if d[i] == s[i]:
            match += 1
        else:
            break
    return {
        "dense_n": len(d), "sparse_n": len(s),
        "first_divergence": match if match < n else None,
        "prefix_match": match,
        "identical": (d == s),
    }


def tok_per_s_buckets(decode_steps, edges):
    """Bucket per-token decode timings by context length -> (tok/s, count)."""
    out = []
    for lo, hi in edges:
        dts = [dt for (c, dt) in decode_steps if lo <= c < hi]
        if dts:
            out.append((lo, hi, len(dts), sum(dts) / len(dts),
                        len(dts) / sum(dts)))
        else:
            out.append((lo, hi, 0, None, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-n", "--max_new_tokens", type=int, default=128)
    ap.add_argument("-cs", "--cache_size", type=int, default=PAGE * 64,
                    help="cache size in tokens, multiple of 256 (default 16384)")
    ap.add_argument("--long_paragraphs", type=int, default=0,
                    help="if >0, use an auto long prompt of this many padding "
                         "paragraphs to push context past index_topk (2048)")
    ap.add_argument("-p", "--prompt", default=None,
                    help="explicit user prompt (ignored if --long_paragraphs>0)")
    ap.add_argument("--reserve", type=float, default=2.0,
                    help="GB reserve per device for latent wk_b/wv_b dequant + "
                         "indexer headroom (autosplit budget)")
    ap.add_argument("--dense_only", action="store_true",
                    help="skip the sparse run (one-shot dense timing)")
    ap.add_argument("--no_noise_floor", action="store_true",
                    help="skip the 2nd dense run used to measure cross-GPU "
                         "non-determinism noise floor (dense-vs-dense drift)")
    args = ap.parse_args()
    assert args.cache_size % PAGE == 0

    if args.long_paragraphs > 0:
        prompt_str = make_long_prompt(args.long_paragraphs)
    else:
        prompt_str = args.prompt or "Hello! Can you briefly introduce yourself?"

    print("=" * 70)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)}")
    print(f"MLA mode  : latent (GLM_MLA_MODE="
          f"{os.environ.get('GLM_MLA_MODE','unset')}, b12x="
          f"{os.environ.get('GLM_MLA_B12X_LATENT','unset')})")
    print(f"max_new   : {args.max_new_tokens}   cache_size: {args.cache_size}")
    print(f"index_topk: {INDEX_TOPK}")
    print("=" * 70)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    # Cache MUST be created before model.load() so its tensors are alloc'd on
    # each device during the load pass (else get_layer returns None).
    cache = Cache(model, max_num_tokens=args.cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
              reserve_per_device=args.reserve)
    print(f"\n[load] autosplit in {time.time() - t0:.1f}s; devices {model.active_devices}")
    tokenizer = Tokenizer.from_config(config)

    prompt_chat = model.default_chat_prompt(prompt_str, None)
    pre = tokenizer.encode(prompt_chat, encode_special_tokens=True)
    print(f"[prompt] {pre.shape[1]} chat tokens (raw user prompt "
          f"{tokenizer.encode(prompt_str, encode_special_tokens=True).shape[1]} tok)")

    dense = run_gen(model, config, tokenizer, cache, prompt_chat,
                    args.max_new_tokens, sparse=False, label="dense-latent")
    print(f"\n[DENSE]  n_gen={dense['n_gen']} eos={dense['eos']} "
          f"prefix_tok/s(first)={1.0/dense['decode_steps'][0][1]:.2f}"
          if dense['decode_steps'] else "\n[DENSE] (no decode steps)")
    print(f"  text[:200]: {dense['text'][:200]!r}")
    ok_d, md = degeneracy_report(dense["token_ids"])
    print(f"  degen: ok={ok_d} {md}")

    # Noise floor: a 2nd dense run measures cross-GPU non-determinism (the
    # handover documents that two greedy runs on the multi-GPU split diverge
    # mid-sentence due to MoE-routing / reduction atomics). sparse-vs-dense
    # drift at short context (where masking is a no-op) must NOT be worse than
    # this dense-vs-dense floor.
    dense2 = None
    if not args.no_noise_floor:
        dense2 = run_gen(model, config, tokenizer, cache, prompt_chat,
                         args.max_new_tokens, sparse=False,
                         label="dense-latent (repeat)")
        dr_dd = drift_report(dense, dense2)
        print(f"\n[DENSE#2] n_gen={dense2['n_gen']} eos={dense2['eos']} "
              f"(noise floor: dense-vs-dense first_div={dr_dd['first_divergence']})")

    if args.dense_only:
        sparse = None
    else:
        sparse = run_gen(model, config, tokenizer, cache, prompt_chat,
                         args.max_new_tokens, sparse=True,
                         label="sparse-latent")
        print(f"\n[SPARSE] n_gen={sparse['n_gen']} eos={sparse['eos']} "
              f"prefix_tok/s(first)={1.0/sparse['decode_steps'][0][1]:.2f}"
              if sparse['decode_steps'] else "\n[SPARSE] (no decode steps)")
        print(f"  text[:200]: {sparse['text'][:200]!r}")
        ok_s, ms = degeneracy_report(sparse["token_ids"])
        print(f"  degen: ok={ok_s} {ms}")

    # Drift
    if dense2 is not None:
        dr_dd = drift_report(dense, dense2)
        print("\n" + "-" * 70)
        print("[NOISE FLOOR] dense#1 vs dense#2 (cross-GPU non-determinism):")
        print(f"  prefix_match={dr_dd['prefix_match']} first_div={dr_dd['first_divergence']} "
              f"identical={dr_dd['identical']}")
    if sparse is not None:
        dr = drift_report(dense, sparse)
        total_ctx = dense["prompt_len"] + max(dense["n_gen"], sparse["n_gen"])
        below_topk = total_ctx <= INDEX_TOPK
        floor_div = drift_report(dense, dense2)["first_divergence"] if dense2 else None
        print("\n" + "-" * 70)
        print("[DRIFT] dense vs sparse (greedy):")
        print(f"  prompt_len={dense['prompt_len']} total_ctx~{total_ctx} "
              f"(<= topk {INDEX_TOPK}? {below_topk})")
        print(f"  prefix_match={dr['prefix_match']} first_div={dr['first_divergence']} "
              f"identical={dr['identical']}  (noise floor first_div={floor_div})")
        # At short context (<= topk) the masking is a no-op, so any sparse-vs-
        # dense drift must be within the dense-vs-dense noise floor.
        if below_topk and floor_div is not None and dr["first_divergence"] is not None:
            if dr["first_divergence"] < floor_div:
                print(f"  *** WARNING: sparse diverges EARLIER (tok {dr['first_divergence']}) "
                      f"than the noise floor (tok {floor_div}) at context <= topk -- "
                      f"possible masking bug (selection should be a no-op here)")
            else:
                print(f"  OK: sparse-vs-dense divergence (tok {dr['first_divergence']}) is "
                      f"within the dense-vs-dense noise floor (tok {floor_div}); the "
                      f"masking no-op at context <= topk is confirmed within noise)")

    # tok/s vs context buckets
    edges = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096),
             (4096, 8192), (8192, 16384), (16384, 1 << 20)]
    print("\n[tok/s vs context length] (per-token decode, bucket by ctx)")
    print(f"  {'range':>14} | {'dense n':>7} {'dense tok/s':>11} | "
          f"{'sparse n':>8} {'sparse tok/s':>12}")
    bd = tok_per_s_buckets(dense["decode_steps"], edges)
    bs = tok_per_s_buckets(sparse["decode_steps"], edges) if sparse else None
    for i, (lo, hi) in enumerate(edges):
        rng = f"{lo}-{hi}" if hi < (1 << 20) else f"{lo}+"
        dn, dt_, drt = bd[i][2], bd[i][3], bd[i][4]
        sn, st_, srt = (bs[i][2], bs[i][3], bs[i][4]) if bs else (0, None, None)
        dt_s = f"{drt:8.2f}" if drt else "      -"
        st_s = f"{srt:8.2f}" if srt else "      -"
        print(f"  {rng:>14} | {dn:>7} {dt_s:>11} | {sn:>8} {st_s:>12}")

    overall = ok_d and (sparse is None or degeneracy_report(sparse["token_ids"])[0])
    print("\n" + "=" * 70)
    print(f"RESULT: {'PASS' if overall else 'FAIL'}")
    print("=" * 70)
    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
