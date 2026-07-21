#!/usr/bin/env python
"""
GLM-5.2 — long-context + multi-turn generation quality gate on the full 2.25bpw quant.

This is the Phase 2.1 "next step" from HANDOVER_phase_2.1_step5.md (§5): validate
that generation STAYS COHERENT at realistic contexts (2k → 16k) and across
multi-turn exchanges, on the already-validated 2.25bpw EXL3 quant. Step 5 only
checked a single 14-token prompt; this extends to length + multi-turn.

null

  2. MULTI-TURN: a scripted 3-turn conversation, reusing the SAME generator/cache
     so the page table reuses cached prefix pages between turns (genuine multi-turn
     KV reuse). Each turn is checked for non-degeneracy; per-turn decode tok/s and
     cached prefix tokens are reported.

Env (same as Step 5): exl_glm (CUDA 13.2 / torch 2.12), GLM_MLA_ABSORBED=0,
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, SM120 GPUs.

Run e.g.:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_ABSORBED=0 /home/remichu/miniconda3/envs/exl_glm/bin/python \\
    GLM/test_long_context_multiturn.py [--lengths 512,1024,2048] [--max_new 96]

Strategy / experimental control:
  - Reuses the SAME decompressed MLA path and the SAME minimal chat-prompt format
    that Step 5 validated, so any coherence difference is attributable to context
    length / multi-turn, not to a template or MLA-mode change.
  - Reasoning-template (jinja <think>...) generation is intentionally OUT OF SCOPE
    here; it is a separate quality axis.

VRAM reality (measured 2026-06-24 on 2x RTX 6000 Pro + 5090):
  Decompressed MLA KV cache is ~4992 KiB/token (78 layers: 64 kv_heads x 256
  head_dim x K+V x fp16). With the 6000 Pros ~98% full of weights, the layer-split
  binding device caps total context at ~2-3k tokens. So 4k-16k context is NOT
  feasible with decompressed MLA on this 3x SM120 setup -- it would need absorbed
  MLA (~50x smaller KV) or more SM120 VRAM. That VRAM ceiling IS the finding the
  Step 5 handover wanted (data for "should we revisit absorbed?").
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import torch

# Reuse the Step 5 degeneracy check (single source of truth for the correctness gate).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_full_decompressed import (  # noqa: E402
    aggregate_token_ids, degeneracy_report,
)

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401,E402
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job  # noqa: E402
from exllamav3.cache.fp16 import CacheLayer_fp16  # noqa: E402
from exllamav3.generator.sampler import GreedySampler  # noqa: E402
from exllamav3.generator.sampler.presets import ComboSampler  # noqa: E402

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw"
PAGE = 256
MAX_CHUNK = 2048  # model max_chunk_size; cache_size must be >= this

# A fictional document body. Repeated to reach the target prompt length. It carries
# a single concrete "needle" so we get a cheap retrieval signal in addition to the
# non-degeneracy gate. Fictional content avoids the model answering from weights.
NEEDLE = "The access code for Project Helios is BANANA-47."
PASSAGE = (
    "Project Helios is a fictional research initiative studying solar energy "
    "capture in high-altitude balloons. The initiative was founded in 2019 by a "
    "small team of engineers in the coastal city of Aethelburg. Early prototypes "
    "used reflective mylar films suspended at altitudes near twenty kilometers, "
    "where the air is thin and cloud cover is minimal. Researchers recorded "
    "surprisingly stable energy yields during the summer months, although winter "
    "performance dropped sharply as the sun angle lowered. A second generation of "
    "balloons introduced segmented panels that could track the sun independently, "
    "improving yield by roughly fifteen percent. The team published their findings "
    "in an internal newsletter rather than a peer-reviewed journal, citing the "
    "exploratory nature of the work. Funding came primarily from a regional "
    "development grant and a private endowment focused on renewable technologies. "
    f"{NEEDLE} The code is required to access the encrypted telemetry archives. "
    "Critics noted that the balloon materials degraded quickly under ultraviolet "
    "exposure, limiting the lifetime of each unit to about nine months. A "
    "follow-up proposal suggested coating the panels with a transparent ceramic "
    "layer, but the added weight reduced achievable altitude. The team eventually "
    "pivoted toward ground-based concentrator arrays, shelving the balloon concept "
    "by the end of the third year. Despite the pivot, the balloon data set remains "
    "one of the most complete high-altitude solar records in the region. "
)


def roundup(x: int, base: int = PAGE) -> int:
    return ((x + base - 1) // base) * base


def make_sampler(rep_p: float):
    return GreedySampler() if rep_p == 1.0 else ComboSampler(rep_p=rep_p, temperature=0)


def run_gen(generator: Generator, input_ids: torch.Tensor, max_new: int, sampler):
    """Enqueue one job, drain it, and return aggregated metrics + text.

    input_ids: [1, n] CPU tensor. Returns dict with token_ids (1D), text, eos,
    ttft_ms, decode_rate, cached_tokens, prompt_len.
    """
    assert input_ids.shape[0] == 1 and input_ids.dim() == 2, "input_ids must be [1, n]"
    job = Job(input_ids=input_ids, max_new_tokens=max_new, sampler=sampler)
    generator.enqueue(job)
    results = []
    while generator.num_remaining_jobs():
        results.extend(generator.iterate())
    last = results[-1] if results else {}
    token_ids = aggregate_token_ids(results)
    text = last.get("text", "") or ""
    eos = last.get("eos", False)
    n_gen = token_ids.numel() if token_ids is not None else 0
    time_prefill = last.get("time_prefill")
    time_generate = last.get("time_generate")
    ttft = (time_prefill * 1000.0) if time_prefill is not None else float("nan")
    decode_rate = (n_gen / time_generate) if (time_generate and time_generate > 0) else float("nan")
    cached_tokens = last.get("cached_tokens", 0) or 0
    return {
        "token_ids": token_ids, "text": text, "eos": eos, "n_gen": n_gen,
        "ttft_ms": ttft, "decode_rate": decode_rate, "cached_tokens": cached_tokens,
        "prompt_len": input_ids.shape[1],
    }


def build_long_prompt(tokenizer, target_len: int, needle_question: str) -> torch.Tensor:
    """Build a [1, ~target_len] chat prompt: minimal template + long doc + question.

    Document body is built in token space (PASSAGE repeated/truncated) so the total
    lands within a page of target_len regardless of tokenization drift.
    """
    prefix = tokenizer.encode("[gMASK]<sop><|user|>\n", encode_special_tokens=True)
    suffix = tokenizer.encode(
        f"\n\nQuestion: {needle_question}\n<|assistant|>\n", encode_special_tokens=True
    )
    need = target_len - prefix.shape[1] - suffix.shape[1]
    assert need > 0, f"target_len {target_len} too small for prefix+suffix"
    passage_ids = tokenizer.encode(PASSAGE, encode_special_tokens=True)[0]  # [1, p]
    p = passage_ids.shape[0]
    reps = (need + p - 1) // p
    body = passage_ids.repeat(1, reps)[:, :need]
    return torch.cat([prefix, body, suffix], dim=-1)


def test_long_context(generator, tokenizer, sampler, lengths, max_new):
    print("\n" + "#" * 70)
    print("# PHASE 1 — LONG-CONTEXT SWEEP")
    print("#" * 70)
    question = f"What is the access code for Project Helios? ({NEEDLE})"
    summary = []
    for L in lengths:
        print("\n" + "=" * 70)
        print(f"[long-context] target prompt length = {L} tokens")
        input_ids = build_long_prompt(tokenizer, L, question)
        actual = input_ids.shape[1]
        print(f"[prompt] built {actual} tokens (target {L}, delta {actual - L})")
        r = run_gen(generator, input_ids, max_new, sampler)
        ok, m = degeneracy_report(r["token_ids"], r["text"]) if r["token_ids"] is not None else (False, {})
        needle_hit = NEEDLE in r["text"] or "BANANA-47" in r["text"]
        print(f"[timing] TTFT={r['ttft_ms']:.1f} ms  decode≈{r['decode_rate']:.2f} tok/s  "
              f"(gen {r['n_gen']} tok, eos={r['eos']}, cached_prefix={r['cached_tokens']})")
        print(f"[degen ] unique={m.get('n_unique')}/{m.get('n_tokens')} max_run={m.get('max_run')} "
              f"nul={m.get('nul_bytes')} cycle_len={m.get('cycle_len')} cyclic={m.get('cyclic')}")
        print(f"[needle] recalled={'YES' if needle_hit else 'no'}")
        snippet = r["text"].strip().replace("\n", " ")
        print(f"[answer] {snippet[:300]!r}{'…' if len(snippet) > 300 else ''}")
        passed = ok and r["n_gen"] > 0
        print(f"[RESULT] {'PASS' if passed else 'FAIL'} (non-degenerate)")
        summary.append(("len", L, "PASS" if passed else "FAIL", needle_hit,
                        round(r["decode_rate"], 2) if r["decode_rate"] == r["decode_rate"] else None))
    return summary


def test_multiturn(generator, tokenizer, sampler, turns, max_new):
    print("\n" + "#" * 70)
    print("# PHASE 2 — MULTI-TURN (KV-cache prefix reuse)")
    print("#" * 70)
    # Scripted conversation that depends on accumulating context (pronoun resolution).
    convo = [
        "What is the capital of France?",
        "Roughly how many people live there?",          # "there" = Paris/France
        "Name two famous landmarks in that city.",       # "that city" = Paris
    ][:turns]
    base = tokenizer.encode("[gMASK]<sop>", encode_special_tokens=True)
    summary = []
    for i, user_msg in enumerate(convo):
        turn_ids = torch.cat(
            [base, tokenizer.encode(f"<|user|>\n{user_msg}<|assistant|>\n", encode_special_tokens=True)],
            dim=-1,
        )
        r = run_gen(generator, turn_ids, max_new, sampler)
        ok, m = degeneracy_report(r["token_ids"], r["text"]) if r["token_ids"] is not None else (False, {})
        # carry this assistant turn (its tokens, minus eos) into the next turn's prefix
        if r["token_ids"] is not None:
            base = torch.cat([turn_ids, r["token_ids"].unsqueeze(0)], dim=-1)
        snippet = r["text"].strip().replace("\n", " ")
        print(f"\n[turn {i + 1}] Q: {user_msg}")
        print(f"[turn {i + 1}] A: {snippet[:300]!r}{'…' if len(snippet) > 300 else ''}")
        print(f"[turn {i + 1}] TTFT={r['ttft_ms']:.1f} ms decode≈{r['decode_rate']:.2f} tok/s "
              f"gen={r['n_gen']} eos={r['eos']} cached_prefix={r['cached_tokens']} "
              f"(prompt {r['prompt_len']} tok)")
        print(f"[turn {i + 1}] degen: unique={m.get('n_unique')}/{m.get('n_tokens')} "
              f"max_run={m.get('max_run')} cycle_len={m.get('cycle_len')} cyclic={m.get('cyclic')}")
        passed = ok and r["n_gen"] > 0
        print(f"[turn {i + 1}] RESULT: {'PASS' if passed else 'FAIL'}")
        summary.append(("turn", i + 1, "PASS" if passed else "FAIL",
                        round(r["decode_rate"], 2) if r["decode_rate"] == r["decode_rate"] else None,
                        r["cached_tokens"]))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--lengths", default="512,1024,2048",
                    help="comma-separated target prompt lengths; VRAM caps decompressed MLA at ~2048 on this setup")
    ap.add_argument("--max_new", type=int, default=128, help="tokens to generate per test")
    ap.add_argument("--turns", type=int, default=3, help="number of multi-turn exchanges")
    ap.add_argument("--rep_p", type=float, default=1.0,
                    help="multiplicative repetition penalty (1.0 = pure greedy)")
    ap.add_argument("--cache_headroom", type=int, default=512,
                    help="extra cache tokens (>= max_new is recommended)")
    ap.add_argument("--skip_long", action="store_true")
    ap.add_argument("--skip_multiturn", action="store_true")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    sampler = make_sampler(args.rep_p)

    print("=" * 70)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} "
              f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
    print(f"lengths   : {lengths}   max_new: {args.max_new}   turns: {args.turns}")
    print(f"rep_p     : {args.rep_p}   MLA: decompressed (GLM_MLA_ABSORBED="
          f"{os.environ.get('GLM_MLA_ABSORBED', 'auto')})")
    print("=" * 70)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)

    # Size ONE cache for the largest context + generation + headroom.
    max_ctx = max(lengths) if (lengths and not args.skip_long) else MAX_CHUNK
    cache_tokens = roundup(max_ctx + args.max_new + args.cache_headroom, PAGE)
    cache_tokens = max(cache_tokens, MAX_CHUNK)
    cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    print(f"[cache] {cache_tokens} tokens ({cache_tokens // PAGE} pages)")

    t0 = time.time()
    model.load(progressbar=True)
    print(f"[load] autosplit done in {time.time() - t0:.1f}s; active devices: {model.active_devices}")

    generator = Generator(model=model, cache=cache, tokenizer=tokenizer)

    all_summary = []
    if not args.skip_long and lengths:
        all_summary += test_long_context(generator, tokenizer, sampler, lengths, args.max_new)
    if not args.skip_multiturn:
        all_summary += test_multiturn(generator, tokenizer, sampler, args.turns, args.max_new)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for row in all_summary:
        kind = row[0]
        if kind == "len":
            _, L, res, needle, rate = row
            print(f"  long-context  L={L:<6}  {res}   needle={'yes' if needle else 'no ':<3}  "
                  f"decode≈{rate} tok/s" if rate else f"  long-context  L={L:<6}  {res}   needle={'yes' if needle else 'no'}")
        else:
            _, t, res, rate, cached = row
            print(f"  multi-turn    turn {t}     {res}   decode≈{rate} tok/s  cached_prefix={cached}")
    n_fail = sum(1 for r in all_summary if r[2] == "FAIL")
    print("-" * 70)
    print(f"OVERALL: {'PASS' if n_fail == 0 else 'FAIL'} ({n_fail} failure(s))")
    print("=" * 70)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
