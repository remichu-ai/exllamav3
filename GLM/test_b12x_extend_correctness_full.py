#!/usr/bin/env python
"""
GLM-5.2 FULL-MODEL -- b12x fused sparse PREFILL (extend) coherence gate.

Compares the full 5-GPU quantized model with:
  - BASELINE: torch sparse prefill (GLM_DSA_PREFILL_SPARSE=1, extend OFF)
  - CANDIDATE: b12x fused sparse prefill (GLM_MLA_B12X_EXTEND=1, extend ON)

Both runs use sparse decode (b12x SM120-gated). Only the prefill phase differs
(torch O(N^2)-masked-sparse matmul vs b12x run_unified_prefill fused O(N*k)).

Primary gate: NON-DEGENERACY of the b12x-extend output (no NULs, no long
repeated-token runs, no dominant token / short-cycle). The full model is non-
deterministic run-to-run, so exact token match vs the torch-sparse baseline is
for information only; the gate is coherence/non-collapse. This is validation
step 3a of GLM/HANDOVER_prefill_optimization.md (step 3b is the prefill-speed
bench GLM/bench_step3_decode_vs_ctx.py).

Run (full model, 5-GPU, exact pinned placement):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
  GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  exl_glm/python GLM/test_b12x_extend_correctness_full.py \
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    -L 8192 --decode 128 --max_chunk 512 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
    --reserve 16,16,5,2,2
"""
from __future__ import annotations
import argparse
import os
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256


def _sm120(dev):
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def build_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def is_degenerate(tokens):
    toks = tokens.tolist()
    if any(t == 0 for t in toks):
        return True, "contains NUL (token 0)"
    longest = run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    n = len(toks)
    if longest > max(4, n // 2):
        return True, f"long repeated-token run ({longest}/{n})"
    from collections import Counter
    c = Counter(toks)
    if n > 8 and c.most_common(1)[0][1] / n > 0.8:
        return True, f"dominant single token {c.most_common(1)} >80%"
    if n > 12:
        for pl in (2, 3, 4):
            seg = toks[:pl]
            reps = 0
            i = 0
            while i + pl <= n and toks[i:i + pl] == seg:
                reps += 1
                i += pl
            if reps >= 6:
                return True, f"repeated {pl}-token cycle ({reps}x)"
    return False, ""


def run_once(model, tokenizer, cache, mlas, input_ids, max_new, max_chunk,
             extend, label):
    # Sparse decode ON + sparse prefill for both (the indexer selection is needed
    # by the b12x extend path AND the torch sparse path). Only the prefill kernel
    # differs via _b12x_extend_wanted (SM120 layers only).
    os.environ["GLM_DSA_SPARSE"] = "1"
    os.environ["GLM_DSA_PREFILL_SPARSE"] = "1"
    for m in mlas:
        m._b12x_latent_wanted = _sm120(m.device)
        m._b12x_extend_wanted = bool(extend) and _sm120(m.device)
    torch.cuda.empty_cache()

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=max_new, sampler=GreedySampler())
    gen.enqueue(job)
    parts = []
    t0 = time.time()
    ttft = None
    eos_r = None
    eos = False
    while gen.num_remaining_jobs() and not eos:
        for r in gen.iterate():
            if "token_ids" in r and r.get("stage") == "streaming":
                parts.append(r["token_ids"].reshape(-1))
                if ttft is None and r.get("eos") is not None:
                    ttft = r.get("time_prefill")
                if r.get("eos"):
                    eos_r = r
                    eos = True
    torch.cuda.synchronize()
    wall = time.time() - t0
    ttft = (eos_r.get("time_prefill") if eos_r else None) or ttft
    out = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
    degen, why = is_degenerate(out)
    n_pre = input_ids.shape[1]
    pre_tps = n_pre / ttft if ttft else float("nan")
    print(f"[{label}] extend={extend}: decoded {len(out)} tokens; "
          f"TTFT={ttft:.2f}s (prefill {pre_tps:.1f} tok/s) wall={wall:.2f}s; "
          f"degenerate={degen}" + (f" ({why})" if degen else ""))
    return out, ttft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--reserve", default="16,16,5,2,2")
    args = ap.parse_args()

    reserve = [float(x) for x in args.reserve.split(",")] \
        if "," in args.reserve else float(args.reserve)
    print(f"model={args.model_dir}\nctx={args.ctx} decode={args.decode} max_chunk={args.max_chunk}")
    print(f"placement={args.placement_yaml} reserve={reserve}\n")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = args.ctx + args.decode + PAGE
    cache_total = ((cache_total + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=reserve,
               segment_topology_yaml=args.placement_yaml)
    print(f"[load] in {time.time() - t0:.1f}s; devices {model.active_devices}")
    for d in model.active_devices:
        print(f"        cuda:{d} = {torch.cuda.get_device_name(d)} "
              f"({'SM120' if _sm120(d) else 'non-SM120'})")

    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    input_ids = build_prompt(tokenizer, args.ctx)
    print(f"prompt {input_ids.shape[1]} tokens; {len(mlas)} MLA layers "
          f"(SM120 latent={sum(_sm120(m.device) for m in mlas)})\n")

    print("=== RUN 1: torch sparse prefill (BASELINE), sparse decode ===")
    base, tt_base = run_once(model, tokenizer, cache, mlas, input_ids, args.decode,
                             args.max_chunk, extend=False, label="torch-sparse")
    print(f"  baseline ids[:24]: {base[:24].tolist()}\n")

    print("=== RUN 2: b12x fused sparse prefill (CANDIDATE), sparse decode ===")
    cand, tt_cand = run_once(model, tokenizer, cache, mlas, input_ids, args.decode,
                             args.max_chunk, extend=True, label="b12x-extend")
    print(f"  candidate ids[:24]: {cand[:24].tolist()}\n")

    n = min(len(base), len(cand))
    print("=== comparison ===")
    if n == 0:
        print("!! no tokens from one run; abort")
        return
    match = (base[:n] == cand[:n]).sum().item()
    diff = next((i for i in range(n) if base[i] != cand[i]), n)
    print(f"tokens compared: {n}")
    print(f"exact match: {match}/{n} = {match/n*100:.1f}%  (info only; full model is run-to-run non-deterministic)")
    print(f"first divergence at decode idx: {diff} (n=identical)")
    if tt_base and tt_cand:
        print(f"prefill TTFT: baseline {tt_base:.2f}s  candidate {tt_cand:.2f}s")
    print(f"baseline degenerate: {is_degenerate(base)[0]}")
    print(f"candidate degenerate: {is_degenerate(cand)[0]}")

    cd, why = is_degenerate(cand)
    print("\n=== VERDICT ===")
    if cd:
        print(f"FAIL -- b12x extend prefill COLLAPSED on the full model ({why}). "
              "Causality/selection mismatch at scale; debug before enabling.")
    else:
        print("PASS -- b12x fused sparse prefill is NON-DEGENERATE on the full "
              "quantized model. Proceed to the prefill-speed bench "
              "(GLM/bench_step3_decode_vs_ctx.py with GLM_MLA_B12X_EXTEND=1).")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
