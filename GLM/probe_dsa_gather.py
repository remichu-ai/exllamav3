#!/usr/bin/env python
"""Correctness A/B for GLM_DSA_GATHER (sparse gather vs sparse mask) and a speed
comparison vs dense, on the full 5-GPU model.

The gather optimization replaces "compute attention scores over ALL L cached keys
then mask non-selected to -inf" with "gather only the DSA-selected k_sel keys and
attend over just those". Algebraically identical (softmax(x with -inf at j) ==
softmax(x[sel])), so the correctness gate is bit-identical greedy token IDs (and
logit max-abs diff) between GLM_DSA_GATHER=0 (mask) and =1 (gather).

Both paths keep _b12x_latent_wanted=False (dense BF16 latent forward), so the
gather/mask code in forward_cache_latent is exercised directly -- NOT the b12x
FP8 path.

Loads once, runs three blocks in one process (removes cross-process variance):
  1. MASK   : GLM_DSA_SPARSE=1, GLM_DSA_GATHER=0  (the mask baseline)
  2. GATHER : GLM_DSA_SPARSE=1, GLM_DSA_GATHER=1  (the optimization)
  3. DENSE  : GLM_DSA_SPARSE=0                    (the dense reference)

Reports per-L: decode tok/s + generated token IDs + top1 logits agreement.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \
  python GLM/probe_dsa_gather.py \
    --lengths 8192 --n_warm 4 --n_meas 64 --max_chunk 512 \
    --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def build_input_ids(tokenizer, model, target_len: int) -> torch.Tensor:
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same "
        "style.\n\n" + body, None)
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def max_repeat_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for t in ids:
        cur = cur + 1 if t == last else 1
        best = max(best, cur)
        last = t
    return best


def measure(model, tokenizer, cache, mlas, input_ids, n_warm, n_meas, max_chunk,
            return_logits=False):
    L = input_ids.shape[1]
    torch.cuda.empty_cache()
    total_new = n_warm + n_meas
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler(),
              return_logits=return_logits)
    gen.enqueue(job)
    timed = []
    gen_ids = []
    n_decoded = 0
    logits_cpu = []
    eos_result = None
    while gen.num_remaining_jobs():
        t0 = time.perf_counter()
        results = gen.iterate()
        dt = time.perf_counter() - t0
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    k = ids.shape[-1]
                    gen_ids.extend(ids.reshape(-1).tolist())
                    n_decoded += k
                    if n_decoded > n_warm:
                        timed.append(dt / k)
                if return_logits and "logits" in r:
                    logits_cpu.append(r["logits"].detach().float().cpu())
                if r.get("eos"):
                    eos_result = r
                    break
    mean_dt = sum(timed) / len(timed) if timed else float("nan")
    decode_toks = (1.0 / mean_dt) if mean_dt == mean_dt else float("nan")
    ttft = eos_result.get("time_prefill") if eos_result else None
    prefill_toks = (L / ttft) if (ttft and ttft > 0) else float("nan")
    ttft_ms = (ttft * 1000.0) if (ttft is not None) else float("nan")
    logits = torch.cat(logits_cpu, dim=1) if logits_cpu else None
    return decode_toks, prefill_toks, ttft_ms, len(timed), gen_ids, logits


def setup_mode(mlas, mode):
    """mode in {'dense', 'sparse'}. b12x stays OFF for both so the gather/mask
    code path in forward_cache_latent runs."""
    if mode == "dense":
        os.environ["GLM_DSA_SPARSE"] = "0"
    else:
        os.environ["GLM_DSA_SPARSE"] = "1"
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False


def compare_ids(name_a, ids_a, name_b, ids_b, L):
    n = min(len(ids_a), len(ids_b))
    div = next((i for i in range(n) if ids_a[i] != ids_b[i]), None)
    if div is None and len(ids_a) != len(ids_b):
        div = n
    if div is None:
        print(f"  [{L}] {name_a} vs {name_b}: IDENTICAL ({n} tokens)")
    else:
        print(f"  [{L}] {name_a} vs {name_b}: DIVERGED @ {div} "
              f"{name_a}={ids_a[div:div+8]} {name_b}={ids_b[div:div+8]}")


def compare_logits(name_a, la, name_b, lb, L):
    if la is None or lb is None:
        return
    m = min(la.shape[1], lb.shape[1])
    la, lb = la[:, :m, :], lb[:, :m, :]
    top_a = la.argmax(dim=-1)
    top_b = lb.argmax(dim=-1)
    top1_agree = (top_a == top_b).float().mean().item() if m else float("nan")
    finite = torch.isfinite(la) & torch.isfinite(lb)
    if finite.any():
        diff = (la[finite] - lb[finite]).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
    else:
        max_abs = mean_abs = float("nan")
    print(f"  [{L}] {name_a} vs {name_b} logits: positions={m} top1_agree={top1_agree:.6f} "
          f"mean_abs={mean_abs:.6g} max_abs={max_abs:.6g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--lengths", type=str, default="8192")
    ap.add_argument("--n_warm", type=int, default=4)
    ap.add_argument("--n_meas", type=int, default=40)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str,
                    default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--n_logits", type=int, default=8,
                    help="number of leading decode tokens to compare logits")
    args = ap.parse_args()

    os.environ.setdefault("GLM_MLA_MODE", "latent")
    os.environ.setdefault("GLM_MLA_ABSORBED", "0")
    # Gather/mask live in forward_cache_latent, which is the b12x-OFF path.
    # Keep b12x fully off for all three blocks.
    os.environ["GLM_MLA_B12X_LATENT"] = "0"

    if "," in args.reserve:
        reserve_per_device = [float(x) for x in args.reserve.split(",")]
    else:
        reserve_per_device = float(args.reserve)
    lengths = sorted(set(int(x) for x in args.lengths.split(",")))
    max_L = max(lengths)
    cache_size = ((max_L + args.n_warm + args.n_meas + PAGE - 1) // PAGE) * PAGE

    print("=" * 78)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)}")
    print(f"lengths   : {lengths}")
    print(f"n_warm/n_meas: {args.n_warm}/{args.n_meas}   cache_size: {cache_size}")
    print(f"blocks    : MASK (gather=0) / GATHER (gather=1) / DENSE (sparse=0)")
    print(f"b12x      : OFF (both paths use forward_cache_latent)")
    print("=" * 78)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=reserve_per_device,
               segment_topology_yaml=args.placement_yaml)
    print(f"\n[load] {time.time() - t0:.1f}s; devices {model.active_devices}")
    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    print(f"[mla] {len(mlas)} modules")

    enc = {L: build_input_ids(tokenizer, model, L) for L in lengths}
    for L in lengths:
        print(f"[enc] L={L} -> {enc[L].shape[1]} tokens")

    results = {}
    # Order: MASK first, GATHER second (correctness compare), DENSE third.
    blocks = [
        ("MASK", "sparse", "0"),
        ("GATHER", "sparse", "1"),
        ("DENSE", "dense", None),
    ]
    for name, mode, gather in blocks:
        if gather is not None:
            os.environ["GLM_DSA_GATHER"] = gather
        else:
            os.environ["GLM_DSA_GATHER"] = "0"
        setup_mode(mlas, mode)
        results[name] = {}
        print(f"\n[{name}] DSA_SPARSE={os.environ.get('GLM_DSA_SPARSE')} "
              f"DSA_GATHER={os.environ.get('GLM_DSA_GATHER')} "
              f"b12x_latent_wanted={mlas[0]._b12x_latent_wanted}")
        for L in lengths:
            t0 = time.perf_counter()
            decode_toks, prefill_toks, ttft_ms, n_timed, gen_ids, logits = measure(
                model, tokenizer, cache, mlas, enc[L],
                args.n_warm, args.n_meas, args.max_chunk,
                return_logits=True)
            wall = time.perf_counter() - t0
            stats = max_repeat_run(gen_ids)
            text = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long))
            text = text.replace("\n", "\\n")[:100]
            print(f"  [{name}] L={L:>6}  prefill={prefill_toks:8.1f} tok/s "
                  f"(TTFT={ttft_ms:7.0f} ms)  decode={decode_toks:7.2f} tok/s "
                  f"(n={n_timed}, wall={wall:.1f}s)", flush=True)
            print(f"           gen: tokens={len(gen_ids)} unique={len(set(gen_ids))} "
                  f"max_run={stats} text={text!r}", flush=True)
            results[name][L] = {"decode": decode_toks, "prefill": prefill_toks,
                                "gen_ids": gen_ids, "logits": logits}

    print("\n" + "=" * 78)
    print("CORRECTNESS: GATHER vs MASK (should be bit-identical greedy output)")
    print("=" * 78)
    for L in lengths:
        ga = results["MASK"][L]["gen_ids"]
        gb = results["GATHER"][L]["gen_ids"]
        compare_ids("MASK", ga, "GATHER", gb, L)
        la = results["MASK"][L].get("logits")
        lb = results["GATHER"][L].get("logits")
        compare_logits("MASK", la, "GATHER", lb, L)

    print("\n" + "=" * 78)
    print("SPEED SUMMARY (decode tok/s)")
    print("=" * 78)
    hdr = f"  {'L':>7} | {'MASK':>10} | {'GATHER':>10} | {'DENSE':>10} | {'GATHER/MASK':>12} | {'GATHER/DENSE':>13}"
    print(hdr)
    for L in lengths:
        m = results["MASK"][L]["decode"]
        g = results["GATHER"][L]["decode"]
        d = results["DENSE"][L]["decode"]
        rm = (g / m) if (m == m and g == g and m) else float("nan")
        rd = (g / d) if (d == d and g == g and d) else float("nan")
        rms = f"{rm:8.2f}x" if rm == rm else "      -"
        rds = f"{rd:8.2f}x" if rd == rd else "      -"
        print(f"  {L:>7} | {m:10.2f} | {g:10.2f} | {d:10.2f} | {rms:>12} | {rds:>13}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
