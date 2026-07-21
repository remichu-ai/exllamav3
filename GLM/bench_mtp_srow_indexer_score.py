#!/usr/bin/env python3
"""Parity and latency gate for the fused S-row GLM MTP indexer scorer."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.mla import _glm_mtp_tv_fused_score_row_chunks


HEADS = 32
HEAD_DIM = 128
TOPK = 2048
SCALE = HEAD_DIM**-0.5
INV_SQRT_HEADS = HEADS**-0.5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[2, 3, 4, 5, 8, 10])
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path)
    return parser.parse_args()


def time_us(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    samples = sorted(start.elapsed_time(end) * 1000 for start, end in events)
    return {
        "median_us": statistics.median(samples),
        "p10_us": samples[max(0, repeats // 10 - 1)],
        "p90_us": samples[min(repeats - 1, repeats * 9 // 10)],
    }


def selection_overlap(lhs, rhs):
    lhs = lhs.sort(dim=-1).values
    rhs = rhs.sort(dim=-1).values
    per_row = (lhs == rhs).float().mean(dim=-1)
    return {
        "mean": per_row.mean().item(),
        "min": per_row.min().item(),
        "exact": bool(torch.equal(lhs, rhs)),
    }


def run_case(rows, length, k_cache, warmup, repeats):
    device = k_cache.device
    generator = torch.Generator(device=device)
    generator.manual_seed(1000 + rows)
    q = torch.randn(
        rows, HEADS, HEAD_DIM, device=device, dtype=torch.float32,
        generator=generator,
    ) * 0.1
    wp = (
        torch.randn(
            rows, HEADS, device=device, dtype=torch.float32,
            generator=generator,
        ) * 0.3
    ).half()
    positions = torch.arange(
        length - rows, length, device=device, dtype=torch.int32
    )
    legacy = torch.empty(rows, length, device=device, dtype=torch.float32)
    candidate = torch.empty_like(legacy)

    def legacy_call():
        ext.glm_idx_prefill_score(
            q, k_cache, wp, positions, legacy,
            HEADS, HEAD_DIM, SCALE, INV_SQRT_HEADS,
        )

    def candidate_call():
        chunks = _glm_mtp_tv_fused_score_row_chunks(rows)
        if chunks:
            for start, end in chunks:
                ext.glm_idx_fused_score_rows(
                    q[start:end],
                    k_cache,
                    wp[start:end],
                    positions[start:end],
                    candidate[start:end],
                )
        else:
            ext.glm_idx_fused_score_rows(q, k_cache, wp, positions, candidate)

    legacy_call()
    candidate_call()
    torch.cuda.synchronize()

    finite = torch.isfinite(legacy)
    mask_exact = bool(torch.equal(torch.isfinite(candidate), finite))
    diff = (candidate - legacy).abs()[finite]
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    reference_scale = legacy[finite].abs().max().item()
    bf16_tolerance = max(1e-3, reference_scale / 128)
    k = min(TOPK, length)
    legacy_topk = legacy.topk(k, dim=-1).indices
    candidate_topk = candidate.topk(k, dim=-1).indices
    overlap = selection_overlap(candidate_topk, legacy_topk)

    legacy_time = time_us(legacy_call, warmup, repeats)
    candidate_time = time_us(candidate_call, warmup, repeats)
    speedup = legacy_time["median_us"] / candidate_time["median_us"]
    result = {
        "rows": rows,
        "length": length,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "reference_scale": reference_scale,
        "bf16_tolerance": bf16_tolerance,
        "mask_exact": mask_exact,
        "topk_overlap": overlap,
        "legacy": legacy_time,
        "candidate": candidate_time,
        "speedup": speedup,
        "parity_pass": mask_exact and max_abs <= bf16_tolerance and overlap["exact"],
    }
    print(
        f"S={rows} T={length} max_abs={max_abs:.6g} "
        f"tol={bf16_tolerance:.6g} mask_exact={mask_exact} "
        f"topk_overlap={overlap['min']:.6f} exact={overlap['exact']} "
        f"legacy={legacy_time['median_us']:.1f} us "
        f"candidate={candidate_time['median_us']:.1f} us "
        f"speedup={speedup:.2f}x parity={'PASS' if result['parity_pass'] else 'FAIL'}",
        flush=True,
    )
    return result


def main():
    args = parse_args()
    if any(rows < 2 or rows > 10 for rows in args.rows):
        raise ValueError("--rows must contain only values in [2, 10]")
    if args.length < TOPK:
        raise ValueError(f"--length must be at least {TOPK}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    print(
        f"device={name!r} capability=sm{capability[0]}{capability[1]} "
        f"length={args.length} rows={args.rows}",
        flush=True,
    )
    k_cache = torch.randn(
        args.length, HEAD_DIM, device=device, dtype=torch.float32
    ) * 0.1
    results = [
        run_case(rows, args.length, k_cache, args.warmup, args.repeats)
        for rows in args.rows
    ]
    s4 = next((result for result in results if result["rows"] == 4), None)
    wide_results = [result for result in results if result["rows"] > 5]
    s4_latency_limit_us = 150 if capability == (12, 0) else 400
    wide_latency_limit_us = 300 if capability == (12, 0) else 800
    summary = {
        "device": name,
        "capability": list(capability),
        "length": args.length,
        "s4_latency_limit_us": s4_latency_limit_us,
        "wide_latency_limit_us": wide_latency_limit_us,
        "results": results,
        "parity_pass": all(result["parity_pass"] for result in results),
        "s4_latency_pass": (
            s4 is not None
            and s4["candidate"]["median_us"] <= s4_latency_limit_us
        ),
        "wide_latency_pass": all(
            result["candidate"]["median_us"] <= wide_latency_limit_us
            for result in wide_results
        ),
    }
    summary["pass"] = (
        summary["parity_pass"]
        and summary["s4_latency_pass"]
        and summary["wide_latency_pass"]
    )
    print(
        f"RESULT parity={'PASS' if summary['parity_pass'] else 'FAIL'} "
        f"S4_latency={'PASS' if summary['s4_latency_pass'] else 'FAIL'} "
        f"wide_latency={'PASS' if summary['wide_latency_pass'] else 'FAIL'} "
        f"limits={s4_latency_limit_us}/{wide_latency_limit_us} us "
        f"overall={'PASS' if summary['pass'] else 'FAIL'}",
        flush=True,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    raise SystemExit(0 if summary["pass"] else 1)


if __name__ == "__main__":
    main()
