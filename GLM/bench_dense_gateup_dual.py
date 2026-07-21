#!/usr/bin/env python3
"""Benchmark paired dense gate/up GEMVs against the pointer-list kernel."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
from bench_dense_gemv_stage import (
    DEFAULT_MODEL,
    load_linears,
    parse_layers,
    run_call,
)
from exllamav3.ext import exllamav3_ext as ext


def pointer_list(items, key, device):
    return torch.tensor(
        [item[key].data_ptr() for item in items],
        dtype=torch.long,
        device=device,
    )


def make_pairs(calls, device):
    by_prefix = {call["prefix"]: call for call in calls}
    pairs = []
    for gate in calls:
        if not gate["prefix"].endswith(".gate_proj"):
            continue
        up = by_prefix.get(gate["prefix"].removesuffix("gate_proj") + "up_proj")
        if up is None:
            continue
        if (gate["bits"], gate["mcg"], gate["mul1"]) != (
            up["bits"],
            up["mcg"],
            up["mul1"],
        ):
            raise RuntimeError(f"incompatible pair: {gate['prefix']}")
        if gate["x"].shape != up["x"].shape or gate["y"].shape != up["y"].shape:
            raise RuntimeError(f"shape mismatch: {gate['prefix']}")

        up["x"] = gate["x"]
        size_k = gate["x"].shape[-1]
        size_n = gate["y"].shape[-1]
        rows = gate["x"].shape[0]
        items = (gate, up)
        pairs.append(
            {
                "gate": gate,
                "up": up,
                "trellis": pointer_list(items, "trellis", device),
                "suh": pointer_list(items, "suh", device),
                "svh": pointer_list(items, "svh", device),
                "indices": torch.arange(2, dtype=torch.long, device=device).view(1, 2),
                "a": gate["x"].view(1, rows, size_k),
                "a_had": torch.empty(2, rows, size_k, dtype=torch.half, device=device),
                "c": torch.empty(2, rows, size_n, dtype=torch.half, device=device),
            }
        )
    return pairs


def run_pair(pair, backend):
    gate = pair["gate"]
    up = pair["up"]
    if backend.startswith("sequential_"):
        linear_backend = backend.removeprefix("sequential_")
        run_call(gate, linear_backend)
        run_call(up, linear_backend)
        return
    ext.exl3_gemv_mgemm_gr(
        pair["a"],
        pair["trellis"],
        pair["c"],
        pair["suh"],
        pair["a_had"],
        pair["svh"],
        pair["indices"],
        None,
        gate["bits"],
        gate["mcg"],
        gate["mul1"],
        -1,
        -1,
    )


def check(pairs, device):
    max_abs = 0.0
    for pair in pairs:
        run_pair(pair, "sequential_gemv")
        reference = torch.stack((pair["gate"]["y"].clone(), pair["up"]["y"].clone()))
        run_pair(pair, "dual")
        difference = (pair["c"].float() - reference.float()).abs()
        max_abs = max(max_abs, float(difference.max()))
    torch.cuda.synchronize(device)
    print(f"dual_vs_sequential: max_abs={max_abs:.8f}")


def benchmark(pairs, backend, warmup, iterations, device):
    for _ in range(warmup):
        for pair in pairs:
            run_pair(pair, backend)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iterations):
        start.record()
        for pair in pairs:
            run_pair(pair, backend)
        end.record()
        torch.cuda.synchronize(device)
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples), max(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layers", type=parse_layers, default=parse_layers("0:24"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rows", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    calls = load_linears(args.model, args.layers, args.device, args.rows)
    pairs = make_pairs(calls, args.device)
    if not pairs:
        raise RuntimeError("no compatible gate/up pairs found")
    payload = sum(
        pair[name]["trellis"].nbytes for pair in pairs for name in ("gate", "up")
    )
    print(f"device={args.device} {torch.cuda.get_device_name(args.device)}")
    print(
        f"layers={args.layers.start}:{args.layers.stop} rows={args.rows} "
        f"pairs={len(pairs)} "
        f"packed_payload={payload / 1e9:.3f} GB"
    )
    if args.check:
        check(pairs, args.device)

    for backend in ("sequential_gemv", "sequential_gemm", "dual"):
        median, minimum, maximum = benchmark(
            pairs, backend, args.warmup, args.iterations, args.device
        )
        print(f"{backend}: median={median:.4f} ms range={minimum:.4f}-{maximum:.4f} ms")


if __name__ == "__main__":
    main()
