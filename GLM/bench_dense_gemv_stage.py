#!/usr/bin/env python3
"""Benchmark the production batch-1 dense EXL3 stage on one GPU.

The default layer range mirrors PP0 in the current vLLM placement. It cycles
through every non-indexer, non-routed linear once per timed iteration so the
weight working set is much larger than L2, as it is during real decode.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
from exllamav3.ext import exllamav3_ext as ext
from safetensors import safe_open

DEFAULT_MODEL = Path("/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8")
SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1")


def parse_layers(value: str) -> range:
    start, end = value.split(":", 1)
    return range(int(start), int(end))


def load_linears(model: Path, layers: range, device: str, rows: int):
    with (model / "model.safetensors.index.json").open() as f:
        weight_map = json.load(f)["weight_map"]

    prefixes = []
    for layer in layers:
        layer_prefix = f"model.layers.{layer}."
        prefixes.extend(
            key.removesuffix(".trellis")
            for key in weight_map
            if key.startswith(layer_prefix)
            and key.endswith(".trellis")
            and ".experts." not in key
            and ".indexer." not in key
        )
    prefixes.sort()

    by_shard: dict[str, list[tuple[str, str, str]]] = {}
    for prefix in prefixes:
        for suffix in SUFFIXES:
            key = f"{prefix}.{suffix}"
            shard = weight_map.get(key)
            if shard is not None:
                by_shard.setdefault(shard, []).append((prefix, suffix, key))

    loaded: dict[str, dict[str, torch.Tensor]] = {prefix: {} for prefix in prefixes}
    for shard, entries in by_shard.items():
        with safe_open(model / shard, framework="pt", device="cpu") as f:
            for prefix, suffix, key in entries:
                loaded[prefix][suffix] = f.get_tensor(key).to(device).contiguous()

    calls = []
    for prefix in prefixes:
        tensors = loaded[prefix]
        trellis = tensors["trellis"]
        size_k = trellis.shape[0] * 16
        size_n = trellis.shape[1] * 16
        calls.append(
            {
                "prefix": prefix,
                "trellis": trellis,
                "suh": tensors.get("suh"),
                "svh": tensors.get("svh"),
                "mcg": "mcg" in tensors and bool(tensors["mcg"].any()),
                "mul1": "mul1" in tensors and bool(tensors["mul1"].any()),
                "bits": trellis.shape[2] // 16,
                "x": torch.randn(rows, size_k, dtype=torch.half, device=device),
                "xh": torch.empty(rows, size_k, dtype=torch.half, device=device),
                "y": torch.empty(rows, size_n, dtype=torch.half, device=device),
            }
        )
    return calls


def run_call(call, backend):
    if backend == "gemv":
        ext.exl3_gemv(
            call["x"],
            call["trellis"],
            call["y"],
            call["suh"],
            call["xh"],
            call["svh"],
            call["mcg"],
            call["mul1"],
        )
    else:
        ext.exl3_gemm(
            call["x"],
            call["trellis"],
            call["y"],
            call["suh"],
            call["xh"],
            call["svh"],
            -1,
            int(call["mcg"]),
            int(call["mul1"]),
            0,
        )


def benchmark(calls, backend, warmup, iterations, device):
    for _ in range(warmup):
        for call in calls:
            run_call(call, backend)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iterations):
        start.record()
        for call in calls:
            run_call(call, backend)
        end.record()
        torch.cuda.synchronize(device)
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples), max(samples)


def check_int8_against_gemm(calls, device):
    previous_mode = os.environ.get("EXL3_INT8_GEMV")
    previous_k6 = os.environ.get("EXL3_INT8_GEMV_K6")
    os.environ["EXL3_INT8_GEMV"] = "0"
    references = []
    for call in calls:
        run_call(call, "gemm")
        references.append(call["y"].clone())
    os.environ["EXL3_INT8_GEMV"] = "1"
    os.environ["EXL3_INT8_GEMV_K6"] = "1"
    for call in calls:
        run_call(call, "int8")
    torch.cuda.synchronize(device)

    max_abs = 0.0
    max_relmean = 0.0
    difference_squares = 0.0
    reference_squares = 0.0
    for call, reference in zip(calls, references, strict=True):
        difference = (call["y"].float() - reference.float()).abs()
        max_abs = max(max_abs, float(difference.max()))
        denominator = float(reference.float().abs().mean())
        relmean = float(difference.mean()) / denominator if denominator else 0.0
        max_relmean = max(max_relmean, relmean)
        difference_squares += float(difference.square().sum())
        reference_squares += float(reference.float().square().sum())
    relative_rms = (difference_squares / reference_squares) ** 0.5
    print(
        f"int8_vs_gemm: max_abs={max_abs:.8f} "
        f"max_relmean={max_relmean:.8f} relative_rms={relative_rms:.8f}"
    )
    if previous_mode is None:
        os.environ.pop("EXL3_INT8_GEMV", None)
    else:
        os.environ["EXL3_INT8_GEMV"] = previous_mode
    if previous_k6 is None:
        os.environ.pop("EXL3_INT8_GEMV_K6", None)
    else:
        os.environ["EXL3_INT8_GEMV_K6"] = previous_k6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layers", type=parse_layers, default=parse_layers("0:24"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--match", help="only benchmark prefixes containing this substring"
    )
    parser.add_argument(
        "--split-k", default="0", help="comma-separated values; 0 uses auto"
    )
    parser.add_argument(
        "--backend",
        choices=("gemv", "gemm", "int8", "both", "all"),
        default="both",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rows", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    print(f"device={args.device} {torch.cuda.get_device_name(args.device)}")
    print(f"model={args.model}")
    print(f"layers={args.layers.start}:{args.layers.stop}")
    calls = load_linears(args.model, args.layers, args.device, args.rows)
    if args.match:
        calls = [call for call in calls if args.match in call["prefix"]]
    if not calls:
        raise RuntimeError("no linear prefixes matched")
    bit_counts = {}
    payload = 0
    for call in calls:
        bit_counts[call["bits"]] = bit_counts.get(call["bits"], 0) + 1
        payload += call["trellis"].numel() * call["trellis"].element_size()
    print(
        f"calls={len(calls)} rows={args.rows} "
        f"bits={dict(sorted(bit_counts.items()))} "
        f"packed_payload={payload / 1e9:.3f} GB"
    )
    if args.check:
        check_int8_against_gemm(calls, args.device)

    if args.backend == "both":
        backends = ("gemv", "gemm")
    elif args.backend == "all":
        backends = ("gemv", "gemm", "int8")
    else:
        backends = (args.backend,)
    for split_k in (int(value) for value in args.split_k.split(",")):
        if split_k:
            os.environ["GLM_GEMV_SPLIT_K"] = str(split_k)
        else:
            os.environ.pop("GLM_GEMV_SPLIT_K", None)
        for backend in backends:
            os.environ["EXL3_INT8_GEMV"] = "1" if backend == "int8" else "0"
            os.environ["EXL3_INT8_GEMV_K6"] = (
                "1" if backend == "int8" else "0"
            )
            median, minimum, maximum = benchmark(
                calls, backend, args.warmup, args.iterations, args.device
            )
            bandwidth = payload / 1e6 / median
            print(
                f"{backend}/sk={split_k or 'auto'}: median={median:.4f} ms "
                f"range={minimum:.4f}-{maximum:.4f} ms "
                f"payload_bandwidth={bandwidth:.1f} GB/s"
            )


if __name__ == "__main__":
    main()
