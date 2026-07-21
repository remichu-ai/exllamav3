#!/usr/bin/env python3
"""Focused production-shape routed-MoE GEMV timing/NCU harness."""

from __future__ import annotations

import argparse
import glob
import os

import torch
from safetensors import safe_open

from exllamav3.ext import exllamav3_ext as ext


def load_experts(model_dir: str, layer: int, projection: str, count: int):
    prefixes = [
        f"model.layers.{layer}.mlp.experts.{expert}.{projection}"
        for expert in range(count)
    ]
    wanted = {
        f"{prefix}.{suffix}"
        for prefix in prefixes
        for suffix in ("trellis", "suh", "svh", "mcg", "mul1")
    }
    locations = {}
    for shard in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in wanted:
                    locations[key] = shard

    experts = []
    for prefix in prefixes:
        tensors = {}
        for suffix in ("trellis", "suh", "svh", "mcg", "mul1"):
            key = f"{prefix}.{suffix}"
            shard = locations.get(key)
            if shard is None:
                continue
            with safe_open(shard, framework="pt", device="cpu") as handle:
                tensors[suffix] = handle.get_tensor(key).to("cuda").contiguous()
        for required in ("trellis", "suh", "svh"):
            if required not in tensors:
                raise RuntimeError(f"Missing {prefix}.{required}")
        experts.append(tensors)
    return experts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_dir",
        default="/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1",
    )
    parser.add_argument("--layer", type=int, default=73)
    parser.add_argument("--projection", choices=("gate_proj", "up_proj", "down_proj"), default="gate_proj")
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    experts = load_experts(args.model_dir, args.layer, args.projection, args.experts)
    first = experts[0]
    size_k = first["trellis"].shape[0] * 16
    size_n = first["trellis"].shape[1] * 16
    bits = first["trellis"].shape[2] // 16
    mcg = "mcg" in first
    mul1 = "mul1" in first

    trellis_ptrs = torch.tensor(
        [item["trellis"].data_ptr() for item in experts],
        dtype=torch.long,
        device="cuda",
    )
    suh_ptrs = torch.tensor(
        [item["suh"].data_ptr() for item in experts],
        dtype=torch.long,
        device="cuda",
    )
    svh_ptrs = torch.tensor(
        [item["svh"].data_ptr() for item in experts],
        dtype=torch.long,
        device="cuda",
    )
    x = torch.randn(1, 1, size_k, dtype=torch.half, device="cuda")
    x_had = torch.empty(args.experts, 1, size_k, dtype=torch.half, device="cuda")
    out = torch.empty(args.experts, 1, size_n, dtype=torch.half, device="cuda")
    selected = torch.arange(args.experts, dtype=torch.long, device="cuda").view(1, -1)

    def run():
        ext.exl3_gemv_mgemm_gr(
            x,
            trellis_ptrs,
            out,
            suh_ptrs,
            x_had,
            svh_ptrs,
            selected,
            None,
            bits,
            mcg,
            mul1,
            -1,
            -1,
        )

    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        run()
    end.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(end) * 1000.0 / args.iters
    weight_mib = sum(item["trellis"].nbytes for item in experts) / (1024**2)
    print(
        f"gpu={torch.cuda.get_device_name(0)} layer={args.layer} projection={args.projection} "
        f"experts={args.experts} shape={size_k}->{size_n} bits={bits} "
        f"mcg={int(mcg)} mul1={int(mul1)} trellis_mib={weight_mib:.2f} us={us:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
