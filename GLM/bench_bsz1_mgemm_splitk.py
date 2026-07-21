#!/usr/bin/env python3
"""R4 probe: bsz1 routed-expert `exl3_gemv_mgemm_gr` split_k sweep on one GPU.

The 64k decode nsys trace (2026-07-13) shows the production bsz1 expert kernel
at 77-79 us/call on the RTX 3090s vs 29.9 us on the RTX PRO 6000 - about 65%
of bandwidth-scaled line rate vs 88%. `choose_split_k` sizes SPLIT_K from
tiles_n only, but the mgemm grid is tiles_n x num_slots (8 routed experts), so
the SM86 heuristic (+floor to 8) may oversubscribe. This sweeps
GLM_GEMV_SPLIT_K on real GLM-5.2 MUL1 weights at exact production shapes:

  gate/up: A[1,1,6144] -> C[8,1,2048] (half)
  down:    A[8,1,2048] -> C[8,1,6144] (fp32) with routing weights

Fresh random 8-expert selections per iteration defeat L2 reuse (per-token
expert working set ~100 MB >> 6 MB SM86 L2, matching production).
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


def load_experts(model_dir: Path, layer: int, n_experts: int, device: str):
    with (model_dir / "model.safetensors.index.json").open() as fh:
        wm = json.load(fh)["weight_map"]
    projs = {"gate_proj": [], "up_proj": [], "down_proj": []}
    by_shard: dict[str, list[tuple[str, str, str]]] = {}
    for e in range(n_experts):
        for p in projs:
            for s in SUFFIXES:
                key = f"model.layers.{layer}.mlp.experts.{e}.{p}.{s}"
                shard = wm.get(key)
                if shard is not None:
                    by_shard.setdefault(shard, []).append((key, p, s))
    tmp: dict[str, dict[str, torch.Tensor]] = {}
    for shard, entries in by_shard.items():
        with safe_open(model_dir / shard, framework="pt", device="cpu") as fh:
            for key, p, s in entries:
                prefix = key.rsplit(".", 1)[0]
                tmp.setdefault(prefix, {})[s] = (
                    fh.get_tensor(key).to(device).contiguous()
                )
    for e in range(n_experts):
        for p in projs:
            prefix = f"model.layers.{layer}.mlp.experts.{e}.{p}"
            projs[p].append(tmp[prefix])
    return projs


def ptr_list(items, suffix, device):
    return torch.tensor(
        [it[suffix].data_ptr() for it in items], dtype=torch.long, device=device
    )


def bench_proj(name, items, device, warmup, iters, backend, check, topk=8, seed=0):
    first = items[0]
    size_k = first["trellis"].shape[0] * 16
    size_n = first["trellis"].shape[1] * 16
    bits = first["trellis"].shape[2] // 16
    mcg = "mcg" in first
    mul1 = "mul1" in first
    n_experts = len(items)
    gen = torch.Generator(device=device).manual_seed(seed)

    trellis = ptr_list(items, "trellis", device)
    suh = ptr_list(items, "suh", device)
    svh = ptr_list(items, "svh", device)

    down = name == "down_proj"
    a_rows = topk if down else 1
    A = torch.randn(a_rows, 1, size_k, dtype=torch.half, device=device, generator=gen)
    A_had = torch.empty(topk, 1, size_k, dtype=torch.half, device=device)
    C = torch.empty(
        topk, 1, size_n, dtype=torch.float if down else torch.half, device=device
    )
    weights = (
        torch.full((1, topk), 1.0 / topk, dtype=torch.half, device=device)
        if down
        else None
    )
    # Fresh expert set per iteration (defeats L2 reuse across iters).
    sels = [
        torch.randperm(n_experts, generator=gen, device=device)[:topk]
        .view(1, topk)
        .contiguous()
        for _ in range(iters)
    ]

    def call(sel, selected_backend=backend):
        if selected_backend == "gemv":
            ext.exl3_gemv_mgemm_gr(
                A,
                trellis,
                C,
                suh,
                A_had,
                svh,
                sel,
                weights,
                bits,
                mcg,
                mul1,
                -1,
                -1,
            )
        else:
            ext.exl3_mgemm(
                A,
                trellis,
                C,
                suh,
                A_had,
                svh,
                sel,
                weights,
                bits,
                -1,
                int(mcg),
                int(mul1),
                -1,
                -1,
                0,
            )

    if check and backend == "gemv":
        call(sels[0], "gemm")
        reference = C[:1].clone() if down else C.clone()
        call(sels[0], "gemv")
        candidate = C[:1] if down else C
        difference = (candidate.float() - reference.float()).abs()
        denominator = float(reference.float().abs().mean())
        relmean = float(difference.mean()) / denominator if denominator else 0.0
        print(
            f"  check/{name}: max_abs={float(difference.max()):.8f} "
            f"relmean={relmean:.8f}"
        )

    for i in range(warmup):
        call(sels[i % iters])
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for i in range(iters):
        start.record()
        call(sels[i])
        end.record()
        torch.cuda.synchronize(device)
        times.append(start.elapsed_time(end) * 1000.0)  # us
    med = statistics.median(times)
    mb = topk * size_k * size_n * bits / 8 / 1e6
    return med, mb, size_k, size_n, bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--backend", choices=("gemv", "int8"), default="gemv")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--split_k", default="0,1,2,4,8,16", help="0 = heuristic default")
    args = ap.parse_args()

    torch.cuda.set_device(args.device)
    name = torch.cuda.get_device_name(args.device)
    print(f"device {args.device} = {name}")
    if args.backend == "int8":
        os.environ["EXL3_INT8_GEMV"] = "1"
    projs = load_experts(args.model, args.layer, args.experts, args.device)
    print(f"loaded layer {args.layer}, {args.experts} experts")

    for sk in [s.strip() for s in args.split_k.split(",")]:
        if sk == "0":
            os.environ.pop("GLM_GEMV_SPLIT_K", None)
            label = "default"
        else:
            os.environ["GLM_GEMV_SPLIT_K"] = sk
            label = f"sk={sk}"
        total = 0.0
        line = []
        for p in ("gate_proj", "up_proj", "down_proj"):
            med, mb, k, n, bits = bench_proj(
                p,
                projs[p],
                args.device,
                args.warmup,
                args.iters,
                args.backend,
                args.check,
            )
            eff = mb / 1e3 / (med / 1e6)  # GB/s
            total += med
            line.append(f"{p} {med:7.1f}us ({eff:6.0f} GB/s)")
        print(
            f"{args.backend + '/' + label:>12}: "
            + "  ".join(line)
            + f"  | layer(g+u+d) {total:7.1f}us"
        )


if __name__ == "__main__":
    main()
