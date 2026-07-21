#!/usr/bin/env python
"""Probe b12x GLM SM120 sparse-MLA prefill MG kernel shapes.

This isolates `b12x.attention.mla.prefill.run_unified_prefill` from the full
model. It uses random-but-valid tensors with the same GLM shapes as MLA
prefill: q [s, 64, 576] bf16, kv_cache [max_tokens, 1, 656] uint8,
topk_indices [s, 2048] int32, topk_length [s] int32.
"""
from __future__ import annotations

import argparse
import os
import torch


def build_indices(device: torch.device, s: int, topk: int, L: int, mode: str):
    if mode == "first_chunk":
        rows = torch.arange(s, device=device, dtype=torch.int32)
        cols = torch.arange(topk, device=device, dtype=torch.int32)
        idx = torch.minimum(cols.unsqueeze(0), rows.unsqueeze(1)).contiguous()
        lengths = torch.clamp(rows + 1, max=topk).contiguous()
    elif mode == "steady":
        idx = torch.randint(0, L, (s, topk), device=device, dtype=torch.int32)
        lengths = torch.full((s,), topk, device=device, dtype=torch.int32)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return idx, lengths


def run_case(run_unified_prefill, args, device_name: str):
    dev = torch.device(device_name)
    torch.cuda.set_device(dev)
    print(f"pid={os.getpid()} device={dev} name={torch.cuda.get_device_name(dev)}")
    print(
        f"shape: s={args.s} max_tokens={args.max_tokens} L={args.L} "
        f"topk={args.topk} mode={args.mode} repeat={args.repeat}",
        flush=True,
    )

    torch.manual_seed(1234)
    q = torch.randn(args.s, 64, 576, device=dev, dtype=torch.bfloat16)
    kv_cache = torch.randint(0, 256, (args.max_tokens, 1, 656), device=dev, dtype=torch.uint8)
    idx, lengths = build_indices(dev, args.s, args.topk, args.L, args.mode)
    print(
        f"idx min={int(idx.min().item())} max={int(idx.max().item())} "
        f"len min={int(lengths.min().item())} max={int(lengths.max().item())}",
        flush=True,
    )

    for i in range(args.repeat):
        out, lse = run_unified_prefill(
            q=q,
            kv_cache=kv_cache,
            topk_indices=idx,
            sm_scale=0.125,
            page_block_size=64,
            topk_length=lengths,
        )
        torch.cuda.synchronize(dev)
        print(
            f"iter {i}: ok out={tuple(out.shape)} {out.dtype} "
            f"lse={tuple(lse.shape)} mean={float(out.float().mean().item()):.6f}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--devices", default="")
    ap.add_argument("--s", type=int, default=2048)
    ap.add_argument("--max_tokens", type=int, default=16640)
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--mode", choices=["first_chunk", "steady"], default="first_chunk")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    from b12x.attention.mla.prefill import run_unified_prefill

    devices = [d.strip() for d in args.devices.split(",") if d.strip()] or [args.device]
    for i, device_name in enumerate(devices):
        if i:
            print("---", flush=True)
        run_case(run_unified_prefill, args, device_name)


if __name__ == "__main__":
    main()
