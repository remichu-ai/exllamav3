#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time

import torch

from exllamav3.ext import exllamav3_ext as ext


def bench(fn, repeats: int) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic correctness/speed test for GLM fused MLA decode attention")
    parser.add_argument("-L", type=int, default=4096, help="KV/context length")
    parser.add_argument("--decode", type=int, default=16, help="benchmark repeats")
    parser.add_argument("--chunk", type=int, default=256, help="KV chunk size for fused kernel")
    parser.add_argument("--impl", choices=("scalar", "tiled", "llama"), default="llama", help="fused kernel implementation")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.impl == "llama":
        fused_name = "glm_mla_attn_decode_llama"
    elif args.impl == "tiled":
        fused_name = "glm_mla_attn_decode_tiled"
    else:
        fused_name = "glm_mla_attn_decode"
    if not hasattr(ext, fused_name):
        raise SystemExit(f"extension does not expose {fused_name}; rebuild exllamav3_ext")
    fused = getattr(ext, fused_name)
    atol = args.atol if args.atol is not None else (2e-3 if args.impl in ("tiled", "llama") else 5e-4)
    rtol = args.rtol if args.rtol is not None else 5e-3

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    scale = 1.0 / math.sqrt(576.0)

    # Keep logits moderately conditioned so the max-diff check tests arithmetic,
    # not near one-hot softmax sensitivity from random huge scores.
    q = (torch.randn(64, 576, device=device, dtype=torch.float32) * 0.25).contiguous()
    q_fused = q.half().contiguous() if args.impl in ("tiled", "llama") else q
    latent = (torch.randn(args.L, 576, device=device, dtype=torch.float16) * 0.25).contiguous()
    out = torch.empty(64, 512, device=device, dtype=torch.float32)

    fused(q_fused, latent, out, args.chunk, scale)
    torch.cuda.synchronize()

    ref_q = q_fused.float() if args.impl in ("tiled", "llama") else q
    ref_scores = (ref_q @ latent.float().t()) * scale
    ref = torch.softmax(ref_scores, dim=-1) @ latent[:, :512].float()
    torch.cuda.synchronize()

    diff = (out - ref).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    ref_abs = ref.abs().max().item()
    rel = max_abs / max(ref_abs, 1e-12)
    ok = torch.allclose(out, ref, atol=atol, rtol=rtol)

    fused_ms = bench(lambda: fused(q_fused, latent, out, args.chunk, scale), args.decode)
    torch_ms = bench(lambda: torch.softmax((ref_q @ latent.float().t()) * scale, dim=-1) @ latent[:, :512].float(), args.decode)

    print(f"L={args.L} chunk={args.chunk} impl={args.impl} repeats={args.decode}")
    print(f"correct={ok} max_abs={max_abs:.6g} mean_abs={mean_abs:.6g} rel_to_ref_max={rel:.6g}")
    print(f"fused_ms={fused_ms:.3f} torch_ms={torch_ms:.3f} speedup={torch_ms / fused_ms:.3f}x")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
