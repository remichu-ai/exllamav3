#!/usr/bin/env python3
"""Isolated S=4 GLM MLA parity/latency probe for b12x decode vs prefill.

This validates the public kernel contract used by the runtime branch.  The
decisive correctness and speed gates still use captured/full-model tensors.
"""

from __future__ import annotations

import argparse
import time

import torch

from b12x.attention.mla.kernel import run_unified_decode
from b12x.attention.mla.prefill import run_unified_prefill
from b12x.attention.mla.reference import pack_mla_kv_cache_reference
from b12x.integration.sparse_mla_scratch import (
    B12XSparseMLAScratchCaps,
    plan_sparse_mla_scratch,
)


def timed_ms(fn, warm: int, reps: int) -> tuple[float, torch.Tensor]:
    out = None
    for _ in range(warm):
        out = fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / reps, out


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--heads", type=int, default=96)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError(f"SM120 required, got {torch.cuda.get_device_capability(device)}")
    generator = torch.Generator(device=device).manual_seed(713)
    k_nope = torch.randn(
        args.context, 512, dtype=torch.bfloat16, device=device, generator=generator
    ) * 0.1
    k_rope = torch.randn(
        args.context, 64, dtype=torch.bfloat16, device=device, generator=generator
    ) * 0.1
    cache = pack_mla_kv_cache_reference(k_nope, k_rope)
    q = torch.randn(
        args.rows, args.heads, 576,
        dtype=torch.bfloat16, device=device, generator=generator,
    ) * 0.1
    indices = torch.stack([
        torch.randperm(args.context - args.rows + row + 1, device=device)[:args.topk]
        for row in range(args.rows)
    ]).to(torch.int32).contiguous()
    active = torch.full(
        (args.rows,), args.topk, dtype=torch.int32, device=device
    )

    caps = B12XSparseMLAScratchCaps(
        device=device,
        num_q_heads=args.heads,
        max_q_rows=args.rows,
        max_batch=args.rows,
        max_width=args.topk,
        max_kv_rows=args.context,
        head_dim=576,
        v_head_dim=512,
        max_chunks_per_row=(args.topk + 63) // 64,
        page_size=64,
        mode="decode",
    )
    plan = plan_sparse_mla_scratch(caps)
    (spec,) = plan.scratch_specs()
    storage = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
    binding = plan.bind(
        scratch=storage,
        q=q,
        selected_indices=indices,
        cache_seqlens_int32=active,
        nsa_cache_seqlens_int32=active,
    )

    def prefill():
        return run_unified_prefill(
            q=q,
            kv_cache=cache,
            topk_indices=indices,
            topk_length=active,
            sm_scale=576 ** -0.5,
            page_block_size=64,
        )[0]

    def decode():
        return run_unified_decode(
            q_all=q,
            swa_k_cache=cache,
            swa_indices=indices,
            swa_topk_lengths=active,
            workspace=binding.scratch,
            sm_scale=576 ** -0.5,
            swa_page_size=64,
        )

    prefill_out = prefill()
    decode_out = decode()
    torch.cuda.synchronize()
    diff = (decode_out.float() - prefill_out.float()).abs()
    row_cos = torch.nn.functional.cosine_similarity(
        decode_out.float().flatten(1), prefill_out.float().flatten(1), dim=1
    )
    prefill_ms, _ = timed_ms(prefill, args.warm, args.reps)
    decode_ms, _ = timed_ms(decode, args.warm, args.reps)
    print(
        f"device={torch.cuda.get_device_name(device)!r} rows={args.rows} "
        f"heads={args.heads} context={args.context} topk={args.topk}"
    )
    print(
        f"parity finite={bool(torch.isfinite(decode_out).all())} "
        f"min_row_cos={float(row_cos.min()):.8f} max_abs={float(diff.max()):.8f}"
    )
    print(
        f"latency prefill_ms={prefill_ms:.4f} decode_ms={decode_ms:.4f} "
        f"saving_ms={prefill_ms - decode_ms:.4f}"
    )
    if float(row_cos.min()) < 0.9995 or float(diff.max()) > 0.03:
        raise SystemExit("FAIL: MLA parity gate")


if __name__ == "__main__":
    main()
