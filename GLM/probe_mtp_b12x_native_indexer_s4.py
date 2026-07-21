#!/usr/bin/env python3
"""Isolated S=4 GLM b12x fused-paged indexer quality/latency probe."""

from __future__ import annotations

import argparse
import time

import torch

from b12x.attention.indexer.paged import index_topk_fp8
from b12x.attention.indexer.reference import pack_index_k_cache_reference
from b12x.attention.indexer.scratch import (
    B12XIndexerScratchCaps,
    INDEXER_SOURCE_LAYOUT_PAGED,
    plan_indexer_scratch,
)


def timed_ms(fn, warm: int, reps: int) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / reps


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device)
    rows, heads, dim = 4, 32, 128
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError(f"SM120 required, got {torch.cuda.get_device_capability(device)}")
    generator = torch.Generator(device=device).manual_seed(714)
    q = torch.randn(rows, heads, dim, device=device, generator=generator) * 0.1
    k = torch.randn(args.context, dim, device=device, generator=generator) * 0.1
    weights = torch.randn(rows, heads, device=device, generator=generator).float()
    weights *= heads ** -0.5 * dim ** -0.5
    q_fp8 = q.clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
    cache = pack_index_k_cache_reference(k)
    pages = cache.shape[0]
    page_table = torch.arange(
        pages, dtype=torch.int32, device=device
    ).unsqueeze(0).repeat(rows, 1).contiguous()
    seqlens = torch.arange(
        args.context - rows + 1, args.context + 1,
        dtype=torch.int32, device=device,
    )
    plan = plan_indexer_scratch(B12XIndexerScratchCaps(
        device=device,
        source_layout=INDEXER_SOURCE_LAYOUT_PAGED,
        num_q_heads=heads,
        max_q_rows=rows,
        max_batch=rows,
        max_page_table_width=pages,
        topk=args.topk,
        page_size=64,
        mode="decode",
        route="paged_fused",
    ))
    (spec,) = plan.scratch_specs()
    storage = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
    out = torch.empty(rows, args.topk, dtype=torch.int32, device=device)
    scores = torch.empty(rows, args.topk, dtype=torch.float32, device=device)
    binding = plan.bind(
        scratch=storage,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=heads,
        output_physical_slots=False,
    )

    def native():
        return index_topk_fp8(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=cache,
            binding=binding,
            topk=args.topk,
            expected_num_q_heads=heads,
            out_indices=out,
            out_scores=scores,
        )

    def current():
        score = torch.einsum("shd,td->sht", q, k) * dim ** -0.5
        score = torch.relu(score)
        wp = weights / (heads ** -0.5 * dim ** -0.5) * heads ** -0.5
        score = torch.einsum("sh,sht->st", wp, score)
        key_pos = torch.arange(args.context, device=device)
        score.masked_fill_(key_pos[None] >= seqlens[:, None], float("-inf"))
        return score.topk(args.topk, dim=-1).indices.to(torch.int32)

    native_idx = native().clone()
    current_idx = current()
    torch.cuda.synchronize()
    overlaps = []
    for row in range(rows):
        overlaps.append(float(torch.isin(native_idx[row], current_idx[row]).float().mean()))
    native_ms = timed_ms(native, args.warm, args.reps)
    current_ms = timed_ms(current, args.warm, args.reps)
    print(
        f"device={torch.cuda.get_device_name(device)!r} rows={rows} heads={heads} "
        f"context={args.context} topk={args.topk} route={plan.layout.route}"
    )
    print(
        f"overlap median={float(torch.tensor(overlaps).median()):.6f} "
        f"minimum={min(overlaps):.6f} rows={overlaps}"
    )
    print(
        f"latency current_ms={current_ms:.4f} native_ms={native_ms:.4f} "
        f"saving_ms={current_ms - native_ms:.4f}"
    )
    if float(torch.tensor(overlaps).median()) < 0.99 or min(overlaps) < 0.97:
        raise SystemExit("FAIL: indexer overlap gate")


if __name__ == "__main__":
    main()
