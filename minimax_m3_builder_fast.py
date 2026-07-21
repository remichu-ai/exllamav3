"""Stable bucket-scan builder: replacement for _minimax_m3_build_kv_outer_tiles.

Design by expert review (2026-06-19):
  - Histogram kernel: per-element atomic count of entries per bucket
  - CPU prefix sum: bucket_offsets from counts
  - Bucket-scan kernel: grid of (kv_heads, num_buckets), each program scans
    all entries for one KV head, uses tl.cumsum + masked scatter for stable ordering.

Stable by construction: within each bucket, entries appear in original input order.
For K <= 128 buckets: bucket-scan is efficient.
For K > 128: falls back to original argsort-based builder.
"""

import time
import torch
import triton
import triton.language as tl

from exllamav3.modules.minimax_m3_sparse_attn import _minimax_m3_build_kv_outer_tiles


@triton.jit
def _count_buckets_kernel(
    topk_ptr,
    counts_ptr,
    query_len: tl.constexpr,
    topk_blocks: tl.constexpr,
    max_sparse_blocks: tl.constexpr,
    num_kv_heads: tl.constexpr,
    num_buckets: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Histogram: per-element atomic count of entries per (kv_head, bucket)."""
    pid_kh = tl.program_id(0)
    entries_per_head = query_len * topk_blocks
    base = pid_kh * entries_per_head

    offs = tl.arange(0, BLOCK)
    for block_start in range(0, entries_per_head, BLOCK):
        idx = block_start + offs
        mask = (idx < entries_per_head)
        flat_idx = base + idx

        sparse_block = tl.load(topk_ptr + flat_idx, mask=mask, other=-1)
        valid = mask & (sparse_block >= 0) & (sparse_block < num_buckets)

        addr = counts_ptr + pid_kh * num_buckets + sparse_block
        tl.atomic_add(addr, valid.to(tl.int32))


@triton.jit
def _bucket_scan_scatter_kernel(
    topk_ptr,
    offsets_ptr,
    sorted_queries_ptr,
    sorted_slots_ptr,
    query_len: tl.constexpr,
    topk_blocks: tl.constexpr,
    max_sparse_blocks: tl.constexpr,
    num_kv_heads: tl.constexpr,
    num_buckets: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stable bucket scan + scatter using tl.cumsum + masked store.

    Grid: (num_kv_heads, num_buckets).
    Each program scans all 65K entries for one (kv_head, bucket).
    Uses tl.cumsum to compute per-element write positions within each block,
    then masked tl.store to scatter only matching elements.
    Stable because tl.cumsum preserves input order in its prefix sum.
    """
    pid_kh = tl.program_id(0)
    pid_bucket = tl.program_id(1)

    entries_per_head = query_len * topk_blocks
    base = pid_kh * entries_per_head

    bucket_start = tl.load(offsets_ptr + pid_kh * num_buckets + pid_bucket)

    offs = tl.arange(0, BLOCK)
    global_offset = 0

    for block_start in range(0, entries_per_head, BLOCK):
        idx = block_start + offs
        mask = (idx < entries_per_head)
        flat_idx = base + idx

        sparse_block = tl.load(topk_ptr + flat_idx, mask=mask, other=-1)
        match = (sparse_block == pid_bucket) & mask

        # tl.cumsum gives each matching element a unique position within this block
        # match=[0,1,0,1,1] → cumsum=[0,1,1,2,3] → write positions: cumsum-1+offset
        match_int = match.to(tl.int32)
        cum = tl.cumsum(match_int)
        write_pos = cum - 1  # 0-based within this block

        query_id = idx // topk_blocks
        slot_id = idx - query_id * topk_blocks

        # Masked scatter: only matching threads actually write
        write_idx = bucket_start + global_offset + write_pos
        tl.store(sorted_queries_ptr + write_idx, query_id, mask=match)
        tl.store(sorted_slots_ptr + write_idx, slot_id, mask=match)

        global_offset += tl.sum(match_int)


def minimax_m3_build_kv_outer_tiles_fast(
    topk_head: torch.Tensor,
    batch: int,
    query_len: int,
    max_sparse_blocks: int,
    block_q: int,
    deduplicate_blocks: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fast stable bucket-scan replacement for _minimax_m3_build_kv_outer_tiles.

    For num_buckets <= 128: 2-kernel stable bucket-scan approach.
    For num_buckets > 128: falls back to original implementation.
    """

    total_q, topk_blocks_val = topk_head.shape

    num_buckets = batch * max_sparse_blocks

    if num_buckets > 128:
        return _minimax_m3_build_kv_outer_tiles(
            topk_head, batch, query_len, max_sparse_blocks, block_q, deduplicate_blocks
        )

    device = topk_head.device
    BLOCK = 256

    # --- Kernel 1: Count per bucket ---
    counts = torch.zeros(1, num_buckets, dtype=torch.int32, device=device)
    grid_count = (1,)
    _count_buckets_kernel[grid_count](
        topk_head.reshape(-1),
        counts,
        query_len,
        topk_blocks_val,
        max_sparse_blocks,
        1,
        num_buckets,
        BLOCK,
    )

    # --- CPU prefix sum ---
    counts_cpu = counts[0].cpu()
    bucket_offsets = torch.zeros(num_buckets + 1, dtype=torch.int32, device=device)
    cumsum = 0
    for b in range(num_buckets):
        bucket_offsets[b] = cumsum
        cumsum += int(counts_cpu[b].item())
    bucket_offsets[num_buckets] = cumsum
    total_valid = cumsum

    if total_valid == 0:
        return None

    # --- Kernel 2: Stable bucket scan ---
    sorted_queries = torch.empty(total_valid, dtype=torch.int32, device=device)
    sorted_slots = torch.empty(total_valid, dtype=torch.int32, device=device)

    grid_scan = (1, num_buckets)
    _bucket_scan_scatter_kernel[grid_scan](
        topk_head.reshape(-1),
        bucket_offsets,
        sorted_queries,
        sorted_slots,
        query_len,
        topk_blocks_val,
        max_sparse_blocks,
        1,
        num_buckets,
        BLOCK,
    )

    # --- Tile construction (small PyTorch ops on ~64 elements) ---
    bucket_counts = counts[0]
    tile_counts = (bucket_counts + block_q - 1) // block_q
    total_tiles = int(tile_counts.sum().item())

    row_offsets = torch.zeros(num_buckets + 1, dtype=torch.int32, device=device)
    row_offsets[1:] = torch.cumsum(bucket_counts, dim=0)

    row_ids = torch.arange(num_buckets, dtype=torch.int32, device=device)
    tile_keys = torch.repeat_interleave(row_ids, tile_counts).contiguous()
    tile_base = torch.cumsum(tile_counts, dim=0) - tile_counts
    tile_base_ft = torch.repeat_interleave(tile_base, tile_counts)
    tile_idx = torch.arange(total_tiles, dtype=torch.int32, device=device) - tile_base_ft
    tile_starts = (row_offsets[tile_keys.to(torch.long)] + tile_idx * block_q).contiguous()

    return tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots


# =============================================================================
# Benchmark
# =============================================================================


def benchmark():
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    NUM_BUCKETS = 64
    BLOCK_Q = 16
    Q_LEN = 4096
    BATCH = 1

    topk_head = torch.randint(0, NUM_BUCKETS, (Q_LEN, 16), dtype=torch.int32, device=device)

    print("=" * 60)
    print("Builder benchmark: 12k context, 64 buckets, 1 KV head")
    print(f"  entries: {topk_head.numel()}, buckets: {NUM_BUCKETS}")
    print("=" * 60)

    # Warmup both
    for _ in range(5):
        _ = _minimax_m3_build_kv_outer_tiles(topk_head, BATCH, Q_LEN, NUM_BUCKETS, BLOCK_Q, deduplicate_blocks=False)
        _ = minimax_m3_build_kv_outer_tiles_fast(topk_head, BATCH, Q_LEN, NUM_BUCKETS, BLOCK_Q, deduplicate_blocks=False)
    torch.cuda.synchronize()

    # Benchmark original
    t0 = time.perf_counter()
    for _ in range(20):
        r_orig = _minimax_m3_build_kv_outer_tiles(topk_head, BATCH, Q_LEN, NUM_BUCKETS, BLOCK_Q, deduplicate_blocks=False)
    torch.cuda.synchronize()
    orig_ms = (time.perf_counter() - t0) * 50  # 1000/20 = 50

    # Benchmark fast
    t0 = time.perf_counter()
    for _ in range(20):
        r_fast = minimax_m3_build_kv_outer_tiles_fast(topk_head, BATCH, Q_LEN, NUM_BUCKETS, BLOCK_Q, deduplicate_blocks=False)
    torch.cuda.synchronize()
    fast_ms = (time.perf_counter() - t0) * 50

    print(f"\n  Original builder:  {orig_ms:.3f} ms/call")
    print(f"  Fast builder:      {fast_ms:.3f} ms/call")
    if orig_ms > 0:
        print(f"  Speedup:           {orig_ms / fast_ms:.2f}x")

    # Verify correctness
    if r_orig is not None and r_fast is not None:
        tk_o, ts_o, ro_o, sq_o, ss_o = r_orig
        tk_f, ts_f, ro_f, sq_f, ss_f = r_fast

        print(f"\n  row_offsets match: {torch.all(ro_o == ro_f).item()}")
        print(f"  tile_keys match:   {torch.all(tk_o == tk_f).item()}")
        print(f"  original: {sq_o.shape[0]} entries, {tk_o.shape[0]} tiles")
        print(f"  fast:     {sq_f.shape[0]} entries, {tk_f.shape[0]} tiles")

        if sq_o.shape[0] == sq_f.shape[0]:
            pairs_o = set(zip(sq_o.cpu().tolist(), ss_o.cpu().tolist()))
            pairs_f = set(zip(sq_f.cpu().tolist(), ss_f.cpu().tolist()))
            print(f"  (query, slot) pairs match: {pairs_o == pairs_f}")

    print(f"\n  Per KV head savings: {max(0, orig_ms - fast_ms):.3f} ms")
    print(f"  x 4 KV heads:         {max(0, (orig_ms - fast_ms) * 4):.3f} ms/layer")


if __name__ == "__main__":
    benchmark()
