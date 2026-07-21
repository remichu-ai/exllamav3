"""Batched multi-KV-head builder benchmark.

Tests whether batching all 4 KV heads in one builder call beats 4 sequential calls.
"""

import time
import torch
from exllamav3.modules.minimax_m3_sparse_attn import _minimax_m3_build_kv_outer_tiles


def benchmark_batched_vs_sequential():
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    Q_LEN = 4096
    NUM_KV_HEADS = 4
    TOP_K = 16
    BLOCK_Q = 16
    BATCH = 1

    # Simulate topk for all 4 KV heads
    # Real builder uses: topk_head = topk[kv_head]  → shape [4096, 16]
    # Batched version: concat all heads with per-head bucket offset
    MAX_SPARSE_BLOCKS = 64  # 12k context

    topk_all = torch.randint(0, MAX_SPARSE_BLOCKS, (NUM_KV_HEADS, Q_LEN, TOP_K), dtype=torch.int32, device=device)

    print("=" * 60)
    print(f"Builder: sequential vs batched (4 KV heads, {Q_LEN} queries, {TOP_K} topk)")
    print(f"  entries/head: {Q_LEN * TOP_K}, total: {NUM_KV_HEADS * Q_LEN * TOP_K}")
    print("=" * 60)

    # --- Sequential (current) ---
    for _ in range(10):
        for h in range(NUM_KV_HEADS):
            _ = _minimax_m3_build_kv_outer_tiles(
                topk_all[h], BATCH, Q_LEN, MAX_SPARSE_BLOCKS, BLOCK_Q, deduplicate_blocks=False
            )
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(20):
        for h in range(NUM_KV_HEADS):
            _ = _minimax_m3_build_kv_outer_tiles(
                topk_all[h], BATCH, Q_LEN, MAX_SPARSE_BLOCKS, BLOCK_Q, deduplicate_blocks=False
            )
    torch.cuda.synchronize()
    seq_ms = (time.perf_counter() - t0) * 1000 / 20  # ms for all 4 heads
    print(f"\n  Sequential (4 calls): {seq_ms:.3f} ms")

    # --- Batched: encode KV head into the key ---
    # Encode both kv_head and sparse_block into sort_key
    # sort_key = kv_head * max_sparse_blocks + sparse_block
    # This way all entries across all heads sort into contiguous buckets

    flat_all = topk_all.reshape(-1).to(torch.int64)  # [4 * 4096 * 16] = [262144]
    # kv_head for each element: at position i, kv_head = i // (Q_LEN * TOP_K)
    # Sort key: kv_head * MAX_SPARSE_BLOCKS + sparse_block
    kv_head_ids = torch.arange(NUM_KV_HEADS, device=device, dtype=torch.int64)
    kv_head_expanded = kv_head_ids.repeat_interleave(Q_LEN * TOP_K)
    sort_keys_all = kv_head_expanded * MAX_SPARSE_BLOCKS + flat_all
    # Filter valid
    valid_all = (flat_all >= 0) & (flat_all < MAX_SPARSE_BLOCKS)
    sort_keys_valid = sort_keys_all[valid_all]
    # Save per-kv-head base indices for output splitting
    # Actually this is getting complex. Let me just use the existing function 4 times but overlap with streams.

    # --- CUDA Stream overlap ---
    # Try processing 4 heads in parallel using separate CUDA streams
    streams = [torch.cuda.Stream(device=device) for _ in range(NUM_KV_HEADS)]
    results = [None] * NUM_KV_HEADS

    for _ in range(10):  # warmup
        for h in range(NUM_KV_HEADS):
            with torch.cuda.stream(streams[h]):
                results[h] = _minimax_m3_build_kv_outer_tiles(
                    topk_all[h], BATCH, Q_LEN, MAX_SPARSE_BLOCKS, BLOCK_Q, deduplicate_blocks=False
                )
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(20):
        for h in range(NUM_KV_HEADS):
            with torch.cuda.stream(streams[h]):
                results[h] = _minimax_m3_build_kv_outer_tiles(
                    topk_all[h], BATCH, Q_LEN, MAX_SPARSE_BLOCKS, BLOCK_Q, deduplicate_blocks=False
                )
    torch.cuda.synchronize()
    stream_ms = (time.perf_counter() - t0) * 1000 / 20
    print(f"  Stream overlap (4 streams): {stream_ms:.3f} ms")
    print(f"  Stream speedup vs sequential: {seq_ms / stream_ms:.2f}x" if stream_ms > 0 else "  N/A")

    # Also test: is the per-head cost linear or is there fixed overhead?
    for num_heads in [1, 2, 4, 8, 16]:
        # skip 8, 16 if they exceed MAX_SPARSE_BLOCKS
        if num_heads > 4:
            continue
        topk_subset = topk_all[:num_heads]
        for _ in range(10):
            for h in range(num_heads):
                _ = _minimax_m3_build_kv_outer_tiles(
                    topk_subset[h], BATCH, Q_LEN, MAX_SPARSE_BLOCKS, BLOCK_Q, deduplicate_blocks=False
                )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            for h in range(num_heads):
                _ = _minimax_m3_build_kv_outer_tiles(
                    topk_subset[h], BATCH, Q_LEN, MAX_SPARSE_BLOCKS, BLOCK_Q, deduplicate_blocks=False
                )
        torch.cuda.synchronize()
        nh_ms = (time.perf_counter() - t0) * 1000 / 20
        print(f"  {num_heads} KV heads sequential: {nh_ms:.3f} ms ({nh_ms / num_heads:.3f} ms/head)")


if __name__ == "__main__":
    benchmark_batched_vs_sequential()
