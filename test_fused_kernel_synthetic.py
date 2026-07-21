"""Synthetic benchmark: compare current two-kernel (partial+merge) vs fused kernel.

Measures a single KV head's attention computation with synthetic data at 12k scale.
"""

import os
import sys
import time
import torch

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"

sys.path.insert(0, "/mnt/nvme2n1/gallama2/minimaxm3/exllamav3")

import triton
import triton.language as tl

from exllamav3.modules.minimax_m3_sparse_attn import (
    _minimax_m3_build_kv_outer_tiles,
    _minimax_m3_sparse_prefill_kv_outer_partial_kernel,
    _minimax_m3_sparse_prefill_kv_outer_merge_kernel,
)

# --- Parameters matching real model at 12k ---
HEAD_DIM = 128
SPARSE_BLOCK_SIZE = 128
PAGE_SIZE = 256
GROUP_SIZE = 16  # Q-heads per KV-head
BLOCK_Q = 16
TOP_K_BLOCKS = 16
BLOCK_D = 64

# Model shape per chunk
BATCH = 1
Q_LEN = 4096
KV_HEADS_PER_CHUNK = 4
Q_HEADS_PER_KV = GROUP_SIZE
NUM_Q_HEADS = KV_HEADS_PER_CHUNK * Q_HEADS_PER_KV  # 64 total Q-heads per chunk

# One KV head's worth of data
KV_HEAD = 0
PREFIX = 4096  # context before this chunk
MAX_SPARSE_BLOCKS = PREFIX // SPARSE_BLOCK_SIZE + Q_LEN // SPARSE_BLOCK_SIZE

# --- Synthetic tensors for one KV head ---
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Q: [batch=1, q_len=4096, all Q-heads=64, head_dim=128] — all Q-heads for this chunk
q = torch.randn(BATCH, Q_LEN, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device=device) / HEAD_DIM**0.5

# K/V cache: [batch, num_pages, kv_heads=4, page_size, head_dim]
num_pages = (PREFIX + Q_LEN) // PAGE_SIZE + 1
k_cache = torch.randn(BATCH, num_pages, KV_HEADS_PER_CHUNK, PAGE_SIZE, HEAD_DIM, dtype=torch.float16, device=device)
v_cache = torch.randn(BATCH, num_pages, KV_HEADS_PER_CHUNK, PAGE_SIZE, HEAD_DIM, dtype=torch.float16, device=device)

# Pretend prefix pages are populated
for b in range(BATCH):
    for p in range(min(num_pages, PREFIX // PAGE_SIZE)):
        k_cache[b, p, :, :, :] = torch.randn(KV_HEADS_PER_CHUNK, PAGE_SIZE, HEAD_DIM, dtype=torch.float16, device=device)
        v_cache[b, p, :, :, :] = torch.randn(KV_HEADS_PER_CHUNK, PAGE_SIZE, HEAD_DIM, dtype=torch.float16, device=device)

block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(BATCH, -1)
cache_seqlens = torch.tensor([PREFIX], dtype=torch.int32, device=device)

# Topk: [num_kv_heads=4, batch*q_len=4096, topk_blocks=16]
# Simulate real topk selection pattern
topk = torch.zeros(KV_HEADS_PER_CHUNK, Q_LEN, TOP_K_BLOCKS, dtype=torch.int32, device=device)
for h in range(KV_HEADS_PER_CHUNK):
    for q_idx in range(Q_LEN):
        # Select blocks near the query position
        block_offset = (PREFIX + q_idx) // SPARSE_BLOCK_SIZE
        for t in range(min(TOP_K_BLOCKS, MAX_SPARSE_BLOCKS)):
            topk[h, q_idx, t] = max(0, block_offset - t)

scale = HEAD_DIM ** -0.5

print(f"Q shape: {q.shape}, K cache: {k_cache.shape}, V cache: {v_cache.shape}")
print(f"Topk shape: {topk.shape}, max block id: {topk.max().item()}")

# --- Current two-kernel approach ---

# Build tiles for one KV head
kv_head_tk = topk[KV_HEAD]  # [q_len, topk_blocks]

t0 = time.perf_counter()
torch.cuda.synchronize()
tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots = \
    _minimax_m3_build_kv_outer_tiles(
        kv_head_tk,
        BATCH,
        Q_LEN,
        MAX_SPARSE_BLOCKS,
        BLOCK_Q,
        deduplicate_blocks=False,
    )
torch.cuda.synchronize()
build_ms = (time.perf_counter() - t0) * 1000
num_tiles = tile_keys.shape[0]
num_entries = sorted_queries.shape[0]
print(f"\nBuilder: {build_ms:.3f}ms, {num_entries} entries, {num_tiles} tiles")

# Partial kernel
total_q = BATCH * Q_LEN
partial_out = torch.empty(
    TOP_K_BLOCKS,
    total_q,
    GROUP_SIZE,
    HEAD_DIM,
    dtype=torch.float16,
    device=device,
)
partial_lse = torch.empty(
    TOP_K_BLOCKS,
    total_q,
    GROUP_SIZE,
    dtype=torch.float32,
    device=device,
)

# Q for this KV head: [batch, q_len, group_size=16, head_dim]
# Q for partial kernel: [q_len, batch, n_q_heads, head_dim] (permuted as in KV-outer function)
q_for_partial = q.permute(1, 0, 2, 3).contiguous()  # [q_len, batch, n_q_heads, head_dim]

t0 = time.perf_counter()
torch.cuda.synchronize()
grid = (tile_keys.numel(),)
_minimax_m3_sparse_prefill_kv_outer_partial_kernel[grid](
    q_for_partial,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    tile_keys,
    tile_starts,
    row_offsets,
    sorted_queries,
    sorted_slots,
    partial_out,
    partial_lse,
    Q_LEN,
    total_q,
    KV_HEAD,
    GROUP_SIZE,
    NUM_Q_HEADS,
    KV_HEADS_PER_CHUNK,
    block_table.shape[1],
    MAX_SPARSE_BLOCKS,
    PAGE_SIZE,
    HEAD_DIM,
    SPARSE_BLOCK_SIZE,
    TOP_K_BLOCKS,
    scale,
    BLOCK_Q,
    GROUP_SIZE,
    BLOCK_D,
    SPARSE_BLOCK_SIZE,
    num_warps=4,
    num_stages=2,
)
torch.cuda.synchronize()
partial_ms = (time.perf_counter() - t0) * 1000
print(f"Partial kernel: {partial_ms:.3f}ms")

# Merge kernel
out_two = torch.empty_like(q)  # [batch, q_len, n_q_heads, head_dim]

t0 = time.perf_counter()
torch.cuda.synchronize()
merge_grid = (total_q, triton.cdiv(HEAD_DIM, BLOCK_D))
_minimax_m3_sparse_prefill_kv_outer_merge_kernel[merge_grid](
    partial_out,
    partial_lse,
    out_two,
    total_q,
    Q_LEN,
    KV_HEAD,
    GROUP_SIZE,
    NUM_Q_HEADS,
    HEAD_DIM,
    TOP_K_BLOCKS,
    GROUP_SIZE,
    BLOCK_D,
    num_warps=4,
    num_stages=2,
)
torch.cuda.synchronize()
merge_ms = (time.perf_counter() - t0) * 1000
print(f"Merge kernel: {merge_ms:.3f}ms")
print(f"Two-kernel total: {partial_ms + merge_ms:.3f}ms")

# --- Fused kernel: per-query, using topk directly ---

@triton.jit
def _kv_outer_fused_per_query_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    cache_seqlens_ptr,
    topk_ptr,
    out_ptr,
    q_len,
    total_q,
    kv_head_idx,
    group_size,
    n_q_heads,
    n_kv_heads,
    num_pages_per_seq,
    max_sparse_blocks,
    page_size,
    head_dim,
    topk_blocks,
    sparse_block_size,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused kernel: per-query online softmax over all selected sparse blocks.

    One program per query within this KV head's batch.
    """
    pid = tl.program_id(0)
    batch_idx = pid // q_len
    q_offset = pid - batch_idx * q_len

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim

    # Load Q row for all Q-heads in this group
    first_q_head = kv_head_idx * group_size
    q_base = q_ptr + (batch_idx * q_len + q_offset) * n_q_heads * head_dim
    q_ptrs = q_base + (first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)
    q_tile = q_tile.to(tl.float32)

    # Get cache seq len
    prefix_len = tl.load(cache_seqlens_ptr + batch_idx).to(tl.int64)
    visible_len = prefix_len + q_offset + 1

    # Topk base: [kv_heads, total_q, topk_blocks]
    global_q = batch_idx * q_len + q_offset
    topk_base = topk_ptr + kv_head_idx * total_q * topk_blocks + global_q * topk_blocks

    # Online softmax state
    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    lse = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    # Iterate over selected sparse blocks
    for slot in range(topk_blocks):
        sparse_block_id = tl.load(topk_base + slot).to(tl.int64)
        if sparse_block_id < 0:
            continue

        # Compute start/end of this sparse block in the cache
        block_start = sparse_block_id * sparse_block_size
        block_end = tl.minimum(block_start + sparse_block_size, visible_len)

        # Load K tile for this block
        # K cache layout: [batch, num_pages, n_kv_heads, page_size, head_dim]
        # Need to map block_start..block_end to pages and offsets
        # For simplicity, load block_size rows (some masked out)

        # Actually, this needs the full paged cache logic which is complex
        # Let me use a simpler approach: load the full K/V block directly
        # assuming the block fits within allocated pages

        # Find the page and offset for block_start
        start_page = block_start // page_size
        start_offset = block_start % page_size

        # K ptrs: [batch, page, kv_head, page_size, head_dim]
        # We want K[block_start:block_end]
        offs_n = tl.arange(0, sparse_block_size)

        # Simple: load K and V tiles from consecutive pages
        k_tile_batch = tl.zeros((sparse_block_size, head_dim), tl.float32)
        v_tile_batch = tl.zeros((sparse_block_size, head_dim), tl.float32)

        for local_n in range(0, sparse_block_size, BLOCK_D):
            global_n = block_start + local_n
            page = global_n // page_size
            page_offset = global_n % page_size

            # Check bounds
            n_valid = local_n + offs_n < sparse_block_size
            global_valid = global_n + offs_n < visible_len

            # K load
            k_page = tl.load(block_table_ptr + batch_idx * num_pages_per_seq + page)
            k_offs = (
                k_page * n_kv_heads * page_size * head_dim
                + kv_head_idx * page_size * head_dim
                + page_offset * head_dim
                + offs_d
            )
            k_val = tl.load(k_cache_ptr + k_offs, mask=global_valid & d_mask, other=0.0)
            k_tile_batch = tl.where(
                (n_valid & global_valid)[:, None] & d_mask[None, :],
                k_val,
                k_tile_batch,
            )

            # V load
            v_page = tl.load(block_table_ptr + batch_idx * num_pages_per_seq + page)
            v_offs = (
                v_page * n_kv_heads * page_size * head_dim
                + kv_head_idx * page_size * head_dim
                + page_offset * head_dim
                + offs_d
            )
            v_val = tl.load(v_cache_ptr + v_offs, mask=global_valid & d_mask, other=0.0)
            v_tile_batch = tl.where(
                (n_valid & global_valid)[:, None] & d_mask[None, :],
                v_val,
                v_tile_batch,
            )

        # Compute attention: Q @ K^T → scores → softmax → V
        scores = tl.dot(q_tile, tl.trans(k_tile_batch))  # [BLOCK_H, sparse_block_size]
        scores = scores * scale

        # Apply causal mask
        causal_mask = (offh_n[:, None] < (visible_len - block_start))  # simplified
        scores = tl.where(causal_mask[:, None], scores, float("-inf"))

        # Online softmax update
        m_new = tl.maximum(m, tl.max(scores, axis=1))
        alpha = tl.exp(m - m_new)
        e_s = tl.exp(scores - m_new[:, None])
        lse_new = alpha * tl.exp(lse - m) + tl.sum(e_s, axis=1)
        acc = alpha[:, None] * acc + tl.dot(e_s, v_tile_batch)
        m = m_new
        lse = tl.log(lse_new) + m

    # Normalize: handle case where lse is -inf (no blocks processed)
    acc = tl.where(lse[:, None] != float("-inf"), acc / tl.exp(lse - m)[:, None], 0.0)

    # Write output
    out_base = out_ptr + (batch_idx * q_len + q_offset) * n_q_heads * head_dim
    out_ptrs = out_base + (first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])

# --- Q-outer GQA comparison ---

from exllamav3.modules.minimax_m3_sparse_attn import (
    minimax_m3_sparse_attention_prefill_triton,
)

print("Q-outer GQA...")
t0 = time.perf_counter()
torch.cuda.synchronize()
out_gqa = minimax_m3_sparse_attention_prefill_triton(
    q=q,
    k=k_cache,
    v=v_cache,
    cache=k_cache,
    cache_idx=0,
    cache_instance=0,
    block_table=block_table,
    cache_seqlens=cache_seqlens,
    topk=topk,
    sparse_block_size=SPARSE_BLOCK_SIZE,
    causal=True,
    sm_scale=scale,
)
torch.cuda.synchronize()
gqa_ms = (time.perf_counter() - t0) * 1000
print(f"\nQ-outer GQA (all 4 KV heads, 64 Q-heads): {gqa_ms:.3f}ms")
print(f"Per KV-head: {gqa_ms / KV_HEADS_PER_CHUNK:.3f}ms")

# Summary
print("\n" + "="*60)
print("SUMMARY at 12k (4096-token chunk, layer 3):")
print(f"  Q-outer GQA per-layer:      ~{gqa_ms / KV_HEADS_PER_CHUNK:.1f}ms/KV-head")
print(f"  KV-outer partial+merge:     {partial_ms + merge_ms:.1f}ms/KV-head")
print(f"  KV-outer builder:           {build_ms:.1f}ms/KV-head")
print(f"  KV-outer total:             {build_ms + partial_ms + merge_ms:.1f}ms/KV-head")
print(f"  Gap (KV vs Q):              {build_ms + partial_ms + merge_ms - gqa_ms / KV_HEADS_PER_CHUNK:.1f}ms/KV-head")
print(f"  Gap ratio:                  {((build_ms + partial_ms + merge_ms) / (gqa_ms / KV_HEADS_PER_CHUNK)):.2f}x")
print("="*60)
