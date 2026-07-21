from __future__ import annotations

import torch

from ..constants import PAGE_SIZE
from .minimax_m3_indexer import SPARSE_BLOCK_SIZE, _num_sparse_blocks

try:
    import triton
    import triton.language as tl
    has_triton = True
except ImportError:
    has_triton = False

    class _DummyTritonLanguage:
        constexpr = object()

    class _DummyTriton:
        @staticmethod
        def jit(*args, **kwargs):
            def decorator(fn):
                return fn
            return decorator

        @staticmethod
        def cdiv(a, b):
            return (a + b - 1) // b

        @staticmethod
        def next_power_of_2(x):
            return 1 << (x - 1).bit_length()

    triton = _DummyTriton()
    tl = _DummyTritonLanguage()


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


@triton.jit
def _compare_and_swap(x, ids, flip, i: tl.constexpr, n_dims: tl.constexpr):
    n_outer: tl.constexpr = x.numel >> n_dims
    shape: tl.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]
    y = tl.reshape(x, shape)
    mask = tl.arange(0, 2)[None, :, None]
    left = tl.broadcast_to(tl.sum(y * (1 - mask), 1)[:, None, :], shape)
    right = tl.broadcast_to(tl.sum(y * mask, 1)[:, None, :], shape)
    left = tl.reshape(left, x.shape)
    right = tl.reshape(right, x.shape)
    y_idx = tl.reshape(ids, shape)
    left_idx = tl.broadcast_to(tl.sum(y_idx * (1 - mask), 1)[:, None, :], shape)
    right_idx = tl.broadcast_to(tl.sum(y_idx * mask, 1)[:, None, :], shape)
    left_idx = tl.reshape(left_idx, x.shape).to(y_idx.dtype)
    right_idx = tl.reshape(right_idx, x.shape).to(y_idx.dtype)
    idtype = tl.core.get_int_dtype(bitwidth=x.dtype.primitive_bitwidth, signed=True)
    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)
    cond = (left > right) != flip
    ret = ix ^ tl.where(cond, ileft ^ iright, tl.zeros_like(ix))
    new_ids = ids ^ tl.where(cond, left_idx ^ right_idx, tl.zeros_like(ids))
    return ret.to(x.dtype, bitcast=True), new_ids


@triton.jit
def _bitonic_merge(x, ids, stage: tl.constexpr, order: tl.constexpr, n_dims: tl.constexpr):
    tl.static_assert(stage <= n_dims)
    if order == 2:
        n_outer: tl.constexpr = x.numel >> n_dims
        shape: tl.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2**stage]
        flip = tl.reshape(
            tl.broadcast_to(tl.arange(0, 2)[None, :, None], shape), x.shape
        )
    else:
        flip = order
    for i in tl.static_range(stage):
        x, ids = _compare_and_swap(x, ids, flip, i + (n_dims - stage), n_dims)
    return x, ids


@triton.jit
def _index_block_score_kernel(
    q_ptr,
    ik_cache_ptr,
    score_ptr,
    block_table_ptr,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    num_idx_heads,
    head_dim: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_page,
    stride_ik_pos,
    stride_ik_d,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    CACHE_PAGE_SIZE: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // num_idx_heads
    pid_h = pid_bh % num_idx_heads

    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if BLOCK_SIZE_Q * pid_q >= q_len:
        return

    q_ptrs = tl.make_block_ptr(
        base=q_ptr + seq_start * stride_q_n + pid_h * stride_q_h,
        shape=(q_len, head_dim),
        strides=(stride_q_n, stride_q_d),
        offsets=(pid_q * BLOCK_SIZE_Q, 0),
        block_shape=(BLOCK_SIZE_Q, head_dim),
        order=(1, 0),
    )
    q = tl.load(q_ptrs, boundary_check=(0,), padding_option="zero")
    q_start = prefix_len + pid_q * BLOCK_SIZE_Q

    off_q = tl.arange(0, BLOCK_SIZE_Q) + pid_q * BLOCK_SIZE_Q + prefix_len
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, head_dim)
    bt_row = block_table_ptr + pid_b * stride_bt_b
    hi = min(seq_len, prefix_len + (pid_q + 1) * BLOCK_SIZE_Q)

    for block_start in tl.range(0, hi, BLOCK_SIZE_K):
        sparse_block = block_start // BLOCK_SIZE_K
        page_offset = block_start // CACHE_PAGE_SIZE
        token_offset = block_start - page_offset * CACHE_PAGE_SIZE
        page = tl.load(bt_row + page_offset).to(tl.int64)
        pos = block_start + off_k
        k = tl.load(
            ik_cache_ptr
            + page * stride_ik_page
            + (token_offset + off_k[None, :]) * stride_ik_pos
            + off_d[:, None] * stride_ik_d,
        )
        qk = tl.dot(q, k)
        if q_start < block_start + BLOCK_SIZE_K:
            qk = tl.where(off_q[:, None] >= pos[None, :], qk, float("-inf"))
        block_score = tl.max(qk, axis=1)
        s_ptrs = (
            score_ptr
            + pid_h * stride_s_h
            + (seq_start + pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) * stride_s_n
            + sparse_block * stride_s_k
        )
        q_store_mask = (pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) < q_len
        tl.store(s_ptrs, block_score, mask=q_store_mask)


@triton.jit
def _index_block_score_parallel_blocks_kernel(
    q_ptr,
    ik_cache_ptr,
    score_ptr,
    block_table_ptr,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    num_idx_heads,
    head_dim: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_page,
    stride_ik_pos,
    stride_ik_d,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    CACHE_PAGE_SIZE: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    sparse_block = tl.program_id(2)
    pid_b = pid_bh // num_idx_heads
    pid_h = pid_bh % num_idx_heads

    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    q_tile_start = BLOCK_SIZE_Q * pid_q
    if q_tile_start >= q_len:
        return

    block_start = sparse_block * BLOCK_SIZE_K
    hi = min(seq_len, prefix_len + q_tile_start + BLOCK_SIZE_Q)
    if block_start >= hi:
        return

    q_ptrs = tl.make_block_ptr(
        base=q_ptr + seq_start * stride_q_n + pid_h * stride_q_h,
        shape=(q_len, head_dim),
        strides=(stride_q_n, stride_q_d),
        offsets=(q_tile_start, 0),
        block_shape=(BLOCK_SIZE_Q, head_dim),
        order=(1, 0),
    )
    q = tl.load(q_ptrs, boundary_check=(0,), padding_option="zero")

    off_q = tl.arange(0, BLOCK_SIZE_Q) + q_tile_start + prefix_len
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, head_dim)
    bt_row = block_table_ptr + pid_b * stride_bt_b
    page_offset = block_start // CACHE_PAGE_SIZE
    token_offset = block_start - page_offset * CACHE_PAGE_SIZE
    page = tl.load(bt_row + page_offset).to(tl.int64)
    pos = block_start + off_k
    k = tl.load(
        ik_cache_ptr
        + page * stride_ik_page
        + (token_offset + off_k[None, :]) * stride_ik_pos
        + off_d[:, None] * stride_ik_d,
    )
    qk = tl.dot(q, k)
    if prefix_len + q_tile_start < block_start + BLOCK_SIZE_K:
        qk = tl.where(off_q[:, None] >= pos[None, :], qk, float("-inf"))
    block_score = tl.max(qk, axis=1)
    s_ptrs = (
        score_ptr
        + pid_h * stride_s_h
        + (seq_start + q_tile_start + tl.arange(0, BLOCK_SIZE_Q)) * stride_s_n
        + sparse_block * stride_s_k
    )
    q_store_mask = (q_tile_start + tl.arange(0, BLOCK_SIZE_Q)) < q_len
    tl.store(s_ptrs, block_score, mask=q_store_mask)

@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_K": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 64}, num_warps=2, num_stages=2),
    ],
    key=["BLOCK_SIZE_T"],
)
@triton.jit
def _topk_index_kernel(
    s_ptr,
    ti_ptr,
    sample_interval: tl.constexpr,
    block_size: tl.constexpr,
    cu_seqlens,
    cu_seqblocks_q,
    prefix_lens,
    topk,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MASK_INIT: tl.constexpr,
    MASK_LOCAL: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE_K > BLOCK_SIZE_T)
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    seq_start = tl.load(cu_seqlens + pid_b)
    block_start = tl.load(cu_seqblocks_q + pid_b)
    block_num = tl.load(cu_seqblocks_q + pid_b + 1) - block_start
    prefix_len = tl.load(prefix_lens + pid_b)
    if pid_q >= block_num:
        return
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_t = tl.arange(0, BLOCK_SIZE_T)
    s_ptrs = (
        s_ptr
        + (seq_start + pid_q * sample_interval) * stride_s_n
        + pid_h * stride_s_h
        + off_k * stride_s_k
    )
    topk_score = tl.full((BLOCK_SIZE_K,), -1e30, dtype=tl.float32)
    topk_idx = tl.full((BLOCK_SIZE_K,), 0, dtype=tl.int32)
    left_half_mask = tl.arange(0, BLOCK_SIZE_K) < BLOCK_SIZE_K // 2
    valid_blocks = (prefix_len + pid_q * sample_interval + block_size) // block_size
    for i in tl.range(0, valid_blocks, BLOCK_SIZE_K):
        causal_mask = i + off_k < valid_blocks
        local_mask = i + off_k >= max(0, valid_blocks - local_blocks)
        init_mask = i + off_k < init_blocks
        score = tl.load(s_ptrs, mask=causal_mask, other=-1e30).to(tl.float32)
        score = tl.where(score != score, -1e30, score)
        s_ptrs = s_ptrs + stride_s_k * BLOCK_SIZE_K
        if MASK_INIT:
            score = tl.where(causal_mask & init_mask, score - 1e29, score)
        else:
            score = tl.where(causal_mask & init_mask, 1e30, score)
        if MASK_LOCAL:
            score = tl.where(causal_mask & local_mask, score - 1e28, score)
        else:
            score = tl.where(causal_mask & local_mask, 1e29, score)
        topk_score, last_topk_score = score, topk_score
        topk_idx, last_topk_idx = (tl.where(causal_mask, i + off_k + 1, 0), topk_idx)
        n_dims: tl.constexpr = tl.standard._log2(BLOCK_SIZE_K)
        for j in tl.static_range(1, n_dims):
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), j, 2, n_dims)
        if i != 0:
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), n_dims, False, n_dims)
            topk_score_new = last_topk_score * left_half_mask + topk_score * (1 - left_half_mask)
            topk_idx_new = last_topk_idx * left_half_mask + topk_idx * (1 - left_half_mask)
            topk_score, topk_idx = _bitonic_merge(
                topk_score_new, topk_idx_new.to(tl.int32), n_dims, True, n_dims
            )
        else:
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), n_dims, True, n_dims)
    topk_mask = tl.arange(0, BLOCK_SIZE_K // BLOCK_SIZE_T) == 0
    topk_idx = tl.sum(
        topk_mask[:, None] * tl.reshape(topk_idx - 1, [BLOCK_SIZE_K // BLOCK_SIZE_T, BLOCK_SIZE_T]),
        axis=0,
    )
    ti_ptrs = (
        ti_ptr
        + (block_start + pid_q) * stride_ti_n
        + pid_h * stride_ti_h
        + off_t * stride_ti_t
    )
    store_mask = off_t < topk
    valid_mask = off_t < valid_blocks
    topk_idx = tl.where(store_mask & valid_mask, topk_idx, -1)
    tl.store(ti_ptrs, topk_idx.to(ti_ptrs.dtype.element_ty), mask=store_mask)


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 8}, num_warps=2, num_stages=2),
    ],
    key=["BLOCK_SIZE_T"],
)
@triton.jit
def _decode_fused_score_topk_kernel(
    q_ptr,
    ik_cache_ptr,
    block_table_ptr,
    seq_lens,
    ti_ptr,
    num_index_heads,
    head_dim: tl.constexpr,
    topk,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    decode_query_len: tl.constexpr,
    sparse_block_size: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_page,
    stride_ik_pos,
    stride_ik_d,
    stride_bt_b,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MASK_INIT: tl.constexpr,
    MASK_LOCAL: tl.constexpr,
):
    """Fused decode score + top-k kernel.

    One program per (batch, num_index_heads). Each program streams over sparse
    blocks, computes block scores inline from q and K cache, applies init/local
    priorities, and maintains running top-k via bitonic sort — all without
    materializing the full score tensor.
    """
    tl.static_assert(BLOCK_SIZE_K > BLOCK_SIZE_T)
    tl.static_assert(sparse_block_size > 0)
    pid_bh = tl.program_id(0)
    pid_b = pid_bh // num_index_heads
    pid_h = pid_bh % num_index_heads

    seq_len = tl.load(seq_lens + pid_b)
    num_blocks = tl.cdiv(seq_len, sparse_block_size)

    off_d = tl.arange(0, head_dim)
    off_k_local = tl.arange(0, sparse_block_size)
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_t = tl.arange(0, BLOCK_SIZE_T)

    q_offs = pid_b * decode_query_len * stride_q_n + pid_h * stride_q_h + off_d * stride_q_d
    q = tl.load(q_ptr + q_offs)

    bt_row = block_table_ptr + pid_b * stride_bt_b
    left_half_mask = tl.arange(0, BLOCK_SIZE_K) < BLOCK_SIZE_K // 2

    topk_score = tl.full((BLOCK_SIZE_K,), -1e30, dtype=tl.float32)
    topk_idx = tl.full((BLOCK_SIZE_K,), 0, dtype=tl.int32)

    for i in tl.range(0, num_blocks, BLOCK_SIZE_K):
        chunk_score = tl.full((BLOCK_SIZE_K,), -1e30, dtype=tl.float32)
        causal_mask = i + off_k < num_blocks
        local_mask = i + off_k >= max(0, num_blocks - local_blocks)
        init_mask = i + off_k < init_blocks

        for j in tl.static_range(BLOCK_SIZE_K):
            block_idx = i + j
            block_start = block_idx * sparse_block_size
            page_offset = block_start // PAGE_SIZE
            token_offset = block_start - page_offset * PAGE_SIZE
            oob = i + j >= num_blocks
            safe_po = page_offset
            page = tl.load(bt_row + safe_po, mask=~oob, other=0).to(tl.int64)
            k = tl.load(
                ik_cache_ptr
                + page * stride_ik_page
                + (token_offset + off_k_local[None, :]) * stride_ik_pos
                + off_d[:, None] * stride_ik_d,
                mask=~oob,
                other=0.0,
            )
            scores = tl.sum(q[:, None] * k, axis=0)
            pos_in_block = off_k_local
            pos_mask = block_start + pos_in_block < seq_len
            scores = tl.where(pos_mask, scores, float("-inf"))
            block_score = tl.max(scores)
            chunk_score = tl.where(
                tl.arange(0, BLOCK_SIZE_K) == j,
                block_score,
                chunk_score,
            )

        chunk_score = tl.where(causal_mask, chunk_score, -1e30)
        chunk_score = tl.where(chunk_score != chunk_score, -1e30, chunk_score)

        if MASK_INIT:
            chunk_score = tl.where(causal_mask & init_mask, chunk_score - 1e29, chunk_score)
        else:
            chunk_score = tl.where(causal_mask & init_mask, 1e30, chunk_score)
        if MASK_LOCAL:
            chunk_score = tl.where(causal_mask & local_mask, chunk_score - 1e28, chunk_score)
        else:
            chunk_score = tl.where(causal_mask & local_mask, 1e29, chunk_score)

        topk_score, last_topk_score = chunk_score, topk_score
        topk_idx, last_topk_idx = (tl.where(causal_mask, i + off_k + 1, 0), topk_idx)
        n_dims: tl.constexpr = tl.standard._log2(BLOCK_SIZE_K)
        for j in tl.static_range(1, n_dims):
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), j, 2, n_dims)
        if i != 0:
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), n_dims, False, n_dims)
            topk_score_new = last_topk_score * left_half_mask + topk_score * (1 - left_half_mask)
            topk_idx_new = last_topk_idx * left_half_mask + topk_idx * (1 - left_half_mask)
            topk_score, topk_idx = _bitonic_merge(
                topk_score_new, topk_idx_new.to(tl.int32), n_dims, True, n_dims
            )
        else:
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), n_dims, True, n_dims)

    topk_mask = tl.arange(0, BLOCK_SIZE_K // BLOCK_SIZE_T) == 0
    topk_idx = tl.sum(
        topk_mask[:, None] * tl.reshape(topk_idx - 1, [BLOCK_SIZE_K // BLOCK_SIZE_T, BLOCK_SIZE_T]),
        axis=0,
    )
    ti_ptrs = (
        ti_ptr
        + pid_b * decode_query_len * stride_ti_n
        + pid_h * stride_ti_h
        + off_t * stride_ti_t
    )
    store_mask = off_t < topk
    valid_mask = off_t < num_blocks
    topk_idx = tl.where(store_mask & valid_mask, topk_idx, -1)
    tl.store(ti_ptrs, topk_idx.to(ti_ptrs.dtype.element_ty), mask=store_mask)


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_K": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 8}, num_warps=2, num_stages=2),
    ],
    key=["BLOCK_SIZE_T"],
)
@triton.jit
def _prefill_fused_score_topk_kernel(
    q_ptr,
    ik_cache_ptr,
    block_table_ptr,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    ti_ptr,
    num_index_heads,
    head_dim: tl.constexpr,
    topk,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    sparse_block_size: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_page,
    stride_ik_pos,
    stride_ik_d,
    stride_bt_b,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MASK_INIT: tl.constexpr,
    MASK_LOCAL: tl.constexpr,
):
    """Fused prefill score + top-k kernel.

    One program per (query, batch, index_head). Each program streams over sparse
    blocks, computes block scores inline from q and K cache, applies init/local
    priorities, and maintains running top-k via bitonic sort — all without
    materializing the full score tensor.
    """
    tl.static_assert(BLOCK_SIZE_K > BLOCK_SIZE_T)
    tl.static_assert(sparse_block_size > 0)
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)

    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    if pid_q >= q_len:
        return
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)

    q_pos = prefix_len + pid_q
    num_blocks = tl.cdiv(q_pos + 1, sparse_block_size)

    off_d = tl.arange(0, head_dim)
    off_k_local = tl.arange(0, sparse_block_size)
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_t = tl.arange(0, BLOCK_SIZE_T)

    q_offs = (seq_start + pid_q) * stride_q_n + pid_h * stride_q_h + off_d * stride_q_d
    q = tl.load(q_ptr + q_offs)

    bt_row = block_table_ptr + pid_b * stride_bt_b
    left_half_mask = tl.arange(0, BLOCK_SIZE_K) < BLOCK_SIZE_K // 2

    topk_score = tl.full((BLOCK_SIZE_K,), -1e30, dtype=tl.float32)
    topk_idx = tl.full((BLOCK_SIZE_K,), 0, dtype=tl.int32)

    for i in tl.range(0, num_blocks, BLOCK_SIZE_K):
        chunk_score = tl.full((BLOCK_SIZE_K,), -1e30, dtype=tl.float32)
        causal_mask = i + off_k < num_blocks
        local_mask = i + off_k >= max(0, num_blocks - local_blocks)
        init_mask = i + off_k < init_blocks

        for j in tl.static_range(BLOCK_SIZE_K):
            block_idx = i + j
            block_start = block_idx * sparse_block_size
            page_offset = block_start // PAGE_SIZE
            token_offset = block_start - page_offset * PAGE_SIZE
            oob = i + j >= num_blocks
            page = tl.load(bt_row + page_offset, mask=~oob, other=0).to(tl.int64)
            k = tl.load(
                ik_cache_ptr
                + page * stride_ik_page
                + (token_offset + off_k_local[None, :]) * stride_ik_pos
                + off_d[:, None] * stride_ik_d,
                mask=~oob,
                other=0.0,
            )
            scores = tl.sum(q[:, None] * k, axis=0)
            pos_in_block = off_k_local
            pos_mask = block_start + pos_in_block <= q_pos
            scores = tl.where(pos_mask, scores, float("-inf"))
            block_score = tl.max(scores)
            chunk_score = tl.where(
                tl.arange(0, BLOCK_SIZE_K) == j,
                block_score,
                chunk_score,
            )

        chunk_score = tl.where(causal_mask, chunk_score, -1e30)
        chunk_score = tl.where(chunk_score != chunk_score, -1e30, chunk_score)

        if MASK_INIT:
            chunk_score = tl.where(causal_mask & init_mask, chunk_score - 1e29, chunk_score)
        else:
            chunk_score = tl.where(causal_mask & init_mask, 1e30, chunk_score)
        if MASK_LOCAL:
            chunk_score = tl.where(causal_mask & local_mask, chunk_score - 1e28, chunk_score)
        else:
            chunk_score = tl.where(causal_mask & local_mask, 1e29, chunk_score)

        topk_score, last_topk_score = chunk_score, topk_score
        topk_idx, last_topk_idx = (tl.where(causal_mask, i + off_k + 1, 0), topk_idx)
        n_dims: tl.constexpr = tl.standard._log2(BLOCK_SIZE_K)
        for j in tl.static_range(1, n_dims):
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), j, 2, n_dims)
        if i != 0:
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), n_dims, False, n_dims)
            topk_score_new = last_topk_score * left_half_mask + topk_score * (1 - left_half_mask)
            topk_idx_new = last_topk_idx * left_half_mask + topk_idx * (1 - left_half_mask)
            topk_score, topk_idx = _bitonic_merge(
                topk_score_new, topk_idx_new.to(tl.int32), n_dims, True, n_dims
            )
        else:
            topk_score, topk_idx = _bitonic_merge(topk_score, topk_idx.to(tl.int32), n_dims, True, n_dims)

    topk_mask = tl.arange(0, BLOCK_SIZE_K // BLOCK_SIZE_T) == 0
    topk_idx = tl.sum(
        topk_mask[:, None] * tl.reshape(topk_idx - 1, [BLOCK_SIZE_K // BLOCK_SIZE_T, BLOCK_SIZE_T]),
        axis=0,
    )
    ti_ptrs = (
        ti_ptr
        + (seq_start + pid_q) * stride_ti_n
        + pid_h * stride_ti_h
        + off_t * stride_ti_t
    )
    store_mask = off_t < topk
    valid_mask = off_t < num_blocks
    topk_idx = tl.where(store_mask & valid_mask, topk_idx, -1)
    tl.store(ti_ptrs, topk_idx.to(ti_ptrs.dtype.element_ty), mask=store_mask)


@torch.no_grad()
def minimax_m3_index_score_triton(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
) -> torch.Tensor:
    if not has_triton:
        raise RuntimeError("Triton is not available")
    if sparse_block_size != SPARSE_BLOCK_SIZE:
        raise ValueError("MiniMax-M3 Triton indexer currently expects 128-token sparse blocks")
    total_q, num_index_heads, head_dim = index_q.shape
    batch = cu_seqlens_q.shape[0] - 1
    max_sparse_blocks = triton.cdiv(max_seq_len, sparse_block_size)
    score_block_stride = _round_up(max_sparse_blocks, 16)
    score = torch.empty(
        (num_index_heads, total_q, score_block_stride),
        dtype=torch.float32,
        device=index_q.device,
    )
    block_size_q = 128
    grid = (triton.cdiv(max_query_len, block_size_q), batch * num_index_heads)
    _index_block_score_kernel[grid](
        index_q,
        index_k_cache,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        num_index_heads,
        head_dim,
        index_q.stride(0),
        index_q.stride(1),
        index_q.stride(2),
        index_k_cache.stride(0),
        index_k_cache.stride(1),
        index_k_cache.stride(2),
        score.stride(0),
        score.stride(1),
        score.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=block_size_q,
        BLOCK_SIZE_K=sparse_block_size,
        CACHE_PAGE_SIZE=PAGE_SIZE,
        num_warps=8,
        num_stages=1,
    )
    return score


@torch.no_grad()
def minimax_m3_index_score_triton_parallel_blocks(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
) -> torch.Tensor:
    if not has_triton:
        raise RuntimeError("Triton is not available")
    if sparse_block_size != SPARSE_BLOCK_SIZE:
        raise ValueError("MiniMax-M3 Triton indexer currently expects 128-token sparse blocks")
    total_q, num_index_heads, head_dim = index_q.shape
    batch = cu_seqlens_q.shape[0] - 1
    max_sparse_blocks = triton.cdiv(max_seq_len, sparse_block_size)
    score_block_stride = _round_up(max_sparse_blocks, 16)
    score = torch.empty(
        (num_index_heads, total_q, score_block_stride),
        dtype=torch.float32,
        device=index_q.device,
    )
    # BLOCK_SIZE_Q=64 keeps the compiled kernel within Blackwell shared-memory
    # limits (49KB at num_stages=1 vs 128KB for BLOCK_SIZE_Q=128) and is slightly
    # faster in microbenchmarks. The serial score kernel keeps BLOCK_SIZE_Q=128.
    block_size_q = 64
    grid = (triton.cdiv(max_query_len, block_size_q), batch * num_index_heads, max_sparse_blocks)
    _index_block_score_parallel_blocks_kernel[grid](
        index_q,
        index_k_cache,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        num_index_heads,
        head_dim,
        index_q.stride(0),
        index_q.stride(1),
        index_q.stride(2),
        index_k_cache.stride(0),
        index_k_cache.stride(1),
        index_k_cache.stride(2),
        score.stride(0),
        score.stride(1),
        score.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=block_size_q,
        BLOCK_SIZE_K=sparse_block_size,
        CACHE_PAGE_SIZE=PAGE_SIZE,
        num_warps=8,
        num_stages=1,
    )
    return score


@torch.no_grad()
def minimax_m3_index_topk_triton(
    score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
) -> torch.Tensor:
    if not has_triton:
        raise RuntimeError("Triton is not available")
    num_index_heads = score.shape[0]
    batch = cu_seqlens_q.shape[0] - 1
    total_q = score.shape[1]
    topk_idx = torch.empty(
        (num_index_heads, total_q, topk),
        dtype=torch.int32,
        device=score.device,
    )
    grid = (max_query_len, batch, num_index_heads)
    _topk_index_kernel[grid](
        score,
        topk_idx,
        1,
        sparse_block_size,
        cu_seqlens_q,
        cu_seqlens_q,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
        score.stride(0),
        score.stride(1),
        score.stride(2),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        MASK_INIT=False,
        MASK_LOCAL=False,
    )
    return topk_idx


@torch.no_grad()
def minimax_m3_index_prefill_triton(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    score_backend: str = "serial",
) -> torch.Tensor:
    if score_backend == "parallel_blocks":
        score_fn = minimax_m3_index_score_triton_parallel_blocks
    elif score_backend == "serial":
        score_fn = minimax_m3_index_score_triton
    else:
        raise ValueError(f"Unsupported MiniMax-M3 index score backend: {score_backend}")
    score = score_fn(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len,
        max_seq_len,
        sparse_block_size,
    )
    return minimax_m3_index_topk_triton(
        score,
        cu_seqlens_q,
        prefix_lens,
        max_query_len,
        topk,
        init_blocks,
        local_blocks,
        sparse_block_size,
    )


@torch.no_grad()
def minimax_m3_index_decode_triton(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    decode_query_len: int = 1,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    score_backend: str = "serial",
) -> torch.Tensor:
    """Triton MiniMax-M3 indexer for decode.

    Reuses the prefill score/top-k kernels with a fixed small query length. This
    avoids the Python/Torch per-layer decode scorer while preserving the same
    causal prefix semantics as minimax_m3_index_decode_torch.
    """
    if not has_triton:
        raise RuntimeError("Triton is not available")
    batch = seq_lens.shape[0]
    if index_q.shape[0] != batch * decode_query_len:
        raise ValueError("index_q first dimension must equal batch * decode_query_len")
    cu_seqlens_q = torch.arange(
        0,
        (batch + 1) * decode_query_len,
        decode_query_len,
        dtype=torch.int32,
        device=index_q.device,
    )
    prefix_lens = (seq_lens - decode_query_len).contiguous()
    return minimax_m3_index_prefill_triton(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        decode_query_len,
        max_seq_len,
        topk,
        init_blocks,
        local_blocks,
        sparse_block_size,
        score_backend=score_backend,
    )


@torch.no_grad()
def minimax_m3_index_decode_fused_triton(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    decode_query_len: int = 1,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
) -> torch.Tensor:
    """Fused Triton MiniMax-M3 decode indexer.

    Single-kernel decode scorer + top-k: streams over sparse blocks, computes
    block scores from q and K cache inline, applies init/local priorities, and
    maintains running top-k via bitonic sort — without materializing the full
    score tensor. Intended to reduce the per-token indexer overhead vs the
    two-kernel (score + topk) path.
    """
    if not has_triton:
        raise RuntimeError("Triton is not available")
    batch = seq_lens.shape[0]
    if index_q.shape[0] != batch * decode_query_len:
        raise ValueError("index_q first dimension must equal batch * decode_query_len")

    total_q = index_q.shape[0]
    num_index_heads = index_q.shape[1]
    index_dim = index_q.shape[2]

    topk_idx = torch.full(
        (num_index_heads, total_q, topk),
        -1,
        dtype=torch.int32,
        device=index_q.device,
    )

    dev = index_q.device
    assert block_table.device == dev, "block_table must be on same device"
    assert seq_lens.device == dev, "seq_lens must be on same device"

    BLOCK_SIZE_T = triton.next_power_of_2(topk)

    grid = (batch * num_index_heads,)
    PAGE_SIZE_VAL = PAGE_SIZE

    kw = {}
    kw["sparse_block_size"] = sparse_block_size
    kw["PAGE_SIZE"] = PAGE_SIZE_VAL
    kw["head_dim"] = index_dim
    kw["topk"] = topk
    kw["init_blocks"] = init_blocks
    kw["local_blocks"] = local_blocks
    kw["decode_query_len"] = decode_query_len
    kw["num_index_heads"] = num_index_heads
    kw["MASK_INIT"] = False
    kw["MASK_LOCAL"] = False

    topk_idx_1d = topk_idx.view(num_index_heads, total_q, topk)

    _decode_fused_score_topk_kernel[grid](
        index_q,
        index_k_cache,
        block_table,
        seq_lens,
        topk_idx_1d,
        stride_q_n=index_q.stride(0),
        stride_q_h=index_q.stride(1),
        stride_q_d=index_q.stride(2),
        stride_ik_page=index_k_cache.stride(0),
        stride_ik_pos=index_k_cache.stride(1),
        stride_ik_d=index_k_cache.stride(2),
        stride_bt_b=block_table.stride(0),
        stride_ti_h=topk_idx.stride(0),
        stride_ti_n=topk_idx.stride(1),
        stride_ti_t=topk_idx.stride(2),
        **kw,
    )

    return topk_idx


@torch.no_grad()
def minimax_m3_index_prefill_fused_triton(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    MASK_INIT: bool = False,
    MASK_LOCAL: bool = False,
    **kw,
) -> torch.Tensor:
    """Fused prefill indexer: score + top-k in one kernel.

    Streams sparse blocks to avoid materializing the full
    [num_index_heads x total_q x max_sparse_blocks] score tensor.
    """
    assert has_triton, "Triton not available"
    assert index_q.ndim == 3, "index_q must be [total_q, num_index_heads, index_dim]"
    assert index_k_cache.ndim == 3
    assert block_table.ndim == 2
    total_q, num_index_heads, head_dim = index_q.shape
    batch = cu_seqlens_q.shape[0] - 1
    max_sparse_blocks = _num_sparse_blocks(max_seq_len, sparse_block_size)

    topk_idx = torch.full(
        (num_index_heads, max_query_len * batch, topk),
        -1,
        dtype=torch.int32,
        device=index_q.device,
    )

    grid = (max_query_len, batch, num_index_heads)

    kw = {}
    kw["sparse_block_size"] = sparse_block_size
    kw["PAGE_SIZE"] = PAGE_SIZE
    kw["head_dim"] = head_dim
    kw["topk"] = topk
    kw["init_blocks"] = init_blocks
    kw["local_blocks"] = local_blocks
    kw["num_index_heads"] = num_index_heads
    kw["MASK_INIT"] = False
    kw["MASK_LOCAL"] = False

    _prefill_fused_score_topk_kernel[grid](
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        topk_idx,
        stride_q_n=index_q.stride(0),
        stride_q_h=index_q.stride(1),
        stride_q_d=index_q.stride(2),
        stride_ik_page=index_k_cache.stride(0),
        stride_ik_pos=index_k_cache.stride(1),
        stride_ik_d=index_k_cache.stride(2),
        stride_bt_b=block_table.stride(0),
        stride_ti_h=topk_idx.stride(0),
        stride_ti_n=topk_idx.stride(1),
        stride_ti_t=topk_idx.stride(2),
        **kw,
    )

    return topk_idx
