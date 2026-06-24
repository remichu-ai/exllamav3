from __future__ import annotations

"""MiniMax-M3 hybrid sparse attention Triton kernels (prefill).

MiniMax-M3 alternates between dense layers and "lightning" sparse layers. In a
sparse layer, each query token attends only to a small set of KV *blocks*
selected by a lightweight indexer (see ``minimax_m3_indexer``). This module
implements the attention math over those selected blocks during prefill.

The ``hybrid`` runtime mode is sparse at prefill and dense at decode, so only
the prefill kernel is needed here. It picks a GQA kernel when the query-head /
kv-head grouping divides evenly, otherwise a generic per-head kernel. Both
operate directly on the paged KV cache (``block_table`` + ``PAGE_SIZE`` slots).
"""

import math

import torch

from ..cache import Cache, CacheLayer
from ..constants import PAGE_SIZE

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
        def jit(fn):
            return fn

    triton = _DummyTriton()
    tl = _DummyTritonLanguage()



@torch.no_grad()
def _update_paged_kv_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> None:
    batch, query_len, _, _ = k.shape
    for batch_idx in range(batch):
        start_pos = int(cache_seqlens[batch_idx].item())
        end_pos = start_pos + query_len
        block_table_row = block_table[batch_idx]
        if start_pos % PAGE_SIZE == 0 and query_len % PAGE_SIZE == 0:
            page_start = start_pos // PAGE_SIZE
            page_count = query_len // PAGE_SIZE
            source_k = k[batch_idx].reshape(page_count, PAGE_SIZE, k.shape[2], k.shape[3])
            source_v = v[batch_idx].reshape(page_count, PAGE_SIZE, v.shape[2], v.shape[3])
            pages = block_table_row[page_start:page_start + page_count].to(
                k_cache.device,
                dtype=torch.long,
                non_blocking=True,
            )
            k_cache[pages] = source_k
            v_cache[pages] = source_v
            continue
        query_start = 0

        while start_pos + query_start < end_pos:
            token_pos = start_pos + query_start
            page_offset = token_pos // PAGE_SIZE
            token_offset = token_pos % PAGE_SIZE
            chunk_len = min(PAGE_SIZE - token_offset, query_len - query_start)
            page = int(block_table_row[page_offset].item())
            query_slice = slice(query_start, query_start + chunk_len)
            cache_slice = slice(token_offset, token_offset + chunk_len)
            k_cache[page, cache_slice] = k[batch_idx, query_slice]
            v_cache[page, cache_slice] = v[batch_idx, query_slice]
            query_start += chunk_len



@triton.jit
def _minimax_m3_sparse_prefill_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    topk,
    out,
    q_len: tl.constexpr,
    total_q: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_index_heads: tl.constexpr,
    num_pages_per_seq: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    pid_dv = tl.program_id(1)

    q_idx = pid_bhq % q_len
    bh = pid_bhq // q_len
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size
    index_head = tl.minimum(kv_head, n_index_heads - 1)
    global_q = batch * q_len + q_idx

    offs_d = tl.arange(0, head_dim)
    offs_n = tl.arange(0, BLOCK_N)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)

    q_ptrs = q + ((batch * q_len + q_idx) * n_q_heads + q_head) * head_dim + offs_d
    q_vec = tl.load(q_ptrs)

    prefix_len = tl.load(cache_seqlens + batch)
    visible_len = prefix_len + q_idx + 1

    m = tl.full((), -float("inf"), tl.float32)
    l = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_DV,), tl.float32)

    for topk_idx in range(0, topk_blocks):
        sparse_block = tl.load(topk + (index_head * total_q + global_q) * topk_blocks + topk_idx)
        token_pos = sparse_block * sparse_block_size + offs_n
        page = token_pos // page_size
        page_off = token_pos - page * page_size
        phys = tl.load(
            block_table + batch * num_pages_per_seq + page,
            mask=(sparse_block >= 0) & (token_pos < visible_len),
            other=0,
        )

        k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        valid_n = (sparse_block >= 0) & (token_pos < visible_len)
        k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
        scores = tl.sum(q_vec[:, None].to(tl.float32) * k_tile.to(tl.float32), axis=0) * scale
        scores = tl.where(valid_n, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=0))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(scores - m_exp)
        p = tl.where(valid_n, p, 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l_new = l * alpha + tl.sum(p, axis=0)

        v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_dv[None, :])
        v_tile = tl.load(
            v_ptrs,
            mask=valid_n[:, None] & (offs_dv[None, :] < head_dim),
            other=0.0,
        )
        acc = acc * alpha + tl.sum(p[:, None].to(v_tile.dtype) * v_tile, axis=0)
        m = m_new
        l = l_new

    out_tile = acc / tl.where(l == 0.0, 1.0, l)
    out_ptrs = out + ((batch * q_len + q_idx) * n_q_heads + q_head) * head_dim + offs_dv
    tl.store(out_ptrs, out_tile, mask=offs_dv < head_dim)


@triton.jit
def _minimax_m3_sparse_prefill_gqa_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    topk,
    out,
    q_len: tl.constexpr,
    total_q: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_index_heads: tl.constexpr,
    num_pages_per_seq: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    batch = tl.program_id(2)

    group_size: tl.constexpr = n_q_heads // n_kv_heads
    first_q_head = pid_kh * group_size
    index_head = tl.minimum(pid_kh, n_index_heads - 1)
    global_q = batch * q_len + pid_q

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim

    q_ptrs = q + ((batch * q_len + pid_q) * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)

    prefix_len = tl.load(cache_seqlens + batch)
    visible_len = prefix_len + pid_q + 1

    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    lse = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    for topk_idx in range(0, topk_blocks):
        sparse_block = tl.load(topk + (index_head * total_q + global_q) * topk_blocks + topk_idx)
        token_pos = sparse_block * sparse_block_size + offs_n
        page = token_pos // page_size
        page_off = token_pos - page * page_size
        valid_n = (sparse_block >= 0) & (token_pos < visible_len)
        phys = tl.load(
            block_table + batch * num_pages_per_seq + page,
            mask=valid_n,
            other=0,
        )

        k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + pid_kh) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=d_mask[:, None] & valid_n[None, :], other=0.0)
        scores = tl.dot(q_tile, k_tile) * (scale * 1.4426950408889634)
        scores = tl.where(h_mask[:, None] & valid_n[None, :], scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(h_mask[:, None] & valid_n[None, :], p, 0.0)
        alpha = tl.exp2(m - m_new)
        acc = acc * alpha[:, None]

        v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + pid_kh) * head_dim + offs_d[None, :])
        v_tile = tl.load(v_ptrs, mask=valid_n[:, None] & d_mask[None, :], other=0.0)
        acc += tl.dot(p.to(v_tile.dtype), v_tile)
        lse = m_new + tl.log2(tl.exp2(lse - m_new) + tl.sum(p, axis=1))
        m = m_new

    acc = acc * tl.exp2(m - lse)[:, None]
    out_ptrs = out + ((batch * q_len + pid_q) * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    tl.store(out_ptrs, acc.to(out_ptrs.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])



@torch.no_grad()
def minimax_m3_sparse_attention_prefill_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache: CacheLayer | Cache,
    cache_idx: int,
    cache_instance: int | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    topk: torch.Tensor,
    sparse_block_size: int,
    causal: bool = True,
    sm_scale: float | None = None,
    block_n: int | None = None,
    block_dv: int | None = None,
) -> torch.Tensor:
    """Sparse prefill attention over indexer-selected KV blocks.

    This is an initial portable kernel for validation. It intentionally uses one
    query row per Triton program so each row can consume its own top-k sparse
    blocks without complicated gather layouts.
    """
    if not has_triton:
        raise RuntimeError("MiniMax-M3 sparse Triton attention requires Triton")
    if not causal:
        raise NotImplementedError("MiniMax-M3 sparse Triton attention currently requires causal=True")
    if q.shape[1] <= 1:
        raise ValueError("MiniMax-M3 sparse Triton prefill requires query_len > 1")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, cache_dim = k.shape
    if cache_dim != head_dim:
        raise ValueError("q/k/v head dimensions must match")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two for the Triton sparse prefill kernel")
    if sparse_block_size > PAGE_SIZE or PAGE_SIZE % sparse_block_size != 0:
        raise ValueError("sparse_block_size must divide PAGE_SIZE")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 sparse Triton attention requires a paged cache")

    if not q.is_cuda or not k_cache.is_cuda or not v_cache.is_cuda:
        raise ValueError("MiniMax-M3 sparse Triton attention requires CUDA tensors")
    if block_table.device != q.device:
        block_table = block_table.to(device=q.device)
    if cache_seqlens.device != q.device:
        cache_seqlens = cache_seqlens.to(device=q.device)
    if topk.device != q.device:
        topk = topk.to(device=q.device)
    if not block_table.is_contiguous():
        block_table = block_table.contiguous()
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    if not topk.is_contiguous():
        topk = topk.contiguous()

    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)

    if block_n is None:
        block_n = sparse_block_size
    if block_dv is None:
        block_dv = head_dim

    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        if block_dv == head_dim and block_n == sparse_block_size and head_dim >= 16:
            # GQA path: one iteration per sparse block, block_n must equal sparse_block_size
            group_size = num_q_heads // num_kv_heads
            grid = (query_len, num_kv_heads, batch)
            _minimax_m3_sparse_prefill_gqa_kernel[grid](
                q,
                k_cache,
                v_cache,
                block_table,
                cache_seqlens,
                topk,
                out,
                query_len,
                batch * query_len,
                num_q_heads,
                num_kv_heads,
                topk.shape[0],
                block_table.shape[1],
                PAGE_SIZE,
                head_dim,
                topk.shape[2],
                sparse_block_size,
                float(sm_scale),
                triton.next_power_of_2(group_size),
                head_dim,
                sparse_block_size,
                num_warps=4,
                num_stages=3,
            )
        else:
            grid = (batch * num_q_heads * query_len, triton.cdiv(head_dim, block_dv))
            _minimax_m3_sparse_prefill_kernel[grid](
                q,
                k_cache,
                v_cache,
                block_table,
                cache_seqlens,
                topk,
                out,
                query_len,
                batch * query_len,
                num_q_heads,
                num_kv_heads,
                topk.shape[0],
                block_table.shape[1],
                PAGE_SIZE,
                head_dim,
                topk.shape[2],
                sparse_block_size,
                float(sm_scale),
                block_n,
                block_dv,
                num_warps=4,
                num_stages=3,
            )

    return out


