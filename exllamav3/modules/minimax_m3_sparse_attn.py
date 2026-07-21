from __future__ import annotations

import math
import time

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


def _gather_sparse_block_tokens(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    sparse_block_ids: torch.Tensor,
    kv_head: int,
    visible_len: int,
    sparse_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    key_chunks = []
    value_chunks = []
    seen_blocks = set()

    for raw_block_idx in sparse_block_ids.detach().cpu().tolist():
        sparse_block_idx = int(raw_block_idx)
        if sparse_block_idx < 0 or sparse_block_idx in seen_blocks:
            continue
        seen_blocks.add(sparse_block_idx)

        block_start = sparse_block_idx * sparse_block_size
        block_end = min(block_start + sparse_block_size, visible_len)
        if block_end <= block_start:
            continue

        page_offset = block_start // PAGE_SIZE
        token_offset = block_start % PAGE_SIZE
        assert token_offset + (block_end - block_start) <= PAGE_SIZE, (
            "MiniMax-M3 sparse block must fit in one ExLlama cache page"
        )
        page = int(block_table_row[page_offset].item())
        key_chunks.append(k_cache[page, token_offset:token_offset + block_end - block_start, kv_head])
        value_chunks.append(v_cache[page, token_offset:token_offset + block_end - block_start, kv_head])

    if not key_chunks:
        empty_shape = (0, k_cache.shape[-1])
        return (
            torch.empty(empty_shape, dtype=k_cache.dtype, device=k_cache.device),
            torch.empty(empty_shape, dtype=v_cache.dtype, device=v_cache.device),
        )

    return torch.cat(key_chunks, dim=0), torch.cat(value_chunks, dim=0)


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
    BLOCK_TOPK: tl.constexpr,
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

    offs_t = tl.arange(0, BLOCK_TOPK)
    topk_base = topk + (index_head * total_q + global_q) * topk_blocks
    topk_row = tl.load(topk_base + offs_t, mask=offs_t < topk_blocks, other=-1)
    real_topk = tl.sum((topk_row >= 0).to(tl.int32), axis=0)

    for topk_idx in tl.range(0, real_topk):
        sparse_block = tl.load(topk_base + topk_idx)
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


@triton.jit
def _minimax_m3_sparse_prefill_qtile_kernel(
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
    sm_scale: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_kh = tl.program_id(0)
    pid_tile = tl.program_id(1)

    n_tiles: tl.constexpr = tl.cdiv(q_len, BLOCK_Q)
    batch = pid_tile // n_tiles
    tile_idx = pid_tile - batch * n_tiles
    tile_start = tile_idx * BLOCK_Q

    group_size: tl.constexpr = n_q_heads // n_kv_heads
    first_q_head = pid_kh * group_size
    index_head = tl.minimum(pid_kh, n_index_heads - 1)

    offs_q = tl.arange(0, BLOCK_Q)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim
    q_valid = (tile_start + offs_q) < q_len

    prefix_len = tl.load(cache_seqlens + batch)
    visible_len = prefix_len + (tile_start + offs_q) + 1

    m_i = tl.full((BLOCK_Q, BLOCK_H), -float("inf"), tl.float32)
    lse_i = tl.full((BLOCK_Q, BLOCK_H), -float("inf"), tl.float32)
    acc_i = tl.zeros((BLOCK_Q, BLOCK_H, BLOCK_D), tl.float32)

    q_ptrs = (
        q
        + (batch * q_len + tile_start + offs_q[:, None, None]) * n_q_heads * head_dim
        + (first_q_head + offs_h[None, :, None]) * head_dim
        + offs_d[None, None, :]
    )
    q_tile = tl.load(
        q_ptrs,
        mask=q_valid[:, None, None] & h_mask[None, :, None] & d_mask[None, None, :],
        other=0.0,
    )
    q_rows = tl.reshape(q_tile, (BLOCK_Q * BLOCK_H, BLOCK_D))

    for slot in range(topk_blocks):
        for _i in range(BLOCK_Q):
            block_i_ptr = topk + ((index_head * total_q + batch * q_len + tile_start + _i) * topk_blocks + slot)
            block_i = tl.load(block_i_ptr, mask=((tile_start + _i) < q_len), other=-1)

            if block_i >= 0:
                dup = tl.zeros((), tl.int1)
                for _j in range(BLOCK_Q):
                    if _j < _i:
                        block_j_ptr = topk + ((index_head * total_q + batch * q_len + tile_start + _j) * topk_blocks + slot)
                        block_j = tl.load(block_j_ptr, mask=((tile_start + _j) < q_len), other=-2)
                        dup = dup | (block_j == block_i)

                if not dup:
                    need_mask = tl.zeros((BLOCK_Q,), tl.int1)
                    for _q in range(BLOCK_Q):
                        block_q_ptr = topk + ((index_head * total_q + batch * q_len + tile_start + _q) * topk_blocks + slot)
                        block_q = tl.load(block_q_ptr, mask=((tile_start + _q) < q_len), other=-1)
                        one_hot = (tl.arange(0, BLOCK_Q) == _q)
                        need_mask = need_mask | (one_hot & (block_q == block_i))

                    token_pos = block_i * sparse_block_size + offs_n
                    max_visible_len = tl.max(tl.where(need_mask & q_valid, visible_len, 0), axis=0)
                    token_visible_in_tile = token_pos < max_visible_len
                    page = token_pos // page_size
                    page_off = token_pos - page * page_size
                    phys = tl.load(
                        block_table + batch * num_pages_per_seq + page,
                        mask=(block_i >= 0) & token_visible_in_tile,
                        other=0,
                    )

                    k_ptrs = (
                        k_cache
                        + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + pid_kh) * head_dim + offs_d[:, None])
                    )
                    k_tile = tl.load(k_ptrs, mask=d_mask[:, None] & token_visible_in_tile[None, :], other=0.0)


                    scores = tl.dot(q_rows, k_tile) * (sm_scale * 1.4426950408889634)
                    scores_3d = tl.reshape(scores, (BLOCK_Q, BLOCK_H, BLOCK_N))

                    token_valid = token_pos[None, :] < visible_len[:, None]
                    full_mask = need_mask[:, None, None] & h_mask[None, :, None] & token_valid[:, None, :]
                    scores_3d = tl.where(full_mask, scores_3d, -float("inf"))

                    row_active = tl.max(full_mask.to(tl.int32), axis=2) > 0
                    row_max = tl.max(scores_3d, axis=2)
                    m_new_candidate = tl.maximum(m_i, row_max)
                    m_new = tl.where(row_active, m_new_candidate, m_i)
                    safe_m_new = tl.where(row_active, m_new, 0.0)
                    alpha = tl.where(row_active, tl.exp2(m_i - safe_m_new), 1.0)
                    acc_i = acc_i * alpha[:, :, None]
                    p = tl.exp2(scores_3d - safe_m_new[:, :, None])
                    p = tl.where(full_mask, p, 0.0)
                    prev_contrib = tl.where(lse_i > -float("inf"), tl.exp2(lse_i - safe_m_new), 0.0)
                    p_sum = tl.sum(p, axis=2)
                    total = prev_contrib + p_sum
                    lse_candidate = safe_m_new + tl.where(total > 0.0, tl.log2(total), -float("inf"))
                    lse_i = tl.where(row_active, lse_candidate, lse_i)
                    m_i = tl.where(row_active, m_new, m_i)

                    p_rows = tl.reshape(p, (BLOCK_Q * BLOCK_H, BLOCK_N))
                    v_ptrs = (
                        v_cache
                        + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + pid_kh) * head_dim + offs_d[None, :])
                    )
                    v_tile = tl.load(v_ptrs, mask=token_visible_in_tile[:, None] & d_mask[None, :], other=0.0)
                    acc_update = tl.dot(p_rows.to(v_tile.dtype), v_tile)
                    acc_i += tl.reshape(acc_update, (BLOCK_Q, BLOCK_H, BLOCK_D))

    has_lse = lse_i > -float("inf")
    safe_lse = tl.where(has_lse, lse_i, 0.0)
    safe_m = tl.where(has_lse, m_i, 0.0)
    norm = tl.where(has_lse, tl.exp2(safe_m - safe_lse), 0.0)
    acc_i = acc_i * norm[:, :, None]
    out_ptrs = (
        out
        + (batch * q_len + tile_start + offs_q[:, None, None]) * n_q_heads * head_dim
        + (first_q_head + offs_h[None, :, None]) * head_dim
        + offs_d[None, None, :]
    )
    tl.store(
        out_ptrs,
        acc_i.to(out_ptrs.dtype.element_ty),
        mask=q_valid[:, None, None] & h_mask[None, :, None] & d_mask[None, None, :],
    )
@triton.jit
def _minimax_m3_sparse_decode_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    topk,
    partial_out,
    partial_lse,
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
    NUM_TOPK_CHUNKS: tl.constexpr,
    CHUNK_TOPK: tl.constexpr,
):
    pid_bhc = tl.program_id(0)
    pid_dv = tl.program_id(1)

    chunk = pid_bhc % NUM_TOPK_CHUNKS
    bh = pid_bhc // NUM_TOPK_CHUNKS
    q_head = bh % n_q_heads
    batch = bh // n_q_heads

    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size
    index_head = tl.minimum(kv_head, n_index_heads - 1)

    offs_d = tl.arange(0, head_dim)
    offs_n = tl.arange(0, BLOCK_N)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)

    q_ptrs = q + (batch * n_q_heads + q_head) * head_dim + offs_d
    q_vec = tl.load(q_ptrs)
    visible_len = tl.load(seq_lens + batch)

    m = tl.full((), -float("inf"), tl.float32)
    l = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_DV,), tl.float32)

    chunk_start = chunk * CHUNK_TOPK
    for chunk_offset in range(0, CHUNK_TOPK):
        topk_idx = chunk_start + chunk_offset
        sparse_block = tl.load(
            topk + (index_head * total_q + batch) * topk_blocks + topk_idx,
            mask=topk_idx < topk_blocks,
            other=-1,
        )
        token_pos = sparse_block * sparse_block_size + offs_n
        page = token_pos // page_size
        page_off = token_pos - page * page_size
        valid_n = (sparse_block >= 0) & (topk_idx < topk_blocks) & (token_pos < visible_len)
        phys = tl.load(
            block_table + batch * num_pages_per_seq + page,
            mask=valid_n,
            other=0,
        )

        k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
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
    partial_ptrs = partial_out + (((chunk * total_q + batch) * n_q_heads + q_head) * head_dim + offs_dv)
    tl.store(partial_ptrs, out_tile, mask=offs_dv < head_dim)

    if pid_dv == 0:
        lse = tl.where(l == 0.0, -float("inf"), m + tl.log(l))
        tl.store(partial_lse + (chunk * total_q + batch) * n_q_heads + q_head, lse)


@triton.jit
def _minimax_m3_sparse_decode_merge_kernel(
    partial_out,
    partial_lse,
    out,
    total_q: tl.constexpr,
    n_q_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    NUM_TOPK_CHUNKS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_dv = tl.program_id(1)
    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads

    offs_c = tl.arange(0, NUM_TOPK_CHUNKS)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)

    lse = tl.load(partial_lse + (offs_c * total_q + batch) * n_q_heads + q_head)
    valid = lse > -float("inf")
    lse_max = tl.max(tl.where(valid, lse, -float("inf")), axis=0)
    lse_max_safe = tl.where(lse_max > -float("inf"), lse_max, 0.0)
    weights = tl.where(valid, tl.exp(lse - lse_max_safe), 0.0)
    denom = tl.sum(weights, axis=0)
    weights = weights / tl.where(denom == 0.0, 1.0, denom)

    partial_ptrs = partial_out + (((offs_c[:, None] * total_q + batch) * n_q_heads + q_head) * head_dim + offs_dv[None, :])
    partial = tl.load(partial_ptrs, mask=offs_dv[None, :] < head_dim, other=0.0)
    merged = tl.sum(partial * weights[:, None], axis=0)
    out_ptrs = out + (batch * n_q_heads + q_head) * head_dim + offs_dv
    tl.store(out_ptrs, merged, mask=offs_dv < head_dim)


@triton.jit
def _minimax_m3_sparse_decode_gqa_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    topk,
    out,
    total_q: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_index_heads: tl.constexpr,
    num_pages_per_seq: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0)
    pid_kh = tl.program_id(1)

    group_size: tl.constexpr = n_q_heads // n_kv_heads
    first_q_head = pid_kh * group_size
    index_head = tl.minimum(pid_kh, n_index_heads - 1)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim

    q_ptrs = q + (batch * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)
    visible_len = tl.load(seq_lens + batch)

    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    lse = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    offs_t = tl.arange(0, BLOCK_TOPK)
    topk_base = topk + (index_head * total_q + batch) * topk_blocks
    topk_row = tl.load(topk_base + offs_t, mask=offs_t < topk_blocks, other=-1)
    real_topk = tl.sum((topk_row >= 0).to(tl.int32), axis=0)

    for topk_idx in tl.range(0, real_topk):
        sparse_block = tl.load(topk_base + topk_idx)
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

    norm = tl.where(lse > -float("inf"), tl.exp2(m - lse), tl.zeros_like(lse))
    acc = acc * norm[:, None]
    out_ptrs = out + (batch * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    tl.store(out_ptrs, acc.to(out_ptrs.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])


@triton.jit
def _minimax_m3_sparse_decode_gqa_split_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    topk,
    partial_out,
    partial_lse,
    total_q: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_index_heads: tl.constexpr,
    num_pages_per_seq: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_kh = tl.program_id(1)
    batch = pid_bc % total_q
    pid_c = pid_bc // total_q

    group_size: tl.constexpr = n_q_heads // n_kv_heads
    first_q_head = pid_kh * group_size
    index_head = tl.minimum(pid_kh, n_index_heads - 1)
    chunk_topk: tl.constexpr = tl.cdiv(topk_blocks, NUM_TOPK_CHUNKS)
    chunk_start = pid_c * chunk_topk

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    offs_t = tl.arange(0, BLOCK_TOPK)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim

    q_ptrs = q + (batch * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)
    visible_len = tl.load(seq_lens + batch)

    topk_base = topk + (index_head * total_q + batch) * topk_blocks
    topk_row = tl.load(topk_base + offs_t, mask=offs_t < topk_blocks, other=-1)
    real_topk = tl.sum((topk_row >= 0).to(tl.int32), axis=0)
    chunk_end = tl.minimum(chunk_start + chunk_topk, real_topk)

    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    lse = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    for topk_idx in tl.range(chunk_start, chunk_end):
        sparse_block = tl.load(topk_base + topk_idx)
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

    norm = tl.where(lse > -float("inf"), tl.exp2(m - lse), tl.zeros_like(lse))
    acc = acc * norm[:, None]
    out_ptrs = partial_out + ((pid_c * total_q + batch) * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    lse_ptrs = partial_lse + (pid_c * total_q + batch) * n_q_heads + first_q_head + offs_h
    tl.store(out_ptrs, acc.to(out_ptrs.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])
    tl.store(lse_ptrs, lse * 0.6931471805599453, mask=h_mask)

@triton.jit
def _minimax_m3_sparse_prefill_kv_outer_partial_kernel(
    q,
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
    q_len: tl.constexpr,
    total_q: tl.constexpr,
    kv_head: tl.constexpr,
    group_size: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    num_pages_per_seq: tl.constexpr,
    max_sparse_blocks: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row_key = tl.load(tile_keys + pid).to(tl.int64)
    entry_start = tl.load(tile_starts + pid).to(tl.int64)
    batch = row_key // max_sparse_blocks
    sparse_block = row_key - batch * max_sparse_blocks
    row_end = tl.load(row_offsets + row_key + 1).to(tl.int64)

    offs_q = tl.arange(0, BLOCK_Q)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    entry_offsets = entry_start + offs_q
    valid_q = entry_offsets < row_end

    query_global = tl.load(sorted_queries + entry_offsets, mask=valid_q, other=0).to(tl.int64)
    topk_slot = tl.load(sorted_slots + entry_offsets, mask=valid_q, other=0).to(tl.int64)
    query_offset = query_global - batch * q_len
    prefix_len = tl.load(cache_seqlens + batch).to(tl.int64)
    visible_len = prefix_len + query_offset + 1

    first_q_head: tl.constexpr = kv_head * group_size
    q_ptrs = q + ((batch * q_len + query_offset[:, None, None]) * n_q_heads + first_q_head + offs_h[None, :, None]) * head_dim + offs_d[None, None, :]
    q_tile = tl.load(
        q_ptrs,
        mask=valid_q[:, None, None] & (offs_h[None, :, None] < group_size) & (offs_d[None, None, :] < head_dim),
        other=0.0,
    )
    q_rows = tl.reshape(q_tile, (BLOCK_Q * BLOCK_H, BLOCK_D))

    block_start = sparse_block * sparse_block_size
    token_pos = block_start + offs_n
    page = block_start // page_size
    page_off = block_start - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page).to(tl.int64)

    k_ptrs = k_cache + (((phys * page_size + page_off + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
    k_tile = tl.load(k_ptrs, mask=(offs_d[:, None] < head_dim), other=0.0)

    scores = tl.dot(q_rows, k_tile) * (scale * 1.4426950408889634)
    valid_q_rows = tl.reshape(tl.broadcast_to(valid_q[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    visible_rows = tl.reshape(tl.broadcast_to(visible_len[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    slot_rows = tl.reshape(tl.broadcast_to(topk_slot[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    query_rows = tl.reshape(tl.broadcast_to(query_global[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    row_ids = tl.arange(0, BLOCK_Q * BLOCK_H)
    h_row = row_ids % BLOCK_H
    row_valid = valid_q_rows & (h_row < group_size)
    token_valid = token_pos[None, :] < visible_rows[:, None]
    scores = tl.where(row_valid[:, None] & token_valid, scores, -float("inf"))

    m = tl.max(scores, axis=1)
    p = tl.exp2(scores - m[:, None])
    p = tl.where(row_valid[:, None] & token_valid, p, 0.0)
    denom = tl.sum(p, axis=1)
    lse = tl.where(denom > 0.0, m + tl.log2(denom), -float("inf"))

    v_ptrs = v_cache + (((phys * page_size + page_off + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
    v_tile = tl.load(v_ptrs, mask=(offs_d[None, :] < head_dim), other=0.0)
    acc = tl.dot(p.to(v_tile.dtype), v_tile)
    acc = acc / tl.where(denom[:, None] == 0.0, 1.0, denom[:, None])

    out_ptrs = partial_out + (((slot_rows[:, None] * total_q + query_rows[:, None]) * group_size + h_row[:, None]) * head_dim + offs_d[None, :])
    tl.store(out_ptrs, acc.to(partial_out.dtype.element_ty), mask=row_valid[:, None] & (offs_d[None, :] < head_dim))
    lse_ptrs = partial_lse + (slot_rows * total_q + query_rows) * group_size + h_row
    tl.store(lse_ptrs, lse, mask=row_valid)


@triton.jit
def _minimax_m3_sparse_prefill_kv_outer_merge_kernel(
    partial_out,
    partial_lse,
    out,
    total_q: tl.constexpr,
    q_len: tl.constexpr,
    kv_head: tl.constexpr,
    group_size: tl.constexpr,
    n_q_heads: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    query_global = tl.program_id(0)
    pid_d = tl.program_id(1)
    batch = query_global // q_len
    query_offset = query_global - batch * q_len

    offs_t = tl.arange(0, topk_blocks)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim

    lse = tl.load(partial_lse + (offs_t[:, None] * total_q + query_global) * group_size + offs_h[None, :], mask=h_mask[None, :], other=-float("inf"))
    lse_max = tl.max(lse, axis=0)
    lse_max_safe = tl.where(lse_max > -float("inf"), lse_max, 0.0)
    weights = tl.exp2(lse - lse_max_safe[None, :])
    weights = tl.where(lse > -float("inf"), weights, 0.0)
    denom = tl.sum(weights, axis=0)
    weights = weights / tl.where(denom == 0.0, 1.0, denom)

    partial_ptrs = partial_out + (((offs_t[:, None, None] * total_q + query_global) * group_size + offs_h[None, :, None]) * head_dim + offs_d[None, None, :])
    valid_partial = lse[:, :, None] > -float("inf")
    partial = tl.load(partial_ptrs, mask=valid_partial & h_mask[None, :, None] & d_mask[None, None, :], other=0.0)
    merged = tl.sum(partial * weights[:, :, None], axis=0)

    first_q_head: tl.constexpr = kv_head * group_size
    out_ptrs = out + ((batch * q_len + query_offset) * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    tl.store(out_ptrs, merged.to(out.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])


@triton.jit
def _minimax_m3_sparse_prefill_kv_outer_fused_query_kernel(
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
    max_sparse_blocks: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    topk_blocks: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    query_global = tl.program_id(0)
    kv_head = tl.program_id(1)
    batch = query_global // q_len
    query_offset = query_global - batch * q_len

    group_size: tl.constexpr = n_q_heads // n_kv_heads
    first_q_head = kv_head * group_size
    index_head = tl.minimum(kv_head, n_index_heads - 1)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim

    q_ptrs = q + (query_global * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)

    prefix_len = tl.load(cache_seqlens + batch).to(tl.int64)
    visible_len = prefix_len + query_offset + 1

    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    for topk_idx in range(0, topk_blocks):
        sparse_block = tl.load(topk + (index_head * total_q + query_global) * topk_blocks + topk_idx).to(tl.int64)
        block_valid = (sparse_block >= 0) & (sparse_block < max_sparse_blocks)
        block_start = sparse_block * sparse_block_size
        token_pos = block_start + offs_n
        page = block_start // page_size
        page_off = block_start - page * page_size
        valid_n = block_valid & (token_pos < visible_len)
        phys = tl.load(
            block_table + batch * num_pages_per_seq + page,
            mask=block_valid,
            other=0,
        ).to(tl.int64)

        k_ptrs = k_cache + (((phys * page_size + page_off + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=d_mask[:, None] & valid_n[None, :], other=0.0)
        scores = tl.dot(q_tile, k_tile) * (scale * 1.4426950408889634)
        scores = tl.where(h_mask[:, None] & valid_n[None, :], scores, -float("inf"))

        block_m = tl.max(scores, axis=1)
        p = tl.exp2(scores - block_m[:, None])
        p = tl.where(h_mask[:, None] & valid_n[None, :], p, 0.0)
        block_l = tl.sum(p, axis=1)

        v_ptrs = v_cache + (((phys * page_size + page_off + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        v_tile = tl.load(v_ptrs, mask=valid_n[:, None] & d_mask[None, :], other=0.0)
        block_acc = tl.dot(p.to(v_tile.dtype), v_tile)

        m_new = tl.maximum(m, block_m)
        m_new_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
        alpha = tl.where(m > -float("inf"), tl.exp2(m - m_new_safe), 0.0)
        beta = tl.where(block_m > -float("inf"), tl.exp2(block_m - m_new_safe), 0.0)
        acc = acc * alpha[:, None] + block_acc * beta[:, None]
        l = l * alpha + block_l * beta
        m = m_new

    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_tile = tl.where(l[:, None] > 0.0, out_tile, 0.0)
    out_ptrs = out + (query_global * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    tl.store(out_ptrs, out_tile.to(out.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])
@torch.no_grad()
def minimax_m3_sparse_attention_torch(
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
) -> torch.Tensor:
    """Slow MiniMax-M3 sparse paged attention reference implementation.

    This is a Phase 4A debug path, not a production kernel. It updates the
    paged K/V cache with the current query chunk, then computes attention over
    only the sparse blocks selected by the Phase 3 indexer.

    Shapes:
    - q: [batch, query_len, num_q_heads, head_dim]
    - k/v: [batch, query_len, num_kv_heads, head_dim]
    - topk: [num_index_heads, batch * query_len, sparse_topk_blocks]
    """
    if not causal:
        raise NotImplementedError("MiniMax-M3 sparse reference attention currently requires causal=True")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, _ = k.shape
    if sm_scale is None:
        sm_scale = head_dim ** -0.5
    assert num_q_heads % num_kv_heads == 0
    heads_per_kv = num_q_heads // num_kv_heads

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 sparse reference attention requires a paged cache")

    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)

    out = torch.empty_like(q)
    for batch_idx in range(batch):
        prefix_len = int(cache_seqlens[batch_idx].item())
        block_table_row = block_table[batch_idx]
        for query_idx in range(query_len):
            global_query_idx = batch_idx * query_len + query_idx
            visible_len = prefix_len + query_idx + 1
            for q_head in range(num_q_heads):
                kv_head = q_head // heads_per_kv
                index_head = min(kv_head, topk.shape[0] - 1)
                keys, values = _gather_sparse_block_tokens(
                    k_cache,
                    v_cache,
                    block_table_row,
                    topk[index_head, global_query_idx],
                    kv_head,
                    visible_len,
                    sparse_block_size,
                )
                if keys.shape[0] == 0:
                    out[batch_idx, query_idx, q_head].zero_()
                    continue

                scores = torch.matmul(keys.float(), q[batch_idx, query_idx, q_head].float()) * sm_scale
                weights = torch.softmax(scores, dim=0)
                attn_out = torch.matmul(weights, values.float())
                out[batch_idx, query_idx, q_head].copy_(attn_out.to(out.dtype), non_blocking=True)

    return out


@torch.no_grad()
def minimax_m3_sparse_attention_torch_sample(
    q: torch.Tensor,
    cache: CacheLayer | Cache,
    cache_idx: int,
    cache_instance: int | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    topk: torch.Tensor,
    sparse_block_size: int,
    query_indices: list[int],
    head_indices: list[int],
    sm_scale: float | None = None,
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Sampled MiniMax-M3 sparse attention reference using an already-updated cache."""
    batch, query_len, num_q_heads, head_dim = q.shape
    if sm_scale is None:
        sm_scale = head_dim ** -0.5

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 sparse sample reference attention requires a paged cache")

    num_kv_heads = k_cache.shape[2]
    heads_per_kv = num_q_heads // num_kv_heads
    samples = []
    sample_indices = []
    for batch_idx in range(batch):
        prefix_len = int(cache_seqlens[batch_idx].item())
        block_table_row = block_table[batch_idx]
        for query_idx in query_indices:
            if query_idx < 0:
                query_idx = query_len + query_idx
            if query_idx < 0 or query_idx >= query_len:
                continue
            global_query_idx = batch_idx * query_len + query_idx
            visible_len = prefix_len + query_idx + 1
            for q_head in head_indices:
                if q_head < 0:
                    q_head = num_q_heads + q_head
                if q_head < 0 or q_head >= num_q_heads:
                    continue
                kv_head = q_head // heads_per_kv
                index_head = min(kv_head, topk.shape[0] - 1)
                keys, values = _gather_sparse_block_tokens(
                    k_cache,
                    v_cache,
                    block_table_row,
                    topk[index_head, global_query_idx],
                    kv_head,
                    visible_len,
                    sparse_block_size,
                )
                if keys.shape[0] == 0:
                    attn_out = torch.zeros((head_dim,), dtype=q.dtype, device=q.device)
                else:
                    scores = torch.matmul(keys.float(), q[batch_idx, query_idx, q_head].float()) * sm_scale
                    weights = torch.softmax(scores, dim=0)
                    attn_out = torch.matmul(weights, values.float()).to(q.dtype)
                samples.append(attn_out)
                sample_indices.append((batch_idx, query_idx, q_head))

    if not samples:
        return torch.empty((0, head_dim), dtype=q.dtype, device=q.device), sample_indices
    return torch.stack(samples, dim=0), sample_indices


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
    profile: bool = False,
) -> torch.Tensor:
    """Phase 4B Triton sparse prefill attention.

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
    if profile:
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(q.device):
        if profile:
            start_ev.record()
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
                triton.next_power_of_2(topk.shape[2]),
                sparse_block_size,
                float(sm_scale),
                triton.next_power_of_2(group_size),
                head_dim,
                sparse_block_size,
                num_warps=4,
                num_stages=3,
            )
            if profile:
                end_ev.record()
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
            if profile:
                end_ev.record()

    if profile:
        end_ev.synchronize()
        gqa_ms = start_ev.elapsed_time(end_ev)
        prefix_len = cache_seqlens[0].item() if len(cache_seqlens) == 1 else -1
        kv_heads = k.shape[2]
        print(f"Q_OUTER_PROFILE layer_ctx_len={prefix_len} seqlen={q.shape[1]} kv_heads={kv_heads} q_heads={q.shape[2]} gqa_kernel_ms={gqa_ms:.3f}")
    return out


@torch.no_grad()
def minimax_m3_sparse_attention_prefill_qtile_triton(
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
    block_q: int = 4,
    profile: bool = False,
) -> torch.Tensor:
    """Q-tile local KV reuse sparse prefill attention.

    Processes queries in small BLOCK_Q tiles, deduplicating K/V loads when
    multiple queries within a tile select the same sparse block for the same
    top-k slot. Partial final tiles are supported so this path can be used as
    a drop-in prefill replacement for odd/non-block-aligned sequence lengths.
    """
    if not has_triton:
        raise RuntimeError("MiniMax-M3 sparse Triton attention requires Triton")
    if not causal:
        raise NotImplementedError("MiniMax-M3 Q-tile sparse prefill currently requires causal=True")
    if q.shape[1] <= 1:
        raise ValueError("MiniMax-M3 Q-tile sparse prefill requires query_len > 1")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, cache_dim = k.shape
    if cache_dim != head_dim:
        raise ValueError("q/k/v head dimensions must match")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two for the Triton Q-tile sparse prefill kernel")
    if sparse_block_size > PAGE_SIZE or PAGE_SIZE % sparse_block_size != 0:
        raise ValueError("sparse_block_size must divide PAGE_SIZE")
    if block_q <= 0 or block_q & (block_q - 1):
        raise ValueError("block_q must be a positive power of two for the Triton Q-tile sparse prefill kernel")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 Q-tile sparse Triton attention requires a paged cache")

    if not q.is_cuda or not k_cache.is_cuda or not v_cache.is_cuda:
        raise ValueError("MiniMax-M3 Q-tile sparse Triton attention requires CUDA tensors")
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

    out = torch.empty_like(q)
    if profile:
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(q.device):
        if profile:
            start_ev.record()
        group_size = num_q_heads // num_kv_heads
        n_tiles = triton.cdiv(query_len, block_q)
        grid = (num_kv_heads, batch * n_tiles)
        _minimax_m3_sparse_prefill_qtile_kernel[grid](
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
            block_q,
            triton.next_power_of_2(group_size),
            head_dim,
            sparse_block_size,
            num_warps=4,
            num_stages=3,
        )
        if profile:
            end_ev.record()

    if profile:
        end_ev.synchronize()
        qtile_ms = start_ev.elapsed_time(end_ev)
        prefix_len = cache_seqlens[0].item() if len(cache_seqlens) == 1 else -1
        kv_heads = k.shape[2]
        print(f"QTILE_PROFILE layer_ctx_len={prefix_len} seqlen={q.shape[1]} kv_heads={kv_heads} q_heads={q.shape[2]} block_q={block_q} qtile_kernel_ms={qtile_ms:.3f}")
    return out

def _minimax_m3_build_kv_outer_tiles(topk_head, batch, query_len, max_sparse_blocks, block_q, deduplicate_blocks=True):
    total_q, topk_blocks = topk_head.shape
    total_q, topk_blocks = topk_head.shape
    flat_blocks = topk_head.reshape(-1).to(torch.int64)
    flat_pos = torch.arange(flat_blocks.numel(), device=topk_head.device, dtype=torch.int64)
    query_ids = flat_pos // topk_blocks
    batch_ids = query_ids // query_len
    valid = (flat_blocks >= 0) & (flat_blocks < max_sparse_blocks) & (batch_ids < batch)
    if not bool(valid.any().item()):
        return None

    valid_blocks = flat_blocks[valid]
    valid_pos = flat_pos[valid]
    valid_queries = query_ids[valid]
    valid_batch = batch_ids[valid]

    if deduplicate_blocks:
        # Match the reference path: each query attends to a selected sparse block at
        # most once. Real indexer outputs may contain duplicate local/top-k blocks;
        # if they are left in the reverse index, KV-outer merge attends to the same
        # K/V block multiple times.
        query_block_keys = valid_queries * max_sparse_blocks + valid_blocks
        query_block_order = torch.argsort(query_block_keys, stable=True)
        sorted_query_block_keys = query_block_keys[query_block_order]
        first_query_block = torch.ones_like(sorted_query_block_keys, dtype=torch.bool)
        first_query_block[1:] = sorted_query_block_keys[1:] != sorted_query_block_keys[:-1]
        keep = query_block_order[first_query_block]
        valid_blocks = valid_blocks[keep]
        valid_pos = valid_pos[keep]
        valid_queries = valid_queries[keep]
        valid_batch = valid_batch[keep]
    # Keep sort_keys as int64 for argsort (CUDA radix sort on 64-bit is highly optimized).
    # Convert to int32 only for bincount (75x faster than int64 bincount on GPU).
    sort_keys = valid_batch * max_sparse_blocks + valid_blocks
    order = torch.argsort(sort_keys, stable=True)
    sorted_queries = valid_queries[order].to(torch.int32).contiguous()
    sorted_slots = (valid_pos[order] - valid_queries[order] * topk_blocks).to(torch.int32).contiguous()
    num_rows = batch * max_sparse_blocks
    counts = torch.bincount(sort_keys[order].to(torch.int32), minlength=num_rows).to(torch.int32)
    row_offsets = torch.empty((num_rows + 1,), dtype=torch.int32, device=topk_head.device)
    row_offsets[0] = 0
    row_offsets[1:] = torch.cumsum(counts, dim=0)


    tile_counts = torch.div(counts + block_q - 1, block_q, rounding_mode="floor")
    total_tiles = int(tile_counts.sum().item())
    if total_tiles == 0:
        return None

    row_ids = torch.arange(num_rows, dtype=torch.int32, device=topk_head.device)
    tile_keys = torch.repeat_interleave(row_ids, tile_counts).contiguous()
    tile_base = torch.cumsum(tile_counts, dim=0) - tile_counts
    tile_base_for_tile = torch.repeat_interleave(tile_base, tile_counts)
    tile_idx = torch.arange(total_tiles, dtype=torch.int32, device=topk_head.device) - tile_base_for_tile
    tile_starts = (row_offsets[tile_keys.to(torch.long)] + tile_idx * block_q).contiguous()
    return tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots


@torch.no_grad()
def minimax_m3_sparse_attention_prefill_kv_outer_fused_triton(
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
    block_q: int = 1,
    block_d: int | None = None,
    profile: bool = False,
) -> torch.Tensor:
    if not has_triton:
        raise RuntimeError("MiniMax-M3 fused KV-outer sparse Triton attention requires Triton")
    if not causal:
        raise NotImplementedError("MiniMax-M3 fused KV-outer sparse prefill currently requires causal=True")
    if q.shape[1] <= 1:
        raise ValueError("MiniMax-M3 fused KV-outer sparse prefill requires query_len > 1")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, cache_dim = k.shape
    if cache_dim != head_dim:
        raise ValueError("q/k/v head dimensions must match")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two for the Triton fused KV-outer sparse prefill kernel")
    if sparse_block_size > PAGE_SIZE or PAGE_SIZE % sparse_block_size != 0:
        raise ValueError("sparse_block_size must divide PAGE_SIZE")
    if block_q <= 0 or block_q & (block_q - 1):
        raise ValueError("block_q must be a positive power of two for the Triton fused KV-outer sparse prefill kernel")
    if block_d is not None and (block_d <= 0 or block_d & (block_d - 1)):
        raise ValueError("block_d must be a positive power of two for the Triton fused KV-outer sparse prefill kernel")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 fused KV-outer sparse Triton attention requires a paged cache")

    if not q.is_cuda or not k_cache.is_cuda or not v_cache.is_cuda:
        raise ValueError("MiniMax-M3 fused KV-outer sparse Triton attention requires CUDA tensors")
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

    cache_update_s = 0.0
    fused_s = 0.0
    if profile:
        torch.cuda.synchronize(q.device)
        profile_start = time.perf_counter()
        update_start = profile_start
    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)
    if profile:
        torch.cuda.synchronize(q.device)
        cache_update_s = time.perf_counter() - update_start

    group_size = num_q_heads // num_kv_heads
    block_h = triton.next_power_of_2(group_size)
    max_sparse_blocks = block_table.shape[1] * PAGE_SIZE // sparse_block_size
    total_q = batch * query_len
    out = torch.empty_like(q)

    with torch.cuda.device(q.device):
        if profile:
            torch.cuda.synchronize(q.device)
            fused_start = time.perf_counter()
        _minimax_m3_sparse_prefill_kv_outer_fused_query_kernel[(total_q, num_kv_heads)](
            q,
            k_cache,
            v_cache,
            block_table,
            cache_seqlens,
            topk,
            out,
            query_len,
            total_q,
            num_q_heads,
            num_kv_heads,
            topk.shape[0],
            block_table.shape[1],
            max_sparse_blocks,
            PAGE_SIZE,
            head_dim,
            topk.shape[2],
            sparse_block_size,
            float(sm_scale),
            block_h,
            head_dim,
            sparse_block_size,
            num_warps=4,
            num_stages=3,
        )
        if profile:
            torch.cuda.synchronize(q.device)
            fused_s = time.perf_counter() - fused_start

    if profile:
        torch.cuda.synchronize(q.device)
        total_s = time.perf_counter() - profile_start
        print(
            "KV_OUTER_FUSED_PROFILE",
            "layer", cache_idx,
            "cache_seqlens", cache_seqlens.detach().cpu().tolist(),
            "q_len", query_len,
            "kv_heads", num_kv_heads,
            "cache_update_ms", round(cache_update_s * 1000.0, 3),
            "fused_ms", round(fused_s * 1000.0, 3),
            "total_ms", round(total_s * 1000.0, 3),
            flush=True,
        )
    return out



@torch.no_grad()
def _minimax_m3_build_kv_outer_slot_serial_tiles(
    topk_head: torch.Tensor,
    batch: int,
    query_len: int,
    max_sparse_blocks: int,
    block_q: int,
) -> tuple[tensor, tensor, tensor, tensor, tensor] | None:
    total_q = topk_head.shape[0]
    num_slots = topk_head.shape[1]
    query_ids = torch.arange(total_q, device=topk_head.device, dtype=torch.int64)
    batch_ids = query_ids // query_len

    blocks = topk_head
    valid = (blocks >= 0) & (blocks < max_sparse_blocks) & (batch_ids[:, None] < batch)
    if not bool(valid.any().item()):
        return None

    valid_indices = valid.nonzero(as_tuple=False)
    valid_q = valid_indices[:, 0]
    valid_s = valid_indices[:, 1].to(torch.int64)
    valid_blocks = blocks[valid_q, valid_s]
    valid_batch = batch_ids[valid_q]

    max_entries_per_slot = batch * max_sparse_blocks
    sort_keys = valid_s * max_entries_per_slot + valid_batch * max_sparse_blocks + valid_blocks
    order = torch.argsort(sort_keys, stable=True)
    sorted_q = valid_q[order]
    sorted_keys = sort_keys[order]

    slot_offset = sorted_keys // max_entries_per_slot
    slot_inner = sorted_keys - slot_offset * max_entries_per_slot

    slot_boundaries = torch.empty((num_slots + 1,), dtype=torch.int64, device=topk_head.device)
    slot_counts = torch.bincount(slot_offset, minlength=num_slots).to(torch.int64)
    slot_boundaries[0] = 0
    slot_boundaries[1:] = torch.cumsum(slot_counts, dim=0)

    all_tile_keys_parts = []
    all_tile_starts_parts = []
    all_row_offsets_parts = []
    batched_row_ids = []
    batched_tile_counts = []
    per_slot_total_tiles = []

    slot_inner_i32 = slot_inner.to(torch.int32)
    for s in range(num_slots):
        s_start = int(slot_boundaries[s].item())
        s_end = int(slot_boundaries[s + 1].item())
        if s_start == s_end:
            all_tile_keys_parts.append(None)
            all_tile_starts_parts.append(None)
            all_row_offsets_parts.append(None)
            per_slot_total_tiles.append(0)
            continue

        inner_keys = slot_inner_i32[s_start:s_end]

        num_rows = max_entries_per_slot
        counts = torch.bincount(inner_keys, minlength=num_rows).to(torch.int32)
        row_offsets = torch.empty((num_rows + 1,), dtype=torch.int32, device=topk_head.device)
        row_offsets[0] = 0
        row_offsets[1:] = torch.cumsum(counts, dim=0)

        tile_counts = torch.div(counts + block_q - 1, block_q, rounding_mode="floor")
        total_tiles = int(tile_counts.sum().item())
        if total_tiles == 0:
            all_tile_keys_parts.append(None)
            all_tile_starts_parts.append(None)
            all_row_offsets_parts.append(None)
            per_slot_total_tiles.append(0)
            continue

        all_tile_keys_parts.append(None)
        all_tile_starts_parts.append(None)
        all_row_offsets_parts.append(row_offsets)
        per_slot_total_tiles.append(total_tiles)
        batched_row_ids.append(torch.arange(num_rows, dtype=torch.int32, device=topk_head.device))
        batched_tile_counts.append(tile_counts)

    if len(batched_tile_counts) > 0:
        cat_row_ids = torch.cat(batched_row_ids, dim=0)
        cat_tile_counts = torch.cat(batched_tile_counts, dim=0)
        cat_tile_keys = torch.repeat_interleave(cat_row_ids, cat_tile_counts).contiguous()
        cat_tile_base = torch.cumsum(cat_tile_counts, dim=0) - cat_tile_counts
        cat_tile_base_for_tile = torch.repeat_interleave(cat_tile_base, cat_tile_counts)
        cat_total_tiles = cat_tile_keys.numel()
        cat_tile_idx_f32 = torch.arange(cat_total_tiles, dtype=torch.int32, device=topk_head.device) - cat_tile_base_for_tile

        total_tiles_tensor = torch.tensor(per_slot_total_tiles, dtype=torch.int64, device="cpu")
        tile_offsets = torch.empty((num_slots + 1,), dtype=torch.int64)
        tile_offsets[0] = 0
        tile_offsets[1:] = torch.cumsum(total_tiles_tensor, dim=0)

        for s in range(num_slots):
            t_start = int(tile_offsets[s].item())
            t_end = int(tile_offsets[s + 1].item())
            if t_start < t_end:
                slot_tile_keys = cat_tile_keys[t_start:t_end]
                slot_tile_starts_global = (all_row_offsets_parts[s][slot_tile_keys.to(torch.long)] + cat_tile_idx_f32[t_start:t_end] * block_q).contiguous()
                all_tile_keys_parts[s] = slot_tile_keys
                all_tile_starts_parts[s] = slot_tile_starts_global

    sorted_queries = sorted_q.to(torch.int32).contiguous()
    return all_tile_keys_parts, all_tile_starts_parts, all_row_offsets_parts, sorted_queries, slot_boundaries, slot_inner


@torch.no_grad()
def _minimax_m3_build_kv_outer_slot_tiles(
    topk_head: torch.Tensor,
    slot: int,
    batch: int,
    query_len: int,
    max_sparse_blocks: int,
    block_q: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    total_q = topk_head.shape[0]
    blocks = topk_head[:, slot]
    query_ids = torch.arange(total_q, device=topk_head.device, dtype=torch.int64)
    batch_ids = query_ids // query_len
    valid = (blocks >= 0) & (blocks < max_sparse_blocks) & (batch_ids < batch)
    if not bool(valid.any().item()):
        return None

    valid_blocks = blocks[valid].to(torch.int64)
    valid_queries = query_ids[valid]
    valid_batch = batch_ids[valid]

    sort_keys = valid_batch * max_sparse_blocks + valid_blocks
    order = torch.argsort(sort_keys, stable=True)
    sorted_queries = valid_queries[order].to(torch.int32).contiguous()

    num_rows = batch * max_sparse_blocks
    counts = torch.bincount(sort_keys[order].to(torch.int32), minlength=num_rows).to(torch.int32)
    row_offsets = torch.empty((num_rows + 1,), dtype=torch.int32, device=topk_head.device)
    row_offsets[0] = 0
    row_offsets[1:] = torch.cumsum(counts, dim=0)

    tile_counts = torch.div(counts + block_q - 1, block_q, rounding_mode="floor")
    total_tiles = int(tile_counts.sum().item())
    if total_tiles == 0:
        return None

    row_ids = torch.arange(num_rows, dtype=torch.int32, device=topk_head.device)
    tile_keys = torch.repeat_interleave(row_ids, tile_counts).contiguous()
    tile_base = torch.cumsum(tile_counts, dim=0) - tile_counts
    tile_base_for_tile = torch.repeat_interleave(tile_base, tile_counts)
    tile_idx = torch.arange(total_tiles, dtype=torch.int32, device=topk_head.device) - tile_base_for_tile
    tile_starts = (row_offsets[tile_keys.to(torch.long)] + tile_idx * block_q).contiguous()
    return tile_keys, tile_starts, row_offsets, sorted_queries


@triton.jit
def _minimax_m3_sparse_prefill_kv_outer_state_update_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    tile_keys,
    tile_starts,
    row_offsets,
    sorted_queries,
    state_m,
    state_l,
    state_acc,
    q_len: tl.constexpr,
    total_q: tl.constexpr,
    kv_head: tl.constexpr,
    group_size: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    num_pages_per_seq: tl.constexpr,
    max_sparse_blocks: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    sparse_block_size: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row_key = tl.load(tile_keys + pid).to(tl.int64)
    entry_start = tl.load(tile_starts + pid).to(tl.int64)
    batch = row_key // max_sparse_blocks
    sparse_block = row_key - batch * max_sparse_blocks
    row_end = tl.load(row_offsets + row_key + 1).to(tl.int64)
    if row_end <= entry_start:
        return

    offs_q = tl.arange(0, BLOCK_Q)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    entry_offsets = entry_start + offs_q
    valid_q = entry_offsets < row_end

    query_global = tl.load(sorted_queries + entry_offsets, mask=valid_q, other=0).to(tl.int64)
    query_offset = query_global - batch * q_len
    prefix_len = tl.load(cache_seqlens + batch).to(tl.int64)
    visible_len = prefix_len + query_offset + 1

    first_q_head: tl.constexpr = kv_head * group_size
    q_ptrs = q + ((batch * q_len + query_offset[:, None, None]) * n_q_heads + first_q_head + offs_h[None, :, None]) * head_dim + offs_d[None, None, :]
    q_tile = tl.load(
        q_ptrs,
        mask=valid_q[:, None, None] & (offs_h[None, :, None] < group_size) & (offs_d[None, None, :] < head_dim),
        other=0.0,
    )
    q_rows = tl.reshape(q_tile, (BLOCK_Q * BLOCK_H, BLOCK_D))

    block_start = sparse_block * sparse_block_size
    token_pos = block_start + offs_n
    page = block_start // page_size
    page_off = block_start - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page).to(tl.int64)

    k_ptrs = k_cache + (((phys * page_size + page_off + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
    k_tile = tl.load(k_ptrs, mask=(offs_d[:, None] < head_dim), other=0.0)

    scores = tl.dot(q_rows, k_tile) * (scale * 1.4426950408889634)
    valid_q_rows = tl.reshape(tl.broadcast_to(valid_q[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    visible_rows = tl.reshape(tl.broadcast_to(visible_len[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    query_rows = tl.reshape(tl.broadcast_to(query_global[:, None], (BLOCK_Q, BLOCK_H)), (BLOCK_Q * BLOCK_H,))
    row_ids = tl.arange(0, BLOCK_Q * BLOCK_H)
    h_row = row_ids % BLOCK_H
    row_valid = valid_q_rows & (h_row < group_size)
    token_valid = token_pos[None, :] < visible_rows[:, None]
    scores = tl.where(row_valid[:, None] & token_valid, scores, -float("inf"))

    block_m = tl.max(scores, axis=1)
    p = tl.exp2(scores - block_m[:, None])
    p = tl.where(row_valid[:, None] & token_valid, p, 0.0)
    block_l = tl.sum(p, axis=1)

    v_ptrs = v_cache + (((phys * page_size + page_off + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
    v_tile = tl.load(v_ptrs, mask=(offs_d[None, :] < head_dim), other=0.0)
    block_acc = tl.dot(p.to(v_tile.dtype), v_tile)

    state_m_offsets = query_rows * n_q_heads + first_q_head + h_row
    state_l_offsets = query_rows * n_q_heads + first_q_head + h_row
    state_acc_offsets = (query_rows[:, None] * n_q_heads + first_q_head + h_row[:, None]) * head_dim + offs_d[None, :]

    old_m = tl.load(state_m + state_m_offsets, mask=row_valid, other=-float("inf"))
    old_l = tl.load(state_l + state_l_offsets, mask=row_valid, other=0.0)
    old_acc = tl.load(state_acc + state_acc_offsets, mask=row_valid[:, None] & (offs_d[None, :] < head_dim), other=0.0)

    new_m = tl.maximum(old_m, block_m)
    new_m_safe = tl.where(new_m > -float("inf"), new_m, 0.0)
    alpha = tl.where(old_m > -float("inf"), tl.exp2(old_m - new_m_safe), 0.0)
    beta = tl.where(block_m > -float("inf"), tl.exp2(block_m - new_m_safe), 0.0)
    new_l = old_l * alpha + block_l * beta
    new_acc = old_acc * alpha[:, None] + block_acc * beta[:, None]

    tl.store(state_m + state_m_offsets, new_m, mask=row_valid)
    tl.store(state_l + state_l_offsets, new_l, mask=row_valid)
    tl.store(state_acc + state_acc_offsets, new_acc.to(state_acc.dtype.element_ty), mask=row_valid[:, None] & (offs_d[None, :] < head_dim))


@triton.jit
def _minimax_m3_sparse_prefill_kv_outer_state_finalize_kernel(
    state_acc,
    state_l,
    out,
    total_q: tl.constexpr,
    n_q_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    query_global = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < head_dim

    offs_h = tl.arange(0, n_q_heads)
    acc = tl.load(
        state_acc + query_global * n_q_heads * head_dim + offs_h[:, None] * head_dim + offs_d[None, :],
        mask=d_mask[None, :],
        other=0.0,
    )
    l = tl.load(state_l + query_global * n_q_heads + offs_h)

    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_tile = tl.where(l[:, None] > 0.0, out_tile, 0.0)

    out_ptrs = out + query_global * n_q_heads * head_dim + offs_h[:, None] * head_dim + offs_d[None, :]
    tl.store(out_ptrs, out_tile.to(out.dtype.element_ty), mask=d_mask[None, :])


@torch.no_grad()
def minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton(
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
    block_q: int = 4,
    block_d: int | None = None,
    profile: bool = False,
) -> torch.Tensor:
    if not has_triton:
        raise RuntimeError("MiniMax-M3 fused-state KV-outer sparse Triton attention requires Triton")
    if not causal:
        raise NotImplementedError("MiniMax-M3 fused-state KV-outer sparse prefill currently requires causal=True")
    if q.shape[1] <= 1:
        raise ValueError("MiniMax-M3 fused-state KV-outer sparse prefill requires query_len > 1")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, cache_dim = k.shape
    if cache_dim != head_dim:
        raise ValueError("q/k/v head dimensions must match")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two for the Triton fused-state KV-outer sparse prefill kernel")
    if sparse_block_size > PAGE_SIZE or PAGE_SIZE % sparse_block_size != 0:
        raise ValueError("sparse_block_size must divide PAGE_SIZE")
    if block_q <= 0 or block_q & (block_q - 1):
        raise ValueError("block_q must be a positive power of two for the Triton fused-state KV-outer sparse prefill kernel")
    if block_d is not None and (block_d <= 0 or block_d & (block_d - 1)):
        raise ValueError("block_d must be a positive power of two for the Triton fused-state KV-outer sparse prefill kernel")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 fused-state KV-outer sparse Triton attention requires a paged cache")

    if not q.is_cuda or not k_cache.is_cuda or not v_cache.is_cuda:
        raise ValueError("MiniMax-M3 fused-state KV-outer sparse Triton attention requires CUDA tensors")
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

    cache_update_s = 0.0
    build_s = 0.0
    update_s = 0.0
    finalize_s = 0.0
    if profile:
        torch.cuda.synchronize(q.device)
        profile_start = time.perf_counter()
        update_start = profile_start
    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)
    if profile:
        torch.cuda.synchronize(q.device)
        cache_update_s = time.perf_counter() - update_start

    group_size = num_q_heads // num_kv_heads
    block_h = triton.next_power_of_2(group_size)
    max_sparse_blocks = block_table.shape[1] * PAGE_SIZE // sparse_block_size
    total_q = batch * query_len
    topk_blocks = topk.shape[2]
    out = torch.empty_like(q)

    state_m = torch.full((total_q, num_q_heads), -float("inf"), dtype=torch.float32, device=q.device)
    state_l = torch.zeros((total_q, num_q_heads), dtype=torch.float32, device=q.device)
    state_acc = torch.zeros((total_q, num_q_heads, head_dim), dtype=torch.float16, device=q.device)

    total_entries = 0
    total_tiles = 0

    with torch.cuda.device(q.device):
        for kv_head in range(num_kv_heads):
            index_head = min(kv_head, topk.shape[0] - 1)
            if profile:
                torch.cuda.synchronize(q.device)
                build_start = time.perf_counter()
            serial = _minimax_m3_build_kv_outer_slot_serial_tiles(
                topk[index_head],
                batch,
                query_len,
                max_sparse_blocks,
                block_q,
            )
            if profile:
                torch.cuda.synchronize(q.device)
                build_s += time.perf_counter() - build_start
            if serial is None:
                continue
            tile_keys_list, tile_starts_list, row_offsets_list, sorted_queries, slot_boundaries, _slot_inner = serial

            for slot in range(topk_blocks):
                tile_keys = tile_keys_list[slot]
                if tile_keys is None:
                    continue
                tile_starts = tile_starts_list[slot]
                row_offsets = row_offsets_list[slot]

                s_start = int(slot_boundaries[slot].item())
                s_end = int(slot_boundaries[slot + 1].item())

                tile_starts_local = tile_starts.to(torch.int64)
                sorted_queries_slot = sorted_queries[s_start:s_end]

                total_entries += int(sorted_queries_slot.numel())
                total_tiles += int(tile_keys.numel())
                if profile:
                    torch.cuda.synchronize(q.device)
                    update_start_kernel = time.perf_counter()
                _minimax_m3_sparse_prefill_kv_outer_state_update_kernel[(tile_keys.numel(),)](
                    q,
                    k_cache,
                    v_cache,
                    block_table,
                    cache_seqlens,
                    tile_keys,
                    tile_starts_local,
                    row_offsets,
                    sorted_queries_slot,
                    state_m,
                    state_l,
                    state_acc,
                    query_len,
                    total_q,
                    kv_head,
                    group_size,
                    num_q_heads,
                    num_kv_heads,
                    block_table.shape[1],
                    max_sparse_blocks,
                    PAGE_SIZE,
                    head_dim,
                    sparse_block_size,
                    float(sm_scale),
                    block_q,
                    block_h,
                    head_dim,
                    sparse_block_size,
                    num_warps=4,
                    num_stages=3,
                )
                if profile:
                    torch.cuda.synchronize(q.device)
                    update_s += time.perf_counter() - update_start_kernel

        finalize_d = block_d if block_d is not None else 64
        finalize_grid = (total_q, triton.cdiv(head_dim, finalize_d))
        if profile:
            torch.cuda.synchronize(q.device)
            finalize_start = time.perf_counter()
        _minimax_m3_sparse_prefill_kv_outer_state_finalize_kernel[finalize_grid](
            state_acc,
            state_l,
            out,
            total_q,
            num_q_heads,
            head_dim,
            finalize_d,
            num_warps=4,
            num_stages=3,
        )
        if profile:
            torch.cuda.synchronize(q.device)
            finalize_s = time.perf_counter() - finalize_start

    if profile:
        torch.cuda.synchronize(q.device)
        total_s = time.perf_counter() - profile_start
        print(
            "KV_OUTER_FUSED_STATE_PROFILE",
            "layer", cache_idx,
            "cache_seqlens", cache_seqlens.detach().cpu().tolist(),
            "q_len", query_len,
            "kv_heads", num_kv_heads,
            "slots", topk_blocks,
            "entries", total_entries,
            "tiles", total_tiles,
            "cache_update_ms", round(cache_update_s * 1000.0, 3),
            "build_ms", round(build_s * 1000.0, 3),
            "update_ms", round(update_s * 1000.0, 3),
            "finalize_ms", round(finalize_s * 1000.0, 3),
            "total_ms", round(total_s * 1000.0, 3),
            flush=True,
        )
    return out


@torch.no_grad()
def minimax_m3_sparse_attention_prefill_kv_outer_triton(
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
    block_q: int = 4,
    block_d: int | None = None,
    deduplicate_blocks: bool = True,
    profile: bool = False,
) -> torch.Tensor:
    if not has_triton:
        raise RuntimeError("MiniMax-M3 sparse Triton attention requires Triton")
    if not causal:
        raise NotImplementedError("MiniMax-M3 KV-outer sparse prefill currently requires causal=True")
    if q.shape[1] <= 1:
        raise ValueError("MiniMax-M3 KV-outer sparse prefill requires query_len > 1")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, cache_dim = k.shape
    if cache_dim != head_dim:
        raise ValueError("q/k/v head dimensions must match")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two for the Triton KV-outer sparse prefill kernel")
    if sparse_block_size > PAGE_SIZE or PAGE_SIZE % sparse_block_size != 0:
        raise ValueError("sparse_block_size must divide PAGE_SIZE")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if block_d is None:
        block_d = head_dim if head_dim <= 128 else 64
    if block_q <= 0 or block_q & (block_q - 1):
        raise ValueError("block_q must be a positive power of two for the Triton KV-outer sparse prefill kernel")
    if block_d <= 0 or block_d & (block_d - 1):
        raise ValueError("block_d must be a positive power of two for the Triton KV-outer sparse prefill kernel")

    if isinstance(cache, CacheLayer):
        k_cache, v_cache = cache.get_kv(cache_seqlens, block_table)
    elif isinstance(cache, Cache):
        k_cache, v_cache = cache.get_layer(cache_idx, cache_seqlens, block_table, -1, cache_instance)
    else:
        raise TypeError("MiniMax-M3 KV-outer sparse Triton attention requires a paged cache")

    if not q.is_cuda or not k_cache.is_cuda or not v_cache.is_cuda:
        raise ValueError("MiniMax-M3 KV-outer sparse Triton attention requires CUDA tensors")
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

    cache_update_s = 0.0
    build_s = 0.0
    partial_s = 0.0
    merge_s = 0.0
    total_entries = 0
    total_tiles = 0
    empty_heads = 0
    if profile:
        torch.cuda.synchronize(q.device)
        profile_start = time.perf_counter()
        update_start = profile_start
    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)
    if profile:
        torch.cuda.synchronize(q.device)
        cache_update_s = time.perf_counter() - update_start

    group_size = num_q_heads // num_kv_heads
    block_h = triton.next_power_of_2(group_size)
    max_sparse_blocks = block_table.shape[1] * PAGE_SIZE // sparse_block_size
    total_q = batch * query_len
    topk_blocks = topk.shape[2]
    out = torch.empty_like(q)
    partial_out_workspace = torch.empty(
        (topk_blocks, total_q, group_size, head_dim),
        dtype=q.dtype,
        device=q.device,
    )
    partial_lse_workspace = torch.empty(
        (topk_blocks, total_q, group_size),
        dtype=torch.float32,
        device=q.device,
    )

    with torch.cuda.device(q.device):
        for kv_head in range(num_kv_heads):
            index_head = min(kv_head, topk.shape[0] - 1)
            if profile:
                torch.cuda.synchronize(q.device)
                build_start = time.perf_counter()
            tiles = _minimax_m3_build_kv_outer_tiles(
                topk[index_head],
                batch,
                query_len,
                max_sparse_blocks,
                block_q,
                deduplicate_blocks,
            )
            if profile:
                torch.cuda.synchronize(q.device)
                build_s += time.perf_counter() - build_start
            if tiles is None:
                empty_heads += 1
                out[:, :, kv_head * group_size:(kv_head + 1) * group_size].zero_()
                continue
            tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots = tiles
            total_entries += int(sorted_queries.numel())
            total_tiles += int(tile_keys.numel())
            partial_out = partial_out_workspace
            partial_lse = partial_lse_workspace
            partial_lse.fill_(-torch.inf)
            if profile:
                torch.cuda.synchronize(q.device)
                partial_start = time.perf_counter()
            _minimax_m3_sparse_prefill_kv_outer_partial_kernel[(tile_keys.numel(),)](
                q,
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
                query_len,
                total_q,
                kv_head,
                group_size,
                num_q_heads,
                num_kv_heads,
                block_table.shape[1],
                max_sparse_blocks,
                PAGE_SIZE,
                head_dim,
                topk_blocks,
                sparse_block_size,
                float(sm_scale),
                block_q,
                block_h,
                head_dim,
                sparse_block_size,
                num_warps=4,
                num_stages=3,
            )
            if profile:
                torch.cuda.synchronize(q.device)
                partial_s += time.perf_counter() - partial_start
            merge_grid = (total_q, triton.cdiv(head_dim, block_d))
            if profile:
                torch.cuda.synchronize(q.device)
                merge_start = time.perf_counter()
            _minimax_m3_sparse_prefill_kv_outer_merge_kernel[merge_grid](
                partial_out,
                partial_lse,
                out,
                total_q,
                query_len,
                kv_head,
                group_size,
                num_q_heads,
                head_dim,
                topk_blocks,
                block_h,
                block_d,
                num_warps=4,
                num_stages=3,
            )
            if profile:
                torch.cuda.synchronize(q.device)
                merge_s += time.perf_counter() - merge_start

    if profile:
        torch.cuda.synchronize(q.device)
        total_s = time.perf_counter() - profile_start
        print(
            "KV_OUTER_PROFILE",
            "layer", cache_idx,
            "cache_seqlens", cache_seqlens.detach().cpu().tolist(),
            "q_len", query_len,
            "kv_heads", num_kv_heads,
            "entries", total_entries,
            "tiles", total_tiles,
            "empty_heads", empty_heads,
            "cache_update_ms", round(cache_update_s * 1000.0, 3),
            "build_ms", round(build_s * 1000.0, 3),
            "partial_ms", round(partial_s * 1000.0, 3),
            "merge_ms", round(merge_s * 1000.0, 3),
            "total_ms", round(total_s * 1000.0, 3),
            flush=True,
        )
    return out


@torch.no_grad()
def minimax_m3_sparse_attention_decode_triton(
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
    num_topk_chunks: int | None = None,
) -> torch.Tensor:
    """Phase 4C Triton sparse decode attention with split-K over selected blocks."""
    if not has_triton:
        raise RuntimeError("MiniMax-M3 sparse Triton attention requires Triton")
    if not causal:
        raise NotImplementedError("MiniMax-M3 sparse Triton attention currently requires causal=True")
    if q.shape[1] != 1:
        raise ValueError("MiniMax-M3 sparse Triton decode requires query_len == 1")

    batch, query_len, num_q_heads, head_dim = q.shape
    _, _, num_kv_heads, cache_dim = k.shape
    if cache_dim != head_dim:
        raise ValueError("q/k/v head dimensions must match")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two for the Triton sparse decode kernel")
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
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    if not topk.is_contiguous():
        topk = topk.contiguous()
    if not block_table.is_contiguous():
        block_table = block_table.contiguous()

    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)
    seq_lens = (cache_seqlens + query_len).contiguous()

    if block_n is None:
        block_n = sparse_block_size
    if block_dv is None:
        block_dv = head_dim

    out = torch.empty_like(q)
    use_gqa = block_n == sparse_block_size and block_dv == head_dim and head_dim >= 16
    if use_gqa and num_topk_chunks is None:
        num_topk_chunks = 1

    with torch.cuda.device(q.device):
        if use_gqa and num_topk_chunks <= 1:
            group_size = num_q_heads // num_kv_heads
            grid = (batch, num_kv_heads)
            _minimax_m3_sparse_decode_gqa_kernel[grid](
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                topk,
                out,
                batch,
                num_q_heads,
                num_kv_heads,
                topk.shape[0],
                block_table.shape[1],
                PAGE_SIZE,
                head_dim,
                topk.shape[2],
                triton.next_power_of_2(topk.shape[2]),
                sparse_block_size,
                float(sm_scale),
                triton.next_power_of_2(group_size),
                head_dim,
                sparse_block_size,
                num_warps=4,
                num_stages=3,
            )
        elif use_gqa:
            group_size = num_q_heads // num_kv_heads
            num_topk_chunks = max(1, min(num_topk_chunks, topk.shape[2]))
            partial_out = torch.empty(
                (num_topk_chunks, batch, num_q_heads, head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            partial_lse = torch.empty(
                (num_topk_chunks, batch, num_q_heads),
                dtype=torch.float32,
                device=q.device,
            )
            decode_grid = (batch * num_topk_chunks, num_kv_heads)
            _minimax_m3_sparse_decode_gqa_split_kernel[decode_grid](
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                topk,
                partial_out,
                partial_lse,
                batch,
                num_q_heads,
                num_kv_heads,
                topk.shape[0],
                block_table.shape[1],
                PAGE_SIZE,
                head_dim,
                topk.shape[2],
                triton.next_power_of_2(topk.shape[2]),
                sparse_block_size,
                float(sm_scale),
                num_topk_chunks,
                triton.next_power_of_2(group_size),
                head_dim,
                sparse_block_size,
                num_warps=4,
                num_stages=3,
            )
            merge_grid = (batch * num_q_heads, triton.cdiv(head_dim, block_dv))
            _minimax_m3_sparse_decode_merge_kernel[merge_grid](
                partial_out,
                partial_lse,
                out,
                batch,
                num_q_heads,
                head_dim,
                block_dv,
                num_topk_chunks,
                num_warps=4,
                num_stages=3,
            )
        else:
            if num_topk_chunks is None:
                target_chunks = max(1, min(topk.shape[2], 256 // max(1, batch * num_q_heads)))
                num_topk_chunks = 1 << (target_chunks.bit_length() - 1)
            num_topk_chunks = max(1, min(num_topk_chunks, topk.shape[2]))
            chunk_topk = triton.cdiv(topk.shape[2], num_topk_chunks)
            partial_out = torch.empty(
                (num_topk_chunks, batch, num_q_heads, head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            partial_lse = torch.empty(
                (num_topk_chunks, batch, num_q_heads),
                dtype=torch.float32,
                device=q.device,
            )
            decode_grid = (batch * num_q_heads * num_topk_chunks, triton.cdiv(head_dim, block_dv))
            _minimax_m3_sparse_decode_kernel[decode_grid](
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                topk,
                partial_out,
                partial_lse,
                batch,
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
                num_topk_chunks,
                chunk_topk,
                num_warps=4,
                num_stages=3,
            )
            merge_grid = (batch * num_q_heads, triton.cdiv(head_dim, block_dv))
            _minimax_m3_sparse_decode_merge_kernel[merge_grid](
                partial_out,
                partial_lse,
                out,
                batch,
                num_q_heads,
                head_dim,
                block_dv,
                num_topk_chunks,
                num_warps=4,
                num_stages=3,
            )

    return out
