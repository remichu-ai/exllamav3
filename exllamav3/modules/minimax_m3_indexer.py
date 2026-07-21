from __future__ import annotations

import torch

from ..constants import PAGE_SIZE


SPARSE_BLOCK_SIZE = 128


def _num_sparse_blocks(num_tokens: torch.Tensor | int, block_size: int = SPARSE_BLOCK_SIZE):
    return (num_tokens + block_size - 1) // block_size


def _block_keys(
    index_k_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    sparse_block_idx: int,
    sparse_block_size: int,
) -> torch.Tensor:
    tokens_per_page = index_k_cache.shape[1]
    block_token_start = sparse_block_idx * sparse_block_size
    page_offset = block_token_start // tokens_per_page
    token_offset = block_token_start % tokens_per_page

    assert token_offset + sparse_block_size <= tokens_per_page, (
        "Sparse block must fit within one cache page. This requires "
        "sparse_block_size to divide the cache page size."
    )

    page = int(block_table_row[page_offset].item())
    return index_k_cache[page, token_offset:token_offset + sparse_block_size]


@torch.no_grad()
def minimax_m3_update_index_k_cache_torch(
    index_k_cache: torch.Tensor,
    index_k: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    page_size: int = PAGE_SIZE,
) -> None:
    """Scatter current chunk index keys into the MiniMax-M3 side cache.

    Shapes:
    - index_k_cache: [num_pages, page_size, index_dim]
    - index_k: [batch, query_len, index_dim]
    - block_table: [batch, max_pages]
    - cache_seqlens: [batch], lengths before appending this query chunk
    """

    batch, query_len, _ = index_k.shape
    assert index_k_cache.shape[1] == page_size

    for batch_idx in range(batch):
        start_pos = int(cache_seqlens[batch_idx].item())
        end_pos = start_pos + query_len
        block_table_row = block_table[batch_idx]
        if start_pos % page_size == 0 and query_len % page_size == 0:
            page_start = start_pos // page_size
            page_count = query_len // page_size
            source = index_k[batch_idx].reshape(page_count, page_size, index_k.shape[-1])
            if block_table_row.device.type == "cpu" and page_count > 0:
                first_page = int(block_table_row[page_start].item())
                contiguous = True
                for page_idx in range(1, page_count):
                    if int(block_table_row[page_start + page_idx].item()) != first_page + page_idx:
                        contiguous = False
                        break
                if contiguous:
                    index_k_cache[first_page:first_page + page_count] = source
                    continue
            pages = block_table_row[page_start:page_start + page_count].to(
                index_k_cache.device,
                dtype=torch.long,
                non_blocking=True,
            )
            index_k_cache[pages] = source
            continue
        query_start = 0

        while start_pos + query_start < end_pos:
            token_pos = start_pos + query_start
            page_offset = token_pos // page_size
            token_offset = token_pos % page_size
            chunk_len = min(page_size - token_offset, query_len - query_start)
            page = int(block_table_row[page_offset].item())
            query_slice = slice(query_start, query_start + chunk_len)
            cache_slice = slice(token_offset, token_offset + chunk_len)
            index_k_cache[page, cache_slice] = index_k[batch_idx, query_slice]
            query_start += chunk_len

@torch.no_grad()
def minimax_m3_index_score_torch(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_seq_len: int,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
) -> torch.Tensor:
    """Reference MiniMax-M3 index block scorer.

    Shapes:
    - index_q: [total_q, num_index_heads, index_dim]
    - index_k_cache: [num_pages, page_size, index_dim]
    - block_table: [batch, max_pages]

    Returns [num_index_heads, total_q, max_sparse_blocks]. Each score is the
    max dot product over visible tokens in one sparse block.
    """

    total_q, num_index_heads, _ = index_q.shape
    batch = cu_seqlens_q.shape[0] - 1
    max_sparse_blocks = _num_sparse_blocks(max_seq_len, sparse_block_size)
    score = torch.full(
        (num_index_heads, total_q, max_sparse_blocks),
        -torch.inf,
        dtype=torch.float32,
        device=index_q.device,
    )

    for batch_idx in range(batch):
        q_start = int(cu_seqlens_q[batch_idx].item())
        q_end = int(cu_seqlens_q[batch_idx + 1].item())
        prefix_len = int(prefix_lens[batch_idx].item())
        seq_len = int(seq_lens[batch_idx].item())
        block_table_row = block_table[batch_idx]
        q_len = q_end - q_start
        if q_len <= 0:
            continue

        q = index_q[q_start:q_end].float()
        q_positions = torch.arange(q_len, dtype=torch.int64, device=index_q.device) + prefix_len
        visible_blocks = int(_num_sparse_blocks(min(seq_len, prefix_len + q_len), sparse_block_size))

        for sparse_block_idx in range(visible_blocks):
            block_start = sparse_block_idx * sparse_block_size
            block_end = min(block_start + sparse_block_size, seq_len)
            if block_end <= block_start:
                continue

            keys = _block_keys(
                index_k_cache,
                block_table_row,
                sparse_block_idx,
                sparse_block_size,
            )[:block_end - block_start].float()
            dots = torch.einsum("qhd,td->hqt", q, keys)
            key_positions = torch.arange(block_start, block_end, dtype=torch.int64, device=index_q.device)
            visible = key_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
            dots = dots.masked_fill(~visible.unsqueeze(0), -torch.inf)
            score[:, q_start:q_end, sparse_block_idx] = dots.max(dim=-1).values

    return score


@torch.no_grad()
def minimax_m3_index_topk_torch(
    score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
) -> torch.Tensor:
    """Reference MiniMax-M3 top-k block selector.

    Forced init blocks receive priority 1e30 and forced local blocks receive
    priority 1e29, matching the vLLM Triton path where local priority overrides
    init priority if both masks overlap.
    """

    num_index_heads, total_q, max_sparse_blocks = score.shape
    batch = cu_seqlens_q.shape[0] - 1
    topk_idx = torch.full(
        (num_index_heads, total_q, topk),
        -1,
        dtype=torch.int32,
        device=score.device,
    )

    for batch_idx in range(batch):
        q_start = int(cu_seqlens_q[batch_idx].item())
        q_end = int(cu_seqlens_q[batch_idx + 1].item())
        prefix_len = int(prefix_lens[batch_idx].item())
        q_len = min(q_end - q_start, max_query_len)
        if q_len <= 0:
            continue

        q_positions = torch.arange(q_len, dtype=torch.int64, device=score.device) + prefix_len
        valid_blocks = ((q_positions + sparse_block_size) // sparse_block_size).clamp(max=max_sparse_blocks)
        block_ids = torch.arange(max_sparse_blocks, dtype=torch.int64, device=score.device)
        valid_mask = block_ids.unsqueeze(0) < valid_blocks.unsqueeze(1)
        block_scores = score[:, q_start:q_start + q_len].clone().float()
        block_scores = block_scores.masked_fill(~valid_mask.unsqueeze(0), -torch.inf)

        if init_blocks:
            init_mask = (block_ids < init_blocks).unsqueeze(0) & valid_mask
            block_scores = torch.where(init_mask.unsqueeze(0), torch.full_like(block_scores, 1e30), block_scores)
        if local_blocks:
            local_start = (valid_blocks - local_blocks).clamp(min=0)
            local_mask = (block_ids.unsqueeze(0) >= local_start.unsqueeze(1)) & valid_mask
            block_scores = torch.where(local_mask.unsqueeze(0), torch.full_like(block_scores, 1e29), block_scores)

        selected_count = min(topk, max_sparse_blocks)
        selected = torch.argsort(block_scores, dim=-1, descending=True, stable=True)[..., :selected_count]
        selected_valid = torch.arange(selected_count, device=score.device).unsqueeze(0) < valid_blocks.unsqueeze(1)
        selected = selected.masked_fill(~selected_valid.unsqueeze(0), -1)
        topk_idx[:, q_start:q_start + q_len, :selected_count] = selected.to(torch.int32)

    return topk_idx


@torch.no_grad()
def minimax_m3_index_prefill_torch(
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
) -> torch.Tensor:
    score = minimax_m3_index_score_torch(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_seq_len,
        sparse_block_size,
    )
    return minimax_m3_index_topk_torch(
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
def minimax_m3_index_decode_torch(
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
    batch = seq_lens.shape[0]
    assert index_q.shape[0] == batch * decode_query_len

    num_index_heads = index_q.shape[1]
    max_sparse_blocks = int(_num_sparse_blocks(max_seq_len, sparse_block_size))
    topk_idx = torch.full(
        (num_index_heads, index_q.shape[0], topk),
        -1,
        dtype=torch.int32,
        device=index_q.device,
    )

    token_offsets = torch.arange(sparse_block_size, dtype=torch.int64, device=index_q.device)

    for batch_idx in range(batch):
        seq_len = int(seq_lens[batch_idx].item())
        block_table_row = block_table[batch_idx]
        for q_offset in range(decode_query_len):
            q_global = batch_idx * decode_query_len + q_offset
            kv_len = seq_len - decode_query_len + q_offset + 1
            if kv_len <= 0:
                continue

            num_blocks = int(_num_sparse_blocks(kv_len, sparse_block_size))
            sparse_blocks = torch.arange(num_blocks, dtype=torch.int64, device=index_q.device)
            block_starts = sparse_blocks * sparse_block_size
            page_offsets = block_starts % PAGE_SIZE
            pages = block_table_row[(block_starts // PAGE_SIZE).to(torch.long)].to(torch.long)
            key_offsets = page_offsets[:, None] + token_offsets[None, :]
            keys = index_k_cache[pages[:, None], key_offsets].float()

            q = index_q[q_global].float()
            dots = torch.einsum("hd,btd->hbt", q, keys)
            visible = block_starts[:, None] + token_offsets[None, :] < kv_len
            dots = dots.masked_fill(~visible.unsqueeze(0), -torch.inf)
            scores = dots.max(dim=-1).values

            if init_blocks:
                scores[:, :min(init_blocks, num_blocks)] = 1e30
            if local_blocks:
                local_start = max(0, num_blocks - local_blocks)
                scores[:, local_start:num_blocks] = 1e29

            selected_count = min(topk, num_blocks)
            selected = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :selected_count]
            topk_idx[:, q_global, :selected_count] = selected.to(torch.int32)

    return topk_idx
