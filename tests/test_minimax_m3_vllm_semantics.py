import torch

from exllamav3.cache import CacheLayer
from exllamav3.modules.minimax_m3_indexer import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_index_decode_torch,
    minimax_m3_index_score_torch,
    minimax_m3_index_topk_torch,
)
from exllamav3.modules.minimax_m3_sparse_attn import minimax_m3_sparse_attention_torch


class DummyCacheLayer(CacheLayer):
    def __init__(self, k, v):
        self.k = k
        self.v = v
        self.max_num_tokens = k.shape[0] * k.shape[1]

    def alloc(self, device):
        pass

    def free(self):
        pass

    def get_kv(self, cache_seqlens, block_table, sliding_window=-1):
        return self.k, self.v

    def update_kv(self, cache_seqlens, block_table, k, v, length):
        pass

    def copy_page(self, source, from_page, to_page, num_tokens):
        pass

    def get_tensors(self):
        return [self.k, self.v]

    def storage_size(self):
        return 0

    def overhead_size(self):
        return 0

    def tp_export(self, plan):
        return {}

    def get_kv_alloc_placeholder(self):
        return None


def _num_blocks(tokens, block_size=SPARSE_BLOCK_SIZE):
    return (int(tokens) + block_size - 1) // block_size


def _fill_index_caches(logical_index_k):
    seq_len, index_dim = logical_index_k.shape
    vllm_blocks = _num_blocks(seq_len)
    exllama_pages = (seq_len + 255) // 256
    vllm_cache = torch.zeros((vllm_blocks, SPARSE_BLOCK_SIZE, index_dim), dtype=logical_index_k.dtype)
    exllama_cache = torch.zeros((exllama_pages, 256, index_dim), dtype=logical_index_k.dtype)
    for pos in range(seq_len):
        vllm_cache[pos // SPARSE_BLOCK_SIZE, pos % SPARSE_BLOCK_SIZE] = logical_index_k[pos]
        exllama_cache[pos // 256, pos % 256] = logical_index_k[pos]
    vllm_block_table = torch.arange(vllm_blocks, dtype=torch.int32).unsqueeze(0)
    exllama_block_table = torch.arange(exllama_pages, dtype=torch.int32).unsqueeze(0)
    return vllm_cache, vllm_block_table, exllama_cache, exllama_block_table


def _vllm_index_score_torch(index_q, index_k_cache, block_table, cu_seqlens_q, seq_lens, prefix_lens, max_seq_len):
    total_q, num_index_heads, _ = index_q.shape
    max_blocks = _num_blocks(max_seq_len)
    score = torch.full((num_index_heads, total_q, max_blocks), -torch.inf, dtype=torch.float32)
    for batch_idx in range(cu_seqlens_q.numel() - 1):
        q_start = int(cu_seqlens_q[batch_idx].item())
        q_end = int(cu_seqlens_q[batch_idx + 1].item())
        prefix_len = int(prefix_lens[batch_idx].item())
        seq_len = int(seq_lens[batch_idx].item())
        q_len = q_end - q_start
        q_positions = torch.arange(q_len) + prefix_len
        for sparse_block in range(_num_blocks(min(seq_len, prefix_len + q_len))):
            block_start = sparse_block * SPARSE_BLOCK_SIZE
            block_end = min(seq_len, block_start + SPARSE_BLOCK_SIZE)
            page = int(block_table[batch_idx, sparse_block].item())
            keys = index_k_cache[page, :block_end - block_start].float()
            dots = torch.einsum("qhd,td->hqt", index_q[q_start:q_end].float(), keys)
            key_positions = torch.arange(block_start, block_end)
            visible = key_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
            dots = dots.masked_fill(~visible.unsqueeze(0), -torch.inf)
            score[:, q_start:q_end, sparse_block] = dots.max(dim=-1).values
    return score


def _vllm_index_decode_torch(index_q, index_k_cache, block_table, seq_lens, max_seq_len, topk, init_blocks=0, local_blocks=0):
    batch = seq_lens.shape[0]
    num_index_heads = index_q.shape[1]
    max_blocks = _num_blocks(max_seq_len)
    out = torch.full((num_index_heads, index_q.shape[0], topk), -1, dtype=torch.int32)
    token_offsets = torch.arange(SPARSE_BLOCK_SIZE)
    for batch_idx in range(batch):
        seq_len = int(seq_lens[batch_idx].item())
        num_blocks = _num_blocks(seq_len)
        scores = torch.full((num_index_heads, max_blocks), -torch.inf, dtype=torch.float32)
        for sparse_block in range(num_blocks):
            block_start = sparse_block * SPARSE_BLOCK_SIZE
            block_end = min(seq_len, block_start + SPARSE_BLOCK_SIZE)
            page = int(block_table[batch_idx, sparse_block].item())
            keys = index_k_cache[page, token_offsets[:block_end - block_start]].float()
            dots = torch.einsum("hd,td->ht", index_q[batch_idx].float(), keys)
            scores[:, sparse_block] = dots.max(dim=-1).values
        if init_blocks:
            scores[:, :min(init_blocks, num_blocks)] = 1e30
        if local_blocks:
            scores[:, max(0, num_blocks - local_blocks):num_blocks] = 1e29
        selected_count = min(topk, num_blocks)
        selected = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :selected_count]
        out[:, batch_idx, :selected_count] = selected.to(torch.int32)
    return out


def _fill_kv_caches(logical_k, logical_v):
    seq_len, num_kv_heads, head_dim = logical_k.shape
    vllm_blocks = _num_blocks(seq_len)
    exllama_pages = (seq_len + 255) // 256
    vllm_k = torch.zeros((vllm_blocks, SPARSE_BLOCK_SIZE, num_kv_heads, head_dim), dtype=logical_k.dtype)
    vllm_v = torch.zeros_like(vllm_k)
    exllama_k = torch.zeros((exllama_pages, 256, num_kv_heads, head_dim), dtype=logical_k.dtype)
    exllama_v = torch.zeros_like(exllama_k)
    for pos in range(seq_len):
        vllm_k[pos // SPARSE_BLOCK_SIZE, pos % SPARSE_BLOCK_SIZE] = logical_k[pos]
        vllm_v[pos // SPARSE_BLOCK_SIZE, pos % SPARSE_BLOCK_SIZE] = logical_v[pos]
        exllama_k[pos // 256, pos % 256] = logical_k[pos]
        exllama_v[pos // 256, pos % 256] = logical_v[pos]
    vllm_block_table = torch.arange(vllm_blocks, dtype=torch.int32).unsqueeze(0)
    exllama_block_table = torch.arange(exllama_pages, dtype=torch.int32).unsqueeze(0)
    return vllm_k, vllm_v, vllm_block_table, exllama_k, exllama_v, exllama_block_table


def _vllm_sparse_attention_torch(q, k, v, k_cache, v_cache, block_table, cache_seqlens, topk, sm_scale):
    batch, query_len, num_q_heads, _ = q.shape
    num_kv_heads = k.shape[2]
    heads_per_kv = num_q_heads // num_kv_heads
    out = torch.empty_like(q)
    for batch_idx in range(batch):
        prefix_len = int(cache_seqlens[batch_idx].item())
        for query_idx in range(query_len):
            pos = prefix_len + query_idx
            k_cache[pos // SPARSE_BLOCK_SIZE, pos % SPARSE_BLOCK_SIZE] = k[batch_idx, query_idx]
            v_cache[pos // SPARSE_BLOCK_SIZE, pos % SPARSE_BLOCK_SIZE] = v[batch_idx, query_idx]
    for batch_idx in range(batch):
        prefix_len = int(cache_seqlens[batch_idx].item())
        for query_idx in range(query_len):
            global_query_idx = batch_idx * query_len + query_idx
            visible_len = prefix_len + query_idx + 1
            for q_head in range(num_q_heads):
                kv_head = q_head // heads_per_kv
                index_head = min(kv_head, topk.shape[0] - 1)
                keys = []
                values = []
                for sparse_block in topk[index_head, global_query_idx].tolist():
                    if sparse_block < 0:
                        continue
                    block_start = int(sparse_block) * SPARSE_BLOCK_SIZE
                    block_end = min(visible_len, block_start + SPARSE_BLOCK_SIZE)
                    if block_end <= block_start:
                        continue
                    page = int(block_table[batch_idx, sparse_block].item())
                    keys.append(k_cache[page, :block_end - block_start, kv_head])
                    values.append(v_cache[page, :block_end - block_start, kv_head])
                if not keys:
                    out[batch_idx, query_idx, q_head].zero_()
                    continue
                keys = torch.cat(keys, dim=0).float()
                values = torch.cat(values, dim=0).float()
                scores = torch.matmul(keys, q[batch_idx, query_idx, q_head].float()) * sm_scale
                weights = torch.softmax(scores, dim=0)
                out[batch_idx, query_idx, q_head] = torch.matmul(weights, values).to(out.dtype)
    return out


def test_index_prefill_matches_vllm_page128_semantics_with_exllama_page256():
    torch.manual_seed(10)
    seq_len = 385
    prefix_len = 129
    query_len = 17
    index_k = torch.randn((seq_len, 16), dtype=torch.float16)
    vllm_cache, vllm_block_table, exllama_cache, exllama_block_table = _fill_index_caches(index_k)
    index_q = torch.randn((query_len, 2, 16), dtype=torch.float16)
    cu_seqlens_q = torch.tensor([0, query_len], dtype=torch.int32)
    seq_lens = torch.tensor([prefix_len + query_len], dtype=torch.int32)
    prefix_lens = torch.tensor([prefix_len], dtype=torch.int32)

    vllm_score = _vllm_index_score_torch(
        index_q,
        vllm_cache,
        vllm_block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_seq_len=seq_len,
    )
    exllama_score = minimax_m3_index_score_torch(
        index_q,
        exllama_cache,
        exllama_block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_seq_len=seq_len,
    )
    assert torch.equal(exllama_score, vllm_score)

    vllm_topk = minimax_m3_index_topk_torch(
        vllm_score,
        cu_seqlens_q,
        prefix_lens,
        max_query_len=query_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    exllama_topk = minimax_m3_index_topk_torch(
        exllama_score,
        cu_seqlens_q,
        prefix_lens,
        max_query_len=query_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    assert torch.equal(exllama_topk, vllm_topk)


def test_index_decode_matches_vllm_page128_semantics_with_exllama_page256():
    torch.manual_seed(11)
    seq_len = 385
    index_k = torch.randn((seq_len, 16), dtype=torch.float16)
    vllm_cache, vllm_block_table, exllama_cache, exllama_block_table = _fill_index_caches(index_k)
    index_q = torch.randn((1, 2, 16), dtype=torch.float16)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)

    vllm_topk = _vllm_index_decode_torch(
        index_q,
        vllm_cache,
        vllm_block_table,
        seq_lens,
        max_seq_len=seq_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    exllama_topk = minimax_m3_index_decode_torch(
        index_q,
        exllama_cache,
        exllama_block_table,
        seq_lens,
        max_seq_len=seq_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    assert torch.equal(exllama_topk, vllm_topk)


def test_sparse_attention_matches_vllm_page128_semantics_with_exllama_page256():
    torch.manual_seed(12)
    prefix_len = 257
    query_len = 2
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 8
    logical_k = torch.randn((prefix_len, num_kv_heads, head_dim), dtype=torch.float16)
    logical_v = torch.randn((prefix_len, num_kv_heads, head_dim), dtype=torch.float16)
    vllm_k, vllm_v, vllm_block_table, exllama_k, exllama_v, exllama_block_table = _fill_kv_caches(logical_k, logical_v)
    q = torch.randn((1, query_len, num_q_heads, head_dim), dtype=torch.float16)
    k = torch.randn((1, query_len, num_kv_heads, head_dim), dtype=torch.float16)
    v = torch.randn((1, query_len, num_kv_heads, head_dim), dtype=torch.float16)
    topk = torch.tensor(
        [
            [[0, 1, 2], [2, 1, 0]],
            [[2, 0, 1], [1, 2, 0]],
        ],
        dtype=torch.int32,
    )
    cache_seqlens = torch.tensor([prefix_len], dtype=torch.int32)
    sm_scale = head_dim ** -0.5

    vllm_out = _vllm_sparse_attention_torch(
        q,
        k,
        v,
        vllm_k.clone(),
        vllm_v.clone(),
        vllm_block_table,
        cache_seqlens,
        topk,
        sm_scale,
    )
    exllama_out = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        DummyCacheLayer(exllama_k.clone(), exllama_v.clone()),
        cache_idx=0,
        cache_instance=None,
        block_table=exllama_block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=SPARSE_BLOCK_SIZE,
        sm_scale=sm_scale,
    )
    assert torch.allclose(exllama_out, vllm_out, atol=1e-3, rtol=1e-3)
