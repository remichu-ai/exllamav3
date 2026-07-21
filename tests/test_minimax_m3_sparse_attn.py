import math
import torch

from exllamav3.cache import CacheLayer
from exllamav3.modules.minimax_m3_sparse_attn import (
    has_triton,
    minimax_m3_sparse_attention_prefill_triton,
    minimax_m3_sparse_attention_decode_triton,
    minimax_m3_sparse_attention_prefill_kv_outer_triton,
    minimax_m3_sparse_attention_prefill_kv_outer_fused_triton,
    minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton,
    minimax_m3_sparse_attention_prefill_qtile_triton,
    minimax_m3_sparse_attention_torch,
    _update_paged_kv_cache,
    _minimax_m3_sparse_prefill_kv_outer_merge_kernel,
)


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


def dense_causal_reference(q, k, v, sm_scale):
    batch, query_len, num_q_heads, _ = q.shape
    num_kv_heads = k.shape[2]
    heads_per_kv = num_q_heads // num_kv_heads
    out = torch.empty_like(q)

    for batch_idx in range(batch):
        for query_idx in range(query_len):
            visible_len = query_idx + 1
            for q_head in range(num_q_heads):
                kv_head = q_head // heads_per_kv
                keys = k[batch_idx, :visible_len, kv_head]
                values = v[batch_idx, :visible_len, kv_head]
                scores = torch.matmul(keys, q[batch_idx, query_idx, q_head]) * sm_scale
                weights = torch.softmax(scores, dim=0)
                out[batch_idx, query_idx, q_head] = torch.matmul(weights, values)

    return out


def dense_decode_reference(q, k, v, sm_scale):
    batch, _, num_q_heads, _ = q.shape
    num_kv_heads = k.shape[2]
    heads_per_kv = num_q_heads // num_kv_heads
    out = torch.empty_like(q)

    for batch_idx in range(batch):
        for q_head in range(num_q_heads):
            kv_head = q_head // heads_per_kv
            keys = k[batch_idx, :, kv_head]
            values = v[batch_idx, :, kv_head]
            scores = torch.matmul(keys, q[batch_idx, 0, q_head]) * sm_scale
            weights = torch.softmax(scores, dim=0)
            out[batch_idx, 0, q_head] = torch.matmul(weights, values)

    return out


def test_sparse_attention_matches_dense_when_topk_covers_all_visible_blocks():
    torch.manual_seed(1234)
    q = torch.randn((1, 5, 4, 3), dtype=torch.float32)
    k = torch.randn((1, 5, 2, 3), dtype=torch.float32)
    v = torch.randn((1, 5, 2, 3), dtype=torch.float32)
    k_cache = torch.zeros((1, 256, 2, 3), dtype=torch.float32)
    v_cache = torch.zeros((1, 256, 2, 3), dtype=torch.float32)
    cache = DummyCacheLayer(k_cache, v_cache)
    block_table = torch.tensor([[0]], dtype=torch.int32)
    cache_seqlens = torch.tensor([0], dtype=torch.int32)
    topk = torch.zeros((2, 5, 1), dtype=torch.int32)
    sm_scale = 3 ** -0.5

    sparse = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    dense = dense_causal_reference(q, k, v, sm_scale)

    assert torch.allclose(sparse, dense, atol=1e-6, rtol=1e-6)


def test_sparse_attention_maps_second_sparse_block_inside_exllama_page():
    q = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    k = torch.ones((1, 1, 1, 1), dtype=torch.float32)
    v = torch.tensor([[[[42.0]]]], dtype=torch.float32)
    k_cache = torch.zeros((1, 256, 1, 1), dtype=torch.float32)
    v_cache = torch.zeros((1, 256, 1, 1), dtype=torch.float32)
    cache = DummyCacheLayer(k_cache, v_cache)
    block_table = torch.tensor([[0]], dtype=torch.int32)
    cache_seqlens = torch.tensor([128], dtype=torch.int32)
    topk = torch.tensor([[[1]]], dtype=torch.int32)

    sparse = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
    )

    assert sparse[0, 0, 0, 0].item() == 42.0


def test_sparse_attention_cache_update_copies_page_chunks():
    k_cache = torch.zeros((3, 256, 1, 2), dtype=torch.float16)
    v_cache = torch.zeros((3, 256, 1, 2), dtype=torch.float16)
    k = torch.arange(40, dtype=torch.float16).view(1, 20, 1, 2)
    v = k + 1000
    block_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    cache_seqlens = torch.tensor([250], dtype=torch.int32)

    _update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)

    assert torch.equal(k_cache[2, 250:256], k[0, :6])
    assert torch.equal(v_cache[2, 250:256], v[0, :6])
    assert torch.equal(k_cache[0, :14], k[0, 6:])
    assert torch.equal(v_cache[0, :14], v[0, 6:])


def test_sparse_attention_triton_prefill_matches_reference_when_topk_covers_all_visible_blocks():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(5678)
    device = torch.device("cuda")
    q = torch.randn((1, 5, 4, 8), dtype=torch.float16, device=device)
    k = torch.randn((1, 5, 2, 8), dtype=torch.float16, device=device)
    v = torch.randn((1, 5, 2, 8), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.zeros((2, 5, 1), dtype=torch.int32, device=device)
    sm_scale = 8 ** -0.5

    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
    )
    triton_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
    )

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    tri = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        triton_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, ref, atol=2e-3, rtol=2e-3)


def test_sparse_attention_kv_outer_prefill_matches_reference_when_topk_covers_all_visible_blocks():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(2468)
    device = torch.device("cuda")
    q = torch.randn((1, 6, 4, 16), dtype=torch.float16, device=device)
    k = torch.randn((1, 6, 2, 16), dtype=torch.float16, device=device)
    v = torch.randn((1, 6, 2, 16), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.zeros((2, 6, 1), dtype=torch.int32, device=device)
    sm_scale = 16 ** -0.5

    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )
    kv_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    kv_outer = minimax_m3_sparse_attention_prefill_kv_outer_triton(
        q,
        k,
        v,
        kv_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(kv_outer, ref, atol=2e-3, rtol=2e-3)


def test_sparse_attention_kv_outer_prefill_deduplicates_selected_blocks():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(1357)
    device = torch.device("cuda")
    q = torch.randn((1, 130, 4, 16), dtype=torch.float16, device=device)
    k = torch.randn((1, 130, 2, 16), dtype=torch.float16, device=device)
    v = torch.randn((1, 130, 2, 16), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.full((2, 130, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, 128:, 2] = 1
    sm_scale = 16 ** -0.5

    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )
    kv_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    kv_outer = minimax_m3_sparse_attention_prefill_kv_outer_triton(
        q,
        k,
        v,
        kv_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(kv_outer, ref, atol=2e-3, rtol=2e-3)



def test_sparse_attention_kv_outer_can_match_q_outer_duplicate_semantics():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(9753)
    device = torch.device("cuda")
    q = torch.randn((1, 256, 4, 16), dtype=torch.float16, device=device)
    k = torch.randn((1, 256, 2, 16), dtype=torch.float16, device=device)
    v = torch.randn((1, 256, 2, 16), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.full((2, 256, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, 128:, 2] = 1
    sm_scale = 16 ** -0.5

    q_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )
    kv_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )

    q_outer = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        q_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    kv_outer = minimax_m3_sparse_attention_prefill_kv_outer_triton(
        q,
        k,
        v,
        kv_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        deduplicate_blocks=False,
    )
    torch.cuda.synchronize()

    assert torch.allclose(kv_outer, q_outer, atol=2e-3, rtol=2e-3)



def test_sparse_attention_kv_outer_fused_matches_two_kernel_with_duplicates_and_prefix():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(8642)
    device = torch.device("cuda")
    batch = 2
    query_len = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 16
    prefix_len = 128
    q = torch.randn((batch, query_len, num_q_heads, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((batch, query_len, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((batch, query_len, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    cache_seqlens = torch.full((batch,), prefix_len, dtype=torch.int32, device=device)
    topk = torch.full((num_kv_heads, batch * query_len, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, :, 2] = 1
    sm_scale = head_dim ** -0.5

    prefix_k = torch.randn((4, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    prefix_v = torch.randn((4, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    two_kernel_cache = DummyCacheLayer(prefix_k.clone(), prefix_v.clone())
    fused_cache = DummyCacheLayer(prefix_k.clone(), prefix_v.clone())

    two_kernel = minimax_m3_sparse_attention_prefill_kv_outer_triton(
        q,
        k,
        v,
        two_kernel_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        deduplicate_blocks=False,
    )
    fused = minimax_m3_sparse_attention_prefill_kv_outer_fused_triton(
        q,
        k,
        v,
        fused_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(fused, two_kernel, atol=2e-3, rtol=2e-3)


def test_sparse_attention_kv_outer_merge_ignores_invalid_nan_partials():
    if not torch.cuda.is_available() or not has_triton:
        return

    device = torch.device("cuda")
    partial_out = torch.empty((2, 1, 1, 8), dtype=torch.float16, device=device)
    partial_out[0, 0, 0] = torch.arange(8, dtype=torch.float16, device=device)
    partial_out[1, 0, 0] = float("nan")
    partial_lse = torch.tensor([[[0.0]], [[-torch.inf]]], dtype=torch.float32, device=device)
    out = torch.empty((1, 1, 1, 8), dtype=torch.float16, device=device)

    _minimax_m3_sparse_prefill_kv_outer_merge_kernel[(1, 1)](
        partial_out,
        partial_lse,
        out,
        1,
        1,
        0,
        1,
        1,
        8,
        2,
        1,
        8,
        num_warps=4,
        num_stages=3,
    )
    torch.cuda.synchronize()

    assert not torch.isnan(out).any()
    assert torch.equal(out[0, 0, 0], partial_out[0, 0, 0])


def test_sparse_attention_triton_decode_matches_reference():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(9012)
    device = torch.device("cuda")
    q = torch.randn((1, 1, 4, 8), dtype=torch.float16, device=device)
    k = torch.randn((1, 1, 2, 8), dtype=torch.float16, device=device)
    v = torch.randn((1, 1, 2, 8), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.zeros((2, 1, 1), dtype=torch.int32, device=device)
    sm_scale = 8 ** -0.5

    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
    )
    triton_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
    )

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    tri = minimax_m3_sparse_attention_decode_triton(
        q,
        k,
        v,
        triton_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, ref, atol=2e-3, rtol=2e-3)


def test_sparse_attention_triton_decode_handles_empty_splitk_chunks():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(2468)
    device = torch.device("cuda")
    q = torch.randn((1, 1, 4, 8), dtype=torch.float16, device=device)
    k = torch.randn((1, 1, 2, 8), dtype=torch.float16, device=device)
    v = torch.randn((1, 1, 2, 8), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.full((2, 1, 16), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    sm_scale = 8 ** -0.5

    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
    )
    triton_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device),
    )

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    tri = minimax_m3_sparse_attention_decode_triton(
        q,
        k,
        v,
        triton_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        num_topk_chunks=4,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, ref, atol=2e-3, rtol=2e-3)


def test_sparse_attention_triton_decode_matches_dense_with_prefix_cache():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(3456)
    device = torch.device("cuda")
    num_prefix_tokens = 129
    q = torch.randn((1, 1, 4, 8), dtype=torch.float16, device=device)
    k = torch.randn((1, 1, 2, 8), dtype=torch.float16, device=device)
    v = torch.randn((1, 1, 2, 8), dtype=torch.float16, device=device)
    prefix_k = torch.randn((1, num_prefix_tokens, 2, 8), dtype=torch.float16, device=device)
    prefix_v = torch.randn((1, num_prefix_tokens, 2, 8), dtype=torch.float16, device=device)
    k_cache = torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device)
    v_cache = torch.zeros((1, 256, 2, 8), dtype=torch.float16, device=device)
    k_cache[0, :num_prefix_tokens] = prefix_k[0]
    v_cache[0, :num_prefix_tokens] = prefix_v[0]
    cache = DummyCacheLayer(k_cache, v_cache)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([num_prefix_tokens], dtype=torch.int32, device=device)
    topk = torch.tensor([[[0, 1]], [[0, 1]]], dtype=torch.int32, device=device)
    sm_scale = 8 ** -0.5

    tri = minimax_m3_sparse_attention_decode_triton(
        q,
        k,
        v,
        cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    dense = dense_decode_reference(
        q,
        torch.cat([prefix_k, k], dim=1),
        torch.cat([prefix_v, v], dim=1),
        sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, dense, atol=2e-3, rtol=2e-3)



def test_sparse_attention_triton_decode_gqa_matches_reference_with_group16():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(4567)
    device = torch.device("cuda")
    num_prefix_tokens = 129
    q = torch.randn((1, 1, 32, 16), dtype=torch.float16, device=device)
    k = torch.randn((1, 1, 2, 16), dtype=torch.float16, device=device)
    v = torch.randn((1, 1, 2, 16), dtype=torch.float16, device=device)
    prefix_k = torch.randn((1, num_prefix_tokens, 2, 16), dtype=torch.float16, device=device)
    prefix_v = torch.randn((1, num_prefix_tokens, 2, 16), dtype=torch.float16, device=device)
    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )
    triton_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, 16), dtype=torch.float16, device=device),
    )
    ref_cache.k[0, :num_prefix_tokens] = prefix_k[0]
    ref_cache.v[0, :num_prefix_tokens] = prefix_v[0]
    triton_cache.k[0, :num_prefix_tokens] = prefix_k[0]
    triton_cache.v[0, :num_prefix_tokens] = prefix_v[0]
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([num_prefix_tokens], dtype=torch.int32, device=device)
    topk = torch.tensor([[[0, 1]], [[1, 0]]], dtype=torch.int32, device=device)
    sm_scale = 16 ** -0.5

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    tri = minimax_m3_sparse_attention_decode_triton(
        q,
        k,
        v,
        triton_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, ref, atol=2e-3, rtol=2e-3)



def test_sparse_attention_triton_decode_gqa_matches_reference_actual_shape():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(6789)
    device = torch.device("cuda")
    head_dim = 128
    num_q_heads = 128
    num_kv_heads = 8
    num_prefix_tokens = 2049
    q = torch.randn((1, 1, num_q_heads, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, 1, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, 1, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    prefix_k = torch.randn((1, num_prefix_tokens, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    prefix_v = torch.randn((1, num_prefix_tokens, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    pages = 9
    ref_cache = DummyCacheLayer(
        torch.zeros((pages, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device),
        torch.zeros((pages, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device),
    )
    triton_cache = DummyCacheLayer(
        torch.zeros((pages, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device),
        torch.zeros((pages, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device),
    )
    for page in range(pages):
        start = page * 256
        end = min(num_prefix_tokens, start + 256)
        if end > start:
            ref_cache.k[page, :end - start] = prefix_k[0, start:end]
            ref_cache.v[page, :end - start] = prefix_v[0, start:end]
    triton_cache.k.copy_(ref_cache.k)
    triton_cache.v.copy_(ref_cache.v)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([num_prefix_tokens], dtype=torch.int32, device=device)
    topk_rows = [
        torch.tensor([16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=torch.int32, device=device),
        torch.tensor([0, 16, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9], dtype=torch.int32, device=device),
    ]
    topk = torch.stack([topk_rows[i % len(topk_rows)] for i in range(num_kv_heads)], dim=0).unsqueeze(1)
    sm_scale = head_dim ** -0.5

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    tri = minimax_m3_sparse_attention_decode_triton(
        q,
        k,
        v,
        triton_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, ref, atol=2e-3, rtol=2e-3)


def test_sparse_attention_triton_decode_gqa_split_matches_reference():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(5678)
    device = torch.device("cuda")
    num_prefix_tokens = 385
    q = torch.randn((1, 1, 32, 16), dtype=torch.float16, device=device)
    k = torch.randn((1, 1, 2, 16), dtype=torch.float16, device=device)
    v = torch.randn((1, 1, 2, 16), dtype=torch.float16, device=device)
    prefix_k = torch.randn((1, num_prefix_tokens, 2, 16), dtype=torch.float16, device=device)
    prefix_v = torch.randn((1, num_prefix_tokens, 2, 16), dtype=torch.float16, device=device)
    ref_cache = DummyCacheLayer(
        torch.zeros((2, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((2, 256, 2, 16), dtype=torch.float16, device=device),
    )
    triton_cache = DummyCacheLayer(
        torch.zeros((2, 256, 2, 16), dtype=torch.float16, device=device),
        torch.zeros((2, 256, 2, 16), dtype=torch.float16, device=device),
    )
    ref_cache.k[0, :256] = prefix_k[0, :256]
    ref_cache.v[0, :256] = prefix_v[0, :256]
    ref_cache.k[1, :num_prefix_tokens - 256] = prefix_k[0, 256:]
    ref_cache.v[1, :num_prefix_tokens - 256] = prefix_v[0, 256:]
    triton_cache.k.copy_(ref_cache.k)
    triton_cache.v.copy_(ref_cache.v)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([num_prefix_tokens], dtype=torch.int32, device=device)
    topk = torch.tensor([[[0, 1, 2, 3]], [[3, 1, 0, 2]]], dtype=torch.int32, device=device)
    sm_scale = 16 ** -0.5

    ref = minimax_m3_sparse_attention_torch(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    tri = minimax_m3_sparse_attention_decode_triton(
        q,
        k,
        v,
        triton_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        num_topk_chunks=2,
    )
    torch.cuda.synchronize()

    assert torch.allclose(tri, ref, atol=2e-3, rtol=2e-3)


@torch.no_grad()
def test_sparse_attention_qtile_blockq1_matches_q_outer():
    """Q-tile with BLOCK_Q=1 should produce identical output to Q-outer GQA."""
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(9753)
    device = torch.device("cuda")
    head_dim = 16
    q = torch.randn((1, 256, 4, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, 256, 2, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, 256, 2, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.full((2, 256, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, 128:, 2] = 1
    sm_scale = head_dim ** -0.5

    q_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )
    qtile_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )

    q_outer = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        q_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    qtile = minimax_m3_sparse_attention_prefill_qtile_triton(
        q,
        k,
        v,
        qtile_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        block_q=1,
    )
    torch.cuda.synchronize()

    assert torch.allclose(qtile, q_outer, atol=2e-3, rtol=2e-3, equal_nan=True)


@torch.no_grad()
def test_sparse_attention_qtile_blockq4_matches_q_outer():
    """Q-tile with BLOCK_Q=4 should match Q-outer GQA within fp16 tolerance."""
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(2093)
    device = torch.device("cuda")
    head_dim = 16
    q = torch.randn((1, 64, 4, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, 64, 2, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, 64, 2, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.full((2, 64, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, 32:, 2] = 1
    sm_scale = head_dim ** -0.5

    ref_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )
    qtile_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )

    q_outer = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        ref_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    qtile = minimax_m3_sparse_attention_prefill_qtile_triton(
        q,
        k,
        v,
        qtile_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        block_q=4,
    )
    torch.cuda.synchronize()

    assert torch.allclose(qtile, q_outer, atol=2e-3, rtol=2e-3, equal_nan=True)


@torch.no_grad()
def test_sparse_attention_qtile_partial_final_tile_matches_q_outer():
    """Q-tile handles query lengths that are not divisible by BLOCK_Q or sparse block size."""
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(2094)
    device = torch.device("cuda")
    head_dim = 16
    q_len = 67
    q = torch.randn((1, q_len, 4, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, q_len, 2, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, q_len, 2, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.zeros((2, q_len, 1), dtype=torch.int32, device=device)
    sm_scale = head_dim ** -0.5

    q_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )
    qtile_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )

    q_outer = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        q_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    qtile = minimax_m3_sparse_attention_prefill_qtile_triton(
        q,
        k,
        v,
        qtile_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        block_q=4,
    )
    torch.cuda.synchronize()

    assert torch.allclose(qtile, q_outer, atol=2e-3, rtol=2e-3)


@torch.no_grad()
def test_sparse_attention_qtile_all_same_block_per_slot():
    """Q-tile when all queries in tile share the same block — dedup should be effective."""
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(1111)
    device = torch.device("cuda")
    head_dim = 16
    q = torch.randn((1, 16, 4, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, 16, 2, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, 16, 2, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.full((2, 16, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, :, 2] = 1
    topk[:, :, 3] = 1
    sm_scale = head_dim ** -0.5

    q_outer_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )
    qtile_cache = DummyCacheLayer(
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((1, 256, 2, head_dim), dtype=torch.float16, device=device),
    )

    q_outer = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        q_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    qtile = minimax_m3_sparse_attention_prefill_qtile_triton(
        q,
        k,
        v,
        qtile_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        block_q=8,
    )
    torch.cuda.synchronize()

    assert torch.allclose(qtile, q_outer, atol=2e-3, rtol=2e-3, equal_nan=True)


@torch.no_grad()
def test_sparse_attention_qtile_all_different_blocks_per_slot():
    """Q-tile when every query in tile selects different blocks — worst case."""
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(2222)
    device = torch.device("cuda")
    head_dim = 16
    # Need enough context for a late tile to select 8 distinct valid causal blocks.
    q_len = 1024
    num_pages_needed = (q_len + 255) // 256
    total_cache_tokens = num_pages_needed * 256
    q = torch.randn((1, q_len, 4, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, q_len, 2, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, q_len, 2, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([list(range(num_pages_needed))], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([0], dtype=torch.int32, device=device)
    topk = torch.zeros((2, q_len, 4), dtype=torch.int32, device=device)
    # The tile starting at query 896 can causally see sparse blocks 0..7.
    topk[:, 896:904, 0] = torch.arange(8, device=device).unsqueeze(0)
    topk[:, :, 1] = 0
    topk[:, :, 2] = 0
    topk[:, :, 3] = 0
    sm_scale = head_dim ** -0.5

    q_outer_cache = DummyCacheLayer(
        torch.zeros((num_pages_needed, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((num_pages_needed, 256, 2, head_dim), dtype=torch.float16, device=device),
    )
    qtile_cache = DummyCacheLayer(
        torch.zeros((num_pages_needed, 256, 2, head_dim), dtype=torch.float16, device=device),
        torch.zeros((num_pages_needed, 256, 2, head_dim), dtype=torch.float16, device=device),
    )

    q_outer = minimax_m3_sparse_attention_prefill_triton(
        q,
        k,
        v,
        q_outer_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    qtile = minimax_m3_sparse_attention_prefill_qtile_triton(
        q,
        k,
        v,
        qtile_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        block_q=8,
    )
    torch.cuda.synchronize()

    assert torch.allclose(qtile, q_outer, atol=2e-3, rtol=2e-3, equal_nan=True)


@torch.no_grad()
def test_fused_state_kv_outer_matches_two_kernel():
    """Fused-state KV-outer matches two-kernel KV-outer with duplicate top-k blocks."""
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(8642)
    device = torch.device("cuda")
    batch = 2
    query_len = 8
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 16
    prefix_len = 128
    q = torch.randn((batch, query_len, num_q_heads, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((batch, query_len, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((batch, query_len, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    cache_seqlens = torch.full((batch,), prefix_len, dtype=torch.int32, device=device)
    topk = torch.full((num_kv_heads, batch * query_len, 4), -1, dtype=torch.int32, device=device)
    topk[:, :, 0] = 0
    topk[:, :, 1] = 0
    topk[:, :, 2] = 1
    sm_scale = head_dim ** -0.5

    prefix_k = torch.randn((4, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    prefix_v = torch.randn((4, 256, num_kv_heads, head_dim), dtype=torch.float16, device=device)
    two_kernel_cache = DummyCacheLayer(prefix_k.clone(), prefix_v.clone())
    fused_state_cache = DummyCacheLayer(prefix_k.clone(), prefix_v.clone())

    two_kernel = minimax_m3_sparse_attention_prefill_kv_outer_triton(
        q,
        k,
        v,
        two_kernel_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
        deduplicate_blocks=False,
    )
    fused_state = minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton(
        q,
        k,
        v,
        fused_state_cache,
        cache_idx=0,
        cache_instance=None,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        topk=topk,
        sparse_block_size=128,
        sm_scale=sm_scale,
    )
    torch.cuda.synchronize()

    assert torch.allclose(fused_state, two_kernel, atol=2e-3, rtol=2e-3)