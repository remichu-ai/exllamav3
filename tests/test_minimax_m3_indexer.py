import torch

from exllamav3.modules.minimax_m3_indexer import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_index_decode_torch,
    minimax_m3_index_score_torch,
    minimax_m3_update_index_k_cache_torch,
    minimax_m3_index_topk_torch,
)
from exllamav3.modules.minimax_m3_indexer_triton import (
    has_triton,
    minimax_m3_index_decode_triton,
    minimax_m3_index_prefill_triton,
    minimax_m3_index_score_triton,
    minimax_m3_index_score_triton_parallel_blocks,
)


def test_index_score_maps_two_sparse_blocks_per_exllama_page():
    index_k_cache = torch.zeros((1, 256, 1), dtype=torch.float16)
    index_k_cache[0, :SPARSE_BLOCK_SIZE, 0] = 1
    index_k_cache[0, SPARSE_BLOCK_SIZE:, 0] = 5

    index_q = torch.ones((130, 1, 1), dtype=torch.float16)
    block_table = torch.tensor([[0]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 130], dtype=torch.int32)
    seq_lens = torch.tensor([130], dtype=torch.int32)
    prefix_lens = torch.tensor([0], dtype=torch.int32)

    score = minimax_m3_index_score_torch(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_seq_len=256,
    )

    assert score[0, 0, 0].item() == 1
    assert torch.isneginf(score[0, 0, 1])
    assert score[0, 129, 0].item() == 1
    assert score[0, 129, 1].item() == 5


def test_index_score_triton_maps_two_sparse_blocks_per_exllama_page():
    if not torch.cuda.is_available() or not has_triton:
        return

    index_k_cache = torch.zeros((1, 256, 16), dtype=torch.float16, device="cuda")
    index_k_cache[0, :SPARSE_BLOCK_SIZE] = 1
    index_k_cache[0, SPARSE_BLOCK_SIZE:] = 5

    index_q = torch.ones((130, 1, 16), dtype=torch.float16, device="cuda")
    block_table = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, 130], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([130], dtype=torch.int32, device="cuda")
    prefix_lens = torch.tensor([0], dtype=torch.int32, device="cuda")

    score = minimax_m3_index_score_triton(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len=130,
        max_seq_len=256,
    )
    torch.cuda.synchronize()

    assert score[0, 0, 0].item() == 16
    assert score[0, 129, 0].item() == 16
    assert score[0, 129, 1].item() == 80


def test_index_score_parallel_blocks_matches_serial_triton():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(2)
    query_len = 384
    max_seq_len = 1024
    index_k_cache = torch.randn((4, 256, 16), dtype=torch.float16, device="cuda")
    index_q = torch.randn((query_len, 2, 16), dtype=torch.float16, device="cuda")
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([896], dtype=torch.int32, device="cuda")
    prefix_lens = torch.tensor([512], dtype=torch.int32, device="cuda")

    expected = minimax_m3_index_score_triton(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len=query_len,
        max_seq_len=max_seq_len,
    )
    actual = minimax_m3_index_score_triton_parallel_blocks(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len=query_len,
        max_seq_len=max_seq_len,
    )
    torch.cuda.synchronize()

    valid_blocks = (seq_lens.item() + SPARSE_BLOCK_SIZE - 1) // SPARSE_BLOCK_SIZE
    torch.testing.assert_close(
        actual[..., :valid_blocks].cpu(),
        expected[..., :valid_blocks].cpu(),
        atol=0,
        rtol=0,
    )

def test_index_topk_forces_init_and_local_blocks():
    score = torch.tensor([[[0.0, 10.0, 20.0, 30.0]]])
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    prefix_lens = torch.tensor([384], dtype=torch.int32)

    topk = minimax_m3_index_topk_torch(
        score,
        cu_seqlens_q,
        prefix_lens,
        max_query_len=1,
        topk=2,
        init_blocks=1,
        local_blocks=1,
    )

    assert topk.tolist() == [[[0, 3]]]


def test_index_prefill_triton_matches_torch_topk_on_random_scores():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(0)
    query_len = 192
    max_seq_len = 384
    index_k_cache = torch.randn((2, 256, 16), dtype=torch.float16, device="cuda")
    index_q = torch.randn((query_len, 2, 16), dtype=torch.float16, device="cuda")
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([query_len], dtype=torch.int32, device="cuda")
    prefix_lens = torch.tensor([0], dtype=torch.int32, device="cuda")

    expected_score = minimax_m3_index_score_torch(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_seq_len=max_seq_len,
    )
    expected = minimax_m3_index_topk_torch(
        expected_score,
        cu_seqlens_q,
        prefix_lens,
        max_query_len=query_len,
        topk=2,
        local_blocks=1,
    )
    actual = minimax_m3_index_prefill_triton(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len=query_len,
        max_seq_len=max_seq_len,
        topk=2,
        local_blocks=1,
    )
    torch.cuda.synchronize()

    assert torch.equal(actual.cpu(), expected.cpu())


def test_index_prefill_triton_parallel_blocks_matches_serial():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(3)
    query_len = 384
    max_seq_len = 1024
    index_k_cache = torch.randn((4, 256, 16), dtype=torch.float16, device="cuda")
    index_q = torch.randn((query_len, 2, 16), dtype=torch.float16, device="cuda")
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([896], dtype=torch.int32, device="cuda")
    prefix_lens = torch.tensor([512], dtype=torch.int32, device="cuda")

    expected = minimax_m3_index_prefill_triton(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len=query_len,
        max_seq_len=max_seq_len,
        topk=16,
        local_blocks=1,
        score_backend="serial",
    )
    actual = minimax_m3_index_prefill_triton(
        index_q,
        index_k_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len=query_len,
        max_seq_len=max_seq_len,
        topk=16,
        local_blocks=1,
        score_backend="parallel_blocks",
    )
    torch.cuda.synchronize()

    assert torch.equal(actual.cpu(), expected.cpu())

def test_index_decode_matches_single_token_prefill_selection():
    index_k_cache = torch.zeros((1, 256, 1), dtype=torch.float16)
    index_k_cache[0, :SPARSE_BLOCK_SIZE, 0] = 1
    index_k_cache[0, SPARSE_BLOCK_SIZE:, 0] = 5

    index_q = torch.ones((1, 1, 1), dtype=torch.float16)
    block_table = torch.tensor([[0]], dtype=torch.int32)
    seq_lens = torch.tensor([130], dtype=torch.int32)

    topk = minimax_m3_index_decode_torch(
        index_q,
        index_k_cache,
        block_table,
        seq_lens,
        max_seq_len=256,
        topk=2,
    )

    assert topk.tolist() == [[[1, 0]]]


def test_index_decode_triton_matches_torch_topk_on_random_scores():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(1)
    max_seq_len = 512
    index_k_cache = torch.randn((2, 256, 16), dtype=torch.float16, device="cuda")
    index_q = torch.randn((1, 2, 16), dtype=torch.float16, device="cuda")
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([385], dtype=torch.int32, device="cuda")

    expected = minimax_m3_index_decode_torch(
        index_q,
        index_k_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    actual = minimax_m3_index_decode_triton(
        index_q,
        index_k_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    torch.cuda.synchronize()

    assert torch.equal(actual.cpu(), expected.cpu())


def test_index_decode_fused_triton_matches_torch_topk_on_random_scores():
    if not torch.cuda.is_available() or not has_triton:
        return

    torch.manual_seed(1)
    max_seq_len = 512
    index_k_cache = torch.randn((2, 256, 16), dtype=torch.float16, device="cuda")
    index_q = torch.randn((1, 2, 16), dtype=torch.float16, device="cuda")
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([385], dtype=torch.int32, device="cuda")

    from exllamav3.modules.minimax_m3_indexer_triton import minimax_m3_index_decode_fused_triton
    expected = minimax_m3_index_decode_torch(
        index_q,
        index_k_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    actual = minimax_m3_index_decode_fused_triton(
        index_q,
        index_k_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=3,
        init_blocks=1,
        local_blocks=1,
    )
    torch.cuda.synchronize()

    assert torch.equal(actual.cpu(), expected.cpu())


def test_index_decode_fused_triton_at_odd_lengths():
    """Fused kernel at odd/non-aligned lengths: 1024, 1025, 2049, 8193."""
    if not torch.cuda.is_available() or not has_triton:
        return

    from exllamav3.modules.minimax_m3_indexer_triton import minimax_m3_index_decode_fused_triton
    for seed, seq_len in [(2, 1024), (3, 1025), (4, 2049), (5, 8193)]:
        torch.manual_seed(seed)
        num_pages = (seq_len + 255) // 256
        index_k_cache = torch.randn((num_pages, 256, 16), dtype=torch.float16, device="cuda")
        index_q = torch.randn((1, 2, 16), dtype=torch.float16, device="cuda")
        block_table = torch.arange(num_pages, dtype=torch.int32, device="cuda").unsqueeze(0)
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")

        expected = minimax_m3_index_decode_torch(
            index_q,
            index_k_cache,
            block_table,
            seq_lens,
            max_seq_len=seq_len + 256,
            topk=16,
            local_blocks=1,
        )
        actual = minimax_m3_index_decode_fused_triton(
            index_q,
            index_k_cache,
            block_table,
            seq_lens,
            max_seq_len=seq_len + 256,
            topk=16,
            local_blocks=1,
        )
        torch.cuda.synchronize()
        assert torch.equal(actual.cpu(), expected.cpu()), f"mismatch at seq_len={seq_len}"

def test_update_index_k_cache_uses_exllama_pages():
    index_k_cache = torch.zeros((3, 256, 2), dtype=torch.float16)
    index_k = torch.arange(40, dtype=torch.float16).view(1, 20, 2)
    block_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    cache_seqlens = torch.tensor([250], dtype=torch.int32)

    minimax_m3_update_index_k_cache_torch(
        index_k_cache,
        index_k,
        block_table,
        cache_seqlens,
    )

    assert torch.equal(index_k_cache[2, 250:256], index_k[0, :6])
    assert torch.equal(index_k_cache[0, :14], index_k[0, 6:])
