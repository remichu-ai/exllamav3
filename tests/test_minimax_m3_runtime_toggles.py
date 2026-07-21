import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attn import Attention


def make_attention_with_indexer():
    attn = object.__new__(Attention)
    attn.index_q_proj = object()
    attn.index_k_proj = object()
    attn.index_q_norm = object()
    attn.index_k_norm = object()
    attn.minimax_m3_sparse_block_size = 128
    attn.minimax_m3_sparse_topk_blocks = 16
    return attn


def test_sparse_attention_mode_accepts_clean_runtime_toggle():
    attn = make_attention_with_indexer()

    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "triton"}) == "triton"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "ref"}) == "ref"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "dense"}) is None
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_force_triton": True}) == "triton"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention_triton": True}) == "triton"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention_ref": True}) == "ref"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "hybrid"}) == "hybrid"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "prefill"}) == "hybrid"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "hybrid_sparse_decode"}) == "hybrid_sparse_decode"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "sparse_decode"}) == "hybrid_sparse_decode"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "hybrid_exact"}) == "hybrid_exact"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "hybrid_kv_outer"}) == "hybrid_kv_outer"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "kv_outer"}) == "hybrid_kv_outer"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "hybrid_qtile"}) == "hybrid_qtile"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "qtile"}) == "hybrid_qtile"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "prefill_qtile"}) == "hybrid_qtile"
    assert attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": "kv_outer"}) == "hybrid_kv_outer"


@pytest.mark.parametrize("mode", ["bad", "flash", "sparse", "decode"])
def test_sparse_attention_mode_rejects_unknown_mode(mode):
    attn = make_attention_with_indexer()

    with pytest.raises(ValueError):
        attn.minimax_m3_sparse_attention_mode({"minimax_m3_sparse_attention": mode})


def test_index_k_cache_is_allocated_as_fp32():
    attn = make_attention_with_indexer()
    attn.device = torch.device("cpu")
    attn.minimax_m3_index_k_caches = {}

    cache = type("FakeCache", (), {"max_num_tokens": PAGE_SIZE * 2})()

    index_cache = attn.get_minimax_m3_index_k_cache(
        cache, index_dim=128, dtype=torch.float32
    )

    assert index_cache.dtype == torch.float32
    assert index_cache.shape == (2, PAGE_SIZE, 128)


def test_dense_runtime_toggle_wins_over_sparse_attention_mode():
    attn = make_attention_with_indexer()
    params = {
        "minimax_m3_dense_attn": True,
        "minimax_m3_sparse_attention": "triton",
    }

    assert not attn.should_run_minimax_m3_indexer(params)
    assert not attn.should_run_minimax_m3_sparse_attention_triton(params)
    assert not attn.should_run_minimax_m3_sparse_attention_ref(params)


@pytest.mark.parametrize("mode", ["hybrid", "hybrid_qtile", "hybrid_kv_outer"])
def test_hybrid_runtime_mode_uses_sparse_prefill_and_dense_decode(mode):
    attn = make_attention_with_indexer()
    params = {"minimax_m3_sparse_attention": mode}

    assert attn.should_run_minimax_m3_indexer(params, seqlen=128)
    assert attn.should_run_minimax_m3_sparse_attention_triton(params, seqlen=128)
    assert not attn.should_run_minimax_m3_indexer(params, seqlen=1)
    assert not attn.should_run_minimax_m3_sparse_attention_triton(params, seqlen=1)


def test_hybrid_sparse_decode_uses_sparse_prefill_and_sparse_decode():
    attn = make_attention_with_indexer()
    params = {"minimax_m3_sparse_attention": "hybrid_sparse_decode"}

    # prefill: sparse gather (like hybrid)
    assert attn.should_run_minimax_m3_indexer(params, seqlen=128)
    assert attn.should_run_minimax_m3_sparse_attention_triton(params, seqlen=128)
    # decode: also sparse — per-step indexer + sparse gather (NOT dense)
    assert attn.should_run_minimax_m3_indexer(params, seqlen=1)
    assert attn.should_run_minimax_m3_sparse_attention_triton(params, seqlen=1)


def test_hybrid_sparse_decode_alias_routes_to_same_mode():
    attn = make_attention_with_indexer()
    params = {"minimax_m3_sparse_attention": "sparse_decode"}

    assert attn.minimax_m3_sparse_attention_mode(params) == "hybrid_sparse_decode"
    assert attn.should_run_minimax_m3_indexer(params, seqlen=1)
    assert attn.should_run_minimax_m3_sparse_attention_triton(params, seqlen=1)


def test_dense_runtime_toggle_wins_over_hybrid_sparse_decode():
    attn = make_attention_with_indexer()
    params = {
        "minimax_m3_dense_attn": True,
        "minimax_m3_sparse_attention": "hybrid_sparse_decode",
    }

    assert not attn.should_run_minimax_m3_indexer(params, seqlen=1)
    assert not attn.should_run_minimax_m3_sparse_attention_triton(params, seqlen=1)


def test_hybrid_exact_uses_sparse_only_when_topk_covers_all_visible_blocks():
    attn = make_attention_with_indexer()
    params = {"minimax_m3_sparse_attention": "hybrid_exact"}

    assert attn.should_run_minimax_m3_sparse_attention_triton(
        params,
        seqlen=1027,
        cache_seqlens=torch.tensor([0], dtype=torch.int32),
    )
    assert not attn.should_run_minimax_m3_sparse_attention_triton(
        params,
        seqlen=2049,
        cache_seqlens=torch.tensor([0], dtype=torch.int32),
    )
    assert not attn.should_run_minimax_m3_sparse_attention_triton(
        params,
        seqlen=1,
        cache_seqlens=torch.tensor([2049], dtype=torch.int32),
    )


def test_debug_flags_can_run_indexer_without_sparse_attention():
    attn = make_attention_with_indexer()

    assert attn.should_run_minimax_m3_indexer({"minimax_m3_sparse_debug": True})
    assert attn.should_run_minimax_m3_indexer({"minimax_m3_validate_topk": True})
    assert attn.should_run_minimax_m3_indexer({"minimax_m3_run_indexer": True})


def test_hybrid_decode_respects_explicit_indexer_debug_flags():
    attn = make_attention_with_indexer()

    assert attn.should_run_minimax_m3_indexer({"minimax_m3_sparse_attention": "hybrid", "minimax_m3_validate_topk": True}, seqlen=1)
