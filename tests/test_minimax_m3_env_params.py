import pytest

from exllamav3.generator.minimax_m3_env import (
    MINIMAX_M3_SPARSE_ATTENTION_ENV,
    apply_minimax_m3_env_params,
)


def test_minimax_m3_env_unset_leaves_params(monkeypatch):
    monkeypatch.delenv(MINIMAX_M3_SPARSE_ATTENTION_ENV, raising=False)
    params = {"attn_mode": "flash_attn"}

    assert apply_minimax_m3_env_params(params) is params
    assert params == {"attn_mode": "flash_attn"}


def test_minimax_m3_env_hybrid_qtile_sets_sparse_mode(monkeypatch):
    monkeypatch.setenv(MINIMAX_M3_SPARSE_ATTENTION_ENV, "hybrid_qtile")
    params = {"attn_mode": "flash_attn"}

    apply_minimax_m3_env_params(params)

    assert params["minimax_m3_sparse_attention"] == "hybrid_qtile"
    assert "minimax_m3_dense_attn" not in params


def test_minimax_m3_env_alias_is_normalized(monkeypatch):
    monkeypatch.setenv(MINIMAX_M3_SPARSE_ATTENTION_ENV, "qtile")
    params = {}

    apply_minimax_m3_env_params(params)

    assert params["minimax_m3_sparse_attention"] == "hybrid_qtile"


def test_minimax_m3_env_dense_forces_dense_attn(monkeypatch):
    monkeypatch.setenv(MINIMAX_M3_SPARSE_ATTENTION_ENV, "dense")
    params = {"minimax_m3_sparse_attention": "hybrid"}

    apply_minimax_m3_env_params(params)

    assert params["minimax_m3_dense_attn"] is True
    assert "minimax_m3_sparse_attention" not in params


def test_minimax_m3_env_index_runs_indexer_without_sparse_attn(monkeypatch):
    monkeypatch.setenv(MINIMAX_M3_SPARSE_ATTENTION_ENV, "index")
    params = {}

    apply_minimax_m3_env_params(params)

    assert params["minimax_m3_dense_attn"] is True
    assert params["minimax_m3_run_indexer"] is True


def test_minimax_m3_env_invalid_mode_raises(monkeypatch):
    monkeypatch.setenv(MINIMAX_M3_SPARSE_ATTENTION_ENV, "bad_mode")

    with pytest.raises(ValueError, match=MINIMAX_M3_SPARSE_ATTENTION_ENV):
        apply_minimax_m3_env_params({})
