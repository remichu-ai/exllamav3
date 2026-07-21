import pytest

from exllamav3.modules import block_sparse_mlp


def test_mtp_verify_moe_temp_rows_defaults_to_128(monkeypatch):
    monkeypatch.delenv("GLM_MTP_VERIFY_MOE_TEMP_ROWS", raising=False)
    assert block_sparse_mlp._mtp_verify_moe_temp_rows() == 128


def test_mtp_verify_moe_temp_rows_allows_32_row_rollback(monkeypatch):
    monkeypatch.setenv("GLM_MTP_VERIFY_MOE_TEMP_ROWS", "32")
    assert block_sparse_mlp._mtp_verify_moe_temp_rows() == 32


def test_mtp_verify_moe_temp_rows_rejects_other_sizes(monkeypatch):
    monkeypatch.setenv("GLM_MTP_VERIFY_MOE_TEMP_ROWS", "64")
    with pytest.raises(ValueError, match="must be 32 or 128"):
        block_sparse_mlp._mtp_verify_moe_temp_rows()
