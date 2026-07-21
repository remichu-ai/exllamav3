import pytest
import torch

import exllamav3.modules.quant.exl3 as exl3_module
from exllamav3.model.config import NullConfig
from exllamav3.modules.attn import Attention
from exllamav3.modules.linear import Linear
from exllamav3.modules.module import Module
from exllamav3.modules.quant.exl3 import LinearEXL3


class _ConcreteModule(Module):
    def forward(self, x, params, out_dtype=torch.float16):
        return x

    def optimizer_targets(self):
        return []


class _FalseyConfig:
    def __bool__(self):
        return False


class _Inner:
    quant_type = "test"
    in_features = 64
    out_features = 96


class _InnerFactory:
    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        return _Inner()

    @staticmethod
    def tp_import_split_3(local_context, exported, plan, split_0, split_1, split_2):
        return _Inner()


def _linear_export():
    return {
        "kwargs": {
            "key": "linear",
            "in_features": 256,
            "out_features": 384,
            "full_in_features": 256,
            "full_out_features": 384,
        },
        "inner": {"cls": _InnerFactory},
    }


def test_module_only_replaces_none_config():
    falsey = _FalseyConfig()

    assert _ConcreteModule(falsey, "module", None).config is falsey
    assert isinstance(_ConcreteModule(None, "module", None).config, NullConfig)


def test_linear_tp_import_adopts_all_local_dimensions():
    for import_fn, splits in (
        (Linear.tp_import_split, ((True, 0, 96),)),
        (Linear.tp_import_split_3, ((True, 0, 32), (True, 32, 64), (True, 64, 96))),
    ):
        module = import_fn(
            {"device": torch.device("cpu")},
            _linear_export(),
            {},
            *splits,
        )

        assert module.in_features == module.in_features_unpadded == 64
        assert module.out_features == module.out_features_unpadded == 96
        assert module.full_in_features == 256
        assert module.full_out_features == 384
        assert module.is_sliced


def test_linear_tp_import_preserves_unsplit_unpadded_dimensions():
    module = object.__new__(Linear)
    module.key = "padded"
    module.inner = type("Inner", (), {"in_features": 128, "out_features": 256})()
    module.full_in_features = 128
    module.full_out_features = 256

    module._adopt_inner_dims({
        "kwargs": {"in_features": 128, "out_features": 256},
        "unpadded": (120, 250),
    })

    assert module.in_features == 128
    assert module.out_features == 256
    assert module.in_features_unpadded == 120
    assert module.out_features_unpadded == 250
    assert not module.is_sliced


def test_linear_tp_import_rejects_splitting_a_padded_dimension():
    module = object.__new__(Linear)
    module.key = "padded"
    module.inner = type("Inner", (), {"in_features": 64, "out_features": 256})()
    module.full_in_features = 128
    module.full_out_features = 256

    with pytest.raises(AssertionError, match="cannot split the padded input dim"):
        module._adopt_inner_dims({
            "kwargs": {"in_features": 128, "out_features": 256},
            "unpadded": (120, 250),
        })


def test_linear_exl3_none_config_gets_null_config(monkeypatch):
    monkeypatch.setattr(exl3_module.ext, "BC_LinearEXL3", lambda *args: object())
    monkeypatch.setattr(exl3_module.g_tensor_cache, "get", lambda *args: torch.empty(0))

    module = LinearEXL3(
        config=None,
        in_features=16,
        out_features=16,
        suh=torch.ones(16, dtype=torch.float16),
        svh=torch.ones(16, dtype=torch.float16),
        trellis=torch.zeros((1, 1, 16), dtype=torch.int16),
    )

    assert isinstance(module.config, NullConfig)


def test_attention_resolves_split_cache_before_decode_routing():
    events = []

    class _CacheLookup:
        def __getitem__(self, cache_id):
            events.append(("lookup", cache_id))
            return "local-cache"

    attention = object.__new__(Attention)
    attention.device = torch.device("cpu")
    attention.has_split_cache = True
    attention.tp_cache_lookup = _CacheLookup()
    attention.should_run_minimax_m3_indexer = lambda params, seqlen: events.append(("route", seqlen)) or False
    attention.should_run_minimax_m3_sparse_attention_triton = lambda params, seqlen, cache_seqlens: False
    attention.should_run_minimax_m3_sparse_attention_ref = lambda params: False
    attention.should_profile_minimax_m3_decode = lambda params, seqlen: False
    attention.fused_qkv_decode_flash_attn = lambda x, bsz, seqlen, params: "fused"

    result = attention.decode_flash_attn(
        torch.empty((1, 1, 1)),
        1,
        1,
        {
            "cache": "opaque-cache-id",
            "block_table": torch.empty((1, 0), dtype=torch.int32),
            "cache_seqlens": torch.zeros(1, dtype=torch.int32),
        },
    )

    assert result == "fused"
    assert events[0] == ("lookup", "opaque-cache-id")
    assert events[1] == ("route", 1)
