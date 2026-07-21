import torch

import exllamav3.modules.gated_rmsnorm as gated_rmsnorm_module
from exllamav3.modules.gated_rmsnorm import GatedRMSNorm


class _Consumer:
    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def recv(self, tensor_id, cuda=False):
        assert tensor_id == "weight-id"
        assert cuda
        return self.weight


class _FakeBC:
    def __init__(self, weight, rms_norm_eps, constant_bias, groups, gate_first):
        self.weight = weight
        self.rms_norm_eps = rms_norm_eps
        self.constant_bias = constant_bias
        self.groups = groups
        self.gate_first = gate_first


def _exported():
    return {
        "kwargs": {
            "key": "norm",
            "rms_norm_eps": 1e-6,
            "out_dtype": torch.float16,
            "constant_bias": 1.0,
        },
        "weight": "weight-id",
    }


def test_tp_import_builds_bc_from_imported_weight(monkeypatch):
    weight = torch.arange(8, dtype=torch.float32)
    monkeypatch.setattr(gated_rmsnorm_module.ext, "BC_GatedRMSNorm", _FakeBC)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    module = GatedRMSNorm.tp_import(
        {"consumer": _Consumer(weight), "device": torch.device("cpu")},
        _exported(),
        {},
    )

    assert isinstance(module.bc, _FakeBC)
    assert module.bc.weight is module.weight
    assert module.bc.rms_norm_eps == 1e-6
    assert module.bc.constant_bias == 1.0


def test_tp_import_split_builds_bc_from_final_contiguous_slice(monkeypatch):
    weight = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    monkeypatch.setattr(gated_rmsnorm_module.ext, "BC_GatedRMSNorm", _FakeBC)

    module = GatedRMSNorm.tp_import_split(
        {"consumer": _Consumer(weight), "device": torch.device("cpu")},
        _exported(),
        {},
        (1, 4),
    )

    assert isinstance(module.bc, _FakeBC)
    assert module.bc.weight is module.weight
    assert module.weight.is_contiguous()
    torch.testing.assert_close(module.weight, weight[1:4])
