from types import SimpleNamespace

import torch

from exllamav3.modules import block_sparse_mlp as bsm


def test_moe_profiler_classifies_small_verify_batches():
    assert bsm._glm_moe_profile_phase(1) == "decode"
    assert bsm._glm_moe_profile_phase(4) == "small_batch"
    assert bsm._glm_moe_profile_phase(5) == "prefill"


def test_moe_profiler_records_within_forward_route_reuse(monkeypatch):
    monkeypatch.setenv("GLM_MOE_PROFILE", "1")
    monkeypatch.setenv("GLM_MOE_PROFILE_PHASES", "small_batch")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    bsm._MOE_PROFILE_ACC = None
    bsm._MOE_PROFILE_REGISTERED = False

    module = SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        key="model.layers.3.mlp",
    )
    selected = torch.tensor(
        [[0, 1], [0, 2], [3, 4], [3, 5]],
        dtype=torch.long,
    )
    weights = torch.full((4, 2), 0.5, dtype=torch.half)
    bsm.glm_moe_profile_record(module, selected, weights, bsz=4)

    row = bsm._MOE_PROFILE_ACC["layers"]["3"]["phases"]["small_batch"]
    assert row["forward_calls"] == 1
    assert row["total_routed_calls"] == 8
    assert row["unique_routed_calls"] == 6
    assert row["duplicate_routed_calls"] == 2
    assert row["reused_expert_groups"] == 2
    assert row["max_expert_multiplicity"] == 2
