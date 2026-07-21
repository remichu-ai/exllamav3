import os
import sys
import types

import pytest
import torch

import GLM.bench_tp2_verifier_scaling as verifier_bench
from GLM.bench_tp2_verifier_scaling import (
    logit_metrics,
    maybe_enable_tp_trace,
    prefill_context,
    require_finite,
)
from exllamav3.model.model_segmented import compile_segments, parse_segment_topology
from exllamav3.model.model_tp_backend import TPBackendB12XOneshot, TPBackendNCCL
from exllamav3.modules.block_sparse_mlp import (
    BlockSparseMLP,
    RoutingCFG,
    bsm_phase_record_expert_hits,
    bsm_phase_reset,
    bsm_phase_summary,
)
from exllamav3.modules.transformer import TransformerBlock


@pytest.mark.parametrize("width", [1, 3, 4, 8])
def test_reduced_tp_logit_metrics_for_verifier_widths(width):
    reference = torch.randn(1, width, 64, generator=torch.Generator().manual_seed(width))
    metrics = logit_metrics(reference.clone(), reference, topk=16)
    assert metrics["max_abs"] == 0.0
    assert metrics["topk_overlap_min"] == 1.0
    assert metrics["argmax_matches"] == width


def test_medium26_placements_compile_to_exact_ranges():
    modules = [types.SimpleNamespace(
        layer_idx=None,
        key="embed",
        caps={},
        all_cache_modules=lambda: [],
    )]
    for layer in range(26):
        modules.append(types.SimpleNamespace(
            layer_idx=layer,
            key=f"layer.{layer}",
            caps={},
            all_cache_modules=lambda: [object()],
        ))
    modules.extend([
        types.SimpleNamespace(layer_idx=None, key="norm", caps={}, all_cache_modules=lambda: []),
        types.SimpleNamespace(
            layer_idx=None,
            key="lm_head",
            caps={"logits_output": True},
            all_cache_modules=lambda: [],
        ),
    ])
    model = types.SimpleNamespace(
        modules=modules,
        fwd_modules=[(module, 0, index) for index, module in enumerate(modules)],
        first_block_idx=1,
        last_kv_module_idx=26,
        config=types.SimpleNamespace(num_hidden_layers=26, hidden_size=6144),
    )
    for path, kind, devices in (
        ("GLM/glm5_2_placement_medium26_ls1.yaml", "ls", [0]),
        ("GLM/glm5_2_placement_medium26_ep_island.yaml", "ep", [0, 1]),
        ("GLM/glm5_2_placement_medium26_ep_island_v3.yaml", "ep", [0, 1]),
        ("GLM/glm5_2_placement_medium26_tp2.yaml", "tp", [0, 1]),
        ("GLM/glm5_2_placement_medium26_tp2_native.yaml", "tp", [0, 1]),
        ("GLM/glm5_2_placement_medium26_tp2_b12x_oneshot.yaml", "tp", [0, 1]),
        ("GLM/glm5_2_placement_medium26_tp2_moe_ep.yaml", "tp", [0, 1]),
    ):
        segments = compile_segments(model, parse_segment_topology(path))
        assert len(segments) == 1
        assert segments[0].kind == kind
        assert segments[0].devices == devices
        assert segments[0].layer_range == (0, 26)
        assert segments[0].owns_epilog


@pytest.mark.parametrize("width", [3, 4])
def test_tp_component_profiler_can_cover_verifier_widths(monkeypatch, width):
    block = object.__new__(TransformerBlock)
    block.layer_idx = 0
    x = torch.zeros(1, width, 8)
    monkeypatch.delenv("EXL_TP_MODULE_PROFILE_ALL_SEQLENS", raising=False)
    assert not block.should_profile_minimax_m3_decode(
        {"minimax_m3_decode_profile": True}, x
    )
    monkeypatch.setenv("EXL_TP_MODULE_PROFILE_ALL_SEQLENS", "1")
    assert block.should_profile_minimax_m3_decode(
        {"minimax_m3_decode_profile": True}, x
    )


def test_require_finite_reports_counts_and_unloads(capsys):
    model = types.SimpleNamespace(unloaded=False)
    model.unload = lambda: setattr(model, "unloaded", True)
    logits = torch.tensor([0.0, float("nan"), float("inf"), -float("inf")])
    with pytest.raises(RuntimeError, match="diagnostic"):
        require_finite(model, logits, "diagnostic")
    assert model.unloaded
    output = capsys.readouterr().out
    assert "nan=1" in output
    assert "+inf=1" in output
    assert "-inf=1" in output


def test_tp_trace_is_position_scoped():
    before = maybe_enable_tp_trace({}, 32771, 32772)
    traced = maybe_enable_tp_trace({}, 32772, 32772)
    disabled = maybe_enable_tp_trace({}, 32772, None)
    assert "debug_tp_trace" not in before
    assert traced["debug_tp_trace"] is True
    assert traced["debug_tp_trace_position"] == 32772
    assert "debug_tp_trace" not in disabled


def test_tp_bsz1_routing_receive_buffers_keep_stable_pointers():
    block = object.__new__(BlockSparseMLP)
    block.num_experts_per_tok = 8
    block.device = torch.device("cpu")
    selected = torch.empty((1, 8), dtype=torch.long)
    weights = torch.empty((1, 8), dtype=torch.half)
    block.routing_cfg = RoutingCFG(
        gate_tensor=torch.empty(0),
        num_experts=256,
        num_experts_per_tok=8,
        router_logits_bsz1=torch.empty((1, 256), dtype=torch.half),
        routing_weights_bsz1=weights,
        selected_experts_bsz1=selected,
        e_score_correction_bias=None,
        routed_scaling_factor=None,
        n_group=None,
        topk_group=None,
        per_expert_scale=None,
    )

    selected_a, weights_a = block._routing_receive_buffers(1)
    selected_b, weights_b = block._routing_receive_buffers(1)

    assert selected_a.data_ptr() == selected_b.data_ptr() == selected.data_ptr()
    assert weights_a.data_ptr() == weights_b.data_ptr() == weights.data_ptr()


def test_tp_small_routing_receive_buffers_share_one_persistent_payload(monkeypatch):
    block = object.__new__(BlockSparseMLP)
    block.num_experts_per_tok = 8
    block.router_type = "dots"
    block.device = torch.device("cpu")
    selected_bytes = 4 * 8 * torch.tensor([], dtype=torch.long).element_size()
    payload = torch.empty(selected_bytes + 4 * 8 * 2, dtype=torch.uint8)
    selected = payload[:selected_bytes].view(torch.long).view(4, 8)
    weights = payload[selected_bytes:].view(torch.half).view(4, 8)
    block.routing_cfg = types.SimpleNamespace(
        selected_experts_small=selected,
        routing_weights_small=weights,
    )
    monkeypatch.setenv("EXL_BSM_PACKED_ROUTING_BCAST", "1")

    selected_a, weights_a = block._routing_receive_buffers(3)
    selected_b, weights_b = block._routing_receive_buffers(3)

    assert selected_a.data_ptr() == selected_b.data_ptr() == payload.data_ptr()
    assert weights_a.data_ptr() == weights_b.data_ptr()
    assert selected_a.untyped_storage().data_ptr() == weights_a.untyped_storage().data_ptr()


def test_skipped_width_advance_preserves_reference_position(monkeypatch):
    positions = []

    class FakeModel:
        def forward(self, feed, params):
            positions.append(int(params["cache_seqlens"][0]))
            return torch.nn.functional.one_hot(
                feed.remainder(16), num_classes=16
            ).float()

    monkeypatch.setattr(verifier_bench, "sync_all", lambda: None)
    ids = torch.arange(128).view(1, -1)
    end, seed = verifier_bench.advance_skipped_width(
        FakeModel(), ids, object(), torch.zeros((1, 1), dtype=torch.int32),
        position=10, width=3, calls=4,
    )

    assert positions == [10, 13, 16, 19]
    assert end == 22
    assert seed.item() == 5


def test_prefill_context_builds_ordered_pipeline_chunks():
    class FakeModel:
        def __init__(self):
            self.pipeline = None

        def prefill_pipeline(self, chunks, params_list):
            self.pipeline = (chunks, params_list)

    model = FakeModel()
    ids = torch.arange(10).view(1, -1)
    prefill_context(
        model,
        ids,
        object(),
        torch.arange(1, dtype=torch.int32).view(1, -1),
        context=10,
        max_chunk=4,
        pipeline=True,
    )

    chunks, params_list = model.pipeline
    assert [chunk.shape[1] for chunk in chunks] == [4, 4, 2]
    assert [int(params["cache_seqlens"][0]) for params in params_list] == [0, 4, 8]


def test_local_bsm_profile_reports_host_phase(capsys):
    verifier_bench.print_local_bsm_profile({
        0: {
            "ep_island_host_total": {
                "count": 23,
                "sum_ms": 2.3,
                "avg_ms": 0.1,
                "max_ms": 0.12,
            },
            "expert_freq": {"total_selections": 32},
        }
    })

    output = capsys.readouterr().out
    assert "ep_island_host_total" in output
    assert "calls=23" in output
    assert "expert_freq" not in output


def test_bsm_host_profile_can_skip_synchronizing_expert_hits(monkeypatch):
    monkeypatch.setenv("EXL_BSM_PHASE_PROFILE", "1")
    monkeypatch.setenv("EXL_BSM_PHASE_PROFILE_EXPERT_HITS", "0")
    bsm_phase_reset()

    bsm_phase_record_expert_hits(0, torch.tensor([[1, 2, 3]]), 0, 2)

    assert bsm_phase_summary() == {}


def test_peer_duplicate_island_bypasses_s1_and_prefill():
    block = object.__new__(BlockSparseMLP)
    block.ep_peer = object()
    block.ep_peer_duplicate = True
    block.ep_verifier_only = False
    block.num_experts_per_tok = 8

    assert not block._should_use_ep_island(1, {})
    assert block._should_use_ep_island(2, {})
    assert block._should_use_ep_island(16, {})
    assert not block._should_use_ep_island(17, {})
    assert not block._should_use_ep_island(4, {"_ep_island_local_only": True})


def test_reused_duplicate_peer_is_verifier_only():
    block = object.__new__(BlockSparseMLP)
    block.ep_peer = object()
    block.ep_peers = []
    block.ep_peer_duplicate = True
    block.ep_verifier_only = True
    block.num_experts_per_tok = 8

    assert not block._should_use_ep_island(4, {})
    assert not block._should_use_ep_island(4, {"glm_forward_mode": "prefill"})
    assert block._should_use_ep_island(4, {"glm_forward_mode": "target_verify"})
    assert block._should_use_ep_island(4, {"glm_target_verify": True})


def test_grouped_moe_ab_replays_same_position_and_restores_policy(monkeypatch):
    blocks = []
    for threshold in (4, 17):
        block = object.__new__(BlockSparseMLP)
        block.f_threshold = threshold
        blocks.append(block)
    original_thresholds = [block.f_threshold for block in blocks]
    monkeypatch.setenv("GLM_MTP_VERIFY_MOE_BATCH", "saved")
    calls = []

    def fake_run_clean_width(
        model_arg,
        ids,
        cache,
        page_blocks,
        position,
        width,
        n_warm,
        n_meas,
    ):
        grouped = (
            os.environ["GLM_MTP_VERIFY_MOE_BATCH"] == "1"
            and all(block.f_threshold == width + 1 for block in blocks)
        )
        calls.append((grouped, position, width))
        latency = 6.0 if grouped else 10.0
        logits = torch.arange(64, dtype=torch.float).view(1, 1, 64)
        return {"synchronized_mean_ms": latency}, position + width * (n_warm + n_meas), logits

    monkeypatch.setattr(verifier_bench, "run_clean_width", fake_run_clean_width)
    result, end = verifier_bench.run_grouped_moe_ab(
        blocks,
        torch.empty(0),
        object(),
        torch.empty(0),
        position=100,
        width=8,
        n_warm=2,
        n_meas=8,
    )

    assert calls == [(False, 100, 8), (True, 100, 8), (True, 100, 8)]
    assert end == 180
    assert [block.f_threshold for block in blocks] == original_thresholds
    assert os.environ["GLM_MTP_VERIFY_MOE_BATCH"] == "saved"
    assert result["speedup"] == pytest.approx(10.0 / 6.0)
    assert result["repeatability"]["max_abs"] == 0.0
    assert result["pass"] is True


def test_split_expert_island_keeps_legacy_all_width_policy():
    block = object.__new__(BlockSparseMLP)
    block.ep_peer = object()
    block.ep_peer_duplicate = False
    block.num_experts_per_tok = 8

    assert block._should_use_ep_island(1, {})
    assert block._should_use_ep_island(2048, {})


def test_b12x_pool_capacity_is_also_the_runtime_size_limit(monkeypatch):
    captured = {}

    class FakePool:
        def __init__(self):
            self.mixed_calls = 0

        @classmethod
        def from_process_group(cls, **kwargs):
            captured.update(kwargs)
            return cls()

        def for_stream(self):
            return None

        def all_reduce_f32_bf16(self, inp, *, out):
            self.mixed_calls += 1
            out.copy_(inp.to(torch.bfloat16).to(torch.float32))
            return out

    fake_module = types.ModuleType("b12x.distributed.pcie_oneshot")
    fake_module.PCIeOneshotAllReducePool = FakePool
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.distributed", types.ModuleType("b12x.distributed"))
    monkeypatch.setitem(sys.modules, "b12x.distributed.pcie_oneshot", fake_module)
    monkeypatch.setenv("EXL_TP_B12X_ONESHOT_MAX_INPUT_BYTES", "65536")

    def fake_nccl_init(self, device, active_devices, *args, **kwargs):
        self.device = device
        self.active_devices = active_devices

    monkeypatch.setattr(TPBackendNCCL, "__init__", fake_nccl_init)
    backend = TPBackendB12XOneshot(
        device=0,
        active_devices=[0, 1],
        output_device=0,
        init_method="unused",
        master=True,
        uuid="unused",
    )

    assert captured["max_input_bytes"] == 65536
    assert captured["max_size"] == 65536
    monkeypatch.setenv("EXL_TP_B12X_F32_BF16_FUSED", "1")
    monkeypatch.setenv("EXL_TP_B12X_F32_BF16_FUSED_MIN_ROWS", "1")
    tensor = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    expected = tensor.to(torch.bfloat16).to(torch.float32)
    backend._all_reduce_b12x(tensor)
    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert backend._b12x_pool.mixed_calls == 1

    monkeypatch.setenv("EXL_TP_B12X_F32_BF16_FUSED_MIN_ROWS", "2")
    assert not backend._b12x_fused_wire_enabled(torch.empty(1, 1, 6144))
    assert backend._b12x_fused_wire_enabled(torch.empty(1, 4, 6144))
