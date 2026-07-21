from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from GLM.profile_inter_request_pipeline_decode import (
    calculate_gate,
    parse_pyspy_gil_samples,
    parse_pyspy_summary,
    summarize_stage_records,
    token_stats,
    validate_segment_layout,
)


def test_calculate_gate_passes_reviewed_thresholds():
    result = calculate_gate(
        batch_size=4,
        stage_sum_ms=40.0,
        bottleneck_ms=10.0,
        serial_host_ms=2.0,
        gil_host_ms=8.0,
        matched_b4_tok_s=25.0,
        accounting_fraction=0.95,
    )

    assert math.isclose(result["wave_ms"], 72.0)
    assert math.isclose(result["projected_finite_b4_tok_s"], 1000 / 18)
    assert result["pass"] is True


def test_calculate_gate_rejects_host_ceiling():
    result = calculate_gate(
        batch_size=4,
        stage_sum_ms=40.0,
        bottleneck_ms=10.0,
        serial_host_ms=2.0,
        gil_host_ms=20.0,
        matched_b4_tok_s=25.0,
        accounting_fraction=0.95,
    )

    assert result["host_ceiling_tok_s"] == 50.0
    assert result["host_ceiling_at_least_1p3x_projection"] is False
    assert result["pass"] is False


def test_calculate_gate_rejects_unexplained_stage_wall():
    result = calculate_gate(
        batch_size=4,
        stage_sum_ms=40.0,
        bottleneck_ms=10.0,
        serial_host_ms=2.0,
        gil_host_ms=8.0,
        matched_b4_tok_s=25.0,
        accounting_fraction=0.89,
    )

    assert result["stage_accounting_at_least_90pct"] is False
    assert result["pass"] is False


def test_token_stats_detects_repetition_and_is_stable():
    first = token_stats([1, 2, 2, 2, 3])
    second = token_stats([1, 2, 2, 2, 3])

    assert first == second
    assert first["tokens"] == 5
    assert first["unique"] == 3
    assert first["max_run"] == 3


def test_stage_summary_combines_front_and_epilog_on_cuda_zero():
    operations = []
    for device in range(8):
        if device:
            operations.append({
                "label": f"transfer{device - 1}_to_{device}",
                "device": device,
                "kind": "transfer",
                "wall_ms": 1.0,
                "gpu_ms": 0.8,
                "thread_cpu_ms": 0.1,
            })
        operations.append({
            "label": f"stage{device}:device{device}",
            "device": device,
            "kind": "stage",
            "wall_ms": 10.0 if device == 0 else 4.0,
            "gpu_ms": 9.0 if device == 0 else 3.5,
            "thread_cpu_ms": 0.5,
        })
    operations.append({
        "label": "epilog:stage0:device0",
        "device": 0,
        "kind": "epilog_with_return",
        "wall_ms": 3.0,
        "gpu_ms": 2.5,
        "thread_cpu_ms": 0.2,
    })
    result = summarize_stage_records(
        [{"full_wall_ms": 48.0, "operations": operations}],
        gil_host_ms=15.0,
    )

    assert result["physical_resources_ms"]["cuda:0"] == 13.0
    assert result["bottleneck_name"] == "host"
    assert result["bottleneck_ms"] == 15.0
    assert result["stage_sum_ms"] == 48.0
    assert result["accounting_fraction"] == 1.0


def test_layout_check_ignores_expected_cpu_embedding_only():
    class Embedding:
        device = torch.device("cpu")

    class TransformerBlock:
        def __init__(self, device):
            self.device = torch.device(f"cuda:{device}")

    class RMSNorm(TransformerBlock):
        pass

    segments = []
    layer_start = 0
    module_index = 0
    for device, width in enumerate((25, 23, 7, 5, 5, 5, 5, 3)):
        fwd_modules = []
        if device == 0:
            fwd_modules.append((Embedding(), 0, module_index))
            module_index += 1
        for _ in range(width):
            fwd_modules.append((TransformerBlock(device), 0, module_index))
            module_index += 1
        epilog = [(RMSNorm(0), 0, module_index)] if device == 0 else []
        segments.append(SimpleNamespace(
            name=f"device{device}",
            kind="ls",
            devices=[device],
            layer_range=(layer_start, layer_start + width),
            epilog_fwd_modules=epilog,
            fwd_modules=fwd_modules,
        ))
        layer_start += width

    result = validate_segment_layout(SimpleNamespace(segments=segments))

    assert result["runtime_modules_match"] is True
    assert result["runtime_module_devices"][0]["device"] == "cpu"
    assert result["runtime_module_devices"][0]["placement_checked"] is False
    assert result["pass"] is True


def test_pyspy_gil_samples_are_scoped_and_normalized(tmp_path):
    raw = tmp_path / "profile.raw"
    raw.write_bytes(
        b"main (probe.py:1);_run_host_code_b1 (probe.py:2) 20\n"
        b"main (probe.py:1);_run_host_creative_b1 (probe.py:3) 30\n"
        b"main (probe.py:1);unrelated (probe.py:4) 100\n"
        b"corrupt \xf4 sample\n"
    )

    result = parse_pyspy_gil_samples(
        raw,
        "_run_host_code_b1",
        sample_rate=500,
        calls=4,
        error_fraction=0.2,
    )

    assert result["samples"] == 20
    assert result["sampled_gil_ms"] == 40.0
    assert result["raw_gil_ms_per_call"] == 10.0
    assert result["gil_ms_per_call"] == 12.5


def test_pyspy_summary_uses_final_report(tmp_path):
    log = tmp_path / "pyspy.log"
    log.write_text(
        "py-spy> Wrote output. Samples: 10 Errors: 2\n"
        "py-spy> Wrote output. Samples: 100 Errors: 3\n"
    )

    assert parse_pyspy_summary(log) == {
        "retained_samples": 100,
        "read_errors": 3,
    }
