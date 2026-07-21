from copy import deepcopy

from GLM.quality_gate_r2 import (
    THRESHOLDS,
    compare_artifacts,
    evaluate_generation,
    generation_metrics,
)


def _artifact(role="reference"):
    token_ids = list(range(256))
    metrics = generation_metrics(token_ids, "clean text")
    return {
        "role": role,
        "model_dir": "/model",
        "context_tokens": 32768,
        "teacher_tokens": 256,
        "fixture": {
            "corpus": "fixture",
            "prompt_sha256": "prompt",
            "teacher_target_sha256": "target",
        },
        "environment": {
            "GLM_IDX_TOPK_BACKEND": "exl",
            "GLM_DECODE_SEGMENT_GRAPH": "0" if role == "reference" else "1",
        },
        "generation": {"metrics": metrics},
        "teacher_forced": {"token_nll": [2.0] * 256},
    }


def test_generation_gate_passes_diverse_clean_tokens():
    metrics = generation_metrics(list(range(256)), "normal prose")

    result = evaluate_generation(metrics)

    assert result["passed"]
    assert all(result["checks"].values())


def test_generation_gate_rejects_phrase_loop():
    token_ids = ([1, 2, 3, 4, 5, 6, 7, 8] * 32)[:256]
    metrics = generation_metrics(token_ids, "looping phrase")

    result = evaluate_generation(metrics)

    assert not result["passed"]
    assert not result["checks"]["distinct_4"]
    assert not result["checks"]["distinct_8"]


def test_artifact_comparison_passes_identical_candidate():
    reference = _artifact()
    candidate = _artifact("candidate")

    result = compare_artifacts(reference, candidate)

    assert result["passed"]
    assert result["mean_nll_regression"] == 0.0


def test_artifact_comparison_rejects_mean_nll_regression():
    reference = _artifact()
    candidate = _artifact("candidate")
    candidate["teacher_forced"]["token_nll"] = [
        value + THRESHOLDS["max_mean_nll_regression"] + 0.01
        for value in candidate["teacher_forced"]["token_nll"]
    ]

    result = compare_artifacts(reference, candidate)

    assert not result["passed"]
    assert not result["checks"]["mean_nll_regression"]


def test_artifact_comparison_rejects_tail_regression():
    reference = _artifact()
    candidate = deepcopy(_artifact("candidate"))
    candidate["teacher_forced"]["token_nll"][:6] = [5.0] * 6

    result = compare_artifacts(reference, candidate)

    assert not result["passed"]
    assert not result["checks"]["large_nll_regression_fraction"]


def test_artifact_comparison_rejects_nonfaithful_reference():
    reference = _artifact()
    reference["environment"]["GLM_DECODE_SEGMENT_GRAPH"] = "1"
    candidate = _artifact("candidate")

    result = compare_artifacts(reference, candidate)

    assert not result["passed"]
    assert not result["checks"]["reference_is_faithful_eager_exl"]
