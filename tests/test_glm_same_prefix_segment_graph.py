import argparse

import pytest
import torch

from GLM.probe_same_prefix_segment_graph import (
    THRESHOLDS,
    compare_replay_state,
    compare_topk_snapshots,
    parse_device_list,
    summarize,
)


def _branch(nll, graph=False):
    result = {
        "token_nll": list(nll),
        "mean_nll": sum(nll) / len(nll),
        "perplexity": 1.0,
        "argmax_ids": [1] * len(nll),
        "target_ids": [1] * len(nll),
        "decode_seconds": 1.0,
        "decode_tokens_per_second": len(nll),
        "comparisons": [],
    }
    if graph:
        result["comparisons"] = [
            {
                "step": step,
                "position": step,
                "target": 1,
                "eager_argmax": 1,
                "graph_argmax": 1,
                "argmax_match": True,
                "top20_overlap": 20,
                "cosine": 1.0,
                "max_abs_logit_delta": 0.0,
                "mean_abs_logit_delta": 0.0,
            }
            for step in range(len(nll))
        ]
    return result


def test_same_prefix_summary_passes_identical_branches():
    eager = _branch([2.0] * 256)
    graph = _branch([2.0] * 256, graph=True)

    result = summarize(eager, graph)

    assert result["passed"]
    assert result["argmax_agreement"] == 1.0


def test_same_prefix_summary_rejects_nll_drift():
    eager = _branch([2.0] * 256)
    graph = _branch(
        [2.0 + THRESHOLDS["max_mean_nll_regression"] + 0.01] * 256,
        graph=True,
    )

    result = summarize(eager, graph)

    assert not result["passed"]
    assert not result["checks"]["mean_nll_regression"]


def test_same_prefix_summary_rejects_argmax_drift():
    eager = _branch([2.0] * 100)
    graph = _branch([2.0] * 100, graph=True)
    for item in graph["comparisons"][:6]:
        item["argmax_match"] = False

    result = summarize(eager, graph)

    assert not result["passed"]
    assert result["argmax_agreement"] == 0.94
    assert not result["checks"]["argmax_agreement"]


def test_parse_segment_device_list():
    assert parse_device_list("0, 1,2,3,4") == [0, 1, 2, 3, 4]


def test_parse_segment_device_list_rejects_duplicates():
    with pytest.raises(argparse.ArgumentTypeError):
        parse_device_list("0,1,0")


def _topk_summary():
    return {
        "records": 0,
        "exact_set_records": 0,
        "mismatch_records": 0,
        "out_of_bounds_records": 0,
        "missing_records": 0,
        "first_failure": None,
        "per_layer": {},
    }


def test_topk_snapshot_comparison_is_order_independent():
    summary = _topk_summary()

    compare_topk_snapshots(
        {"26": torch.tensor([[2, 5, 9]], dtype=torch.int32)},
        {"26": torch.tensor([[9, 2, 5]], dtype=torch.int32)},
        step=3,
        live_length=10,
        summary=summary,
    )

    assert summary["records"] == 1
    assert summary["exact_set_records"] == 1
    assert summary["mismatch_records"] == 0
    assert summary["out_of_bounds_records"] == 0


def test_topk_snapshot_comparison_reports_first_mismatch_and_bounds():
    summary = _topk_summary()

    compare_topk_snapshots(
        {"26": torch.tensor([[2, 5, 9]], dtype=torch.int32)},
        {"26": torch.tensor([[2, 5, 11]], dtype=torch.int32)},
        step=4,
        live_length=10,
        summary=summary,
    )

    assert summary["mismatch_records"] == 1
    assert summary["out_of_bounds_records"] == 1
    assert summary["first_failure"]["step"] == 4
    assert summary["first_failure"]["layer"] == 26
    assert summary["first_failure"]["set_overlap"] == 2


def _replay_state(value=1.0):
    return {
        "segment_replays": [{
            "step": 0,
            "device": 0,
            "live_T": 32768,
            "last_full_layer": 26,
            "input": torch.tensor([value]),
            "output": torch.tensor([value + 1]),
            "published_topk": torch.tensor([[1, 2]], dtype=torch.int32),
            "last_full_topk": torch.tensor([[1, 2]], dtype=torch.int32),
            "stages": ({
                "layer": 1,
                "event": "attn_out",
                "tensor": torch.tensor([value + 0.5]),
            },),
        }],
        "sparse_write_states": [{
            "step": 0,
            "layer": 0,
            "latent_row": torch.tensor([value]),
            "idx_row": torch.tensor([value + 1]),
            "latent_row_finite": True,
            "idx_row_finite": True,
            "scalar_checks": {"decode_T": True, "cache_cs": True},
            "cached_topk_pos_valid": True,
            "scalars": {"decode_T": 32768, "cache_cs": 32767},
        }],
    }


def test_replay_state_comparison_accepts_exact_state():
    result = compare_replay_state(_replay_state(), _replay_state())

    assert result["all_segment_inputs_exact"]
    assert result["all_segment_outputs_exact"]
    assert result["all_traced_stages_exact"]
    assert result["all_published_topk_exact"]
    assert result["all_sparse_writes_valid"]
    assert result["all_cached_topk_positions_valid"]
    assert result["segments"][0]["published_matches_last_full_candidate"]["exact"]


def test_replay_state_comparison_localizes_output_and_row_drift():
    reference = _replay_state()
    candidate = _replay_state()
    candidate["segment_replays"][0]["output"] += 0.5
    candidate["segment_replays"][0]["stages"][0]["tensor"] += 0.125
    candidate["sparse_write_states"][0]["idx_row"] += 0.25

    result = compare_replay_state(reference, candidate)

    assert result["all_segment_inputs_exact"]
    assert not result["all_segment_outputs_exact"]
    assert not result["all_traced_stages_exact"]
    assert result["segments"][0]["first_nonexact_stage"]["event"] == "attn_out"
    assert not result["sparse_write_rows"][0]["idx_row"]["exact"]
