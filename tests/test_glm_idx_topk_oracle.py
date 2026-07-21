from types import SimpleNamespace

import pytest
import torch

from GLM.verify_idx_topk_oracle import verify_record, verify_trace
from exllamav3.util.glm_idx_topk_oracle import capture_glm_idx_topk_oracle


def _module(scores, candidate, layer):
    attn = SimpleNamespace(
        glm_indexer_wq_b=object(),
        layer_idx=layer,
        _idx_score_out=scores,
        _idx_score_tdev=torch.tensor([scores.numel()], dtype=torch.int32, device=scores.device),
        _idx_topk_out=candidate,
    )
    return SimpleNamespace(attn=attn)


def test_oracle_trace_verifies_every_layer_and_periodic_scores(monkeypatch, tmp_path):
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_DIR", str(tmp_path))
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_FULL_SCORE_EVERY", "2")
    scores = torch.tensor([0.5, 9.0, 3.0, -2.0, 7.0])
    candidate = scores.topk(2).indices.to(torch.int32).reshape(1, -1)
    modules = [_module(scores, candidate, 0), _module(scores + 1, candidate, 4)]

    assert capture_glm_idx_topk_oracle(modules, 4, "segment_graph") == 2
    summary = verify_trace(tmp_path, expected_layers=2)

    assert summary["passed"]
    assert summary["records"] == 2
    assert summary["full_score_records"] == 2


def test_oracle_trace_rejects_wrong_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_DIR", str(tmp_path))
    scores = torch.tensor([0.5, 9.0, 3.0, -2.0, 7.0])
    wrong = torch.tensor([[0, 1]], dtype=torch.int32)

    capture_glm_idx_topk_oracle([_module(scores, wrong, 0)], 3, "eager")
    summary = verify_trace(tmp_path, expected_layers=1)

    assert not summary["passed"]
    assert summary["failed_records"] == 1
    assert not summary["failures"][0]["index_set_match"]
    assert summary["failures"][0]["candidate_below_threshold"] == 1


def test_strict_oracle_requires_every_full_score(monkeypatch, tmp_path):
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_DIR", str(tmp_path))
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_FULL_SCORE_EVERY", "2")
    scores = torch.tensor([0.5, 9.0, 3.0, -2.0])
    candidate = scores.topk(2).indices.to(torch.int32).reshape(1, -1)

    capture_glm_idx_topk_oracle([_module(scores, candidate, 0)], 3, "eager")

    strict = verify_trace(tmp_path, expected_layers=1)
    reduced = verify_trace(
        tmp_path, expected_layers=1, require_full_scores=False
    )
    assert not strict["passed"]
    assert not strict["full_score_coverage_pass"]
    assert reduced["passed"]


def test_oracle_classifies_exact_threshold_tie_but_keeps_strict_failure():
    record = {
        "token_position": 8,
        "layer": 0,
        "score_width": 3,
        "k": 1,
        "candidate_in_bounds": True,
        "live_length_host": 9,
        "live_length_device": 9,
        "candidate_indices": torch.tensor([[0]], dtype=torch.int32),
        "candidate_values": torch.tensor([[5.0]]),
        "reference_indices": torch.tensor([[1]], dtype=torch.int32),
        "reference_values": torch.tensor([[5.0]]),
        "full_scores": torch.tensor([[5.0, 5.0, 1.0]]),
    }

    result = verify_record(record)

    assert not result["passed"]
    assert not result["index_set_match"]
    assert result["value_multiset_match"]
    assert result["boundary_tie_equivalent"]


def test_oracle_accepts_offline_topk_tie_when_online_candidate_matches():
    full_scores = torch.tensor([[5.0, 5.0, 1.0]])
    offline_index = int(full_scores.topk(1, dim=-1).indices.item())
    online_index = 1 - offline_index
    record = {
        "token_position": 8,
        "layer": 0,
        "score_width": 3,
        "k": 1,
        "candidate_in_bounds": True,
        "live_length_host": 9,
        "live_length_device": 9,
        "candidate_indices": torch.tensor([[online_index]], dtype=torch.int32),
        "candidate_values": torch.tensor([[5.0]]),
        "reference_indices": torch.tensor([[online_index]], dtype=torch.int32),
        "reference_values": torch.tensor([[5.0]]),
        "full_scores": full_scores,
    }

    result = verify_record(record)

    assert result["passed"]
    assert result["index_set_match"]
    assert not result["full_score_reference_match"]
    assert result["full_score_boundary_tie_equivalent"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_oracle_reads_graph_owned_selection_after_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_DIR", str(tmp_path))
    monkeypatch.setenv("GLM_IDX_TOPK_ORACLE_FULL_SCORE_EVERY", "1")
    device = torch.device("cuda:0")
    scores = torch.zeros(16, dtype=torch.float32, device=device)
    source = torch.arange(16, dtype=torch.float32, device=device)
    candidate = torch.empty(1, 4, dtype=torch.int32, device=device)
    candidate_source = source.topk(4).indices.to(torch.int32).reshape(1, -1)

    for _ in range(3):
        scores.copy_(source)
        candidate.copy_(candidate_source)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores.copy_(source)
        candidate.copy_(candidate_source)

    source.copy_(torch.arange(16, 0, -1, dtype=torch.float32, device=device))
    candidate_source.copy_(source.topk(4).indices.to(torch.int32).reshape(1, -1))
    graph.replay()
    capture_glm_idx_topk_oracle(
        [_module(scores, candidate, 0)], 15, "segment_graph"
    )
    summary = verify_trace(tmp_path, expected_layers=1)

    assert summary["passed"]
