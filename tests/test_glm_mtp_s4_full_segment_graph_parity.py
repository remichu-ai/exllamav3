import torch

from GLM.probe_mtp_s4_full_segment_graph_parity import compare_branches


def test_compare_branches_descends_window_lists():
    reference = {
        "windows": [
            {"logits": torch.tensor([[1.0, 2.0]]), "advance": 4},
            {"logits": torch.tensor([[3.0, 4.0]]), "advance": 1},
        ]
    }
    candidate = {
        "windows": [
            {"logits": torch.tensor([[1.0, 2.0]]), "advance": 4},
            {"logits": torch.tensor([[3.0, 5.0]]), "advance": 1},
        ]
    }

    comparison = compare_branches(reference, candidate)

    assert not comparison["passed"]
    assert comparison["tensors"] == 2
    assert comparison["first_failures"][0]["path"] == "windows[1].logits"


def test_compare_branches_requires_ordered_topk_equality():
    reference = {"windows": [{"topk": torch.tensor([[3, 2, 1]], dtype=torch.int32)}]}
    candidate = {"windows": [{"topk": torch.tensor([[1, 2, 3]], dtype=torch.int32)}]}

    comparison = compare_branches(reference, candidate)

    assert not comparison["passed"]
    failure = comparison["first_failures"][0]
    assert failure["ordered_exact"] is False
    assert failure["set_exact"] is True
