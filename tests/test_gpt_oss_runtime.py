from types import SimpleNamespace

import pytest
import torch

from exllamav3.architecture.architectures import ARCHITECTURES
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.block_sparse_mlp import routing_std_bias


def test_gpt_oss_architecture_is_registered():
    assert "GptOssForCausalLM" in ARCHITECTURES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_silu_oai_cuda_matches_reference(dtype):
    gate = torch.tensor(
        [[-9.0, -2.0, 0.0, 1.0], [3.0, 7.0, 8.0, 12.0]],
        dtype=dtype,
        device="cuda:0",
    )
    up = torch.tensor(
        [[-9.0, -7.0, -1.0, 0.0], [2.0, 7.0, 8.0, 12.0]],
        dtype=dtype,
        device="cuda:0",
    )
    output = torch.empty_like(gate, dtype=torch.float16)

    ext.silu_oai_mul(gate, up, output, 7.0)

    gate_f = gate.float().clamp(max=7.0)
    up_f = up.float().clamp(min=-7.0, max=7.0)
    reference = ((up_f + 1.0) * gate_f * torch.sigmoid(1.702 * gate_f)).half()
    torch.testing.assert_close(output, reference, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bsz1_router_bias_controls_topk_and_softmax_weights():
    cfg = SimpleNamespace(
        gate_tensor=torch.zeros((3, 4), dtype=torch.float16, device="cuda:0"),
        router_logits_bsz1=torch.empty((1, 4), dtype=torch.float16, device="cuda:0"),
        selected_experts_bsz1=torch.empty((1, 2), dtype=torch.long, device="cuda:0"),
        routing_weights_bsz1=torch.empty((1, 2), dtype=torch.float16, device="cuda:0"),
        per_expert_scale=None,
        router_bias=torch.tensor([0.0, 2.0, -1.0, 1.0], dtype=torch.float16, device="cuda:0"),
        num_experts=4,
        num_experts_per_tok=2,
    )

    selected, weights = routing_std_bias(
        1,
        cfg,
        torch.zeros((1, 3), dtype=torch.float16, device="cuda:0"),
        {},
    )

    assert selected.tolist() == [[1, 3]]
    expected = torch.softmax(torch.tensor([2.0, 1.0]), dim=0).half()
    torch.testing.assert_close(weights.cpu()[0], expected, rtol=2e-3, atol=2e-3)


def test_multirow_router_bias_matches_selected_biased_logits():
    cfg = SimpleNamespace(
        gate_tensor=torch.tensor(
            [[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]],
            dtype=torch.float16,
        ),
        router_bias=torch.tensor([0.25, -0.5, 1.5], dtype=torch.float16),
        num_experts=3,
        num_experts_per_tok=2,
    )
    hidden = torch.tensor([[1.0, 2.0], [-2.0, 0.5]], dtype=torch.float16)

    selected, weights = routing_std_bias(2, cfg, hidden, {})

    logits = torch.addmm(cfg.router_bias, hidden, cfg.gate_tensor)
    top_v, expected_selected = torch.topk(logits, 2, dim=-1)
    expected_weights = torch.softmax(top_v.float(), dim=-1).half()
    torch.testing.assert_close(selected, expected_selected)
    torch.testing.assert_close(weights, expected_weights)
