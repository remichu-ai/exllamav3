import math

import pytest
import torch

from exllamav3.modules.attention_fn.triton_paged import (
    has_triton,
    paged_attn_triton,
    paged_attn_triton_longq,
)


def _reference(q, k, v, sinks):
    qf = q[0].float()
    kf = k[0, :, 0].float()
    vf = v[0, :, 0].float()
    scores = torch.einsum("qhd,kd->qhk", qf, kf) / math.sqrt(q.shape[-1])
    max_score = torch.maximum(scores.amax(dim=-1), sinks[None, :])
    weights = torch.exp(scores - max_score[..., None])
    denominator = weights.sum(dim=-1) + torch.exp(sinks[None, :] - max_score)
    return torch.einsum("qhk,kd->qhd", weights, vf) / denominator[..., None]


@pytest.mark.skipif(not torch.cuda.is_available() or not has_triton, reason="CUDA Triton required")
@pytest.mark.parametrize(
    ("attention_fn", "q_len"),
    (
        (paged_attn_triton, 4),
        (paged_attn_triton_longq, 264),
    ),
)
def test_learned_attention_sinks_match_reference(attention_fn, q_len):
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    n_q_heads = 2
    n_kv_heads = 1
    head_dim = 16
    page_size = 16
    pages = math.ceil(q_len / page_size)
    q = torch.randn((1, q_len, n_q_heads, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((1, q_len, n_kv_heads, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((1, q_len, n_kv_heads, head_dim), dtype=torch.float16, device=device)
    k_cache = torch.zeros((pages, page_size, n_kv_heads, head_dim), dtype=torch.float16, device=device)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.zeros(1, dtype=torch.int32, device=device)
    sinks = torch.tensor([0.3, -0.7], dtype=torch.float32, device=device)

    output = attention_fn(
        q=q,
        k=k,
        v=v,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        causal=False,
        sinks=sinks,
    )

    reference = _reference(q, k, v, sinks)
    torch.testing.assert_close(output[0].float(), reference, rtol=2e-2, atol=2e-2)
