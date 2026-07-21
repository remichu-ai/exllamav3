#!/usr/bin/env python
"""
Phase 2.1 Step 4b probe: validate that the b12x SM120 run_unified_decode kernel
handles ARBITRARY active lengths L (non-multiple-of-64) — which is what cached
generation produces — and that a single oversized scratch plan accepts narrower
per-call indices. This is the exact contract the integrated forward_cache_absorbed
decode path will rely on.

For each L in {100, 137, 200, 256} we build the absorbed last-token query + a
latent cache of L real GLM-5.2 layer-0 tokens, pack the 656B cache, run the
kernel (idx=arange(L), length=[L]), and compare to the exact torch absorbed
attention over the same latent cache.

Run (exl_glm on an SM120 device):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2:.../GLM \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/probe_sm120_decode_arbitrary_len.py
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from b12x.attention.mla.kernel import run_unified_decode
from b12x.integration.sparse_mla_scratch import B12XSparseMLAScratchCaps, plan_sparse_mla_scratch

from test_mla_absorbed import (
    load_weights, build_absorbed_weights, make_rope_tables, rope_apply,
    rmsnorm, H, NOPE, ROPE_D, KV_LORA, SM_SCALE, EPS,
)
from test_mla_fp8_layout import our_pack   # 656-byte packer

DEV = "cuda"
HEAD_DIM = 576
V_HEAD = 512
PAGE = 64
MAX_PLAN = 4096          # one oversized plan reused for every L <= 4096


def build_latent_and_q(seq):
    """Absorbed last-token query + full latent cache [seq, 576] from real weights."""
    torch.manual_seed(0)
    W = load_weights()
    B, W_out_abs, W_qb_rope = build_absorbed_weights(W)
    sin, cos = make_rope_tables(seq)
    x = torch.randn(1, seq, 6144, device=DEV) * 0.5

    c_q = rmsnorm(F.linear(x, W["q_a_proj"]), W["q_a_layernorm"], EPS)
    Q_nope = torch.einsum("bsd,hod->bhso", c_q, B)              # [1,H,s,512]
    Q_rope = torch.einsum("bsd,hod->bhso", c_q, W_qb_rope)      # [1,H,s,64]
    Q_rope = rope_apply(Q_rope.transpose(1, 2), sin[None, :, None, :],
                        cos[None, :, None, :]).transpose(1, 2)

    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    c_kv, k_rope_raw = kv_a.split([KV_LORA, ROPE_D], dim=-1)
    c_kv = rmsnorm(c_kv, W["kv_a_layernorm"], EPS)             # [1,s,512]
    k_rope = rope_apply(k_rope_raw.view(1, seq, 1, ROPE_D),
                        sin[None, :, None, :], cos[None, :, None, :]).view(1, seq, ROPE_D)

    # last-token absorbed query [1,H,576] bf16
    q = torch.cat([Q_nope[0, :, -1], Q_rope[0, :, -1]], dim=-1).unsqueeze(0).contiguous().to(torch.bfloat16)
    latent = torch.cat([c_kv.squeeze(0), k_rope.squeeze(0)], dim=-1).float()   # [seq,576] float
    return q, latent, W_out_abs


def torch_oracle(q, latent, L):
    """Exact torch absorbed attention for one query over latent_cache[:L]."""
    K = latent[:L]                                  # [L,576]
    V = latent[:L, :KV_LORA]                        # [L,512]
    qf = q.float()                                  # [1,H,576]
    scores = torch.matmul(qf, K.t()) * SM_SCALE     # [1,H,L]
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V)                    # [1,H,512]


def make_plan():
    caps = B12XSparseMLAScratchCaps(
        device=torch.device(DEV), num_q_heads=H, max_q_rows=1, max_batch=1,
        max_width=MAX_PLAN, max_kv_rows=MAX_PLAN,
        head_dim=HEAD_DIM, v_head_dim=V_HEAD,
        max_chunks_per_row=max(8, MAX_PLAN // PAGE), page_size=PAGE, mode="decode",
    )
    plan = plan_sparse_mla_scratch(caps)
    (spec,) = plan.scratch_specs()
    storage = torch.zeros(spec.shape, dtype=spec.dtype, device=DEV)
    return plan, storage


def run_kernel(plan, storage, q, cache, L):
    idx = torch.arange(L, dtype=torch.int32, device=DEV).view(1, L)
    seqlen = torch.full((1,), L, dtype=torch.int32, device=DEV)
    binding = plan.bind(scratch=storage, q=q, selected_indices=idx,
                        cache_seqlens_int32=seqlen, nsa_cache_seqlens_int32=seqlen)
    out = run_unified_decode(
        q_all=q, swa_k_cache=cache, swa_indices=idx, swa_topk_lengths=seqlen,
        workspace=binding.scratch, sm_scale=SM_SCALE, swa_page_size=PAGE,
        forced_num_splits=1,
    )
    torch.cuda.synchronize()
    return out.float().squeeze(0)        # [H,512]


def _cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    den = (a.norm() * b.norm()).item()
    return 1.0 if den == 0 else float((a @ b).item() / den)


def main():
    print(f"probe: b12x SM120 decode at arbitrary L, real GLM-5.2 layer-0; "
          f"one plan max_width={MAX_PLAN}")
    plan, storage = make_plan()
    q, latent, W_out_abs = build_latent_and_q(MAX_PLAN)   # build a big latent once

    all_ok = True
    for L in (100, 137, 200, 256, 512, 1024):
        qL = q                                   # [1,H,576] (last-token query, same)
        cache = our_pack(latent[:L, :KV_LORA], latent[:L, KV_LORA:]).unsqueeze(1).contiguous()
        o_kern = run_kernel(plan, storage, qL, cache, L)        # [H,512]
        o_ref = torch_oracle(qL, latent, L)[0]                 # [H,512]
        d = (o_kern - o_ref).abs()
        cos = _cos(o_kern, o_ref)
        gate = cos > 0.995 and d.max().item() < 3e-2
        all_ok = all_ok and gate
        print(f"  L={L:5d}  cos={cos:.6f}  max|d|={d.max().item():.3e}  "
              f"{'PASS' if gate else 'FAIL'}")

    print("\nRESULT:", "PASS" if all_ok else "FAIL",
          "(kernel handles arbitrary L via single oversized plan)")


if __name__ == "__main__":
    main()
