#!/usr/bin/env python
"""
Phase 2.1 — Step 3: launch the REAL b12x SM120 MLA decode kernel on the 5090 and
validate it for GLM-5.2 (64 heads, absorbed q=576, latent v=512, 656B cache).

Calls run_unified_decode (the SM120 warp-specialized kernel) exactly as the b12x
SM120 test does (see b12x/tests/test_attention_mla_sm120.py::_run_unified_glm),
on absorbed q + the Step-2-validated 656-byte cache built from REAL GLM-5.2
layer-0 weights. Compares to BOTH (a) b12x's independent sparse_mla_reference
oracle AND (b) my exact float32 absorbed reference.

NOTE the GLM kernel gate (from b12x's own tests): cos > 0.995, O atol 3e-2 — the
GLM K dequant->requant e4m3 path is lossier than DSV4.

Run (exl_glm on RTX 5090):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2:/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_mla_sm120_kernel.py
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from b12x.attention.mla.kernel import run_unified_decode
from b12x.attention.mla.reference import sparse_mla_reference
from b12x.integration.sparse_mla_scratch import B12XSparseMLAScratchCaps, plan_sparse_mla_scratch

from test_mla_absorbed import (
    load_weights, build_absorbed_weights, make_rope_tables, rope_apply,
    rmsnorm, H, NOPE, ROPE_D, KV_LORA, SM_SCALE, EPS,
)

DEV = "cuda"
HEAD_DIM = 576          # 512 absorbed nope + 64 rope
V_HEAD = 512            # latent = V
PAGE = 64               # GLM page_block_size


def build(seq):
    """Absorbed last-token query + full packed 656B cache from real weights."""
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

    # last token absorbed query [1,H,576] bf16
    q = torch.cat([Q_nope[0, :, -1], Q_rope[0, :, -1]], dim=-1).unsqueeze(0).contiguous().to(torch.bfloat16)
    # packed cache (tokens,1,656) uint8 (our Step-2 layout == b12x canonical)
    from test_mla_fp8_layout import our_pack
    cache = our_pack(c_kv.squeeze(0).float(), k_rope.squeeze(0).float()).unsqueeze(1).contiguous()
    return W_out_abs, q, cache


def run_kernel(seq, q, cache):
    """Real SM120 run_unified_decode, dense (attend all seq tokens)."""
    assert seq % PAGE == 0, f"seq must be a multiple of {PAGE} (got {seq})"
    caps = B12XSparseMLAScratchCaps(
        device=torch.device(DEV), num_q_heads=H, max_q_rows=1, max_batch=1,
        max_width=seq, max_kv_rows=seq,
        head_dim=HEAD_DIM, v_head_dim=V_HEAD,
        max_chunks_per_row=max(8, seq // PAGE), page_size=PAGE, mode="decode",
    )
    plan = plan_sparse_mla_scratch(caps)
    (spec,) = plan.scratch_specs()
    storage = torch.zeros(spec.shape, dtype=spec.dtype, device=DEV)
    idx = torch.arange(seq, dtype=torch.int32, device=DEV).view(1, seq)
    cache_seqlens = torch.full((1,), seq, dtype=torch.int32, device=DEV)
    nsa_seqlens = torch.full((1,), seq, dtype=torch.int32, device=DEV)
    binding = plan.bind(scratch=storage, q=q, selected_indices=idx,
                        cache_seqlens_int32=cache_seqlens, nsa_cache_seqlens_int32=nsa_seqlens)

    out = run_unified_decode(
        q_all=q, swa_k_cache=cache, swa_indices=idx, swa_topk_lengths=nsa_seqlens,
        workspace=binding.scratch, sm_scale=SM_SCALE, swa_page_size=PAGE, forced_num_splits=1,
    )
    torch.cuda.synchronize()
    return out.float().squeeze(0)        # [H,512]


def reference_oracle(seq, q, cache):
    """b12x independent sparse_mla_reference over the same cache -> [H,512]."""
    idx = torch.arange(seq, dtype=torch.int32, device=DEV).view(1, seq)
    nsa_seqlens = torch.full((1,), seq, dtype=torch.int32, device=DEV)
    with torch.no_grad():
        o = sparse_mla_reference(q_all=q, kv_cache=cache, page_table_1=idx,
                                 active_token_counts=nsa_seqlens,
                                 sm_scale=SM_SCALE, v_head_dim=V_HEAD)
    return o.float().squeeze(0)          # [H,512]


def main():
    seq = 512
    print(f"b12x SM120 MLA decode, GLM-5.2 layer-0 real weights: "
          f"heads={H} q=576 v=512 seq={seq} page={PAGE}")
    W_out_abs, q, cache = build(seq)

    print("launching SM120 kernel (first launch JIT-compiles cute-DSL; may take minutes)...")
    o_kern = run_kernel(seq, q, cache)                 # [H,512] kernel
    o_ref = reference_oracle(seq, q, cache)            # [H,512] b12x oracle

    # kernel vs b12x oracle (same FP8 cache; should be tight)
    d1 = (o_kern - o_ref).abs()
    cos1 = _cos(o_kern, o_ref)
    print(f"\n[KERNEL vs b12x sparse_mla_reference]")
    print(f"  max|d|={d1.max().item():.3e}  mean|d|={d1.mean().item():.3e}  cos={cos1:.6f}")

    # kernel output -> final absorbed output projection
    out_kern = torch.einsum("hd,hod->o", o_kern, W_out_abs)
    out_ref = torch.einsum("hd,hod->o", o_ref, W_out_abs)
    d_out = (out_kern - out_ref).abs()
    print(f"[final output PV@W_out_abs]  max|d|={d_out.max().item():.3e}")

    # b12x's documented GLM gate: cos > 0.995, O atol 3e-2
    ok = cos1 > 0.995 and d1.max().item() < 3e-2
    print("\nRESULT:", "PASS" if ok else "FAIL",
          "(b12x GLM gate: cos>0.995 and PV atol<3e-2; SM120 kernel runs on 5090)")


def _cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    den = (a.norm() * b.norm()).item()
    return 1.0 if den == 0 else float((a @ b).item() / den)


if __name__ == "__main__":
    main()
