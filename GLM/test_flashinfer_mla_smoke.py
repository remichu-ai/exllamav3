#!/usr/bin/env python
"""
Phase 2.1 — Step 3a (FlashInfer smoke test): does FlashInfer's MLA decode run on
the 5090 (SM120) and reproduce the exact float32 absorbed MLA? Reuses Step-1/2
absorption builders; uses the canonical DeepSeek-V3 MLA layout that FlashInfer
expects (ckv=512 latent=V, kpe=64 rope, q_nope=512 absorbed, q_pe=64).

GLM-5.2 maps exactly: kv_lora=512, rope=64, v=512.

Run (exl_glm on RTX 5090):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2:/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_flashinfer_mla_smoke.py
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
import flashinfer

from test_mla_absorbed import (
    load_weights, build_absorbed_weights, make_rope_tables, rope_apply,
    rmsnorm, H, NOPE, ROPE_D, KV_LORA, SM_SCALE, EPS,
)

DEV = "cuda"
HEAD_DIM_CKV = KV_LORA   # 512  (absorbed nope == kv_lora, and == V)
HEAD_DIM_KPE = ROPE_D    # 64


def build(seq):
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
    return W, W_out_abs, Q_nope, Q_rope, c_kv, k_rope


def flashinfer_decode(seq, page_size, W_out_abs, Q_nope, Q_rope, c_kv, k_rope):
    num_pages = math.ceil(seq / page_size)
    pad = num_pages * page_size - seq

    # pad caches to full pages
    ckv = F.pad(c_kv.squeeze(0), (0, 0, 0, pad)).view(num_pages, page_size, HEAD_DIM_CKV).to(torch.float16)
    kpe = F.pad(k_rope.squeeze(0), (0, 0, 0, pad)).view(num_pages, page_size, HEAD_DIM_KPE).to(torch.float16)

    # last query token, absorbed
    q_nope = Q_nope[0, -1].to(torch.float16).contiguous()      # [H,512]
    q_pe = Q_rope[0, -1].to(torch.float16).contiguous()        # [H,64]

    indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=DEV)
    indices = torch.arange(num_pages, dtype=torch.int32, device=DEV)
    last_page_len = torch.tensor([page_size], dtype=torch.int32, device=DEV)

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    plan_dtype = ckv.dtype
    wrapper = flashinfer.BatchDecodeMlaWithPagedKVCacheWrapper(ws)
    wrapper.plan(
        indptr=indptr, indices=indices, last_page_len=last_page_len,
        num_qo_heads=H, head_dim_compressed_kv=HEAD_DIM_CKV,
        page_size=page_size, sm_scale=SM_SCALE,
        data_type=plan_dtype, q_data_type=torch.float16,
    )
    o = wrapper.run(q_nope=q_nope.unsqueeze(0), q_pe=q_pe.unsqueeze(0),
                    paged_ckv_cache=ckv, paged_kpe_cache=kpe)  # [1,H,512]
    return o.float()


def reference_last(Q_nope, Q_rope, c_kv, k_rope):
    """Exact float32 absorbed attention, last token only."""
    Q = torch.cat([Q_nope[0, -1], Q_rope[0, -1]]).float()      # [576]
    K = torch.cat([c_kv[0].float(), k_rope[0].float()], dim=-1)  # [seq,576]
    scores = (Q @ K.t()) * SM_SCALE                            # [seq]
    attn = torch.softmax(scores, 0)
    pv = attn @ c_kv[0].float()                                # [512]
    return pv                                                   # [512] (averaged over heads? no — per head)


def reference_last_perhead(Q_nope, Q_rope, c_kv, k_rope):
    """Per-head exact float32 absorbed attention for the last token -> [H,512]."""
    Q = torch.cat([Q_nope[0, -1], Q_rope[0, -1]], dim=-1).float()   # [H,576]
    K = torch.cat([c_kv[0].float().unsqueeze(0).expand(H, -1, -1),
                   k_rope[0].float().unsqueeze(0).expand(H, -1, -1)], dim=-1)  # [H,seq,576]
    scores = torch.matmul(Q, K.transpose(1, 2)) * SM_SCALE         # [H,seq]
    attn = torch.softmax(scores, -1)
    return torch.matmul(attn, c_kv[0].float().unsqueeze(0).expand(H, -1, -1))  # [H,512]


def main():
    seq = 512
    page_size = 16
    W, W_out_abs, Q_nope, Q_rope, c_kv, k_rope = build(seq)
    print(f"seq={seq} page_size={page_size} ckv={HEAD_DIM_CKV} kpe={HEAD_DIM_KPE} heads={H}")

    try:
        o_fi = flashinfer_decode(seq, page_size, W_out_abs, Q_nope, Q_rope, c_kv, k_rope)
    except Exception as e:
        print(f"FlashInfer run FAILED: {type(e).__name__}: {e}")
        return
    o_fi = o_fi.squeeze(0)                                       # [H,512]

    o_ref = reference_last_perhead(Q_nope, Q_rope, c_kv, k_rope)  # [H,512]
    d = (o_ref - o_fi).abs()
    rel = d.mean().item() / (o_ref.abs().mean().item() + 1e-9)
    print(f"FlashInfer MLA vs exact float32 (last token, per head):")
    print(f"  max|d|={d.max().item():.3e}  mean|d|={d.mean().item():.3e}  rel={rel:.3e}")

    # final absorbed output projection
    out_fi = torch.einsum("hd,hod->o", o_fi, W_out_abs)          # [6144]
    out_ref = torch.einsum("hd,hod->o", o_ref, W_out_abs)
    do = (out_ref - out_fi).abs()
    print(f"final output (PV@W_out_abs): max|d|={do.max().item():.3e} rel={do.mean().item()/(out_ref.abs().mean()+1e-9):.3e}")

    ok = d.max().item() < 5e-2
    print("RESULT:", "PASS" if ok else "FAIL", "(FlashInfer MLA matches exact ref within fp16 tol; runs on SM120)")


if __name__ == "__main__":
    main()
