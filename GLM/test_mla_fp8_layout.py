#!/usr/bin/env python
"""
Phase 2.1 — Step 2: validate the b12x NSA FP8 KV-cache byte layout for GLM-5.2.

Two checks, neither using the b12x SM120 kernel:
  (a) our own packer for the 656-byte layout [512 FP8e4m3 | 16B = 4x fp32 scale |
      128B = 64 bf16 rope] is BYTE-IDENTICAL to b12x's pack_mla_kv_cache_reference.
  (b) b12x's independent torch oracle sparse_mla_reference, run over our packed
      cache, reproduces the exact float32 absorbed attention within FP8 tolerance.

This isolates the byte-layout / packing from the SM120 kernel (Step 3) and from
the absorption algebra (Step 1, already proven exact).

Run (exl_glm on RTX 5090):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_mla_fp8_layout.py
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from b12x.attention.mla.reference import (
    pack_mla_kv_cache_reference,
    sparse_mla_reference,
)

from test_mla_absorbed import (  # reuse Step-1 helpers
    load_weights, build_absorbed_weights, make_rope_tables, rope_apply,
    rmsnorm, H, NOPE, ROPE_D, KV_LORA, SM_SCALE, EPS,
)

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
FP8_MIN = float(torch.finfo(torch.float8_e4m3fn).min)
GROUP = 128
N_GROUPS = KV_LORA // GROUP          # 4
PACKED = KV_LORA + N_GROUPS * 4 + ROPE_D * 2   # 512 + 16 + 128 = 656


def our_pack(k_nope, k_rope):
    """Pack [c_kv(512) | k_rope(64)] into the 656-byte NSA layout."""
    t = k_nope.shape[0]
    qbytes, sbytes = [], []
    for s in range(0, KV_LORA, GROUP):
        blk = k_nope[:, s:s + GROUP].float()
        scale = blk.abs().amax(dim=1) / FP8_MAX
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        quant = (blk / scale.unsqueeze(1)).clamp(FP8_MIN, FP8_MAX).to(torch.float8_e4m3fn)
        qbytes.append(quant.view(torch.uint8).reshape(t, GROUP))
        sbytes.append(scale.view(torch.uint8).reshape(t, 4))
    rope = k_rope.to(torch.bfloat16).view(torch.uint8).reshape(t, ROPE_D * 2)   # raw BF16 rope bytes
    return torch.cat([torch.cat(qbytes, 1), torch.cat(sbytes, 1), rope], dim=1).contiguous()


def build_inputs(seq=512):
    """Build absorbed q_all (bf16) and the latent kv from real layer-0 weights."""
    torch.manual_seed(0)
    W = load_weights()
    B, W_out_abs, W_qb_rope = build_absorbed_weights(W)
    sin, cos = make_rope_tables(seq)
    x = torch.randn(1, seq, 6144, device=W["q_a_proj"].device) * 0.5

    c_q = rmsnorm(F.linear(x, W["q_a_proj"]), W["q_a_layernorm"], EPS)         # [1,s,2048]
    # absorbed query per head
    Q_nope = torch.einsum("bsd,hod->bhso", c_q, B)                             # [1,H,s,512]
    Q_rope = torch.einsum("bsd,hod->bhso", c_q, W_qb_rope)                     # [1,H,s,64]
    Q_rope = rope_apply(Q_rope.transpose(1, 2), sin[None, :, None, :],
                        cos[None, :, None, :]).transpose(1, 2)
    q_all = torch.cat([Q_nope, Q_rope], dim=-1).squeeze(0).permute(1, 0, 2)    # [s,H,576]
    q_all = q_all.contiguous().to(torch.bfloat16)

    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    c_kv, k_rope_raw = kv_a.split([KV_LORA, ROPE_D], dim=-1)
    c_kv = rmsnorm(c_kv, W["kv_a_layernorm"], EPS)                            # [1,s,512]
    k_rope = rope_apply(k_rope_raw.view(1, seq, 1, ROPE_D),
                        sin[None, :, None, :], cos[None, :, None, :]).view(1, seq, ROPE_D)
    return q_all.squeeze(0), c_kv.squeeze(0).to(torch.bfloat16), k_rope.squeeze(0).to(torch.bfloat16), W_out_abs


def main():
    seq = 512
    q_all, c_kv, k_rope, W_out_abs = build_inputs(seq)     # q_all:[s,H,576], c_kv:[s,512], k_rope:[s,64]

    # (a) our packer == b12x canonical packer, byte-for-byte
    # (nope stays float32 for FP8 quant; rope MUST stay bf16 -> 2 bytes/elt = 128 B)
    ours = our_pack(c_kv.float(), k_rope)
    theirs = pack_mla_kv_cache_reference(c_kv.float(), k_rope).squeeze(1)
    assert ours.shape == theirs.shape == (seq, PACKED), (ours.shape, theirs.shape)
    pack_match = torch.equal(ours, theirs)
    print(f"(a) pack byte-identical to b12x: {pack_match}  (shape {tuple(ours.shape)})")

    # Pack to uint8 cache (pages, 1, 656); page_table selects all seq tokens for the LAST query.
    cache = ours.unsqueeze(1).contiguous()                                   # [s,1,656]
    last = seq - 1
    q_last = q_all[last:last + 1].contiguous()                               # [1,H,576] (rows=tokens)
    page_table = torch.arange(seq, device=q_all.device, dtype=torch.int32).view(1, seq)
    active = torch.tensor([seq], device=q_all.device, dtype=torch.int32)

    # (b) b12x reference oracle over our packed cache -> PV (1,H,512)
    with torch.no_grad():
        pv_fp8 = sparse_mla_reference(
            q_all=q_last, kv_cache=cache, page_table_1=page_table,
            active_token_counts=active, sm_scale=SM_SCALE, v_head_dim=KV_LORA,
        ).float()                                                            # [1,H,512]

    # exact float32 absorbed attention for the LAST token (causal-equiv: attends all)
    Q_last = q_last.float()                                                  # [1,H,576]
    c_kv_f = c_kv.float()                                                    # [s,512]
    k_rope_f = k_rope.float()                                                # [s,64]
    K = torch.cat([c_kv_f, k_rope_f], dim=-1)                                # [s,576]
    scores = torch.matmul(Q_last, K.t()) * SM_SCALE                          # [1,H,s]
    attn = torch.softmax(scores, dim=-1)
    pv_exact = torch.matmul(attn, c_kv_f)                                    # [1,H,512]

    d_pv = (pv_exact - pv_fp8).abs()
    rel_pv = d_pv.mean().item() / (pv_exact.abs().mean().item() + 1e-9)

    # final output via the absorbed output projection, exact vs FP8
    pv_exact_h = pv_exact.transpose(0, 1)                                    # [H,1,512]
    pv_fp8_h = pv_fp8.transpose(0, 1)                                        # [H,1,512]
    out_exact = torch.einsum("hbd,hod->bo", pv_exact_h, W_out_abs)           # [1,6144]
    out_fp8 = torch.einsum("hbd,hod->bo", pv_fp8_h, W_out_abs)
    d_out = (out_exact - out_fp8).abs()
    rel_out = d_out.mean().item() / (out_exact.abs().mean().item() + 1e-9)

    print(f"(b) PV (b12x ref FP8) vs exact float32:  max|d|={d_pv.max().item():.3e}  "
          f"mean|d|={d_pv.mean().item():.3e}  rel={rel_pv:.3e}")
    print(f"    final output (PV@W_out_abs) FP8 vs exact: max|d|={d_out.max().item():.3e}  "
          f"mean|d|={d_out.mean().item():.3e}  rel={rel_out:.3e}")

    ok = bool(pack_match) and d_out.max().item() < 2e-1
    print("\nRESULT:", "PASS" if ok else "FAIL",
          "(pack byte-identical AND FP8 output rel err < 0.2)")


if __name__ == "__main__":
    main()
