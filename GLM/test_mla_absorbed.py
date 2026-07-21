#!/usr/bin/env python
"""
Phase 2.1 — Step 1: validate the MLA WEIGHT-ABSORPTION algebra on real GLM-5.2
layer-0 weights. Pure PyTorch, NO b12x, NO FP8 packing, full float32 — so the
comparison isolates the absorption math from BF16/FP8 rounding.

Absorption (derived & verified, see GLM/phase_2.1.md): instead of decompressing
per-head q_nope/k_nope/v, we fold kv_b into q_b (query side) and into o (output
side), and run attention over the 576-wide latent cache [c_kv(512) | k_rope(64)]
with the latent c_kv serving as V (v_head_dim = 512):

    B_h         = W_kvb_nope_h^T @ W_qb_nope_h       # 512x2048  (replaces q_b nope)
    W_out_abs_h = W_o_h        @ W_kvb_v_h            # 6144x512  (replaces o_proj)

    Q_nope_h = c_q @ B_h^T          ;  Q_rope_h = c_q @ W_qb_rope_h^T   # q_b rope slice
    Q_h = cat(Q_nope_h, Q_rope_h)                                          # 576
    PV_h = attn(Q_h, K=[c_kv|k_rope], V=c_kv, scale=256^-0.5)             # 512
    output = sum_h PV_h @ W_out_abs_h^T

The absorbed score Q_h . [c_kv|k_rope] == q_nope.k_nope + q_rope.k_rope (the
original), so sm_scale stays 256^-0.5. This must match the decompressed path.

Run (exl_glm on RTX 5090):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_mla_absorbed.py
"""
from __future__ import annotations
import os
import json
import torch
import torch.nn.functional as F

FULL = "/home/remichu/gallama/models/GLM-5.2-Full"
LAYER = 0
DEV = "cuda"
EPS = 1e-5

H = 64
NOPE = 192
ROPE_D = 64
QK_HEAD = NOPE + ROPE_D      # 256
V_DIM = 256
Q_LORA = 2048
KV_LORA = 512                # the latent dim
SM_SCALE = QK_HEAD ** -0.5


def load_weights():
    idx = json.load(open(os.path.join(FULL, "model.safetensors.index.json")))["weight_map"]
    names = ["q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa",
             "kv_a_layernorm", "kv_b_proj", "o_proj"]
    keys = {f"model.layers.{LAYER}.self_attn.{n}.weight": n for n in names}
    files = {idx[k] for k in keys}
    from safetensors import safe_open
    W = {}
    for fn in files:
        with safe_open(os.path.join(FULL, fn), framework="pt") as f:
            for k, n in keys.items():
                if k in f.keys():
                    W[n] = f.get_tensor(k).to(DEV).float()   # float32: isolate algebra
    return W


def rmsnorm(x, w, eps):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps) * w


def rope_apply(x, sin, cos):
    # GPTJ interleaved RoPE on the last dim (x: [..., d], sin/cos: [seq, d/2]).
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def make_rope_tables(seq, theta=8e6, device=DEV):
    inv = 1.0 / (theta ** (torch.arange(0, ROPE_D, 2, device=device).float() / ROPE_D))
    pos = torch.arange(seq, device=device).float()
    freqs = torch.outer(pos, inv)                      # [seq, 32]
    return torch.sin(freqs), torch.cos(freqs)          # each [seq, 32]


def decompressed_forward(x, W, sin, cos):
    """Phase-1 decompressed MLA, float32 (the oracle)."""
    bsz, seq, _ = x.shape
    c_q = rmsnorm(F.linear(x, W["q_a_proj"]), W["q_a_layernorm"], EPS)
    q = F.linear(c_q, W["q_b_proj"]).view(bsz, seq, H, QK_HEAD)
    q_nope, q_rope = q[..., :NOPE], q[..., NOPE:]

    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    c_kv, k_rope = kv_a.split([KV_LORA, ROPE_D], dim=-1)
    c_kv = rmsnorm(c_kv, W["kv_a_layernorm"], EPS)
    kv = F.linear(c_kv, W["kv_b_proj"]).view(bsz, seq, H, NOPE + V_DIM)
    k_nope, v = kv[..., :NOPE], kv[..., NOPE:]

    # interleaved RoPE on the 64-d rope subspace (q_rope: [b,s,H,64], k_rope: [b,s,64])
    q_rope = rope_apply(q_rope, sin[None, :, None, :], cos[None, :, None, :])
    k_rope_h = rope_apply(k_rope.view(bsz, seq, 1, ROPE_D), sin[None, :, None, :], cos[None, :, None, :])
    k_rope_h = k_rope_h.expand(-1, -1, H, -1)

    q = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)          # [b,H,s,256]
    k = torch.cat([k_nope, k_rope_h], dim=-1).transpose(1, 2)        # [b,H,s,256]
    vh = v.transpose(1, 2)                                            # [b,H,s,256]
    o = F.scaled_dot_product_attention(q, k, vh, is_causal=True, scale=SM_SCALE)
    o = o.transpose(1, 2).reshape(bsz, seq, H * V_DIM)
    return F.linear(o, W["o_proj"])


def build_absorbed_weights(W):
    """Precompute the two absorbed matrices per head."""
    W_qb = W["q_b_proj"].view(H, QK_HEAD, Q_LORA)          # [H,256,2048]
    W_kvb = W["kv_b_proj"].view(H, NOPE + V_DIM, KV_LORA)  # [H,448,512]
    W_o = W["o_proj"].view(6144, H, V_DIM)                 # [6144,H,256]  (o_proj: H*256 -> 6144)

    W_qb_nope = W_qb[:, :NOPE, :]        # [H,192,2048]
    W_qb_rope = W_qb[:, NOPE:, :]        # [H,64,2048]
    W_kvb_nope = W_kvb[:, :NOPE, :]      # [H,192,512]
    W_kvb_v = W_kvb[:, NOPE:, :]         # [H,256,512]
    W_o_h = W_o.permute(1, 0, 2)         # [H,6144,256]

    # B_h = W_kvb_nope_h^T @ W_qb_nope_h  -> [H,512,2048]
    B = torch.matmul(W_kvb_nope.transpose(1, 2), W_qb_nope)
    # W_out_abs_h = W_o_h @ W_kvb_v_h      -> [H,6144,512]
    W_out_abs = torch.matmul(W_o_h, W_kvb_v)
    return B, W_out_abs, W_qb_rope       # W_qb_rope stays [H,64,2048]


def absorbed_forward(x, W, B, W_out_abs, W_qb_rope, sin, cos):
    """Absorbed MLA, float32 (full-precision latent cache, NO FP8)."""
    bsz, seq, _ = x.shape
    c_q = rmsnorm(F.linear(x, W["q_a_proj"]), W["q_a_layernorm"], EPS)        # [b,s,2048]

    # absorbed query: Q_nope_h = c_q @ B_h^T  (per head)
    Q_nope = torch.einsum("bsd,hod->bhso", c_q, B)                            # [b,H,s,512]
    Q_rope = torch.einsum("bsd,hod->bhso", c_q, W_qb_rope)                    # [b,H,s,64]
    Q_rope = rope_apply(Q_rope.transpose(1, 2), sin[None, :, None, :], cos[None, :, None, :]).transpose(1, 2)

    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    c_kv, k_rope = kv_a.split([KV_LORA, ROPE_D], dim=-1)
    c_kv = rmsnorm(c_kv, W["kv_a_layernorm"], EPS)                            # [b,s,512]
    k_rope_h = rope_apply(k_rope.view(bsz, seq, 1, ROPE_D),
                          sin[None, :, None, :], cos[None, :, None, :]).expand(-1, -1, H, -1)

    Q = torch.cat([Q_nope, Q_rope], dim=-1)                                   # [b,H,s,576]
    K = torch.cat([c_kv.unsqueeze(1).expand(-1, H, -1, -1),                   # latent 512 shared over heads
                   k_rope_h.transpose(1, 2)], dim=-1)                         # [b,H,s,576]
    V = c_kv.unsqueeze(1).expand(-1, H, -1, -1)               # [b,H,s,512]  (latent = V)

    PV = F.scaled_dot_product_attention(Q, K, V, is_causal=True, scale=SM_SCALE)  # [b,H,s,512]
    PV = PV.permute(0, 2, 1, 3)                                               # [b,s,H,512]
    # output = sum_h PV_h @ W_out_abs_h^T
    out = torch.einsum("bshd,hod->bso", PV, W_out_abs)                        # [b,s,6144]
    return out


def main():
    torch.manual_seed(0)
    W = load_weights()
    B, W_out_abs, W_qb_rope = build_absorbed_weights(W)

    for seq in (8, 137, 1024):
        sin, cos = make_rope_tables(seq)
        x = torch.randn(1, seq, 6144, device=DEV) * 0.5
        with torch.no_grad():
            o_dec = decompressed_forward(x, W, sin, cos)
            o_abs = absorbed_forward(x, W, B, W_out_abs, W_qb_rope, sin, cos)
        assert o_dec.shape == o_abs.shape == (1, seq, 6144), (o_dec.shape, o_abs.shape)
        diff = (o_dec - o_abs).abs()
        rel = diff.mean().item() / (o_dec.abs().mean().item() + 1e-9)
        print(f"seq={seq:5d}  shape={tuple(o_dec.shape)}  "
              f"max|d|={diff.max().item():.3e}  mean|d|={diff.mean().item():.3e}  rel={rel:.3e}")

    # Pass bar: absorption algebra is exact up to float32 accumulation noise.
    seq = 137
    sin, cos = make_rope_tables(seq)
    x = torch.randn(1, seq, 6144, device=DEV) * 0.5
    with torch.no_grad():
        d = (decompressed_forward(x, W, sin, cos) - absorbed_forward(x, W, B, W_out_abs, W_qb_rope, sin, cos)).abs()
    ok = d.max().item() < 1e-2
    print(f"\nseq=137 max|d|={d.max().item():.3e}  (< 1e-2 required)")
    print("RESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
