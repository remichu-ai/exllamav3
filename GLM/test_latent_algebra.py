#!/usr/bin/env python
"""
Isolate the latent-MLA algebra against decompressed on layer-0 BF16 weights,
pure torch / float32, NO engine. This is the fastest way to debug the Phase 2.2
latent factoring (mirrors test_mla_absorbed.py). If this passes (~1e-5) the
algebra is right; the engine-level divergence is a dispatch/wiring bug.

Latent factoring under test:
  q = q_b(c_q)                          # fused q_b
  q_nope_abs = q_nope @ W_kvb_nope      # absorb kv_b-nape into Q (NOT a product)
  PV = attn(Q=[q_nope_abs|q_rope], K=[c_kv|k_rope], V=c_kv) * (256^-0.5)
  out_h = PV @ W_kvb_v                   # decompress V via kv_b-v (NOT a product)
  out  = o_proj(out_h)                   # fused o_proj
"""
from __future__ import annotations
import os
import json
import torch
import torch.nn.functional as F

FULL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
LAYER = 0
DEV = "cuda"
EPS = 1e-5

H = 64
NOPE = 192
ROPE_D = 64
QK_HEAD = NOPE + ROPE_D
V_DIM = 256
Q_LORA = 2048
KV_LORA = 512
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
                    W[n] = f.get_tensor(k).to(DEV).float()
    return W


def rmsnorm(x, w, eps):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps) * w


def rope_apply(x, sin, cos):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def make_rope_tables(seq, theta=8e6, device=DEV):
    inv = 1.0 / (theta ** (torch.arange(0, ROPE_D, 2, device=device).float() / ROPE_D))
    pos = torch.arange(seq, device=device).float()
    freqs = torch.outer(pos, inv)
    return torch.sin(freqs), torch.cos(freqs)


def decompressed_forward(x, W, sin, cos):
    bsz, seq, _ = x.shape
    c_q = rmsnorm(F.linear(x, W["q_a_proj"]), W["q_a_layernorm"], EPS)
    q = F.linear(c_q, W["q_b_proj"]).view(bsz, seq, H, QK_HEAD)
    q_nope, q_rope = q[..., :NOPE], q[..., NOPE:]
    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    c_kv, k_rope = kv_a.split([KV_LORA, ROPE_D], dim=-1)
    c_kv = rmsnorm(c_kv, W["kv_a_layernorm"], EPS)
    kv = F.linear(c_kv, W["kv_b_proj"]).view(bsz, seq, H, NOPE + V_DIM)
    k_nope, v = kv[..., :NOPE], kv[..., NOPE:]
    q_rope = rope_apply(q_rope, sin[None, :, None, :], cos[None, :, None, :])
    k_rope_h = rope_apply(k_rope.view(bsz, seq, 1, ROPE_D), sin[None, :, None, :], cos[None, :, None, :])
    k_rope_h = k_rope_h.expand(-1, -1, H, -1)
    q = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)
    k = torch.cat([k_nope, k_rope_h], dim=-1).transpose(1, 2)
    vh = v.transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k, vh, is_causal=True, scale=SM_SCALE)
    o = o.transpose(1, 2).reshape(bsz, seq, H * V_DIM)
    return F.linear(o, W["o_proj"])


def latent_forward(x, W, sin, cos):
    """Latent factoring: q_b/o_proj explicit, kv_b only as per-token wk_b/wv_b."""
    bsz, seq, _ = x.shape
    c_q = rmsnorm(F.linear(x, W["q_a_proj"]), W["q_a_layernorm"], EPS)
    q = F.linear(c_q, W["q_b_proj"]).view(bsz, seq, H, QK_HEAD)
    q_nope, q_rope = q[..., :NOPE], q[..., NOPE:]

    W_kvb = W["kv_b_proj"].view(H, NOPE + V_DIM, KV_LORA)   # [H,448,512]
    wk_b = W_kvb[:, :NOPE, :]                                # [H,192,512]
    wv_b = W_kvb[:, NOPE:, :]                                # [H,256,512]

    # absorb kv_b-nape into Q (per-token, NO product)
    q_nope_abs = torch.einsum("bshd,hde->bshe", q_nope, wk_b)   # [b,s,H,512]
    q_nope_abs = q_nope_abs.permute(0, 2, 1, 3)                 # [b,H,s,512]

    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    c_kv, k_rope = kv_a.split([KV_LORA, ROPE_D], dim=-1)
    c_kv = rmsnorm(c_kv, W["kv_a_layernorm"], EPS)
    q_rope = rope_apply(q_rope, sin[None, :, None, :], cos[None, :, None, :])
    k_rope_rot = rope_apply(k_rope.view(bsz, seq, 1, ROPE_D), sin[None, :, None, :], cos[None, :, None, :]).squeeze(2)   # [b,s,64] rotated
    q_rope = q_rope.permute(0, 2, 1, 3)                         # [b,H,s,64]
    Q = torch.cat([q_nope_abs, q_rope], dim=-1)                 # [b,H,s,576]
    latent = torch.cat([c_kv, k_rope_rot], dim=-1)              # [b,s,576]  (rotated k_rope)
    V = c_kv                                                    # [b,s,512]

    Qh = Q                                                       # [b,H,s,576]
    scores = torch.einsum("bhsd,btd->bhst", Qh, latent) * SM_SCALE   # [b,H,s,s]
    iq = torch.arange(seq, device=DEV).unsqueeze(1)
    ik = torch.arange(seq, device=DEV).unsqueeze(0)
    scores = scores + torch.where(ik <= iq, 0.0, float("-inf"))
    attn = torch.softmax(scores, dim=-1)                        # [b,H,s,s]
    PV = torch.einsum("bhst,btd->bhsd", attn, V)               # [b,H,s,512]
    out_h = torch.einsum("bhsd,hed->bhse", PV, wv_b)           # [b,H,s,256]
    out_h = out_h.transpose(1, 2).reshape(bsz, seq, H * V_DIM)
    return F.linear(out_h, W["o_proj"])


def main():
    torch.manual_seed(0)
    W = load_weights()
    for seq in (8, 137, 1024):
        sin, cos = make_rope_tables(seq)
        x = torch.randn(1, seq, 6144, device=DEV) * 0.5
        with torch.no_grad():
            o_dec = decompressed_forward(x, W, sin, cos)
            o_lat = latent_forward(x, W, sin, cos)
        d = (o_dec - o_lat).abs()
        rel = d.mean().item() / (o_dec.abs().mean().item() + 1e-9)
        print(f"seq={seq:5d}  max|d|={d.max().item():.3e}  mean|d|={d.mean().item():.3e}  rel={rel:.3e}")

    seq = 137
    sin, cos = make_rope_tables(seq)
    x = torch.randn(1, seq, 6144, device=DEV) * 0.5
    with torch.no_grad():
        d = (decompressed_forward(x, W, sin, cos) - latent_forward(x, W, sin, cos)).abs()
    ok = d.max().item() < 1e-2
    print(f"\nseq=137 max|d|={d.max().item():.3e}  (< 1e-2 required)")
    print("RESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
