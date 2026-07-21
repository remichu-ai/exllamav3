#!/usr/bin/env python
"""
Numerical validation of the MLA module (Phase 1) against an independent
pure-PyTorch reference, using the REAL GLM-5.2 layer-0 weights.

Validates the MLA-specific wiring only (projection dims, kv_a 512/64 split,
kv_b 192/256 split, nope|rope concat order, head reshape, v extraction,
sm_scale, o_proj). RoPE is applied identically (via the shared exllamav3 RoPE
on the 64-dim subspace) for both paths so the comparison isolates the wiring;
RoPE itself is shared infra already exercised by glm4/cohere.

Run:
  CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python GLM/test_mla_numerical.py
"""
from __future__ import annotations
import os
import torch
import torch.nn.functional as F

from exllamav3.model.config import Config
from exllamav3.modules.mla import MLA
from exllamav3.util.rope import RopeSettings, RopeStyle, RoPE

FULL = "/home/remichu/gallama/models/GLM-5.2-Full"
LAYER = 0
DEV = "cuda"
EPS = 1e-5
ATOL = 5e-3  # fp16 attention comparison


def rmsnorm(x, w, eps):
    dt = x.dtype
    v = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(v + eps) * w.float()).to(dt)


def load_weights():
    import json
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
                    W[n] = f.get_tensor(k).to(DEV).half()
    return W


def reference_forward(x, W, rope: RoPE, H=64, nope=192, rope_d=64, vdim=256,
                      qlora=2048, kvlora=512):
    bsz, seq, _ = x.shape
    q_c = F.linear(x, W["q_a_proj"])
    q_c = rmsnorm(q_c, W["q_a_layernorm"], EPS)
    q = F.linear(q_c, W["q_b_proj"]).view(bsz, seq, H, nope + rope_d)
    q_nope, q_rope = q[..., :nope], q[..., nope:]

    kv_a = F.linear(x, W["kv_a_proj_with_mqa"])
    kv_c, k_rope = kv_a.split([kvlora, rope_d], dim=-1)
    kv_c = rmsnorm(kv_c, W["kv_a_layernorm"], EPS)
    kv = F.linear(kv_c, W["kv_b_proj"]).view(bsz, seq, H, nope + vdim)
    k_nope, v = kv[..., :nope], kv[..., nope:]

    if rope is not None:
        k_rope_h = k_rope.view(bsz, seq, 1, rope_d)
        q_rope, k_rope_h = rope.apply(q_rope, k_rope_h, 0, None, None)
        k_rope_h = k_rope_h.expand(-1, -1, H, -1)
    else:
        k_rope_h = k_rope.view(bsz, seq, 1, rope_d).expand(-1, -1, H, -1)

    q = torch.cat([q_nope, q_rope], dim=-1)
    k = torch.cat([k_nope, k_rope_h], dim=-1)

    sm_scale = (nope + rope_d) ** -0.5
    qh = q.transpose(1, 2).float()   # (b, H, seq, D)
    kh = k.transpose(1, 2).float()
    vh = v.transpose(1, 2).float()
    o = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=sm_scale)
    o = o.to(x.dtype).transpose(1, 2).reshape(bsz, seq, H * vdim)
    return F.linear(o, W["o_proj"])


def main():
    torch.manual_seed(0)
    W = load_weights()

    cfg = Config.from_directory(FULL)
    mla = MLA(
        config=cfg, key=f"model.layers.{LAYER}.self_attn", layer_idx=LAYER,
        hidden_size=cfg.hidden_size, num_heads=cfg.num_q_heads,
        qk_nope_head_dim=cfg.qk_nope_head_dim, qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim, q_lora_rank=cfg.q_lora_rank,
        kv_lora_rank=cfg.kv_lora_rank, rms_norm_eps=cfg.rms_norm_eps,
        rope_settings=cfg.rope_settings, out_dtype=torch.float,
    )
    mla.load(torch.device(DEV))

    # Shared RoPE for the reference (built from the same settings).
    rope = RoPE(torch.device(DEV), cfg.rope_settings)

    seq = 137  # odd length to stress any head/seq assumptions
    x = torch.randn(1, seq, cfg.hidden_size, device=DEV, dtype=torch.half) * 0.5

    with torch.no_grad():
        o_ref = reference_forward(x, W, rope).float()
        o_mod = mla.forward(x, {"attn_mode": "flash_attn_nc"}).float()

    assert o_ref.shape == o_mod.shape, (o_ref.shape, o_mod.shape)
    diff = (o_ref - o_mod).abs()
    print(f"output shape: {tuple(o_mod.shape)}")
    print(f"max abs diff : {diff.max().item():.6f}")
    print(f"mean abs diff: {diff.mean().item():.6f}")
    rel = diff.mean().item() / (o_ref.abs().mean().item() + 1e-9)
    print(f"rel mean diff: {rel:.6f}")

    # Sanity: RoPE must actually rotate. (a) ext.rope non-identity, and
    # (b) reference WITH rope must differ from reference WITHOUT rope for seq>1
    # (for seq==1 causal self-attention the output collapses to v, hiding rope).
    # Combined with module==ref_with_rope above, this proves the module uses rope.
    with torch.no_grad():
        qt = torch.randn(1, 4, 8, cfg.qk_rope_head_dim, device=DEV, dtype=torch.half)
        r0 = rope.apply(qt, None, 0)[0]
        r5 = rope.apply(qt, None, 5)[0]
        rope_direct_delta = (r0 - r5).abs().mean().item()

        xs = torch.randn(1, 8, cfg.hidden_size, device=DEV, dtype=torch.half) * 0.5
        o_mod_s = mla.forward(xs, {"attn_mode": "flash_attn_nc"}).float()
        o_ref_rope = reference_forward(xs, W, rope).float()
        o_ref_norope = reference_forward(xs, W, None).float()
        inherent = (o_ref_rope - o_ref_norope).abs().mean().item()
        mod_match = (o_mod_s - o_ref_rope).abs().max().item()
    print(f"rope direct (pos0 vs pos5, mean|Δ|): {rope_direct_delta:.6f}  (should be > 0)")
    print(f"inherent rope effect (ref rope vs no-rope, mean|Δ|): {inherent:.6f}  (should be > 0)")
    print(f"module vs ref_with_rope (seq=8, max|Δ|): {mod_match:.6f}  (should be tiny)")

    ok = (
        diff.max().item() < ATOL
        and rope_direct_delta > 1e-4
        and inherent > 1e-4
        and mod_match < ATOL
    )
    print("\nRESULT:", "PASS" if ok else "FAIL")
    mla.unload()


if __name__ == "__main__":
    main()
