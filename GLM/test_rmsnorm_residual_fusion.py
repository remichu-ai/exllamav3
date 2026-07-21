#!/usr/bin/env python
"""
Correctness test for the upstream RMSNorm fused residual-in kernel (ddd9a99),
ported onto the GLM-5.2 branch.

Verifies that:
  ext.rms_norm_res_in(x, w, y, r, ...)   # fused: r += x; y = norm(r)
produces the same result as the unfused:
  r_ref = (r.float() + x.float()).half()  # fp32 add rounded to residual dtype
  y_ref = rms_norm(r_ref)

The kernel comment in norm.cu states the add is "rounded to the residual dtype
so the result matches an unfused add", so the fp32-then-half reference is the
correct one (NOT torch's native half `r + x`, which accumulates in half).

Run:
  PYTHONPATH=/path/to/exllamav3 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_rmsnorm_residual_fusion.py
"""
from __future__ import annotations
from pathlib import Path
import sys
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exllamav3.modules.rmsnorm import RMSNorm
from exllamav3.ext import exllamav3_ext as ext

torch.manual_seed(0)
DEV = torch.device("cuda:0")
HIDDEN = 6144          # GLM-5.2 hidden_size
EPS = 1e-6             # GLM rms_norm_eps


def make_norm(dim, dev, eps=EPS, out_dtype=torch.half):
    n = RMSNorm(config=None, key="t", rms_norm_eps=eps, out_dtype=out_dtype)
    n.weight = nn.Parameter(torch.empty(dim, dtype=torch.half, device=dev).uniform_(-0.5, 0.5), requires_grad=False)
    n.device = dev
    return n


def unfused_norm(norm, r_ref, y_attn, out_dtype=torch.half):
    """Reference: fp32 add rounded to half, then ext rms_norm (no residual_in)."""
    # fp32 add rounded to the residual dtype (matches the fused kernel's add_resid_in)
    r_added = (r_ref.float() + y_attn.float()).to(r_ref.dtype)
    y_out = torch.empty_like(r_added, dtype=out_dtype)
    ext.rms_norm(
        r_added,
        norm.weight,
        y_out,
        norm.rms_norm_eps,
        norm.constant_bias,
        norm.constant_scale,
        norm.span_heads,
        False,  # add_residual
    )
    return r_added, y_out


def fused_norm(norm, r_in, y_attn, out_dtype=torch.half):
    """Fused path under test: copies r_in, calls rms_norm_res_in."""
    r_copy = r_in.clone()
    y_out = torch.empty_like(y_attn, dtype=out_dtype)
    ext.rms_norm_res_in(
        y_attn,
        norm.weight,
        y_out,
        r_copy,
        norm.rms_norm_eps,
        norm.constant_bias,
        norm.constant_scale,
    )
    return r_copy, y_out


def report(name, r_fused, y_fused, r_ref, y_ref):
    rd = (r_fused.float() - r_ref.float()).abs()
    yd = (y_fused.float() - y_ref.float()).abs()
    r_exact = torch.equal(r_fused, r_ref)
    print(f"  [{name}]")
    print(f"     residual: max_abs={rd.max():.3e}  mean_abs={rd.mean():.3e}  exact_eq={r_exact}")
    print(f"     output  : max_abs={yd.max():.3e}  mean_abs={yd.mean():.3e}")
    # The fused add is fp32-then-half, exactly the reference, so residual should be bit-exact.
    ok_r = r_exact
    # Output: norm of an identical residual must match to fp16 rounding.
    ok_y = yd.max().item() < 1e-3
    print(f"     PASS={ok_r and ok_y}  (residual_exact={ok_r}, output_close={ok_y})")
    return ok_r and ok_y


def main():
    print(f"torch {torch.__version__}, dev {DEV}")
    print(f"ext.rms_norm_res_in present: {hasattr(ext, 'rms_norm_res_in')}")
    assert hasattr(ext, "rms_norm_res_in"), "rms_norm_res_in missing from extension!"

    all_ok = True

    # --- can_fuse_residual sanity (GLM case: hidden 6144, not span_heads, half) ---
    norm = make_norm(HIDDEN, DEV)
    x_probe = torch.zeros(4, HIDDEN, dtype=torch.half, device=DEV)
    y_probe = torch.zeros(4, HIDDEN, dtype=torch.half, device=DEV)
    fuse = norm.can_fuse_residual(x_probe, y_probe)
    print(f"\ncan_fuse_residual(half, hidden={HIDDEN}): {fuse}  (expect True)")
    assert fuse, "can_fuse_residual should be True for GLM half/6144"
    # float input should also fuse
    fuse_f = norm.can_fuse_residual(x_probe.float(), y_probe.float())
    print(f"can_fuse_residual(float, hidden={HIDDEN}): {fuse_f}  (expect True)")
    assert fuse_f
    x_noncontig = torch.zeros(4, HIDDEN * 2, dtype=torch.half, device=DEV)[:, ::2]
    y_noncontig = torch.zeros(4, HIDDEN * 2, dtype=torch.half, device=DEV)[:, ::2]
    assert not x_noncontig.is_contiguous()
    assert not y_noncontig.is_contiguous()
    fuse_x_nc = norm.can_fuse_residual(x_noncontig, y_probe)
    fuse_y_nc = norm.can_fuse_residual(x_probe, y_noncontig)
    print(f"can_fuse_residual(noncontiguous x): {fuse_x_nc}  (expect False)")
    print(f"can_fuse_residual(noncontiguous y): {fuse_y_nc}  (expect False)")
    assert not fuse_x_nc
    assert not fuse_y_nc

    # --- Case 1: GLM decode bsz=1, half residual + half attn output ---
    print("\n=== Case 1: bsz=1 half (GLM decode shape [1, 6144]) ===")
    norm = make_norm(HIDDEN, DEV)
    r = torch.randn(1, HIDDEN, dtype=torch.half, device=DEV) * 0.5
    y = torch.randn(1, HIDDEN, dtype=torch.half, device=DEV) * 0.5
    r_ref, y_ref = unfused_norm(norm, r, y)
    r_f, y_f = fused_norm(norm, r, y)
    all_ok &= report("bsz1-half", r_f, y_f, r_ref, y_ref)

    # --- Case 2: prefill multi-row [128, 6144] half ---
    print("\n=== Case 2: prefill [128, 6144] half ===")
    r = torch.randn(128, HIDDEN, dtype=torch.half, device=DEV) * 0.5
    y = torch.randn(128, HIDDEN, dtype=torch.half, device=DEV) * 0.5
    r_ref, y_ref = unfused_norm(norm, r, y)
    r_f, y_f = fused_norm(norm, r, y)
    all_ok &= report("prefill-128-half", r_f, y_f, r_ref, y_ref)

    # --- Case 3: float residual (GLM prefill may carry float residual) ---
    print("\n=== Case 3: [64, 6144] float residual + float attn out ===")
    norm_f = make_norm(HIDDEN, DEV, out_dtype=torch.half)
    r = torch.randn(64, HIDDEN, dtype=torch.float, device=DEV) * 0.5
    y = torch.randn(64, HIDDEN, dtype=torch.float, device=DEV) * 0.5
    r_ref, y_ref = unfused_norm(norm_f, r, y)
    r_f, y_f = fused_norm(norm_f, r, y)
    all_ok &= report("float-residual", r_f, y_f, r_ref, y_ref)

    # --- Case 4: low-dim block-size path (dim < NUM_THREADS*4) e.g. q_lora=2048 ---
    print("\n=== Case 4: low-dim [4, 2048] half (indexer/q-lora scale, single-thread path) ===")
    norm_s = make_norm(2048, DEV)
    r = torch.randn(4, 2048, dtype=torch.half, device=DEV) * 0.5
    y = torch.randn(4, 2048, dtype=torch.half, device=DEV) * 0.5
    r_ref, y_ref = unfused_norm(norm_s, r, y)
    r_f, y_f = fused_norm(norm_s, r, y)
    all_ok &= report("lowdim-2048", r_f, y_f, r_ref, y_ref)

    # --- Case 5: odd-row prefill (non-contiguous-ish shapes) [97, 6144] ---
    print("\n=== Case 5: odd-rows [97, 6144] half ===")
    r = torch.randn(97, HIDDEN, dtype=torch.half, device=DEV) * 0.5
    y = torch.randn(97, HIDDEN, dtype=torch.half, device=DEV) * 0.5
    r_ref, y_ref = unfused_norm(norm, r, y)
    r_f, y_f = fused_norm(norm, r, y)
    all_ok &= report("odd-rows-97", r_f, y_f, r_ref, y_ref)

    print("\n" + "=" * 50)
    print("OVERALL:", "ALL PASS ✓" if all_ok else "FAILURES ✗")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
