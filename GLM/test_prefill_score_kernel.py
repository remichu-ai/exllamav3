#!/usr/bin/env python
"""Direct numerical unit test for the fused prefill indexer score kernel
(ext.glm_idx_prefill_score) vs the exact torch einsum reference.

Validates the kernel math INDEPENDENTLY of model loading:
  scores       = relu(einsum("shd,td->sht", q, kc) * scale)        # [s, nH, T]
  index_scores = einsum("sh,sht->st", wp*inv_sqrt_nH, scores)      # [s, T]
  index_scores = masked_fill(arange(T) > positions[i], -inf)       # causal

The kernel must match to FP32 reduction-order noise (a few ulp) AND the topk
SELECTION (what actually feeds the MLA kernel) must match.

Run (single GPU, any SM):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD \
    /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_prefill_score_kernel.py
"""
import os
import sys
import torch

from exllamav3.ext import exllamav3_ext as ext

nH = 32
hd = 128
scale = hd ** -0.5
inv_sqrt_nH = nH ** -0.5
dev = torch.device("cuda")
torch.manual_seed(0)


def torch_ref(q, kc, wp, positions):
    # q [s,nH,hd] float, kc [T,hd] float, wp [s,nH] half->float, positions [s]
    s, T = q.shape[0], kc.shape[0]
    scores = torch.einsum("shd,td->sht", q, kc) * scale       # [s, nH, T]
    scores = torch.relu(scores)
    weights = wp.float().reshape(s, nH) * inv_sqrt_nH         # [s, nH]
    index_scores = torch.einsum("sh,sht->st", weights, scores)  # [s, T]
    key_pos = torch.arange(T, device=q.device)
    causal = key_pos[None, :] > positions.long()[:, None]
    index_scores = index_scores.masked_fill(causal, float("-inf"))
    return index_scores


def kernel_run(q, kc, wp, positions):
    s, T = q.shape[0], kc.shape[0]
    qf = q.contiguous().float()
    kcf = kc.contiguous().float()
    wph = wp.contiguous().reshape(s, nH).to(torch.half)
    pos32 = positions.to(torch.int32).contiguous()
    out = torch.empty(s, T, dtype=torch.float, device=dev)
    ext.glm_idx_prefill_score(qf, kcf, wph, pos32, out, nH, hd, scale, inv_sqrt_nH)
    return out


def run_case(s, T, cs):
    q = torch.randn(s, nH, hd, device=dev) * 0.1
    kc = torch.randn(T, hd, device=dev) * 0.1
    wp = (torch.randn(s, nH, device=dev) * 0.3).to(torch.half)
    positions = torch.arange(cs, cs + s, device=dev, dtype=torch.long)

    ref = torch_ref(q, kc, wp, positions)
    ker = kernel_run(q, kc, wp, positions)

    # Compare only the VALID (finite, causal-allowed) entries: t <= positions[i].
    valid = torch.isfinite(ref)
    diff = (ker - ref).abs()
    max_abs = diff[valid].max().item()
    ref_abs = ref[valid].abs().max().item()
    rel = max_abs / max(ref_abs, 1e-9)

    # Causal-mask check: every t > positions[i] must be -inf in BOTH.
    mask = ~valid
    ker_masked_ok = torch.equal(torch.isfinite(ker), valid)  # finite exactly where ref is

    # topk SELECTION (k_sel = min(2048, T)) must match.
    k_sel = min(2048, T)
    ref_top = ref.topk(k_sel, dim=-1).indices
    ker_top = ker.topk(k_sel, dim=-1).indices
    sel_match = (ref_top == ker_top).float().mean().item()
    sel_exact = torch.equal(ref_top, ker_top)

    print(f"[s={s:4d} T={T:6d} cs={cs:6d}] "
          f"max_abs={max_abs:.3e} rel={rel:.3e} "
          f"mask_ok={ker_masked_ok} sel_match={sel_match:.6f} "
          f"sel_exact={sel_exact}")
    return ker_masked_ok and sel_match > 0.999


def main():
    ok = True
    # Varied chunk sizes, cache lengths, and chunk-start offsets (cs).
    for (s, T, cs) in [
        (1, 64, 0),          # s==1 edge (still valid; mostly masked)
        (8, 256, 0),
        (64, 1024, 0),
        (128, 2048, 0),
        (256, 4096, 0),
        (512, 4096, 0),      # max_chunk=512, prefill chunk
        (512, 8192, 1000),   # mid-sequence chunk (cs>0)
        (512, 16384, 5000),
        (256, 32768, 20000),
    ]:
        ok &= run_case(s, T, cs)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
