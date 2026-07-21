#!/usr/bin/env python
"""Numerical gate for GLM_IDX_PREFILL_QUERY_TILE.

This checks the exact torch/cuBLAS prefill indexer score math when the query
dimension is split into smaller tiles. The tiled path must match the current
reference, including GLM's scalar-position broadcast during chunked prefill.
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

nH = 32
hd = 128
scale = hd ** -0.5
inv_sqrt_nH = nH ** -0.5


def reference(q, kc, wp, positions):
    s = q.shape[0]
    scores = torch.einsum("shd,td->sht", q.float(), kc.float()) * scale
    scores = F.relu(scores)
    weights = wp.view(s, nH).float() * inv_sqrt_nH
    index_scores = torch.einsum("sh,sht->st", weights, scores)
    key_pos = torch.arange(kc.shape[0], device=q.device)
    causal = key_pos[None, :] > positions.long()[:, None]
    return index_scores.masked_fill(causal, float("-inf"))


def tiled(q, kc, wp, positions, tile):
    s, T = q.shape[0], kc.shape[0]
    out = torch.empty(s, T, dtype=torch.float, device=q.device)
    key_pos = torch.arange(T, device=q.device)
    pos_flat = positions.long().reshape(-1)
    weights_all = wp.view(s, nH).float() * inv_sqrt_nH

    for qs in range(0, s, tile):
        qe = min(qs + tile, s)
        scores = torch.einsum("shd,td->sht", q[qs:qe].float(), kc.float()) * scale
        scores = F.relu(scores)
        index_scores = torch.einsum("sh,sht->st", weights_all[qs:qe], scores)
        if pos_flat.numel() == 1:
            pos_tile = pos_flat
        else:
            pos_tile = pos_flat[qs:qe]
        causal = key_pos[None, :] > pos_tile[:, None]
        out[qs:qe] = index_scores.masked_fill(causal, float("-inf"))

    return out


def run_case(s, T, tile, scalar_pos):
    dev = torch.device("cuda")
    q = torch.randn(s, nH, hd, device=dev) * 0.1
    kc = torch.randn(T, hd, device=dev) * 0.1
    wp = (torch.randn(s, nH, device=dev) * 0.3).half()
    positions = (
        torch.tensor([T // 2], device=dev, dtype=torch.long)
        if scalar_pos
        else torch.arange(T // 3, T // 3 + s, device=dev, dtype=torch.long)
    )

    ref = reference(q, kc, wp, positions)
    got = tiled(q, kc, wp, positions, tile)
    finite = torch.isfinite(ref)
    mask_ok = torch.equal(torch.isfinite(got), finite)
    max_abs = (got - ref).abs()[finite].max().item() if finite.any() else 0.0
    topk = min(2048, T)
    ref_idx = ref.topk(topk, dim=-1).indices
    got_idx = got.topk(topk, dim=-1).indices
    idx_order = (ref_idx == got_idx).float().mean().item()
    idx_set = torch.isin(ref_idx, got_idx).float().mean().item()
    print(
        f"s={s} T={T} tile={tile} scalar_pos={scalar_pos} "
        f"max_abs={max_abs:.3e} mask_ok={mask_ok} "
        f"topk_order={idx_order:.6f} topk_set={idx_set:.6f}"
    )
    return mask_ok and max_abs < 1e-7 and idx_set > 0.999


def main():
    torch.manual_seed(0)
    ok = True
    for case in [
        (8, 128, 3, True),
        (64, 1024, 17, False),
        (513, 4096, 128, True),
        (768, 8192, 256, False),
    ]:
        ok &= run_case(*case)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
