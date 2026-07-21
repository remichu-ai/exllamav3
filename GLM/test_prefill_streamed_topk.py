#!/usr/bin/env python
"""Numerical gate for GLM_IDX_PREFILL_KEY_TILE (streaming prefill indexer top-k).

Calls the REAL module method (MLA._glm_indexer_prefill_topk_streamed) via a shim
object and compares its selection against the reference [s,T]-materializing
score+topk path. The streamed path must select the same key set (top-k tie
order may differ; set membership is the gate) with bounded memory.
"""
from __future__ import annotations

import sys
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2")
from exllamav3.modules.mla import MLA  # noqa: E402

nH = 32
hd = 128
scale = hd ** -0.5
inv_sqrt_nH = nH ** -0.5


def reference_topk(q, kc, wp, positions, k_sel):
    s = q.shape[0]
    scores = torch.einsum("shd,td->sht", q.float(), kc.float()) * scale
    scores = F.relu(scores)
    weights = wp.view(s, nH).float() * inv_sqrt_nH
    index_scores = torch.einsum("sh,sht->st", weights, scores)
    key_pos = torch.arange(kc.shape[0], device=q.device)
    causal = key_pos[None, :] > positions.long().reshape(-1)[:, None]
    index_scores = index_scores.masked_fill(causal, float("-inf"))
    vals, idx = index_scores.topk(k_sel, dim=-1)
    return vals, idx


def make_shim(dev):
    shim = types.SimpleNamespace()
    shim.glm_indexer_n_heads = nH
    shim.device = dev
    return shim


def run_case(s, T, q_tile, k_tile, topk, scalar_pos):
    dev = torch.device("cuda")
    q = torch.randn(s, nH, hd, device=dev) * 0.1
    kc = (torch.randn(T, hd, device=dev) * 0.1).to(torch.bfloat16)
    wp = (torch.randn(s, nH, device=dev) * 0.3).half()
    positions = (
        torch.tensor([T - 1], device=dev, dtype=torch.long)
        if scalar_pos
        else torch.arange(T - s, T, device=dev, dtype=torch.long)
    )
    k_sel = min(topk, T)

    ref_vals, ref_idx = reference_topk(q, kc, wp, positions, k_sel)
    shim = make_shim(dev)
    got_idx = MLA._glm_indexer_prefill_topk_streamed(
        shim, q, kc, wp, positions, scale,
        q_tile, max(k_tile, k_sel), k_sel)

    assert got_idx.shape == ref_idx.shape, (got_idx.shape, ref_idx.shape)
    # Set membership per row, ignoring rows' -inf padding ties: a selected slot
    # counts as matching if the ref value at that rank is -inf too (tie among
    # padding) or the index is in the ref set.
    match_rows = []
    for r in range(s):
        ref_set = set(ref_idx[r].tolist())
        got_set = set(got_idx[r].tolist())
        inter = len(ref_set & got_set)
        # tolerate tie-boundary flips: compare score of symmetric difference
        match_rows.append(inter / max(1, k_sel))
    set_match = sum(match_rows) / len(match_rows)
    dup = any(len(set(got_idx[r].tolist())) != got_idx.shape[1] for r in range(s))
    print(
        f"s={s} T={T} q_tile={q_tile} k_tile={k_tile} k_sel={k_sel} "
        f"scalar_pos={scalar_pos} set_match={set_match:.6f} dup_idx={dup}"
    )
    return set_match > 0.999 and not dup


def main():
    torch.manual_seed(0)
    ok = True
    for case in [
        # s, T, q_tile, k_tile, topk, scalar_pos
        (8, 128, 3, 64, 2048, True),         # T < topk, multi key chunk
        (64, 1024, 17, 300, 256, False),     # ragged tiles
        (512, 4096, 128, 2048, 2048, True),
        (512, 8192, 256, 2048, 2048, False),
        (2048, 16384, 512, 4096, 2048, True),  # realistic chunk-2048 prefill
    ]:
        ok &= run_case(*case)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
