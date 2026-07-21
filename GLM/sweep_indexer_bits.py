#!/usr/bin/env python
"""
GLM Phase 3 Step 2 — indexer bitrate sweep (K = 4/6/8) on the minimodel.

Directly answers: "is the DSA indexer bitrate-sensitive, or is 6bpw already
overkill?" Captures the indexer Hessians ONCE (one calibration forward through
the unquantized indexer-minimodel with GLM_DSA_SPARSE=1), then calls the
low-level GPTQ `quantize_exl3` on each tiny indexer linear at K=4/6/8 and reports
proxy_err (fraction of input-weighted quant error). No full convert run.

proxy_err = trace(E H E^T) / trace(W H W^T); ~1e-6 means near-lossless for that
tensor under its real input distribution. If even K=4 is ~1e-5, the indexer is
not bitrate-sensitive and 6bpw is safe (8 unnecessary).

Run:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python GLM/sweep_indexer_bits.py [-m <indexer_minimodel_dir>] [--rows N]
"""
from __future__ import annotations
import argparse
import os

# Must enable the indexer forward so its linears run during the calibration
# capture forward (forward_nc exercises them via _glm_indexer_capture_h).
os.environ.setdefault("GLM_DSA_SPARSE", "1")
os.environ.setdefault("GLM_MLA_ABSORBED", "0")

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Tokenizer
from exllamav3.modules.linear import Linear
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

MINI_IDX = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-idx"
DEV = "cuda:0"

CAL_PROMPTS = [
    "The quick brown fox jumps over the lazy dog. ",
    "In machine learning, attention is a mechanism that relates ",
    "The aurora borealis lights up the polar night sky as solar ",
    "She opened the ancient book and read the first line aloud: ",
    "Quantization reduces the precision of neural network weights ",
    "A journey of a thousand miles begins with a single step, and ",
    "The architecture of the cathedral combined gothic and romanesque ",
    "Data flows through the pipeline: ingest, transform, validate, ",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--ks", default="4,6,8")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    print(f"GPU: {torch.cuda.get_device_name()}")
    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    model.load(progressbar=True, device=DEV)
    tokenizer = Tokenizer.from_config(config)

    # Collect calibration input_ids (one row each).
    rows = min(args.rows, len(CAL_PROMPTS))
    id_list = [tokenizer.encode(p, encode_special_tokens=True)[0] for p in CAL_PROMPTS[:rows]]
    # Right-pad to equal length for batched embed; capture flattens batch anyway.
    maxlen = max(t.numel() for t in id_list)
    padded = torch.full((rows, maxlen), tokenizer.pad_token_id or 0, dtype=torch.long)
    for i, t in enumerate(id_list):
        padded[i, : t.numel()] = t
    input_ids = padded  # (rows, maxlen) CPU

    # One capture forward (batched; capture_H flattens batch via addmm_).
    capture_H: dict = {}
    params = {"attn_mode": "flash_attn_nc", "capture": capture_H, "input_ids": input_ids}
    emb = model.modules[0]
    block_dev = model.modules[model.first_block_idx].device
    with torch.no_grad():
        x = emb.forward(input_ids.to(emb.device), params)
        x = x.to(block_dev)
        for i in range(model.first_block_idx, model.last_kv_module_idx + 1):
            x = model.modules[i].forward(x, params)

    idx_qmaps = sorted({k for k in capture_H if "indexer" in k})
    print(f"\ncaptured indexer qmaps: {idx_qmaps}")
    for qm in idx_qmaps:
        print(f"  {qm}: count={capture_H[qm]['count']}, H={tuple(capture_H[qm]['H'].shape)}")

    # Gather the indexer Linears (walk the submodule tree; they are nested
    # under block.attn, not in the top-level model.modules list).
    def _walk(mod):
        for sm in mod.modules:
            yield sm
            yield from _walk(sm)
    indexer_linears = [
        m for m in _walk(model)
        if isinstance(m, Linear) and m.qmap and ".indexer." in m.key
    ]
    print(f"indexer linears to sweep: {len(indexer_linears)}")

    # Sweep.
    device = torch.device(DEV)
    results: dict[int, list[float]] = {k: [] for k in ks}
    with torch.no_grad():
        for lin in indexer_linears:
            qm = lin.qmap
            if qm not in capture_H:
                print(f"  !! no H for {lin.key} ({qm})")
                continue
            orig_weight = lin.inner.get_weight_tensor().float().to(device)  # (in, out)
            for k in ks:
                # finalize mutates H (H/=count, regularize) and caches L; deep-copy
                # so each K sees a fresh, identical Hessian.
                import copy
                h_copy = copy.deepcopy(capture_H[qm])
                h_copy["H"] = h_copy["H"].to(device)
                qa = {"K": k, "seed": 0, "devices": [DEV], "mcg": True,
                      "apply_out_scales": True}
                _, proxy_err, _ = quantize_exl3(
                    orig_weight.clone(), h_copy, qa,
                    return_weight_q=False, progress_str=None, verbose=False,
                )
                results[k].append(proxy_err)
            print(f"  {lin.key:55s} " +
                  "  ".join(f"K={k}:{results[k][-1]:.2e}" for k in ks))

    # Summary.
    print("\n" + "=" * 64)
    print(f"{'K':>4} | {'mean proxy_err':>16} | {'max':>12} | n")
    print("-" * 64)
    for k in ks:
        vals = results[k]
        mean = sum(vals) / len(vals) if vals else float("nan")
        mx = max(vals) if vals else float("nan")
        print(f"{k:>4} | {mean:>16.3e} | {mx:>12.3e} | {len(vals)}")
    print("=" * 64)
    print("proxy_err ~1e-6 => near-lossless for that tensor. If K=4 mean is already")
    print("<~1e-4, the indexer is NOT bitrate-sensitive: 6bpw is safe, 8 unnecessary.")

    try:
        for m in model.modules:
            m.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
