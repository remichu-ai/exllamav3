#!/usr/bin/env python
"""
End-to-end no-cache forward through the full 4-layer GLM-5.2 minimodel
(MLA attention + dense MLP on layers 0-2 + MoE on layer 3), using the exact
flash_attn_nc path that quantization calibration runs.

Confirms: extracted weights load, MoE routing runs, no NaN/Inf, and greedy
output is non-degenerate on the unquantized minimodel (baseline before quant).

  CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=<worktree> python GLM/test_minimodel_forward.py
"""
from __future__ import annotations
import os
import torch

from exllamav3.model.config import Config
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel

MINI = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
DEV = "cuda"


def main():
    cfg = Config.from_directory(MINI)
    print(f"config: {cfg.architecture}, layers={cfg.num_hidden_layers}, "
          f"first_k_dense_replace={cfg.first_k_dense_replace}")
    assert cfg.num_hidden_layers == 4
    model = GlmMoeDsaModel(cfg)
    device = torch.device(DEV)

    print("loading modules to", device, "...")
    for m in model.modules:
        m.load(device)
    cfg.stc.close()

    # Fixed prompt (arbitrary valid token ids; minimodel output is nonsensical
    # by design but should be non-degenerate).
    torch.manual_seed(1)
    seq = 64
    input_ids = torch.randint(0, cfg.vocab_size, (1, seq), device=device)
    params = {"attn_mode": "flash_attn_nc", "input_ids": input_ids}

    with torch.no_grad():
        x = model.modules[0].forward(input_ids, params)          # embed
        for i in range(model.first_block_idx, model.last_kv_module_idx + 1):
            x = model.modules[i].forward(x, params)              # blocks
        x = model.modules[model.last_kv_module_idx + 1].forward(x, params)  # final norm
        logits = model.modules[model.logit_layer_idx].forward(x, params)    # lm_head

    assert logits.shape == (1, seq, cfg.vocab_size), logits.shape
    n_nan = torch.isnan(logits).sum().item()
    n_inf = torch.isinf(logits).sum().item()
    print(f"logits: {tuple(logits.shape)}  nan={n_nan}  inf={n_inf}")

    # Greedy argmax of next-token logits at each position -> simple degeneracy check.
    nxt = logits[0, -1].argmax().item()
    print(f"next-token argmax (last pos): {nxt}")
    greedy = logits[0].argmax(-1).tolist()
    n_unique = len(set(greedy))
    print(f"greedy argmax over {seq} positions: {len(set(greedy))} unique tokens")
    print("sample:", greedy[:12])

    for m in model.modules:
        m.unload()

    ok = n_nan == 0 and n_inf == 0 and n_unique > 1
    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
