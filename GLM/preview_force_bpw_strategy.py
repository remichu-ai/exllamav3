#!/usr/bin/env python
"""Preview the GLM quantization strategy with GLM_FORCE_BPW_GROUPS applied.

CPU-only: builds the module tree from config.json (no weights loaded, no GPU).
Prints the per-bpw tensor breakdown and an estimated quantized size, so we can
confirm the group override classifies tensors correctly (attn/shared/dense -> 8,
MoE -> base) BEFORE launching a real multi-hour quant.

Usage:
  BITS=4.0 GLM_FORCE_BPW_GROUPS="8:attn,shared,dense" \
    /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/preview_force_bpw_strategy.py
"""
import os
import sys

REPO = "/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2"
sys.path.insert(0, REPO)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("GLM_MLA_ABSORBED", "0")
os.environ.setdefault("GLM_DSA_SPARSE", "1")
os.environ.setdefault("GLM_FORCE_BPW_GROUPS", "8:attn,shared,dense")

IN_DIR = os.environ.get("IN_DIR", "/home/remichu/gallama/models/GLM-5.2-Full")
BITS = float(os.environ.get("BITS", "4.0"))
HEAD_BITS = int(os.environ.get("HEAD_BITS", "8"))
MTP_BITS = int(os.environ.get("MTP_BITS", "8"))
INDEXER_BITS = int(os.environ.get("INDEXER_BITS", "6"))

from exllamav3 import Config, Model
from exllamav3.conversion.allocation import create_q_strategy, print_strategy

config = Config.from_directory(IN_DIR)
model = Model.from_config(config)
mtp_model = model.from_config(config, component="mtp") if "mtp" in config.model_classes else None

print(f"architecture : {config.architecture}")
print(f"layers       : {config.num_hidden_layers}  (dense {config.first_k_dense_replace}, moe {config.num_hidden_layers - config.first_k_dense_replace})")
print(f"target bits  : {BITS}  head {HEAD_BITS}  indexer {INDEXER_BITS}  mtp {MTP_BITS}")
print(f"GLM_FORCE_BPW_GROUPS = {os.environ['GLM_FORCE_BPW_GROUPS']}")
print()

strategy, final_bpw = create_q_strategy(
    model, mtp_model, config, BITS,
    head_bpw=HEAD_BITS, mtp_bpw=MTP_BITS, indexer_bpw=INDEXER_BITS, hq=True,
)

print(f"\nbits-bucket avg bpw (excl head/indexer/mtp): {final_bpw:.3f}\n")
print("=== strategy breakdown (tensor key pattern -> count per bpw) ===")
print(print_strategy(strategy))
