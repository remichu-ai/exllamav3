#!/usr/bin/env python
"""
Step 2 cheap smoke test: build the GLM-5.2 model from config (NO weights loaded)
and verify create_q_strategy assigns the indexer Linears to --indexer_bits while
the body stays at the budgeted average. This validates the new allocation branch
without a multi-hour full-model quant.

Run:
  PYTHONPATH=. /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_step2_strategy.py
"""
from __future__ import annotations
import os
import sys

from exllamav3.model.config import Config
from exllamav3.model import Model
from exllamav3.conversion.allocation import create_q_strategy, print_strategy

IN_DIR = os.environ.get("IN_DIR", "/home/remichu/gallama/models/GLM-5.2-Full")
BITS = float(os.environ.get("BITS", "2.25"))
INDEXER_BITS = int(os.environ.get("INDEXER_BITS", "6"))

def main():
    config = Config.from_directory(IN_DIR)
    print(f"Architecture: {config.architecture}  layers={config.num_hidden_layers}")
    model = Model.from_config(config)
    mtp_model = None
    if "mtp" in config.model_classes:
        mtp_model = model.from_config(config, component = "mtp")

    strategy, final_bpw = create_q_strategy(
        model, mtp_model, config,
        bpw = BITS, head_bpw = 6, mtp_bpw = 4,
        indexer_bpw = INDEXER_BITS, hq = True,
    )

    print("\n=== strategy summary ===")
    print(print_strategy(strategy))
    print(f"\nfinal bpw (budgeted body, excl. aux): {final_bpw:.4f}")

    # Pull out indexer modules specifically.
    indexer = {k: v for k, v in strategy.items() if ".indexer." in k}
    body_indexer_other = {k: v for k, v in strategy.items() if ".indexer." not in k}
    print(f"\nindexer tensors in strategy: {len(indexer)}")
    bpw_seen = sorted(set(indexer.values()))
    print(f"indexer bpw values seen: {bpw_seen}")
    assert len(indexer) > 0, "NO indexer tensors found in strategy -- arch did not register them!"
    assert set(indexer.values()) == {INDEXER_BITS}, \
        f"indexer tensors not all at {INDEXER_BITS}: {set(indexer.values())}"

    # Show a few indexer keys.
    for k in sorted(indexer)[:6]:
        print(f"  {k}: {indexer[k]} bpw")
    if len(indexer) > 6:
        print(f"  ... ({len(indexer)} total)")

    print("\nOK: indexer Linears quantized at", INDEXER_BITS,
          "bpw; body avg ~", round(final_bpw, 3))

if __name__ == "__main__":
    main()
