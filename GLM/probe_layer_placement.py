#!/usr/bin/env python
"""
Print the exact inner-layer -> CUDA-device map produced by an autosplit load.
Used to derive an exact-placement segment-topology YAML so reference benchmark
numbers do not move when reserve / free-VRAM / visible-GPUs change.

Run:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/probe_layer_placement.py \
    --reserve 16,16,5,2,2
"""
from __future__ import annotations
import argparse
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="",
                    help="If set, load with segment_topology_yaml instead of bare autosplit.")
    args = ap.parse_args()
    reserve = ([float(x) for x in args.reserve.split(",")]
               if "," in args.reserve else float(args.reserve))

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    load_kwargs = dict(progressbar=False, autosplit_no_forward=True,
                       reserve_per_device=reserve)
    if args.placement_yaml:
        # A segment topology with `kind: tp` segments needs tensor_p=True to
        # enter the segmented/TP loader path (see model.load_gen).
        load_kwargs["segment_topology_yaml"] = args.placement_yaml
        load_kwargs["tensor_p"] = True
    model.load(**load_kwargs)

    # Map each module index -> device. We want inner transformer layers.
    # modules list = [embed, layer0..layer77, norm, lm_head] for GLM-5.2 (MTP skipped).
    from exllamav3.modules.transformer import TransformerBlock
    layer_rows = []
    for idx, m in enumerate(model.modules):
        dev = m.device.index if (m.device is not None and m.device.type == "cuda") else None
        is_mla = isinstance(m, MLA)
        # Inner transformer layers are Block modules; identify by class name containing Block
        cls = m.__class__.__name__
        if cls == "TransformerBlock":
            layer_rows.append((idx, dev, is_mla))
    print("active_devices:", model.active_devices)
    print(f"{'mod_idx':>7} {'cuda_dev':>8} {'is_mla':>6}")
    runs = []  # (device, first_inner_idx, last_inner_idx+1)
    for idx, dev, is_mla in layer_rows:
        print(f"{idx:>7} {str(dev):>8} {str(is_mla):>6}")
        if not runs or runs[-1][0] != dev:
            runs.append([dev, idx, idx + 1])
        else:
            runs[-1][2] = idx + 1
    print("\n# contiguous inner-layer ranges by device (mod_idx [start,end)):")
    for dev, lo, hi in runs:
        print(f"  device {dev}: modules [{lo}, {hi})")

    # Also report non-layer globals (embed/norm/lm_head) device
    print("\n# globals:")
    for idx, m in enumerate(model.modules):
        cls = m.__class__.__name__
        if cls != "TransformerBlock":
            dev = m.device.index if (m.device is not None and m.device.type == "cuda") else None
            print(f"  mod_idx {idx} {cls} -> cuda:{dev}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
