#!/usr/bin/env python
"""
Build a 10-layer GLM-5.2 medium speed-iteration model from an existing EXL3 quant.

Unlike build_glm5_2_minimodel.py (which copies contiguous layers 0..3), this
script copies NON-CONTIGUOUS source layers and rewrites the layer index in every
tensor key so the result is a standalone, valid 10-layer model.

This is a SPEED-ITERATION fixture only -- not a correctness oracle. It exists so
per-layer / per-token optimizations can be sanity-checked for directionality
before committing to a full-model benchmark.

Layer-selection design (see GLM/TOP3_SPEED_IDEAS_IMPLEMENTATION_PLAN.md Step 0):

    target 0 <- source 0    dense,  full indexer   (dense startup)
    target 1 <- source 1    dense,  full indexer   (dense startup)
    target 2 <- source 2    dense,  full indexer   (group head)
    target 3 <- source 3    sparse, shared indexer (dense->MoE transition, reuses 2)
    target 4 <- source 6    sparse, full indexer   (early MoE group head)
    target 5 <- source 7    sparse, shared indexer (reuses 6)
    target 6 <- source 38   sparse, full indexer   (mid MoE group head)
    target 7 <- source 39   sparse, shared indexer (reuses 38)
    target 8 <- source 70   sparse, full indexer   (late MoE group head)
    target 9 <- source 71   sparse, shared indexer (reuses 70)

Dependency rule honored: every "shared" indexer layer reuses the most-recent
preceding "full" layer's published top-k, and that full layer is always selected
and precedes it in the target ordering. Indexer tensors (carried only by "full"
layers in the source) are kept so the DSA sparse path is exercisable.

Usage:
  python GLM/build_glm5_2_medium10_from_exl3.py [--src SRC] [--dst DST] [--shard-gb N]

Defaults:
  --src  /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
  --dst  /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10
"""
from __future__ import annotations
import argparse
import json
import os
import re
import shutil

from safetensors import safe_open
from safetensors.torch import save_file


# source layer -> target layer
SRC_TO_TGT = {0: 0, 1: 1, 2: 2, 3: 3, 6: 4, 7: 5, 38: 6, 39: 7, 70: 8, 71: 9}
KEEP_SRC = sorted(SRC_TO_TGT)

# A key is "global" if it is not a per-layer tensor. This is robust to both the
# BF16 source (lm_head.weight) and the EXL3 quant (lm_head sharded into
# lm_head.mcg/suh/svh/trellis): any key not under model.layers.{N}. is kept as-is.
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.*)$")


def map_key(key: str):
    """Return (is_target, remapped_key). Global keys pass through unchanged."""
    m = LAYER_RE.match(key)
    if not m:
        return True, key  # global key (embed_tokens, norm, lm_head.*, ...)
    if not m:
        return False, key
    src = int(m.group(1))
    if src not in SRC_TO_TGT:
        return False, key
    return True, f"model.layers.{SRC_TO_TGT[src]}.{m.group(2)}"


def rewrite_config(src_cfg: dict) -> dict:
    cfg = dict(src_cfg)
    cfg["num_hidden_layers"] = len(KEEP_SRC)
    # Rebuild per-layer type lists in TARGET order from the SOURCE lists.
    for k in ("mlp_layer_types", "indexer_types"):
        if k in cfg and isinstance(cfg[k], list):
            cfg[k] = [cfg[k][s] for s in KEEP_SRC]
    # first_k_dense_replace stays 3 (targets 0,1,2 are dense).
    # MTP layer is dropped; keep the field honest but unused by the arch.
    if "num_nextn_predict_layers" in cfg:
        cfg["num_nextn_predict_layers"] = 0
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0")
    ap.add_argument("--dst", default="/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10")
    ap.add_argument("--shard-gb", type=float, default=5.0)
    args = ap.parse_args()

    src, dst = args.src, args.dst
    shard_bytes = int(args.shard_gb * 1024**3)
    os.makedirs(dst, exist_ok=True)

    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        src_cfg = json.load(f)
    cfg = rewrite_config(src_cfg)
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote config.json (num_hidden_layers={cfg['num_hidden_layers']})")
    print(f"  mlp_layer_types  = {cfg['mlp_layer_types']}")
    print(f"  indexer_types    = {cfg['indexer_types']}")

    # Copy tokenizer + aux files so the load pipeline works.
    for fname in ("tokenizer.json", "tokenizer_config.json",
                  "chat_template.jinja", "generation_config.json"):
        sp = os.path.join(src, fname)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(dst, fname))
            print(f"Copied {fname}")

    with open(os.path.join(src, "model.safetensors.index.json"), encoding="utf-8") as f:
        index = json.load(f)
    weight_map = index["weight_map"]

    # Build target key set with remapping. Detect collisions defensively.
    target_keys = {}
    for k in weight_map:
        keep, rk = map_key(k)
        if keep:
            if rk in target_keys:
                raise RuntimeError(f"Remap collision on target key {rk} "
                                   f"(from {k} and {target_keys[rk]})")
            target_keys[rk] = k
    print(f"Target tensor count: {len(target_keys)}")

    # Order source shard files as they appear in the original index.
    src_files = sorted(set(weight_map[k] for k in target_keys.values()),
                       key=lambda fn: [int(x) if x.isdigit() else x
                                       for x in re.split(r"(\d+)", fn)])

    shard_idx = 0
    cur = {}
    cur_bytes = 0
    out_index = {}
    kept = 0

    def flush():
        nonlocal shard_idx, cur, cur_bytes
        if not cur:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}-of-XXXXX.safetensors"
        path = os.path.join(dst, fname)
        save_file(cur, path, metadata={"format": "pt"})
        for k in cur:
            out_index[k] = fname
        print(f"  wrote {fname}: {len(cur)} tensors, {cur_bytes / 1024**3:.2f} GiB")
        cur = {}
        cur_bytes = 0

    for sfn in src_files:
        spath = os.path.join(src, sfn)
        with safe_open(spath, framework="pt") as f:
            # f.keys() are original (source) keys; find which we keep, remap on save.
            file_keys = [k for k in f.keys() if k in target_keys.values()]
            for k in file_keys:
                rk = k  # default
                # invert for this key
                keep, mapped = map_key(k)
                rk = mapped
                t = f.get_tensor(k)
                cur[rk] = t
                cur_bytes += t.numel() * t.element_size()
                kept += 1
                if cur_bytes >= shard_bytes:
                    flush()
    flush()

    # Rename shards to reflect the real total, rebuild the index.
    total = shard_idx
    rename_map = {}
    for i in range(1, total + 1):
        old = f"model-{i:05d}-of-XXXXX.safetensors"
        new = f"model-{i:05d}-of-{total:05d}.safetensors"
        if old != new:
            os.rename(os.path.join(dst, old), os.path.join(dst, new))
            rename_map[old] = new
    out_index = {k: rename_map.get(v, v) for k, v in out_index.items()}

    index_out = {
        "metadata": {"total_size": sum(
            os.path.getsize(os.path.join(dst, v)) for v in set(out_index.values())
        )},
        "weight_map": out_index,
    }
    with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(index_out, f, indent=2)
        f.write("\n")

    print(f"\nDone. {kept} tensors across {total} shard(s) -> {dst}")
    print("Layer map (target <- source): " +
          ", ".join(f"{SRC_TO_TGT[s]}<-{s}" for s in KEEP_SRC))


if __name__ == "__main__":
    main()
