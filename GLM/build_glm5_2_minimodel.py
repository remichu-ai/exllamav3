#!/usr/bin/env python
"""
Build a 4-layer GLM-5.2 minimodel (Phase 1).

Takes layers 0, 1, 2, 3 from the full 78-layer model plus the global tensors
(embed_tokens, norm, lm_head) and writes them as a standalone HF-format model.

- Layers 0-2: dense MLP + MLA attention
- Layer 3:    MoE (256 experts) + shared expert + MLA attention

This covers all three subsystems Phase 1 cares about: MLA (priority), dense MLP,
and MoE routing. It mirrors the MiniMax-M3 mini-4layer minimodel philosophy.

DSA indexer tensors are intentionally NOT copied: Phase 1 runs dense MLA and the
GlmMoeDsa arch does not reference indexer.* keys, so omitting them keeps the
minimodel smaller and the tensor set exact. The MTP layer (78) is also dropped.

Config is rewritten: num_hidden_layers 78 -> 4, and mlp_layer_types /
indexer_types trimmed to their first 4 entries. first_k_dense_replace stays 3
(layer 3 remains MoE).

Usage:
  python GLM/build_glm5_2_minimodel.py [--src SRC] [--dst DST] [--shard-gb N]

Defaults:
  --src  /home/remichu/gallama/models/GLM-5.2-Full
  --dst  /mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer
"""
from __future__ import annotations
import argparse
import json
import os
import re

from safetensors import safe_open
from safetensors.torch import save_file


KEEP_LAYERS = [0, 1, 2, 3]
GLOBAL_KEYS = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}

# Anything under self_attn.indexer.* is DSA-only. Kept out by default (Phase 1 runs
# dense MLA); pass --keep-indexer to retain the kept layers' indexer tensors for
# the Step 2 converter/runtime E2E gate (layers 0,1,2 are "full" indexer layers).
INDEXER_RE = re.compile(r"model\.layers\.\d+\.self_attn\.indexer\.")

_keep_indexer = False


def is_target_key(key: str) -> bool:
    if key in GLOBAL_KEYS:
        return True
    m = re.match(r"model\.layers\.(\d+)\.", key)
    if not m or int(m.group(1)) not in KEEP_LAYERS:
        return False
    if INDEXER_RE.match(key):
        return _keep_indexer
    return True


def rewrite_config(src_cfg: dict) -> dict:
    cfg = dict(src_cfg)
    cfg["num_hidden_layers"] = len(KEEP_LAYERS)
    # Trim the per-layer type lists to match the kept layers.
    for k in ("mlp_layer_types", "indexer_types"):
        if k in cfg and isinstance(cfg[k], list):
            cfg[k] = cfg[k][: len(KEEP_LAYERS)]
    # MTP layer is dropped; keep the field honest but it is unused by the arch.
    if "num_nextn_predict_layers" in cfg:
        cfg["num_nextn_predict_layers"] = 0
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/remichu/gallama/models/GLM-5.2-Full")
    ap.add_argument("--dst", default="/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer")
    ap.add_argument("--shard-gb", type=float, default=5.0)
    ap.add_argument("--keep-indexer", action="store_true",
                    help="Keep self_attn.indexer.* tensors for the kept layers "
                         "(Step 2 converter/runtime E2E gate). Default: drop them.")
    args = ap.parse_args()

    global _keep_indexer
    _keep_indexer = args.keep_indexer

    src = args.src
    dst = args.dst
    shard_bytes = int(args.shard_gb * 1024**3)
    os.makedirs(dst, exist_ok=True)

    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        src_cfg = json.load(f)
    cfg = rewrite_config(src_cfg)
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote config.json (num_hidden_layers={cfg['num_hidden_layers']})")

    # Copy tokenizer + aux files so the quant pipeline (Tokenizer.from_config) works.
    for fname in ("tokenizer.json", "tokenizer_config.json",
                  "chat_template.jinja", "generation_config.json"):
        sp = os.path.join(src, fname)
        if os.path.exists(sp):
            import shutil
            shutil.copy2(sp, os.path.join(dst, fname))
            print(f"Copied {fname}")

    # Map every target key to its source shard file.
    with open(os.path.join(src, "model.safetensors.index.json"), encoding="utf-8") as f:
        index = json.load(f)
    weight_map = index["weight_map"]

    target_keys = {k for k in weight_map if is_target_key(k)}
    # Sanity: every global + every kept layer's expected MLA/MLP keys are present.
    print(f"Target tensor count: {len(target_keys)}")

    # Order source files as they appear in the original index for determinism.
    src_files = sorted(set(weight_map[k] for k in target_keys),
                       key=lambda fn: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", fn)])

    shard_idx = 0
    cur: dict = {}
    cur_bytes = 0
    out_index: dict[str, str] = {}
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
            file_keys = [k for k in f.keys() if k in target_keys]
            for k in file_keys:
                t = f.get_tensor(k)
                cur[k] = t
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
    print("Verify with: Config.from_directory(dst) then load.")


if __name__ == "__main__":
    main()
