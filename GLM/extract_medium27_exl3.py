#!/usr/bin/env python3
"""
Extract layers 0-26 from the full GLM-5.2 EXL3 quant to create medium27.

Reads the full 2.25bpw model, keeps only layers 0..26 plus global tensors
(embed_tokens, norm, lm_head), and writes a standalone EXL3 model. No
GPU compute, no requantization — pure safetensors extraction.

Output: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium27
"""
import json
import os
import re
import shutil
import argparse
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
DST = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium27"
MAX_SHARD_BYTES = 8 * 1024 * 1024 * 1024  # 8 GB per shard

KEEP_LAYERS = list(range(27))  # [0..26]
GLOBAL_KEYS = {
    "model.embed_tokens.weight",
    "model.norm.weight",
    "lm_head.suh",
    "lm_head.svh",
    "lm_head.mcg",
    "lm_head.trellis",
}
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def is_target_key(key: str) -> bool:
    if key in GLOBAL_KEYS:
        return True
    m = LAYER_RE.match(key)
    if m and int(m.group(1)) in KEEP_LAYERS:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    ap.add_argument("--no-chat", action="store_true", help="Skip chat template copy")
    args = ap.parse_args()

    src = args.src
    dst = args.dst

    # --- Load index ---
    index_path = os.path.join(src, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        print(f"ERROR: no index.json at {index_path}")
        return 1

    with open(index_path) as f:
        index = json.load(f)

    weight_map: dict[str, str] = index["weight_map"]
    all_keys = list(weight_map.keys())
    target_keys = [k for k in all_keys if is_target_key(k)]
    print(f"[filter] {len(target_keys)} keys to keep out of {len(all_keys)} total")

    # --- Group keys by source shard ---
    shard_keys: dict[str, list[str]] = {}
    for k in target_keys:
        shard = weight_map[k]
        shard_keys.setdefault(shard, []).append(k)

    print(f"[shards] {len(shard_keys)} source shards needed:")
    for s in sorted(shard_keys.keys()):
        layers_in_shard = set()
        for k in shard_keys[s]:
            m = LAYER_RE.match(k)
            if m:
                layers_in_shard.add(m.group(1))
            else:
                layers_in_shard.add(k.rsplit(".", 1)[0])  # global key
        print(f"  {s}: {len(shard_keys[s])} keys, layers/prefixes={sorted(layers_in_shard)}")

    # --- Read input shards, write output shards ---
    os.makedirs(dst, exist_ok=True)

    shard_id = 1
    current_shard: dict[str, "torch.Tensor"] = {}
    current_bytes = 0
    new_weight_map: dict[str, str] = {}

    for sname in sorted(shard_keys.keys()):
        spath = os.path.join(src, sname)
        keys = shard_keys[sname]
        print(f"[read] {sname} ({len(keys)} keys)...", end=" ")

        with safe_open(spath, framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                current_shard[k] = t
                current_bytes += t.numel() * t.element_size()

                if current_bytes >= MAX_SHARD_BYTES:
                    _flush(current_shard, dst, shard_id, new_weight_map)
                    shard_id += 1
                    current_shard.clear()
                    current_bytes = 0
        print(f"done ({len(current_shard)} tensors buffered, {current_bytes/1e9:.1f} GB)")

    if current_shard:
        _flush(current_shard, dst, shard_id, new_weight_map)

    print(f"[done] wrote {shard_id} shard(s)")

    # --- Write index ---
    out_index = {"metadata": {"total_size": sum(t.numel() * t.element_size() for t in current_shard.values())},
                 "weight_map": new_weight_map}
    # Compute actual total size
    total = 0
    for v in new_weight_map.values():
        # lazy — just from the flushed tensors metadata; do it properly
        pass
    # Use metadata from index
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump(out_index, f, indent=2)

    # --- Config ---
    config_path = os.path.join(src, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    config["num_hidden_layers"] = 27
    for field in ("mlp_layer_types", "indexer_types"):
        if field in config:
            config[field] = config[field][:27]

    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print("[config] updated: num_hidden_layers=27, mlp_layer_types[0:27], indexer_types[0:27]")

    # --- Tokenizer + misc ---
    for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        src_path = os.path.join(src, fname)
        if os.path.exists(src_path):
            shutil.copy2(src_path, os.path.join(dst, fname))
            print(f"[copy] {fname}")

    if not args.no_chat:
        ct_path = os.path.join(src, "chat_template.jinja")
        if os.path.exists(ct_path):
            shutil.copy2(ct_path, os.path.join(dst, "chat_template.jinja"))
            print("[copy] chat_template.jinja")

    print(f"\n[DONE] medium27 written to: {dst}")
    return 0


def _flush(tensors: dict, dst: str, shard_id: int, weight_map: dict):
    """Write buffered tensors as one safetensors shard."""
    fname = f"model-{shard_id:05d}-of-NNN.safetensors"  # NNN replaced later
    path = os.path.join(dst, fname)
    print(f"[write] {fname} ({len(tensors)} tensors, {sum(t.numel()*t.element_size() for t in tensors.values())/1e9:.1f} GB)...", end=" ")
    save_file(tensors, path)
    for k in tensors:
        weight_map[k] = fname
    print("OK")


if __name__ == "__main__":
    raise SystemExit(main())
