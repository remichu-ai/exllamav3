"""Build a draft-only GLM MTP artifact from a MUL1 target quant.

The production MUL1 quant already contains the quantized layer-78
TransformerBlock and shared-head norm, but it predates the MTP input-fusion
module and therefore omits ``eh_proj``, ``enorm`` and ``hnorm``. This utility
reuses a dedicated layer-78 shard when available, or extracts layer 78 when the
final target shard also contains the LM head. ``eh_proj`` is stored as FP16 to
prioritize draft acceptance; the two RMSNorm weights retain their source dtype.

The output is a small draft-model overlay for ``--mtp_model_dir``. It does not
modify the target model. Dedicated shards are hard-linked when source and
output are on the same filesystem, with a copy fallback otherwise; mixed
shards are extracted into a layer-only file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_index(directory: Path) -> dict:
    with (directory / "model.safetensors.index.json").open() as f:
        return json.load(f)


def load_tensor(directory: Path, index: dict, key: str) -> torch.Tensor:
    shard = directory / index["weight_map"][key]
    with safe_open(shard, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def link_or_copy(source: Path, destination: Path) -> str:
    try:
        os.link(source, destination)
        return "hard-linked"
    except OSError:
        shutil.copy2(source, destination)
        return "copied"


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def slice_nbytes(tensor_slice) -> int:
    dtype_bytes = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "I64": 8,
        "U64": 8,
        "F64": 8,
    }
    dtype = tensor_slice.get_dtype()
    return math.prod(tensor_slice.get_shape()) * dtype_bytes[dtype]


def main(args: argparse.Namespace) -> None:
    source_dir = Path(args.source_model).resolve()
    target_dir = Path(args.target_model).resolve()
    output_dir = Path(args.output_dir).resolve()

    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with (target_dir / "config.json").open() as f:
        config = json.load(f)
    layer_idx = config["num_hidden_layers"]
    prefix = f"model.layers.{layer_idx}."

    source_index = load_index(source_dir)
    target_index = load_index(target_dir)
    fusion_keys = [
        prefix + "eh_proj.weight",
        prefix + "enorm.weight",
        prefix + "hnorm.weight",
    ]
    missing_source = [key for key in fusion_keys if key not in source_index["weight_map"]]
    if missing_source:
        raise RuntimeError(f"BF16 source is missing MTP fusion tensors: {missing_source}")
    unexpected_target = [key for key in fusion_keys if key in target_index["weight_map"]]
    if unexpected_target:
        raise RuntimeError(
            "Target already contains MTP fusion tensors; an overlay is unnecessary: "
            f"{unexpected_target}"
        )

    layer_weight_map = {
        key: shard
        for key, shard in target_index["weight_map"].items()
        if key.startswith(prefix)
    }
    layer_shards = sorted(set(layer_weight_map.values()))
    if len(layer_shards) != 1:
        raise RuntimeError(
            f"Expected layer {layer_idx} in one dedicated target shard, got {layer_shards}"
        )
    target_layer_shard = target_dir / layer_shards[0]

    with safe_open(target_layer_shard, framework="pt", device="cpu") as f:
        shard_keys = list(f.keys())
        layer_size = sum(
            slice_nbytes(f.get_slice(key)) for key in layer_weight_map
        )
    local_layer_shard = f"model.layers.{layer_idx}.mul1.safetensors"
    non_layer_keys = [key for key in shard_keys if not key.startswith(prefix)]
    if non_layer_keys:
        layer_tensors = {
            key: load_tensor(target_dir, target_index, key)
            for key in layer_weight_map
        }
        save_file(layer_tensors, output_dir / local_layer_shard)
        link_method = (
            f"extracted from mixed shard ({len(non_layer_keys)} keys omitted)"
        )
    else:
        link_method = link_or_copy(
            target_layer_shard, output_dir / local_layer_shard
        )

    fusion_tensors = {
        fusion_keys[0]: load_tensor(source_dir, source_index, fusion_keys[0]).half(),
        fusion_keys[1]: load_tensor(source_dir, source_index, fusion_keys[1]),
        fusion_keys[2]: load_tensor(source_dir, source_index, fusion_keys[2]),
    }
    fusion_shard = f"model.layers.{layer_idx}.fusion-fp16.safetensors"
    save_file(fusion_tensors, output_dir / fusion_shard)

    for filename in ("config.json", "quantization_config.json"):
        source = target_dir / filename
        if source.exists():
            link_or_copy(source, output_dir / filename)

    output_weight_map = {key: local_layer_shard for key in layer_weight_map}
    output_weight_map.update({key: fusion_shard for key in fusion_tensors})

    # SafetensorsCollection does not require the index at runtime, but keep a
    # correct draft-only index for inspection and external tooling.
    total_size = layer_size + sum(
        tensor_nbytes(tensor) for tensor in fusion_tensors.values()
    )
    output_index = {
        "metadata": {"total_size": total_size},
        "weight_map": output_weight_map,
    }
    with (output_dir / "model.safetensors.index.json").open("w") as f:
        json.dump(output_index, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"MTP layer: {layer_idx}")
    print(f"Reused MUL1 tensors: {len(layer_weight_map)} ({link_method})")
    print(
        "Fusion tensors: "
        f"eh_proj={fusion_tensors[fusion_keys[0]].dtype}, "
        f"enorm={fusion_tensors[fusion_keys[1]].dtype}, "
        f"hnorm={fusion_tensors[fusion_keys[2]].dtype}"
    )
    print(f"Output tensors: {len(output_weight_map)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_model", required=True, help="BF16 source model")
    parser.add_argument("--target_model", required=True, help="MUL1 target quant")
    parser.add_argument("--output_dir", required=True, help="Empty draft-overlay directory")
    main(parser.parse_args())
