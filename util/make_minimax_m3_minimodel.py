from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


TEXT_LAYER_RE = re.compile(r"^((?:language_model\.)?model\.layers\.)(\d+)(\.|$)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a small MiniMax-M3 checkpoint from selected transformer layers"
    )
    parser.add_argument("--source", required=True, type=Path, help="Source HF or EXL3 model directory")
    parser.add_argument("--dest", required=True, type=Path, help="Destination minimodel directory")
    parser.add_argument("--layers", type=int, default=4, help="Number of leading transformer layers to keep")
    parser.add_argument(
        "--layer-map",
        default=None,
        help="Comma-separated source layer indices in target order, e.g. 0,1,58,59. Overrides --layers.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete destination first if it already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the tensors/shards that would be copied",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=OrderedDict)


def write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def parse_layer_map(raw_layer_map: str | None, layers: int, old_layers: int) -> list[int]:
    if raw_layer_map is None:
        if layers <= 0 or layers > old_layers:
            raise ValueError(f"--layers must be in 1..{old_layers}, got {layers}")
        return list(range(layers))

    layer_map = [int(part.strip()) for part in raw_layer_map.split(",") if part.strip()]
    if not layer_map:
        raise ValueError("--layer-map must include at least one source layer")
    if len(set(layer_map)) != len(layer_map):
        raise ValueError(f"--layer-map must not contain duplicates: {layer_map}")
    invalid = [idx for idx in layer_map if idx < 0 or idx >= old_layers]
    if invalid:
        raise ValueError(f"--layer-map entries must be in 0..{old_layers - 1}, got {invalid}")
    return layer_map


def text_layer_index(name: str) -> int | None:
    match = TEXT_LAYER_RE.search(name)
    if not match:
        return None
    return int(match.group(2))


def remap_text_layer_name(name: str, target_by_source: dict[int, int]) -> str | None:
    match = TEXT_LAYER_RE.search(name)
    if not match:
        return name

    source_idx = int(match.group(2))
    target_idx = target_by_source.get(source_idx)
    if target_idx is None:
        return None
    return f"{match.group(1)}{target_idx}{match.group(3)}{name[match.end():]}"


def select_layer_lists(value: Any, old_layers: int, layer_map: list[int]) -> Any:
    if isinstance(value, OrderedDict):
        return OrderedDict(
            (key, select_layer_lists(item, old_layers, layer_map))
            for key, item in value.items()
        )
    if isinstance(value, dict):
        return {
            key: select_layer_lists(item, old_layers, layer_map)
            for key, item in value.items()
        }
    if isinstance(value, list):
        if len(value) == old_layers:
            return [value[idx] for idx in layer_map]
        return [select_layer_lists(item, old_layers, layer_map) for item in value]
    return value


def update_config(source: Path, dest: Path, layer_map: list[int], dry_run: bool) -> tuple[int, int]:
    config_path = source / "config.json"
    config = load_json(config_path)
    text_config = config.get("text_config", config)
    old_layers = int(text_config["num_hidden_layers"])
    new_layers = len(layer_map)

    updated = select_layer_lists(config, old_layers, layer_map)
    updated_text_config = updated.get("text_config", updated)
    updated_text_config["num_hidden_layers"] = new_layers

    if not dry_run:
        write_json(dest / "config.json", updated)

    return old_layers, new_layers


def update_quantization_config(
    source: Path,
    dest: Path,
    target_by_source: dict[int, int],
    dry_run: bool,
) -> int | None:
    qc_path = source / "quantization_config.json"
    if not qc_path.exists():
        return None

    qc = load_json(qc_path)
    tensor_storage = qc.get("tensor_storage")
    if not isinstance(tensor_storage, dict):
        if not dry_run:
            write_json(dest / "quantization_config.json", qc)
        return None

    kept_storage = OrderedDict()
    for module_key, module_info in tensor_storage.items():
        remapped_module_key = remap_text_layer_name(module_key, target_by_source)
        if remapped_module_key is None:
            continue

        module_copy = module_info.copy()
        stored_tensors = module_copy.get("stored_tensors")
        if isinstance(stored_tensors, dict):
            remapped_tensors = OrderedDict()
            for tensor_key, tensor_info in stored_tensors.items():
                remapped_tensor_key = remap_text_layer_name(tensor_key, target_by_source)
                if remapped_tensor_key is not None:
                    remapped_tensors[remapped_tensor_key] = tensor_info
            module_copy["stored_tensors"] = remapped_tensors
            if not module_copy["stored_tensors"]:
                continue

        kept_storage[remapped_module_key] = module_copy

    qc["tensor_storage"] = kept_storage
    if not dry_run:
        write_json(dest / "quantization_config.json", qc)

    return len(kept_storage)


def copy_sidecar_files(source: Path, dest: Path, dry_run: bool) -> list[str]:
    copied = []
    skip_names = {
        "config.json",
        "model.safetensors.index.json",
        "quantization_config.json",
    }
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        if path.name in skip_names or path.suffix == ".safetensors":
            continue
        copied.append(path.name)
        if not dry_run:
            shutil.copy2(path, dest / path.name)
    return copied


def read_weight_map(source: Path) -> OrderedDict[str, str]:
    index_path = source / "model.safetensors.index.json"
    if index_path.exists():
        index = load_json(index_path)
        return OrderedDict(index["weight_map"])

    weight_map: OrderedDict[str, str] = OrderedDict()
    safetensor_files = sorted(source.glob("*.safetensors"))
    for st_path in safetensor_files:
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                weight_map[key] = st_path.name
    return weight_map


def grouped_kept_tensors(
    source: Path,
    target_by_source: dict[int, int],
) -> tuple[OrderedDict[str, list[tuple[str, str]]], int, int]:
    weight_map = read_weight_map(source)
    grouped: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()
    kept_count = 0
    skipped_count = 0
    for tensor_name, shard_name in weight_map.items():
        remapped_name = remap_text_layer_name(tensor_name, target_by_source)
        if remapped_name is not None:
            grouped.setdefault(shard_name, []).append((tensor_name, remapped_name))
            kept_count += 1
        else:
            skipped_count += 1
    return grouped, kept_count, skipped_count


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def write_safetensors(
    source: Path,
    dest: Path,
    grouped: OrderedDict[str, list[tuple[str, str]]],
    dry_run: bool,
) -> tuple[int, int]:
    shard_count = len(grouped)
    weight_map: OrderedDict[str, str] = OrderedDict()
    total_size = 0

    for shard_idx, (source_shard, tensor_names) in enumerate(grouped.items(), start=1):
        dest_shard = f"model-{shard_idx:05d}-of-{shard_count:05d}.safetensors"
        print(f"{source_shard} -> {dest_shard}: {len(tensor_names)} tensors")
        for _, dest_tensor_name in tensor_names:
            weight_map[dest_tensor_name] = dest_shard

        if dry_run:
            continue

        tensors = {}
        with safe_open(source / source_shard, framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for source_tensor_name, dest_tensor_name in tensor_names:
                tensor = f.get_tensor(source_tensor_name)
                tensors[dest_tensor_name] = tensor
                total_size += tensor_nbytes(tensor)

        save_file(tensors, dest / dest_shard, metadata=metadata)
        del tensors

    if not dry_run:
        index = OrderedDict(
            (
                ("metadata", OrderedDict((("total_size", total_size),))),
                ("weight_map", weight_map),
            )
        )
        write_json(dest / "model.safetensors.index.json", index)

    return len(weight_map), total_size


def prepare_dest(dest: Path, overwrite: bool, dry_run: bool) -> None:
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists, use --overwrite to replace: {dest}")
        if not dry_run:
            shutil.rmtree(dest)
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    dest = args.dest.resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"Source model directory not found: {source}")
    if not (source / "config.json").exists():
        raise FileNotFoundError(f"Missing config.json in {source}")

    config = load_json(source / "config.json")
    text_config = config.get("text_config", config)
    old_layers = int(text_config["num_hidden_layers"])
    layer_map = parse_layer_map(args.layer_map, args.layers, old_layers)
    target_by_source = {source_idx: target_idx for target_idx, source_idx in enumerate(layer_map)}

    prepare_dest(dest, args.overwrite, args.dry_run)
    old_layers, new_layers = update_config(source, dest, layer_map, args.dry_run)
    quant_modules = update_quantization_config(source, dest, target_by_source, args.dry_run)
    sidecars = copy_sidecar_files(source, dest, args.dry_run)
    grouped, kept_count, skipped_count = grouped_kept_tensors(source, target_by_source)
    written_count, total_size = write_safetensors(source, dest, grouped, args.dry_run)

    print()
    print(f"source: {source}")
    print(f"dest: {dest}")
    print(f"layers: {new_layers}/{old_layers}")
    print(f"layer_map: {layer_map}")
    print(f"kept tensors: {kept_count}")
    print(f"skipped layer tensors: {skipped_count}")
    print(f"output shards: {len(grouped)}")
    if quant_modules is not None:
        print(f"quantization modules kept: {quant_modules}")
    print(f"sidecar files copied: {len(sidecars)}")
    if not args.dry_run:
        print(f"written tensors: {written_count}")
        print(f"index total_size: {total_size}")


if __name__ == "__main__":
    main()
