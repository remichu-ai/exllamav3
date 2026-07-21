#!/usr/bin/env python3
"""Extract a contiguous leading-layer GLM EXL3 fixture without requantizing.

The output keeps layers ``0..num_layers-1`` plus all non-layer tensors, slices
per-layer config lists, and drops the MTP component. Whole source shards are
hard-linked when source and destination share a filesystem; boundary shards are
rewritten with only the selected tensors. An incomplete extraction is resumable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "quantization_config.json",
)
INCOMPLETE_MARKER = ".extract_incomplete"


def natural_key(value: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def read_header(path: Path) -> dict:
    with path.open("rb") as handle:
        header_len_raw = handle.read(8)
        if len(header_len_raw) != 8:
            raise RuntimeError(f"invalid safetensors header: {path}")
        header_len = struct.unpack("<Q", header_len_raw)[0]
        return json.loads(handle.read(header_len))


def tensor_bytes(header_entry: dict) -> int:
    start, end = header_entry["data_offsets"]
    return int(end) - int(start)


def keep_key(key: str, num_layers: int) -> bool:
    match = LAYER_RE.match(key)
    return match is None or int(match.group(1)) < num_layers


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temp, path)


def output_shard_valid(path: Path, expected_keys: set[str], expected_bytes: int) -> bool:
    if not path.exists():
        return False
    try:
        header = read_header(path)
    except Exception:
        return False
    entries = {key: value for key, value in header.items() if key != "__metadata__"}
    if set(entries) != expected_keys:
        return False
    return sum(tensor_bytes(value) for value in entries.values()) == expected_bytes


def rewrite_config(src: Path, dst: Path, num_layers: int) -> None:
    with (src / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    source_layers = int(config["num_hidden_layers"])
    if not 1 <= num_layers <= source_layers:
        raise ValueError(f"num_layers must be within 1..{source_layers}, got {num_layers}")
    config["num_hidden_layers"] = num_layers
    for field in ("mlp_layer_types", "indexer_types"):
        value = config.get(field)
        if isinstance(value, list):
            if len(value) < num_layers:
                raise RuntimeError(f"config field {field} has only {len(value)} entries")
            config[field] = value[:num_layers]
    if "num_nextn_predict_layers" in config:
        config["num_nextn_predict_layers"] = 0
    write_json(dst / "config.json", config)


def copy_aux_files(src: Path, dst: Path) -> None:
    for filename in AUX_FILES:
        source = src / filename
        if source.exists():
            shutil.copy2(source, dst / filename)
            print(f"[copy] {filename}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-hardlink", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if src == dst:
        raise ValueError("source and destination must differ")
    if not (src / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"missing source index: {src}")

    with (src / "config.json").open(encoding="utf-8") as handle:
        source_config = json.load(handle)
    source_layers = int(source_config["num_hidden_layers"])
    if not 1 <= args.num_layers <= source_layers:
        raise ValueError(
            f"--num-layers must be within 1..{source_layers}, got {args.num_layers}"
        )

    with (src / "model.safetensors.index.json").open(encoding="utf-8") as handle:
        source_index = json.load(handle)
    source_weight_map: dict[str, str] = source_index["weight_map"]
    selected_keys = [key for key in source_weight_map if keep_key(key, args.num_layers)]
    selected_by_source: dict[str, list[str]] = {}
    for key in selected_keys:
        selected_by_source.setdefault(source_weight_map[key], []).append(key)

    source_headers: dict[str, dict] = {}
    selected_bytes = 0
    for filename, keys in selected_by_source.items():
        header = read_header(src / filename)
        source_headers[filename] = header
        selected_bytes += sum(tensor_bytes(header[key]) for key in keys)

    print(f"[plan] source={src}", flush=True)
    print(f"[plan] destination={dst}", flush=True)
    print(
        f"[plan] layers=0..{args.num_layers - 1} tensors={len(selected_keys)} "
        f"source_shards={len(selected_by_source)} size={selected_bytes / 2**30:.3f} GiB",
        flush=True,
    )
    if args.plan_only:
        return 0

    marker = dst / INCOMPLETE_MARKER
    if dst.exists() and any(dst.iterdir()):
        if not args.resume or not marker.exists():
            raise RuntimeError(
                f"destination is non-empty: {dst}; use --resume only for a marked "
                "incomplete extraction"
            )
    else:
        dst.mkdir(parents=True, exist_ok=True)
        marker.write_text("incomplete\n", encoding="utf-8")

    ordered_sources = sorted(selected_by_source, key=natural_key)
    shard_count = len(ordered_sources)
    output_weight_map: dict[str, str] = {}
    hardlink_ok = not args.no_hardlink

    for output_idx, source_name in enumerate(ordered_sources, start=1):
        output_name = f"model-{output_idx:05d}-of-{shard_count:05d}.safetensors"
        source_path = src / source_name
        output_path = dst / output_name
        expected_keys = set(selected_by_source[source_name])
        source_header = source_headers[source_name]
        source_tensor_keys = {key for key in source_header if key != "__metadata__"}
        expected_bytes = sum(tensor_bytes(source_header[key]) for key in expected_keys)

        if args.resume and output_shard_valid(output_path, expected_keys, expected_bytes):
            print(f"[resume] {output_name}", flush=True)
        else:
            temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
            temp_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)
            if hardlink_ok and expected_keys == source_tensor_keys:
                try:
                    os.link(source_path, temp_path)
                    os.replace(temp_path, output_path)
                    print(
                        f"[link] {source_name} -> {output_name} "
                        f"({expected_bytes / 2**30:.3f} GiB)",
                        flush=True,
                    )
                except OSError as exc:
                    temp_path.unlink(missing_ok=True)
                    hardlink_ok = False
                    print(f"[link] unavailable ({exc}); rewriting shards", flush=True)

            if not output_path.exists():
                print(
                    f"[write] {source_name} -> {output_name}: "
                    f"{len(expected_keys)} tensors, {expected_bytes / 2**30:.3f} GiB",
                    flush=True,
                )
                with safe_open(source_path, framework="pt", device="cpu") as tensors:
                    selected = {key: tensors.get_tensor(key) for key in expected_keys}
                save_file(selected, temp_path, metadata={"format": "pt"})
                os.replace(temp_path, output_path)
                del selected

        for key in expected_keys:
            output_weight_map[key] = output_name

    rewrite_config(src, dst, args.num_layers)
    copy_aux_files(src, dst)
    write_json(
        dst / "model.safetensors.index.json",
        {"metadata": {"total_size": selected_bytes}, "weight_map": output_weight_map},
    )
    marker.unlink()
    print(
        f"[done] {dst}: {args.num_layers} layers, {len(output_weight_map)} tensors, "
        f"{selected_bytes / 2**30:.3f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
