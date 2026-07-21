"""
Inspect autosplit placement for CUDA graph decode experiments.

This intentionally mirrors the cache/model load settings used by
``test_cuda_graph_decode.py`` so layer/device ranges can be interpreted before
choosing representative layers or per-device graph segments.
"""

import argparse
import time

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE
from test_cuda_graph_decode import DEFAULT_MODEL_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect CUDA graph layer/device plan")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=512)
    parser.add_argument("--reserve-per-device", default="0,0,0,0,0,0")
    parser.add_argument("--prefill-chunk-size", type=int, default=64)
    parser.add_argument("--verbose-load", action="store_true")
    return parser.parse_args()


def flush_group(groups, device, layers):
    if device is None or not layers:
        return
    groups.append((device, layers[0], layers[-1], len(layers)))


def main():
    args = parse_args()
    if args.cache_size % PAGE_SIZE != 0:
        raise ValueError(f"--cache-size must be a multiple of PAGE_SIZE={PAGE_SIZE}")

    reserve = [float(x) for x in args.reserve_per_device.split(",")]
    print(f"Model dir: {args.model_dir}", flush=True)
    print(
        f"CUDA devices: {torch.cuda.device_count()} "
        f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}",
        flush=True,
    )
    print(f"Reserve per device: {reserve}", flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=1)
    _ = cache

    max_chunk_size = min(args.cache_size, 2048)
    start = time.perf_counter()
    model.load(
        reserve_per_device=reserve,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=max_chunk_size,
        verbose=args.verbose_load,
    )
    print(f"Loaded in {time.perf_counter() - start:.1f}s", flush=True)

    print("\nForward modules:", flush=True)
    groups = []
    current_device = None
    current_layers = []
    for fwd_idx, (module, instance, original_idx) in enumerate(model.fwd_modules):
        name = module.get_name()
        layer_idx = getattr(module, "layer_idx", None)
        print(
            f"{fwd_idx:03d}: original_idx={original_idx} "
            f"layer={layer_idx} instance={instance} "
            f"device={module.device} module={name}",
            flush=True,
        )
        if layer_idx is None or module.device is None or module.caps.get("prefer_cpu"):
            flush_group(groups, current_device, current_layers)
            current_device = None
            current_layers = []
            continue
        if current_device is None:
            current_device = module.device
            current_layers = [layer_idx]
        elif module.device == current_device and layer_idx == current_layers[-1] + 1:
            current_layers.append(layer_idx)
        else:
            flush_group(groups, current_device, current_layers)
            current_device = module.device
            current_layers = [layer_idx]
    flush_group(groups, current_device, current_layers)

    print("\nConsecutive GPU layer groups:", flush=True)
    for device, first, last, count in groups:
        print(f"device={device}: layers {first}-{last} ({count})", flush=True)


if __name__ == "__main__":
    main()
