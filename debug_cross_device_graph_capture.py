"""
Minimal cross-device CUDA graph capture diagnostic.

This isolates whether capturing/replaying a graph on one CUDA device interferes
with later graph capture on another CUDA device, independently of model code.
"""

import argparse
import time

import torch

from exllamav3.ext import exllamav3_ext as ext


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-device CUDA graph capture diagnostic")
    parser.add_argument("--first-device", type=int, default=2)
    parser.add_argument("--second-device", type=int, default=3)
    parser.add_argument("--mode", choices=("torch-mm", "ext-hgemm"), default="torch-mm")
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--k", type=int, default=6144)
    parser.add_argument("--n", type=int, default=6144)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--replay-first-before-second-capture", action="store_true")
    parser.add_argument("--sync-all-devices", action="store_true")
    parser.add_argument("--prewarm-both-before-capture", action="store_true")
    return parser.parse_args()


def sync(device, all_devices=False):
    if all_devices:
        torch.cuda.synchronize()
    else:
        torch.cuda.synchronize(device)


def make_tensors(device, mode, m, k, n):
    with torch.cuda.device(device):
        x = torch.randn((m, k), dtype=torch.half, device=device)
        w = torch.randn((k, n), dtype=torch.half, device=device)
        y = torch.empty((m, n), dtype=torch.half, device=device)
    return x, w, y


def run_op(mode, x, w, y):
    if mode == "torch-mm":
        torch.matmul(x, w, out=y)
    elif mode == "ext-hgemm":
        ext.hgemm(x, w, y)
    else:
        raise ValueError(mode)
    return y


def prewarm_device(device, mode, m, k, n, sync_all_devices):
    print(f"[prewarm] cuda:{device}", flush=True)
    torch.cuda.set_device(device)
    x, w, y = make_tensors(device, mode, m, k, n)
    sync(device, sync_all_devices)
    run_op(mode, x, w, y)
    sync(device, sync_all_devices)
    print(f"[prewarm] cuda:{device} done", flush=True)


def capture_graph(device, mode, m, k, n, warmups, sync_all_devices):
    print(f"[capture] device=cuda:{device} mode={mode} shape=({m},{k})x({k},{n})", flush=True)
    torch.cuda.set_device(device)
    x, w, y = make_tensors(device, mode, m, k, n)

    for warmup_idx in range(warmups):
        sync(device, sync_all_devices)
        run_op(mode, x, w, y)
        sync(device, sync_all_devices)
        print(f"[capture] cuda:{device} warmup {warmup_idx + 1}/{warmups} done", flush=True)

    sync(device, sync_all_devices)
    with torch.cuda.device(device):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_y = run_op(mode, x, w, y)
    sync(device, sync_all_devices)
    print(f"[capture] cuda:{device} graph captured", flush=True)
    return graph, x, w, static_y


def replay_graph(device, graph, replays, sync_all_devices):
    for replay_idx in range(replays):
        sync(device, sync_all_devices)
        with torch.cuda.device(device):
            graph.replay()
        sync(device, sync_all_devices)
        print(f"[replay] cuda:{device} replay {replay_idx + 1}/{replays} done", flush=True)


def main():
    args = parse_args()
    print(
        f"CUDA devices: {torch.cuda.device_count()} "
        f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}",
        flush=True,
    )
    print(f"Args: {args}", flush=True)

    start = time.perf_counter()
    if args.prewarm_both_before_capture:
        prewarm_device(args.first_device, args.mode, args.m, args.k, args.n, args.sync_all_devices)
        if args.second_device != args.first_device:
            prewarm_device(args.second_device, args.mode, args.m, args.k, args.n, args.sync_all_devices)
    first = capture_graph(
        args.first_device, args.mode, args.m, args.k, args.n, args.warmups, args.sync_all_devices,
    )
    if args.replay_first_before_second_capture:
        replay_graph(args.first_device, first[0], args.replays, args.sync_all_devices)

    second = capture_graph(
        args.second_device, args.mode, args.m, args.k, args.n, args.warmups, args.sync_all_devices,
    )

    replay_graph(args.first_device, first[0], args.replays, args.sync_all_devices)
    replay_graph(args.second_device, second[0], args.replays, args.sync_all_devices)
    torch.cuda.synchronize()
    print(f"OK: completed in {time.perf_counter() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
