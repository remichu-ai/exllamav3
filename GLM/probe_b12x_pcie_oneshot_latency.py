#!/usr/bin/env python
"""Probe b12x PCIe one-shot all-reduce on visible GPUs.

This is intentionally minimal and noisy: it prints each phase so a timeout shows
whether the hang is process-group init, pool/channel setup, first custom AR, or
latency timing.
"""
from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


B12X_ROOT = Path("/mnt/nvme2n1/gallama2/minimaxm3/b12x")
if str(B12X_ROOT) not in sys.path:
    sys.path.insert(0, str(B12X_ROOT))

from b12x.distributed.pcie_oneshot import PCIeOneshotAllReducePool  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _log(rank: int, message: str) -> None:
    now = time.strftime("%H:%M:%S")
    print(f"[{now} rank{rank}] {message}", flush=True)


def _bench(fn, device: torch.device, warmup: int, iters: int) -> float | None:
    if iters <= 0:
        return None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) / iters * 1e6


def _check_constant(tensor: torch.Tensor, expected: float) -> None:
    torch.testing.assert_close(
        tensor,
        torch.full_like(tensor, expected),
        rtol=1e-2,
        atol=1e-2,
    )


def _worker(rank: int, args) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    _log(rank, f"device={torch.cuda.get_device_name(rank)} cap={torch.cuda.get_device_capability(rank)}")

    if args.enable_peer_access:
        for peer in range(args.world_size):
            if peer == rank:
                continue
            try:
                can_access = torch.cuda.can_device_access_peer(rank, peer)
                _log(rank, f"can_device_access_peer {rank}->{peer}: {can_access}")
                enable_peer = getattr(torch.cuda, "device_enable_peer_access", None)
                if can_access and enable_peer is not None:
                    enable_peer(peer)
                    _log(rank, f"device_enable_peer_access {rank}->{peer}: ok")
                elif can_access:
                    _log(rank, "device_enable_peer_access API unavailable; relying on CUDA IPC lazy peer access")
            except RuntimeError as exc:
                _log(rank, f"device_enable_peer_access {rank}->{peer}: {exc}")

    _log(rank, "init_process_group(nccl) begin")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{args.port}",
        rank=rank,
        world_size=args.world_size,
    )
    _log(rank, "init_process_group(nccl) done")

    pool = None
    try:
        _log(rank, "pool from_process_group begin")
        pool = PCIeOneshotAllReducePool.from_process_group(
            process_group=dist.group.WORLD,
            device=device,
            max_input_bytes=args.max_input_bytes,
            single_channel=True,
        )
        _log(rank, "pool from_process_group done")

        _log(rank, "pool.for_stream/default channel creation begin")
        pool.for_stream()
        _log(rank, "pool.for_stream/default channel creation done")

        rank_sum = args.world_size * (args.world_size - 1) // 2
        sizes = [int(x) for x in args.n_elems.split(",") if x]

        if rank == 0:
            print("\n-- b12x one-shot all_reduce bf16 --", flush=True)
            print(f"{'n_elem':>8} {'bytes':>10} {'custom_us':>12} {'nccl_us':>10}", flush=True)

        for n_elem in sizes:
            inp = torch.empty(n_elem, device=device, dtype=torch.bfloat16)
            out = torch.empty_like(inp)

            _log(rank, f"first custom all_reduce n={n_elem} begin")
            inp.fill_(float(rank))
            pool.all_reduce(inp, out=out)
            torch.cuda.synchronize(device)
            _check_constant(out, float(rank_sum))
            _log(rank, f"first custom all_reduce n={n_elem} done")
            _log(rank, f"post-first barrier n={n_elem} begin")
            dist.barrier()
            _log(rank, f"post-first barrier n={n_elem} done")

            def custom_once() -> None:
                inp.fill_(float(rank))
                pool.all_reduce(inp, out=out)

            custom_us = _bench(custom_once, device, args.warmup, args.iters)
            _check_constant(out, float(rank_sum))

            nccl_us = None
            if args.iters > 0:
                nccl_t = torch.empty(n_elem, device=device, dtype=torch.bfloat16)

                def nccl_once() -> None:
                    nccl_t.fill_(float(rank))
                    dist.all_reduce(nccl_t, op=dist.ReduceOp.SUM)

                nccl_us = _bench(nccl_once, device, args.warmup, args.iters)
                _check_constant(nccl_t, float(rank_sum))

            if rank == 0:
                custom_s = "skip" if custom_us is None else f"{custom_us:.2f}"
                nccl_s = "skip" if nccl_us is None else f"{nccl_us:.2f}"
                print(f"{n_elem:8d} {n_elem * 2:10d} {custom_s:>12} {nccl_s:>10}", flush=True)

        if args.mixed_f32_bf16:
            if rank == 0:
                print("\n-- fused FP32 partials over BF16 wire --", flush=True)
                print(
                    f"{'n_elem':>8} {'wire_bytes':>10} {'fused_us':>12} {'legacy_us':>12}",
                    flush=True,
                )
            for n_elem in sizes:
                source = torch.linspace(-1.0, 1.0, n_elem, device=device) + rank * 0.125
                expected_bf16 = source.to(torch.bfloat16)
                dist.all_reduce(expected_bf16, op=dist.ReduceOp.SUM)
                expected = expected_bf16.float()

                fused = source.clone()
                pool.all_reduce_f32_bf16(fused, out=fused)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(fused, expected, rtol=0, atol=0)

                fused_out = torch.empty_like(source)
                legacy_wire = torch.empty(n_elem, device=device, dtype=torch.bfloat16)
                legacy_out = torch.empty_like(source)

                def fused_once() -> None:
                    pool.all_reduce_f32_bf16(source, out=fused_out)

                def legacy_once() -> None:
                    legacy_in = source.to(torch.bfloat16)
                    pool.all_reduce(legacy_in, out=legacy_wire)
                    legacy_out.copy_(legacy_wire)

                fused_us = _bench(fused_once, device, args.warmup, args.iters)
                legacy_us = _bench(legacy_once, device, args.warmup, args.iters)
                if rank == 0:
                    fused_s = "skip" if fused_us is None else f"{fused_us:.2f}"
                    legacy_s = "skip" if legacy_us is None else f"{legacy_us:.2f}"
                    print(
                        f"{n_elem:8d} {n_elem * 2:10d} {fused_s:>12} {legacy_s:>12}",
                        flush=True,
                    )

        _log(rank, "final barrier begin")
        dist.barrier()
        _log(rank, "final barrier done")
    finally:
        if pool is not None:
            _log(rank, "pool.close begin")
            pool.close()
            _log(rank, "pool.close done")
        _log(rank, "destroy_process_group begin")
        dist.destroy_process_group()
        _log(rank, "destroy_process_group done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--n_elems", default="8,256,6144,32768")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--max_input_bytes", type=int, default=1 << 20)
    parser.add_argument("--mixed_f32_bf16", action="store_true")
    parser.add_argument("--enable_peer_access", action="store_true")
    args = parser.parse_args()

    if args.port == 0:
        args.port = _free_port()
    if torch.cuda.device_count() < args.world_size:
        raise SystemExit(f"need {args.world_size} visible CUDA devices, got {torch.cuda.device_count()}")

    print(f"world_size={args.world_size} port={args.port} visible_gpus={torch.cuda.device_count()}", flush=True)
    mp.spawn(_worker, args=(args,), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
