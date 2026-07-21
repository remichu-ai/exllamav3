"""Raw torch.distributed all_reduce latency microbenchmark for the local TP GPU group."""
import argparse
import datetime as dt
import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ENV_KEYS = [
    "CUDA_DEVICE_ORDER",
    "CUDA_VISIBLE_DEVICES",
    "NCCL_ALGO",
    "NCCL_PROTOCOL",
    "NCCL_P2P_DISABLE",
    "NCCL_SHM_DISABLE",
    "NCCL_BUFFSIZE",
    "NCCL_NTHREADS",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MAX_NCHANNELS",
    "PYTORCH_CUDA_ALLOC_CONF",
]


def parse_sizes(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--world-size", type=int, default=None)
    p.add_argument("--sizes", type=parse_sizes, default=parse_sizes("4096,5120,6144,8192,16384"))
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--mode", default="native", choices=["native", "f32_to_bf16_roundtrip"])
    return p.parse_args()


def dtype_from_name(name):
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def run_collective(tensor, mode):
    if mode == "f32_to_bf16_roundtrip":
        temp = tensor.to(torch.bfloat16)
        dist.all_reduce(temp, async_op=False)
        tensor.copy_(temp.to(torch.float32))
    else:
        dist.all_reduce(tensor, async_op=False)


def worker(rank, world_size, init_method, args):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, init_method=init_method)

    # Lazy NCCL initialization warmup, outside reported timings.
    warm = torch.ones((8,), device=rank, dtype=torch.float32)
    dist.all_reduce(warm, async_op=False)
    torch.cuda.synchronize(rank)

    dtype = dtype_from_name(args.dtype)
    results = []
    for size in args.sizes:
        if args.mode == "f32_to_bf16_roundtrip" and dtype != torch.float32:
            raise ValueError("f32_to_bf16_roundtrip mode requires --dtype float32")
        tensor = torch.ones((size,), device=rank, dtype=dtype)
        for _ in range(args.warmup):
            run_collective(tensor, args.mode)
        torch.cuda.synchronize(rank)

        for repeat in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            wall_start = time.perf_counter()
            start.record()
            for _ in range(args.iters):
                run_collective(tensor, args.mode)
            end.record()
            torch.cuda.synchronize(rank)
            wall = time.perf_counter() - wall_start
            gpu_ms = start.elapsed_time(end)
            results.append(
                {
                    "rank": rank,
                    "size": size,
                    "repeat": repeat,
                    "gpu_ms": gpu_ms,
                    "wall_ms": wall * 1000,
                    "us_per_call": gpu_ms * 1000 / args.iters,
                }
            )

    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, results)
    if rank == 0:
        flat = [item for sub in gathered for item in sub]
        print("# tp_allreduce_microbench", flush=True)
        print(f"timestamp={dt.datetime.now().isoformat(timespec='seconds')}", flush=True)
        print(f"world_size={world_size} dtype={args.dtype} mode={args.mode} warmup={args.warmup} iters={args.iters} repeats={args.repeats}", flush=True)
        print("devices=" + ", ".join(torch.cuda.get_device_name(i) for i in range(world_size)), flush=True)
        for key in ENV_KEYS:
            value = os.environ.get(key)
            if value is not None:
                print(f"env {key}={value}", flush=True)
        print("size,bytes,repeat,rank_min_us,rank_avg_us,rank_max_us,rank0_us,rank_max_wall_us", flush=True)
        element_size = torch.empty((), dtype=dtype).element_size()
        if args.mode == "f32_to_bf16_roundtrip":
            element_size = torch.empty((), dtype=torch.bfloat16).element_size()
        for size in args.sizes:
            for repeat in range(args.repeats):
                rows = [r for r in flat if r["size"] == size and r["repeat"] == repeat]
                us = [r["us_per_call"] for r in rows]
                wall_us = [r["wall_ms"] * 1000 / args.iters for r in rows]
                rank0 = next(r["us_per_call"] for r in rows if r["rank"] == 0)
                print(
                    f"{size},{size * element_size},{repeat},{min(us):.2f},{sum(us) / len(us):.2f},{max(us):.2f},{rank0:.2f},{max(wall_us):.2f}",
                    flush=True,
                )

    dist.barrier()
    dist.destroy_process_group()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    world_size = args.world_size or torch.cuda.device_count()
    if world_size < 2:
        raise RuntimeError("Need at least two visible CUDA devices")
    if world_size > torch.cuda.device_count():
        raise RuntimeError(f"world_size {world_size} > visible devices {torch.cuda.device_count()}")
    with tempfile.NamedTemporaryFile(prefix="tp-allreduce-") as f:
        init_method = f"file://{f.name}"
        mp.spawn(worker, args=(world_size, init_method, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
