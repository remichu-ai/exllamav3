#!/usr/bin/env python
"""
MTP-0-2: PCIe P2P latency/bandwidth probe between two GPUs.

Decides whether matched-device tensor-parallel (2-way TP across two matched GPUs)
is viable: at decode M=1 the per-layer all-reduce is tiny (~12-24 KB) but happens
~2x per layer per token, so PCIe/GLOO latency -- not bandwidth -- is the cost.

Measures, between a candidate TP pair:
  1. can_device_access_peer  (is P2P even enabled?)
  2. raw D2D copy latency for small tensors (the all-reduce payload size)
  3. torch.distributed all_reduce latency (the actual TP comm op) for both
     'nccl' and 'gloo' backends, if available.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5 \
  PYTHONPATH=. python GLM/probe_p2p_latency.py
(Only the two probed GPUs need be visible.)
"""
from __future__ import annotations
import argparse
import os
import time
import torch


def _ar_worker(rank, backend, n_elems, port, q):
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    dev = torch.device(f"cuda:{rank}")
    rows = {}
    try:
        dist.init_process_group(backend=backend, rank=rank, world_size=2)
        for n in n_elems:
            t = torch.randn(n, device=dev, dtype=torch.bfloat16)
            rows[n] = _bench(lambda t=t: dist.all_reduce(t, op=dist.ReduceOp.SUM))
        dist.barrier()
        dist.destroy_process_group()
        q.put((rank, rows, None))
    except Exception as e:
        q.put((rank, None, repr(e)))


def _bench(fn, iters=2000, warmup=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1e6  # us/op


def probe_copy(d0, d1, n_elem):
    a = torch.randn(n_elem, device=d0, dtype=torch.bfloat16)
    b = torch.empty(n_elem, device=d1, dtype=torch.bfloat16)
    us = _bench(lambda: b.copy_(a, non_blocking=True))
    bw = (n_elem * 2) / (us * 1e-6) / 1e9  # GB/s
    return us, bw


def probe_allreduce(backend, rank, world, dev, n_elem, port):
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    dist.init_process_group(backend=backend, rank=rank, world_size=world)
    t = torch.randn(n_elem, device=dev, dtype=torch.bfloat16)
    us = _bench(lambda: dist.all_reduce(t, op=dist.ReduceOp.SUM))
    dist.barrier()
    dist.destroy_process_group()
    return us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_elems", type=str,
                    default="64,512,4096,6144,8192,32768",
                    help="comma list of element counts to probe")
    ap.add_argument("--port", type=int, default=29513)
    args = ap.parse_args()
    n_elems = [int(x) for x in args.n_elems.split(",")]

    ng = torch.cuda.device_count()
    assert ng == 2, f"exactly 2 GPUs must be visible, got {ng}"
    d0 = torch.device("cuda:0")
    d1 = torch.device("cuda:1")
    print(f"cuda:0 = {torch.cuda.get_device_name(0)}  ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)")
    print(f"cuda:1 = {torch.cuda.get_device_name(1)}  ({torch.cuda.get_device_properties(1).total_memory/1024**3:.1f} GB)")

    # P2P access
    p01 = torch.cuda.can_device_access_peer(0, 1)
    p10 = torch.cuda.can_device_access_peer(1, 0)
    print(f"\ncan_device_access_peer 0->1: {p01}   1->0: {p10}")
    try:
        if not p01:
            enabled = torch.cuda.device_enable_peer_access(1, 0)
            print(f"enable_peer_access 0->1: {enabled}")
    except Exception as e:
        print(f"enable_peer_access 0->1 raised: {e}")

    print(f"\n{'n_elem':>8} {'bytes(bf16)':>12} {'copy_us':>10} {'copy_GB/s':>10}")
    for n in n_elems:
        us, bw = probe_copy(d0, d1, n)
        print(f"{n:>8} {n*2:>12} {us:>10.2f} {bw:>10.1f}")

    # all_reduce via gloo (always available, CPU-staged) and nccl (if present)
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    for backend in ("nccl", "gloo"):
        try:
            q = ctx.Queue()
            procs = [
                ctx.Process(target=_ar_worker, args=(rank, backend, n_elems, args.port, q))
                for rank in range(2)
            ]
            for p in procs: p.start()
            results = [q.get(timeout=180) for _ in range(2)]
            for p in procs: p.join()
            results.sort()
            ok = all(r[2] is None for r in results)
            if ok:
                r0 = results[0][1]
                print(f"\n-- all_reduce backend={backend} (us/op) --")
                print(f"{'n_elem':>8} {'bytes(bf16)':>12} {'ar_us':>10}")
                for n in n_elems:
                    print(f"{n:>8} {n*2:>12} {r0[n]:>10.2f}")
            else:
                print(f"\n-- all_reduce backend={backend}: FAILED --")
                for rank, _, err in results:
                    print(f"  rank {rank}: {err}")
        except Exception as e:
            print(f"\n-- all_reduce backend={backend}: outer error {e!r} --")


if __name__ == "__main__":
    main()
