#!/usr/bin/env python3
"""GPU health / PCIe-contention diagnostic for the device-5 straggler issue.

Helps answer: is the suspect 3090 (PCI 0000:F1:00.0, nvidia-smi idx 5) slow only
under multi-GPU concurrency (-> PCIe bus / riser / slot) or also in isolation
(-> the card itself)?

It runs two lightweight kernels per GPU:
  - fp16 GEMM throughput  (compute; mirrors the MoE expert GEMM cost)
  - pinned-host <-> device copy throughput (PCIe link; mirrors native all-reduce)

...in two modes:
  - sequential: each GPU one at a time (isolated baseline)
  - concurrent: all selected GPUs simultaneously (stresses shared PCIe bus)

Compare a suspect device against a healthy one of the same model. See
DEVICE5_STRAGGLER_DIAG.md for interpretation and the full test plan.

Usage (CUDA_VISIBLE_DEVICES must list the GPUs you want to address by cuda idx):
  # Isolated baseline for the three 3090s (cuda 1,3,5 in the 6-GPU group):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
    /home/remichu/miniconda3/envs/exl_minimax/bin/python util/diag_gpu_health.py \
    --devices 1,3,5 --mode sequential --duration 2

  # Same three, all at once:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
    /home/remichu/miniconda3/envs/exl_minimax/bin/python util/diag_gpu_health.py \
    --devices 1,3,5 --mode concurrent --duration 3

  # Default --mode both runs sequential then concurrent and prints a table.
"""

import argparse
import time

import torch


def bench_gemm(dev: int, duration: float, m: int = 4096) -> float:
    """fp16 matmul TFLOPS sustained for `duration` seconds."""
    torch.cuda.set_device(dev)
    a = torch.randn(m, m, device=f"cuda:{dev}", dtype=torch.float16)
    b = torch.randn(m, m, device=f"cuda:{dev}", dtype=torch.float16)
    for _ in range(5):
        torch.matmul(a, b)
    torch.cuda.synchronize()
    flops_per = 2 * m * m * m
    ops = 0
    t0 = time.perf_counter()
    t_end = t0 + duration
    while time.perf_counter() < t_end:
        torch.matmul(a, b)
        ops += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return flops_per * ops / dt / 1e12


def bench_pcie(dev: int, duration: float, n_elems: int = 16 * 1024 * 1024) -> float:
    """Pinned-host<->device copy GB/s sustained for `duration` seconds."""
    torch.cuda.set_device(dev)
    host = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
    devt = torch.empty(n_elems, dtype=torch.float32, device=f"cuda:{dev}")
    bytes_per = n_elems * 4
    for _ in range(5):
        devt.copy_(host)
        host.copy_(devt)
    torch.cuda.synchronize()
    rounds = 0
    t0 = time.perf_counter()
    t_end = t0 + duration
    while time.perf_counter() < t_end:
        devt.copy_(host)
        host.copy_(devt)
        rounds += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    # each round = one H2D + one D2H transfer
    return bytes_per * 2 * rounds / dt / 1e9


def bench_one(dev: int, duration: float) -> dict:
    return {
        "dev": dev,
        "name": torch.cuda.get_device_name(dev),
        "gemm_tflops": bench_gemm(dev, duration),
        "pcie_gbs": bench_pcie(dev, duration),
    }


def _worker(rank, devices, duration, q):
    dev = devices[rank]
    try:
        res = bench_one(dev, duration)
    except Exception as e:  # noqa
        res = {"dev": dev, "name": "?", "error": str(e)}
    q.put(res)


def run_sequential(devices, duration):
    results = []
    for dev in devices:
        torch.cuda.set_device(dev)
        r = bench_one(dev, duration)
        results.append(r)
    return results


def run_concurrent(devices, duration):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(i, devices, duration, q))
        for i in range(len(devices))
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    results = []
    while not q.empty():
        results.append(q.get())
    return sorted(results, key=lambda r: r["dev"])


def print_table(title, results):
    print(f"\n[{title}]")
    print(f"{'cuda':>4}  {'gemm_TFLOPS':>12}  {'pcie_GB/s':>10}  name")
    for r in results:
        if "error" in r:
            print(f"{r['dev']:>4}  ERROR: {r['error']}")
            continue
        print(f"{r['dev']:>4}  {r['gemm_tflops']:>12.1f}  {r['pcie_gbs']:>10.1f}  {r['name']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--devices", default="0,1,2,3,4,5", help="comma-separated cuda device indices to test")
    p.add_argument("--mode", choices=["sequential", "concurrent", "both"], default="both")
    p.add_argument("--duration", type=float, default=2.0, help="seconds per bench window")
    args = p.parse_args()

    devices = [int(x) for x in args.devices.split(",") if x.strip() != ""]
    print(f"Devices under test (cuda idx): {devices}")
    for d in devices:
        bdf = torch.cuda.get_device_properties(d).name
        print(f"  cuda:{d} = {bdf}")

    if args.mode in ("sequential", "both"):
        res = run_sequential(devices, args.duration)
        print_table("SEQUENTIAL (isolated baseline)", res)

    if args.mode in ("concurrent", "both"):
        res = run_concurrent(devices, args.duration)
        print_table("CONCURRENT (all GPUs at once)", res)

    print(
        "\nInterpretation: a healthy GPU keeps ~the same gemm_TFLOPS in both modes.\n"
        "A suspect that matches isolated but drops concurrent -> shared PCIe/riser.\n"
        "A suspect that drops even isolated -> card itself. See DEVICE5_STRAGGLER_DIAG.md."
    )


if __name__ == "__main__":
    main()
