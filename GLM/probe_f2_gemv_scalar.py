#!/usr/bin/env python
"""F2 Track B: scalar FMA M=1 GEMV — correctness + speed probe.

Compares the new scalar-FMA `exl3_gemv` (Track B) against the production
cooperative `exl3_gemm` at M=1 on real GLM-5.2 mini-quant layer tensors.

Gates:
  G1 correctness: exl3_gemv vs reconstruct+torch.matmul (gold reference).
  G2 speed:       exl3_gemv vs exl3_gemm M=1, us/call.

Usage (single GPU, kernel-level only — no model load):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f2_gemv_scalar.py
"""
import os, sys, time, glob, torch
import numpy as np
from exllamav3.ext import exllamav3_ext as ext

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
DEVICE = "cuda"
N_ITERS = 200          # timing iterations
N_WARMUP = 20


def load_layer_tensors():
    """Load real trellis/suh/svh tensors from the mini model safetensors."""
    from safetensors.torch import safe_open
    shards = sorted(glob.glob(os.path.join(MINI, "*.safetensors")))
    wanted_suffixes = [
        "q_b_proj",
        "o_proj",
        "gate_proj",
        "down_proj",
        "up_proj",
    ]
    # Gather all keys across shards, and find the first prefix matching each wanted suffix.
    # A key like "model.layers.0.mlp.gate_proj.trellis" has prefix "model.layers.0.mlp.gate_proj".
    result = {}
    all_keys = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                all_keys[k] = shard

    for suf in wanted_suffixes:
        # Find the first key that contains ".{suf}.trellis"
        target = f".{suf}.trellis"
        prefix = None
        for k in all_keys:
            if k.endswith(target):
                prefix = k[:-len(".trellis")]
                break
        if prefix is None:
            continue
        # Load all tensors under this prefix
        tensors = {}
        for k, shard in all_keys.items():
            if k.startswith(prefix + "."):
                short = k[len(prefix) + 1:]
                with safe_open(shard, framework="pt", device="cpu") as f:
                    tensors[short] = f.get_tensor(k)
        result[suf] = {"prefix": prefix, "tensors": tensors}
    return result


def make_linear_from_tensors(tensors, device):
    """Reconstruct the trellis/K/mcg/mul1/suh/svh from loaded safetensors dict."""
    trellis = tensors["trellis"].to(device)
    suh = tensors.get("suh")
    svh = tensors.get("svh")
    if suh is not None: suh = suh.to(device)
    if svh is not None: svh = svh.to(device)
    K = trellis.shape[-1] // 16
    mcg = "mcg" in tensors and bool(tensors["mcg"].any())
    mul1 = "mul1" in tensors and bool(tensors["mul1"].any())
    # Determine in_features / out_features from trellis shape
    in_features = trellis.shape[0] * 16
    out_features = trellis.shape[1] * 16
    return {
        "trellis": trellis,
        "suh": suh,
        "svh": svh,
        "K": K,
        "mcg": mcg,
        "mul1": mul1,
        "in_features": in_features,
        "out_features": out_features,
    }


def bench_kernel(fn, n_iters=N_ITERS, n_warmup=N_WARMUP):
    """Time a kernel fn (no args — closure) and return us/call."""
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / n_iters  # us/call


def main():
    torch.manual_seed(42)
    print(f"=== F2 Track B probe: scalar FMA GEMV ===")
    print(f"Device: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
    print()

    # Load real tensors
    print("Loading real mini-quant layer tensors...")
    layers = load_layer_tensors()
    if not layers:
        print("ERROR: no layer tensors found in", MINI)
        sys.exit(1)

    print(f"Loaded {len(layers)} layer types: {list(layers.keys())}")
    print()

    # ---- G1: Correctness vs reconstruct+matmul ----
    print("=" * 80)
    print("G1: Correctness — exl3_gemv vs reconstruct + torch.matmul (gold reference)")
    print("=" * 80)
    print(f"{'layer':<30} {'k→n':<14} {'max_abs':>10} {'mean_abs':>10} {'relmean':>10}  status")
    print("-" * 90)

    all_correct = True
    layer_data = {}
    for name, info in sorted(layers.items()):
        d = make_linear_from_tensors(info["tensors"], DEVICE)
        in_f = d["in_features"]
        out_f = d["out_features"]
        K = d["K"]
        cb_label = "mcg" if d["mcg"] else ("mul1" if d["mul1"] else "cb0")

        x = torch.randn(1, in_f, dtype=torch.half, device=DEVICE)

        # Gold reference: reconstruct full fp16 weight, then matmul
        w = torch.empty(in_f, out_f, dtype=torch.half, device=DEVICE)
        ext.reconstruct(w, d["trellis"], K, d["mcg"], d["mul1"])
        # Apply Hadamard pre/post to match what gemv does internally
        xh = torch.empty_like(x)
        if d["suh"] is not None:
            ext.had_r_128(x, xh, d["suh"], None, 1.0)
            x_used = xh
        else:
            x_used = x
        ref = (x_used.float() @ w.float())
        if d["svh"] is not None:
            ext.had_r_128(ref, ref, None, d["svh"], 1.0)

        # Track B gemv (with Hadamard scales applied internally)
        y = torch.empty(1, out_f, dtype=torch.float32, device=DEVICE)
        xh_buf = torch.empty(1, in_f, dtype=torch.half, device=DEVICE)
        ext.exl3_gemv(x, d["trellis"], y, d["suh"], xh_buf, d["svh"], d["mcg"], d["mul1"])

        diff = (y.float() - ref).abs()
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        ref_mean_abs = float(ref.abs().mean())
        relmean = mean_abs / ref_mean_abs if ref_mean_abs > 0 else float("inf")
        ok = relmean < 0.001
        if not ok:
            all_correct = False

        shape_str = f"{in_f}→{out_f}"
        print(f"{name:<30} {shape_str:<14} {max_abs:>10.5f} {mean_abs:>10.6f} {relmean:>10.6f}  {'OK' if ok else 'FAIL'}")
        layer_data[name] = d

    print()
    if not all_correct:
        print("G1 FAILED — correctness gate not met. Investigate before speed bench.")
        return

    print("G1 PASSED — all layers relmean < 0.001")
    print()

    # ---- G2: Speed A/B ----
    print("=" * 80)
    print("G2: Speed — exl3_gemv (Track B scalar) vs exl3_gemm (production cooperative)")
    print("=" * 80)
    print(f"{'layer':<30} {'k→n':<14} {'gemm us':>10} {'gemv us':>10} {'speedup':>10}  SPLIT_K")
    print("-" * 90)

    wins = 0
    total = 0
    for name, d in sorted(layer_data.items()):
        in_f = d["in_features"]
        out_f = d["out_features"]
        K = d["K"]
        x = torch.randn(1, in_f, dtype=torch.half, device=DEVICE)
        xh_buf = torch.empty(1, in_f, dtype=torch.half, device=DEVICE)
        suh = d["suh"]
        svh = d["svh"]

        # exl3_gemm M=1
        # signature: exl3_gemm(A, B, C, suh, A_had, svh, force_shape_idx, mcg, mul1, force_num_sms)
        y_gemm = torch.empty(1, out_f, dtype=torch.float32, device=DEVICE)
        mcg_int = 1 if d["mcg"] else 0
        mul1_int = 1 if d["mul1"] else 0
        def run_gemm():
            ext.exl3_gemm(x, d["trellis"], y_gemm, suh, xh_buf, svh, -1, mcg_int, mul1_int, 0)
        us_gemm = bench_kernel(run_gemm)

        # exl3_gemv M=1 (Track B)
        y_gemv = torch.empty(1, out_f, dtype=torch.float32, device=DEVICE)
        def run_gemv():
            ext.exl3_gemv(x, d["trellis"], y_gemv, suh, xh_buf, svh, d["mcg"], d["mul1"])
        us_gemv = bench_kernel(run_gemv)

        speedup = us_gemm / us_gemv
        total += 1
        if speedup >= 1.15:
            wins += 1

        shape_str = f"{in_f}→{out_f}"
        print(f"{name:<30} {shape_str:<14} {us_gemm:>10.2f} {us_gemv:>10.2f} {speedup:>9.2f}x  (auto)")

    print()
    print(f"G2 result: {wins}/{total} shapes beat exl3_gemm by >=1.15x")
    if wins >= total // 2:
        print("G2 PASSED — gemv is faster on at least half the shapes")
    else:
        print("G2 MARGINAL — gemv not consistently faster; consider tuning SPLIT_K")


if __name__ == "__main__":
    main()
