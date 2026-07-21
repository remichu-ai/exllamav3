#!/usr/bin/env python
"""
Streaming weight-level KLD comparison: HF full model vs EXL3 quant.
Loads one tensor at a time from both safetensors sets — no full model in VRAM/RAM.

For linear (quantized) weights: dequantizes EXL3 trellis → BF16, compares with HF.
For non-linear weights (norms, embeddings, biases): direct BF16 comparison.

Metrics per tensor:
  - KLD row-wise: KL(softmax(row_hf) || softmax(row_exl3))  and reverse
  - MSE, RMSE, max absolute error, cosine similarity, SQNR
  - For norms/biases (1D): element-wise stats only

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/compute_weight_kld.py \
    --hf /home/remichu/gallama/models/GLM-5.2-Full \
    --exl3 /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

# Add repo root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from safetensors import safe_open
from exllamav3.modules.quant.exl3 import LinearEXL3


def parse_args():
    p = argparse.ArgumentParser(description="Streaming weight KLD: HF vs EXL3 quant")
    p.add_argument("--hf", required=True, help="HF model directory")
    p.add_argument("--exl3", required=True, help="EXL3 quant directory")
    p.add_argument("--device", default="cuda:0", help="Device for dequantization")
    p.add_argument("--max-tensors", type=int, default=0, help="Limit tensors (0 = all)")
    p.add_argument("--skip-small", type=int, default=0, help="Skip tensors with < N elements (0 = no skip)")
    p.add_argument("--output", default=None, help="Save detailed JSON results")
    return p.parse_args()


def list_safetensors(dirpath: str) -> list[str]:
    """Return sorted list of .safetensors files in directory."""
    files = sorted(
        f for f in os.listdir(dirpath) if f.endswith(".safetensors")
    )
    # Sort numerically by shard number
    def shard_key(name):
        import re
        m = re.search(r"(\d+)-of-", name)
        return int(m.group(1)) if m else 0
    return sorted(files, key=shard_key)


def iter_hf_tensors(hf_dir: str):
    """Yield (key, tensor_cpu) for all tensors in HF safetensors."""
    files = list_safetensors(hf_dir)
    for fname in files:
        path = os.path.join(hf_dir, fname)
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def load_exl3_tensors_for_key(exl3_dir: str, base_key: str) -> dict | None:
    """Load EXL3 quantization tensors for a given base key (e.g. 'model.layers.0.mlp.down_proj').

    Returns dict with keys: su, sv, suh, svh, trellis, mcg, mul1, bias
    Returns None if no EXL3 tensors found for this key.
    """
    needed = {
        f"{base_key}.suh",
        f"{base_key}.svh",
        f"{base_key}.trellis",
    }
    optional = {
        f"{base_key}.su",
        f"{base_key}.sv",
        f"{base_key}.mcg",
        f"{base_key}.mul1",
        f"{base_key}.bias",
    }

    result = {}
    files = list_safetensors(exl3_dir)

    for fname in files:
        path = os.path.join(exl3_dir, fname)
        with safe_open(path, framework="pt", device="cpu") as f:
            file_keys = set(f.keys())
            # Check needed keys
            for nk in needed:
                if nk in file_keys and nk not in result:
                    t = f.get_tensor(nk)
                    result[nk.split(".")[-1]] = t  # store as 'suh', 'svh', 'trellis'
            for ok in optional:
                if ok in file_keys and ok not in result:
                    t = f.get_tensor(ok)
                    result[ok.split(".")[-1]] = t

    # Check that we have at least trellis + one of su/suh + one of sv/svh
    has_trellis = "trellis" in result
    has_s = "su" in result or "suh" in result
    has_v = "sv" in result or "svh" in result

    if has_trellis and has_s and has_v:
        return result
    return None


def dequantize_weight(exl3_tensors: dict, device: torch.device) -> torch.Tensor:
    """Dequantize EXL3 weight tensors to a BF16 tensor on the given device.

    Uses LinearEXL3.get_weight_tensor() which applies full un-rotation
    (Hadamard + scales), yielding the original weight comparable to HF.
    """
    su = exl3_tensors.get("su")
    sv = exl3_tensors.get("sv")
    suh = exl3_tensors.get("suh")
    svh = exl3_tensors.get("svh")
    trellis = exl3_tensors.get("trellis")
    mcg = exl3_tensors.get("mcg")
    mul1 = exl3_tensors.get("mul1")

    if su is not None:
        su = su.to(device)
    if sv is not None:
        sv = sv.to(device)
    if suh is not None:
        suh = suh.to(device)
    if svh is not None:
        svh = svh.to(device)
    if mcg is not None:
        mcg = mcg.to(device)
    if mul1 is not None:
        mul1 = mul1.to(device)
    trellis = trellis.to(device)

    # Infer in_features/out_features from trellis shape and scale shapes
    K = trellis.shape[-1] // 16

    # Determine dimensions:
    # trellis shape is (tiles_h, tiles_w, K*16) where tiles = in/16 × out/16 for K=1,
    # or (tiles_h, tiles_w, K*16) for K>1
    # In EXL3: trellis shape = (out_features // 16, in_features // (16 // K), K * 16)
    # Wait, need to check. Let me look at how trellis is shaped.
    # From the packing code: trellis has shape (out_tiles, in_tiles_per_group, K*16)
    # where out_tiles = out_features // 16, and for K=1: in_tiles_per_group = in_features // 16
    # For K>1: in_tiles_per_group = in_features // (16 // K)

    if K == 1:
        in_features = trellis.shape[1] * 16
        out_features = trellis.shape[0] * 16
    else:
        # K > 1 means groups of 16/K in_features per tile row
        in_features = trellis.shape[1] * (16 // K)
        out_features = trellis.shape[0] * 16

    linear = LinearEXL3(
        config=None,
        in_features=in_features,
        out_features=out_features,
        su=su,
        sv=sv,
        suh=suh,
        svh=svh,
        trellis=trellis,
        mcg=mcg,
        mul1=mul1,
        bias=None,
        out_dtype=torch.bfloat16,
    )

    w = linear.get_weight_tensor()  # BF16 on device, un-rotated weight

    # Clean up
    del linear
    if su is not None: del su
    if sv is not None: del sv
    if suh is not None: del suh
    if svh is not None: del svh
    if mcg is not None: del mcg
    if mul1 is not None: del mul1
    del trellis

    return w


def _chunked_kld(hf_2d: torch.Tensor, ex_2d: torch.Tensor, chunk_size: int = 256) -> tuple[float, float, float, float]:
    """Compute per-row KLD in chunks to avoid OOM on large matrices."""
    n_rows = hf_2d.shape[0]
    kl_fwd_sum = 0.0
    kl_rev_sum = 0.0
    kl_fwd_max = 0.0
    kl_rev_max = 0.0

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        hf_chunk = hf_2d[start:end]
        ex_chunk = ex_2d[start:end]

        hf_probs = F.softmax(hf_chunk, dim=1)
        ex_probs = F.softmax(ex_chunk, dim=1)

        kl_fwd = (hf_probs * (torch.log(hf_probs + 1e-10) - torch.log(ex_probs + 1e-10))).sum(dim=1)
        kl_rev = (ex_probs * (torch.log(ex_probs + 1e-10) - torch.log(hf_probs + 1e-10))).sum(dim=1)

        kl_fwd_sum += kl_fwd.sum().item()
        kl_rev_sum += kl_rev.sum().item()
        kl_fwd_max = max(kl_fwd_max, kl_fwd.max().item())
        kl_rev_max = max(kl_rev_max, kl_rev.max().item())

        del hf_probs, ex_probs, kl_fwd, kl_rev

    return kl_fwd_sum / n_rows, kl_rev_sum / n_rows, kl_fwd_max, kl_rev_max


def _chunked_cosine(hf_2d: torch.Tensor, ex_2d: torch.Tensor, chunk_size: int = 1024) -> tuple[float, float]:
    """Compute per-row cosine similarity in chunks."""
    n_rows = hf_2d.shape[0]
    cos_sum = 0.0
    cos_min = 1.0
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        cos_sim = F.cosine_similarity(hf_2d[start:end], ex_2d[start:end], dim=1, eps=1e-8)
        cos_sum += cos_sim.sum().item()
        cos_min = min(cos_min, cos_sim.min().item())
    return cos_sum / n_rows, cos_min


def compute_metrics(hf_weight: torch.Tensor, exl3_weight: torch.Tensor, kld_chunk: int = 256) -> dict:
    """Compute comparison metrics between two weight tensors.

    Both should be on the same device and dtype.
    Returns dict of aggregate metrics.
    """
    hf = hf_weight.float()
    ex = exl3_weight.float()

    numel = hf.numel()
    result = {"numel": numel}

    # --- Element-wise error ---
    diff = hf - ex
    mse = (diff ** 2).mean().item()
    result["mse"] = mse
    result["rmse"] = math.sqrt(mse)
    result["max_abs_error"] = diff.abs().max().item()
    result["mean_abs_error"] = diff.abs().mean().item()

    # Relative Frobenius norm error
    hf_norm = hf.norm().item()
    if hf_norm > 0:
        result["rfn_error"] = diff.norm().item() / hf_norm
    else:
        result["rfn_error"] = 0.0

    # --- SQNR ---
    signal_power = (hf ** 2).sum().item()
    noise_power = (diff ** 2).sum().item() + 1e-10
    result["sqnr_db"] = 10.0 * math.log10(signal_power / noise_power)

    # --- Cosine similarity ---
    if hf.dim() == 2:
        cos_mean, cos_min = _chunked_cosine(hf, ex)
        result["cosine_sim_mean"] = cos_mean
        result["cosine_sim_min"] = cos_min
    elif hf.dim() == 1:
        cos_sim = F.cosine_similarity(hf.unsqueeze(0), ex.unsqueeze(0), eps=1e-8)
        result["cosine_sim_mean"] = cos_sim.item()
        result["cosine_sim_min"] = cos_sim.item()

    # --- Per-row KLD (chunked) ---
    if hf.dim() == 2:
        kld_fwd, kld_rev, kld_fwd_max, kld_rev_max = _chunked_kld(hf, ex, kld_chunk)
        result["kld_forward_mean"] = kld_fwd
        result["kld_reverse_mean"] = kld_rev
        result["kld_forward_max"] = kld_fwd_max
        result["kld_reverse_max"] = kld_rev_max
    elif hf.dim() == 1:
        hf_probs = F.softmax(hf, dim=0)
        ex_probs = F.softmax(ex, dim=0)
        kl = (hf_probs * (torch.log(hf_probs + 1e-10) - torch.log(ex_probs + 1e-10))).sum()
        result["kld_forward_mean"] = kl.item()
        result["kld_reverse_mean"] = (ex_probs * (torch.log(ex_probs + 1e-10) - torch.log(hf_probs + 1e-10))).sum().item()

    return result


def is_linear_weight(key: str) -> bool:
    """Check if an HF key corresponds to a linear layer weight (not norm/embedding/bias)."""
    # Norms, embeddings, biases are not quantized
    if "layernorm" in key or "norm" in key:
        return False
    if "embed" in key:
        return False
    if key.endswith(".bias"):
        return False
    # Linear weights end with .weight
    if not key.endswith(".weight"):
        return False
    return True


def hf_key_to_exl3_base(hf_key: str) -> str | None:
    """Convert HF weight key to EXL3 base key (strip .weight suffix)."""
    if hf_key.endswith(".weight"):
        return hf_key[:-7]  # remove ".weight"
    return None


def format_key_short(key: str, max_len: int = 70) -> str:
    """Shorten a key for display."""
    if len(key) <= max_len:
        return key
    # Keep start and end
    parts = key.split(".")
    if len(parts) <= 3:
        return key[:max_len - 3] + "..."
    # Show first and last two parts
    short = ".".join(parts[:2]) + "..." + ".".join(parts[-2:])
    if len(short) > max_len:
        short = short[:max_len - 3] + "..."
    return short


def main():
    args = parse_args()
    device = torch.device(args.device)

    print("=" * 80)
    print("Streaming weight KLD comparison")
    print(f"  HF model:   {args.hf}")
    print(f"  EXL3 quant: {args.exl3}")
    print(f"  Device:     {device}")
    print("=" * 80)

    # Collect all HF weight keys and their tensor file locations
    print("\n[1/2] Indexing HF tensors...")
    hf_file_map = {}  # key -> (filename,)
    files = list_safetensors(args.hf)
    for fname in files:
        path = os.path.join(args.hf, fname)
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                hf_file_map[key] = fname

    print(f"  Total HF tensors: {len(hf_file_map)}")

    # Separate linear weights from non-linear tensors
    linear_keys = []
    nonlinear_keys = []
    for key in sorted(hf_file_map.keys()):
        if is_linear_weight(key):
            linear_keys.append(key)
        else:
            nonlinear_keys.append(key)

    print(f"  Linear weights (need dequant): {len(linear_keys)}")
    print(f"  Non-linear tensors (direct):   {len(nonlinear_keys)}")

    if args.max_tensors > 0:
        linear_keys = linear_keys[:args.max_tensors]
        print(f"  Limited to {args.max_tensors} tensors")

    # --- Phase 1: Non-linear tensors (norms, embeddings, biases) ---
    print("\n[2/2] Comparing tensors...\n")

    all_results = []
    aggregate = defaultdict(float)
    tensor_count = 0

    # --- Non-linear first (fast, no dequant needed) ---
    print(f"{'Tensor':<60} {'MSE':>12} {'RMSE':>10} {'MaxErr':>10} {'CosSim':>10} {'SQNR':>10}")
    print("-" * 112)

    for key in nonlinear_keys:
        if args.skip_small > 0:
            # Need to peek at shape - load from safetensors
            path = os.path.join(args.hf, hf_file_map[key])
            with safe_open(path, framework="pt", device="cpu") as f:
                hf_tensor = f.get_tensor(key)
            if hf_tensor.numel() < args.skip_small:
                continue

            hf_tensor = hf_tensor.to(device=device, dtype=torch.float32)
        else:
            path = os.path.join(args.hf, hf_file_map[key])
            with safe_open(path, framework="pt", device="cpu") as f:
                hf_tensor = f.get_tensor(key)
            hf_tensor = hf_tensor.to(device=device, dtype=torch.float32)

        # For non-linear tensors in EXL3, they're stored as-is (BF16)
        # The key in EXL3 is the same as HF
        exl3_tensor = None
        for ef in list_safetensors(args.exl3):
            epath = os.path.join(args.exl3, ef)
            with safe_open(epath, framework="pt", device="cpu") as f:
                if key in f.keys():
                    exl3_tensor = f.get_tensor(key)
                    break

        if exl3_tensor is None:
            print(f"  [SKIP] {format_key_short(key):<58} (not found in EXL3)")
            continue

        exl3_tensor = exl3_tensor.to(device=device, dtype=torch.float32)

        metrics = compute_metrics(hf_tensor, exl3_tensor)
        metrics["key"] = key
        metrics["type"] = "nonlinear"
        all_results.append(metrics)

        print(f"  {format_key_short(key):<58} "
              f"{metrics['mse']:>12.6e} {metrics['rmse']:>10.6f} "
              f"{metrics['max_abs_error']:>10.6f} {metrics.get('cosine_sim_mean', 0):>10.6f} "
              f"{metrics['sqnr_db']:>10.2f}")

        # Aggregate
        for mk in ["mse", "rmse", "max_abs_error", "sqnr_db"]:
            aggregate[f"sum_{mk}"] += metrics.get(mk, 0)
        aggregate["count"] += 1
        tensor_count += 1

        del hf_tensor, exl3_tensor
        torch.cuda.empty_cache()

    # --- Linear weights (need EXL3 dequant) ---
    print(f"\n{'Tensor':<60} {'MSE':>12} {'RMSE':>10} {'MaxErr':>10} {'CosSim':>10} {'SQNR':>10} {'KLD_fwd':>10}")
    print("-" * 122)

    t0 = time.perf_counter()
    for i, key in enumerate(linear_keys):
        iter_t0 = time.perf_counter()

        # Load HF weight
        path = os.path.join(args.hf, hf_file_map[key])
        with safe_open(path, framework="pt", device="cpu") as f:
            hf_tensor = f.get_tensor(key)

        if args.skip_small > 0 and hf_tensor.numel() < args.skip_small:
            continue

        hf_tensor = hf_tensor.to(device=device, dtype=torch.float32)

        # Find corresponding EXL3 tensors
        exl3_base = hf_key_to_exl3_base(key)
        if exl3_base is None:
            print(f"  [SKIP] {format_key_short(key):<58} (no base key)")
            del hf_tensor
            continue

        exl3_tensors = load_exl3_tensors_for_key(args.exl3, exl3_base)

        if exl3_tensors is None:
            # Maybe stored as non-quantized in EXL3? Check for direct match
            exl3_direct = None
            for ef in list_safetensors(args.exl3):
                epath = os.path.join(args.exl3, ef)
                with safe_open(epath, framework="pt", device="cpu") as f:
                    if key in f.keys():
                        exl3_direct = f.get_tensor(key)
                        break
            if exl3_direct is not None:
                exl3_direct = exl3_direct.to(device=device, dtype=torch.float32)
                metrics = compute_metrics(hf_tensor, exl3_direct)
                metrics["key"] = key
                metrics["type"] = "linear_direct"
                all_results.append(metrics)
                print(f"  {format_key_short(key):<58} "
                      f"{metrics['mse']:>12.6e} {metrics['rmse']:>10.6f} "
                      f"{metrics['max_abs_error']:>10.6f} {metrics.get('cosine_sim_mean', 0):>10.6f} "
                      f"{metrics['sqnr_db']:>10.2f} {'-':>10}")
                for mk in ["mse", "rmse", "max_abs_error", "sqnr_db"]:
                    aggregate[f"sum_{mk}"] += metrics.get(mk, 0)
                aggregate["count"] += 1
                tensor_count += 1
                del hf_tensor, exl3_direct
                torch.cuda.empty_cache()
                continue
            else:
                print(f"  [SKIP] {format_key_short(key):<58} (no EXL3 tensors found)")
                del hf_tensor
                continue

        # Dequantize
        try:
            exl3_weight = dequantize_weight(exl3_tensors, device)
        except Exception as e:
            print(f"  [ERROR] {format_key_short(key):<58} dequant failed: {e}")
            del hf_tensor
            torch.cuda.empty_cache()
            continue

        # Compare
        metrics = compute_metrics(hf_tensor, exl3_weight)
        metrics["key"] = key
        metrics["type"] = "linear"
        metrics["time_s"] = time.perf_counter() - iter_t0
        all_results.append(metrics)

        print(f"  {format_key_short(key):<58} "
              f"{metrics['mse']:>12.6e} {metrics['rmse']:>10.6f} "
              f"{metrics['max_abs_error']:>10.6f} {metrics.get('cosine_sim_mean', 0):>10.6f} "
              f"{metrics['sqnr_db']:>10.2f} {metrics.get('kld_forward_mean', 0):>10.6f}")

        for mk in ["mse", "rmse", "max_abs_error", "sqnr_db", "kld_forward_mean", "kld_reverse_mean"]:
            if mk in metrics:
                aggregate[f"sum_{mk}"] += metrics.get(mk, 0)
        aggregate["count"] += 1
        tensor_count += 1

        del hf_tensor, exl3_weight
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0

    # --- Summary ---
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Tensors compared:  {tensor_count}")
    print(f"  Total time:        {elapsed:.1f}s")

    if aggregate["count"] > 0:
        n = aggregate["count"]
        print(f"\n  Averages over {n} tensors:")
        for metric in ["mse", "rmse", "max_abs_error", "sqnr_db", "kld_forward_mean", "kld_reverse_mean"]:
            sk = f"sum_{metric}"
            if sk in aggregate:
                print(f"    {metric:<25s}: {aggregate[sk]/n:.6f}")

    # Save detailed results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({
                "hf_dir": args.hf,
                "exl3_dir": args.exl3,
                "device": str(device),
                "tensor_count": tensor_count,
                "elapsed_s": elapsed,
                "results": all_results,
            }, f, indent=2)
        print(f"\n  Detailed results saved to: {args.output}")


if __name__ == "__main__":
    main()
