"""Layer-by-layer TP output comparison for MiniMax-M3 sandwich model.

Runs a single prefill (no decode) and captures hidden states after each layer,
comparing 1-GPU TP vs non-TP, and 2-GPU TP vs 1-GPU TP.
"""

from __future__ import annotations
import argparse, json, hashlib, os, sys, time, traceback
from pathlib import Path
from typing import Any

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE

DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich"
DEFAULT_REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TP layer-by-layer debug")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-len", type=int, default=1025)
    parser.add_argument("--max-new-tokens", type=int, default=0, help="0 = prefill only")
    parser.add_argument("--cache-size", type=int, default=None)
    parser.add_argument("--use-per-device", default=None, help="For 2-GPU forced split")
    parser.add_argument("--tp-devices", default="0,4")
    parser.add_argument("--tp-backend", default="native")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def stable_sha256(values: list[int]) -> str:
    payload = ",".join(str(v) for v in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hook_layer_outputs(model: Model, layer_hs: dict[int, torch.Tensor]):
    """Install hooks that capture hidden states after each attention+MLP module pair."""
    # We'll hook each module's forward and capture its output
    for idx, module in enumerate(model.modules):
        module._tp_debug_idx = idx

    original_forwards = {}

    for idx, module in enumerate(model.modules):
        def make_hook(layer_idx):
            def hook(module_instance, input_tensor, output_tensor):
                layer_hs[layer_idx] = output_tensor.detach().clone()
            return hook
        original_forwards[idx] = module.forward
        module.register_forward_hook(make_hook(idx))

    return original_forwards


def load_model_tp(
    model_dir: str,
    tp_devices: list[int],
    tp_output_device: int,
    tp_backend: str,
    use_per_device: list[float] | None,
    cache_size: int,
    max_batch_size: int,
    max_chunk_size: int,
    verbose: bool,
) -> tuple[Model, Cache]:
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, max_batch_size=max_batch_size)
    num_devices = torch.cuda.device_count()

    if len(tp_devices) == 1 and tp_devices[0] == tp_output_device:
        # Single-GPU TP (should match non-TP)
        if use_per_device is not None:
            use_per_device_padded = list(use_per_device)
            while len(use_per_device_padded) < num_devices:
                use_per_device_padded.append(-1.0)
            model.load(
                tensor_p=True,
                use_per_device=use_per_device_padded,
                tp_output_device=tp_output_device,
                tp_backend=tp_backend,
                progressbar=True,
                max_batch_size=max_batch_size,
                max_chunk_size=max_chunk_size,
                verbose=verbose,
            )
        else:
            reserve_per_device = [-1.0] * num_devices
            reserve_per_device[tp_output_device] = 0.0
            model.load(
                tensor_p=True,
                reserve_per_device=reserve_per_device,
                tp_output_device=tp_output_device,
                tp_backend=tp_backend,
                progressbar=True,
                max_batch_size=max_batch_size,
                max_chunk_size=max_chunk_size,
                verbose=verbose,
            )
    else:
        # Multi-GPU TP
        if use_per_device is not None:
            use_per_device_padded = list(use_per_device)
            while len(use_per_device_padded) < num_devices:
                use_per_device_padded.append(-1.0)
            model.load(
                tensor_p=True,
                use_per_device=use_per_device_padded,
                tp_output_device=tp_output_device,
                tp_backend=tp_backend,
                progressbar=True,
                max_batch_size=max_batch_size,
                max_chunk_size=max_chunk_size,
                verbose=verbose,
            )
        else:
            reserve_per_device = [-1.0] * num_devices
            for d in tp_devices:
                reserve_per_device[d] = 0.0
            model.load(
                tensor_p=True,
                reserve_per_device=reserve_per_device,
                tp_output_device=tp_output_device,
                tp_backend=tp_backend,
                progressbar=True,
                max_batch_size=max_batch_size,
                max_chunk_size=max_chunk_size,
                verbose=verbose,
            )
    return model, cache


def load_model_non_tp(
    model_dir: str,
    use_per_device: list[float] | None,
    cache_size: int,
    max_batch_size: int,
    max_chunk_size: int,
    verbose: bool,
) -> tuple[Model, Cache]:
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, max_batch_size=max_batch_size)
    model.load(
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=max_batch_size,
        max_chunk_size=max_chunk_size,
        verbose=verbose,
    )
    return model, cache


def run_prefill_and_capture(
    model: Model,
    cache: Cache,
    input_ids: list[int],
    seq_len: int,
    max_new_tokens: int,
    max_chunk_size: int,
) -> tuple[dict[int, torch.Tensor], torch.Tensor | None]:
    """Run prefill (and optionally decode), capturing layer hidden states."""
    input_tensor = torch.tensor([input_ids[:seq_len]], dtype=torch.long)

    layer_hs: dict[int, torch.Tensor] = {}

    # Hook into model modules
    hooks = []
    for idx, module in enumerate(model.modules):
        def make_hook(layer_idx):
            def hook(module_instance, args, kwargs, output):
                if isinstance(output, torch.Tensor):
                    layer_hs[layer_idx] = output.detach().cpu().clone()
                elif isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                    layer_hs[layer_idx] = output[0].detach().cpu().clone()
            return hook
        hooks.append(module.register_forward_hook(make_hook(idx), with_kwargs=True))

    # Prefill
    prefill_ids = input_tensor[:, :-1] if max_new_tokens > 0 else input_tensor
    decode_ids = input_tensor[:, -1:] if max_new_tokens > 0 else None

    prefill_chunk_size = min(max_chunk_size, prefill_ids.shape[-1])
    for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
        chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
        params = {
            "attn_mode": "flash_attn",
            "block_table": torch.arange(cache.max_num_tokens // PAGE_SIZE, dtype=torch.int32).unsqueeze(0),
            "cache": cache,
            "cache_seqlens": torch.full((1,), chunk_start, dtype=torch.int32),
            "minimax_m3_dense_attn": True,
        }
        model.prefill(prefill_ids[:, chunk_start:chunk_end], params=params)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Decode
    decode_logits = None
    if max_new_tokens > 0 and decode_ids is not None:
        for step in range(max_new_tokens):
            params = {
                "attn_mode": "flash_attn",
                "block_table": torch.arange(cache.max_num_tokens // PAGE_SIZE, dtype=torch.int32).unsqueeze(0),
                "cache": cache,
                "cache_seqlens": torch.full((1,), prefill_ids.shape[-1] + step, dtype=torch.int32),
                "minimax_m3_dense_attn": True,
            }
            logits = model.forward(decode_ids, params=params)
            if logits is not None:
                decode_logits = logits.detach().cpu().clone()
                next_token = int(torch.argmax(logits[0, -1].float()).item())
                decode_ids = torch.tensor([[next_token]], dtype=torch.long)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Remove hooks
    for h in hooks:
        h.remove()

    return layer_hs, decode_logits


def compare_layer_states(
    name_a: str,
    name_b: str,
    hs_a: dict[int, torch.Tensor],
    hs_b: dict[int, torch.Tensor],
    tolerance: float = 1e-5,
) -> list[dict]:
    results = []
    all_indices = sorted(set(hs_a.keys()) | set(hs_b.keys()))
    for idx in all_indices:
        a = hs_a.get(idx)
        b = hs_b.get(idx)
        if a is None and b is None:
            continue
        if a is None:
            results.append({"layer": idx, "status": "MISSING_A", "note": "only in B"})
            continue
        if b is None:
            results.append({"layer": idx, "status": "MISSING_B", "note": "only in A"})
            continue

        if a.shape != b.shape:
            results.append({
                "layer": idx,
                "status": "SHAPE_MISMATCH",
                "shape_a": list(a.shape),
                "shape_b": list(b.shape),
            })
            continue

        diff = (a.float() - b.float()).abs()
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        match = max_diff < tolerance
        results.append({
            "layer": idx,
            "status": "OK" if match else "DIFF",
            "max_diff": max_diff,
            "mean_diff": mean_diff,
            "shape": list(a.shape),
        })
    return results


def main() -> None:
    args = parse_args()

    # Load reference fixture
    reference_path = Path(args.reference)
    with reference_path.open("r", encoding="utf-8") as f:
        reference = json.load(f)

    case = reference["cases"].get(str(args.seq_len))
    if case is None:
        available = sorted(reference["cases"].keys(), key=int)
        print(f"ERROR: seq_len {args.seq_len} not in fixture. Available: {available}")
        sys.exit(1)

    input_ids = case["input_ids"]
    max_new_tokens = args.max_new_tokens
    if max_new_tokens > 0 and max_new_tokens > len(case["generated_ids"]):
        max_new_tokens = len(case["generated_ids"])

    required_tokens = args.seq_len + max_new_tokens
    cache_size = args.cache_size or ((required_tokens + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    max_chunk_size = min(cache_size, 2048)

    print(f"Device names: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
    print(f"seq_len={args.seq_len}, max_new_tokens={max_new_tokens}, cache_size={cache_size}")

    # Parse per-device limits
    use_per_device = None
    if args.use_per_device:
        use_per_device = [float(x.strip()) for x in args.use_per_device.split(",")]

    tp_devices = [int(x.strip()) for x in args.tp_devices.split(",")]
    tp_output_device = tp_devices[0]

    results = {}

    # ── Test 1: non-TP single-GPU baseline ───────────────────────
    print("\n" + "=" * 70)
    print("Test 1: non-TP single-GPU (GPU 4)")
    print("=" * 70)
    try:
        m1, c1 = load_model_non_tp(
            args.model_dir, use_per_device, cache_size, 1, max_chunk_size, args.verbose
        )
        hs1, logits1 = run_prefill_and_capture(m1, c1, input_ids, args.seq_len, max_new_tokens, max_chunk_size)
        results["non_tp"] = {
            "logits_sha256": stable_sha256(logits1.flatten().tolist()) if logits1 is not None else None,
            "num_layers": len(hs1),
            "final_layer_norm": float(hs1.get(max(hs1.keys()), torch.zeros(1)).norm().item()) if hs1 else 0,
        }
        print(f"  Layers captured: {len(hs1)}")
        print(f"  Final hidden norm: {results['non_tp']['final_layer_norm']:.6f}")
        if logits1 is not None:
            print(f"  Logits SHA256: {results['non_tp']['logits_sha256']}")
        m1.unload()
    except Exception as e:
        print(f"  FAILED: {e}")
        traceback.print_exc()

    # ── Test 2: 1-GPU TP (should match non-TP) ───────────────────
    print("\n" + "=" * 70)
    print("Test 2: 1-GPU TP (GPU 4 only)")
    print("=" * 70)
    try:
        m2, c2 = load_model_tp(
            args.model_dir,
            tp_devices=[tp_output_device],
            tp_output_device=tp_output_device,
            tp_backend=args.tp_backend,
            use_per_device=use_per_device,
            cache_size=cache_size,
            max_batch_size=1,
            max_chunk_size=max_chunk_size,
            verbose=args.verbose,
        )
        hs2, logits2 = run_prefill_and_capture(m2, c2, input_ids, args.seq_len, max_new_tokens, max_chunk_size)
        results["1gpu_tp"] = {
            "logits_sha256": stable_sha256(logits2.flatten().tolist()) if logits2 is not None else None,
            "num_layers": len(hs2),
            "final_layer_norm": float(hs2.get(max(hs2.keys()), torch.zeros(1)).norm().item()) if hs2 else 0,
        }

        # Compare against non-TP
        if "non_tp" in results and hs1:
            comparison = compare_layer_states("non_tp", "1gpu_tp", hs1, hs2)
            ok = all(c["status"] == "OK" for c in comparison)
            print(f"  vs non-TP: {'✅ MATCH' if ok else '❌ DIVERGENCE'}")
            for c in comparison:
                if c["status"] != "OK":
                    print(f"    Layer {c['layer']}: {c['status']} max_diff={c.get('max_diff', 'N/A'):.2e}")
        else:
            print(f"  Layers captured: {len(hs2)}")

        m2.unload()
        del hs2, logits2
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  FAILED: {e}")
        traceback.print_exc()

    # ── Test 3: 2-GPU TP forced split ────────────────────────────
    print("\n" + "=" * 70)
    print(f"Test 3: 2-GPU TP (devices {tp_devices})")
    if args.use_per_device:
        print(f"  use_per_device: {args.use_per_device}")
    else:
        print("  auto-split (reserve_per_device)")
    print("=" * 70)
    try:
        m3, c3 = load_model_tp(
            args.model_dir,
            tp_devices=tp_devices,
            tp_output_device=tp_output_device,
            tp_backend=args.tp_backend,
            use_per_device=use_per_device,
            cache_size=cache_size,
            max_batch_size=1,
            max_chunk_size=max_chunk_size,
            verbose=args.verbose,
        )
        hs3, logits3 = run_prefill_and_capture(m3, c3, input_ids, args.seq_len, max_new_tokens, max_chunk_size)
        results["2gpu_tp"] = {
            "logits_sha256": stable_sha256(logits3.flatten().tolist()) if logits3 is not None else None,
            "num_layers": len(hs3),
            "final_layer_norm": float(hs3.get(max(hs3.keys()), torch.zeros(1)).norm().item()) if hs3 else 0,
        }

        # Compare against 1-GPU TP
        if "1gpu_tp" in results and hs2:
            comparison = compare_layer_states("1gpu_tp", "2gpu_tp", hs2, hs3)
            ok = all(c["status"] == "OK" for c in comparison)
            print(f"  vs 1-GPU TP: {'✅ MATCH' if ok else '❌ DIVERGENCE'}")
            for c in comparison:
                if c["status"] != "OK":
                    print(f"    Layer {c['layer']}: {c['status']} max_diff={c.get('max_diff', 'N/A'):.2e}")
        else:
            print(f"  Layers captured: {len(hs3)}")

        m3.unload()
    except Exception as e:
        print(f"  FAILED: {e}")
        traceback.print_exc()

    # ── Summary ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for key, val in results.items():
        print(f"  {key}: {json.dumps(val)}")


if __name__ == "__main__":
    main()
