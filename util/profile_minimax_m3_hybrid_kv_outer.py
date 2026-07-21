from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE


DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich"
DEFAULT_REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile MiniMax-M3 hybrid vs hybrid_kv_outer sparse prefill")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-len", type=int, default=32769)
    parser.add_argument("--modes", default="hybrid,hybrid_kv_outer")
    parser.add_argument("--profile-layer", default="all", help="Layer index, comma-separated indices, or 'all'")
    parser.add_argument("--use-per-device", default="80")
    parser.add_argument("--reserve-per-device", default=None)
    parser.add_argument("--max-chunk-size", type=int, default=None)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--sparse-kv-outer-block-q", type=int, default=None)
    parser.add_argument("--sparse-kv-outer-block-d", type=int, default=None)
    parser.add_argument("--sparse-kv-outer-fused", action="store_true")
    parser.add_argument("--sparse-kv-outer-fused-state", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def parse_float_list(value: str | None) -> list[float] | None:
    if value is None:
        return None
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_profile_layer(value: str) -> bool | int | list[int]:
    value = value.strip().lower()
    if value in ("all", "true"):
        return True
    if "," in value:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    return int(value)


def reset_runtime_state(model: Model, cache: Cache) -> None:
    with torch.inference_mode():
        for tensor in cache.get_all_tensors():
            if tensor is not None:
                tensor.zero_()
        for module in getattr(model, "modules", []):
            index_caches = getattr(module, "minimax_m3_index_k_caches", None)
            if isinstance(index_caches, dict):
                index_caches.clear()
            if hasattr(module, "_all_cache_modules"):
                for sub_module in module._all_cache_modules:
                    sub_index_caches = getattr(sub_module, "minimax_m3_index_k_caches", None)
                    if isinstance(sub_index_caches, dict):
                        sub_index_caches.clear()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_params(
    mode: str,
    cache: Cache,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    profile_layer: bool | int | list[int],
    sparse_kv_outer_block_q: int | None,
    sparse_kv_outer_block_d: int | None,
    sparse_kv_outer_fused: bool,
    sparse_kv_outer_fused_state: bool,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": cache_seqlens,
        "minimax_m3_sparse_attention": mode,
        "minimax_m3_sparse_kv_outer_profile": profile_layer,
    }
    if sparse_kv_outer_block_q is not None:
        params["minimax_m3_sparse_kv_outer_block_q"] = sparse_kv_outer_block_q
    if sparse_kv_outer_block_d is not None:
        params["minimax_m3_sparse_kv_outer_block_d"] = sparse_kv_outer_block_d
    if sparse_kv_outer_fused:
        params["minimax_m3_sparse_kv_outer_fused"] = True
    if sparse_kv_outer_fused_state:
        params["minimax_m3_sparse_kv_outer_fused_state"] = True
    return params


def main() -> None:
    args = parse_args()
    modes = [mode.strip().lower() for mode in args.modes.split(",") if mode.strip()]
    profile_layer = parse_profile_layer(args.profile_layer)

    reference_path = Path(args.reference)
    with reference_path.open("r", encoding="utf-8") as f:
        reference = json.load(f)
    case = reference["cases"][str(args.seq_len)]
    input_ids = torch.tensor([case["input_ids"]], dtype=torch.long)
    prefill_ids = input_ids[:, :-1]

    required_tokens = args.seq_len + int(reference.get("max_new_tokens", 0))
    cache_size = ((required_tokens + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE

    print("model_dir", args.model_dir, flush=True)
    print("reference", args.reference, flush=True)
    print("seq_len", args.seq_len, "prefill_tokens", prefill_ids.shape[-1], "modes", modes, flush=True)
    print("cache_size", cache_size, "profile_layer", profile_layer, flush=True)
    print(
        "cuda devices",
        torch.cuda.device_count(),
        [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        flush=True,
    )

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, max_batch_size=args.max_batch_size)
    use_per_device = parse_float_list(args.use_per_device) if args.reserve_per_device is None else None
    reserve_per_device = parse_float_list(args.reserve_per_device)
    max_chunk_size = args.max_chunk_size or min(cache_size, 2048)

    load_start = time.perf_counter()
    model.load(
        use_per_device=use_per_device,
        reserve_per_device=reserve_per_device,
        progressbar=True,
        max_batch_size=args.max_batch_size,
        max_chunk_size=max_chunk_size,
        verbose=args.verbose,
    )
    load_s = time.perf_counter() - load_start
    print(f"loaded in {load_s:.3f}s", flush=True)

    block_table = torch.arange(cache_size // PAGE_SIZE, dtype=torch.int32).unsqueeze(0)
    results: dict[str, Any] = {}

    for mode in modes:
        print(f"\n=== mode {mode} warmup ===", flush=True)
        for warmup_idx in range(args.warmups):
            reset_runtime_state(model, cache)
            params = make_params(
                mode,
                cache,
                block_table,
                torch.zeros((1,), dtype=torch.int32),
                profile_layer,
                args.sparse_kv_outer_block_q,
                args.sparse_kv_outer_block_d,
                args.sparse_kv_outer_fused,
                args.sparse_kv_outer_fused_state,
            )
            model.prefill(prefill_ids, params=params)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            print(f"warmup {warmup_idx + 1}/{args.warmups} done", flush=True)

        print(f"\n=== mode {mode} profiled run ===", flush=True)
        reset_runtime_state(model, cache)
        params = make_params(
            mode,
            cache,
            block_table,
            torch.zeros((1,), dtype=torch.int32),
            profile_layer,
            args.sparse_kv_outer_block_q,
            args.sparse_kv_outer_block_d,
            args.sparse_kv_outer_fused,
            args.sparse_kv_outer_fused_state,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.prefill(prefill_ids, params=params)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - start
        prefill_tok_s = prefill_ids.shape[-1] / elapsed_s
        result = {
            "mode": mode,
            "prefill_tokens": int(prefill_ids.shape[-1]),
            "prefill_s": round(elapsed_s, 6),
            "prefill_tok_s": round(prefill_tok_s, 3),
        }
        results[mode] = result
        print("PROFILE_TOTAL", json.dumps(result), flush=True)

    summary = {
        "format_version": 1,
        "model_dir": args.model_dir,
        "reference": args.reference,
        "seq_len": args.seq_len,
        "cache_size": cache_size,
        "modes": modes,
        "profile_layer": profile_layer,
        "warmups": args.warmups,
        "use_per_device": use_per_device,
        "reserve_per_device": reserve_per_device,
        "max_chunk_size": max_chunk_size,
        "sparse_kv_outer_block_q": args.sparse_kv_outer_block_q,
        "sparse_kv_outer_block_d": args.sparse_kv_outer_block_d,
        "sparse_kv_outer_fused": args.sparse_kv_outer_fused,
        "sparse_kv_outer_fused_state": args.sparse_kv_outer_fused_state,
        "load_s": round(load_s, 6),
        "results": results,
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(f"wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
