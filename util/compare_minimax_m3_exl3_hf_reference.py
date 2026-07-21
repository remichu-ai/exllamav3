from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE


DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich"
DEFAULT_REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"
DEFAULT_MODES = "dense,hybrid,triton"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare EXL3 MiniMax-M3 generation modes against saved Hugging Face reference data"
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-lens", default=None, help="Comma-separated sequence lengths from the reference fixture")
    parser.add_argument("--modes", default=DEFAULT_MODES, help="Comma-separated: dense,hybrid,triton,ref,hybrid_exact,hybrid_kv_outer,hybrid_qtile")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override reference decode length")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--cache-size", type=int, default=None, help="Must cover max seq len + decode tokens; rounded up to page size when omitted")
    parser.add_argument("--use-per-device", default=None)
    parser.add_argument("--reserve-per-device", default=None)
    parser.add_argument("--max-chunk-size", type=int, default=None)
    parser.add_argument("--prefill-chunk-size", type=int, default=None)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--sparse-prefill-block-n", type=int, default=None)
    parser.add_argument("--sparse-prefill-block-dv", type=int, default=None)
    parser.add_argument("--sparse-decode-block-n", type=int, default=None)
    parser.add_argument("--sparse-decode-block-dv", type=int, default=None)
    parser.add_argument("--sparse-decode-topk-chunks", type=int, default=None)
    parser.add_argument("--indexer-backend", choices=["torch", "triton", "triton-fused-prefill"], default=None, help="Prefill indexer backend for sparse MiniMax-M3 modes")
    parser.add_argument("--sparse-kv-outer-fused", action="store_true")
    parser.add_argument("--sparse-kv-outer-fused-state", action="store_true")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--tp", action="store_true")
    parser.add_argument("--tp-devices", default=None, help="Comma-separated CUDA device indices for TP, e.g. '4,0'")
    parser.add_argument("--tp-output-device", type=int, default=None)
    parser.add_argument("--tp-backend", default="native", choices=["native", "nccl"])
    parser.add_argument("--tp-moe-tensor-split", action="store_true")
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_float_list(value: str | None) -> list[float] | None:
    if value is None:
        return None
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def stable_sha256(values: list[int]) -> str:
    payload = ",".join(str(v) for v in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tensor_topk(logits: torch.Tensor, top_k: int) -> list[dict[str, float | int]]:
    values, indices = torch.topk(logits.float().cpu(), k=top_k)
    return [
        {"token_id": int(token_id), "logit": round(float(logit), 6)}
        for token_id, logit in zip(indices.tolist(), values.tolist(), strict=True)
    ]


def logits_stats(logits: torch.Tensor) -> dict[str, float]:
    logits_f = logits.float().cpu()
    return {
        "mean": round(float(logits_f.mean()), 6),
        "std": round(float(logits_f.std()), 6),
        "min": round(float(logits_f.min()), 6),
        "max": round(float(logits_f.max()), 6),
    }


def reset_runtime_state(model: Model, cache: Cache) -> None:
    with torch.inference_mode():
        for tensor in cache.get_all_tensors():
            if tensor is not None:
                tensor.zero_()
        for module in getattr(model, "modules", []):
            index_caches = getattr(module, "minimax_m3_index_k_caches", None)
            if isinstance(index_caches, dict):
                index_caches.clear()
            # Also clear index_k_caches nested inside the Attention sub-module
            if hasattr(module, "_all_cache_modules"):
                for sub_module in module._all_cache_modules:
                    sub_index_caches = getattr(sub_module, "minimax_m3_index_k_caches", None)
                    if isinstance(sub_index_caches, dict):
                        sub_index_caches.clear()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    with torch.inference_mode():
        for tensor in cache.get_all_tensors():
            if tensor is not None:
                tensor.zero_()
        for module in getattr(model, "modules", []):
            index_caches = getattr(module, "minimax_m3_index_k_caches", None)
            if isinstance(index_caches, dict):
                index_caches.clear()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_params(
    mode: str,
    cache: Cache,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": cache_seqlens,
    }
    if mode == "dense":
        params["minimax_m3_dense_attn"] = True
    elif mode in ("triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile", "ref"):
        params["minimax_m3_sparse_attention"] = mode
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if mode in ("triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile"):
        if args.sparse_prefill_block_n is not None:
            params["minimax_m3_sparse_prefill_block_n"] = args.sparse_prefill_block_n
        if args.sparse_prefill_block_dv is not None:
            params["minimax_m3_sparse_prefill_block_dv"] = args.sparse_prefill_block_dv
    if mode in ("triton", "hybrid_sparse_decode"):
        if args.sparse_decode_block_n is not None:
            params["minimax_m3_sparse_decode_block_n"] = args.sparse_decode_block_n
        if args.sparse_decode_block_dv is not None:
            params["minimax_m3_sparse_decode_block_dv"] = args.sparse_decode_block_dv
        if args.sparse_decode_topk_chunks is not None:
            params["minimax_m3_sparse_decode_topk_chunks"] = args.sparse_decode_topk_chunks
    if args.sparse_kv_outer_fused_state and mode == "hybrid_kv_outer":
        params["minimax_m3_sparse_kv_outer_fused_state"] = True
    if args.indexer_backend is not None and mode in ("triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile", "ref"):
        params["minimax_m3_indexer_backend"] = args.indexer_backend
    if args.sparse_kv_outer_fused and mode == "hybrid_kv_outer":
        params["minimax_m3_sparse_kv_outer_fused"] = True
    return params


def first_mismatch(left: list[int], right: list[int]) -> dict[str, int] | None:
    for idx, (left_value, right_value) in enumerate(zip(left, right, strict=False)):
        if left_value != right_value:
            return {"index": idx, "actual": left_value, "expected": right_value}
    if len(left) != len(right):
        return {"index": min(len(left), len(right)), "actual": len(left), "expected": len(right)}
    return None


def run_case(
    model: Model,
    cache: Cache,
    input_ids: list[int],
    reference_case: dict[str, Any],
    mode: str,
    block_table: torch.Tensor,
    max_new_tokens: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    reset_runtime_state(model, cache)
    input_tensor = torch.tensor([input_ids], dtype=torch.long)
    prefill_ids = input_tensor[:, :-1]
    decode_ids = input_tensor[:, -1:]

    prefill_chunk_size = args.prefill_chunk_size or prefill_ids.shape[-1]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_start = time.perf_counter()
    for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
        chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
        prefill_params = make_params(
            mode,
            cache,
            block_table,
            torch.full((1,), chunk_start, dtype=torch.int32),
            args,
        )
        model.prefill(prefill_ids[:, chunk_start:chunk_end], params=prefill_params)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - prefill_start

    generated_ids: list[int] = []
    step_topk: list[dict[str, Any]] = []
    step_stats: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_start = time.perf_counter()
    for step in range(max_new_tokens):
        decode_params = make_params(
            mode,
            cache,
            block_table,
            torch.full((1,), prefill_ids.shape[-1] + step, dtype=torch.int32),
            args,
        )
        logits = model.forward(decode_ids, params=decode_params)
        if logits is None:
            raise RuntimeError("Model forward did not return logits")
        next_logits = logits[0, -1]
        next_token = int(torch.argmax(next_logits.float()).item())
        generated_ids.append(next_token)
        step_topk.append({"step": step, "topk": tensor_topk(next_logits, args.top_k)})
        step_stats.append({"step": step, "stats": logits_stats(next_logits)})
        decode_ids = torch.tensor([[next_token]], dtype=torch.long)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - decode_start

    expected_ids = reference_case["generated_ids"][:max_new_tokens]
    expected_sha = stable_sha256(expected_ids)
    actual_sha = stable_sha256(generated_ids)
    top1_matches = [
        item["topk"][0]["token_id"] == reference_case["per_step_topk"][idx]["topk"][0]["token_id"]
        for idx, item in enumerate(step_topk)
    ]

    return {
        "mode": mode,
        "input_len": len(input_ids),
        "prefill_tokens": prefill_ids.shape[-1],
        "decode_tokens": max_new_tokens,
        "prefill_s": round(prefill_s, 6),
        "decode_s": round(decode_s, 6),
        "prefill_tok_s": round(prefill_ids.shape[-1] / prefill_s, 3),
        "decode_tok_s": round(max_new_tokens / decode_s, 3),
        "generated_ids": generated_ids,
        "generated_sha256": actual_sha,
        "expected_generated_sha256": expected_sha,
        "exact_token_match": generated_ids == expected_ids,
        "first_mismatch": first_mismatch(generated_ids, expected_ids),
        "top1_match_count": sum(top1_matches),
        "top1_match_total": len(top1_matches),
        "step_topk": step_topk,
        "step_stats": step_stats,
    }


def main() -> None:
    args = parse_args()
    reference_path = Path(args.reference)
    with reference_path.open("r", encoding="utf-8") as f:
        reference = json.load(f)

    modes = [mode.strip().lower() for mode in args.modes.split(",") if mode.strip()]
    seq_lens = parse_int_list(args.seq_lens) if args.seq_lens else [int(seq_len) for seq_len in reference["seq_lens"]]
    max_new_tokens = args.max_new_tokens or int(reference["max_new_tokens"])
    required_tokens = max(seq_lens) + max_new_tokens
    cache_size = args.cache_size or ((required_tokens + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    if cache_size % PAGE_SIZE != 0:
        raise ValueError(f"--cache-size must be a multiple of PAGE_SIZE={PAGE_SIZE}")
    if cache_size < required_tokens:
        raise ValueError(f"cache size {cache_size} is smaller than required tokens {required_tokens}")

    print("model_dir", args.model_dir, flush=True)
    print("reference", str(reference_path), flush=True)
    print("seq_lens", seq_lens, "modes", modes, "max_new_tokens", max_new_tokens, flush=True)
    print("cache_size", cache_size, flush=True)
    print(
        "cuda devices",
        torch.cuda.device_count(),
        [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        flush=True,
    )

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, max_batch_size=args.max_batch_size)
    use_per_device = parse_float_list(args.use_per_device) if args.use_per_device is not None and args.reserve_per_device is None else None
    reserve_per_device = parse_float_list(args.reserve_per_device)
    max_chunk_size = args.max_chunk_size or min(cache_size, 2048)
    load_start = time.perf_counter()
    if args.tp:
        tp_devices = parse_int_list(args.tp_devices) if args.tp_devices else [0]
        num_devices = torch.cuda.device_count()
        tp_output_device = args.tp_output_device if args.tp_output_device is not None else tp_devices[0]
        if args.use_per_device is not None:
            use_per_device = parse_float_list(args.use_per_device)
            # Pad to num_devices with -1 (exclude)
            while len(use_per_device) < num_devices:
                use_per_device.append(-1.0)
            model.load(
                tensor_p=True,
                use_per_device=use_per_device,
                tp_output_device=tp_output_device,
                tp_backend=args.tp_backend,
                tp_options={"moe_tensor_split": args.tp_moe_tensor_split},
                progressbar=True,
                max_batch_size=args.max_batch_size,
                max_chunk_size=max_chunk_size,
                verbose=args.verbose,
            )
        else:
            reserve_per_device = [-1.0] * num_devices
            for d in tp_devices:
                reserve_per_device[d] = 0.0
            model.load(
                tensor_p=True,
                reserve_per_device=reserve_per_device,
                tp_output_device=tp_output_device,
                tp_backend=args.tp_backend,
                tp_options={"moe_tensor_split": args.tp_moe_tensor_split},
                progressbar=True,
                max_batch_size=args.max_batch_size,
                max_chunk_size=max_chunk_size,
                verbose=args.verbose,
            )
    else:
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
    for seq_len in seq_lens:
        case = reference["cases"][str(seq_len)]
        input_ids = case["input_ids"]
        if stable_sha256(input_ids) != case["input_sha256"]:
            raise RuntimeError(f"Reference input hash mismatch for seq_len {seq_len}")
        results[str(seq_len)] = {}
        print(f"running seq_len {seq_len}", flush=True)
        for mode in modes:
            result = run_case(model, cache, input_ids, case, mode, block_table, max_new_tokens, args)
            results[str(seq_len)][mode] = result
            compact = {
                key: result[key]
                for key in (
                    "mode",
                    "input_len",
                    "prefill_tokens",
                    "decode_tokens",
                    "prefill_s",
                    "decode_s",
                    "prefill_tok_s",
                    "decode_tok_s",
                    "generated_sha256",
                    "expected_generated_sha256",
                    "exact_token_match",
                    "first_mismatch",
                    "top1_match_count",
                    "top1_match_total",
                )
            }
            print("result", json.dumps(compact), flush=True)

    summary = {
        "format_version": 1,
        "model_dir": args.model_dir,
        "reference": str(reference_path),
        "reference_model_dir": reference.get("model_dir"),
        "modes": modes,
        "seq_lens": seq_lens,
        "max_new_tokens": max_new_tokens,
        "cache_size": cache_size,
        "use_per_device": use_per_device,
        "reserve_per_device": reserve_per_device,
        "max_chunk_size": max_chunk_size,
        "prefill_chunk_size": args.prefill_chunk_size,
        "load_s": round(load_s, 6),
        "sparse_kv_outer_fused": args.sparse_kv_outer_fused,
        "sparse_kv_outer_fused_state": args.sparse_kv_outer_fused_state,
        "indexer_backend": args.indexer_backend,
        "results": results,
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(f"wrote {output_path}", flush=True)

    exact_matches = [
        (seq_len, mode)
        for seq_len, by_mode in results.items()
        for mode, result in by_mode.items()
        if result["exact_token_match"]
    ]
    print("exact_matches", exact_matches, flush=True)


if __name__ == "__main__":
    main()
