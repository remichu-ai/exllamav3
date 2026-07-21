"""
KL divergence comparison: EXL3 vs HF for MiniMax-M3 minimodels.
Computes KL(HF || EXL3) over full 200K vocab at step-0 logits.

Usage:
  python util/kl_comparison.py --hf-dir ... --exl3-dir ... --reference ... --output ... [--seq-lens ...] [--modes ...] [--use-per-device ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE
from exllamav3.util.measures import compute_kl_div
from transformers.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration

VOCAB_SIZE = 200064
MAX_NEW_TOKENS = 1  # We only need step-0 logits
DEFAULT_SEQ_LENS = "1024,1025,2048,2049,4096,4097,8192,8193,16384,16385"
DEFAULT_MODES = "dense,hybrid,triton,hybrid_exact"


def parse_args():
    p = argparse.ArgumentParser(description="KL(HF || EXL3) comparison")
    p.add_argument("--hf-dir", required=True)
    p.add_argument("--exl3-dir", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seq-lens", default=DEFAULT_SEQ_LENS)
    p.add_argument("--modes", default=DEFAULT_MODES)
    p.add_argument("--use-per-device", default="90")
    p.add_argument("--label", default="MiniMax-M3")
    return p.parse_args()


def parse_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_float_list(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def make_exl3_params(mode: str, cache: Cache, block_table: torch.Tensor, cache_seqlens: torch.Tensor) -> dict[str, Any]:
    params: dict[str, Any] = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": cache_seqlens,
    }
    if mode == "dense":
        params["minimax_m3_dense_attn"] = True
    elif mode in ("triton", "hybrid", "hybrid_exact"):
        params["minimax_m3_sparse_attention"] = mode
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return params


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


def main():
    args = parse_args()
    modes = [m.strip() for m in args.modes.split(",")]
    seq_lens = parse_list(args.seq_lens)
    use_per_device = parse_float_list(args.use_per_device)
    label = args.label

    reference_path = Path(args.reference)
    with reference_path.open("r", encoding="utf-8") as f:
        reference = json.load(f)

    required_tokens = max(seq_lens) + MAX_NEW_TOKENS
    cache_size = ((required_tokens + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE

    print("=" * 60)
    print(f"KL Comparison: {label}")
    print(f"HF model:    {args.hf_dir}")
    print(f"EXL3 model:  {args.exl3_dir}")
    print(f"Reference:   {args.reference}")
    print(f"Modes:       {modes}")
    print(f"Seq lengths: {seq_lens}")
    print(f"Cache size:  {cache_size}")
    print(f"GPU:         {torch.cuda.get_device_name(0)}")
    print("=" * 60, flush=True)

    # --- Phase 1: HF reference logits ---
    print("\n[HF] Loading model...", flush=True)
    load_start = time.perf_counter()
    hf_model = MiniMaxM3SparseForConditionalGeneration.from_pretrained(
        args.hf_dir, torch_dtype=torch.bfloat16, trust_remote_code=False,
    )
    hf_model.cuda()
    hf_model.eval()
    print(f"[HF] Loaded in {time.perf_counter() - load_start:.2f}s", flush=True)

    hf_logits = {}
    for seq_len in seq_lens:
        case = reference["cases"][str(seq_len)]
        input_ids = case["input_ids"][:seq_len]
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        print(f"[HF] Running seq_len={seq_len}...", flush=True)
        with torch.inference_mode():
            outputs = hf_model(input_ids=input_tensor, use_cache=True, logits_to_keep=1)
            hf_logits[str(seq_len)] = outputs.logits[0, -1, :].detach().clone()

    print("[HF] Done, freeing HF model...", flush=True)
    del hf_model
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # --- Phase 2: EXL3 logits for each mode ---
    config = Config.from_directory(args.exl3_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, max_batch_size=1)

    load_start = time.perf_counter()
    model.load(
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=min(cache_size, 2048),
    )
    print(f"\n[EXL3] Loaded in {time.perf_counter() - load_start:.2f}s", flush=True)

    block_table = torch.arange(cache_size // PAGE_SIZE, dtype=torch.int32).unsqueeze(0)

    results = {}
    for seq_len in seq_lens:
        results[str(seq_len)] = {}
        case = reference["cases"][str(seq_len)]
        input_ids = case["input_ids"][:seq_len]
        input_tensor = torch.tensor([input_ids], dtype=torch.long)

        prefill_ids = input_tensor[:, :-1]
        decode_ids = input_tensor[:, -1:]

        for mode in modes:
            print(f"[EXL3] seq_len={seq_len} mode={mode}...", flush=True)
            reset_runtime_state(model, cache)

            for chunk_start in range(0, prefill_ids.shape[-1], 2048):
                chunk_end = min(chunk_start + 2048, prefill_ids.shape[-1])
                prefill_params = make_exl3_params(
                    mode, cache, block_table,
                    torch.full((1,), chunk_start, dtype=torch.int32),
                )
                model.prefill(prefill_ids[:, chunk_start:chunk_end], params=prefill_params)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            decode_params = make_exl3_params(
                mode, cache, block_table,
                torch.full((1,), prefill_ids.shape[-1], dtype=torch.int32),
            )
            logits = model.forward(decode_ids, params=decode_params)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            if logits is None:
                raise RuntimeError("Model forward did not return logits")

            step0_logits = logits[0, -1].detach().clone()
            hf_ref = hf_logits[str(seq_len)]

            kl_val = compute_kl_div(step0_logits.unsqueeze(0), hf_ref.unsqueeze(0), VOCAB_SIZE)
            kl_scalar = float(kl_val.item())

            results[str(seq_len)][mode] = {"kl": kl_scalar, "time": round(elapsed, 6)}
            print(f"  KL={kl_scalar:.10f}  time={elapsed:.4f}s", flush=True)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"\nSaved: {output_path}", flush=True)

    # Print summary
    print(f"\n{'='*60}")
    print(f"KL(HF || EXL3) Results — {label}")
    print(f"{'-'*60}")
    header = f"{'Seq':>6}"
    for mode in modes:
        header += f"  {mode:>14}"
    print(header)
    for seq_len in seq_lens:
        line = f"{seq_len:>6}"
        for mode in modes:
            kl = results[str(seq_len)].get(mode, {}).get("kl", float("nan"))
            line += f"  {kl:14.10f}"
        print(line)
    print("=" * 60)


if __name__ == "__main__":
    main()
