from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration

from exllamav3 import Config, Model


DEFAULT_EXL3_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich"
DEFAULT_HF_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich"
DEFAULT_REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"
DEFAULT_OUTPUT = "runs/minimax_m3_exl3_8bpw_nocache_1024_decode3_vs_hf.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare no-cache full-context greedy generation against HF for MiniMax-M3 seq_len=1024"
    )
    parser.add_argument("--exl3-model-dir", default=DEFAULT_EXL3_MODEL_DIR)
    parser.add_argument("--hf-model-dir", default=DEFAULT_HF_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=3)
    parser.add_argument("--use-per-device", default="80")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def parse_float_list(value: str) -> list[float]:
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



def disable_hf_sparse_attention(model: MiniMaxM3SparseForConditionalGeneration) -> None:
    text_model = model.model.language_model
    model.config.text_config.layer_types = ["full_attention"] * model.config.text_config.num_hidden_layers
    text_model.config.layer_types = ["full_attention"] * text_model.config.num_hidden_layers
    for layer in text_model.layers:
        layer.self_attn.indexer = None


def run_hf(
    model_dir: str,
    input_ids: list[int],
    device: str,
    top_k: int,
    dense: bool,
    max_new_tokens: int,
) -> dict[str, Any]:
    load_start = time.perf_counter()
    model = MiniMaxM3SparseForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    if dense:
        disable_hf_sparse_attention(model)
    model.to(device)
    model.eval()
    load_s = time.perf_counter() - load_start

    context_ids = list(input_ids)
    generated_ids: list[int] = []
    step_topk: list[dict[str, Any]] = []
    step_stats: list[dict[str, Any]] = []
    total_tokens = 0

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for step in range(max_new_tokens):
            input_tensor = torch.tensor([context_ids], dtype=torch.long, device=device)
            outputs = model(input_ids=input_tensor, use_cache=False, logits_to_keep=1)
            logits = outputs.logits[0, -1, :]
            token_id = int(torch.argmax(logits.float()).item())
            generated_ids.append(token_id)
            context_ids.append(token_id)
            total_tokens += len(input_tensor[0])
            step_topk.append({"step": step, "topk": tensor_topk(logits, top_k)})
            step_stats.append({"step": step, "stats": logits_stats(logits)})
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    run_s = time.perf_counter() - start

    result = {
        "load_s": round(load_s, 6),
        "forward_s": round(run_s, 6),
        "effective_tok_s": round(total_tokens / run_s, 3),
        "generated_ids": generated_ids,
        "step_topk": step_topk,
        "step_stats": step_stats,
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def run_exl3(
    model_dir: str,
    input_ids: list[int],
    top_k: int,
    use_per_device: list[float],
    max_new_tokens: int,
) -> dict[str, Any]:
    load_start = time.perf_counter()
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.load(
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=2048,
    )
    load_s = time.perf_counter() - load_start

    context_ids = list(input_ids)
    generated_ids: list[int] = []
    step_topk: list[dict[str, Any]] = []
    step_stats: list[dict[str, Any]] = []
    total_tokens = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(max_new_tokens):
        input_tensor = torch.tensor([context_ids], dtype=torch.long)
        params = {
            "attn_mode": "flash_attn_nc",
            "causal": True,
            "position": 0,
        }
        logits_all = model.forward(input_tensor, params=params)
        if logits_all is None:
            raise RuntimeError("EXL3 forward returned None")
        logits = logits_all[0, -1, :]
        token_id = int(torch.argmax(logits.float()).item())
        generated_ids.append(token_id)
        context_ids.append(token_id)
        total_tokens += len(input_tensor[0])
        step_topk.append({"step": step, "topk": tensor_topk(logits, top_k)})
        step_stats.append({"step": step, "stats": logits_stats(logits)})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    run_s = time.perf_counter() - start

    return {
        "load_s": round(load_s, 6),
        "forward_s": round(run_s, 6),
        "effective_tok_s": round(total_tokens / run_s, 3),
        "generated_ids": generated_ids,
        "step_topk": step_topk,
        "step_stats": step_stats,
    }


def main() -> None:
    args = parse_args()
    reference_path = Path(args.reference)
    with reference_path.open("r", encoding="utf-8") as f:
        reference = json.load(f)
    case = reference["cases"][str(args.seq_len)]
    input_ids = case["input_ids"]
    if stable_sha256(input_ids) != case["input_sha256"]:
        raise RuntimeError("Reference input hash mismatch")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cuda devices", torch.cuda.device_count(), [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())], flush=True)
    print("seq_len", args.seq_len, "device", device, flush=True)

    expected_ids = case["generated_ids"][: args.max_new_tokens]
    hf_sparse = run_hf(args.hf_model_dir, input_ids, device, args.top_k, dense=False, max_new_tokens=args.max_new_tokens)
    print("hf_sparse", json.dumps(hf_sparse), flush=True)
    hf_dense = run_hf(args.hf_model_dir, input_ids, device, args.top_k, dense=True, max_new_tokens=args.max_new_tokens)
    print("hf_dense", json.dumps(hf_dense), flush=True)
    exl3_dense_nc = run_exl3(
        args.exl3_model_dir,
        input_ids,
        args.top_k,
        parse_float_list(args.use_per_device),
        args.max_new_tokens,
    )
    print("exl3_dense_nc", json.dumps(exl3_dense_nc), flush=True)

    comparisons = {
        "expected_ids": expected_ids,
        "hf_sparse_exact_fixture_match": hf_sparse["generated_ids"] == expected_ids,
        "hf_dense_exact_fixture_match": hf_dense["generated_ids"] == expected_ids,
        "exl3_exact_fixture_match": exl3_dense_nc["generated_ids"] == expected_ids,
        "exl3_matches_hf_sparse": exl3_dense_nc["generated_ids"] == hf_sparse["generated_ids"],
        "exl3_matches_hf_dense": exl3_dense_nc["generated_ids"] == hf_dense["generated_ids"],
        "prefix_matches": {
            str(length): {
                "hf_sparse": hf_sparse["generated_ids"][:length] == expected_ids[:length],
                "hf_dense": hf_dense["generated_ids"][:length] == expected_ids[:length],
                "exl3_dense_nc": exl3_dense_nc["generated_ids"][:length] == expected_ids[:length],
            }
            for length in range(1, args.max_new_tokens + 1)
        },
    }

    summary = {
        "format_version": 1,
        "seq_len": args.seq_len,
        "max_new_tokens": args.max_new_tokens,
        "exl3_model_dir": args.exl3_model_dir,
        "hf_model_dir": args.hf_model_dir,
        "reference": args.reference,
        "input_sha256": case["input_sha256"],
        "note": "EXL3 no-cache path uses flash_attn_nc dense attention; sparse MiniMax-M3 logic is cache-aware only in current EXL3.",
        "device_names": [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        "hf_sparse": hf_sparse,
        "hf_dense": hf_dense,
        "exl3_dense_nc": exl3_dense_nc,
        "comparisons": comparisons,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print("wrote", output_path, flush=True)


if __name__ == "__main__":
    main()
