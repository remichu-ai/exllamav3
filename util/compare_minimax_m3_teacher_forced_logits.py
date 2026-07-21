from __future__ import annotations

import argparse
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
DEFAULT_OUTPUT = "runs/minimax_m3_exl3_8bpw_teacher_forced_logits_1024.json"
CRITICAL_TOKEN_IDS = [197692, 81716, 70058, 1585]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teacher-forced no-cache logit comparison between HF dense and EXL3 dense for MiniMax-M3"
    )
    parser.add_argument("--exl3-model-dir", default=DEFAULT_EXL3_MODEL_DIR)
    parser.add_argument("--hf-model-dir", default=DEFAULT_HF_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--use-per-device", default="80")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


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


def token_rank(logits: torch.Tensor, token_id: int) -> int:
    token_logit = logits[token_id]
    return int((logits > token_logit).sum().item()) + 1


def disable_hf_sparse_attention(model: MiniMaxM3SparseForConditionalGeneration) -> None:
    text_model = model.model.language_model
    model.config.text_config.layer_types = ["full_attention"] * model.config.text_config.num_hidden_layers
    text_model.config.layer_types = ["full_attention"] * text_model.config.num_hidden_layers
    for layer in text_model.layers:
        layer.self_attn.indexer = None


def load_hf_dense(model_dir: str, device: str) -> tuple[MiniMaxM3SparseForConditionalGeneration, float]:
    load_start = time.perf_counter()
    model = MiniMaxM3SparseForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    disable_hf_sparse_attention(model)
    model.to(device)
    model.eval()
    return model, time.perf_counter() - load_start


def load_exl3(model_dir: str, use_per_device: list[float]) -> tuple[Model, float]:
    load_start = time.perf_counter()
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.load(
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=2048,
    )
    return model, time.perf_counter() - load_start


def hf_logits(model: MiniMaxM3SparseForConditionalGeneration, context_ids: list[int], device: str) -> tuple[torch.Tensor, float]:
    input_tensor = torch.tensor([context_ids], dtype=torch.long, device=device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_ids=input_tensor, use_cache=False, logits_to_keep=1)
        logits = outputs.logits[0, -1, :].float().cpu()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return logits, time.perf_counter() - start


def exl3_logits(model: Model, context_ids: list[int]) -> tuple[torch.Tensor, float]:
    input_tensor = torch.tensor([context_ids], dtype=torch.long)
    params = {
        "attn_mode": "flash_attn_nc",
        "causal": True,
        "position": 0,
    }
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    logits_all = model.forward(input_tensor, params=params)
    if logits_all is None:
        raise RuntimeError("EXL3 forward returned None")
    logits = logits_all[0, -1, :].float().cpu()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return logits, time.perf_counter() - start


def compare_logits(
    hf: torch.Tensor,
    exl3: torch.Tensor,
    expected_token_id: int,
    critical_token_ids: list[int],
    top_k: int,
) -> dict[str, Any]:
    hf_log_probs = torch.log_softmax(hf, dim=-1)
    exl3_log_probs = torch.log_softmax(exl3, dim=-1)
    hf_probs = hf_log_probs.exp()
    exl3_probs = exl3_log_probs.exp()
    kl_hf_exl3 = torch.sum(hf_probs * (hf_log_probs - exl3_log_probs)).item()
    kl_exl3_hf = torch.sum(exl3_probs * (exl3_log_probs - hf_log_probs)).item()
    l1_probs = torch.sum(torch.abs(hf_probs - exl3_probs)).item()
    logit_diff = exl3 - hf

    hf_topk = tensor_topk(hf, top_k)
    exl3_topk = tensor_topk(exl3, top_k)
    hf_topk_ids = {int(item["token_id"]) for item in hf_topk}
    exl3_topk_ids = {int(item["token_id"]) for item in exl3_topk}

    token_details = {}
    for token_id in dict.fromkeys([expected_token_id, *critical_token_ids]):
        token_details[str(token_id)] = {
            "hf_logit": round(float(hf[token_id]), 6),
            "exl3_logit": round(float(exl3[token_id]), 6),
            "diff_exl3_minus_hf": round(float(logit_diff[token_id]), 6),
            "hf_rank": token_rank(hf, token_id),
            "exl3_rank": token_rank(exl3, token_id),
        }

    return {
        "hf_top1": hf_topk[0],
        "exl3_top1": exl3_topk[0],
        "top1_match": hf_topk[0]["token_id"] == exl3_topk[0]["token_id"],
        "expected_token_id": expected_token_id,
        "expected_token_match": exl3_topk[0]["token_id"] == expected_token_id,
        "hf_topk": hf_topk,
        "exl3_topk": exl3_topk,
        "topk_overlap_count": len(hf_topk_ids & exl3_topk_ids),
        "topk_overlap_total": top_k,
        "kl_hf_to_exl3": round(float(kl_hf_exl3), 8),
        "kl_exl3_to_hf": round(float(kl_exl3_hf), 8),
        "prob_l1": round(float(l1_probs), 8),
        "logit_diff_stats": logits_stats(logit_diff),
        "token_details": token_details,
    }


def main() -> None:
    args = parse_args()
    reference_path = Path(args.reference)
    with reference_path.open("r", encoding="utf-8") as f:
        reference = json.load(f)

    case = reference["cases"][str(args.seq_len)]
    input_ids = case["input_ids"]
    expected_ids = case["generated_ids"][: args.steps]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cuda devices", torch.cuda.device_count(), [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())], flush=True)
    print("seq_len", args.seq_len, "steps", args.steps, "device", device, flush=True)

    hf_model, hf_load_s = load_hf_dense(args.hf_model_dir, device)
    print(f"loaded hf_dense in {hf_load_s:.3f}s", flush=True)
    exl3_model, exl3_load_s = load_exl3(args.exl3_model_dir, parse_float_list(args.use_per_device))
    print(f"loaded exl3 in {exl3_load_s:.3f}s", flush=True)

    results = []
    for step in range(args.steps):
        prefix = expected_ids[:step]
        context_ids = [*input_ids, *prefix]
        expected_token_id = expected_ids[step]
        hf_step_logits, hf_forward_s = hf_logits(hf_model, context_ids, device)
        exl3_step_logits, exl3_forward_s = exl3_logits(exl3_model, context_ids)
        result = {
            "step": step,
            "context_len": len(context_ids),
            "teacher_prefix": prefix,
            "expected_token_id": expected_token_id,
            "hf_forward_s": round(hf_forward_s, 6),
            "exl3_forward_s": round(exl3_forward_s, 6),
            "comparison": compare_logits(
                hf_step_logits,
                exl3_step_logits,
                expected_token_id,
                CRITICAL_TOKEN_IDS,
                args.top_k,
            ),
        }
        results.append(result)
        compact = {
            "step": step,
            "context_len": len(context_ids),
            "expected": expected_token_id,
            "hf_top1": result["comparison"]["hf_top1"],
            "exl3_top1": result["comparison"]["exl3_top1"],
            "top1_match": result["comparison"]["top1_match"],
            "expected_exl3_rank": result["comparison"]["token_details"][str(expected_token_id)]["exl3_rank"],
            "kl_hf_to_exl3": result["comparison"]["kl_hf_to_exl3"],
        }
        print("result", json.dumps(compact), flush=True)

    summary = {
        "format_version": 1,
        "seq_len": args.seq_len,
        "steps": args.steps,
        "exl3_model_dir": args.exl3_model_dir,
        "hf_model_dir": args.hf_model_dir,
        "reference": args.reference,
        "expected_ids": expected_ids,
        "device_names": [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        "hf_load_s": round(hf_load_s, 6),
        "exl3_load_s": round(exl3_load_s, 6),
        "note": "Teacher-forced no-cache comparison. HF sparse disabled, EXL3 flash_attn_nc dense.",
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print("wrote", output_path, flush=True)


if __name__ == "__main__":
    main()
