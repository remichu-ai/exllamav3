from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration

from exllamav3 import Config, Model
from exllamav3.modules import Embedding, Linear, RMSNorm, TransformerBlock


DEFAULT_EXL3_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich"
DEFAULT_HF_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich"
DEFAULT_REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"
DEFAULT_OUTPUT = "runs/minimax_m3_exl3_8bpw_layer_outputs_1024_steps_0_1_2.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare HF dense vs EXL3 dense hidden states layer-by-layer for MiniMax-M3"
    )
    parser.add_argument("--exl3-model-dir", default=DEFAULT_EXL3_MODEL_DIR)
    parser.add_argument("--hf-model-dir", default=DEFAULT_HF_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", default="0,1,2", help="Comma-separated teacher-forced step indices")
    parser.add_argument("--use-per-device", default="80")
    parser.add_argument("--max-chunk-size", type=int, default=2048)
    parser.add_argument("--positions", default="0,127,128,last", help="Comma-separated token positions or 'last'")
    parser.add_argument("--top-diff-dims", type=int, default=8)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--top-worst-positions", type=int, default=8)
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_positions(value: str, seq_len: int) -> list[int]:
    positions = []
    for part in value.split(","):
        part = part.strip().lower()
        if not part:
            continue
        pos = seq_len - 1 if part == "last" else int(part)
        if pos < 0:
            pos += seq_len
        if 0 <= pos < seq_len and pos not in positions:
            positions.append(pos)
    if seq_len - 1 not in positions:
        positions.append(seq_len - 1)
    return positions


def tensor_stats(tensor: torch.Tensor) -> dict[str, float]:
    tensor_f = tensor.float()
    return {
        "mean": round(float(tensor_f.mean().item()), 8),
        "std": round(float(tensor_f.std().item()), 8),
        "min": round(float(tensor_f.min().item()), 8),
        "max": round(float(tensor_f.max().item()), 8),
    }


def diff_metrics(hf: torch.Tensor, exl3: torch.Tensor) -> dict[str, float]:
    hf_f = hf.float()
    exl3_f = exl3.float()
    diff = exl3_f - hf_f
    hf_norm = torch.linalg.vector_norm(hf_f)
    diff_norm = torch.linalg.vector_norm(diff)
    denom = torch.clamp(hf_norm, min=1e-12)
    cosine = torch.nn.functional.cosine_similarity(hf_f.flatten(), exl3_f.flatten(), dim=0)
    return {
        "mean_abs": round(float(diff.abs().mean().item()), 8),
        "max_abs": round(float(diff.abs().max().item()), 8),
        "rmse": round(float(torch.sqrt(torch.mean(diff * diff)).item()), 8),
        "relative_rmse": round(float((diff_norm / denom).item()), 8),
        "cosine": round(float(cosine.item()), 8),
        "mean_signed": round(float(diff.mean().item()), 8),
    }


def top_diff_dims(hf: torch.Tensor, exl3: torch.Tensor, limit: int) -> list[dict[str, float | int]]:
    if limit <= 0:
        return []
    hf_f = hf.float().flatten()
    exl3_f = exl3.float().flatten()
    diff = exl3_f - hf_f
    values, indices = torch.topk(diff.abs(), k=min(limit, diff.numel()))
    return [
        {
            "dim": int(idx.item()),
            "abs_diff": round(float(value.item()), 8),
            "signed_diff": round(float(diff[idx].item()), 8),
            "hf": round(float(hf_f[idx].item()), 8),
            "exl3": round(float(exl3_f[idx].item()), 8),
        }
        for value, idx in zip(values, indices, strict=True)
    ]


def worst_positions(hf: torch.Tensor, exl3: torch.Tensor, limit: int) -> list[dict[str, float | int]]:
    if limit <= 0:
        return []
    hf_f = hf.float()
    exl3_f = exl3.float()
    diff = exl3_f - hf_f
    diff_norm = torch.linalg.vector_norm(diff, dim=-1)
    hf_norm = torch.clamp(torch.linalg.vector_norm(hf_f, dim=-1), min=1e-12)
    rel = diff_norm / hf_norm
    flat_rel = rel.flatten()
    values, flat_indices = torch.topk(flat_rel, k=min(limit, flat_rel.numel()))
    seq_len = hf.shape[1]
    rows = []
    for value, flat_idx in zip(values, flat_indices, strict=True):
        batch_idx = int(flat_idx.item()) // seq_len
        pos = int(flat_idx.item()) % seq_len
        hf_pos = hf_f[batch_idx, pos]
        exl3_pos = exl3_f[batch_idx, pos]
        diff_pos = exl3_pos - hf_pos
        rows.append(
            {
                "batch": batch_idx,
                "position": pos,
                "relative_rmse": round(float(value.item()), 8),
                "rmse": round(float(torch.sqrt(torch.mean(diff_pos * diff_pos)).item()), 8),
                "mean_abs": round(float(diff_pos.abs().mean().item()), 8),
                "max_abs": round(float(diff_pos.abs().max().item()), 8),
            }
        )
    return rows

def compare_stage(
    hf: torch.Tensor,
    exl3: torch.Tensor,
    positions: list[int],
    top_diff_limit: int,
    top_worst_limit: int,
) -> dict[str, Any]:
    if tuple(hf.shape) != tuple(exl3.shape):
        return {
            "shape_match": False,
            "hf_shape": list(hf.shape),
            "exl3_shape": list(exl3.shape),
        }

    result: dict[str, Any] = {
        "shape_match": True,
        "shape": list(hf.shape),
        "all_tokens": diff_metrics(hf, exl3),
        "hf_stats": tensor_stats(hf),
        "exl3_stats": tensor_stats(exl3),
        "worst_positions": worst_positions(hf, exl3, top_worst_limit),
        "positions": {},
    }
    for pos in positions:
        hf_pos = hf[:, pos, :]
        exl3_pos = exl3[:, pos, :]
        result["positions"][str(pos)] = {
            "metrics": diff_metrics(hf_pos, exl3_pos),
            "top_abs_diff_dims": top_diff_dims(hf_pos, exl3_pos, top_diff_limit),
        }
    return result


def disable_hf_sparse_attention(model: MiniMaxM3SparseForConditionalGeneration) -> None:
    text_model = model.model.language_model
    model.config.text_config.layer_types = ["full_attention"] * model.config.text_config.num_hidden_layers
    text_model.config.layer_types = ["full_attention"] * text_model.config.num_hidden_layers
    for layer in text_model.layers:
        layer.self_attn.indexer = None


def capture_hook(storage: dict[str, torch.Tensor], name: str):
    def hook(_module, _inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        storage[name] = value.detach().float().cpu()

    return hook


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


def hf_capture(
    model: MiniMaxM3SparseForConditionalGeneration,
    context_ids: list[int],
    device: str,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, float]:
    text_model = model.model.language_model
    captures: dict[str, torch.Tensor] = {}
    handles = [
        text_model.embed_tokens.register_forward_hook(capture_hook(captures, "embedding")),
        text_model.norm.register_forward_hook(capture_hook(captures, "final_norm")),
    ]
    for idx, layer in enumerate(text_model.layers):
        handles.append(layer.register_forward_hook(capture_hook(captures, f"layer_{idx}")))

    input_tensor = torch.tensor([context_ids], dtype=torch.long, device=device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            outputs = model(input_ids=input_tensor, use_cache=False, logits_to_keep=1)
            logits = outputs.logits[0, -1, :].detach().float().cpu()
    finally:
        for handle in handles:
            handle.remove()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return captures, logits, time.perf_counter() - start


def load_exl3(model_dir: str, use_per_device: list[float], max_chunk_size: int) -> tuple[Model, float]:
    load_start = time.perf_counter()
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.load(
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=max_chunk_size,
    )
    return model, time.perf_counter() - load_start


def exl3_capture(model: Model, context_ids: list[int]) -> tuple[dict[str, torch.Tensor], torch.Tensor, float]:
    input_tensor = torch.tensor([context_ids], dtype=torch.long)
    params: dict[str, Any] = {
        "attn_mode": "flash_attn_nc",
        "causal": True,
        "position": 0,
    }
    captures: dict[str, torch.Tensor] = {}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        x = model.prepare_inputs(input_tensor, params)
        for module, instance, idx in model.fwd_modules:
            params["layer_instance"] = instance
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                x = x[..., -num:, :].contiguous()
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
            if isinstance(module, Embedding):
                captures["embedding"] = x.detach().float().cpu()
            elif isinstance(module, TransformerBlock):
                captures[f"layer_{module.layer_idx}"] = x.detach().float().cpu()
            elif isinstance(module, RMSNorm) and module.key.endswith(".norm"):
                captures["final_norm"] = x.detach().float().cpu()
            elif isinstance(module, Linear) and module.caps.get("logits_output"):
                logits = x[0, -1, :].detach().float().cpu()
        if "layer_instance" in params:
            del params["layer_instance"]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if "logits" not in locals():
        raise RuntimeError("EXL3 capture did not reach logits output")
    return captures, logits, time.perf_counter() - start


def compare_logits(hf: torch.Tensor, exl3: torch.Tensor, top_k: int = 5) -> dict[str, Any]:
    values_hf, indices_hf = torch.topk(hf.float(), k=top_k)
    values_exl3, indices_exl3 = torch.topk(exl3.float(), k=top_k)
    hf_log_probs = torch.log_softmax(hf.float(), dim=-1)
    exl3_log_probs = torch.log_softmax(exl3.float(), dim=-1)
    hf_probs = hf_log_probs.exp()
    return {
        "metrics": diff_metrics(hf, exl3),
        "kl_hf_to_exl3": round(float(torch.sum(hf_probs * (hf_log_probs - exl3_log_probs)).item()), 8),
        "hf_topk": [
            {"token_id": int(idx.item()), "logit": round(float(value.item()), 8)}
            for value, idx in zip(values_hf, indices_hf, strict=True)
        ],
        "exl3_topk": [
            {"token_id": int(idx.item()), "logit": round(float(value.item()), 8)}
            for value, idx in zip(values_exl3, indices_exl3, strict=True)
        ],
    }


def main() -> None:
    args = parse_args()
    with Path(args.reference).open("r", encoding="utf-8") as f:
        reference = json.load(f)

    case = reference["cases"][str(args.seq_len)]
    input_ids = case["input_ids"]
    generated_ids = case["generated_ids"]
    steps = parse_int_list(args.steps)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cuda devices", torch.cuda.device_count(), [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())], flush=True)
    print("seq_len", args.seq_len, "steps", steps, "device", device, flush=True)

    hf_model, hf_load_s = load_hf_dense(args.hf_model_dir, device)
    print(f"loaded hf_dense in {hf_load_s:.3f}s", flush=True)
    exl3_model, exl3_load_s = load_exl3(args.exl3_model_dir, parse_float_list(args.use_per_device), args.max_chunk_size)
    print(f"loaded exl3 in {exl3_load_s:.3f}s", flush=True)

    results = []
    for step in steps:
        context_ids = [*input_ids, *generated_ids[:step]]
        positions = parse_positions(args.positions, len(context_ids))
        hf_stages, hf_logits, hf_forward_s = hf_capture(hf_model, context_ids, device)
        exl3_stages, exl3_logits, exl3_forward_s = exl3_capture(exl3_model, context_ids)
        common_stages = [
            name
            for name in ["embedding", *[f"layer_{idx}" for idx in range(64)], "final_norm"]
            if name in hf_stages and name in exl3_stages
        ]
        stage_results = {
            name: compare_stage(hf_stages[name], exl3_stages[name], positions, args.top_diff_dims, args.top_worst_positions)
            for name in common_stages
        }
        missing = {
            "hf_only": sorted(set(hf_stages) - set(exl3_stages)),
            "exl3_only": sorted(set(exl3_stages) - set(hf_stages)),
        }
        result = {
            "step": step,
            "context_len": len(context_ids),
            "teacher_prefix": generated_ids[:step],
            "expected_next_token_id": generated_ids[step] if step < len(generated_ids) else None,
            "positions": positions,
            "hf_forward_s": round(hf_forward_s, 6),
            "exl3_forward_s": round(exl3_forward_s, 6),
            "missing_stages": missing,
            "stages": stage_results,
            "logits": compare_logits(hf_logits, exl3_logits, top_k=5),
        }
        results.append(result)

        compact = {
            "step": step,
            "context_len": len(context_ids),
            "logit_kl_hf_to_exl3": result["logits"]["kl_hf_to_exl3"],
            "last_token_rel_rmse_by_stage": {
                name: stage_results[name]["positions"][str(len(context_ids) - 1)]["metrics"]["relative_rmse"]
                for name in common_stages
                if stage_results[name].get("shape_match")
            },
        }
        print("result", json.dumps(compact), flush=True)

    summary = {
        "format_version": 1,
        "seq_len": args.seq_len,
        "steps": steps,
        "exl3_model_dir": args.exl3_model_dir,
        "hf_model_dir": args.hf_model_dir,
        "reference": args.reference,
        "device_names": [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        "hf_load_s": round(hf_load_s, 6),
        "exl3_load_s": round(exl3_load_s, 6),
        "note": "Layer-by-layer teacher-forced no-cache dense comparison. HF sparse disabled, EXL3 flash_attn_nc dense.",
        "results": results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("wrote", str(output_path), flush=True)


if __name__ == "__main__":
    main()
