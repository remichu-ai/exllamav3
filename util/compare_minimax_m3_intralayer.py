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
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP


DEFAULT_EXL3_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich"
DEFAULT_HF_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich"
DEFAULT_REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"
DEFAULT_OUTPUT = "runs/minimax_m3_exl3_8bpw_intralayer_1024_steps_0_1_2.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare HF dense vs EXL3 dense internals inside MiniMax-M3 transformer layers"
    )
    parser.add_argument("--exl3-model-dir", default=DEFAULT_EXL3_MODEL_DIR)
    parser.add_argument("--hf-model-dir", default=DEFAULT_HF_MODEL_DIR)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", default="0,1,2", help="Comma-separated teacher-forced step indices")
    parser.add_argument("--layers", default="2,3", help="Comma-separated transformer layer indices")
    parser.add_argument("--positions", default="7,33,last", help="Comma-separated token positions or 'last'")
    parser.add_argument("--use-per-device", default="80")
    parser.add_argument("--max-chunk-size", type=int, default=2048)
    parser.add_argument("--top-logit-experts", type=int, default=5)
    parser.add_argument("--top-worst-positions", type=int, default=8)
    parser.add_argument(
        "--patch-exl3-escore-from-hf",
        action="store_true",
        help="Replace loaded EXL3 e_score_correction_bias tensors with HF runtime values for diagnosis",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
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


def compare_tensor_stage(
    hf: torch.Tensor,
    exl3: torch.Tensor,
    positions: list[int],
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
        result["positions"][str(pos)] = diff_metrics(hf[:, pos, :], exl3[:, pos, :])
    return result


def disable_hf_sparse_attention(model: MiniMaxM3SparseForConditionalGeneration) -> None:
    text_model = model.model.language_model
    model.config.text_config.layer_types = ["full_attention"] * model.config.text_config.num_hidden_layers
    text_model.config.layer_types = ["full_attention"] * text_model.config.num_hidden_layers
    for layer in text_model.layers:
        layer.self_attn.indexer = None


def capture_tensor(storage: dict[str, torch.Tensor], name: str):
    def hook(_module, _inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        storage[name] = value.detach().float().cpu()

    return hook


def capture_layer_input(storage: dict[str, torch.Tensor], name: str):
    def hook(_module, inputs):
        storage[name] = inputs[0].detach().float().cpu()

    return hook


def capture_hf_router(storage: dict[str, torch.Tensor]):
    def hook(_module, _inputs, output):
        router_logits, routing_weights, selected_experts = output
        storage["router_logits"] = router_logits.detach().float().cpu()
        storage["routing_weights"] = routing_weights.detach().float().cpu()
        storage["selected_experts"] = selected_experts.detach().cpu()
        storage["e_score_correction_bias"] = _module.e_score_correction_bias.detach().float().cpu()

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


def hf_intralayer_capture(
    model: MiniMaxM3SparseForConditionalGeneration,
    context_ids: list[int],
    target_layers: list[int],
    device: str,
) -> tuple[dict[int, dict[str, torch.Tensor]], torch.Tensor, float]:
    text_model = model.model.language_model
    captures: dict[int, dict[str, torch.Tensor]] = {idx: {} for idx in target_layers}
    handles = []
    for idx in target_layers:
        layer = text_model.layers[idx]
        cap = captures[idx]
        handles.extend(
            [
                layer.register_forward_pre_hook(capture_layer_input(cap, "x_input")),
                layer.register_forward_hook(capture_tensor(cap, "x_after_mlp")),
                layer.input_layernorm.register_forward_hook(capture_tensor(cap, "attn_norm")),
                layer.self_attn.register_forward_hook(capture_tensor(cap, "y_attn")),
                layer.post_attention_layernorm.register_forward_hook(capture_tensor(cap, "mlp_norm")),
                layer.mlp.register_forward_hook(capture_tensor(cap, "y_moe")),
            ]
        )
        if hasattr(layer.mlp, "gate"):
            handles.append(layer.mlp.gate.register_forward_hook(capture_hf_router(cap)))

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

    for cap in captures.values():
        if "x_input" in cap and "y_attn" in cap:
            cap["x_after_attn"] = cap["x_input"] + cap["y_attn"]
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


def patch_exl3_escore_from_hf(
    exl3_model: Model,
    hf_model: MiniMaxM3SparseForConditionalGeneration,
    target_layers: list[int],
) -> list[dict[str, Any]]:
    text_model = hf_model.model.language_model
    target_set = set(target_layers)
    patched = []
    for module, _instance, _idx in exl3_model.fwd_modules:
        if not isinstance(module, TransformerBlock) or module.layer_idx not in target_set:
            continue
        if not isinstance(module.mlp, BlockSparseMLP) or module.mlp.e_score_correction_bias is None:
            continue
        hf_bias = text_model.layers[module.layer_idx].mlp.gate.e_score_correction_bias
        target = module.mlp.e_score_correction_bias
        before = target.detach().float().cpu()
        with torch.inference_mode():
            target.copy_(hf_bias.to(device=target.device, dtype=target.dtype))
        if module.mlp.routing_cfg is not None:
            module.mlp.routing_cfg.e_score_correction_bias = module.mlp.e_score_correction_bias
        after = target.detach().float().cpu()
        patched.append(
            {
                "layer": module.layer_idx,
                "before_vs_hf": diff_metrics(hf_bias.detach().float().cpu(), before),
                "after_vs_hf": diff_metrics(hf_bias.detach().float().cpu(), after),
            }
        )
    return patched

def capture_exl3_router(mlp: BlockSparseMLP, mlp_norm: torch.Tensor, params: dict[str, Any]) -> dict[str, torch.Tensor]:
    y = mlp_norm.view(-1, mlp.hidden_size)
    if mlp.router_pre_norm:
        z = mlp.router_pre_norm.forward(y, params, out_dtype=torch.half)
    else:
        z = y
    router_logits = torch.matmul(z, mlp.routing_cfg.gate_tensor)
    scores = router_logits.float().sigmoid()
    scores_for_choice = scores
    if mlp.routing_cfg.e_score_correction_bias is not None:
        scores_for_choice = scores_for_choice + mlp.routing_cfg.e_score_correction_bias.float().unsqueeze(0)
    selected_experts = torch.topk(
        scores_for_choice,
        k=mlp.num_experts_per_tok,
        dim=-1,
        sorted=False,
    )[1]
    routing_weights = scores.gather(1, selected_experts)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True) + 1e-20
    if mlp.routed_scaling_factor is not None:
        routing_weights = routing_weights * mlp.routed_scaling_factor
    result = {
        "router_logits": router_logits.detach().float().cpu(),
        "routing_weights": routing_weights.detach().float().cpu(),
        "selected_experts": selected_experts.detach().cpu(),
    }
    if mlp.routing_cfg.e_score_correction_bias is not None:
        result["e_score_correction_bias"] = mlp.routing_cfg.e_score_correction_bias.detach().float().cpu()
    return result


def exl3_step_target_block(
    block: TransformerBlock,
    x: torch.Tensor,
    params: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cap: dict[str, torch.Tensor] = {"x_input": x.detach().float().cpu()}

    y = block.attn_norm.forward(x, params, out_dtype=torch.half) if block.attn_norm else x.half()
    cap["attn_norm"] = y.detach().float().cpu()
    y_attn = block.attn.forward(y, params)
    if block.attn_resid_scalar is not None:
        y_attn *= block.attn_resid_scalar
    cap["y_attn"] = y_attn.detach().float().cpu()
    x_after_attn = x + y_attn
    cap["x_after_attn"] = x_after_attn.detach().float().cpu()

    params["residual"] = x_after_attn
    y = block.mlp_norm.forward(x_after_attn, params, out_dtype=torch.half) if block.mlp_norm else x_after_attn.half()
    cap["mlp_norm"] = y.detach().float().cpu()
    if isinstance(block.mlp, BlockSparseMLP):
        cap.update(capture_exl3_router(block.mlp, y, params))
    y_moe = block.mlp.forward(y, params)
    if block.mlp_resid_scalar is not None:
        y_moe *= block.mlp_resid_scalar
    cap["y_moe"] = y_moe.detach().float().cpu()
    x_after_mlp = x_after_attn + y_moe
    cap["x_after_mlp"] = x_after_mlp.detach().float().cpu()
    return x_after_mlp, cap


def exl3_intralayer_capture(
    model: Model,
    context_ids: list[int],
    target_layers: list[int],
) -> tuple[dict[int, dict[str, torch.Tensor]], torch.Tensor, float]:
    input_tensor = torch.tensor([context_ids], dtype=torch.long)
    params: dict[str, Any] = {
        "attn_mode": "flash_attn_nc",
        "causal": True,
        "position": 0,
    }
    target_set = set(target_layers)
    captures: dict[int, dict[str, torch.Tensor]] = {}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        x = model.prepare_inputs(input_tensor, params)
        for module, instance, _idx in model.fwd_modules:
            params["layer_instance"] = instance
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                x = x[..., -num:, :].contiguous()
            x = module.prepare_for_device(x, params)
            if isinstance(module, TransformerBlock) and module.layer_idx in target_set:
                x, captures[module.layer_idx] = exl3_step_target_block(module, x, params)
            else:
                x = module.forward(x, params)
            if isinstance(module, Linear) and module.caps.get("logits_output"):
                logits = x[0, -1, :].detach().float().cpu()
        if "layer_instance" in params:
            del params["layer_instance"]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if "logits" not in locals():
        raise RuntimeError("EXL3 capture did not reach logits output")
    return captures, logits, time.perf_counter() - start


def compare_router(
    hf: dict[str, torch.Tensor],
    exl3: dict[str, torch.Tensor],
    positions: list[int],
    routed_scaling_factor: float,
    top_logit_experts: int,
) -> dict[str, Any]:
    hf_selected = hf["selected_experts"].long()
    exl3_selected = exl3["selected_experts"].long()
    hf_weights_scaled = hf["routing_weights"].float() * routed_scaling_factor
    exl3_weights = exl3["routing_weights"].float()
    sorted_match = torch.equal(torch.sort(hf_selected, dim=-1).values, torch.sort(exl3_selected, dim=-1).values)
    exact_match = torch.equal(hf_selected, exl3_selected)
    per_token_set_match = (
        torch.sort(hf_selected, dim=-1).values == torch.sort(exl3_selected, dim=-1).values
    ).all(dim=-1)

    result: dict[str, Any] = {
        "selected_exact_match_all_tokens": exact_match,
        "selected_set_match_all_tokens": sorted_match,
        "selected_set_match_fraction": round(float(per_token_set_match.float().mean().item()), 8),
        "router_logits": diff_metrics(hf["router_logits"], exl3["router_logits"]),
        "routing_weights_scaled": diff_metrics(hf_weights_scaled, exl3_weights),
        "e_score_correction_bias": diff_metrics(hf["e_score_correction_bias"], exl3["e_score_correction_bias"])
        if "e_score_correction_bias" in hf and "e_score_correction_bias" in exl3
        else None,
        "positions": {},
    }
    for pos in positions:
        hf_logits_pos = hf["router_logits"][pos].float()
        exl3_logits_pos = exl3["router_logits"][pos].float()
        hf_choice_scores = hf_logits_pos.sigmoid()
        exl3_choice_scores = exl3_logits_pos.sigmoid()
        if "e_score_correction_bias" in hf:
            hf_choice_scores = hf_choice_scores + hf["e_score_correction_bias"].float()
        if "e_score_correction_bias" in exl3:
            exl3_choice_scores = exl3_choice_scores + exl3["e_score_correction_bias"].float()
        hf_score_values, hf_score_indices = torch.topk(hf_choice_scores, k=min(top_logit_experts, hf_choice_scores.numel()))
        exl3_score_values, exl3_score_indices = torch.topk(exl3_choice_scores, k=min(top_logit_experts, exl3_choice_scores.numel()))
        hf_top_values, hf_top_indices = torch.topk(hf_logits_pos, k=min(top_logit_experts, hf_logits_pos.numel()))
        exl3_top_values, exl3_top_indices = torch.topk(exl3_logits_pos, k=min(top_logit_experts, exl3_logits_pos.numel()))
        result["positions"][str(pos)] = {
            "selected_exact_match": bool(torch.equal(hf_selected[pos], exl3_selected[pos])),
            "selected_set_match": bool(
                torch.equal(torch.sort(hf_selected[pos]).values, torch.sort(exl3_selected[pos]).values)
            ),
            "hf_selected_experts": [int(x) for x in hf_selected[pos].tolist()],
            "exl3_selected_experts": [int(x) for x in exl3_selected[pos].tolist()],
            "hf_routing_weights_scaled": [round(float(x), 8) for x in hf_weights_scaled[pos].tolist()],
            "exl3_routing_weights": [round(float(x), 8) for x in exl3_weights[pos].tolist()],
            "hf_top_router_logits": [
                {"expert": int(idx), "logit": round(float(value), 8)}
                for value, idx in zip(hf_top_values.tolist(), hf_top_indices.tolist(), strict=True)
            ],
            "exl3_top_router_logits": [
                {"expert": int(idx), "logit": round(float(value), 8)}
                for value, idx in zip(exl3_top_values.tolist(), exl3_top_indices.tolist(), strict=True)
            ],
            "hf_top_choice_scores": [
                {"expert": int(idx), "score": round(float(value), 8)}
                for value, idx in zip(hf_score_values.tolist(), hf_score_indices.tolist(), strict=True)
            ],
            "exl3_top_choice_scores": [
                {"expert": int(idx), "score": round(float(value), 8)}
                for value, idx in zip(exl3_score_values.tolist(), exl3_score_indices.tolist(), strict=True)
            ],
            "choice_scores_metrics": diff_metrics(hf_choice_scores, exl3_choice_scores),
            "router_logits_metrics": diff_metrics(hf_logits_pos, exl3_logits_pos),
            "routing_weights_scaled_metrics": diff_metrics(hf_weights_scaled[pos], exl3_weights[pos]),
        }
    return result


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
    target_layers = parse_int_list(args.layers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cuda devices", torch.cuda.device_count(), [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())], flush=True)
    print("seq_len", args.seq_len, "steps", steps, "layers", target_layers, "device", device, flush=True)

    hf_model, hf_load_s = load_hf_dense(args.hf_model_dir, device)
    print(f"loaded hf_dense in {hf_load_s:.3f}s", flush=True)
    exl3_model, exl3_load_s = load_exl3(args.exl3_model_dir, parse_float_list(args.use_per_device), args.max_chunk_size)
    print(f"loaded exl3 in {exl3_load_s:.3f}s", flush=True)
    escore_patch = []
    if args.patch_exl3_escore_from_hf:
        escore_patch = patch_exl3_escore_from_hf(exl3_model, hf_model, target_layers)
        print("patched exl3 e_score_correction_bias", json.dumps(escore_patch), flush=True)

    routed_scaling_factor = float(hf_model.model.language_model.config.routed_scaling_factor)
    results = []
    for step in steps:
        context_ids = [*input_ids, *generated_ids[:step]]
        positions = parse_positions(args.positions, len(context_ids))
        hf_layers, hf_logits, hf_forward_s = hf_intralayer_capture(hf_model, context_ids, target_layers, device)
        exl3_layers, exl3_logits, exl3_forward_s = exl3_intralayer_capture(exl3_model, context_ids, target_layers)

        layer_results = {}
        for layer_idx in target_layers:
            hf_cap = hf_layers[layer_idx]
            exl3_cap = exl3_layers[layer_idx]
            stage_names = ["x_input", "attn_norm", "y_attn", "x_after_attn", "mlp_norm", "y_moe", "x_after_mlp"]
            layer_result: dict[str, Any] = {
                "stages": {
                    name: compare_tensor_stage(hf_cap[name], exl3_cap[name], positions, args.top_worst_positions)
                    for name in stage_names
                    if name in hf_cap and name in exl3_cap
                }
            }
            if all(name in hf_cap and name in exl3_cap for name in ["router_logits", "routing_weights", "selected_experts", "e_score_correction_bias"]):
                layer_result["router"] = compare_router(
                    hf_cap,
                    exl3_cap,
                    positions,
                    routed_scaling_factor,
                    args.top_logit_experts,
                )
            layer_results[str(layer_idx)] = layer_result

        result = {
            "step": step,
            "context_len": len(context_ids),
            "teacher_prefix": generated_ids[:step],
            "expected_next_token_id": generated_ids[step] if step < len(generated_ids) else None,
            "positions": positions,
            "hf_forward_s": round(hf_forward_s, 6),
            "exl3_forward_s": round(exl3_forward_s, 6),
            "layers": layer_results,
            "logits": compare_logits(hf_logits, exl3_logits, top_k=5),
        }
        results.append(result)

        compact = {
            "step": step,
            "context_len": len(context_ids),
            "logit_kl_hf_to_exl3": result["logits"]["kl_hf_to_exl3"],
            "last_token_rel_rmse_by_layer_stage": {
                layer_idx: {
                    stage: layer_results[str(layer_idx)]["stages"][stage]["positions"][str(len(context_ids) - 1)]["relative_rmse"]
                    for stage in ["x_input", "x_after_attn", "y_moe", "x_after_mlp"]
                    if stage in layer_results[str(layer_idx)]["stages"]
                }
                for layer_idx in target_layers
            },
            "router_set_match_fraction": {
                layer_idx: layer_results[str(layer_idx)].get("router", {}).get("selected_set_match_fraction")
                for layer_idx in target_layers
            },
        }
        print("result", json.dumps(compact), flush=True)

    summary = {
        "format_version": 1,
        "seq_len": args.seq_len,
        "steps": steps,
        "target_layers": target_layers,
        "exl3_model_dir": args.exl3_model_dir,
        "hf_model_dir": args.hf_model_dir,
        "reference": args.reference,
        "device_names": [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        "hf_load_s": round(hf_load_s, 6),
        "exl3_load_s": round(exl3_load_s, 6),
        "patch_exl3_escore_from_hf": args.patch_exl3_escore_from_hf,
        "e_score_patch": escore_patch,
        "note": "Intra-layer teacher-forced no-cache dense comparison. HF sparse disabled, EXL3 flash_attn_nc dense.",
        "results": results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("wrote", str(output_path), flush=True)


if __name__ == "__main__":
    main()
