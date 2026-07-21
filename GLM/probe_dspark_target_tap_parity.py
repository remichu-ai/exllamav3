#!/usr/bin/env python3
"""Compare real ExL GLM target taps with a streamed native-BF16 target."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaRotaryEmbedding,
)

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.constants import PAGE_SIZE
from exllamav3.util import cuda_sync_active

from bench_step3_decode_vs_ctx import build_input_ids
from probe_dspark_backbone_parity import (
    SPECULATORS,
    SPECULATORS_COMMIT,
    git_rev,
    load_official,
    official_forward,
    tensor_delta,
)


EXL_TARGET = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
HF_TARGET = "/home/remichu/gallama/models/GLM-5.2-Full"
RAW_DSPARK = "/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark"
PLACEMENT = "GLM/glm5_2_placement_8gpu_3bpw.yaml"
TAP_LAYERS = (7, 22, 38, 54, 69)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exl-target", default=EXL_TARGET)
    parser.add_argument("--hf-target", default=HF_TARGET)
    parser.add_argument("--raw-dspark", default=RAW_DSPARK)
    parser.add_argument("--speculators", default=SPECULATORS)
    parser.add_argument("--placement-yaml", default=PLACEMENT)
    parser.add_argument("--reserve", default="8,8,2,1,1,1,1,1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--max-chunk", type=int, default=256)
    parser.add_argument("--anchors", default="31,63,127,191,255")
    parser.add_argument("--self-test-mini", default=None)
    parser.add_argument("--self-test-length", type=int, default=32)
    return parser.parse_args()


def parse_reserve(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def round_page(length: int) -> int:
    return ((length + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE


def assign_tensor(module: nn.Module, name: str, tensor: torch.Tensor):
    parent = module
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    current = getattr(parent, parts[-1])
    if isinstance(current, nn.Parameter):
        value = nn.Parameter(tensor, requires_grad=False)
    else:
        value = tensor
    setattr(parent, parts[-1], value)


class ShardedCheckpoint:

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir).resolve()
        index_path = self.model_dir / "model.safetensors.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = index["weight_map"]
        self.total_size = int(index.get("metadata", {}).get("total_size", 0))

    def handles_for(self, names: list[str], stack: ExitStack):
        files = sorted({self.weight_map[name] for name in names})
        return {
            filename: stack.enter_context(
                safe_open(self.model_dir / filename, framework="pt", device="cpu")
            )
            for filename in files
        }

    def get(self, name: str, handles) -> torch.Tensor:
        filename = self.weight_map[name]
        return handles[filename].get_tensor(name)


def layer_checkpoint_names(checkpoint: ShardedCheckpoint, layer_idx: int) -> list[str]:
    prefix = f"model.layers.{layer_idx}."
    return [name for name in checkpoint.weight_map if name.startswith(prefix)]


def load_streamed_layer(
    checkpoint: ShardedCheckpoint,
    config,
    layer_idx: int,
    device: torch.device,
) -> GlmMoeDsaDecoderLayer:
    with torch.device("meta"):
        layer = GlmMoeDsaDecoderLayer(config, layer_idx)
    prefix = f"model.layers.{layer_idx}."
    checkpoint_names = layer_checkpoint_names(checkpoint, layer_idx)

    with ExitStack() as stack:
        handles = checkpoint.handles_for(checkpoint_names, stack)
        packed_experts = hasattr(layer.mlp, "experts")
        for local_name in layer.state_dict():
            if packed_experts and local_name in {
                "mlp.experts.gate_up_proj",
                "mlp.experts.down_proj",
            }:
                continue
            checkpoint_name = prefix + local_name
            if checkpoint_name not in checkpoint.weight_map:
                raise KeyError(f"missing native layer tensor: {checkpoint_name}")
            tensor = checkpoint.get(checkpoint_name, handles).to(device)
            assign_tensor(layer, local_name, tensor)

        if packed_experts:
            num_experts = int(config.n_routed_experts)
            hidden_size = int(config.hidden_size)
            intermediate = int(config.moe_intermediate_size)
            gate_up = torch.empty(
                (num_experts, 2 * intermediate, hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
            down = torch.empty(
                (num_experts, hidden_size, intermediate),
                dtype=torch.bfloat16,
                device=device,
            )
            for expert_idx in range(num_experts):
                expert_prefix = prefix + f"mlp.experts.{expert_idx}."
                gate_up[expert_idx, :intermediate].copy_(
                    checkpoint.get(expert_prefix + "gate_proj.weight", handles)
                )
                gate_up[expert_idx, intermediate:].copy_(
                    checkpoint.get(expert_prefix + "up_proj.weight", handles)
                )
                down[expert_idx].copy_(
                    checkpoint.get(expert_prefix + "down_proj.weight", handles)
                )
            assign_tensor(layer, "mlp.experts.gate_up_proj", gate_up)
            assign_tensor(layer, "mlp.experts.down_proj", down)

    meta = [name for name, tensor in layer.state_dict().items() if tensor.is_meta]
    if meta:
        raise RuntimeError(f"native layer {layer_idx} still has meta tensors: {meta}")
    return layer.eval()


@torch.inference_mode()
def stream_native_target(
    model_dir: str,
    input_ids: torch.Tensor,
    device: torch.device,
    capture_layers: tuple[int, ...],
):
    checkpoint = ShardedCheckpoint(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    config._attn_implementation = "eager"
    ids = input_ids.to(device)

    embed_name = "model.embed_tokens.weight"
    with ExitStack() as stack:
        handles = checkpoint.handles_for([embed_name], stack)
        embedding = checkpoint.get(embed_name, handles).to(device)
        hidden = F.embedding(ids, embedding)
    del embedding

    position_ids = torch.arange(
        hidden.shape[1], dtype=torch.long, device=device
    ).unsqueeze(0)
    rotary = GlmMoeDsaRotaryEmbedding(config=config, device=device).to(device)
    position_embeddings = rotary(hidden, position_ids=position_ids)
    causal_mask = create_causal_mask(
        config=config,
        inputs_embeds=hidden,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
    )
    captures = {}
    prev_topk = None
    print(
        f"[native stream] model={Path(model_dir).resolve()} "
        f"checkpoint_bytes={checkpoint.total_size} layers={config.num_hidden_layers}",
        flush=True,
    )

    for layer_idx in range(config.num_hidden_layers):
        t0 = time.perf_counter()
        layer = load_streamed_layer(checkpoint, config, layer_idx, device)
        cuda_sync_active()
        loaded = time.perf_counter()
        hidden, prev_topk = layer(
            hidden,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            position_embeddings=position_embeddings,
            prev_topk_indices=prev_topk,
        )
        cuda_sync_active()
        forwarded = time.perf_counter()
        if layer_idx in capture_layers:
            captures[layer_idx] = hidden.detach().cpu().to(torch.bfloat16).clone()
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        print(
            f"[native layer] {layer_idx:02d}/{config.num_hidden_layers - 1:02d} "
            f"load={loaded - t0:.2f}s forward={forwarded - loaded:.2f}s "
            f"allocated={allocated:.2f}GiB",
            flush=True,
        )
        del layer
        gc.collect()
        torch.cuda.empty_cache()

    norm_name = "model.norm.weight"
    head_name = "lm_head.weight"
    with ExitStack() as stack:
        handles = checkpoint.handles_for([norm_name, head_name], stack)
        norm_weight = checkpoint.get(norm_name, handles).to(device)
        hidden_float = hidden.float()
        hidden = hidden_float * torch.rsqrt(
            hidden_float.pow(2).mean(dim=-1, keepdim=True) + config.rms_norm_eps
        )
        hidden = hidden.to(norm_weight.dtype) * norm_weight
        lm_head = checkpoint.get(head_name, handles).to(device)
        logits = F.linear(hidden, lm_head)
        target_ids = logits.argmax(dim=-1).cpu()
    final_hidden = hidden.detach().cpu().to(torch.bfloat16)
    del hidden, hidden_float, norm_weight, lm_head, logits, rotary
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "captures": captures,
        "target_ids": target_ids,
        "final_hidden": final_hidden,
        "config": config,
    }


def full_dense_env():
    return {
        "GLM_MLA_MODE": "latent",
        "GLM_MLA_B12X_LATENT": "0",
        "GLM_MLA_B12X_EXTEND": "0",
        "GLM_DSA_SPARSE": "0",
        "GLM_DSA_GATHER": "0",
        "GLM_DSA_PREFILL_GATHER": "0",
        "GLM_B12X_DECODE_GRAPH": "0",
        "GLM_IDX_DECODE_GRAPH": "0",
        "GLM_DECODE_SEGMENT_GRAPH": "0",
        "GLM_PREFILL_PIPELINE": "0",
        "GLM_MLA_ABSORBED": "0",
        "GLM_MLA_DECODE_EINSUM_FP16": "1",
        "EXL3_INT8_GEMV": "1",
    }


@torch.inference_mode()
def capture_exl_target(
    model_dir: str,
    input_ids: torch.Tensor,
    placement_yaml: str,
    reserve: list[float],
    max_chunk: int,
):
    old_env = {name: os.environ.get(name) for name in full_dense_env()}
    os.environ.update(full_dense_env())
    try:
        config = Config.from_directory(model_dir)
        model = Model.from_config(config)
        cache_tokens = round_page(input_ids.shape[1] + 1)
        cache = Cache(
            model,
            max_num_tokens=cache_tokens,
            layer_type=CacheLayer_fp16,
            max_batch_size=1,
        )
        t0 = time.perf_counter()
        model.load(
            progressbar=True,
            autosplit_no_forward=True,
            reserve_per_device=reserve,
            segment_topology_yaml=placement_yaml,
            tensor_p=True,
            max_chunk_size=max_chunk,
            max_output_size=1,
        )
        print(f"[exl load] seconds={time.perf_counter() - t0:.1f}", flush=True)
        block_table = torch.arange(
            cache_tokens // PAGE_SIZE, dtype=torch.int32
        ).unsqueeze(0)
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([0], dtype=torch.int32),
            "export_state_layers": set(TAP_LAYERS),
        }
        logits = model.forward(input_ids=input_ids, params=params)
        cuda_sync_active()
        captures = {
            layer_idx: tensor.detach().cpu().clone()
            for layer_idx, tensor in zip(TAP_LAYERS, params["export_states"])
        }
        target_ids = logits.argmax(dim=-1).cpu()
        print(
            f"[exl forward] shape={list(logits.shape)} taps="
            f"{[list(captures[layer].shape) for layer in TAP_LAYERS]}",
            flush=True,
        )
        model.unload()
        del logits, model, cache, config
        gc.collect()
        torch.cuda.empty_cache()
        return {"captures": captures, "target_ids": target_ids}
    finally:
        for name, value in old_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def target_tap_metrics(exl: torch.Tensor, native: torch.Tensor) -> dict:
    base = tensor_delta(exl, native)
    exl_float = exl.float()
    native_float = native.float()
    row_cosine = F.cosine_similarity(exl_float, native_float, dim=-1).reshape(-1)
    base.update({
        "row_cosine_mean": float(row_cosine.mean().item()),
        "row_cosine_min": float(row_cosine.min().item()),
        "exl_rms": float(exl_float.pow(2).mean().sqrt().item()),
        "native_rms": float(native_float.pow(2).mean().sqrt().item()),
    })
    return base


@torch.inference_mode()
def proposal_audit(
    raw_dspark: str,
    speculators: str,
    device: torch.device,
    input_ids: torch.Tensor,
    anchors: list[int],
    exl_result: dict,
    native_result: dict,
):
    speculators_path = Path(speculators).resolve()
    if git_rev(speculators_path) != SPECULATORS_COMMIT:
        raise RuntimeError("unexpected pinned Speculators revision")
    official = load_official(Path(raw_dspark).resolve(), speculators_path, device)
    exl_config = Config.from_directory(raw_dspark)
    output_model = Model.from_config(exl_config)
    output_model.load(
        device=device,
        progressbar=True,
        max_chunk_size=exl_config.block_size,
        max_output_size=exl_config.block_size,
    )

    rows = []
    for anchor_idx in anchors:
        anchor_token = int(input_ids[0, anchor_idx].item())
        arms = {}
        for name, result in (("exl_target", exl_result), ("native_target", native_result)):
            taps = [
                result["captures"][layer][:, :anchor_idx].to(
                    device=device, dtype=torch.bfloat16
                )
                for layer in TAP_LAYERS
            ]
            _, hidden, _ = official_forward(official, taps, anchor_token)
            proposal = output_model.output_head.sample(
                hidden,
                torch.tensor([anchor_token], dtype=torch.long),
            )
            target_token = int(result["target_ids"][0, anchor_idx].item())
            proposal_token = int(proposal.tokens[0, 0].item())
            arms[name] = {
                "target_token": target_token,
                "proposal_token": proposal_token,
                "p1_match": proposal_token == target_token,
                "confidence_p1": float(proposal.confidence[0, 0].item()),
                "proposals": proposal.tokens[0].cpu().tolist(),
            }
        row = {
            "anchor_index": anchor_idx,
            "anchor_token": anchor_token,
            "arms": arms,
        }
        rows.append(row)
        print(f"[proposal] {json.dumps(row, sort_keys=True)}", flush=True)

    output_model.unload()
    del output_model, official
    gc.collect()
    torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def self_test(model_dir: str, length: int, device: torch.device):
    config = AutoConfig.from_pretrained(model_dir)
    input_ids = (
        torch.arange(length, dtype=torch.long).unsqueeze(0)
        % int(config.vocab_size)
    )
    capture_layers = tuple(range(config.num_hidden_layers))
    streamed = stream_native_target(model_dir, input_ids, device, capture_layers)
    print(f"[self-test] loading ordinary HF model={model_dir}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map=str(device),
        attn_implementation="eager",
    ).eval()
    output = model(
        input_ids.to(device),
        use_cache=False,
        output_hidden_states=True,
    )
    reference_ids = output.logits.argmax(dim=-1).cpu()
    reference_hidden = output.hidden_states[-1].detach().cpu().to(torch.bfloat16)
    metrics = tensor_delta(streamed["final_hidden"], reference_hidden)
    top1 = float((streamed["target_ids"] == reference_ids).float().mean().item())
    summary = {"final_hidden": metrics, "top1_agreement": top1}
    print(f"[self-test] {json.dumps(summary, sort_keys=True)}", flush=True)
    gate = metrics["cosine"] >= 0.9999 and top1 == 1.0
    print(json.dumps({"self_test": "PASS" if gate else "FAIL"}), flush=True)
    if not gate:
        raise SystemExit(1)


def main():
    args = parse_args()
    device = torch.device(args.device)
    if args.self_test_mini:
        self_test(args.self_test_mini, args.self_test_length, device)
        return
    if args.length < 2:
        raise ValueError("--length must be at least 2")
    anchors = [int(item) for item in args.anchors.split(",") if item.strip()]
    if not anchors or any(index <= 0 or index >= args.length for index in anchors):
        raise ValueError("anchors must be inside the prompt and greater than zero")

    exl_config = Config.from_directory(args.exl_target)
    tokenizer = Tokenizer.from_config(exl_config)
    input_ids = build_input_ids(
        tokenizer,
        Model.from_config(exl_config),
        args.length,
        natural_text=True,
    )
    print(
        f"device={device} gpu={torch.cuda.get_device_name(device)} "
        f"length={args.length} anchors={anchors}",
        flush=True,
    )
    exl_result = capture_exl_target(
        args.exl_target,
        input_ids,
        args.placement_yaml,
        parse_reserve(args.reserve),
        args.max_chunk,
    )
    native_result = stream_native_target(
        args.hf_target,
        input_ids,
        device,
        TAP_LAYERS,
    )
    tap_metrics = {
        str(layer): target_tap_metrics(
            exl_result["captures"][layer],
            native_result["captures"][layer],
        )
        for layer in TAP_LAYERS
    }
    print(f"[tap metrics] {json.dumps(tap_metrics, sort_keys=True)}", flush=True)
    proposals = proposal_audit(
        args.raw_dspark,
        args.speculators,
        device,
        input_ids,
        anchors,
        exl_result,
        native_result,
    )
    summary = {
        "tap_metrics": tap_metrics,
        "proposal_p1": {
            arm: sum(row["arms"][arm]["p1_match"] for row in proposals)
            for arm in ("exl_target", "native_target")
        },
        "proposal_count": len(proposals),
    }
    print(f"[final] {json.dumps(summary, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
