#!/usr/bin/env python3
"""Compare the raw ExL DSpark backbone with pinned Speculators end to end."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from exllamav3 import Cache, Config, Model
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.constants import PAGE_SIZE
from exllamav3.util import cuda_sync_active


MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark"
SPECULATORS = "/tmp/speculators-dspark-reference"
SPECULATORS_COMMIT = "6030a44f2f25c53c031d82caa46631311c1a920a"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--speculators", default=SPECULATORS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lengths", default="256,8192")
    parser.add_argument("--anchor-token-id", type=int, default=12345)
    return parser.parse_args()


def git_rev(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def round_page(length: int) -> int:
    return ((length + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE


def deterministic_taps(
    length: int,
    hidden_size: int,
    count: int,
    device: torch.device,
) -> list[torch.Tensor]:
    token = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    dim = torch.arange(hidden_size, device=device, dtype=torch.float32).unsqueeze(0)
    taps = []
    for index in range(count):
        phase = token * (0.0007 * (index + 1))
        phase = phase + dim * (0.0013 + 0.0001 * index)
        tap = (phase.sin() * 0.75 + phase.cos() * 0.125).to(torch.bfloat16)
        taps.append(tap.unsqueeze(0))
    return taps


def tensor_delta(left: torch.Tensor, right: torch.Tensor) -> dict:
    left = left.float()
    right = right.float()
    delta = (left - right).abs()
    cosine = torch.nn.functional.cosine_similarity(
        left.reshape(1, -1),
        right.reshape(1, -1),
    )
    return {
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
        "cosine": float(cosine.item()),
    }


class OfficialBackbone(nn.Module):

    def __init__(self, config: dict, definitions, device: torch.device):
        super().__init__()
        transformer = Qwen3Config(**config["transformer_layer_config"])
        transformer._attn_implementation = "eager"
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(
                transformer.vocab_size,
                transformer.hidden_size,
            )
            self.fc = nn.Linear(
                len(config["aux_hidden_state_layer_ids"])
                * transformer.hidden_size,
                transformer.hidden_size,
                bias=False,
            )
            self.hidden_norm = Qwen3RMSNorm(
                transformer.hidden_size,
                eps=transformer.rms_norm_eps,
            )
            self.layers = nn.ModuleList([
                definitions.Qwen3DFlashDecoderLayer(transformer, layer_idx)
                for layer_idx in range(transformer.num_hidden_layers)
            ])
            self.norm = Qwen3RMSNorm(
                transformer.hidden_size,
                eps=transformer.rms_norm_eps,
            )
        self.rotary_emb = Qwen3RotaryEmbedding(transformer).to(device)
        self.block_size = config["block_size"]
        self.mask_token_id = config["mask_token_id"]


def assign_parameter(module: nn.Module, name: str, tensor: torch.Tensor):
    parent = module
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))


def load_official(model_dir: Path, speculators: Path, device: torch.device):
    definitions_path = (
        speculators
        / "src/speculators/models/dflash/model_definitions.py"
    )
    spec = importlib.util.spec_from_file_location(
        "pinned_speculators_dflash_model_definitions",
        definitions_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pinned definitions: {definitions_path}")
    definitions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(definitions)

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = OfficialBackbone(config, definitions, device)
    parameters = dict(model.named_parameters())
    model_file = model_dir / "model.safetensors"
    with safe_open(model_file, framework="pt", device="cpu") as handle:
        for name in parameters:
            if name not in handle.keys():
                raise KeyError(f"official backbone tensor is missing: {name}")
            assign_parameter(model, name, handle.get_tensor(name).to(device))
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("official backbone still contains meta parameters")
    model.eval()
    return model


def official_forward(
    model,
    taps: list[torch.Tensor],
    anchor_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    context = torch.cat(taps, dim=-1)
    context = model.hidden_norm(model.fc(context))
    block_ids = torch.full(
        (1, model.block_size),
        model.mask_token_id,
        dtype=torch.long,
        device=context.device,
    )
    block_ids[:, 0] = anchor_token_id
    hidden = model.embed_tokens(block_ids)
    positions = torch.arange(
        context.shape[1] + model.block_size,
        dtype=torch.long,
        device=context.device,
    ).unsqueeze(0)
    position_embeddings = model.rotary_emb(hidden, positions)
    layers = []
    for layer in model.layers:
        hidden = layer(
            hidden_states=hidden,
            target_hidden=context,
            attention_mask=None,
            position_ids=positions[:, -model.block_size :],
            use_cache=False,
            position_embeddings=position_embeddings,
        )
        layers.append(hidden.detach().half().clone())
    return context.detach().half(), model.norm(hidden).detach().half(), layers


def exl_forward(
    model,
    cache: Cache,
    taps: list[torch.Tensor],
    anchor_token_id: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], object]:
    exl_taps = [tap.half() for tap in taps]
    block_table = torch.arange(
        cache.max_num_tokens // PAGE_SIZE,
        dtype=torch.int32,
    ).unsqueeze(0)
    update_params = {
        "block_table": block_table,
        "cache_seqlens": torch.tensor([0], dtype=torch.int32),
    }
    model.update_kv_from_target(exl_taps, cache, update_params)
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([length], dtype=torch.int32),
        "export_state_layers": set(range(model.config.num_hidden_layers)),
    }
    anchor = torch.tensor([[anchor_token_id]], dtype=torch.long)
    hidden = model.forward(anchor, params)
    result = model.sample_from_state(hidden, params)
    return (
        update_params["target_hidden_cc"].detach().half(),
        hidden.detach().half(),
        [state.detach().half() for state in params["export_states"]],
        result,
    )


def main():
    args = parse_args()
    model_dir = Path(args.model).resolve()
    speculators = Path(args.speculators).resolve()
    if git_rev(speculators) != SPECULATORS_COMMIT:
        raise RuntimeError("unexpected pinned Speculators revision")
    lengths = [int(item) for item in args.lengths.split(",")]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("--lengths must contain positive integers")
    device = torch.device(args.device)
    print(
        f"device={device} gpu={torch.cuda.get_device_name(device)} "
        f"model={model_dir} lengths={lengths}",
        flush=True,
    )

    official = load_official(model_dir, speculators, device)
    exl_config = Config.from_directory(str(model_dir))
    exl_model = Model.from_config(exl_config)
    cache = Cache(
        exl_model,
        max_num_tokens=round_page(max(lengths) + exl_config.block_size),
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    exl_model.load(
        device=device,
        progressbar=True,
        max_chunk_size=exl_config.block_size,
        max_output_size=exl_config.block_size,
    )
    print("models_loaded=1", flush=True)

    summaries = []
    with torch.inference_mode():
        for length in lengths:
            taps = deterministic_taps(
                length,
                exl_config.target_hidden_size,
                len(exl_config.target_layer_ids),
                device,
            )
            official_context, official_hidden, official_layers = official_forward(
                official,
                taps,
                args.anchor_token_id,
            )
            exl_context, exl_hidden, exl_layers, exl_result = exl_forward(
                exl_model,
                cache,
                taps,
                args.anchor_token_id,
                length,
            )
            official_result = exl_model.output_head.sample(
                official_hidden,
                torch.tensor([args.anchor_token_id], dtype=torch.long),
            )
            cuda_sync_active()
            summary = {
                "length": length,
                "context": tensor_delta(exl_context, official_context),
                "layers": [
                    tensor_delta(exl, reference)
                    for exl, reference in zip(exl_layers, official_layers)
                ],
                "final": tensor_delta(exl_hidden, official_hidden),
                "exl_tokens": exl_result.tokens.cpu().reshape(-1).tolist(),
                "official_tokens": official_result.tokens.cpu().reshape(-1).tolist(),
                "tokens_exact": bool(
                    torch.equal(exl_result.tokens, official_result.tokens)
                ),
                "confidence_max_abs": float(
                    (
                        exl_result.confidence.float()
                        - official_result.confidence.float()
                    ).abs().max().item()
                ),
            }
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True), flush=True)
            del taps
            gc.collect()
            torch.cuda.empty_cache()

    gate = all(
        summary["context"]["cosine"] >= 0.9999
        and summary["context"]["mean_abs"] <= 0.005
        and summary["final"]["cosine"] >= 0.99
        and summary["tokens_exact"]
        and summary["confidence_max_abs"] <= 0.01
        for summary in summaries
    )
    print(json.dumps({"gate": "PASS" if gate else "FAIL"}), flush=True)
    if not gate:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
