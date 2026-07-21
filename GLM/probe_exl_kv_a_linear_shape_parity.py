#!/usr/bin/env python
"""
Probe GLM layer kv_a_proj_with_mqa shape-dependent numeric drift.

The test captures the selected layer's full-prefix hidden input, then runs only
kv_a_proj_with_mqa on:

- the full [1, S, hidden] tensor, comparing the final row
- the isolated final-row [1, 1, hidden] tensor

This isolates quant-linear shape/kernel drift from RoPE, cache, and attention.
"""
from __future__ import annotations

import argparse
import os
import time
import types

import torch
import torch.nn.functional as F

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Tokenizer
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from GLM.probe_mtp_same_prefix_logits import PREFIX_CASES, PrefixCase, add_suffix
from GLM.probe_mtp_target_recompute_oracle import (
    ENV_KEYS_TO_LOG,
    PROMPT,
    build_input_ids,
    parse_reserve,
    reset_glm_runtime_state,
)


DEFAULT_MODEL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"


def selected_case(raw: str) -> PrefixCase:
    matches = [case for case in PREFIX_CASES if case.name == raw]
    if not matches:
        raise ValueError(f"unknown prefix case {raw!r}; choices={[case.name for case in PREFIX_CASES]}")
    return matches[0]


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    return float(F.cosine_similarity(af, bf, dim=0).item())


def compare(name: str, ref: torch.Tensor, cur: torch.Tensor) -> None:
    diff = (cur.float() - ref.float()).abs()
    print(
        f"[compare] name={name} ref_shape={tuple(ref.shape)} cur_shape={tuple(cur.shape)} "
        f"ref_dtype={ref.dtype} cur_dtype={cur.dtype} "
        f"max_abs_diff={float(diff.max().item()):.8g} "
        f"mean_abs_diff={float(diff.mean().item()):.8g} cosine={cosine(ref, cur):.8g}",
        flush=True,
    )


def make_params(*, reconstruct: bool = False) -> dict:
    params = {
        "attn_mode": "flash_attn_nc",
        "last_tokens_only": 1,
    }
    if reconstruct:
        params["reconstruct"] = True
    apply_minimax_m3_env_params(params)
    return params


def capture_layer_input(model: Model, ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
    block = model.modules[model.first_block_idx + layer_idx]
    mla = block.attn
    orig_project = mla._project_latent
    captured: dict[str, torch.Tensor] = {}

    def traced_project(self, x, params):
        if "x" not in captured:
            captured["x"] = x.detach().clone()
        return orig_project(x, params)

    mla._project_latent = types.MethodType(traced_project, mla)
    reset_glm_runtime_state(model)
    with torch.inference_mode():
        model.forward(ids, make_params())
    mla._project_latent = orig_project
    if "x" not in captured:
        raise RuntimeError(f"did not capture layer {layer_idx} input")
    return captured["x"]


@torch.inference_mode()
def run_linear_pair(model: Model, layer_idx: int, x_full: torch.Tensor, *, reconstruct: bool) -> None:
    block = model.modules[model.first_block_idx + layer_idx]
    mla = block.attn
    linear = mla.kv_a_proj_with_mqa
    x_row = x_full[:, -1:, :].contiguous()
    mode = "reconstruct" if reconstruct else "packed"
    print(f"\n--- kv_a_proj_with_mqa linear-only mode={mode} ---", flush=True)
    print(
        f"input_full shape={tuple(x_full.shape)} dtype={x_full.dtype} device={x_full.device}; "
        f"input_row shape={tuple(x_row.shape)}",
        flush=True,
    )

    params_full = make_params(reconstruct=reconstruct)
    params_row = make_params(reconstruct=reconstruct)
    out_full = linear.forward(x_full.contiguous(), params_full)
    out_row = linear.forward(x_row, params_row)
    out_full_last = out_full[:, -1:, :]

    unp_full = out_full[..., : linear.out_features_unpadded]
    unp_row = out_row[..., : linear.out_features_unpadded]
    unp_full_last = unp_full[:, -1:, :]
    c_full, k_full = unp_full.split([mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)
    c_row, k_row = unp_row.split([mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)

    compare(f"{mode}.raw_padded", out_full_last.cpu(), out_row.cpu())
    compare(f"{mode}.unpadded", unp_full_last.cpu(), unp_row.cpu())
    compare(f"{mode}.c_kv_pre_norm", c_full[:, -1:, :].cpu(), c_row.cpu())
    compare(f"{mode}.k_rope", k_full[:, -1:, :].cpu(), k_row.cpu())

    out_full_2 = linear.forward(x_full.contiguous(), make_params(reconstruct=reconstruct))
    out_row_2 = linear.forward(x_row, make_params(reconstruct=reconstruct))
    compare(f"{mode}.full_repeat", out_full.cpu(), out_full_2.cpu())
    compare(f"{mode}.row_repeat", out_row.cpu(), out_row_2.cpu())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--prefix_case", default="initial")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", default="4")
    ap.add_argument("--placement_yaml", default="")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--skip_reconstruct", action="store_true")
    args = ap.parse_args()

    case = selected_case(args.prefix_case)
    print("=" * 74)
    print("GLM ExLlama kv_a linear shape parity probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"prefix     : {case.name}")
    print(f"layer      : {args.layer}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"reserve    : {args.reserve}")
    print(f"placement  : {args.placement_yaml}")
    print("env        : " + " ".join(
        f"{key}={os.environ[key]}" for key in ENV_KEYS_TO_LOG if key in os.environ
    ))

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    ids = add_suffix(input_ids, case.suffix)
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"prefix toks: {ids.shape[1]}")

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml or None,
        tensor_p=args.tensor_p,
    )
    print(f"[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")

    x_full = capture_layer_input(model, ids, args.layer)
    run_linear_pair(model, args.layer, x_full, reconstruct=False)
    if not args.skip_reconstruct:
        run_linear_pair(model, args.layer, x_full, reconstruct=True)
    print("prefill/decode tok/s: N/A", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
