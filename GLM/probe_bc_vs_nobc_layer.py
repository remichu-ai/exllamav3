#!/usr/bin/env python3
"""Single-layer BC vs no-BC MoE forward comparison on real hidden states.

Loads the model, prefills a short prompt, captures the MLP input hidden state
of selected layers during one real decode token, then re-runs each captured
BlockSparseMLP forward twice on identical inputs:
  arm A: normal decode path (BC bsz1 fused)     [EXL_BSM_DISABLE_BC unset]
  arm B: BC disabled                            [EXL_BSM_DISABLE_BC=1 +
                                                 params disable_gated_mlp_bc]
and reports output cosine / max-abs / relative-RMS per layer, plus the same
comparison for the shared-experts GatedMLP alone. This isolates the kernel-
choice numerics that the outer decode segment graph inherits (capture always
disables BC), with zero CUDA graphs involved.
"""
from __future__ import annotations

import argparse
import os

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

from GLM.quality_gate_r2 import (
    DEFAULT_MODEL,
    DEFAULT_PLACEMENT,
    PAGE,
    make_block_table,
    parse_reserve,
    round_page,
)


def metrics(a: torch.Tensor, b: torch.Tensor) -> str:
    af, bf = a.float(), b.float()
    delta = (af - bf).abs()
    cos = torch.nn.functional.cosine_similarity(
        af.reshape(1, -1), bf.reshape(1, -1)
    ).item()
    rel_rms = (delta.pow(2).mean().sqrt() / bf.pow(2).mean().sqrt().clamp_min(1e-12)).item()
    return (
        f"cos={cos:.9f} max_abs={delta.max().item():.6g} "
        f"mean_abs={delta.mean().item():.6g} rel_rms={rel_rms:.6g} "
        f"ref_absmax={bf.abs().max().item():.4g}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--placement-yaml", default=DEFAULT_PLACEMENT)
    parser.add_argument("--reserve", default="8,8,4,1.5,2")
    parser.add_argument("--layers", default="1,2,30,60",
                        help="comma-separated MoE layer indices to compare")
    parser.add_argument("--context-tokens", type=int, default=2048)
    args = parser.parse_args()
    want_layers = {int(v) for v in args.layers.split(",") if v.strip()}

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_tokens = round_page(args.context_tokens + 64 + PAGE)
    cache = Cache(model, max_num_tokens=cache_tokens,
                  layer_type=CacheLayer_fp16, max_batch_size=1)
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml,
        tensor_p=True,
    )
    tokenizer = Tokenizer.from_config(config)

    # Wrap target-layer MLP forwards to capture the decode-token input.
    captured: dict[int, dict] = {}
    targets = []
    for module in model:
        mlp = getattr(module, "mlp", None)
        layer_idx = getattr(module, "layer_idx", None)
        if isinstance(mlp, BlockSparseMLP) and layer_idx in want_layers:
            targets.append((layer_idx, mlp))
    if not targets:
        raise RuntimeError("no target BlockSparseMLP layers found")

    wrapped = {}
    def wrap(layer_idx, mlp):
        orig = mlp.forward
        def hooked(x, params, out_dtype=None):
            if x.shape[0] * x.shape[1] == 1 and layer_idx not in captured:
                captured[layer_idx] = {"x": x.detach().clone()}
            return orig(x, params, out_dtype)
        mlp.forward = hooked
        wrapped[layer_idx] = orig
    for layer_idx, mlp in targets:
        wrap(layer_idx, mlp)

    text = "The 2026 review of long-context inference engines found that " * 200
    ids = tokenizer.encode(text)[:, : args.context_tokens]
    block_table = make_block_table(cache_tokens)
    # Prefill then a few real decode tokens so BC helpers reach steady state
    # (call 1 eager, call 2 internal capture, call 3+ graph launch).
    from GLM.quality_gate_r2 import prefill_teacher_context
    from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
    prefill_teacher_context(model, cache, block_table, ids, 2048)
    next_token = int(ids[0, -1].item())
    pos = ids.shape[-1] - 1
    with torch.inference_mode():
        for _ in range(4):
            params = {
                "attn_mode": "flash_attn",
                "block_table": block_table,
                "cache": cache,
                "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
                "last_tokens_only": 1,
            }
            apply_minimax_m3_env_params(params)
            logits = model.forward(
                torch.tensor([[next_token]], dtype=torch.long), params
            )
            next_token = int(logits.float().argmax(dim=-1).reshape(-1)[-1].item())
            pos += 1

    for layer_idx, _mlp in targets:
        if layer_idx not in captured:
            print(f"layer {layer_idx}: no bsz1 input captured, skipped")

    # Restore original forwards before comparison calls.
    for layer_idx, mlp in targets:
        mlp.forward = wrapped[layer_idx]

    print("\n=== BC vs no-BC single-layer comparison (identical inputs) ===")
    for layer_idx, mlp in targets:
        if layer_idx not in captured:
            continue
        x = captured[layer_idx]["x"]
        base_params = {"reconstruct": False}
        os.environ.pop("EXL_BSM_DISABLE_BC", None)
        with torch.inference_mode():
            out_bc = mlp.forward(x.clone(), dict(base_params)).detach().clone()
            out_bc2 = mlp.forward(x.clone(), dict(base_params)).detach().clone()
        os.environ["EXL_BSM_DISABLE_BC"] = "1"
        nobc_params = dict(base_params)
        nobc_params["disable_gated_mlp_bc"] = True
        with torch.inference_mode():
            out_nobc = mlp.forward(x.clone(), nobc_params).detach().clone()
        os.environ.pop("EXL_BSM_DISABLE_BC", None)
        print(f"layer {layer_idx} dev={mlp.device} BC-repeat  {metrics(out_bc2, out_bc)}")
        print(f"layer {layer_idx} dev={mlp.device} noBC-vs-BC {metrics(out_nobc, out_bc)}")
        sh = mlp.shared_experts
        if sh is not None:
            with torch.inference_mode():
                sh_bc = sh.forward(x.clone(), {"reconstruct": False}).detach().clone()
                sh_nobc = sh.forward(
                    x.clone(), {"reconstruct": False, "disable_gated_mlp_bc": True}
                ).detach().clone()
            print(f"layer {layer_idx} shared-exp noBC-vs-BC {metrics(sh_nobc, sh_bc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
