#!/usr/bin/env python
"""
Probe GLM target-only greedy stability with and without KV-cache reuse.

Modes:
- recompute: for every generated token, run the full prompt + accepted prefix
  through the no-cache path and read the last-token logits.
- cached: prefill once, then decode with a single KV cache object.

This isolates whether MTP replay drift is caused by lower-level target
nondeterminism or by cache/static state lifecycle across cache objects.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.util.tensor import g_tensor_cache

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = (
    "Write a concise technical note about why speculative decoding preserves "
    "greedy output when every drafted token is verified by the target model."
)
ENV_KEYS_TO_LOG = (
    "CUDA_VISIBLE_DEVICES",
    "GLM_BAD_P2P_CPU_BOUNCE_PAIRS",
    "GLM_MLA_MODE",
    "GLM_MLA_B12X_LATENT",
    "GLM_MLA_B12X_EXTEND",
    "GLM_DSA_SPARSE",
    "GLM_MLA_ABSORBED",
    "GLM_B12X_DECODE_GRAPH",
    "GLM_IDX_DECODE_GRAPH",
    "GLM_IDX_SCORE_KERNEL",
    "GLM_IDX_SCORE_GRAPH",
    "GLM_DSA_GATHER",
    "GLM_DSA_GATHER_MIN_CTX",
    "GLM_MLA_DECODE_EINSUM_FP16",
    "GLM_DSA_PREFILL_GATHER",
    "GLM_IDX_PREFILL_QUERY_TILE",
    "GLM_IDX_PREFILL_KEY_TILE",
    "GLM_MLA_LATENT_QSUB",
    "EXL3_GEMV_BSZ1",
    "GLM_PREFILL_PIPELINE",
    "GLM_PREFILL_PIPELINE_GRAPH",
    "GLM_F9_NONSM120_TF32",
)


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def build_input_ids(model: Model, tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    text = model.default_chat_prompt(prompt, None)
    return tokenizer.encode(text, encode_special_tokens=True).contiguous()


def make_block_table(cache_tokens: int) -> torch.Tensor:
    pages = cache_tokens // PAGE
    return torch.arange(pages, dtype=torch.int32).view(1, pages)


def make_cache(model: Model, cache_tokens: int) -> Cache:
    return Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=1,
        max_batch_size=1,
    )


def reset_glm_runtime_state(model: Model) -> None:
    g_tensor_cache.drop_all()
    for name in list(vars(model)):
        if name.startswith("_prefill_graph_seg_") or name.startswith("_ls_graph_"):
            delattr(model, name)
    for module in model:
        begin_sequence = getattr(module, "_glm_begin_sequence", None)
        if begin_sequence is not None:
            begin_sequence()
        if hasattr(module, "_latent_contig_cache"):
            module._latent_contig_cache = None
            module._latent_contig_cache_capacity_tokens = 0
        for name in (
            "_b12x_cache",
            "_b12x_static_q",
            "_b12x_static_active",
            "_b12x_graph",
            "_b12x_graph_pv",
            "_idx_graph",
            "_idx_static_x",
            "_idx_static_qr",
            "_idx_static_pos",
            "_idx_out_q",
            "_idx_out_k",
            "_idx_out_wp",
            "_idx_score_out",
            "_idx_score_tdev",
            "_idx_score_graph",
            "_decode_graph_T",
            "_latent_graph_idx",
            "_prefill_graph_cs",
        ):
            if hasattr(module, name):
                setattr(module, name, None)
        if hasattr(module, "_segment_graph_active"):
            module._segment_graph_active = False
        if hasattr(module, "_prefill_graph_active"):
            module._prefill_graph_active = False
        if hasattr(module, "_idx_tail_graphs"):
            module._idx_tail_graphs = {}
        if hasattr(module, "_idx_tail_outs"):
            module._idx_tail_outs = {}


@torch.inference_mode()
def zero_cache(cache: Cache) -> None:
    for layer in cache.layers.values():
        if layer.k is not None:
            layer.k.zero_()
        if layer.v is not None:
            layer.v.zero_()


def greedy_topk_cpu(logits: torch.Tensor, k: int = 5) -> tuple[int, list[int]]:
    last = logits[0, -1, :].detach().float().cpu()
    top = torch.topk(last, k=k).indices.tolist()
    return int(torch.argmax(last).item()), top


@torch.inference_mode()
def run_recompute(model: Model, input_ids: torch.Tensor, num_tokens: int) -> list[int]:
    ids = input_ids.clone()
    out: list[int] = []
    reset_glm_runtime_state(model)
    for step in range(num_tokens):
        params = {
            "attn_mode": "flash_attn_nc",
            "last_tokens_only": 1,
        }
        apply_minimax_m3_env_params(params)
        logits = model.forward(ids, params)
        token, top = greedy_topk_cpu(logits)
        print(
            f"[recompute] step={step:02d} in_len={ids.shape[1]} "
            f"got={token} top={top}",
            flush=True,
        )
        out.append(token)
        ids = torch.cat([ids, torch.tensor([[token]], dtype=torch.long)], dim=1)
    return out


@torch.inference_mode()
def prefill_prefix(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
) -> int:
    prefix_len = input_ids.shape[1] - 1
    for start in range(0, prefix_len, max_chunk):
        end = min(start + max_chunk, prefix_len)
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([start], dtype=torch.int32),
        }
        apply_minimax_m3_env_params(params)
        model.prefill(input_ids[:, start:end].contiguous(), params)
    return prefix_len


@torch.inference_mode()
def run_cached(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
    num_tokens: int,
    zero_target_cache: bool,
) -> list[int]:
    reset_glm_runtime_state(model)
    if zero_target_cache:
        zero_cache(cache)
    cache_pos = prefill_prefix(model, cache, block_table, input_ids, max_chunk)
    token = int(input_ids[0, -1].item())
    out: list[int] = []
    for step in range(num_tokens):
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([cache_pos + step], dtype=torch.int32),
            "last_tokens_only": 1,
        }
        apply_minimax_m3_env_params(params)
        logits = model.forward(torch.tensor([[token]], dtype=torch.long), params)
        token, top = greedy_topk_cpu(logits)
        print(
            f"[cached] step={step:02d} cache_pos={cache_pos + step} "
            f"got={token} top={top}",
            flush=True,
        )
        out.append(token)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--mode", choices=("recompute", "cached"), default="recompute")
    ap.add_argument("--num_tokens", type=int, default=14)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--zero_target_cache", action="store_true")
    args = ap.parse_args()

    print("=" * 74)
    print("GLM target recompute/cached oracle probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"mode       : {args.mode}")
    print(f"tokens     : {args.num_tokens}")
    print(f"repeats    : {args.repeats}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"reserve    : {args.reserve}")
    print(f"placement  : {args.placement_yaml}")
    print(f"tensor_p   : {args.tensor_p}")
    print("env        : " + " ".join(
        f"{k}={os.environ[k]}" for k in ENV_KEYS_TO_LOG if k in os.environ
    ))

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    cache_tokens = max(
        round_page(input_ids.shape[1] + args.num_tokens + 2),
        round_page(args.max_chunk),
    )
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")

    cached_caches: list[Cache] = []
    block_table = None
    if args.mode == "cached":
        # Cache tensors are allocated by module load_local(), so attach caches
        # before model.load().
        cached_caches = [make_cache(model, cache_tokens) for _ in range(args.repeats)]
        block_table = make_block_table(cache_tokens)

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")

    sequences: list[list[int]] = []
    for run in range(args.repeats):
        print(f"[run] {run}", flush=True)
        if args.mode == "recompute":
            seq = run_recompute(model, input_ids, args.num_tokens)
        else:
            seq = run_cached(
                model,
                cached_caches[run],
                block_table,
                input_ids,
                args.max_chunk,
                args.num_tokens,
                args.zero_target_cache,
            )
        sequences.append(seq)
        print(f"[{args.mode}] run={run} ids={seq}", flush=True)

    unique = {tuple(seq) for seq in sequences}
    print(f"[summary] unique_sequences={len(unique)}", flush=True)
    for idx, seq in enumerate(sorted(unique)):
        print(f"[summary] seq{idx}={list(seq)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
