#!/usr/bin/env python
"""
Pure target-only repeat probe for the GLM-5.2 MTP allocator investigation.

Goal (issue MTP_TARGET_ALLOCATOR_ISSUE_2026-07-07.md, best next action #1):
establish whether the *target runtime itself* is deterministic across fresh
processes, with NO MTP involvement whatsoever.

This script deliberately:
  - never constructs the MTP/draft model,
  - never imports/uses MTP architecture beyond what the target model needs,
  - never allocates a draft cache,
  - never touches target-hidden export / verifier params.

It loads the target model exactly as the existing MTP probes do, then runs the
standard short prompt through prefill + N greedy decode tokens, and prints the
token ids. Run it in N separate processes (shell wrapper below) and compare the
first-token / 16-token outputs. If they are identical across fresh processes,
the target runtime is stable and the MTP perturbation is isolated to the
draft-cache-allocation boundary. If they differ, the target runtime itself is
non-deterministic (uninitialized buffer / atomic / allocator-state bug), and the
MTP investigation's premise is wrong.

This is a CORRECTNESS-ONLY probe. No speed is measured.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401  (registers target arch)
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = (
    "Write a concise technical note about why speculative decoding preserves "
    "greedy output when every drafted token is verified by the target model."
)


def parse_reserve(raw: str):
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def cache_size_for(prompt_len: int, extra_tokens: int) -> int:
    needed = prompt_len + extra_tokens + 2
    return ((needed + PAGE - 1) // PAGE) * PAGE


def build_input_ids(model: Model, tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    text = model.default_chat_prompt(prompt, None)
    return tokenizer.encode(text, encode_special_tokens=True).contiguous()


def block_table(cache_tokens: int) -> torch.Tensor:
    return torch.tensor([[0, cache_tokens]], dtype=torch.int32)


def target_params(cache: Cache, cache_seqlen: int, blocks: torch.Tensor) -> dict:
    params = {
        "attn_mode": "flash_attn",
        "block_table": blocks,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_seqlen], dtype=torch.int32),
    }
    apply_minimax_m3_env_params(params)
    return params


def greedy_token(logits: torch.Tensor) -> int:
    return int(torch.argmax(logits[:, -1, :], dim=-1).item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--n_gen", type=int, default=16, help="Greedy tokens to generate after the prefix.")
    ap.add_argument("--print_logits", action="store_true", help="Print top-3 logits for token0 for finer comparison.")
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    print("=" * 74)
    print("GLM-5.2 PURE target-only repeat probe (NO MTP, NO draft model)")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"reserve    : {reserve_per_device}")
    print(f"placement  : {args.placement_yaml}")
    print(f"tensor_p   : {args.tensor_p}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"n_gen      : {args.n_gen}")
    print(f"visible    : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"             cuda:{i} = {torch.cuda.get_device_name(i)}")

    # --- Load target model exactly as the MTP probes do (minus all draft setup) ---
    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    prompt_len = input_ids.shape[1]
    cache_tokens = max(cache_size_for(prompt_len, args.n_gen + 4), args.max_chunk)
    cache_tokens = ((cache_tokens + PAGE - 1) // PAGE) * PAGE
    blocks = block_table(cache_tokens)
    print(f"prompt toks: {prompt_len}")
    print(f"cache toks : {cache_tokens}")

    target_cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=1,
        max_batch_size=1,
    )

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=reserve_per_device,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"\n[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")

    # --- Prefill + greedy decode ---
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if prompt_len > 1:
        params = target_params(target_cache, 0, blocks)
        model.prefill(input_ids[:, :-1], params=params)

    params = target_params(target_cache, prompt_len - 1, blocks)
    logits = model.forward(input_ids[:, -1:], params=params)
    token0 = greedy_token(logits)
    token0_logits = logits.detach().float().cpu()[0, -1, :].clone()
    gen_ids = [token0]

    cur = token0
    cur_seq = prompt_len
    for _ in range(args.n_gen - 1):
        params = target_params(target_cache, cur_seq, blocks)
        logits = model.forward(torch.tensor([[cur]], dtype=torch.long), params=params)
        cur = greedy_token(logits)
        gen_ids.append(cur)
        cur_seq += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    print()
    print(f"token0     : {token0}")
    print(f"gen_ids    : {gen_ids}")
    if args.print_logits:
        with torch.no_grad():
            topv, topi = torch.topk(token0_logits, 5)
            print(f"token0 top5: {[(int(i), float(v)) for v, i in zip(topv, topi)]}")
            # Also show the alternate first-token candidates' logit values, so the
            # gap between the observed 334 / 14364 / 3851 flips is visible.
            for alt in (334, 14364, 3851, 61789, 26582):
                if 0 <= alt < token0_logits.shape[0]:
                    print(f"  logit[{alt}] = {float(token0_logits[alt]):.5f}")


if __name__ == "__main__":
    main()
