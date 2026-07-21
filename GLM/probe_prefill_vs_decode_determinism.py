#!/usr/bin/env python
"""
Localize the GLM-5.2 target nondeterminism: prefill vs decode.

Background: the pure target-only probe (probe_pure_target_repeat.py) showed the
target runtime is nondeterministic across fresh processes (token0 flips between
334 and 14364). The MoE expert scatter uses atomicAdd (had_hf_r_128_d_inner)
which is the prime suspect. This probe isolates whether the divergence originates
in PREFILL (bsz=prompt_len, fused exl3_moe atomicAdd path) or in DECODE (bsz=1,
deterministic reduce path).

Test, in a SINGLE process:
  1. Prefill the prompt once (producing the shared post-prefill state).
  2. Decode token0 from that state.  (shared)
  3. Snapshot the post-token0 cache.
  4. Decode token1 from the snapshot (branch A).
  5. Restore the snapshot; decode token1 again (branch B).
  6. Compare branch A vs branch B logits exactly.

If A == B exactly: decode is deterministic given a fixed prefill state, so the
cross-process nondeterminism originates in PREFILL (the fused MoE atomicAdd
scatter). This is the expected outcome and pinpoints the MoE atomic scatter.

Then, to show prefill is the nondeterministic step:
  7. Re-run prefill + token0 in a loop (resetting state each time) and record
     token0's logit[334] / logit[14364]. If these vary across repeats within the
     same process, prefill itself is nondeterministic (MoE atomic).

CORRECTNESS-ONLY probe. No speed measured.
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


def reset_runtime(model: Model) -> None:
    g_tensor_cache.drop_all()
    for name in list(vars(model)):
        if name.startswith("_glm_") or name.startswith("_b12x") or \
           name.startswith("_latent") or name.startswith("_decode_graph") or \
           name.startswith("_segment_graph") or name.startswith("_prefill_graph") or \
           name.startswith("_idx"):
            try:
                delattr(model, name)
            except AttributeError:
                pass


def zero_cache(cache: Cache) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    with torch.inference_mode():
        for layer in cache.layers.values():
            if layer.k is not None:
                layer.k.zero_()
            if layer.v is not None:
                layer.v.zero_()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--prefill_repeats", type=int, default=6,
                    help="Number of independent prefill->token0 repeats within the process.")
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    print("=" * 74)
    print("GLM-5.2 prefill-vs-decode determinism localization")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"prefill_repeats: {args.prefill_repeats}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    prompt_len = input_ids.shape[1]
    cache_tokens = max(cache_size_for(prompt_len, 16), args.max_chunk)
    cache_tokens = ((cache_tokens + PAGE - 1) // PAGE) * PAGE
    blocks = block_table(cache_tokens)
    print(f"prompt toks: {prompt_len}")
    print(f"cache toks : {cache_tokens}")

    target_cache = Cache(
        model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16,
        max_history=1, max_batch_size=1,
    )

    t0 = time.perf_counter()
    model.load(
        progressbar=True, autosplit_no_forward=True, max_chunk_size=args.max_chunk,
        reserve_per_device=reserve_per_device, segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")

    # ----- Part 1: decode determinism given a fixed prefill state -----
    print("\n--- Part 1: decode determinism (same prefill, two token1 decodes) ---")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if prompt_len > 1:
        model.prefill(input_ids[:, :-1], params=target_params(target_cache, 0, blocks))
    params = target_params(target_cache, prompt_len - 1, blocks)
    logits0 = model.forward(input_ids[:, -1:], params=params)
    token0 = greedy_token(logits0)
    print(f"token0 = {token0}")

    # Snapshot the cache layer contents (post-token0) so both branches start
    # from identical state. Use a CPU-side copy to be safe across TP segments.
    with torch.inference_mode():
        snapshot = []
        for layer in target_cache.layers.values():
            k = layer.k
            v = layer.v
            snapshot.append((
                k.detach().cpu().clone() if k is not None else None,
                v.detach().cpu().clone() if v is not None else None,
            ))

    @torch.inference_mode()
    def restore_snapshot():
        for layer, (k, v) in zip(target_cache.layers.values(), snapshot):
            if k is not None and layer.k is not None:
                layer.k.copy_(k.to(layer.k.device, non_blocking=True))
            if v is not None and layer.v is not None:
                layer.v.copy_(v.to(layer.v.device, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Branch A: decode token1
    restore_snapshot()
    params_a = target_params(target_cache, prompt_len, blocks)
    logits_a = model.forward(torch.tensor([[token0]], dtype=torch.long), params=params_a)
    la = logits_a[0, -1, :].detach().float().cpu()
    tok_a = greedy_token(logits_a)

    # Branch B: decode token1 again from the identical snapshot
    restore_snapshot()
    params_b = target_params(target_cache, prompt_len, blocks)
    logits_b = model.forward(torch.tensor([[token0]], dtype=torch.long), params=params_b)
    lb = logits_b[0, -1, :].detach().float().cpu()
    tok_b = greedy_token(logits_b)

    diff = (la - lb).abs()
    print(f"branch A token1 = {tok_a}")
    print(f"branch B token1 = {tok_b}")
    print(f"max |logitA - logitB| = {float(diff.max().item()):.8g}")
    print(f"mean |logitA - logitB| = {float(diff.mean().item()):.8g}")
    if tok_a == tok_b and float(diff.max().item()) < 1e-6:
        print("=> DECODE is DETERMININISTIC given a fixed prefill state.")
        print("=> Cross-process nondeterminism originates in PREFILL.")
    else:
        print("=> DECODE itself is nondeterministic (unexpected).")

    # ----- Part 2: prefill nondeterminism across repeats in-process -----
    print(f"\n--- Part 2: prefill nondeterminism ({args.prefill_repeats} repeats) ---")
    print("If token0 / logit[334] / logit[14364] vary across repeats, PREFILL is nondeterministic.")
    results = []
    for r in range(args.prefill_repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        reset_runtime(model)
        zero_cache(target_cache)
        if prompt_len > 1:
            model.prefill(input_ids[:, :-1], params=target_params(target_cache, 0, blocks))
        params = target_params(target_cache, prompt_len - 1, blocks)
        lg = model.forward(input_ids[:, -1:], params=params)
        t = greedy_token(lg)
        lcpu = lg[0, -1, :].detach().float().cpu()
        l334 = float(lcpu[334]) if 334 < lcpu.shape[0] else float("nan")
        l14364 = float(lcpu[14364]) if 14364 < lcpu.shape[0] else float("nan")
        print(f"[repeat {r}] token0={t} logit[334]={l334:.5f} logit[14364]={l14364:.5f} gap={l334 - l14364:+.5f}")
        results.append((t, l334, l14364))

    uniq_tok0 = sorted(set(t for t, _, _ in results))
    l334s = [x[1] for x in results]
    l14364s = [x[2] for x in results]
    print(f"\nunique token0 across prefill repeats: {uniq_tok0}")
    print(f"logit[334] range:   {min(l334s):.5f} .. {max(l334s):.5f}  (spread {max(l334s) - min(l334s):.5f})")
    print(f"logit[14364] range: {min(l14364s):.5f} .. {max(l14364s):.5f}  (spread {max(l14364s) - min(l14364s):.5f})")
    if len(uniq_tok0) > 1:
        print("=> PREFILL is NONDETERMININISTIC within a single process (MoE atomicAdd scatter).")
    else:
        print("=> token0 stable across in-process prefill repeats (cross-process drift may be load-time).")


if __name__ == "__main__":
    main()
