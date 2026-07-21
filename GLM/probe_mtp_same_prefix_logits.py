#!/usr/bin/env python
"""
Dump same-prefix target logits for GLM MTP stability debugging.

This probe intentionally avoids generated-sequence comparison. Each branch case
uses a fixed accepted-prefix token list, then compares logits for the next token
at that exact prefix under either no-cache recompute or cached decode.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from GLM.probe_mtp_target_recompute_oracle import (
    ENV_KEYS_TO_LOG,
    FULL_QUANT,
    PROMPT,
    build_input_ids,
    make_block_table,
    make_cache,
    parse_reserve,
    prefill_prefix,
    reset_glm_runtime_state,
    round_page,
    zero_cache,
)


@dataclass(frozen=True)
class PrefixCase:
    name: str
    suffix: tuple[int, ...]
    candidates: tuple[int, ...]


PREFIX_CASES = (
    PrefixCase("initial", (), (334, 14364, 15680)),
    PrefixCase("after_334", (334,), (61789, 3851)),
    PrefixCase(
        "replay_323",
        (334, 3851, 66475, 10951, 22105, 3714, 3700, 323),
        (279, 13523),
    ),
    PrefixCase(
        "dense_late",
        (14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310),
        (11696, 90184),
    ),
)


def add_suffix(input_ids: torch.Tensor, suffix: tuple[int, ...]) -> torch.Tensor:
    if not suffix:
        return input_ids.clone()
    extra = torch.tensor([list(suffix)], dtype=torch.long)
    return torch.cat([input_ids, extra], dim=1).contiguous()


def topk_pairs(vec: torch.Tensor, k: int) -> list[tuple[int, float]]:
    vals, idxs = torch.topk(vec, k=min(k, vec.numel()))
    return [(int(idx), float(val)) for idx, val in zip(idxs.tolist(), vals.tolist())]


def candidate_map(vec: torch.Tensor, candidates: tuple[int, ...]) -> dict[int, float]:
    return {tok: float(vec[tok].item()) for tok in candidates}


def kl_div(ref: torch.Tensor, cur: torch.Tensor) -> float:
    ref_logp = F.log_softmax(ref, dim=-1)
    cur_logp = F.log_softmax(cur, dim=-1)
    return float(F.kl_div(cur_logp, ref_logp.exp(), reduction="sum").item())


def js_div(ref: torch.Tensor, cur: torch.Tensor) -> float:
    ref_logp = F.log_softmax(ref, dim=-1)
    cur_logp = F.log_softmax(cur, dim=-1)
    ref_p = ref_logp.exp()
    cur_p = cur_logp.exp()
    mix = 0.5 * (ref_p + cur_p)
    return float(
        0.5 * F.kl_div(mix.log(), ref_p, reduction="sum").item()
        + 0.5 * F.kl_div(mix.log(), cur_p, reduction="sum").item()
    )


def compare_to_ref(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float | int]:
    diff = (cur - ref).abs()
    ref_top20 = set(torch.topk(ref, k=20).indices.tolist())
    cur_top20 = set(torch.topk(cur, k=20).indices.tolist())
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "kl_vs_ref": kl_div(ref, cur),
        "js_vs_ref": js_div(ref, cur),
        "top20_overlap_vs_ref": len(ref_top20 & cur_top20),
    }


def print_logits(
    *,
    runtime_case: str,
    model_label: str,
    prefix_case: PrefixCase,
    run_idx: int,
    vec: torch.Tensor,
    ref: torch.Tensor | None,
) -> None:
    top20 = topk_pairs(vec, 20)
    margin = top20[0][1] - top20[1][1] if len(top20) >= 2 else math.nan
    print(
        f"case={runtime_case} model={model_label} prefix_name={prefix_case.name} "
        f"run={run_idx} argmax={top20[0][0]} margin_top1_top2={margin:.8g}",
        flush=True,
    )
    print(f"  top20={top20}", flush=True)
    print(f"  candidate_logits={candidate_map(vec, prefix_case.candidates)}", flush=True)
    if ref is not None:
        metrics = compare_to_ref(ref, vec)
        print(
            "  "
            + " ".join(
                f"{key}={value:.8g}" if isinstance(value, float) else f"{key}={value}"
                for key, value in metrics.items()
            ),
            flush=True,
        )


@torch.inference_mode()
def logits_recompute(model: Model, ids: torch.Tensor) -> torch.Tensor:
    reset_glm_runtime_state(model)
    params = {
        "attn_mode": "flash_attn_nc",
        "last_tokens_only": 1,
    }
    apply_minimax_m3_env_params(params)
    logits = model.forward(ids, params)
    return logits[0, -1, :].detach().float().cpu()


@torch.inference_mode()
def logits_cached(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    ids: torch.Tensor,
    max_chunk: int,
    zero_target_cache: bool,
) -> torch.Tensor:
    reset_glm_runtime_state(model)
    if zero_target_cache:
        zero_cache(cache)
    cache_pos = prefill_prefix(model, cache, block_table, ids, max_chunk)
    token = int(ids[0, -1].item())
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
        "last_tokens_only": 1,
    }
    apply_minimax_m3_env_params(params)
    logits = model.forward(torch.tensor([[token]], dtype=torch.long), params)
    return logits[0, -1, :].detach().float().cpu()


def selected_cases(raw: str) -> list[PrefixCase]:
    if raw == "all":
        return list(PREFIX_CASES)
    wanted = {x.strip() for x in raw.split(",") if x.strip()}
    out = [case for case in PREFIX_CASES if case.name in wanted]
    missing = wanted - {case.name for case in out}
    if missing:
        raise ValueError(f"unknown prefix case(s): {sorted(missing)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--model_label", default="2.25bpw")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--mode", choices=("recompute", "cached"), default="recompute")
    ap.add_argument("--runtime_case", default=None)
    ap.add_argument("--prefix_cases", default="all")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup_repeats", type=int, default=0)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--zero_target_cache", action="store_true")
    args = ap.parse_args()

    runtime_case = args.runtime_case or args.mode
    cases = selected_cases(args.prefix_cases)

    print("=" * 74)
    print("GLM MTP same-prefix logit probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"label      : {args.model_label}")
    print(f"mode       : {args.mode}")
    print(f"case       : {runtime_case}")
    print(f"prefixes   : {[case.name for case in cases]}")
    print(f"warmups    : {args.warmup_repeats}")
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
    ids_by_case = {case.name: add_suffix(input_ids, case.suffix) for case in cases}
    max_len = max(ids.shape[1] for ids in ids_by_case.values())
    cache_tokens = max(round_page(max_len + 2), round_page(args.max_chunk))
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")

    caches: list[Cache] = []
    block_table = None
    if args.mode == "cached":
        total_cached_runs = args.warmup_repeats + args.repeats
        caches = [make_cache(model, cache_tokens) for _ in range(total_cached_runs * len(cases))]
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

    refs: dict[str, torch.Tensor] = {}
    cache_idx = 0
    total_runs = args.warmup_repeats + args.repeats
    for run_idx in range(total_runs):
        is_warmup = run_idx < args.warmup_repeats
        measured_idx = run_idx - args.warmup_repeats
        if is_warmup:
            print(f"[warmup] {run_idx}", flush=True)
        else:
            print(f"[run] {measured_idx}", flush=True)
        for case in cases:
            ids = ids_by_case[case.name]
            if args.mode == "recompute":
                vec = logits_recompute(model, ids)
            else:
                assert block_table is not None
                vec = logits_cached(
                    model,
                    caches[cache_idx],
                    block_table,
                    ids,
                    args.max_chunk,
                    args.zero_target_cache,
                )
                cache_idx += 1
            if is_warmup:
                print_logits(
                    runtime_case=runtime_case,
                    model_label=args.model_label,
                    prefix_case=case,
                    run_idx=-1 - run_idx,
                    vec=vec,
                    ref=None,
                )
            else:
                ref = refs.get(case.name)
                print_logits(
                    runtime_case=runtime_case,
                    model_label=args.model_label,
                    prefix_case=case,
                    run_idx=measured_idx,
                    vec=vec,
                    ref=ref,
                )
                if ref is None:
                    refs[case.name] = vec


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
