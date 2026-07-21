#!/usr/bin/env python
"""
Target-only GLM MTP verifier identity probe.

This intentionally does not load or run the MTP draft model. It checks whether
single-token target forwards using the verifier-style params reproduce ordinary
sequential target greedy decode for the same prompt and accepted token prefix.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.modules.mla import MLA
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
    "GLM_IDX_RECONSTRUCT",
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


def make_block_table(cache_tokens: int) -> torch.Tensor:
    pages = cache_tokens // PAGE
    return torch.arange(pages, dtype=torch.int32).view(1, pages)


def make_cache(model: Model, cache_tokens: int, allocate_now: bool = False) -> Cache:
    cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=1,
        max_batch_size=1,
    )
    if allocate_now:
        for layer in cache.layers.values():
            if layer.k is None:
                layer.alloc(layer.attention.device)
    return cache


def make_params(
    cache: Cache,
    block_table: torch.Tensor,
    cache_pos: int,
    target_verify: bool,
    explicit_position_ids: bool,
) -> dict:
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
    }
    if target_verify:
        params["glm_target_verify"] = True
        params["glm_target_verify_num_tokens"] = 1
    if explicit_position_ids:
        params["position_ids"] = torch.tensor([[cache_pos]], dtype=torch.int32)
    apply_minimax_m3_env_params(params)
    return params


@dataclass
class StepRecord:
    input_token: int
    cache_pos: int
    got: int
    top10: list[tuple[int, float]]
    margin_top1_top2: float
    logits: torch.Tensor


@dataclass
class PhaseResult:
    tokens: list[int]
    steps: list[StepRecord]


def logits_vec(logits: torch.Tensor) -> torch.Tensor:
    return logits[0, 0, :].detach().float().cpu()


def topk_pairs(vec: torch.Tensor, k: int = 10) -> list[tuple[int, float]]:
    vals, idxs = torch.topk(vec, k=min(k, vec.numel()), dim=-1)
    return [(int(idx), float(val)) for idx, val in zip(idxs.tolist(), vals.tolist())]


def top1_margin(top: list[tuple[int, float]]) -> float:
    if len(top) < 2:
        return math.nan
    return top[0][1] - top[1][1]


def candidate_logits(vec: torch.Tensor, candidates: list[int]) -> dict[int, float]:
    return {tok: float(vec[tok].item()) for tok in candidates}


def compare_logits(ref: torch.Tensor, cur: torch.Tensor, k: int = 10) -> dict[str, float | int]:
    diff = (cur - ref).abs()
    ref_top = set(torch.topk(ref, k=min(k, ref.numel())).indices.tolist())
    cur_top = set(torch.topk(cur, k=min(k, cur.numel())).indices.tolist())
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "rms_abs_diff": float(torch.sqrt(torch.mean(diff * diff)).item()),
        f"top{k}_overlap": len(ref_top & cur_top),
    }


def print_logit_compare(label: str, step: int, ref: StepRecord, cur: StepRecord) -> None:
    candidates = sorted({ref.got, cur.got, *(tok for tok, _ in ref.top10), *(tok for tok, _ in cur.top10)})
    metrics = compare_logits(ref.logits, cur.logits, 10)
    print(
        f"[{label}] logit_compare step={step:02d} "
        + " ".join(
            f"{key}={value:.8g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in metrics.items()
        ),
        flush=True,
    )
    print(
        f"[{label}] ref_argmax={ref.got} ref_margin={ref.margin_top1_top2:.8g} ref_top10={ref.top10}",
        flush=True,
    )
    print(
        f"[{label}] cur_argmax={cur.got} cur_margin={cur.margin_top1_top2:.8g} cur_top10={cur.top10}",
        flush=True,
    )
    print(f"[{label}] ref_candidate_logits={candidate_logits(ref.logits, candidates)}", flush=True)
    print(f"[{label}] cur_candidate_logits={candidate_logits(cur.logits, candidates)}", flush=True)


def topk_ids(vec: torch.Tensor, k: int = 5) -> list[int]:
    return [tok for tok, _ in topk_pairs(vec, k)]


def greedy_id(vec: torch.Tensor) -> int:
    return int(torch.argmax(vec).item())


def mla_side_summary(mlas: list[MLA]) -> dict:
    idx_lens = [int(getattr(m, "_glm_idx_kcache_len", 0)) for m in mlas]
    idx_cached_layers = [m.layer_idx for m in mlas if getattr(m, "_glm_idx_cached_topk", None) is not None]
    gather_cached_layers = [m.layer_idx for m in mlas if getattr(m, "_glm_gather_cached_latent", None) is not None]
    gather_topk_layers = [m.layer_idx for m in mlas if getattr(m, "_glm_gather_cached_topk", None) is not None]
    nonzero = [(m.layer_idx, n) for m, n in zip(mlas, idx_lens) if n]
    return {
        "idx_min": min(idx_lens) if idx_lens else 0,
        "idx_max": max(idx_lens) if idx_lens else 0,
        "idx_nonzero_first": nonzero[:8],
        "idx_cached_first": idx_cached_layers[:8],
        "gather_latent_first": gather_cached_layers[:8],
        "gather_topk_first": gather_topk_layers[:8],
        "idx_cached_count": len(idx_cached_layers),
        "gather_latent_count": len(gather_cached_layers),
        "gather_topk_count": len(gather_topk_layers),
    }


@torch.inference_mode()
def zero_cache(cache: Cache) -> None:
    for layer in cache.layers.values():
        if layer.k is not None:
            layer.k.zero_()
        if layer.v is not None:
            layer.v.zero_()


@torch.inference_mode()
def prefill_prefix(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
    explicit_position_ids: bool,
) -> int:
    prefix_len = input_ids.shape[1] - 1
    for start in range(0, prefix_len, max_chunk):
        end = min(start + max_chunk, prefix_len)
        ids = input_ids[:, start:end].contiguous()
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([start], dtype=torch.int32),
        }
        if explicit_position_ids:
            params["position_ids"] = torch.arange(start, end, dtype=torch.int32).view(1, end - start)
        apply_minimax_m3_env_params(params)
        model.prefill(ids, params)
    return prefix_len


@torch.inference_mode()
def forward_one(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    token_id: int,
    cache_pos: int,
    target_verify: bool,
    explicit_position_ids: bool,
) -> tuple[int, list[int], dict, torch.Tensor, list[tuple[int, float]], float]:
    params = make_params(cache, block_table, cache_pos, target_verify, explicit_position_ids)
    logits = model.forward(torch.tensor([[token_id]], dtype=torch.long), params)
    vec = logits_vec(logits)
    top10 = topk_pairs(vec, 10)
    return greedy_id(vec), topk_ids(vec), params, vec, top10, top1_margin(top10)


@torch.inference_mode()
def run_phase(
    label: str,
    model: Model,
    cache: Cache,
    input_ids: torch.Tensor,
    cache_tokens: int,
    max_chunk: int,
    max_new_tokens: int,
    target_verify: bool,
    explicit_position_ids: bool,
    expected: PhaseResult | None,
    stop_on_mismatch: bool,
    log_all_diffs: bool,
) -> PhaseResult:
    reset_glm_runtime_state(model)
    block_table = make_block_table(cache_tokens)
    mlas = [m for m in model if isinstance(m, MLA)]
    cache_pos0 = prefill_prefix(model, cache, block_table, input_ids, max_chunk, explicit_position_ids)
    input_token = int(input_ids[0, -1].item())
    out: list[int] = []
    steps: list[StepRecord] = []
    print(f"\n--- {label} ---", flush=True)
    print(
        f"[{label}] prefix_len={cache_pos0} prompt_last={input_token} "
        f"target_verify={target_verify} pages={block_table[0, :min(4, block_table.shape[1])].tolist()}",
        flush=True,
    )
    print(f"[{label}] side_after_prefill={mla_side_summary(mlas)}", flush=True)
    for step in range(max_new_tokens):
        cache_pos = cache_pos0 + step
        got, top, params, vec, top10, margin = forward_one(
            model,
            cache,
            block_table,
            input_token,
            cache_pos,
            target_verify,
            explicit_position_ids,
        )
        exp = None if expected is None else expected.tokens[step]
        ok = exp is None or got == exp
        record = StepRecord(input_token, cache_pos, got, top10, margin, vec)
        ref_record = None if expected is None else expected.steps[step]
        print(
            f"[{label}] step={step:02d} in={input_token} cache_pos={cache_pos} "
            f"cache_seqlens={params['cache_seqlens'].tolist()} "
            f"verify={params.get('glm_target_verify') is True} "
            f"verify_tokens={params.get('glm_target_verify_num_tokens')} "
            f"got={got} expected={exp} ok={ok} top={top} margin={margin:.8g} "
            f"topk={params.get('_glm_dsa_topk') is not None} "
            f"topk_reused={params.get('_glm_dsa_topk_reused')} "
            f"topk_pos={params.get('_glm_dsa_topk_pos')} "
            f"side={mla_side_summary(mlas)}",
            flush=True,
        )
        if ref_record is not None and (log_all_diffs or not ok):
            print_logit_compare(label, step, ref_record, record)
        if not ok and stop_on_mismatch:
            raise SystemExit(2)
        out.append(got)
        steps.append(record)
        input_token = got if expected is None else exp
    return PhaseResult(out, steps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_new_tokens", type=int, default=8)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--explicit_position_ids", action="store_true")
    ap.add_argument("--keep_going", action="store_true")
    ap.add_argument("--control_replay", action="store_true")
    ap.add_argument("--replay_without_target_verify", action="store_true")
    ap.add_argument("--one_cache_replay", action="store_true")
    ap.add_argument("--zero_cache_before_replay", action="store_true")
    ap.add_argument("--log_all_diffs", action="store_true")
    args = ap.parse_args()
    if args.one_cache_replay and args.control_replay:
        raise ValueError("--one_cache_replay cannot be combined with --control_replay")

    print("=" * 74)
    print("GLM target verifier identity probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"reserve    : {parse_reserve(args.reserve)}")
    print(f"placement  : {args.placement_yaml}")
    print(f"tensor_p   : {args.tensor_p}")
    print(f"max_new    : {args.max_new_tokens}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"env        : " + " ".join(f"{k}={os.environ[k]}" for k in ENV_KEYS_TO_LOG if k in os.environ))
    print(f"visible    : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"             cuda:{i} = {torch.cuda.get_device_name(i)}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    cache_tokens = max(round_page(input_ids.shape[1] + args.max_new_tokens + 2), round_page(args.max_chunk))
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")
    baseline_cache = make_cache(model, cache_tokens)
    verifier_cache = baseline_cache if args.one_cache_replay else make_cache(model, cache_tokens)
    control_cache = make_cache(model, cache_tokens) if args.control_replay else None
    cache_mode = "one shared target cache" if args.one_cache_replay else "separate target caches"
    print(f"cache alloc : pre-attached before target load ({cache_mode})")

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

    baseline = run_phase(
        "baseline_normal",
        model,
        baseline_cache,
        input_ids,
        cache_tokens,
        args.max_chunk,
        args.max_new_tokens,
        False,
        args.explicit_position_ids,
        None,
        False,
        args.log_all_diffs,
    )
    if args.zero_cache_before_replay:
        zero_cache(verifier_cache)
    control = None
    if args.control_replay:
        control = run_phase(
            "control_normal_replay",
            model,
            control_cache,
            input_ids,
            cache_tokens,
            args.max_chunk,
            args.max_new_tokens,
            False,
            args.explicit_position_ids,
            baseline,
            not args.keep_going,
            args.log_all_diffs,
        )
    verifier = run_phase(
        "verifier_single",
        model,
        verifier_cache,
        input_ids,
        cache_tokens,
        args.max_chunk,
        args.max_new_tokens,
        not args.replay_without_target_verify,
        args.explicit_position_ids,
        baseline,
        not args.keep_going,
        args.log_all_diffs,
    )
    ok = verifier.tokens == baseline.tokens
    control_ok = control is None or control.tokens == baseline.tokens
    print(f"\n[result] baseline={baseline.tokens}")
    if control is not None:
        print(f"[result] control={control.tokens}")
        print(f"[result] control_ok={control_ok}")
    print(f"[result] verifier={verifier.tokens}")
    print(f"[result] identity_ok={ok}")
    if not control_ok or not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
