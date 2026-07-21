#!/usr/bin/env python
"""Measure LS1 versus TP2 target-verifier scaling on the GLM medium26 fixture.

The clean timing pass has all decode/segment graphs disabled and no profiling
events enabled. A separate one-call profile pass follows each width so TP
collective and per-rank module instrumentation cannot contaminate C(S).

Run LS first with --save-reference, then TP2 with --reference pointing at the
saved file. The reference contains the exact input hash and the final measured
logit rows for S=1/3/4, allowing the TP run to enforce the correctness contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path


PRODUCTION_ENV = {
    "GLM_MLA_MODE": "latent",
    "GLM_MLA_B12X_LATENT": "1",
    "GLM_MLA_B12X_EXTEND": "1",
    "GLM_DSA_SPARSE": "1",
    "GLM_MLA_ABSORBED": "0",
    "GLM_B12X_DECODE_GRAPH": "0",
    "GLM_IDX_DECODE_GRAPH": "0",
    "GLM_IDX_SCORE_KERNEL": "1",
    "GLM_IDX_SCORE_GRAPH": "0",
    "GLM_IDX_TOPK_KERNEL": "1",
    "GLM_DECODE_SEGMENT_GRAPH": "0",
    "GLM_DSA_GATHER": "1",
    "GLM_DSA_GATHER_MIN_CTX": "32768",
    "GLM_MLA_DECODE_EINSUM_FP16": "1",
    "GLM_DSA_PREFILL_GATHER": "1",
    "GLM_IDX_PREFILL_QUERY_TILE": "512",
    "GLM_IDX_PREFILL_KEY_TILE": "8192",
    "GLM_MLA_LATENT_QSUB": "16",
    "GLM_MTP_TV_EXTEND": "1",
    "GLM_MTP_VERIFY_MOE_BATCH": "0",
    "GLM_PREFILL_PIPELINE": "0",
    "GLM_PREFILL_PIPELINE_GRAPH": "0",
    "GLM_MLA_SINGLE_SEQ_CONTIG_CACHE": "0",
    "EXL3_GEMV_BSZ1": "1",
    "EXL3_INT8_GEMV": "1",
    "EXL_TP_PROFILE": "1",
    "EXL_TP_MODULE_PROFILE": "1",
    "EXL_TP_MODULE_PROFILE_ALL_SEQLENS": "1",
}
for key, value in PRODUCTION_ENV.items():
    os.environ.setdefault(key, value)

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.modules.block_sparse_mlp import (
    BlockSparseMLP,
    bsm_phase_reset,
    bsm_phase_summary,
)
from exllamav3.model.model_tp_fn import (
    mp_module_profile_reset,
    mp_module_profile_summary,
    mp_tp_backend_profile_reset,
    mp_tp_backend_profile_summary,
)
from exllamav3.modules.mla import MLA


MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1-medium26"
PLACEMENTS = {
    "ls": "GLM/glm5_2_placement_medium26_ls1.yaml",
    "ep": "GLM/glm5_2_placement_medium26_ep_island.yaml",
    "tp_nccl": "GLM/glm5_2_placement_medium26_tp2.yaml",
    "tp_native": "GLM/glm5_2_placement_medium26_tp2_native.yaml",
    "tp_b12x_oneshot": "GLM/glm5_2_placement_medium26_tp2_b12x_oneshot.yaml",
}
PAGE = 256
PROFILE_CATEGORIES = ("attn_norm", "attn_total", "mlp_norm", "mlp")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def summarize_latencies(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def round_page(tokens: int) -> int:
    return ((tokens + PAGE - 1) // PAGE) * PAGE


def parse_reserve(raw: str) -> list[float] | float:
    if "," in raw:
        return [float(value) for value in raw.split(",")]
    return float(raw)


def sync_all() -> None:
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def require_finite(model, logits: torch.Tensor, label: str) -> None:
    finite = torch.isfinite(logits)
    if bool(finite.all()):
        return
    nan_count = int(torch.isnan(logits).sum())
    posinf_count = int(torch.isposinf(logits).sum())
    neginf_count = int(torch.isneginf(logits).sum())
    finite_values = logits[finite]
    finite_absmax = float(finite_values.float().abs().max()) if finite_values.numel() else float("nan")
    print(
        f"[finite] FAIL {label}: nan={nan_count} +inf={posinf_count} "
        f"-inf={neginf_count} finite_absmax={finite_absmax}",
        flush=True,
    )
    model.unload()
    raise RuntimeError(f"non-finite logits at {label}")


def maybe_enable_tp_trace(params: dict, position: int, trace_from: int | None) -> dict:
    if trace_from is not None and position >= trace_from:
        params["debug_tp_trace"] = True
        params["debug_tp_trace_position"] = position
    return params


def git_state() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        return {"commit": commit, "dirty": bool(dirty), "dirty_paths": len(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": True, "dirty_paths": -1}


def load_wikitext_ids(tokenizer: Tokenizer, need_len: int) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    corpus = "\n\n".join(text for text in dataset["text"] if text.strip())
    ids = tokenizer.encode(corpus, encode_special_tokens=True)[0]
    if ids.numel() < need_len:
        raise RuntimeError(f"WikiText token stream has {ids.numel()} tokens, need {need_len}")
    return ids[:need_len].unsqueeze(0).contiguous()


def input_hash(ids: torch.Tensor) -> str:
    return hashlib.sha256(ids.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def make_params(
    cache: Cache,
    position: int,
    blocks: torch.Tensor,
    width: int,
    profile_callback=None,
    target_verify: bool = True,
) -> dict:
    params = {
        "attn_mode": "flash_attn",
        "block_table": blocks,
        "cache": cache,
        "cache_seqlens": torch.tensor([position], dtype=torch.int32),
    }
    if target_verify and width > 1:
        params["glm_forward_mode"] = "target_verify"
        params["glm_verify_num_tokens"] = width
    if profile_callback is not None:
        params["minimax_m3_decode_profile"] = True
        params["_tp_module_profile_record_elapsed"] = profile_callback
    apply_minimax_m3_env_params(params)
    return params


def prefill_context(
    model,
    ids: torch.Tensor,
    cache: Cache,
    blocks: torch.Tensor,
    context: int,
    max_chunk: int,
    pipeline: bool,
) -> None:
    chunks = []
    params_list = []
    for start in range(0, context, max_chunk):
        end = min(start + max_chunk, context)
        chunk = ids[:, start:end]
        params = make_params(
            cache,
            start,
            blocks,
            end - start,
            target_verify = False,
        )
        if pipeline:
            chunks.append(chunk)
            params_list.append(params)
        else:
            model.prefill(chunk, params = params)
    if pipeline:
        model.prefill_pipeline(chunks, params_list)


def tp_contexts(model) -> list:
    get_contexts = getattr(model, "_segment_tp_contexts", None)
    if get_contexts is not None:
        return get_contexts() or []
    return [None] if getattr(model, "loaded_tp", False) else []


def dispatch_tp(model, fn) -> list[dict]:
    rows = []
    for context in tp_contexts(model):
        if context is not None:
            model._install_tp_context(context)
        rows.extend(model.tp_worker_dispatch_wait_multi(model.active_devices, fn, ()))
    return rows


def reset_tp_profiles(model) -> None:
    if not tp_contexts(model):
        return
    dispatch_tp(model, mp_module_profile_reset)
    dispatch_tp(model, mp_tp_backend_profile_reset)


def compact_module_profile(rows: list[dict], calls: int = 1) -> list[dict]:
    compact = []
    for row in rows:
        categories = {}
        for item in row.get("by_category", []):
            if item["category"] in PROFILE_CATEGORIES:
                categories[item["category"]] = {
                    "calls": item["count"],
                    "ms_per_window": item["ms"] / max(1, calls),
                    "classes": {},
                }
        for item in row.get("by_class", []):
            category = item["category"]
            if category in categories:
                categories[category]["classes"][item["cls"]] = {
                    "calls": item["count"],
                    "ms_per_window": item["ms"] / max(1, calls),
                }
        compact.append({
            "device": row.get("device"),
            "rank": row.get("rank"),
            "categories": categories,
            "module_forward_ms_per_window": row.get("total_module_forward_ms", 0.0) / max(1, calls),
        })
    return compact


def compact_backend_profile(rows: list[dict], calls: int = 1) -> list[dict]:
    compact = []
    for row in rows:
        compact.append({
            "device": row.get("device"),
            "rank": row.get("rank"),
            "all_reduce_count": row.get("ar_count", 0),
            "all_reduce_bytes": row.get("ar_bytes", 0),
            "all_reduce_ms_per_window": row.get("ar_ms", 0.0) / max(1, calls),
            "barrier_count": row.get("bar_count", 0),
            "barrier_ms_per_window": row.get("bar_ms", 0.0) / max(1, calls),
            "by_tag": row.get("ar_by_tag", []),
            "by_shape": row.get("ar_by_shape", []),
        })
    return compact


def print_profiles(module_rows: list[dict], backend_rows: list[dict]) -> None:
    if module_rows:
        print("  [profile] per-rank components (instrumented pass):")
        for row in module_rows:
            parts = []
            for category, item in row["categories"].items():
                classes = ",".join(
                    f"{name}:{values['ms_per_window']:.3f}ms"
                    for name, values in item["classes"].items()
                )
                parts.append(f"{category}={item['ms_per_window']:.3f}ms[{classes}]")
            print(
                f"    cuda:{row['device']} rank:{row['rank']} "
                f"module_total={row['module_forward_ms_per_window']:.3f}ms " + " ".join(parts)
            )
    if backend_rows:
        print("  [profile] backend collectives (instrumented pass):")
        for row in backend_rows:
            print(
                f"    cuda:{row['device']} rank:{row['rank']} "
                f"all_reduce={row['all_reduce_count']} bytes={row['all_reduce_bytes']} "
                f"ar_ms={row['all_reduce_ms_per_window']:.3f} "
                f"barriers={row['barrier_count']} bar_ms={row['barrier_ms_per_window']:.3f}"
            )
            for item in row["by_tag"]:
                print(
                    f"      tag={item['tag']:<16} calls={item['count']:<4} "
                    f"ms={item['ms']:.3f} bytes={item['bytes']}"
                )


def run_clean_width(
    model,
    ids: torch.Tensor,
    cache: Cache,
    blocks: torch.Tensor,
    position: int,
    width: int,
    n_warm: int,
    n_meas: int,
    check_each: bool = False,
    trace_from: int | None = None,
    nsys_capture: bool = False,
) -> tuple[dict, int, torch.Tensor]:
    last_logits = None
    for _ in range(n_warm):
        feed = ids[:, position:position + width]
        params = maybe_enable_tp_trace(
            make_params(cache, position, blocks, width), position, trace_from
        )
        last_logits = model.forward(feed, params=params)
        if check_each:
            require_finite(model, last_logits, f"S={width} warm position={position}")
        position += width
    sync_all()

    event_pairs = []
    dispatch_ms = []
    if nsys_capture:
        sync_all()
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"ep_island_s{width}_batch")
    synchronized_start = time.perf_counter()
    try:
        for _ in range(n_meas):
            feed = ids[:, position:position + width]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            host_start = time.perf_counter()
            params = maybe_enable_tp_trace(
                make_params(cache, position, blocks, width), position, trace_from
            )
            last_logits = model.forward(feed, params=params)
            if check_each:
                require_finite(model, last_logits, f"S={width} measured position={position}")
            dispatch_ms.append((time.perf_counter() - host_start) * 1000.0)
            end.record()
            event_pairs.append((start, end))
            position += width
        sync_all()
    finally:
        if nsys_capture:
            torch.cuda.nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
    synchronized_wall_ms = (time.perf_counter() - synchronized_start) * 1000.0

    event_ms = [start.elapsed_time(end) for start, end in event_pairs]
    logits_cpu = last_logits.detach().float().cpu()
    require_finite(model, logits_cpu, f"S={width} final")
    result = {
        "width": width,
        "position_end_clean": position,
        "event": summarize_latencies(event_ms),
        "dispatch": summarize_latencies(dispatch_ms),
        "synchronized_wall_ms": synchronized_wall_ms,
        "synchronized_mean_ms": synchronized_wall_ms / n_meas,
        "finite": True,
    }
    return result, position, logits_cpu


def run_grouped_moe_ab(
    model,
    ids: torch.Tensor,
    cache: Cache,
    blocks: torch.Tensor,
    position: int,
    width: int,
    n_warm: int,
    n_meas: int,
) -> tuple[dict, int]:
    moe_modules = [module for module in model if isinstance(module, BlockSparseMLP)]
    if not moe_modules:
        raise RuntimeError("--grouped-moe-ab-width found no BlockSparseMLP layers")

    saved_thresholds = [(module, module.f_threshold) for module in moe_modules]
    saved_batch_env = os.environ.get("GLM_MTP_VERIFY_MOE_BATCH")
    try:
        os.environ["GLM_MTP_VERIFY_MOE_BATCH"] = "0"
        for module, _ in saved_thresholds:
            module.f_threshold = 4
        atomic_result, atomic_end, atomic_logits = run_clean_width(
            model, ids, cache, blocks, position, width, n_warm, n_meas
        )

        os.environ["GLM_MTP_VERIFY_MOE_BATCH"] = "1"
        for module, _ in saved_thresholds:
            module.f_threshold = width + 1
        grouped_result, grouped_end, grouped_logits = run_clean_width(
            model, ids, cache, blocks, position, width, n_warm, n_meas
        )
        grouped_repeat, repeat_end, repeat_logits = run_clean_width(
            model, ids, cache, blocks, position, width, n_warm, n_meas
        )
    finally:
        for module, threshold in saved_thresholds:
            module.f_threshold = threshold
        if saved_batch_env is None:
            os.environ.pop("GLM_MTP_VERIFY_MOE_BATCH", None)
        else:
            os.environ["GLM_MTP_VERIFY_MOE_BATCH"] = saved_batch_env

    if atomic_end != grouped_end or repeat_end != grouped_end:
        raise RuntimeError("Atomic/grouped MoE A/B advanced to different positions")
    atomic_ms = atomic_result["synchronized_mean_ms"]
    grouped_ms = grouped_result["synchronized_mean_ms"]
    repeatability = logit_metrics(repeat_logits, grouped_logits)
    passed = repeatability["max_abs"] == 0.0
    repeatability["pass"] = passed
    return {
        "width": width,
        "layers": len(moe_modules),
        "atomic": atomic_result,
        "grouped": grouped_result,
        "grouped_repeat": grouped_repeat,
        "speedup": atomic_ms / grouped_ms,
        "latency_delta_pct": (grouped_ms / atomic_ms - 1.0) * 100.0,
        "path_metrics": logit_metrics(grouped_logits, atomic_logits),
        "repeatability": repeatability,
        "pass": passed,
    }, grouped_end


def advance_skipped_width(
    model,
    ids: torch.Tensor,
    cache: Cache,
    blocks: torch.Tensor,
    position: int,
    width: int,
    calls: int,
) -> tuple[int, torch.Tensor]:
    """Advance cache/input state exactly like an omitted measured width."""
    last_logits = None
    for _ in range(calls):
        feed = ids[:, position:position + width]
        last_logits = model.forward(
            feed,
            params=make_params(cache, position, blocks, width),
        )
        position += width
    sync_all()
    require_finite(model, last_logits, f"S={width} skipped-width advance")
    return position, last_logits[:, -1, :].argmax(dim=-1).cpu()


def run_profile_width(model, ids, cache, blocks, position: int, width: int, mode: str):
    local_records = []

    def record(category, key, cls, elapsed_ms, layer_idx, shape):
        local_records.append({
            "category": category,
            "key": key,
            "class": cls,
            "elapsed_ms": float(elapsed_ms),
            "layer": layer_idx,
            "shape": tuple(shape),
        })

    reset_tp_profiles(model)
    if mode != "tp" and os.environ.get("EXL_BSM_PHASE_PROFILE") == "1":
        bsm_phase_reset()
    feed = ids[:, position:position + width]
    callback = record if mode != "tp" else None
    logits = model.forward(
        feed,
        params=make_params(cache, position, blocks, width, profile_callback=callback),
    )
    sync_all()
    require_finite(model, logits, f"S={width} profile")

    if mode == "tp":
        module_rows = compact_module_profile(dispatch_tp(model, mp_module_profile_summary))
        backend_rows = compact_backend_profile(dispatch_tp(model, mp_tp_backend_profile_summary))
    else:
        totals = defaultdict(float)
        counts = defaultdict(int)
        by_class = defaultdict(float)
        class_counts = defaultdict(int)
        for item in local_records:
            totals[item["category"]] += item["elapsed_ms"]
            counts[item["category"]] += 1
            by_class[(item["category"], item["class"])] += item["elapsed_ms"]
            class_counts[(item["category"], item["class"])] += 1
        module_rows = [{
            "device": 0,
            "rank": 0,
            "module_forward_ms_per_window": sum(
                totals[name] for name in PROFILE_CATEGORIES if name in totals
            ),
            "categories": {
                name: {
                    "calls": counts[name],
                    "ms_per_window": totals[name],
                    "classes": {
                        cls: {
                            "calls": class_counts[(name, cls)],
                            "ms_per_window": elapsed,
                        }
                        for (category, cls), elapsed in by_class.items()
                        if category == name
                    },
                }
                for name in PROFILE_CATEGORIES if name in totals
            },
        }]
        backend_rows = []
    bsm_phases = (
        bsm_phase_summary()
        if mode != "tp" and os.environ.get("EXL_BSM_PHASE_PROFILE") == "1"
        else {}
    )
    return (
        module_rows,
        backend_rows,
        bsm_phases,
        position + width,
        logits[:, -1, :].argmax(dim=-1).cpu(),
    )


def print_local_bsm_profile(phases: dict) -> None:
    if not phases:
        return
    print("  [profile] local BlockSparseMLP host phases (one instrumented window):")
    for device, device_phases in sorted(phases.items()):
        for name, stats in sorted(device_phases.items()):
            if name in ("expert_freq", "local_hits"):
                continue
            print(
                f"    cuda:{device} {name:<28} calls={stats['count']:<4} "
                f"sum={stats['sum_ms']:.3f}ms avg={stats['avg_ms']:.4f}ms "
                f"max={stats['max_ms']:.4f}ms"
            )


def logit_metrics(actual: torch.Tensor, reference: torch.Tensor, topk: int = 32) -> dict:
    if actual.shape != reference.shape:
        raise ValueError(f"logit shape mismatch: actual {actual.shape}, reference {reference.shape}")
    actual = actual.float()
    reference = reference.float()
    delta = actual - reference
    actual_flat = actual.reshape(-1, actual.shape[-1])
    reference_flat = reference.reshape(-1, reference.shape[-1])
    actual_top = actual_flat.topk(topk, dim=-1).indices
    reference_top = reference_flat.topk(topk, dim=-1).indices
    overlaps = []
    for row_a, row_b in zip(actual_top, reference_top):
        overlaps.append(len(set(row_a.tolist()) & set(row_b.tolist())) / topk)
    cosine = torch.nn.functional.cosine_similarity(actual_flat, reference_flat, dim=-1)
    argmax_match = actual_flat.argmax(dim=-1) == reference_flat.argmax(dim=-1)
    return {
        "max_abs": float(delta.abs().max()),
        "mean_abs": float(delta.abs().mean()),
        "rmse": float(delta.square().mean().sqrt()),
        "cosine_min": float(cosine.min()),
        "cosine_mean": float(cosine.mean()),
        "topk": topk,
        "topk_overlap_min": min(overlaps),
        "topk_overlap_mean": statistics.fmean(overlaps),
        "argmax_matches": int(argmax_match.sum()),
        "rows": int(argmax_match.numel()),
    }


def generation_sanity(model, tokenizer, cache, blocks, position: int, seed: torch.Tensor, tokens: int):
    current = seed.view(1, 1).cpu()
    generated = []
    for _ in range(tokens):
        logits = model.forward(current, params=make_params(cache, position, blocks, 1))
        require_finite(model, logits, f"generation position={position}")
        current = logits[:, -1, :].argmax(dim=-1).view(1, 1).cpu()
        generated.append(int(current.item()))
        position += 1
    max_run = current_run = 0
    previous = None
    for token in generated:
        current_run = current_run + 1 if token == previous else 1
        max_run = max(max_run, current_run)
        previous = token
    text = tokenizer.decode(torch.tensor(generated, dtype=torch.long)).replace("\n", "\\n")
    return {
        "tokens": generated,
        "unique": len(set(generated)),
        "max_run": max_run,
        "text": text,
        "finite": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ls", "ep", "tp"), required=True)
    parser.add_argument(
        "--tp-backend",
        choices=("nccl", "native", "b12x_oneshot"),
        default="nccl",
    )
    parser.add_argument("-m", "--model", default=MODEL)
    parser.add_argument("--placement", default=None)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--widths", default="1,3,4")
    parser.add_argument("--warm", type=int, default=8)
    parser.add_argument("--meas", type=int, default=64)
    parser.add_argument("--max_chunk", type=int, default=2048)
    parser.add_argument("--reserve", default="4,4")
    parser.add_argument("--gen_tokens", type=int, default=24)
    parser.add_argument(
        "--prefill-pipeline",
        action="store_true",
        help="Use segmented wavefront prefill for the TTFT measurement.",
    )
    parser.add_argument("--save-reference", default=None)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--result-json", default=None)
    parser.add_argument(
        "--matched-s4-control",
        action="store_true",
        help="Time one S4 arm immediately after prefill.",
    )
    parser.add_argument(
        "--grouped-moe-ab-width",
        type=int,
        default=None,
        help="Replay this verifier width with atomic cutoff and grouped MoE in one loaded model.",
    )
    parser.add_argument(
        "--nsys-capture-width",
        type=int,
        default=None,
        help="Bracket the measured batch for this width with cudaProfilerStart/Stop and one NVTX range.",
    )
    parser.add_argument("--min-topk-overlap", type=float, default=0.50)
    parser.add_argument("--min-cosine", type=float, default=0.95)
    parser.add_argument("--max-mean-abs", type=float, default=2.0)
    parser.add_argument(
        "--diagnostic-check-each",
        action="store_true",
        help="Synchronously check every warm/measured output; invalidates timing and localizes non-finite onset.",
    )
    parser.add_argument(
        "--diagnostic-trace-from",
        type=int,
        default=None,
        help="Print output-rank TP module statistics at and after this cache position; invalidates timing.",
    )
    args = parser.parse_args()

    if args.grouped_moe_ab_width is not None and args.matched_s4_control:
        raise ValueError("--grouped-moe-ab-width cannot be combined with another matched A/B")

    widths = [int(value) for value in args.widths.split(",") if value.strip()]
    if widths not in ([1, 3], [1, 4], [1, 8], [1, 3, 4]):
        raise ValueError("--widths must be 1,3, 1,4, 1,8, or 1,3,4")
    if args.nsys_capture_width is not None and args.nsys_capture_width not in widths:
        raise ValueError("--nsys-capture-width must be one of the measured widths")
    if args.grouped_moe_ab_width is not None and args.grouped_moe_ab_width not in widths:
        raise ValueError("--grouped-moe-ab-width must be one of the measured widths")
    placement_key = args.mode if args.mode in ("ls", "ep") else f"tp_{args.tp_backend}"
    placement = args.placement or PLACEMENTS[placement_key]
    backend = "none" if args.mode in ("ls", "ep") else args.tp_backend
    # Keep the input fixture/cache allocation identical to the immutable full
    # curve when fast-iterating on S=1 plus one canonical verifier width.
    bench_widths = (1, 3, 4, 8) if 8 in widths else (1, 3, 4)
    total_advance = 1 + sum(
        (args.warm + args.meas + 1) * width for width in bench_widths
    )
    if args.matched_s4_control:
        total_advance += (args.warm + args.meas) * 4
    if args.grouped_moe_ab_width is not None:
        total_advance += (args.warm + args.meas) * args.grouped_moe_ab_width
    total_advance += args.gen_tokens + 8
    cache_size = round_page(args.ctx + total_advance)
    need_ids = args.ctx + total_advance + 8
    state = git_state()

    print("=" * 88)
    print(f"mode/model       : {args.mode} / {args.model}")
    print(f"git               : {state}")
    print(f"placement/backend : {placement} / {backend}")
    print(
        f"ctx/cache/chunk   : {args.ctx}/{cache_size}/{args.max_chunk}; "
        f"widths={widths} warm/meas={args.warm}/{args.meas}"
    )
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    for device in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(device)
        print(
            f"  logical cuda:{device}: {props.name}; capability={props.major}.{props.minor}; "
            f"total={props.total_memory / 1024**3:.2f} GiB"
        )
    print("env:")
    for key in PRODUCTION_ENV:
        print(f"  {key}={os.environ.get(key)}")
    print("=" * 88, flush=True)
    if args.diagnostic_check_each:
        print("[diagnostic] per-call finite checks enabled; all timing is invalid", flush=True)
    if args.diagnostic_trace_from is not None:
        print(
            f"[diagnostic] TP module trace from position {args.diagnostic_trace_from}; "
            "all timing is invalid",
            flush=True,
        )

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    load_start = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=placement,
        tensor_p=True,
        max_chunk_size=args.max_chunk,
    )
    print(f"[load] {time.perf_counter() - load_start:.1f}s active_devices={model.active_devices}")
    for device in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        print(
            f"[vram] cuda:{device} free={free / 1024**3:.3f}GiB "
            f"allocated={allocated / 1024**3:.3f}GiB "
            f"reserved={reserved / 1024**3:.3f}GiB total={total / 1024**3:.3f}GiB"
        )

    tokenizer = Tokenizer.from_config(config)
    ids = load_wikitext_ids(tokenizer, need_ids)
    ids_hash = input_hash(ids)
    print(f"[input] shape={tuple(ids.shape)} sha256={ids_hash}")

    mlas = [module for module in model if isinstance(module, MLA)]
    print(
        f"[mla] layers={len(mlas)} b12x_latent={sum(m._b12x_latent_wanted for m in mlas)} "
        f"b12x_extend={sum(m._b12x_extend_wanted for m in mlas)}"
    )
    blocks = torch.arange(cache_size // PAGE, dtype=torch.int32).view(1, -1)

    prefill_start = time.perf_counter()
    prefill_context(
        model,
        ids,
        cache,
        blocks,
        args.ctx,
        args.max_chunk,
        args.prefill_pipeline,
    )
    position = args.ctx
    sync_all()
    prefill_only = time.perf_counter() - prefill_start

    first_start = time.perf_counter()
    first_logits = model.forward(ids[:, position:position + 1], params=make_params(cache, position, blocks, 1))
    sync_all()
    first_token_s = time.perf_counter() - first_start
    position += 1
    require_finite(model, first_logits, "first token after prefill")
    ttft = prefill_only + first_token_s
    print(
        f"[prefill] tokens={args.ctx} prefill_only={prefill_only:.3f}s "
        f"first_decode={first_token_s * 1000:.2f}ms TTFT={ttft * 1000:.1f}ms "
        f"prefill_tok/s={args.ctx / ttft:.2f}"
    )

    output_logits = {}
    results = {}
    generation_seed = None
    matched_s4_control = None
    matched_s4_repeatability = None
    grouped_moe_ab = None
    if args.grouped_moe_ab_width is not None:
        grouped_moe_ab, position = run_grouped_moe_ab(
            model,
            ids,
            cache,
            blocks,
            position,
            args.grouped_moe_ab_width,
            args.warm,
            args.meas,
        )
        atomic_ms = grouped_moe_ab["atomic"]["synchronized_mean_ms"]
        grouped_ms = grouped_moe_ab["grouped"]["synchronized_mean_ms"]
        print(
            f"[grouped MoE A/B S={args.grouped_moe_ab_width}] "
            f"layers={grouped_moe_ab['layers']} atomic={atomic_ms:.3f}ms "
            f"grouped={grouped_ms:.3f}ms "
            f"delta={grouped_moe_ab['latency_delta_pct']:+.2f}% "
            f"speedup={grouped_moe_ab['speedup']:.3f}x"
        )
        print(
            f"[grouped MoE repeat] "
            f"{json.dumps(grouped_moe_ab['repeatability'], sort_keys=True)}"
        )
    if args.matched_s4_control:
        matched_start = position
        matched_s4_control, position, matched_logits = run_clean_width(
            model,
            ids,
            cache,
            blocks,
            position,
            4,
            args.warm,
            args.meas,
        )
        matched_repeat, repeat_end, repeat_logits = run_clean_width(
            model,
            ids,
            cache,
            blocks,
            matched_start,
            4,
            args.warm,
            args.meas,
        )
        if repeat_end != position:
            raise RuntimeError("Repeated matched S4 control advanced to a different position")
        matched_s4_repeatability = {
            "latency": matched_repeat,
            "metrics": logit_metrics(repeat_logits, matched_logits),
        }
        print(
            f"[matched S4 control] "
            f"mean={matched_s4_control['synchronized_mean_ms']:.3f}ms "
            f"position_end={position}"
        )
        print(
            f"[matched S4 repeat] "
            f"{json.dumps(matched_s4_repeatability['metrics'], sort_keys=True)}"
        )
    for width in bench_widths:
        if width not in widths:
            position, generation_seed = advance_skipped_width(
                model,
                ids,
                cache,
                blocks,
                position,
                width,
                args.warm + args.meas + 1,
            )
            print(f"[advance S={width}] position={position} (timing omitted)")
            continue
        clean, position, logits = run_clean_width(
            model,
            ids,
            cache,
            blocks,
            position,
            width,
            args.warm,
            args.meas,
            check_each=args.diagnostic_check_each,
            trace_from=args.diagnostic_trace_from,
            nsys_capture=args.nsys_capture_width == width,
        )
        module_rows, backend_rows, bsm_phases, position, generation_seed = run_profile_width(
            model, ids, cache, blocks, position, width, args.mode
        )
        clean["module_profile"] = module_rows
        clean["backend_profile"] = backend_rows
        clean["bsm_phase_profile"] = bsm_phases
        output_logits[str(width)] = logits.half()
        results[str(width)] = clean
        event = clean["event"]
        dispatch = clean["dispatch"]
        label = "decode" if width == 1 else "target-window"
        print(
            f"[{label} S={width}] event mean/p50/p95={event['mean_ms']:.3f}/"
            f"{event['p50_ms']:.3f}/{event['p95_ms']:.3f} ms; "
            f"synchronized host mean={clean['synchronized_mean_ms']:.3f} ms; "
            f"dispatch p50/p95={dispatch['p50_ms']:.3f}/{dispatch['p95_ms']:.3f} ms"
        )
        if width == 1:
            print(f"  decode_tok/s={1000.0 / clean['synchronized_mean_ms']:.2f}")
        print_profiles(module_rows, backend_rows)
        print_local_bsm_profile(bsm_phases)

    comparisons = {}
    correctness_pass = grouped_moe_ab is None or grouped_moe_ab["pass"]
    if args.reference:
        reference = torch.load(args.reference, map_location="cpu", weights_only=True)
        if reference["input_sha256"] != ids_hash:
            raise RuntimeError(
                f"input hash mismatch: {ids_hash} != {reference['input_sha256']}"
            )
        for width in widths:
            metrics = logit_metrics(output_logits[str(width)], reference["logits"][str(width)])
            passed = (
                metrics["topk_overlap_min"] >= args.min_topk_overlap
                and metrics["cosine_min"] >= args.min_cosine
                and metrics["mean_abs"] <= args.max_mean_abs
            )
            metrics["pass"] = passed
            comparisons[str(width)] = metrics
            correctness_pass &= passed
            print(f"[parity S={width}] {json.dumps(metrics, sort_keys=True)}")

    sanity = generation_sanity(
        model, tokenizer, cache, blocks, position, generation_seed, args.gen_tokens
    )
    print(
        f"[sanity] tokens={len(sanity['tokens'])} unique={sanity['unique']} "
        f"max_run={sanity['max_run']} text={sanity['text']!r}"
    )
    if sanity["unique"] <= 1 or sanity["max_run"] > max(8, args.gen_tokens // 2):
        correctness_pass = False
        print("[sanity] FAIL: degenerate generation")

    artifact = {
        "mode": args.mode,
        "tp_backend": backend,
        "model": args.model,
        "placement": placement,
        "git": state,
        "input_sha256": ids_hash,
        "ctx": args.ctx,
        "cache_size": cache_size,
        "max_chunk": args.max_chunk,
        "prefill_pipeline": args.prefill_pipeline,
        "warm": args.warm,
        "meas": args.meas,
        "prefill": {
            "prefill_only_s": prefill_only,
            "first_decode_ms": first_token_s * 1000.0,
            "ttft_ms": ttft * 1000.0,
            "tok_s": args.ctx / ttft,
        },
        "widths": results,
        "comparisons": comparisons,
        "matched_s4_control": matched_s4_control,
        "matched_s4_repeatability": matched_s4_repeatability,
        "grouped_moe_ab": grouped_moe_ab,
        "generation": sanity,
        "correctness_pass": correctness_pass,
    }
    if args.save_reference:
        Path(args.save_reference).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "input_sha256": ids_hash,
            "ctx": args.ctx,
            "positions": {width: results[width]["position_end_clean"] for width in results},
            "logits": output_logits,
        }, args.save_reference)
        print(f"[reference] saved {args.save_reference}")
    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.result_json, "w") as handle:
            json.dump(artifact, handle, indent=2, sort_keys=True)
        print(f"[result] saved {args.result_json}")

    model.unload()
    if not correctness_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
