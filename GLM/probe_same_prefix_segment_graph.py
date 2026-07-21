#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.modules.mla import MLA
from exllamav3.util.measures import compute_target_log_probs

from GLM.quality_gate_r2 import (
    DEFAULT_MODEL,
    DEFAULT_PLACEMENT,
    ENV_KEYS,
    PAGE,
    atomic_json_dump,
    configure_sparse_modules,
    load_corpus_ids,
    make_block_table,
    parse_reserve,
    percentile,
    prefill_teacher_context,
    reset_runtime_state,
    round_page,
    tensor_hash,
)


THRESHOLDS = {
    "max_mean_nll_regression": 0.02,
    "max_median_abs_nll_delta": 0.05,
    "max_p95_abs_nll_delta": 0.50,
    "min_argmax_agreement": 0.95,
}

TRACE_STAGE_ORDER = {
    event: index for index, event in enumerate((
        "layer_input", "attn_norm",
        "mla_q_a", "mla_q_a_norm", "mla_q_b", "mla_q_abs",
        "mla_q_rope_raw", "mla_rope_positions", "mla_rope_position_ids",
        "mla_q_rope", "mla_q", "mla_topk", "mla_latent",
        "mla_scores", "mla_softmax", "mla_pv", "mla_out_pv",
        "mla_vdec", "mla_oproj", "attn_out",
        "mlp_norm", "mlp_out", "layer_output",
    ))
}


def parse_device_list(value: str) -> list[int]:
    devices = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(devices) != len(set(devices)):
        raise argparse.ArgumentTypeError("segment device list contains duplicates")
    return devices


def sync_visible_devices() -> None:
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def clear_outer_segment_graphs(model: Model) -> None:
    for name in list(vars(model)):
        if name.startswith("_ls_graph_"):
            delattr(model, name)


def rewind_decode_side_state(model: Model, tokens: int, expected_length: int) -> dict:
    lengths = {}
    for module in model:
        if not isinstance(module, MLA):
            continue
        if module._glm_idx_kcache is None:
            continue
        module.rewind_speculative(tokens)
        lengths[str(module.layer_idx)] = module._glm_idx_kcache_len
        if module._glm_idx_kcache_len != expected_length:
            raise RuntimeError(
                f"layer {module.layer_idx} rewound to {module._glm_idx_kcache_len}, "
                f"expected {expected_length}"
            )
    return lengths


def poison_sparse_write_rows(
    model: Model,
    block_table: torch.Tensor,
    position: int,
    devices: set[int],
) -> None:
    page = int(block_table[0, position // PAGE].item())
    offset = position % PAGE
    for module in model:
        if not isinstance(module, MLA):
            continue
        device = (
            torch.device(f"cuda:{module.device}")
            if isinstance(module.device, int) else torch.device(module.device)
        )
        if device.type != "cuda" or device.index not in devices:
            continue
        if module.cache_layers:
            k_cache = module.cache_layers[0].k
            if k_cache is not None:
                k_cache[page, offset, 0, :].fill_(float("nan"))
        idx_cache = module._glm_idx_kcache
        if idx_cache is not None:
            idx_cache[position].fill_(float("nan"))


def _scalar_value(value: torch.Tensor | None) -> int | None:
    if value is None:
        return None
    return int(value.item())


def snapshot_sparse_write_rows(
    model: Model,
    block_table: torch.Tensor,
    position: int,
    devices: set[int],
) -> list[dict]:
    page = int(block_table[0, position // PAGE].item())
    offset = position % PAGE
    expected_T = position + 1
    records = []
    for module in model:
        if not isinstance(module, MLA):
            continue
        device = (
            torch.device(f"cuda:{module.device}")
            if isinstance(module.device, int) else torch.device(module.device)
        )
        if device.type != "cuda" or device.index not in devices:
            continue
        latent_row = None
        if module.cache_layers and module.cache_layers[0].k is not None:
            latent_row = (
                module.cache_layers[0].k[page, offset, 0, :]
                .detach().cpu().clone()
            )
        idx_row = None
        if module._glm_idx_kcache is not None:
            idx_row = module._glm_idx_kcache[position].detach().cpu().clone()
        scalars = {
            "decode_T": _scalar_value(module._decode_graph_T),
            "cache_cs": _scalar_value(module._latent_graph_idx),
            "score_T": _scalar_value(module._idx_score_tdev),
            "index_pos": _scalar_value(module._idx_static_pos),
            "idx_len": int(module._glm_idx_kcache_len),
            "cached_topk_pos": int(module._glm_idx_cached_topk_pos),
        }
        scalar_checks = {
            "decode_T": scalars["decode_T"] in (None, expected_T),
            "cache_cs": scalars["cache_cs"] in (None, position),
            "score_T": scalars["score_T"] in (None, expected_T),
            "index_pos": scalars["index_pos"] in (None, position),
            "idx_len": (
                scalars["idx_len"] == expected_T
                if module._glm_idx_kcache is not None else True
            ),
        }
        records.append({
            "layer": module.layer_idx,
            "device": device.index,
            "position": position,
            "latent_row": latent_row,
            "idx_row": idx_row,
            "latent_row_finite": (
                bool(torch.isfinite(latent_row).all().item())
                if latent_row is not None else True
            ),
            "idx_row_finite": (
                bool(torch.isfinite(idx_row).all().item())
                if idx_row is not None else True
            ),
            "scalars": scalars,
            "scalar_checks": scalar_checks,
            "cached_topk_pos_valid": (
                scalars["cached_topk_pos"] == position
                if module.glm_indexer_wq_b is not None else True
            ),
        })
    return records


def _tensor_comparison(reference: torch.Tensor | None, candidate: torch.Tensor | None) -> dict:
    if reference is None or candidate is None:
        return {
            "present": reference is not None and candidate is not None,
            "exact": reference is None and candidate is None,
            "max_abs_delta": None,
            "mean_abs_delta": None,
        }
    delta = (candidate.float() - reference.float()).abs()
    return {
        "present": True,
        "exact": bool(torch.equal(reference, candidate)),
        "max_abs_delta": float(delta.max().item()) if delta.numel() else 0.0,
        "mean_abs_delta": float(delta.mean().item()) if delta.numel() else 0.0,
    }


def compare_replay_state(reference: dict, candidate: dict) -> dict:
    ref_segments = {
        (record["step"], record["device"]): record
        for record in reference.get("segment_replays") or []
    }
    cur_segments = {
        (record["step"], record["device"]): record
        for record in candidate.get("segment_replays") or []
    }
    segment_records = []
    for key in sorted(set(ref_segments) | set(cur_segments)):
        ref = ref_segments.get(key, {})
        cur = cur_segments.get(key, {})
        ref_stages = {
            (record["layer"], record["event"]): record["tensor"]
            for record in ref.get("stages", ())
        }
        cur_stages = {
            (record["layer"], record["event"]): record["tensor"]
            for record in cur.get("stages", ())
        }
        stage_comparisons = [
            {
                "layer": stage_key[0],
                "event": stage_key[1],
                **_tensor_comparison(
                    ref_stages.get(stage_key), cur_stages.get(stage_key)
                ),
            }
            for stage_key in sorted(
                set(ref_stages) | set(cur_stages),
                key=lambda item: (item[0], TRACE_STAGE_ORDER.get(item[1], 999)),
            )
        ]
        segment_records.append({
            "step": key[0],
            "device": key[1],
            "live_T_match": ref.get("live_T") == cur.get("live_T"),
            "last_full_layer_match": (
                ref.get("last_full_layer") == cur.get("last_full_layer")
            ),
            "input": _tensor_comparison(ref.get("input"), cur.get("input")),
            "output": _tensor_comparison(ref.get("output"), cur.get("output")),
            "published_topk": _tensor_comparison(
                ref.get("published_topk"), cur.get("published_topk")
            ),
            "last_full_topk": _tensor_comparison(
                ref.get("last_full_topk"), cur.get("last_full_topk")
            ),
            "published_matches_last_full_reference": _tensor_comparison(
                ref.get("last_full_topk"), ref.get("published_topk")
            ),
            "published_matches_last_full_candidate": _tensor_comparison(
                cur.get("last_full_topk"), cur.get("published_topk")
            ),
            "stages": stage_comparisons,
            "first_nonexact_stage": next(
                (
                    {
                        "layer": record["layer"],
                        "event": record["event"],
                        "max_abs_delta": record["max_abs_delta"],
                        "mean_abs_delta": record["mean_abs_delta"],
                    }
                    for record in stage_comparisons if not record["exact"]
                ),
                None,
            ),
        })

    ref_rows = {
        (record["step"], record["layer"]): record
        for record in reference.get("sparse_write_states") or []
    }
    cur_rows = {
        (record["step"], record["layer"]): record
        for record in candidate.get("sparse_write_states") or []
    }
    row_records = []
    for key in sorted(set(ref_rows) | set(cur_rows)):
        ref = ref_rows.get(key, {})
        cur = cur_rows.get(key, {})
        ref_rows_ok = (
            ref.get("latent_row_finite", False)
            and ref.get("idx_row_finite", False)
        )
        cur_rows_ok = (
            cur.get("latent_row_finite", False)
            and cur.get("idx_row_finite", False)
        )
        ref_scalars_ok = all(ref.get("scalar_checks", {}).values())
        cur_scalars_ok = all(cur.get("scalar_checks", {}).values())
        row_records.append({
            "step": key[0],
            "layer": key[1],
            "latent_row": _tensor_comparison(
                ref.get("latent_row"), cur.get("latent_row")
            ),
            "idx_row": _tensor_comparison(ref.get("idx_row"), cur.get("idx_row")),
            "reference_write_rows_overwritten": ref_rows_ok,
            "candidate_write_rows_overwritten": cur_rows_ok,
            "reference_device_scalars_valid": ref_scalars_ok,
            "candidate_device_scalars_valid": cur_scalars_ok,
            "reference_cached_topk_pos_valid": ref.get(
                "cached_topk_pos_valid", False
            ),
            "candidate_cached_topk_pos_valid": cur.get(
                "cached_topk_pos_valid", False
            ),
            "reference_write_ok": ref_rows_ok and ref_scalars_ok,
            "candidate_write_ok": cur_rows_ok and cur_scalars_ok,
            "reference_scalars": ref.get("scalars"),
            "candidate_scalars": cur.get("scalars"),
        })
    return {
        "segments": segment_records,
        "sparse_write_rows": row_records,
        "all_segment_inputs_exact": all(
            record["input"]["exact"] for record in segment_records
        ),
        "all_segment_outputs_exact": all(
            record["output"]["exact"] for record in segment_records
        ),
        "all_traced_stages_exact": all(
            stage["exact"]
            for record in segment_records for stage in record["stages"]
        ),
        "all_published_topk_exact": all(
            record["published_topk"]["exact"] for record in segment_records
        ),
        "all_sparse_writes_valid": all(
            record["reference_write_ok"] and record["candidate_write_ok"]
            for record in row_records
        ),
        "all_cached_topk_positions_valid": all(
            record["reference_cached_topk_pos_valid"]
            and record["candidate_cached_topk_pos_valid"]
            for record in row_records
        ),
    }


def public_branch(result: dict) -> dict:
    return {
        key: value for key, value in result.items()
        if key not in {
            "logits_cpu", "topk_snapshots", "segment_replays",
            "sparse_write_states",
        }
    }


def compare_topk_snapshots(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
    step: int,
    live_length: int,
    summary: dict,
) -> None:
    layers = sorted(set(reference) | set(candidate), key=int)
    for layer in layers:
        ref = reference.get(layer)
        cur = candidate.get(layer)
        layer_stats = summary["per_layer"].setdefault(
            layer,
            {"records": 0, "exact_set_records": 0, "mismatch_records": 0,
             "out_of_bounds_records": 0, "missing_records": 0},
        )
        summary["records"] += 1
        layer_stats["records"] += 1
        if ref is None or cur is None:
            summary["missing_records"] += 1
            layer_stats["missing_records"] += 1
            if summary["first_failure"] is None:
                summary["first_failure"] = {
                    "step": step, "layer": int(layer), "reason": "missing"
                }
            continue

        cur_long = cur.long()
        in_bounds = bool(
            ((cur_long >= 0) & (cur_long < live_length)).all().item()
        )
        if not in_bounds:
            summary["out_of_bounds_records"] += 1
            layer_stats["out_of_bounds_records"] += 1
        exact = torch.equal(
            cur_long.sort(dim=-1).values,
            ref.long().sort(dim=-1).values,
        )
        if exact:
            summary["exact_set_records"] += 1
            layer_stats["exact_set_records"] += 1
        else:
            summary["mismatch_records"] += 1
            layer_stats["mismatch_records"] += 1
        if (not exact or not in_bounds) and summary["first_failure"] is None:
            ref_set = set(ref.reshape(-1).tolist())
            cur_set = set(cur.reshape(-1).tolist())
            summary["first_failure"] = {
                "step": step,
                "layer": int(layer),
                "reason": "set_mismatch" if not exact else "out_of_bounds",
                "live_length": live_length,
                "reference_min": int(ref.min().item()),
                "reference_max": int(ref.max().item()),
                "candidate_min": int(cur.min().item()),
                "candidate_max": int(cur.max().item()),
                "set_overlap": len(ref_set & cur_set),
                "k": int(ref.numel()),
            }


@torch.inference_mode()
def run_branch(
    model: Model,
    tokenizer: Tokenizer,
    cache: Cache,
    block_table: torch.Tensor,
    corpus_ids: torch.Tensor,
    context_tokens: int,
    teacher_tokens: int,
    use_segment_graph: bool,
    eager_logits: list[torch.Tensor] | None = None,
    retain_logits: bool = False,
    retain_topk: bool = False,
    topk_reference: list[dict[str, torch.Tensor]] | None = None,
    clear_segment_graphs: bool = True,
    trace_sparse_devices: set[int] | None = None,
    retain_segment_replays: bool = False,
    trace_graph_layers: set[int] | None = None,
) -> dict:
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1" if use_segment_graph else "0"
    if use_segment_graph and clear_segment_graphs:
        clear_outer_segment_graphs(model)
    vocab_size = tokenizer.actual_vocab_size
    token_nll = []
    argmax_ids = []
    target_ids = []
    logits_cpu = [] if eager_logits is None or retain_logits else None
    comparisons = []
    full_indexers = [
        module for module in model
        if isinstance(module, MLA) and module.glm_indexer_wq_b is not None
    ]
    topk_snapshots = [] if retain_topk else None
    segment_replays = [] if retain_segment_replays else None
    sparse_write_states = [] if trace_sparse_devices else None
    topk_comparison = None
    if topk_reference is not None:
        topk_comparison = {
            "records": 0,
            "exact_set_records": 0,
            "mismatch_records": 0,
            "out_of_bounds_records": 0,
            "missing_records": 0,
            "first_failure": None,
            "per_layer": {},
        }
    sync_visible_devices()
    start_time = time.perf_counter()
    for step in range(teacher_tokens):
        input_token = int(corpus_ids[context_tokens - 1 + step].item())
        target_token = int(corpus_ids[context_tokens + step].item())
        position = context_tokens - 1 + step
        if trace_sparse_devices:
            poison_sparse_write_rows(
                model, block_table, position, trace_sparse_devices
            )
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor(
                [context_tokens - 1 + step], dtype=torch.int32
            ),
            "last_tokens_only": 1,
        }
        if retain_segment_replays:
            params["_ls_graph_debug_replays"] = []
        if trace_graph_layers:
            params["_ls_graph_debug_stage_layers"] = trace_graph_layers
        apply_minimax_m3_env_params(params)
        logits = model.forward(
            torch.tensor([[input_token]], dtype=torch.long), params
        )[:, -1, :]
        if retain_segment_replays:
            for record in params["_ls_graph_debug_replays"]:
                record["step"] = step
                segment_replays.append(record)
        if trace_sparse_devices:
            sync_visible_devices()
            for record in snapshot_sparse_write_rows(
                model, block_table, position, trace_sparse_devices
            ):
                record["step"] = step
                sparse_write_states.append(record)
        current_topk = {}
        if retain_topk or topk_reference is not None:
            current_topk = {
                str(attn.layer_idx): attn._glm_idx_cached_topk.detach().cpu().clone()
                for attn in full_indexers
                if attn._glm_idx_cached_topk is not None
            }
        if retain_topk:
            topk_snapshots.append(current_topk)
        if topk_reference is not None:
            compare_topk_snapshots(
                topk_reference[step], current_topk, step,
                context_tokens + step, topk_comparison,
            )
        target = torch.tensor([target_token], dtype=torch.long, device=logits.device)
        nll = float(-compute_target_log_probs(logits, target, vocab_size).item())
        current_cpu = logits.detach().float().cpu().reshape(-1)
        token_nll.append(nll)
        argmax_ids.append(int(current_cpu.argmax().item()))
        target_ids.append(target_token)
        if eager_logits is None:
            logits_cpu.append(current_cpu)
        else:
            reference = eager_logits[step]
            delta = (current_cpu - reference).abs()
            ref_top = reference.topk(20).indices
            cur_top = current_cpu.topk(20).indices
            comparisons.append(
                {
                    "step": step,
                    "position": context_tokens - 1 + step,
                    "target": target_token,
                    "eager_argmax": int(reference.argmax().item()),
                    "graph_argmax": int(current_cpu.argmax().item()),
                    "argmax_match": bool(reference.argmax() == current_cpu.argmax()),
                    "top20_overlap": len(
                        set(ref_top.tolist()) & set(cur_top.tolist())
                    ),
                    "cosine": float(
                        F.cosine_similarity(
                            reference.reshape(1, -1), current_cpu.reshape(1, -1)
                        ).item()
                    ),
                    "max_abs_logit_delta": float(delta.max().item()),
                    "mean_abs_logit_delta": float(delta.mean().item()),
                }
            )
            if retain_logits:
                logits_cpu.append(current_cpu)
    sync_visible_devices()
    elapsed = time.perf_counter() - start_time
    if topk_comparison is not None:
        topk_comparison["passed"] = (
            topk_comparison["mismatch_records"] == 0
            and topk_comparison["out_of_bounds_records"] == 0
            and topk_comparison["missing_records"] == 0
        )
        records = topk_comparison["records"]
        topk_comparison["exact_set_ratio"] = (
            topk_comparison["exact_set_records"] / records if records else 1.0
        )
    return {
        "token_nll": token_nll,
        "mean_nll": statistics.fmean(token_nll),
        "perplexity": math.exp(statistics.fmean(token_nll)),
        "argmax_ids": argmax_ids,
        "target_ids": target_ids,
        "decode_seconds": elapsed,
        "decode_tokens_per_second": teacher_tokens / elapsed,
        "logits_cpu": logits_cpu,
        "comparisons": comparisons,
        "topk_snapshots": topk_snapshots,
        "topk_comparison": topk_comparison,
        "segment_replays": segment_replays,
        "sparse_write_states": sparse_write_states,
    }


def summarize(eager: dict, graph: dict) -> dict:
    regressions = [
        graph_nll - eager_nll
        for eager_nll, graph_nll in zip(eager["token_nll"], graph["token_nll"])
    ]
    abs_nll_delta = [abs(value) for value in regressions]
    comparisons = graph["comparisons"]
    finite = all(
        math.isfinite(value)
        for value in eager["token_nll"] + graph["token_nll"]
    ) and all(
        math.isfinite(item["cosine"])
        and math.isfinite(item["max_abs_logit_delta"])
        and math.isfinite(item["mean_abs_logit_delta"])
        for item in comparisons
    )
    argmax_agreement = sum(item["argmax_match"] for item in comparisons) / len(comparisons)
    mean_regression = statistics.fmean(regressions)
    median_abs = statistics.median(abs_nll_delta)
    p95_abs = percentile(abs_nll_delta, 0.95)
    checks = {
        "finite": finite,
        "mean_nll_regression": mean_regression <= THRESHOLDS["max_mean_nll_regression"],
        "median_abs_nll_delta": median_abs <= THRESHOLDS["max_median_abs_nll_delta"],
        "p95_abs_nll_delta": p95_abs <= THRESHOLDS["max_p95_abs_nll_delta"],
        "argmax_agreement": argmax_agreement >= THRESHOLDS["min_argmax_agreement"],
    }
    first_argmax_divergence = next(
        (item["step"] for item in comparisons if not item["argmax_match"]), None
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": THRESHOLDS,
        "tokens": len(regressions),
        "mean_nll_regression": mean_regression,
        "perplexity_ratio": math.exp(mean_regression),
        "median_abs_nll_delta": median_abs,
        "p95_abs_nll_delta": p95_abs,
        "max_abs_nll_delta": max(abs_nll_delta),
        "argmax_agreement": argmax_agreement,
        "first_argmax_divergence": first_argmax_divergence,
        "min_logit_cosine": min(item["cosine"] for item in comparisons),
        "max_abs_logit_delta": max(
            item["max_abs_logit_delta"] for item in comparisons
        ),
        "max_mean_abs_logit_delta": max(
            item["mean_abs_logit_delta"] for item in comparisons
        ),
        "first_abs_nll_delta_gt_1": next(
            (index for index, value in enumerate(abs_nll_delta) if value > 1.0), None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Same-prefix GLM eager versus segment-graph teacher probe"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("-m", "--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--teacher-tokens", type=int, default=256)
    parser.add_argument("--max-chunk", type=int, default=2048)
    parser.add_argument("--reserve", default="8,8,4,1.5,2")
    parser.add_argument("--placement-yaml", default=DEFAULT_PLACEMENT)
    parser.add_argument("--tensor-p", action="store_true")
    parser.add_argument(
        "--tp-backend", choices=("native", "nccl", "b12x_oneshot"), default="native"
    )
    parser.add_argument(
        "--isolate-segment-devices",
        type=parse_device_list,
        default=[],
        help=(
            "comma-separated CUDA ordinals; after the warmed eager control, run "
            "an all-eager outer-dispatch control and then graph only each listed device"
        ),
    )
    parser.add_argument(
        "--graph-devices",
        type=parse_device_list,
        default=None,
        help=(
            "optional ordered subset of --isolate-segment-devices to graph; "
            "the full isolation list remains the eager-device universe"
        ),
    )
    parser.add_argument(
        "--compare-topk",
        action="store_true",
        help="compare every full-indexer selected set against warmed eager",
    )
    parser.add_argument(
        "--bc-control-devices",
        type=parse_device_list,
        default=[],
        help="all-eager dispatch branch with graph-default BC disabled on these devices",
    )
    parser.add_argument(
        "--repeat-bc-control-passes",
        type=int,
        default=0,
        help="repeat the BC-disabled all-eager control and bit-compare consecutive passes",
    )
    parser.add_argument(
        "--repeat-graph-devices",
        type=parse_device_list,
        default=[],
        help="repeat these graph-device branches without recapturing and bit-compare logits",
    )
    parser.add_argument(
        "--repeat-graph-passes",
        type=int,
        default=1,
        help="number of no-recapture repeats for each --repeat-graph-devices branch",
    )
    parser.add_argument(
        "--trace-replay-state",
        action="store_true",
        help=(
            "poison/assert sparse write rows and retain segment input/output plus "
            "published top-k for repeated graph branches"
        ),
    )
    parser.add_argument(
        "--trace-graph-layers",
        type=parse_device_list,
        default=[],
        help="layer indices whose captured attention/MLP stage outputs are retained",
    )
    parser.add_argument(
        "--paired-reference-graph-devices",
        type=parse_device_list,
        default=None,
        help="graph devices in paired reference arm; all other devices stay eager",
    )
    parser.add_argument(
        "--paired-candidate-graph-devices",
        type=parse_device_list,
        default=None,
        help=(
            "graph devices in paired candidate arm; reference graphs are reused "
            "without recapture"
        ),
    )
    args = parser.parse_args()
    paired_mode = (
        args.paired_reference_graph_devices is not None
        or args.paired_candidate_graph_devices is not None
    )
    if paired_mode and (
        args.paired_reference_graph_devices is None
        or args.paired_candidate_graph_devices is None
    ):
        parser.error("paired graph comparison requires both paired device options")
    if paired_mode and args.isolate_segment_devices:
        parser.error("paired graph comparison cannot be combined with isolation mode")
    if paired_mode and not set(args.paired_reference_graph_devices).issubset(
        args.paired_candidate_graph_devices
    ):
        parser.error("paired candidate devices must include every reference device")
    if args.repeat_graph_passes < 1:
        parser.error("--repeat-graph-passes must be positive")
    if args.repeat_bc_control_passes < 0:
        parser.error("--repeat-bc-control-passes cannot be negative")
    if args.repeat_bc_control_passes and not args.bc_control_devices:
        parser.error("--repeat-bc-control-passes requires --bc-control-devices")
    if args.trace_replay_state and not (args.repeat_graph_devices or paired_mode):
        parser.error(
            "--trace-replay-state requires --repeat-graph-devices or paired mode"
        )
    if args.trace_graph_layers and not args.trace_replay_state:
        parser.error("--trace-graph-layers requires --trace-replay-state")
    if args.graph_devices is not None:
        if not args.isolate_segment_devices:
            parser.error("--graph-devices requires --isolate-segment-devices")
        unknown = set(args.graph_devices) - set(args.isolate_segment_devices)
        if unknown:
            parser.error(f"--graph-devices contains devices outside isolation set: {unknown}")
    for option, devices in (
        ("--bc-control-devices", args.bc_control_devices),
        ("--repeat-graph-devices", args.repeat_graph_devices),
    ):
        unknown = set(devices) - set(args.isolate_segment_devices)
        if unknown or (devices and not args.isolate_segment_devices):
            parser.error(f"{option} contains devices outside isolation set: {unknown}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_tokens = round_page(args.context_tokens + args.teacher_tokens + PAGE)
    cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    reserve = parse_reserve(args.reserve)
    load_start = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=reserve,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
        tp_backend=args.tp_backend,
    )
    load_seconds = time.perf_counter() - load_start
    tokenizer = Tokenizer.from_config(config)
    configure_sparse_modules(model)
    corpus_ids = load_corpus_ids(tokenizer)
    required = args.context_tokens + args.teacher_tokens
    if corpus_ids.numel() < required:
        raise RuntimeError(f"WikiText fixture has {corpus_ids.numel()} tokens, need {required}")
    prompt_ids = corpus_ids[: args.context_tokens].unsqueeze(0)
    block_table = make_block_table(cache_tokens)
    reset_runtime_state(model)
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"
    sync_visible_devices()
    prefill_start = time.perf_counter()
    prefill_teacher_context(model, cache, block_table, prompt_ids, args.max_chunk)
    sync_visible_devices()
    prefill_seconds = time.perf_counter() - prefill_start

    eager = run_branch(
        model, tokenizer, cache, block_table, corpus_ids,
        args.context_tokens, args.teacher_tokens, False,
    )
    prefix_length = args.context_tokens - 1
    eager_replay_rewind_lengths = rewind_decode_side_state(
        model, args.teacher_tokens, prefix_length
    )
    eager_replay = run_branch(
        model, tokenizer, cache, block_table, corpus_ids,
        args.context_tokens, args.teacher_tokens, False,
        eager_logits=eager["logits_cpu"],
        retain_logits=True,
    )
    eager_replay_summary = summarize(eager, eager_replay)
    warmed_eager_rewind_lengths = rewind_decode_side_state(
        model, args.teacher_tokens, prefix_length
    )
    warmed_eager = run_branch(
        model, tokenizer, cache, block_table, corpus_ids,
        args.context_tokens, args.teacher_tokens, False,
        eager_logits=eager_replay["logits_cpu"],
        retain_logits=True,
        retain_topk=args.compare_topk,
    )
    warmed_eager_summary = summarize(eager_replay, warmed_eager)
    artifact = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "model_dir": str(Path(args.model_dir).resolve()),
        "placement_yaml": args.placement_yaml,
        "reserve": reserve,
        "context_tokens": args.context_tokens,
        "teacher_tokens": args.teacher_tokens,
        "max_chunk": args.max_chunk,
        "cache_tokens": cache_tokens,
        "load_seconds": load_seconds,
        "environment": {key: os.environ.get(key, "0") for key in ENV_KEYS},
        "fixture": {
            "corpus": "wikitext-2-raw-v1/test/nonempty-rows-double-newline",
            "prompt_sha256": tensor_hash(corpus_ids[: args.context_tokens]),
            "teacher_target_sha256": tensor_hash(
                corpus_ids[args.context_tokens : required]
            ),
        },
        "prefill_seconds": prefill_seconds,
        "prefill_tokens_per_second": (args.context_tokens - 1) / prefill_seconds,
        "eager_replay_rewind_lengths": eager_replay_rewind_lengths,
        "eager": public_branch(eager),
        "eager_replay": public_branch(eager_replay),
        "eager_replay_summary": eager_replay_summary,
        "warmed_eager_rewind_lengths": warmed_eager_rewind_lengths,
        "warmed_eager": public_branch(warmed_eager),
        "warmed_eager_summary": warmed_eager_summary,
    }
    graph = None
    summary = None
    graph_rewind_lengths = None
    dispatch_all_eager = None
    isolated_segment_graphs = {}
    if paired_mode:
        all_devices = set(range(torch.cuda.device_count()))
        reference_devices = set(args.paired_reference_graph_devices)
        candidate_devices = set(args.paired_candidate_graph_devices)
        artifact["paired_reference_graph_devices"] = sorted(reference_devices)
        artifact["paired_candidate_graph_devices"] = sorted(candidate_devices)

        def set_graph_devices(devices):
            os.environ["GLM_DECODE_SEGMENT_GRAPH_EAGER_DEVS"] = ",".join(
                str(device) for device in sorted(all_devices - devices)
            )

        # Capture/warm the shared upstream graph set, then rewind so both saved
        # arms begin from steady replay of the exact same graph executable.
        set_graph_devices(reference_devices)
        preparation_rewind = rewind_decode_side_state(
            model, args.teacher_tokens, prefix_length
        )
        preparation = run_branch(
            model, tokenizer, cache, block_table, corpus_ids,
            args.context_tokens, args.teacher_tokens, True,
        )
        reference_rewind = rewind_decode_side_state(
            model, args.teacher_tokens, prefix_length
        )
        reference = run_branch(
            model, tokenizer, cache, block_table, corpus_ids,
            args.context_tokens, args.teacher_tokens, True,
            retain_logits=True,
            retain_topk=args.compare_topk,
            clear_segment_graphs=False,
            trace_sparse_devices=(candidate_devices if args.trace_replay_state else None),
            retain_segment_replays=args.trace_replay_state,
            trace_graph_layers=set(args.trace_graph_layers),
        )
        candidate_rewind = rewind_decode_side_state(
            model, args.teacher_tokens, prefix_length
        )
        set_graph_devices(candidate_devices)
        candidate = run_branch(
            model, tokenizer, cache, block_table, corpus_ids,
            args.context_tokens, args.teacher_tokens, True,
            eager_logits=reference["logits_cpu"],
            topk_reference=(reference["topk_snapshots"] if args.compare_topk else None),
            clear_segment_graphs=False,
            trace_sparse_devices=(candidate_devices if args.trace_replay_state else None),
            retain_segment_replays=args.trace_replay_state,
            trace_graph_layers=set(args.trace_graph_layers),
        )
        paired_summary = summarize(reference, candidate)
        artifact["paired_preparation_rewind_lengths"] = preparation_rewind
        artifact["paired_preparation"] = public_branch(preparation)
        artifact["paired_reference_rewind_lengths"] = reference_rewind
        artifact["paired_reference"] = public_branch(reference)
        artifact["paired_candidate_rewind_lengths"] = candidate_rewind
        artifact["paired_candidate"] = public_branch(candidate)
        artifact["paired_summary"] = paired_summary
        if args.trace_replay_state:
            artifact["paired_replay_state"] = compare_replay_state(
                reference, candidate
            )
    elif args.isolate_segment_devices:
        all_devices = args.isolate_segment_devices
        graph_devices = args.graph_devices or all_devices
        artifact["isolate_segment_devices"] = all_devices
        artifact["graph_devices"] = graph_devices
        artifact["isolated_segment_graphs"] = isolated_segment_graphs
        artifact["isolation_status"] = "warmed_eager_complete"
        atomic_json_dump(artifact, args.output)
        os.environ["GLM_DECODE_SEGMENT_GRAPH_EAGER_DEVS"] = ",".join(
            str(device) for device in all_devices
        )
        dispatch_rewind = rewind_decode_side_state(
            model, args.teacher_tokens, prefix_length
        )
        dispatch_branch = run_branch(
            model, tokenizer, cache, block_table, corpus_ids,
            args.context_tokens, args.teacher_tokens, True,
            eager_logits=warmed_eager["logits_cpu"],
            topk_reference=warmed_eager["topk_snapshots"] if args.compare_topk else None,
        )
        dispatch_all_eager = {
            "rewind_lengths": dispatch_rewind,
            "result": public_branch(dispatch_branch),
            "summary": summarize(warmed_eager, dispatch_branch),
        }
        artifact["dispatch_all_eager"] = dispatch_all_eager
        artifact["isolation_status"] = "dispatch_all_eager_complete"
        atomic_json_dump(artifact, args.output)
        if args.bc_control_devices:
            os.environ[
                "GLM_DECODE_SEGMENT_GRAPH_EAGER_DISABLE_BC_DEVS"
            ] = ",".join(str(device) for device in args.bc_control_devices)
            bc_rewind = rewind_decode_side_state(
                model, args.teacher_tokens, prefix_length
            )
            bc_branch = run_branch(
                model, tokenizer, cache, block_table, corpus_ids,
                args.context_tokens, args.teacher_tokens, True,
                eager_logits=warmed_eager["logits_cpu"],
                retain_logits=args.repeat_bc_control_passes > 0,
                retain_topk=(
                    args.compare_topk and args.repeat_bc_control_passes > 0
                ),
                topk_reference=(
                    warmed_eager["topk_snapshots"] if args.compare_topk else None
                ),
            )
            bc_control = {
                "devices": args.bc_control_devices,
                "rewind_lengths": bc_rewind,
                "result": public_branch(bc_branch),
                "summary": summarize(warmed_eager, bc_branch),
            }
            artifact["bc_disabled_eager_control"] = bc_control
            if args.repeat_bc_control_passes:
                bc_control["repeats"] = []
                previous_bc = bc_branch
                for repeat_index in range(1, args.repeat_bc_control_passes + 1):
                    repeat_rewind = rewind_decode_side_state(
                        model, args.teacher_tokens, prefix_length
                    )
                    repeat_bc = run_branch(
                        model, tokenizer, cache, block_table, corpus_ids,
                        args.context_tokens, args.teacher_tokens, True,
                        eager_logits=previous_bc["logits_cpu"],
                        retain_logits=(
                            repeat_index < args.repeat_bc_control_passes
                        ),
                        retain_topk=(
                            args.compare_topk
                            and repeat_index < args.repeat_bc_control_passes
                        ),
                        topk_reference=(
                            previous_bc["topk_snapshots"]
                            if args.compare_topk else None
                        ),
                    )
                    repeat_summary = summarize(previous_bc, repeat_bc)
                    repeat_summary["bit_exact_logits"] = all(
                        item["max_abs_logit_delta"] == 0.0
                        for item in repeat_bc["comparisons"]
                    )
                    repeat_summary["bit_exact_nll"] = (
                        previous_bc["token_nll"] == repeat_bc["token_nll"]
                    )
                    repeat_summary["bit_exact"] = (
                        repeat_summary["bit_exact_logits"]
                        and repeat_summary["bit_exact_nll"]
                    )
                    bc_control["repeats"].append({
                        "index": repeat_index,
                        "rewind_lengths": repeat_rewind,
                        "result": public_branch(repeat_bc),
                        "summary": repeat_summary,
                    })
                    previous_bc = repeat_bc
            os.environ.pop(
                "GLM_DECODE_SEGMENT_GRAPH_EAGER_DISABLE_BC_DEVS", None
            )
            artifact["isolation_status"] = "bc_disabled_eager_control_complete"
            atomic_json_dump(artifact, args.output)
        for graph_device in graph_devices:
            os.environ["GLM_DECODE_SEGMENT_GRAPH_EAGER_DEVS"] = ",".join(
                str(device) for device in all_devices if device != graph_device
            )
            branch_rewind = rewind_decode_side_state(
                model, args.teacher_tokens, prefix_length
            )
            artifact["isolation_status"] = f"running_graph_device_{graph_device}"
            artifact["active_branch_rewind_lengths"] = branch_rewind
            atomic_json_dump(artifact, args.output)
            branch = run_branch(
                model, tokenizer, cache, block_table, corpus_ids,
                args.context_tokens, args.teacher_tokens, True,
                eager_logits=warmed_eager["logits_cpu"],
                topk_reference=(
                    warmed_eager["topk_snapshots"] if args.compare_topk else None
                ),
                retain_logits=graph_device in args.repeat_graph_devices,
                retain_topk=(
                    args.compare_topk
                    and graph_device in args.repeat_graph_devices
                ),
                trace_sparse_devices=(
                    {graph_device}
                    if args.trace_replay_state
                    and graph_device in args.repeat_graph_devices else None
                ),
                retain_segment_replays=(
                    args.trace_replay_state
                    and graph_device in args.repeat_graph_devices
                ),
                trace_graph_layers=set(args.trace_graph_layers),
            )
            graph_entry = {
                "rewind_lengths": branch_rewind,
                "result": public_branch(branch),
                "summary": summarize(warmed_eager, branch),
            }
            isolated_segment_graphs[str(graph_device)] = graph_entry
            artifact["isolated_segment_graphs"] = isolated_segment_graphs
            artifact["isolation_status"] = f"graph_device_{graph_device}_complete"
            artifact.pop("active_branch_rewind_lengths", None)
            atomic_json_dump(artifact, args.output)
            if graph_device in args.repeat_graph_devices:
                graph_entry["repeats"] = []
                previous = branch
                for repeat_index in range(1, args.repeat_graph_passes + 1):
                    repeat_rewind = rewind_decode_side_state(
                        model, args.teacher_tokens, prefix_length
                    )
                    artifact["isolation_status"] = (
                        f"repeating_graph_device_{graph_device}_{repeat_index}"
                    )
                    atomic_json_dump(artifact, args.output)
                    repeat = run_branch(
                        model, tokenizer, cache, block_table, corpus_ids,
                        args.context_tokens, args.teacher_tokens, True,
                        eager_logits=previous["logits_cpu"],
                        retain_logits=repeat_index < args.repeat_graph_passes,
                        retain_topk=(
                            args.compare_topk
                            and repeat_index < args.repeat_graph_passes
                        ),
                        topk_reference=(
                            previous["topk_snapshots"]
                            if args.compare_topk else None
                        ),
                        clear_segment_graphs=False,
                        trace_sparse_devices=(
                            {graph_device} if args.trace_replay_state else None
                        ),
                        retain_segment_replays=args.trace_replay_state,
                        trace_graph_layers=set(args.trace_graph_layers),
                    )
                    repeat_summary = summarize(previous, repeat)
                    repeat_summary["bit_exact_logits"] = all(
                        item["max_abs_logit_delta"] == 0.0
                        for item in repeat["comparisons"]
                    )
                    repeat_summary["bit_exact_nll"] = (
                        previous["token_nll"] == repeat["token_nll"]
                    )
                    repeat_summary["bit_exact"] = (
                        repeat_summary["bit_exact_logits"]
                        and repeat_summary["bit_exact_nll"]
                    )
                    repeat_entry = {
                        "index": repeat_index,
                        "rewind_lengths": repeat_rewind,
                        "result": public_branch(repeat),
                        "summary": repeat_summary,
                    }
                    if args.trace_replay_state:
                        repeat_entry["replay_state"] = compare_replay_state(
                            previous, repeat
                        )
                    graph_entry["repeats"].append(repeat_entry)
                    graph_entry["repeat"] = repeat_entry
                    previous = repeat
                    artifact["isolated_segment_graphs"] = isolated_segment_graphs
                    artifact["isolation_status"] = (
                        f"graph_device_{graph_device}_repeat_{repeat_index}_complete"
                    )
                    atomic_json_dump(artifact, args.output)
        artifact["isolation_status"] = "complete"
    else:
        graph_rewind_lengths = rewind_decode_side_state(
            model, args.teacher_tokens, prefix_length
        )
        graph = run_branch(
            model, tokenizer, cache, block_table, corpus_ids,
            args.context_tokens, args.teacher_tokens, True,
            eager_logits=warmed_eager["logits_cpu"],
            topk_reference=warmed_eager["topk_snapshots"] if args.compare_topk else None,
        )
        summary = summarize(warmed_eager, graph)
    if paired_mode:
        pass
    elif args.isolate_segment_devices:
        artifact["isolated_segment_graphs"] = isolated_segment_graphs
    else:
        artifact["graph_rewind_lengths"] = graph_rewind_lengths
        artifact["segment_graph"] = public_branch(graph)
        artifact["summary"] = summary
    atomic_json_dump(artifact, args.output)
    if paired_mode:
        paired_state = artifact.get("paired_replay_state", {})
        first_stage = next(
            (
                record["first_nonexact_stage"]
                for record in paired_state.get("segments", [])
                if record["first_nonexact_stage"] is not None
            ),
            None,
        )
        print(
            f"same-prefix paired "
            f"warmed_eager={'PASS' if warmed_eager_summary['passed'] else 'FAIL'} "
            f"prefill={artifact['prefill_tokens_per_second']:.1f} tok/s "
            f"reference={reference['decode_tokens_per_second']:.2f} tok/s "
            f"candidate={candidate['decode_tokens_per_second']:.2f} tok/s "
            f"mean_nll_reg={paired_summary['mean_nll_regression']:.6f} "
            f"argmax_agree={paired_summary['argmax_agreement']:.4f} "
            f"inputs_exact={paired_state.get('all_segment_inputs_exact')} "
            f"first_stage={first_stage}"
        )
    elif args.isolate_segment_devices:
        dispatch_summary = dispatch_all_eager["summary"]
        print(
            f"same-prefix isolation "
            f"warmed_eager={'PASS' if warmed_eager_summary['passed'] else 'FAIL'} "
            f"dispatch_all_eager={'PASS' if dispatch_summary['passed'] else 'FAIL'} "
            f"prefill={artifact['prefill_tokens_per_second']:.1f} tok/s "
            f"eager={eager['decode_tokens_per_second']:.2f} tok/s"
        )
        if "bc_disabled_eager_control" in artifact:
            bc_control = artifact["bc_disabled_eager_control"]
            bc_summary = bc_control["summary"]
            print(
                f"eager_bc_disabled={bc_control['devices']} "
                f"{'PASS' if bc_summary['passed'] else 'FAIL'} "
                f"decode={bc_control['result']['decode_tokens_per_second']:.2f} tok/s "
                f"mean_nll_reg={bc_summary['mean_nll_regression']:.6f} "
                f"p95_abs_nll={bc_summary['p95_abs_nll_delta']:.6f} "
                f"argmax_agree={bc_summary['argmax_agreement']:.4f}"
            )
            for repeat in bc_control.get("repeats", []):
                repeat_summary = repeat["summary"]
                print(
                    f"eager_bc_disabled repeat={repeat['index']} "
                    f"bit_exact={repeat_summary['bit_exact']} "
                    f"max_logit_delta={repeat_summary['max_abs_logit_delta']:.6g} "
                    f"argmax_agree={repeat_summary['argmax_agreement']:.4f}"
                )
        for device, branch in isolated_segment_graphs.items():
            branch_result = branch["result"]
            branch_summary = branch["summary"]
            print(
                f"graph_device={device} "
                f"{'PASS' if branch_summary['passed'] else 'FAIL'} "
                f"decode={branch_result['decode_tokens_per_second']:.2f} tok/s "
                f"mean_nll_reg={branch_summary['mean_nll_regression']:.6f} "
                f"p95_abs_nll={branch_summary['p95_abs_nll_delta']:.6f} "
                f"argmax_agree={branch_summary['argmax_agreement']:.4f} "
                f"topk={'PASS' if (branch_result.get('topk_comparison') or {}).get('passed') else 'N/A/FAIL'}"
            )
            for repeat in branch.get("repeats", []):
                repeat_summary = repeat["summary"]
                print(
                    f"graph_device={device} repeat={repeat['index']} "
                    f"bit_exact={repeat_summary['bit_exact']} "
                    f"max_logit_delta={repeat_summary['max_abs_logit_delta']:.6g} "
                    f"argmax_agree={repeat_summary['argmax_agreement']:.4f}"
                )
                replay_state = repeat.get("replay_state")
                if replay_state is not None:
                    print(
                        f"graph_device={device} repeat={repeat['index']} state "
                        f"inputs_exact={replay_state['all_segment_inputs_exact']} "
                        f"outputs_exact={replay_state['all_segment_outputs_exact']} "
                        f"stages_exact={replay_state['all_traced_stages_exact']} "
                        f"published_topk_exact={replay_state['all_published_topk_exact']} "
                        f"write_rows_valid={replay_state['all_sparse_writes_valid']} "
                        f"cached_topk_pos_valid="
                        f"{replay_state['all_cached_topk_positions_valid']}"
                    )
    else:
        print(
            f"same-prefix {'PASS' if summary['passed'] else 'FAIL'} "
            f"eager_replay={'PASS' if eager_replay_summary['passed'] else 'FAIL'} "
            f"warmed_eager={'PASS' if warmed_eager_summary['passed'] else 'FAIL'} "
            f"prefill={artifact['prefill_tokens_per_second']:.1f} tok/s "
            f"eager={eager['decode_tokens_per_second']:.2f} tok/s "
            f"graph={graph['decode_tokens_per_second']:.2f} tok/s "
            f"mean_nll_reg={summary['mean_nll_regression']:.6f} "
            f"p95_abs_nll={summary['p95_abs_nll_delta']:.6f} "
            f"argmax_agree={summary['argmax_agreement']:.4f}"
        )
    print(f"artifact={args.output}")
    try:
        model.unload()
    except Exception:
        pass
    if paired_mode:
        return 0 if warmed_eager_summary["passed"] else 1
    if args.isolate_segment_devices:
        return 0 if warmed_eager_summary["passed"] else 1
    return 0 if summary["passed"] and warmed_eager_summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
