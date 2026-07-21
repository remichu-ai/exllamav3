#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.util.measures import compute_target_log_probs
from exllamav3.util.tensor import g_tensor_cache


SCHEMA_VERSION = 1
PAGE = 256
DEFAULT_MODEL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
DEFAULT_PLACEMENT = "GLM/glm5_2_placement_5gpu_f7_tensorp.yaml"
THRESHOLDS = {
    "min_generated_tokens": 256,
    "min_unique_token_ratio": 0.25,
    "max_dominant_token_fraction": 0.15,
    "max_identical_token_run": 4,
    "min_distinct_4": 0.85,
    "min_distinct_8": 0.90,
    "max_mean_nll_regression": 0.10,
    "max_median_abs_nll_delta": 0.25,
    "max_p95_abs_nll_delta": 1.50,
    "large_nll_regression": 2.0,
    "max_large_nll_regression_fraction": 0.02,
}
ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "PYTORCH_CUDA_ALLOC_CONF",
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
    "GLM_IDX_TOPK_KERNEL",
    "GLM_IDX_TOPK_BACKEND",
    "GLM_DECODE_SEGMENT_GRAPH",
    "GLM_DECODE_SEGMENT_GRAPH_SEGMENTED",
    "GLM_DSA_GATHER",
    "GLM_DSA_GATHER_MIN_CTX",
    "GLM_MLA_DECODE_EINSUM_FP16",
    "GLM_DSA_PREFILL_GATHER",
    "GLM_IDX_PREFILL_QUERY_TILE",
    "GLM_IDX_PREFILL_KEY_TILE",
    "GLM_MLA_LATENT_QSUB",
    "EXL3_GEMV_BSZ1",
    "GLM_IDX_RECONSTRUCT",
    "GLM_PREFILL_PIPELINE",
    "GLM_PREFILL_PIPELINE_GRAPH",
    "GLM_PREFILL_PIPELINE_SYNC_SEGMENT",
    "GLM_F9_NONSM120_TF32",
)


def parse_reserve(raw: str) -> float | list[float]:
    return [float(x) for x in raw.split(",")] if "," in raw else float(raw)


def round_page(tokens: int) -> int:
    return ((tokens + PAGE - 1) // PAGE) * PAGE


def tensor_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def distinct_ngram_ratio(token_ids: list[int], n: int) -> float:
    total = len(token_ids) - n + 1
    if total <= 0:
        return 0.0
    return len({tuple(token_ids[i : i + n]) for i in range(total)}) / total


def max_identical_run(token_ids: list[int]) -> int:
    best = 0
    current = 0
    previous = None
    for token in token_ids:
        current = current + 1 if token == previous else 1
        best = max(best, current)
        previous = token
    return best


def generation_metrics(token_ids: list[int], text: str) -> dict:
    counts = Counter(token_ids)
    count = len(token_ids)
    control_chars = sum(
        ord(char) < 32 and char not in "\n\r\t" for char in text
    )
    return {
        "tokens": count,
        "unique_tokens": len(counts),
        "unique_token_ratio": len(counts) / count if count else 0.0,
        "dominant_token_fraction": (
            counts.most_common(1)[0][1] / count if count else 1.0
        ),
        "max_identical_token_run": max_identical_run(token_ids),
        "distinct_4": distinct_ngram_ratio(token_ids, 4),
        "distinct_8": distinct_ngram_ratio(token_ids, 8),
        "nul_chars": text.count("\x00"),
        "replacement_chars": text.count("\ufffd"),
        "control_chars": control_chars,
    }


def evaluate_generation(metrics: dict, thresholds: dict = THRESHOLDS) -> dict:
    checks = {
        "enough_tokens": metrics["tokens"] >= thresholds["min_generated_tokens"],
        "unique_token_ratio": (
            metrics["unique_token_ratio"] >= thresholds["min_unique_token_ratio"]
        ),
        "dominant_token_fraction": (
            metrics["dominant_token_fraction"]
            <= thresholds["max_dominant_token_fraction"]
        ),
        "identical_token_run": (
            metrics["max_identical_token_run"]
            <= thresholds["max_identical_token_run"]
        ),
        "distinct_4": metrics["distinct_4"] >= thresholds["min_distinct_4"],
        "distinct_8": metrics["distinct_8"] >= thresholds["min_distinct_8"],
        "text_controls": (
            metrics["nul_chars"] == 0
            and metrics["replacement_chars"] == 0
            and metrics["control_chars"] == 0
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = math.ceil(q * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def compare_artifacts(reference: dict, candidate: dict) -> dict:
    fixture_keys = ("model_dir", "context_tokens", "teacher_tokens")
    fixture_match = all(reference[key] == candidate[key] for key in fixture_keys)
    fixture_match = fixture_match and all(
        reference["fixture"][key] == candidate["fixture"][key]
        for key in ("corpus", "prompt_sha256", "teacher_target_sha256")
    )
    reference_nll = reference["teacher_forced"]["token_nll"]
    candidate_nll = candidate["teacher_forced"]["token_nll"]
    lengths_match = len(reference_nll) == len(candidate_nll) > 0
    finite = lengths_match and all(
        math.isfinite(value) for value in reference_nll + candidate_nll
    )
    if lengths_match:
        regressions = [c - r for r, c in zip(reference_nll, candidate_nll)]
        abs_delta = [abs(value) for value in regressions]
        mean_regression = statistics.fmean(regressions)
        median_abs_delta = statistics.median(abs_delta)
        p95_abs_delta = percentile(abs_delta, 0.95)
        large_fraction = sum(
            value > THRESHOLDS["large_nll_regression"] for value in regressions
        ) / len(regressions)
    else:
        regressions = []
        mean_regression = median_abs_delta = p95_abs_delta = large_fraction = float("inf")

    generation_gate = evaluate_generation(candidate["generation"]["metrics"])
    reference_is_faithful = (
        reference.get("role") == "reference"
        and reference["environment"].get("GLM_IDX_TOPK_BACKEND", "exl") == "exl"
        and reference["environment"].get("GLM_DECODE_SEGMENT_GRAPH", "0") == "0"
    )
    checks = {
        "fixture_match": fixture_match,
        "reference_is_faithful_eager_exl": reference_is_faithful,
        "teacher_length_match": lengths_match,
        "teacher_nll_finite": finite,
        "generation_gate": generation_gate["passed"],
        "mean_nll_regression": (
            mean_regression <= THRESHOLDS["max_mean_nll_regression"]
        ),
        "median_abs_nll_delta": (
            median_abs_delta <= THRESHOLDS["max_median_abs_nll_delta"]
        ),
        "p95_abs_nll_delta": (
            p95_abs_delta <= THRESHOLDS["max_p95_abs_nll_delta"]
        ),
        "large_nll_regression_fraction": (
            large_fraction <= THRESHOLDS["max_large_nll_regression_fraction"]
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "generation_gate": generation_gate,
        "mean_nll_regression": mean_regression,
        "perplexity_ratio": math.exp(mean_regression) if math.isfinite(mean_regression) else float("inf"),
        "median_abs_nll_delta": median_abs_delta,
        "p95_abs_nll_delta": p95_abs_delta,
        "large_nll_regression_fraction": large_fraction,
        "large_nll_regression_threshold": THRESHOLDS["large_nll_regression"],
        "teacher_tokens_compared": len(regressions),
        "thresholds": THRESHOLDS,
    }


def load_corpus_ids(tokenizer: Tokenizer) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row for row in dataset["text"] if row.strip())
    return tokenizer.encode(text, encode_special_tokens=True)[0].contiguous().long()


def configure_sparse_modules(model: Model) -> None:
    os.environ["GLM_DSA_SPARSE"] = "1"
    extend = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for module in model:
        if not isinstance(module, MLA):
            continue
        capability = torch.cuda.get_device_capability(module.device)
        sm120 = capability[0] * 10 + capability[1] >= 120
        module._b12x_latent_wanted = sm120
        module._b12x_extend_wanted = extend and sm120


def reset_runtime_state(model: Model) -> None:
    g_tensor_cache.drop_all()
    for name in list(vars(model)):
        if name.startswith("_prefill_graph_seg_") or name.startswith("_ls_graph_"):
            delattr(model, name)
    for module in model:
        begin_sequence = getattr(module, "_glm_begin_sequence", None)
        if begin_sequence is not None:
            begin_sequence()
        if hasattr(module, "_segment_graph_active"):
            module._segment_graph_active = False
        if hasattr(module, "_prefill_graph_active"):
            module._prefill_graph_active = False


@torch.inference_mode()
def run_generation(
    model: Model,
    tokenizer: Tokenizer,
    cache: Cache,
    prompt_ids: torch.Tensor,
    generated_tokens: int,
    max_chunk: int,
    warm_tokens: int,
) -> dict:
    if generated_tokens == 0:
        metrics = generation_metrics([], "")
        return {
            "token_ids": [],
            "text": "",
            "metrics": metrics,
            "gate": evaluate_generation(metrics),
            "prefill_seconds": None,
            "prefill_tokens_per_second": None,
            "decode_timed_tokens": 0,
            "decode_seconds": 0.0,
            "decode_tokens_per_second": None,
            "warm_tokens": warm_tokens,
        }
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=max_chunk,
    )
    job = Job(
        input_ids=prompt_ids,
        max_new_tokens=generated_tokens + 1,
        sampler=GreedySampler(),
    )
    generator.enqueue(job)
    ids = []
    timed = []
    prefill_time = None
    while generator.num_remaining_jobs():
        start = time.perf_counter()
        results = generator.iterate()
        elapsed = time.perf_counter() - start
        iteration_ids = []
        for result in results:
            if result.get("stage") != "streaming":
                continue
            token_ids = result.get("token_ids")
            if token_ids is not None:
                iteration_ids.extend(token_ids.reshape(-1).tolist())
            if result.get("eos"):
                prefill_time = result.get("time_prefill")
        if iteration_ids:
            previous = len(ids)
            ids.extend(iteration_ids)
            if previous >= warm_tokens:
                timed.extend([elapsed / len(iteration_ids)] * len(iteration_ids))
    ids = ids[:generated_tokens]
    text = tokenizer.decode(torch.tensor(ids, dtype=torch.long)) if ids else ""
    timed_wall = sum(timed)
    return {
        "token_ids": ids,
        "text": text,
        "metrics": generation_metrics(ids, text),
        "gate": evaluate_generation(generation_metrics(ids, text)),
        "prefill_seconds": prefill_time,
        "prefill_tokens_per_second": (
            prompt_ids.shape[1] / prefill_time if prefill_time else None
        ),
        "decode_timed_tokens": len(timed),
        "decode_seconds": timed_wall,
        "decode_tokens_per_second": len(timed) / timed_wall if timed_wall else None,
        "warm_tokens": warm_tokens,
    }


def make_block_table(cache_tokens: int) -> torch.Tensor:
    return torch.arange(cache_tokens // PAGE, dtype=torch.int32).view(1, -1)


@torch.inference_mode()
def prefill_teacher_context(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    prompt_ids: torch.Tensor,
    max_chunk: int,
) -> None:
    prompt_end = prompt_ids.shape[1] - 1
    chunks = []
    params_list = []
    for start in range(0, prompt_end, max_chunk):
        end = min(start + max_chunk, prompt_end)
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([start], dtype=torch.int32),
        }
        apply_minimax_m3_env_params(params)
        chunks.append(prompt_ids[:, start:end].contiguous())
        params_list.append(params)
    if os.environ.get("GLM_PREFILL_PIPELINE", "0") == "1" and model.loaded_segmented:
        model.prefill_pipeline(chunks, params_list)
    else:
        for chunk, params in zip(chunks, params_list):
            model.prefill(chunk, params)


@torch.inference_mode()
def run_teacher_forced(
    model: Model,
    tokenizer: Tokenizer,
    cache: Cache,
    corpus_ids: torch.Tensor,
    context_tokens: int,
    teacher_tokens: int,
    max_chunk: int,
    cache_tokens: int,
) -> dict:
    reset_runtime_state(model)
    block_table = make_block_table(cache_tokens)
    prompt_ids = corpus_ids[:context_tokens].unsqueeze(0)
    prefill_start = time.perf_counter()
    prefill_teacher_context(model, cache, block_table, prompt_ids, max_chunk)
    prefill_seconds = time.perf_counter() - prefill_start

    nll = []
    argmax_ids = []
    targets = []
    decode_start = time.perf_counter()
    vocab_size = tokenizer.actual_vocab_size
    for step in range(teacher_tokens):
        input_token = int(corpus_ids[context_tokens - 1 + step].item())
        target_token = int(corpus_ids[context_tokens + step].item())
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor(
                [context_tokens - 1 + step], dtype=torch.int32
            ),
            "last_tokens_only": 1,
        }
        apply_minimax_m3_env_params(params)
        logits = model.forward(
            torch.tensor([[input_token]], dtype=torch.long), params
        )[:, -1, :]
        target = torch.tensor([target_token], dtype=torch.long, device=logits.device)
        log_probability = compute_target_log_probs(logits, target, vocab_size)
        nll.append(float(-log_probability.item()))
        argmax_ids.append(int(logits.argmax(dim=-1).item()))
        targets.append(target_token)
    decode_seconds = time.perf_counter() - decode_start
    mean_nll = statistics.fmean(nll)
    return {
        "token_nll": nll,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "argmax_ids": argmax_ids,
        "target_ids": targets,
        "top1_target_fraction": sum(
            argmax == target for argmax, target in zip(argmax_ids, targets)
        ) / len(targets),
        "prefill_seconds": prefill_seconds,
        "prefill_tokens_per_second": (context_tokens - 1) / prefill_seconds,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": teacher_tokens / decode_seconds,
    }


def atomic_json_dump(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def capture(args) -> int:
    if args.teacher_repeats < 1:
        raise ValueError("--teacher-repeats must be at least 1")
    if args.role == "reference":
        if os.environ.get("GLM_IDX_TOPK_BACKEND", "exl") != "exl":
            raise RuntimeError("R2 reference requires GLM_IDX_TOPK_BACKEND=exl")
        if os.environ.get("GLM_DECODE_SEGMENT_GRAPH", "0") != "0":
            raise RuntimeError("R2 faithful reference requires GLM_DECODE_SEGMENT_GRAPH=0")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_tokens = round_page(
        args.context_tokens + max(args.generated_tokens, args.teacher_tokens) + PAGE
    )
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

    generation = run_generation(
        model,
        tokenizer,
        cache,
        prompt_ids,
        args.generated_tokens,
        args.max_chunk,
        args.warm_tokens,
    )
    oracle_dir = os.environ.get("GLM_IDX_TOPK_ORACLE_DIR")
    teacher_oracle_dir = None
    if oracle_dir:
        teacher_oracle_dir = str(Path(oracle_dir) / "teacher_forced")
        os.environ["GLM_IDX_TOPK_ORACLE_DIR"] = teacher_oracle_dir
        print(
            f"[R2] generation oracle complete at {oracle_dir}; "
            f"teacher-forced oracle will use {teacher_oracle_dir}",
            flush=True,
        )
    teacher_forced_runs = []
    try:
        for _ in range(args.teacher_repeats):
            teacher_forced_runs.append(run_teacher_forced(
                model,
                tokenizer,
                cache,
                corpus_ids,
                args.context_tokens,
                args.teacher_tokens,
                args.max_chunk,
                cache_tokens,
            ))
    finally:
        if oracle_dir:
            os.environ["GLM_IDX_TOPK_ORACLE_DIR"] = oracle_dir
    teacher_forced = teacher_forced_runs[-1]
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "role": args.role,
        "model_dir": str(Path(args.model_dir).resolve()),
        "placement_yaml": args.placement_yaml,
        "reserve": reserve,
        "tensor_p": args.tensor_p,
        "tp_backend": args.tp_backend,
        "context_tokens": args.context_tokens,
        "generated_tokens": args.generated_tokens,
        "teacher_tokens": args.teacher_tokens,
        "teacher_repeats": args.teacher_repeats,
        "max_chunk": args.max_chunk,
        "cache_tokens": cache_tokens,
        "load_seconds": load_seconds,
        "environment": {key: os.environ.get(key, "0") for key in ENV_KEYS},
        "generation_oracle_dir": oracle_dir,
        "teacher_oracle_dir": teacher_oracle_dir,
        "hardware": [
            {
                "logical_device": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
            }
            for index in range(torch.cuda.device_count())
        ],
        "fixture": {
            "corpus": "wikitext-2-raw-v1/test/nonempty-rows-double-newline",
            "prompt_sha256": tensor_hash(corpus_ids[: args.context_tokens]),
            "teacher_target_sha256": tensor_hash(
                corpus_ids[
                    args.context_tokens : args.context_tokens + args.teacher_tokens
                ]
            ),
        },
        "thresholds": THRESHOLDS,
        "generation": generation,
        "teacher_forced": teacher_forced,
        "teacher_forced_runs": teacher_forced_runs,
    }
    atomic_json_dump(artifact, args.output)
    print(
        f"R2 CAPTURE role={args.role} generation_passed={generation['gate']['passed']} "
        f"tokens={generation['metrics']['tokens']} distinct4={generation['metrics']['distinct_4']:.4f} "
        f"distinct8={generation['metrics']['distinct_8']:.4f} "
        f"mean_nll={teacher_forced['mean_nll']:.6f} ppl={teacher_forced['perplexity']:.6f}"
    )
    generation_prefill = generation["prefill_tokens_per_second"]
    generation_decode = generation["decode_tokens_per_second"]
    generation_prefill_text = "n/a" if generation_prefill is None else f"{generation_prefill:.1f} tok/s"
    generation_decode_text = "n/a" if generation_decode is None else f"{generation_decode:.2f} tok/s"
    print(
        f"prefill={generation_prefill_text} decode={generation_decode_text} "
        f"teacher_prefill={teacher_forced['prefill_tokens_per_second']:.1f} tok/s "
        f"teacher_decode={teacher_forced['decode_tokens_per_second']:.2f} tok/s"
    )
    print(f"artifact={args.output}")
    if len(teacher_forced_runs) > 1:
        for index, teacher_run in enumerate(teacher_forced_runs, 1):
            print(
                f"teacher_repeat={index} mean_nll={teacher_run['mean_nll']:.6f} "
                f"prefill={teacher_run['prefill_tokens_per_second']:.1f} tok/s "
                f"decode={teacher_run['decode_tokens_per_second']:.2f} tok/s"
            )
    try:
        model.unload()
    except Exception:
        pass
    return 0 if generation["gate"]["passed"] else 1


def compare(args) -> int:
    reference = json.loads(args.reference.read_text())
    candidate = json.loads(args.candidate.read_text())
    result = compare_artifacts(reference, candidate)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output:
        atomic_json_dump(result, args.output)
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GLM R2 objective sparse quality gate")
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("--role", choices=("reference", "candidate"), required=True)
    capture_parser.add_argument("--output", type=Path, required=True)
    capture_parser.add_argument("-m", "--model-dir", default=DEFAULT_MODEL)
    capture_parser.add_argument("--context-tokens", type=int, default=32768)
    capture_parser.add_argument("--generated-tokens", type=int, default=256)
    capture_parser.add_argument("--teacher-tokens", type=int, default=256)
    capture_parser.add_argument("--teacher-repeats", type=int, default=1)
    capture_parser.add_argument("--warm-tokens", type=int, default=4)
    capture_parser.add_argument("--max-chunk", type=int, default=2048)
    capture_parser.add_argument("--reserve", default="8,8,4,1.5,2")
    capture_parser.add_argument("--placement-yaml", default=DEFAULT_PLACEMENT)
    capture_parser.add_argument("--tensor-p", action="store_true")
    capture_parser.add_argument(
        "--tp-backend", choices=("native", "nccl", "b12x_oneshot"), default="native"
    )

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("reference", type=Path)
    compare_parser.add_argument("candidate", type=Path)
    compare_parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return capture(args) if args.command == "capture" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
