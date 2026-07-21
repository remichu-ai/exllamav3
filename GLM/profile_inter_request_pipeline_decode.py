#!/usr/bin/env python3
"""Phase-0 gate for GLM-5.2 inter-request pipeline decode.

This probe does not implement the pipeline scheduler. It measures whether the
current eight-stage layer-split path has enough overlap headroom to fund that
implementation. The authoritative speed rows are clean B1 and current batched
B4 runs. Separate synchronized host/stage rows provide attribution without
contaminating those clean measurements.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import types
from typing import Any


PROD_MODEL = (
    "/mnt/nvme2n1/gallama2/models/"
    "GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
)
PROD_YAML = "GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml"
EXPECTED_SPLIT = (25, 23, 7, 5, 5, 5, 5, 3)
TASK_KINDS = ("code", "creative")


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[max(0, index)]


def token_stats(token_ids: list[int]) -> dict[str, Any]:
    max_run = 0
    run = 0
    previous = None
    for token_id in token_ids:
        run = run + 1 if token_id == previous else 1
        previous = token_id
        max_run = max(max_run, run)
    payload = json.dumps(token_ids, separators=(",", ":")).encode()
    return {
        "tokens": len(token_ids),
        "unique": len(set(token_ids)),
        "max_run": max_run,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def calculate_gate(
    *,
    batch_size: int,
    stage_sum_ms: float,
    bottleneck_ms: float,
    serial_host_ms: float,
    gil_host_ms: float,
    matched_b4_tok_s: float,
    accounting_fraction: float,
) -> dict[str, Any]:
    wave_ms = stage_sum_ms + (batch_size - 1) * bottleneck_ms + serial_host_ms
    projected_tok_s = batch_size * 1000.0 / wave_ms
    persistent_ceiling_tok_s = min(
        1000.0 / bottleneck_ms,
        batch_size * 1000.0 / stage_sum_ms,
    )
    host_ceiling_tok_s = 1000.0 / gil_host_ms
    projection_gate = projected_tok_s >= 45.0
    matched_gate = projected_tok_s >= 1.5 * matched_b4_tok_s
    host_gate = host_ceiling_tok_s >= 1.3 * projected_tok_s
    accounting_gate = accounting_fraction >= 0.90
    return {
        "wave_ms": wave_ms,
        "projected_finite_b4_tok_s": projected_tok_s,
        "projected_persistent_tok_s": persistent_ceiling_tok_s,
        "host_ceiling_tok_s": host_ceiling_tok_s,
        "projection_at_least_45": projection_gate,
        "projection_at_least_1p5x_matched_b4": matched_gate,
        "host_ceiling_at_least_1p3x_projection": host_gate,
        "stage_accounting_at_least_90pct": accounting_gate,
        "pass": projection_gate and matched_gate and host_gate and accounting_gate,
    }


def validate_segment_layout(model) -> dict[str, Any]:
    segments = []
    runtime_module_devices = []
    modules_match = True
    for index, segment in enumerate(model.segments):
        expected_device = segment.devices[0] if len(segment.devices) == 1 else None
        for module, _instance, module_index in (
            segment.fwd_modules + segment.epilog_fwd_modules
        ):
            device = getattr(module, "device", None)
            device_index = getattr(device, "index", None)
            placement_checked = type(module).__name__ != "Embedding"
            runtime_module_devices.append({
                "segment": index,
                "module_index": module_index,
                "module": type(module).__name__,
                "device": str(device),
                "placement_checked": placement_checked,
            })
            if placement_checked:
                modules_match = modules_match and device_index == expected_device
        segments.append({
            "name": segment.name,
            "kind": segment.kind,
            "devices": list(segment.devices),
            "layers": list(segment.layer_range),
            "epilog": bool(segment.epilog_fwd_modules),
        })
    actual_split = tuple(end - start for start, end in (
        segment.layer_range for segment in model.segments
    ))
    actual_devices = tuple(
        segment.devices[0] if len(segment.devices) == 1 else None
        for segment in model.segments
    )
    epilog_owners = [
        index for index, segment in enumerate(model.segments)
        if segment.epilog_fwd_modules
    ]
    passed = (
        len(model.segments) == 8
        and all(segment.kind == "ls" for segment in model.segments)
        and actual_split == EXPECTED_SPLIT
        and actual_devices == tuple(range(8))
        and epilog_owners == [0]
        and modules_match
    )
    return {
        "segments": segments,
        "actual_split": list(actual_split),
        "expected_split": list(EXPECTED_SPLIT),
        "actual_devices": list(actual_devices),
        "epilog_owners": epilog_owners,
        "runtime_module_devices": runtime_module_devices,
        "runtime_modules_match": modules_match,
        "pass": passed,
    }


def nvidia_smi_snapshot() -> list[dict[str, Any]]:
    command = (
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    )
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    rows = []
    for line in completed.stdout.splitlines():
        index, name, uuid, total, used, free = (
            value.strip() for value in line.split(",", 5)
        )
        rows.append({
            "physical_index": int(index),
            "name": name,
            "uuid": uuid,
            "total_mib": int(total),
            "used_mib": int(used),
            "free_mib": int(free),
        })
    return rows


def build_task_prompt_ids(tokenizer, target_len: int, kind: str, variant: int):
    """Build distinct prompt bodies while preserving the fixed task tail."""
    import torch
    from GLM.bench_step3_decode_vs_ctx import (
        CODE_QUESTION,
        CREATIVE_QUESTION,
        _load_code_corpus,
        _load_natural_corpus,
    )

    if kind not in TASK_KINDS:
        raise ValueError(f"unknown task kind {kind!r}")
    if variant < 0:
        raise ValueError("variant must be non-negative")
    corpus = _load_code_corpus() if kind == "code" else _load_natural_corpus()
    question = CODE_QUESTION if kind == "code" else CREATIVE_QUESTION
    corpus_ids = tokenizer.encode(corpus, encode_special_tokens=True)[0]
    question_ids = tokenizer.encode(question, encode_special_tokens=True)[0]
    body_len = target_len - question_ids.numel()
    if body_len <= 0:
        raise ValueError("task question does not fit in target context")
    offset = variant * 8192
    required = offset + body_len
    if corpus_ids.numel() < required:
        corpus_ids = corpus_ids.repeat(1 + required // corpus_ids.numel())
    body = corpus_ids[offset:offset + body_len]
    return torch.cat((body, question_ids)).unsqueeze(0).contiguous()


def _sync_devices(torch_module, devices: list[int]) -> None:
    for device in devices:
        torch_module.cuda.synchronize(device)


class SegmentedDecodeProfiler:
    """Instance-local instrumentation for the existing LS decode path."""

    def __init__(self, model, torch_module):
        self.model = model
        self.torch = torch_module
        self.mode = "off"
        self.host_records: list[dict[str, Any]] = []
        self.stage_records: list[dict[str, Any]] = []
        self._original_forward_segmented = model.forward_segmented
        self._original_forward_ls = model.forward_ls
        self._active_host_record: dict[str, Any] | None = None
        self._host_scope = ""
        self._segment_labels = {
            id(segment.fwd_modules): f"stage{index}:{segment.name}"
            for index, segment in enumerate(model.segments)
        }
        for index, segment in enumerate(model.segments):
            if segment.epilog_fwd_modules:
                self._segment_labels[id(segment.epilog_fwd_modules)] = (
                    f"epilog:stage{index}:{segment.name}"
                )
        self._event_pairs: dict[tuple[str, int], tuple[Any, Any]] = {}
        self._install()

    def _install(self) -> None:
        profiler = self

        def forward_ls_wrapper(this, x, params, fwd_modules=None):
            label = profiler._segment_labels.get(id(fwd_modules), "unknown")
            if profiler._active_host_record is None:
                return profiler._original_forward_ls(
                    x, params, fwd_modules=fwd_modules
                )
            start_wall = time.perf_counter()
            start_cpu = time.thread_time()
            result = profiler._original_forward_ls(
                x, params, fwd_modules=fwd_modules
            )
            profiler._active_host_record["launch_spans"].append({
                "label": label,
                "wall_ms": (time.perf_counter() - start_wall) * 1000.0,
                "thread_cpu_ms": (time.thread_time() - start_cpu) * 1000.0,
            })
            return result

        def forward_segmented_wrapper(this, x, params):
            is_decode = x.ndim >= 2 and x.shape[1] == 1
            is_b1_decode = is_decode and x.shape[0] == 1
            if not is_decode or profiler.mode == "off":
                return profiler._original_forward_segmented(x, params)
            if profiler.mode == "host":
                return profiler._run_host_scoped(x, params)
            if profiler.mode == "stages":
                if not is_b1_decode:
                    raise RuntimeError("isolated stage timing requires B1 decode")
                return profiler._run_stages(x, params)
            raise RuntimeError(f"unknown profiler mode {profiler.mode!r}")

        self._host_forward_ls = types.MethodType(
            forward_ls_wrapper, self.model
        )
        self.model.forward_segmented = types.MethodType(
            forward_segmented_wrapper, self.model
        )

    def close(self) -> None:
        self.model.forward_ls = self._original_forward_ls
        self.model.forward_segmented = self._original_forward_segmented

    def set_mode(self, name: str, scope: str = "") -> None:
        if name not in ("off", "host", "stages"):
            raise ValueError(f"invalid profile mode {name!r}")
        self.mode = name
        self._host_scope = scope

    def _run_host_scoped(self, x, params):
        batch_size = x.shape[0]
        if self._host_scope.startswith("code-B1") and batch_size == 1:
            return self._run_host_code_b1(x, params)
        if self._host_scope.startswith("creative-B1") and batch_size == 1:
            return self._run_host_creative_b1(x, params)
        return self._run_host(x, params)

    # Named frames let out-of-process py-spy samples distinguish the required
    # B1 fixtures without injecting callbacks into the model process.
    def _run_host_code_b1(self, x, params):
        return self._run_host(x, params)

    def _run_host_creative_b1(self, x, params):
        return self._run_host(x, params)

    def _run_host(self, x, params):
        devices = list(self.model.active_devices)
        _sync_devices(self.torch, devices)
        record = {"launch_spans": []}
        self._active_host_record = record
        start_wall = time.perf_counter()
        start_cpu = time.thread_time()
        self.model.forward_ls = self._host_forward_ls
        try:
            result = self._original_forward_segmented(x, params)
        finally:
            self.model.forward_ls = self._original_forward_ls
            record["launch_return_wall_ms"] = (
                time.perf_counter() - start_wall
            ) * 1000.0
            record["thread_cpu_ms"] = (
                time.thread_time() - start_cpu
            ) * 1000.0
            self._active_host_record = None
        _sync_devices(self.torch, devices)
        record["synchronized_forward_wall_ms"] = (
            time.perf_counter() - start_wall
        ) * 1000.0
        record["launch_span_wall_ms"] = sum(
            span["wall_ms"] for span in record["launch_spans"]
        )
        record["launch_span_thread_cpu_ms"] = sum(
            span["thread_cpu_ms"] for span in record["launch_spans"]
        )
        self.host_records.append(record)
        return result

    def _events(self, label: str, device: int):
        key = (label, device)
        pair = self._event_pairs.get(key)
        if pair is None:
            with self.torch.cuda.device(device):
                pair = (
                    self.torch.cuda.Event(enable_timing=True),
                    self.torch.cuda.Event(enable_timing=True),
                )
            self._event_pairs[key] = pair
        return pair

    def _time_cuda_operation(self, label: str, device: int, operation):
        start_event, end_event = self._events(label, device)
        self.torch.cuda.synchronize(device)
        start_wall = time.perf_counter()
        start_cpu = time.thread_time()
        with self.torch.cuda.device(device):
            start_event.record(self.torch.cuda.current_stream(device))
        result = operation()
        with self.torch.cuda.device(device):
            end_event.record(self.torch.cuda.current_stream(device))
        self.torch.cuda.synchronize(device)
        return result, {
            "label": label,
            "device": device,
            "gpu_ms": start_event.elapsed_time(end_event),
            "wall_ms": (time.perf_counter() - start_wall) * 1000.0,
            "thread_cpu_ms": (time.thread_time() - start_cpu) * 1000.0,
        }

    def _run_stages(self, x, params):
        if any(segment.kind != "ls" for segment in self.model.segments):
            raise RuntimeError("stage profiler supports the Phase-0 LS topology only")
        devices = list(self.model.active_devices)
        _sync_devices(self.torch, devices)
        full_start = time.perf_counter()
        operations = []
        for index, segment in enumerate(self.model.segments):
            device = segment.devices[0]
            if x.device.type == "cuda" and x.device.index != device:
                source_device = x.device.index

                def transfer(segment=segment, x=x):
                    return self.model._transfer_to_ls_segment(
                        segment, x, "GLM_DECODE_SEGMENT_GRAPH_PINNED_XFER"
                    )

                x, timing = self._time_cuda_operation(
                    f"transfer{index - 1}_to_{index}", device, transfer
                )
                timing["source_device"] = source_device
                timing["kind"] = "transfer"
                operations.append(timing)

            def stage_forward(segment=segment, x=x):
                return self._original_forward_ls(
                    x, params, fwd_modules=segment.fwd_modules
                )

            x, timing = self._time_cuda_operation(
                f"stage{index}:{segment.name}", device, stage_forward
            )
            timing["kind"] = "stage"
            operations.append(timing)

        remote_epilog = next(
            (segment for segment in self.model.segments if segment.epilog_fwd_modules),
            None,
        )
        if remote_epilog is not None:
            device = remote_epilog.devices[0]

            def epilog_forward():
                return self._original_forward_ls(
                    x, params, fwd_modules=remote_epilog.epilog_fwd_modules
                )

            x, timing = self._time_cuda_operation(
                f"epilog:stage0:{remote_epilog.name}", device, epilog_forward
            )
            timing["kind"] = "epilog_with_return"
            timing["source_device"] = self.model.segments[-1].devices[0]
            operations.append(timing)
        _sync_devices(self.torch, devices)
        self.stage_records.append({
            "full_wall_ms": (time.perf_counter() - full_start) * 1000.0,
            "operations": operations,
        })
        return x


def summarize_host_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    span_labels: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for span in record["launch_spans"]:
            span_labels[span["label"]].append(span["wall_ms"])
    return {
        "samples": len(records),
        "synchronized_forward_wall_ms": mean([
            record["synchronized_forward_wall_ms"] for record in records
        ]),
        "launch_return_wall_ms": mean([
            record["launch_return_wall_ms"] for record in records
        ]),
        "thread_cpu_ms": mean([
            record["thread_cpu_ms"] for record in records
        ]),
        "launch_span_wall_ms": mean([
            record["launch_span_wall_ms"] for record in records
        ]),
        "launch_span_thread_cpu_ms": mean([
            record["launch_span_thread_cpu_ms"] for record in records
        ]),
        "launch_spans_ms": {
            label: mean(values) for label, values in span_labels.items()
        },
    }


def summarize_stage_records(
    records: list[dict[str, Any]], gil_host_ms: float | None = None
):
    operations: dict[str, dict[str, Any]] = {}
    for record in records:
        for operation in record["operations"]:
            target = operations.setdefault(operation["label"], {
                "device": operation["device"],
                "kind": operation["kind"],
                "wall_ms": [],
                "gpu_ms": [],
                "thread_cpu_ms": [],
            })
            for key in ("wall_ms", "gpu_ms", "thread_cpu_ms"):
                target[key].append(operation[key])
    summarized = {
        label: {
            "device": values["device"],
            "kind": values["kind"],
            "wall_ms": mean(values["wall_ms"]),
            "gpu_ms": mean(values["gpu_ms"]),
            "thread_cpu_ms": mean(values["thread_cpu_ms"]),
            "p95_wall_ms": percentile(values["wall_ms"], 0.95),
        }
        for label, values in operations.items()
    }
    resources = {}
    for index in range(8):
        stage = next(
            value for label, value in summarized.items()
            if label.startswith(f"stage{index}:")
        )
        transfer = summarized.get(f"transfer{index - 1}_to_{index}")
        resources[f"cuda:{index}"] = stage["wall_ms"] + (
            transfer["wall_ms"] if transfer else 0.0
        )
    epilog = next(
        value for label, value in summarized.items()
        if label.startswith("epilog:")
    )
    resources["cuda:0"] += epilog["wall_ms"]
    full_wall_ms = mean([record["full_wall_ms"] for record in records])
    stage_sum_ms = sum(resources.values())
    bottleneck_name, gpu_bottleneck_ms = max(
        resources.items(), key=lambda item: item[1]
    )
    if gil_host_ms is not None and gil_host_ms > gpu_bottleneck_ms:
        bottleneck_name = "host"
    bottleneck_ms = max(gpu_bottleneck_ms, gil_host_ms or 0.0)
    return {
        "samples": len(records),
        "operations": summarized,
        "physical_resources_ms": resources,
        "stage_sum_ms": stage_sum_ms,
        "isolated_full_wall_ms": full_wall_ms,
        "accounting_fraction": stage_sum_ms / full_wall_ms,
        "gpu_bottleneck_ms": gpu_bottleneck_ms,
        "bottleneck_name": bottleneck_name,
        "bottleneck_ms": bottleneck_ms,
    }


def measure_phase(
    generator,
    prompts,
    *,
    label: str,
    warm: int,
    measured: int,
    profiler: SegmentedDecodeProfiler,
    profile_mode: str = "off",
) -> dict[str, Any]:
    from exllamav3 import Job
    from exllamav3.generator.sampler import GreedySampler

    profiler.set_mode(profile_mode, label)
    profile_record_start = len(profiler.host_records)
    jobs = [
        Job(
            input_ids=prompt.clone(),
            max_new_tokens=warm + measured + 4,
            sampler=GreedySampler(),
        )
        for prompt in prompts
    ]
    job_rows = {id(job): row for row, job in enumerate(jobs)}
    generated = {row: [] for row in range(len(jobs))}
    first_stream = {}
    completion = {}
    enqueue_time = time.perf_counter()
    for job in jobs:
        generator.enqueue(job)

    measured_steps = []
    profile_samples = []
    host_record_indices = []
    stage_record_indices = []
    full_steps = 0
    while generator.num_remaining_jobs():
        host_before = len(profiler.host_records)
        stage_before = len(profiler.stage_records)
        start = time.perf_counter()
        results = generator.iterate()
        elapsed = time.perf_counter() - start
        streamed_rows = set()
        for result in results:
            if result.get("stage") != "streaming":
                continue
            token_ids = result.get("token_ids")
            if token_ids is None or not token_ids.numel():
                continue
            row = job_rows.get(id(result.get("job")))
            if row is None:
                continue
            streamed_rows.add(row)
            first_stream.setdefault(row, time.perf_counter())
            generated[row].extend(int(value) for value in token_ids.flatten())
            if result.get("eos"):
                completion[row] = {
                    key: result.get(key)
                    for key in ("time_prefill", "time_generate", "eos_reason")
                }
        if len(streamed_rows) != len(jobs):
            continue
        full_steps += 1
        if warm < full_steps <= warm + measured:
            measured_steps.append(elapsed)
            if len(profiler.host_records) > host_before:
                record = profiler.host_records[-1]
                host_record_indices.append(len(profiler.host_records) - 1)
                profile_samples.append({
                    "iterate_wall_ms": elapsed * 1000.0,
                    "forward_sync_wall_ms": record[
                        "synchronized_forward_wall_ms"
                    ],
                    "serial_host_ms": max(
                        0.0,
                        elapsed * 1000.0
                        - record["synchronized_forward_wall_ms"],
                    ),
                })
            elif len(profiler.stage_records) > stage_before:
                stage_record_indices.append(len(profiler.stage_records) - 1)
                profile_samples.append({
                    "iterate_wall_ms": elapsed * 1000.0,
                    "stage_full_wall_ms": profiler.stage_records[-1][
                        "full_wall_ms"
                    ],
                })

    profiler.set_mode("off")
    if len(measured_steps) != measured:
        raise RuntimeError(
            f"{label}: expected {measured} full-batch measured steps, "
            f"got {len(measured_steps)}"
        )
    decode_wall = sum(measured_steps)
    batch_size = len(jobs)
    aggregate_decode = batch_size * measured / decode_wall
    ttft_s = {
        row: first_stream[row] - enqueue_time for row in range(batch_size)
    }
    stats = {row: token_stats(tokens) for row, tokens in generated.items()}
    quality_pass = all(
        value["max_run"] == 1
        and value["unique"] >= max(1, math.ceil(value["tokens"] / 4))
        for value in stats.values()
    )
    return {
        "label": label,
        "profile_mode": profile_mode,
        "batch_size": batch_size,
        "warm_steps": warm,
        "measured_steps": measured,
        "decode_wall_s": decode_wall,
        "decode_step_mean_ms": mean(measured_steps) * 1000.0,
        "decode_step_p95_ms": percentile(measured_steps, 0.95) * 1000.0,
        "aggregate_decode_tok_s": aggregate_decode,
        "per_request_decode_tok_s": aggregate_decode / batch_size,
        "ttft_ms": {row: value * 1000.0 for row, value in ttft_s.items()},
        "prefill_tok_s": {
            row: prompts[row].shape[1] / ttft_s[row] for row in range(batch_size)
        },
        "aggregate_prefill_tok_s": (
            sum(prompt.shape[1] for prompt in prompts) / max(ttft_s.values())
        ),
        "prompt_tokens": [prompt.shape[1] for prompt in prompts],
        "token_stats": stats,
        "token_heads": {row: tokens[:12] for row, tokens in generated.items()},
        "completion": completion,
        "quality_auto_pass": quality_pass,
        "profile_samples": profile_samples,
        "host_record_indices": host_record_indices,
        "stage_record_indices": stage_record_indices,
        "generated": generated,
        "profile_total_calls": len(profiler.host_records) - profile_record_start,
    }


def memory_snapshot(torch_module) -> dict[str, Any]:
    snapshot = {}
    for device in range(torch_module.cuda.device_count()):
        free_bytes, total_bytes = torch_module.cuda.mem_get_info(device)
        snapshot[str(device)] = {
            "name": torch_module.cuda.get_device_name(device),
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "allocated_bytes": torch_module.cuda.memory_allocated(device),
            "reserved_bytes": torch_module.cuda.memory_reserved(device),
        }
    return snapshot


def print_phase(result, tokenizer) -> None:
    import torch

    print(
        f"[{result['label']}] prefill={result['aggregate_prefill_tok_s']:.1f} "
        f"tok/s ttft_ms={result['ttft_ms']} "
        f"decode={result['aggregate_decode_tok_s']:.2f} tok/s "
        f"({result['decode_step_mean_ms']:.3f} ms/step) "
        f"quality_auto={result['quality_auto_pass']}",
        flush=True,
    )
    for row, token_ids in result["generated"].items():
        excerpt = tokenizer.decode(
            torch.tensor(token_ids, dtype=torch.long)
        ).replace("\n", "\\n")[:240]
        print(
            f"[{result['label']}] row={row} "
            f"stats={result['token_stats'][row]} text={excerpt!r}",
            flush=True,
        )


def run_fixture(
    kind,
    generator,
    prompts,
    profiler,
    tokenizer,
    warm,
    measured,
    attribution_measured,
    skip_b4_host,
    serial_host_ms_override,
):
    clean_b1 = measure_phase(
        generator, prompts[:1], label=f"{kind}-B1-clean",
        warm=warm, measured=measured, profiler=profiler,
    )
    print_phase(clean_b1, tokenizer)
    clean_b4 = measure_phase(
        generator, prompts, label=f"{kind}-B4-clean",
        warm=warm, measured=measured, profiler=profiler,
    )
    print_phase(clean_b4, tokenizer)

    host_b1 = measure_phase(
        generator, prompts[:1], label=f"{kind}-B1-host",
        warm=warm, measured=attribution_measured, profiler=profiler,
        profile_mode="host",
    )
    host_records = [
        profiler.host_records[index]
        for index in host_b1["host_record_indices"]
    ]
    print_phase(host_b1, tokenizer)

    if skip_b4_host:
        host_b4 = None
        b4_host_summary = None
        serial_host_ms = serial_host_ms_override
        serial_host_source = "matched fixture override"
    else:
        host_b4 = measure_phase(
            generator, prompts, label=f"{kind}-B4-host",
            warm=warm, measured=attribution_measured, profiler=profiler,
            profile_mode="host",
        )
        b4_host_records = [
            profiler.host_records[index]
            for index in host_b4["host_record_indices"]
        ]
        print_phase(host_b4, tokenizer)
        b4_host_summary = summarize_host_records(b4_host_records)
        serial_host_samples = [
            sample["serial_host_ms"] for sample in host_b4["profile_samples"]
        ]
        serial_host_ms = mean(serial_host_samples)
        serial_host_source = "same-fixture B4 host profile"

    stage_b1 = measure_phase(
        generator, prompts[:1], label=f"{kind}-B1-stage",
        warm=warm, measured=attribution_measured, profiler=profiler,
        profile_mode="stages",
    )
    stage_records = [
        profiler.stage_records[index]
        for index in stage_b1["stage_record_indices"]
    ]
    print_phase(stage_b1, tokenizer)

    host_summary = summarize_host_records(host_records)
    stage_summary = summarize_stage_records(stage_records)
    quality_auto_pass = bool(
        clean_b1["quality_auto_pass"] and clean_b4["quality_auto_pass"]
    )
    return {
        "kind": kind,
        "clean_b1": clean_b1,
        "clean_b4": clean_b4,
        "host_b1": host_b1,
        "host_b4": host_b4,
        "stage_b1": stage_b1,
        "host_summary": host_summary,
        "b4_host_summary": b4_host_summary,
        "serial_host_ms": serial_host_ms,
        "serial_host_source": serial_host_source,
        "stage_summary": stage_summary,
        "gate": {
            "pending_pyspy_gil_samples": True,
            "quality_auto_pass": quality_auto_pass,
            "pass": False,
        },
    }


def parse_pyspy_gil_samples(
    raw_path: str | Path,
    marker: str,
    sample_rate: int,
    calls: int,
    error_fraction: float = 0.0,
) -> dict[str, Any]:
    if sample_rate <= 0 or calls <= 0:
        raise ValueError("py-spy sample rate and profiled calls must be positive")
    if not 0.0 <= error_fraction < 1.0:
        raise ValueError("py-spy error fraction must be in [0, 1)")
    samples = 0
    marker_text = f"{marker} ("
    for line in Path(raw_path).read_text(errors="replace").splitlines():
        try:
            stack, count_text = line.rsplit(" ", 1)
            count = int(count_text)
        except ValueError:
            continue
        if marker_text in stack:
            samples += count
    if samples == 0:
        raise RuntimeError(f"py-spy raw output has no samples for {marker}")
    sampled_ms = samples * 1000.0 / sample_rate
    raw_gil_ms_per_call = sampled_ms / calls
    return {
        "marker": marker,
        "samples": samples,
        "sample_rate_hz": sample_rate,
        "profiled_calls": calls,
        "sampled_gil_ms": sampled_ms,
        "raw_gil_ms_per_call": raw_gil_ms_per_call,
        "error_fraction": error_fraction,
        "gil_ms_per_call": raw_gil_ms_per_call / (1.0 - error_fraction),
    }


def parse_pyspy_summary(log_path: str | Path) -> dict[str, int]:
    matches = re.findall(
        r"Samples:\s*(\d+)\s+Errors:\s*(\d+)",
        Path(log_path).read_text(),
    )
    if not matches:
        raise RuntimeError("py-spy log has no Samples/Errors summary")
    samples, errors = matches[-1]
    return {"retained_samples": int(samples), "read_errors": int(errors)}


def finalize_pyspy_json(
    json_path: str | Path,
    raw_path: str | Path,
    log_path: str | Path,
    sample_rate: int,
    sampler_wall_seconds: float,
) -> bool:
    json_path = Path(json_path)
    raw_path = Path(raw_path)
    output = json.loads(json_path.read_text())
    summary = parse_pyspy_summary(log_path)
    attempted_samples = sampler_wall_seconds * sample_rate
    if attempted_samples <= summary["read_errors"]:
        raise RuntimeError("py-spy read errors exceed estimated sample attempts")
    error_fraction = summary["read_errors"] / attempted_samples
    fixture_samples = {}
    for fixture in output["fixtures"]:
        kind = fixture["kind"]
        sample = parse_pyspy_gil_samples(
            raw_path,
            f"_run_host_{kind}_b1",
            sample_rate,
            fixture["host_b1"]["profile_total_calls"],
            error_fraction,
        )
        fixture_samples[kind] = sample
        gil_host_ms = sample["gil_ms_per_call"]
        fixture["host_summary"]["python_gil_ms"] = gil_host_ms
        fixture["host_summary"]["python_gil_method"] = (
            "py-spy 0.4.2 --gil --nonblocking raw samples, "
            "corrected by process-wide read-error fraction"
        )
        stage_summary = fixture["stage_summary"]
        gpu_bottleneck_ms = stage_summary["gpu_bottleneck_ms"]
        if gil_host_ms > gpu_bottleneck_ms:
            stage_summary["bottleneck_name"] = "host"
        stage_summary["bottleneck_ms"] = max(
            gpu_bottleneck_ms, gil_host_ms
        )
        gate = calculate_gate(
            batch_size=4,
            stage_sum_ms=stage_summary["stage_sum_ms"],
            bottleneck_ms=stage_summary["bottleneck_ms"],
            serial_host_ms=fixture["serial_host_ms"],
            gil_host_ms=gil_host_ms,
            matched_b4_tok_s=fixture["clean_b4"]["aggregate_decode_tok_s"],
            accounting_fraction=stage_summary["accounting_fraction"],
        )
        gate["quality_auto_pass"] = fixture["gate"]["quality_auto_pass"]
        gate["pass"] = gate["pass"] and gate["quality_auto_pass"]
        fixture["gate"] = gate
        print(
            f"[gate:{kind}:pyspy] H_python={gil_host_ms:.3f} "
            f"samples={sample['samples']} calls={sample['profiled_calls']} "
            f"b={stage_summary['bottleneck_ms']:.3f} "
            f"b_owner={stage_summary['bottleneck_name']} "
            f"projection={gate['projected_finite_b4_tok_s']:.2f} "
            f"current_B4={fixture['clean_b4']['aggregate_decode_tok_s']:.2f} "
            f"pass={gate['pass']}",
            flush=True,
        )
    output["pyspy"] = {
        "status": "finalized",
        "version": "0.4.2",
        "gil_only": True,
        "nonblocking": True,
        "sample_rate_hz": sample_rate,
        "sampler_wall_seconds": sampler_wall_seconds,
        "estimated_attempted_samples": attempted_samples,
        **summary,
        "read_error_fraction": error_fraction,
        "raw_path": str(raw_path),
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "fixtures": fixture_samples,
    }
    output["overall_pass"] = all(
        fixture["gate"]["pass"] for fixture in output["fixtures"]
    )
    temporary = json_path.with_suffix(json_path.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, default=str) + "\n")
    temporary.replace(json_path)
    print(f"PHASE0_OVERALL_PASS={output['overall_pass']}", flush=True)
    print(f"[json-finalized] {json_path}", flush=True)
    return output["overall_pass"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model-dir", default=PROD_MODEL)
    parser.add_argument("--placement-yaml", default=PROD_YAML)
    parser.add_argument("--ctx", type=int, default=33024)
    parser.add_argument("--cache-tokens", type=int, default=133120)
    parser.add_argument("--max-chunk", type=int, default=2048)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--measured", type=int, default=128)
    parser.add_argument("--attribution-measured", type=int, default=128)
    parser.add_argument("--sanity-context", type=int, default=4096)
    parser.add_argument("--sanity-tokens", type=int, default=16)
    parser.add_argument("--max-sanity-nll", type=float, default=6.0)
    parser.add_argument("--fixtures", default="code,creative")
    parser.add_argument("--skip-b4-host", action="store_true")
    parser.add_argument("--serial-host-ms-override", type=float, default=0.0)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--finalize-py-spy", default="")
    parser.add_argument("--py-spy-rate", type=int, default=200)
    parser.add_argument("--py-spy-log", default="")
    parser.add_argument("--py-spy-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()

    if args.finalize_py_spy:
        if not args.json_out:
            parser.error("--finalize-py-spy requires --json-out")
        if not args.py_spy_log or args.py_spy_wall_seconds <= 0:
            parser.error(
                "--finalize-py-spy requires --py-spy-log and a positive "
                "--py-spy-wall-seconds"
            )
        finalize_pyspy_json(
            args.json_out,
            args.finalize_py_spy,
            args.py_spy_log,
            args.py_spy_rate,
            args.py_spy_wall_seconds,
        )
        return

    fixtures = tuple(value.strip() for value in args.fixtures.split(","))
    if not fixtures or any(value not in TASK_KINDS for value in fixtures):
        parser.error("--fixtures must contain code and/or creative")
    if min(
        args.ctx, args.cache_tokens, args.max_chunk, args.warm,
        args.measured, args.attribution_measured, args.sanity_context,
        args.sanity_tokens,
    ) < 1:
        parser.error("token and measurement counts must be positive")
    if args.cache_tokens < 4 * (args.ctx + args.warm + args.measured):
        parser.error("cache is too small for four distinct active prompts")
    if args.skip_b4_host and args.serial_host_ms_override <= 0:
        parser.error(
            "--skip-b4-host requires a positive --serial-host-ms-override"
        )

    import torch
    from exllamav3 import Cache, Config, Generator, Model, Tokenizer
    from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
    from exllamav3.cache.quant import CacheLayer_quant
    from GLM.quality_gate_r2 import (
        configure_sparse_modules,
        load_corpus_ids,
        reset_runtime_state,
        run_teacher_forced,
    )

    print("=" * 88)
    print(f"phase=0 model={args.model_dir}")
    print(f"placement={args.placement_yaml} tensor_p=1")
    print(
        f"ctx={args.ctx} cache={args.cache_tokens} chunk={args.max_chunk} "
        f"warm={args.warm} measured={args.measured} "
        f"attribution_measured={args.attribution_measured} fixtures={fixtures}"
    )
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    physical_gpus = nvidia_smi_snapshot()
    print(f"nvidia_smi={physical_gpus}")
    for device in range(torch.cuda.device_count()):
        print(
            f"cuda:{device}={torch.cuda.get_device_name(device)} "
            f"capability={torch.cuda.get_device_capability(device)}"
        )
    print("=" * 88, flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(
        model,
        max_num_tokens=args.cache_tokens,
        layer_type=CacheLayer_quant,
        k_bits=8,
        v_bits=8,
        max_batch_size=4,
    )
    load_start = time.perf_counter()
    model.load(
        progressbar=False,
        autosplit_no_forward=True,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=True,
        max_batch_size=4,
    )
    load_seconds = time.perf_counter() - load_start
    layout = validate_segment_layout(model)
    print(
        f"[load] seconds={load_seconds:.1f} split={layout['actual_split']} "
        f"devices={layout['actual_devices']} epilog_owners="
        f"{layout['epilog_owners']} runtime_modules_match="
        f"{layout['runtime_modules_match']} pass={layout['pass']}",
        flush=True,
    )
    if not layout["pass"]:
        raise RuntimeError("exact Phase-0 placement verification failed")

    tokenizer = Tokenizer.from_config(config)
    configure_sparse_modules(model)
    memory_after_load = memory_snapshot(torch)
    corpus_ids = load_corpus_ids(tokenizer)
    sanity_required = args.sanity_context + args.sanity_tokens
    if corpus_ids.numel() < sanity_required:
        raise RuntimeError("WikiText sanity corpus is too short")
    sanity = run_teacher_forced(
        model,
        tokenizer,
        cache,
        corpus_ids,
        args.sanity_context,
        args.sanity_tokens,
        args.max_chunk,
        args.cache_tokens,
    )
    sanity["pass"] = sanity["mean_nll"] <= args.max_sanity_nll
    print(
        f"[sanity] mean_nll={sanity['mean_nll']:.6f} "
        f"prefill={sanity['prefill_tokens_per_second']:.1f} tok/s "
        f"decode={sanity['decode_tokens_per_second']:.2f} tok/s "
        f"pass={sanity['pass']}",
        flush=True,
    )
    if not sanity["pass"]:
        raise RuntimeError("eager NLL placement sanity gate failed")
    reset_runtime_state(model)

    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=4,
        max_chunk_size=args.max_chunk,
    )
    profiler = SegmentedDecodeProfiler(model, torch)
    fixture_results = []
    fixture_boundaries = []
    try:
        for kind in fixtures:
            if fixture_results:
                _sync_devices(torch, list(model.active_devices))
                before_reset = memory_snapshot(torch)
                reset_runtime_state(model)
                for device in range(torch.cuda.device_count()):
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                after_reset = memory_snapshot(torch)
                fixture_boundaries.append({
                    "before_fixture": kind,
                    "memory_before_reset": before_reset,
                    "memory_after_reset": after_reset,
                })
                print(
                    f"[fixture-reset:{kind}] cuda2_free_mib="
                    f"{after_reset['2']['free_bytes'] / 2**20:.1f}",
                    flush=True,
                )
            prompts = [
                build_task_prompt_ids(tokenizer, args.ctx, kind, variant)
                for variant in range(4)
            ]
            distinct = len({
                hashlib.sha256(prompt.numpy().tobytes()).hexdigest()
                for prompt in prompts
            }) == 4
            if not distinct:
                raise RuntimeError(f"{kind} prompt variants are not distinct")
            result = run_fixture(
                kind,
                generator,
                prompts,
                profiler,
                tokenizer,
                args.warm,
                args.measured,
                args.attribution_measured,
                args.skip_b4_host,
                args.serial_host_ms_override,
            )
            fixture_results.append(result)
            print(
                f"[gate:{kind}] stage_sum={result['stage_summary']['stage_sum_ms']:.3f} "
                f"b={result['stage_summary']['bottleneck_ms']:.3f} "
                f"b_owner={result['stage_summary']['bottleneck_name']} "
                "H_python=pending_pyspy "
                f"H_thread_cpu_upper={result['host_summary']['thread_cpu_ms']:.3f} "
                f"s_host={result['serial_host_ms']:.3f} "
                f"current_B4={result['clean_b4']['aggregate_decode_tok_s']:.2f} "
                "pass=pending_pyspy",
                flush=True,
            )
    finally:
        profiler.close()

    memory_final = memory_snapshot(torch)
    output = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "phase": 0,
        "model": args.model_dir,
        "placement_yaml": args.placement_yaml,
        "tensor_p": True,
        "context_tokens": args.ctx,
        "cache_tokens": args.cache_tokens,
        "max_chunk": args.max_chunk,
        "warm": args.warm,
        "measured": args.measured,
        "attribution_measured": args.attribution_measured,
        "environment": {
            key: value for key, value in os.environ.items()
            if key.startswith("GLM_") or key.startswith("EXL3_")
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi": physical_gpus,
        "load_seconds": load_seconds,
        "layout": layout,
        "memory_after_load": memory_after_load,
        "memory_final": memory_final,
        "sanity": sanity,
        "fixtures": fixture_results,
        "fixture_boundaries": fixture_boundaries,
        "pyspy": {"status": "pending"},
        "overall_pass": None,
    }
    print("PHASE0_PENDING_PYSPY_FINALIZE=True", flush=True)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(output, indent=2, default=str) + "\n")
        temporary.replace(path)
        print(f"[json] {path}", flush=True)

    model.unload()


if __name__ == "__main__":
    main()
