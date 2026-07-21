#!/usr/bin/env python3
"""Phase 0 byte accounting, production-profile audit, and shadow-trace summary."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
import statistics

import torch
import yaml

from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.paged_cache_trace import TRACE_PREFIX


DEFAULT_MODEL = Path("/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8")
DEFAULT_GALLAMA_CONFIG = Path("/home/remichu/gallama/model_config.yaml")
DEFAULT_PI_SESSIONS = Path("/home/remichu/.pi/agent/sessions")


class _Attention:
    num_kv_heads = 1
    head_dim = 576
    cache_stores_v = False
    cache_quantized_dim = 512

    def __init__(self, indexer_dim: int):
        self.glm_indexer_wk = object() if indexer_dim else None
        self.glm_indexer_head_dim = indexer_dim


def _schema_report(config: dict, layer_type: str) -> dict:
    indexer_types = config["indexer_types"]
    indexer_dim = int(config["index_head_dim"])
    component_bytes = Counter()
    schemas = Counter()

    for layer_idx, indexer_type in enumerate(indexer_types):
        layer_indexer_dim = indexer_dim if indexer_type == "full" else 0
        attention = _Attention(layer_indexer_dim)
        if layer_type == "fp16":
            layer = CacheLayer_fp16(
                None,
                attention,
                layer_idx,
                PAGE_SIZE,
                paged_indexer=bool(layer_indexer_dim),
            )
        else:
            layer = CacheLayer_quant(
                None,
                attention,
                layer_idx,
                PAGE_SIZE,
                8,
                8,
                mla_backend="q8",
                paged_indexer=bool(layer_indexer_dim),
            )
        layer.alloc(torch.device("cpu"))
        schema = layer.page_schema()
        assert sum(tensor.num_bytes for tensor in schema) == layer.storage_size()
        for tensor in schema:
            component_bytes[tensor.name] += tensor.num_bytes
        schemas[tuple((tensor.name, str(tensor.dtype), tensor.shape, tensor.num_bytes) for tensor in schema)] += 1
        layer.free()

    page_bytes = sum(component_bytes.values())
    bytes_per_token = page_bytes // PAGE_SIZE
    assert page_bytes % PAGE_SIZE == 0
    return {
        "format": layer_type.upper(),
        "layers": len(indexer_types),
        "full_indexer_layers": indexer_types.count("full"),
        "page_bytes": page_bytes,
        "bytes_per_token": bytes_per_token,
        "component_page_bytes": dict(sorted(component_bytes.items())),
        "schema_groups": [
            {
                "layer_count": count,
                "tensors": [
                    asdict_schema(name, dtype, shape, num_bytes)
                    for name, dtype, shape, num_bytes in schema
                ],
            }
            for schema, count in sorted(schemas.items(), key=lambda item: str(item[0]))
        ],
        "payload_gib_64k": bytes_per_token * 65536 / 1024**3,
        "payload_gib_256k": bytes_per_token * 256000 / 1024**3,
        "pages_in_32gib": (32 * 1024**3) // page_bytes,
        "tokens_in_32gib": ((32 * 1024**3) // page_bytes) * PAGE_SIZE,
    }


def asdict_schema(name: str, dtype: str, shape: tuple[int, ...], num_bytes: int) -> dict:
    return {
        "name": name,
        "dtype": dtype,
        "shape": list(shape),
        "num_bytes": num_bytes,
    }


def _audit_gallama(config_path: Path, q8_report: dict, profiles: list[str]) -> list[dict]:
    if not config_path.exists():
        return [{"error": f"Gallama config not found: {config_path}"}]
    config = yaml.safe_load(config_path.read_text())
    audits = []
    indexer_bytes = q8_report["component_page_bytes"].get("indexer_k", 0)
    for profile_name in profiles:
        profile = config.get(profile_name)
        if profile is None:
            audits.append({"profile": profile_name, "error": "profile not found"})
            continue
        extra = profile.get("backend_extra_args") or {}
        max_batch_size = int(extra.get("max_batch_size", 4))
        cache_size = int(profile.get("cache_size") or profile.get("max_seq_len"))
        cache_quant = str(profile.get("cache_quant", "FP16")).upper()
        prospective_page_bytes = q8_report["page_bytes"] if cache_quant == "Q8" else None
        current_page_bytes = (
            prospective_page_bytes - indexer_bytes
            if prospective_page_bytes is not None and max_batch_size == 1
            else prospective_page_bytes
        )
        audits.append({
            "profile": profile_name,
            "cache_size_tokens": cache_size,
            "cache_quant": cache_quant,
            "max_batch_size": max_batch_size,
            "use_prompt_cache": bool(extra.get("use_prompt_cache", True)),
            "paged_indexer_active": max_batch_size > 1,
            "current_page_bytes": current_page_bytes,
            "host_l2_required_page_bytes": prospective_page_bytes,
            "sidecar_increment_gib": (
                indexer_bytes * (cache_size // PAGE_SIZE) / 1024**3
                if prospective_page_bytes is not None and max_batch_size == 1 else 0.0
            ),
        })
    return audits


def _analyze_trace(path: Path) -> dict:
    events = []
    with path.open() as handle:
        for line in handle:
            marker = line.find(TRACE_PREFIX)
            if marker < 0:
                continue
            payload = line[marker + len(TRACE_PREFIX):].strip()
            events.append(json.loads(payload))

    admissions = [event for event in events if event.get("event") == "admission"]
    completions = [event for event in events if event.get("event") == "request_complete"]
    l2_admissions = [event for event in admissions if event["hypothetical_l2_pages"]]
    exact = [
        event["hypothetical_l2_avoided_prefill_seconds_exact"]
        for event in completions
        if event["hypothetical_l2_avoided_prefill_seconds_exact"] is not None
    ]
    return {
        "path": str(path),
        "events": len(events),
        "admissions": len(admissions),
        "completed_requests": len(completions),
        "admissions_with_hypothetical_l2_hits": len(l2_admissions),
        "hypothetical_l2_pages": sum(event["hypothetical_l2_pages"] for event in admissions),
        "hypothetical_l2_tokens": sum(event["hypothetical_l2_pages"] for event in admissions) * PAGE_SIZE,
        "exact_avoidable_prefill_seconds": sum(exact),
        "estimated_avoidable_prefill_seconds": sum(
            event["hypothetical_l2_avoided_prefill_seconds_estimate"] for event in completions
        ),
        "max_reuse_distance_admissions": max(
            (event["reuse_distance_admissions_max"] or 0 for event in admissions),
            default=0,
        ),
        "max_reuse_distance_seconds": max(
            (event["reuse_distance_seconds_max"] or 0 for event in admissions),
            default=0,
        ),
        "final_cumulative_evictions": max(
            (event["cumulative_evictions"] for event in events),
            default=0,
        ),
        "history_drops": max((event["history_drops"] for event in events), default=0),
    }


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _analyze_pi_demand(root: Path, models: set[str], gpu_capacity_tokens: int) -> dict:
    requests = []
    parse_errors = 0
    for path in root.rglob("*.jsonl"):
        session_id = str(path)
        try:
            with path.open(errors="replace") as handle:
                for line in handle:
                    event = json.loads(line)
                    if event.get("type") == "session":
                        session_id = event.get("id", session_id)
                        continue
                    message = event.get("message") or {}
                    usage = message.get("usage") or {}
                    if message.get("role") != "assistant" or message.get("model") not in models:
                        continue
                    input_tokens = int(usage.get("input") or 0)
                    cache_read_tokens = int(usage.get("cacheRead") or 0)
                    total_prompt_tokens = input_tokens + cache_read_tokens
                    if total_prompt_tokens <= 0:
                        continue
                    requests.append({
                        "session_id": session_id,
                        "timestamp": _timestamp(event["timestamp"]),
                        "prompt_tokens": total_prompt_tokens,
                    })
        except (OSError, ValueError, json.JSONDecodeError):
            parse_errors += 1

    requests.sort(key=lambda request: request["timestamp"])
    by_session = {}
    for request in requests:
        by_session.setdefault(request["session_id"], []).append(request)
    prompt_lengths = [request["prompt_tokens"] for request in requests]
    session_maxima = [max(request["prompt_tokens"] for request in session) for session in by_session.values()]

    working_sets = {}
    for hours in (1, 6, 24, 168):
        ttl = timedelta(hours=hours)
        active = {}
        peak_raw = 0
        peak_shared_32k = 0
        peak_sessions = 0
        capacity_exceed_requests = 0
        for request in requests:
            cutoff = request["timestamp"] - ttl
            active = {
                session_id: state
                for session_id, state in active.items()
                if state["timestamp"] >= cutoff
            }
            active[request["session_id"]] = request
            lengths = [state["prompt_tokens"] for state in active.values()]
            raw = sum(lengths)
            shared_32k = min(max(lengths, default=0), 32768) + sum(
                max(length - 32768, 0) for length in lengths
            )
            peak_raw = max(peak_raw, raw)
            peak_shared_32k = max(peak_shared_32k, shared_32k)
            peak_sessions = max(peak_sessions, len(active))
            if shared_32k > gpu_capacity_tokens:
                capacity_exceed_requests += 1
        working_sets[f"{hours}h"] = {
            "peak_sessions": peak_sessions,
            "peak_raw_prompt_tokens": peak_raw,
            "peak_tokens_if_first_32k_fully_shared": peak_shared_32k,
            "requests_exceeding_capacity_under_32k_shared_assumption": capacity_exceed_requests,
        }

    resumes = {}
    for minutes in (5, 30, 60, 360):
        gaps = []
        resumed_tokens = []
        for session in by_session.values():
            for previous, current in zip(session, session[1:]):
                gap = (current["timestamp"] - previous["timestamp"]).total_seconds()
                if gap >= minutes * 60:
                    gaps.append(gap)
                    resumed_tokens.append(current["prompt_tokens"])
        resumes[f"{minutes}m"] = {
            "resume_count": len(gaps),
            "max_gap_seconds": max(gaps, default=0),
            "max_resumed_prompt_tokens": max(resumed_tokens, default=0),
            "resumed_prompt_tokens": sum(resumed_tokens),
        }

    return {
        "root": str(root),
        "models": sorted(models),
        "parse_errors": parse_errors,
        "requests": len(requests),
        "sessions": len(by_session),
        "first_request": requests[0]["timestamp"].isoformat() if requests else None,
        "last_request": requests[-1]["timestamp"].isoformat() if requests else None,
        "max_prompt_tokens": max(prompt_lengths, default=0),
        "median_prompt_tokens": statistics.median(prompt_lengths) if prompt_lengths else 0,
        "sessions_over_32k": sum(length > 32768 for length in session_maxima),
        "sessions_over_64k": sum(length > 65536 for length in session_maxima),
        "sessions_over_128k": sum(length > 131072 for length in session_maxima),
        "sessions_over_gpu_capacity": sum(length > gpu_capacity_tokens for length in session_maxima),
        "gpu_capacity_tokens": gpu_capacity_tokens,
        "working_sets": working_sets,
        "resumes": resumes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--gallama-config", type=Path, default=DEFAULT_GALLAMA_CONFIG)
    parser.add_argument("--profiles", nargs="+", default=["glm-5.2", "glm-5.2-688k"])
    parser.add_argument("--trace-log", type=Path)
    parser.add_argument("--pi-sessions", type=Path, default=DEFAULT_PI_SESSIONS)
    parser.add_argument("--pi-models", nargs="+", default=["glm-5.2"])
    parser.add_argument("--skip-pi-demand", action="store_true")
    args = parser.parse_args()

    model_config = json.loads((args.model / "config.json").read_text())
    reports = {
        "model": str(args.model),
        "page_size": PAGE_SIZE,
        "schemas": {
            "fp16": _schema_report(model_config, "fp16"),
            "q8": _schema_report(model_config, "q8"),
        },
    }
    reports["production_profiles"] = _audit_gallama(
        args.gallama_config,
        reports["schemas"]["q8"],
        args.profiles,
    )
    if not args.skip_pi_demand:
        capacity = next(
            profile["cache_size_tokens"]
            for profile in reports["production_profiles"]
            if profile.get("profile") == "glm-5.2"
        )
        reports["pi_demand"] = _analyze_pi_demand(
            args.pi_sessions,
            set(args.pi_models),
            capacity,
        )
    if args.trace_log is not None:
        reports["trace"] = _analyze_trace(args.trace_log)
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
