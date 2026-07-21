#!/usr/bin/env python
"""Phase-0 attribution probe for GLM-5.2 concurrent (B=2..4) decode.

Loads the exact production 3.1bpw model/placement/env, then measures decode
step wall and per-region GPU time for batch sizes taken from --phases
(default: 1 then 4). All jobs share one deterministic wiki prompt so later
jobs reuse prompt pages and every phase reaches its full-batch steady decode
window quickly (this is the plan's retained identical-prefix fast-iterate
decode fixture; prefill is NOT the object here).

For each phase:
  - enqueue N jobs, iterate to completion;
  - log per-iterate wall time and how many jobs streamed a token (bsz);
  - window 1 (CLEAN): after `warm` full-batch steps, synchronize and measure
    `prof` steps of plain wall time with region recording OFF (cuda.Event
    instrumentation historically inflates step wall by ~30-40%, so the clean
    window is the authoritative step time);
  - window 2 (INSTRUMENTED): synchronize, enable region recording for another
    `prof` steps, synchronize; region shares from this window are applied to
    the clean wall for attribution.

Region timing uses exllamav3.modules._region_profiler (GLM_PROFILE_REGIONS=1).
At B>1 the GLM latent MLA path row-loops in Python, so region events fire per
row; sums are per full batch step. At B=1 the production decode segment graph
bypasses per-layer Python, so B1 reports wall/tok/s only (regions mostly
empty) — that is expected and the B1 wall is the drain-gate reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

# Production env (mirrors the live glm-5.2 RAM-L2 profile, minus host L2 which
# requires batch 1). setdefault so a wrapper can override.
_PROD_ENV = {
    "GLM_MLA_MODE": "latent",
    "GLM_MLA_ABSORBED": "0",
    "GLM_BAD_P2P_CPU_BOUNCE_PAIRS": "1:2",
    "GLM_MLA_CACHE_QUANT_BACKEND": "q8",
    "GLM_MLA_B12X_LATENT": "1",
    "GLM_MLA_B12X_EXTEND": "1",
    "GLM_DSA_SPARSE": "1",
    "GLM_B12X_DECODE_GRAPH": "1",
    "GLM_IDX_DECODE_GRAPH": "1",
    "GLM_IDX_SCORE_KERNEL": "0",
    "GLM_IDX_SCORE_GRAPH": "0",
    "GLM_IDX_TOPK_KERNEL": "0",
    "GLM_DECODE_SEGMENT_GRAPH": "1",
    "GLM_DECODE_SEGMENT_GRAPH_SEGMENTED": "1",
    "GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC": "1",
    "GLM_DECODE_SEGMENT_STATE_COALESCED": "1",
    "GLM_SEG_ASYNC_STAGE": "1",
    "GLM_IDX_TOPK_CAPTURE_TORCH": "1",
    "GLM_DSA_GATHER": "1",
    "GLM_DSA_GATHER_MIN_CTX": "32768",
    "GLM_DSA_GATHER_BOUNDS_CHECK": "1",
    "GLM_MLA_DECODE_EINSUM_FP16": "1",
    "GLM_MLA_DECODE_BMM": "1",
    "GLM_DSA_PREFILL_GATHER": "1",
    "GLM_IDX_PREFILL_QUERY_TILE": "256",
    "GLM_IDX_PREFILL_KEY_TILE": "4096",
    "GLM_MLA_LATENT_QSUB": "8",
    "GLM_MLA_SINGLE_SEQ_CONTIG_CACHE": "0",
    "EXL3_GEMV_BSZ1": "1",
    "EXL3_INT8_GEMV": "1",
    "GLM_PREFILL_PIPELINE": "1",
    "GLM_PREFILL_PIPELINE_GRAPH": "0",
    "GLM_PREFILL_PIPELINE_SYNC_SEGMENT": "1",
    "GLM_F9_NONSM120_TF32": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "GLM_PROFILE_REGIONS": "1",
}
for _k, _v in _PROD_ENV.items():
    os.environ.setdefault(_k, _v)

import torch
import torch.nn.functional as F

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules import _region_profiler as _rp
from exllamav3.modules._region_profiler import _REGION_EVENTS
from exllamav3.modules.mla import MLA, _glm_concurrent_batched_mla_enabled
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

PROD_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
PROD_YAML = "GLM/glm5_2_placement_8gpu_3p1_q8_256k_l2.yaml"
WIKI = "exllamav3/conversion/standard_cal_data/wiki.utf8"
PAGE = 256


def elapsed_ms(entry) -> float:
    return entry[0].elapsed_time(entry[1])


def build_prompt_ids(tokenizer, target_len: int) -> torch.Tensor:
    with open(WIKI, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read(400_000)
    ids = tokenizer.encode(text, encode_special_tokens=False)
    assert ids.shape[1] >= target_len, \
        f"wiki slice too short: {ids.shape[1]} < {target_len}"
    return ids[:, :target_len].contiguous()


def token_stats(token_ids: list[int]) -> dict[str, int]:
    max_run, cur, prev = 0, 0, None
    for t in token_ids:
        cur = cur + 1 if t == prev else 1
        prev = t
        max_run = max(max_run, cur)
    return {"n": len(token_ids), "unique": len(set(token_ids)), "max_run": max_run}


def clear_concurrent_forward_state(params: dict) -> None:
    """Drop transient row-local state before replaying the same decode step."""
    params.pop("dev_cache", None)
    params.pop("_glm_concurrent_row_params", None)
    for key in list(params):
        if key.startswith("_glm_dsa_"):
            params.pop(key, None)


def install_dual_forward_parity(model, tracker: dict, candidate_mode: str):
    """Compare old/new concurrent paths from one cache position per step.

    The old row loop runs first, then the batched path overwrites the same
    current-token cache rows and supplies the logits used by generation.
    """
    original_forward = model.forward

    def dual_forward(*, input_ids, params=None):
        if params is None or input_ids.shape[0] <= 1 or input_ids.shape[1] != 1:
            return original_forward(input_ids=input_ids, params=params)

        previous = os.environ.get("GLM_CONCURRENT_BATCHED_MLA")
        os.environ["GLM_CONCURRENT_BATCHED_MLA"] = "0"
        reference = original_forward(input_ids=input_ids, params=params).clone()
        clear_concurrent_forward_state(params)

        os.environ["GLM_CONCURRENT_BATCHED_MLA"] = \
            "1" if candidate_mode == "batched" else "0"
        candidate = original_forward(input_ids=input_ids, params=params)
        if previous is None:
            os.environ.pop("GLM_CONCURRENT_BATCHED_MLA", None)
        else:
            os.environ["GLM_CONCURRENT_BATCHED_MLA"] = previous

        reference_token = reference[:, -1].argmax(dim=-1)
        candidate_token = candidate[:, -1].argmax(dim=-1)
        mismatch = reference_token != candidate_token
        reference_logits = reference[:, -1].float()
        candidate_logits = candidate[:, -1].float()
        cosine = F.cosine_similarity(reference_logits, candidate_logits, dim=-1)
        topk = min(32, reference_logits.shape[-1])
        reference_topk = reference_logits.topk(topk, dim=-1).indices
        candidate_topk = candidate_logits.topk(topk, dim=-1).indices
        topk_overlap = (
            reference_topk.unsqueeze(-1) == candidate_topk.unsqueeze(-2)
        ).any(dim=-1).sum(dim=-1).float() / topk
        reference_logp = F.log_softmax(reference_logits, dim=-1)
        candidate_logp = F.log_softmax(candidate_logits, dim=-1)
        symmetric_kl = 0.5 * (
            (
                reference_logp.exp()
                * (reference_logp - candidate_logp)
            ).sum(dim=-1)
            + (
                candidate_logp.exp()
                * (candidate_logp - reference_logp)
            ).sum(dim=-1)
        )
        abs_delta = (reference_logits - candidate_logits).abs()
        tracker["steps"] += 1
        tracker["rows"] += input_ids.shape[0]
        tracker["mismatched_rows"] += int(mismatch.sum().item())
        tracker["mismatched_steps"] += int(mismatch.any().item())
        tracker["cosine_min"] = min(
            tracker["cosine_min"], float(cosine.min().item())
        )
        tracker["cosine_sum"] += float(cosine.sum().item())
        tracker["top32_overlap_min"] = min(
            tracker["top32_overlap_min"], float(topk_overlap.min().item())
        )
        tracker["top32_overlap_sum"] += float(topk_overlap.sum().item())
        tracker["symmetric_kl_max"] = max(
            tracker["symmetric_kl_max"], float(symmetric_kl.max().item())
        )
        tracker["symmetric_kl_sum"] += float(symmetric_kl.sum().item())
        tracker["max_abs_delta"] = max(
            tracker["max_abs_delta"], float(abs_delta.max().item())
        )
        tracker["mean_abs_delta_sum"] += float(
            abs_delta.mean(dim=-1).sum().item()
        )
        drift_rows = (
            (topk_overlap < 0.90)
            | (symmetric_kl > 1e-4)
        ).nonzero(as_tuple=False).flatten().tolist()
        for row in drift_rows:
            if len(tracker["drift_examples"]) >= 8:
                break
            tracker["drift_examples"].append({
                "step": tracker["steps"],
                "row": row,
                "cache_seqlen": int(params["cache_seqlens"][row].item()),
                "reference_token": int(reference_token[row].item()),
                "candidate_token": int(candidate_token[row].item()),
                "top32_overlap": float(topk_overlap[row].item()),
                "symmetric_kl": float(symmetric_kl[row].item()),
                "cosine": float(cosine[row].item()),
                "max_abs_delta": float(abs_delta[row].max().item()),
                "mean_abs_delta": float(abs_delta[row].mean().item()),
            })
        if mismatch.any() and len(tracker["examples"]) < 8:
            tracker["examples"].append({
                "step": tracker["steps"],
                "cache_seqlens": params["cache_seqlens"].tolist(),
                "reference": reference_token.tolist(),
                "candidate": candidate_token.tolist(),
            })
        return candidate

    model.forward = dual_forward
    return original_forward


def segment_graph_snapshot(model) -> dict:
    counts = {
        str(dev): {"captures": int(value[0]), "replays": int(value[1])}
        for dev, value in getattr(model, "_seg_graph_debug_counts", {}).items()
    }
    keys = {}
    for dev in range(torch.cuda.device_count()):
        graphs = getattr(model, f"_ls_graph_{dev}", {})
        summarized = []
        for key, state in graphs.items():
            if (
                isinstance(key, tuple)
                and len(key) >= 2
                and isinstance(key[0], int)
                and key[0] > 1
            ):
                summarized.append({
                    "rows": key[0],
                    "buckets": list(key[1]),
                    "sequence_ids": list(state.get("sequence_ids") or ()),
                })
            else:
                summarized.append({"legacy_key": repr(key)})
        keys[str(dev)] = summarized
    return {"counts": counts, "keys": keys}


def segment_graph_delta(before: dict, after: dict) -> dict:
    devices = sorted(set(before["counts"]) | set(after["counts"]))
    counts = {}
    suspect = False
    for dev in devices:
        b = before["counts"].get(dev, {"captures": 0, "replays": 0})
        a = after["counts"].get(dev, {"captures": 0, "replays": 0})
        new_before = {json.dumps(v, sort_keys=True) for v in before["keys"].get(dev, [])}
        new_after = {json.dumps(v, sort_keys=True) for v in after["keys"].get(dev, [])}
        capture_delta = a["captures"] - b["captures"]
        new_key_count = len(new_after - new_before)
        repeated_capture = capture_delta > new_key_count
        suspect = suspect or repeated_capture
        counts[dev] = {
            "captures": capture_delta,
            "replays": a["replays"] - b["replays"],
            "new_keys": new_key_count,
            "repeated_capture_suspect": repeated_capture,
        }
    return {"devices": counts, "recapture_suspect": suspect}


def dump_regions(n_steps: int, tag: str):
    rows = []
    for name, entries in _REGION_EVENTS.items():
        if not entries:
            continue
        ms = sum(elapsed_ms(e) for e in entries)
        rows.append((ms, name, len(entries)))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    print(f"\n=== [{tag}] regions by total GPU ms over {n_steps} steps ===")
    print(f"{'region':<28}{'calls':>9}{'total_ms':>12}{'ms/step':>12}")
    for ms, name, calls in rows:
        print(f"{name:<28}{calls:>9}{ms:>12.3f}{ms / max(1, n_steps):>12.4f}")
    print(f"{'SUM(exclusive GPU)':<28}{'':>9}{total:>12.3f}{total / max(1, n_steps):>12.4f}")
    return {name: (calls, ms) for ms, name, calls in rows}


def run_phase(gen, prompt_ids, n_jobs, warm, prof, tag, mode, extra_new=16):
    print(f"\n########## phase {tag}: {n_jobs} job(s) ##########", flush=True)
    for name in list(_REGION_EVENTS):
        _REGION_EVENTS[name] = []
    profile_prefill_regions = os.environ.get("GLM_PROFILE_PREFILL_REGIONS") == "1"
    if profile_prefill_regions:
        _rp._REGION_RECORDING = True
    max_new = warm + 2 * prof + extra_new
    prompts = (
        [prompt_ids] * n_jobs
        if isinstance(prompt_ids, torch.Tensor)
        else list(prompt_ids)
    )
    if len(prompts) != n_jobs:
        raise ValueError(f"phase {tag} has {len(prompts)} prompts for B{n_jobs}")
    prompt_lengths = [int(prompt.shape[1]) for prompt in prompts]
    jobs = [
        Job(input_ids=prompt.clone(), max_new_tokens=max_new,
            sampler=GreedySampler())
        for prompt in prompts
    ]
    graph_before = segment_graph_snapshot(gen.model)
    for j in jobs:
        gen.enqueue(j)

    steps = []            # (dt, n_stream)
    full_steps = 0
    clean0 = clean1 = None
    started = stopped = False
    wall0 = wall1 = None
    rec_steps = 0
    clean_steps = 0
    generated: dict[int, list[int]] = {i: [] for i in range(n_jobs)}
    first_stream: dict[int, float] = {}
    completion_metrics: dict[int, dict] = {}
    prefill_regions = {}
    job_index = {id(j): i for i, j in enumerate(jobs)}
    prefill_t0 = time.perf_counter()
    first_full = None

    while gen.num_remaining_jobs():
        t0 = time.perf_counter()
        results = gen.iterate()
        t1 = time.perf_counter()
        n_stream = 0
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None and ids.numel():
                    n_stream += 1
                    ji = job_index.get(id(r.get("job")))
                    if ji is not None:
                        first_stream.setdefault(ji, t1 - prefill_t0)
                        generated[ji].extend(int(t) for t in ids.flatten().tolist())
                        if r.get("eos"):
                            completion_metrics[ji] = {
                                key: r.get(key)
                                for key in (
                                    "time_prefill", "time_generate",
                                    "cached_pages", "cached_tokens",
                                    "kv_ram_pages", "kv_ram_tokens",
                                )
                            }
        steps.append((t1 - t0, n_stream))
        if n_stream == n_jobs:
            full_steps += 1
            if first_full is None:
                first_full = time.perf_counter() - prefill_t0
                if profile_prefill_regions:
                    torch.cuda.synchronize()
                    _rp._REGION_RECORDING = False
                    prefill_regions = dump_regions(1, f"{tag}-PREFILL")
                    for name in list(_REGION_EVENTS):
                        _REGION_EVENTS[name] = []
            if full_steps == warm and clean0 is None:
                torch.cuda.synchronize()
                clean0 = time.perf_counter()
            elif clean0 is not None and clean1 is None and \
                    full_steps == warm + prof:
                torch.cuda.synchronize()
                clean1 = time.perf_counter()
                clean_steps = prof
                _rp._REGION_RECORDING = True
                wall0 = time.perf_counter()
                started = True
            elif started and not stopped and full_steps == warm + 2 * prof:
                torch.cuda.synchronize()
                _rp._REGION_RECORDING = False
                wall1 = time.perf_counter()
                stopped = True
                rec_steps = prof

    if started and not stopped:
        # phase drained before reaching warm+2*prof full-batch steps
        torch.cuda.synchronize()
        _rp._REGION_RECORDING = False
        wall1 = time.perf_counter()
        rec_steps = max(0, full_steps - warm - prof)
    torch.cuda.synchronize()

    print(f"[{tag}] total iterates={len(steps)} full-batch steps={full_steps} "
          f"time-to-first-full-batch={first_full if first_full else float('nan'):.2f}s")
    if clean0 is not None and clean1 is not None and clean_steps > 0:
        step_ms = (clean1 - clean0) / clean_steps * 1000.0
        agg = n_jobs / ((clean1 - clean0) / clean_steps)
        print(f"[{tag}] CLEAN window: {clean_steps} steps, {step_ms:.2f} ms/step, "
              f"aggregate {agg:.2f} tok/s, per-job {agg / n_jobs:.2f} tok/s")
    else:
        step_ms = float("nan")
        print(f"[{tag}] WARNING: no clean window measured")
    if wall0 is not None and wall1 is not None and rec_steps > 0:
        inst_ms = (wall1 - wall0) / rec_steps * 1000.0
        print(f"[{tag}] INSTRUMENTED window: {rec_steps} steps, "
              f"{inst_ms:.2f} ms/step (inflated by event timing; use for shares)")
    # per-iterate distribution for the tail (steady) region, by n_stream
    by_bsz: dict[int, list[float]] = {}
    for dt, ns in steps:
        by_bsz.setdefault(ns, []).append(dt)
    for ns in sorted(by_bsz):
        v = by_bsz[ns]
        v_sorted = sorted(v)
        med = v_sorted[len(v) // 2] * 1000
        print(f"[{tag}] iterates with {ns} streamed jobs: n={len(v)} median={med:.2f} ms")
    for i in range(n_jobs):
        ttft = first_stream.get(i, float("nan"))
        prefill_tps = prompt_lengths[i] / ttft if ttft > 0 else float("nan")
        print(
            f"[{tag}] job{i}: prompt={prompt_lengths[i]} TTFT={ttft * 1000:.1f} ms "
            f"effective_prefill={prefill_tps:.1f} tok/s "
            f"cache={completion_metrics.get(i, {})}"
        )
        st = token_stats(generated[i])
        token_sha = hashlib.sha256(
            json.dumps(generated[i], separators=(",", ":")).encode()
        ).hexdigest()
        print(
            f"[{tag}] job{i}: tokens={st['n']} unique={st['unique']} "
            f"max_run={st['max_run']} sha256={token_sha} "
            f"head={generated[i][:8]}"
        )
    rows_identical = all(
        generated[i] == generated[0] for i in range(1, n_jobs)
    )
    identical_prompts = all(length == prompt_lengths[0] for length in prompt_lengths)
    print(
        f"[{tag}] rows_identical={rows_identical} "
        f"expected={identical_prompts}"
    )
    regions = dump_regions(rec_steps, tag)
    graph_after = segment_graph_snapshot(gen.model)
    graph_delta = segment_graph_delta(graph_before, graph_after)
    print(f"[{tag}] segment_graph_delta={graph_delta}")
    return {"tag": tag, "mode": mode, "n_jobs": n_jobs, "step_ms": step_ms,
            "rec_steps": rec_steps,
            "regions": {k: v for k, v in regions.items()},
            "prefill_regions": {k: v for k, v in prefill_regions.items()},
            "rows_identical": rows_identical,
            "identical_prompts": identical_prompts,
            "prompt_lengths": prompt_lengths,
            "ttft_s": first_stream,
            "completion_metrics": completion_metrics,
            "graph_delta": graph_delta,
            "generated": generated}


def run_wave_gate(gen, wave_prompts, cancel_wave=1, max_new_base=None):
    """Exercise B1->B4 admission, compaction, cancel, and B1 drain."""
    all_waves = []
    for wave_idx, prompts in enumerate(wave_prompts):
        print(f"\n########## wave {wave_idx + 1}/{len(wave_prompts)} ##########", flush=True)
        for dev in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(dev)
        graph_before = segment_graph_snapshot(gen.model)
        if max_new_base:
            # Longer generations amortize the per-wave admission/capture
            # transitions so occupancy timing measures steady serving; the
            # staggered offsets keep the B4 -> B3 -> B2 -> B1 drain pattern.
            base = int(max_new_base)
            max_new = (base, base - 20, base - 16, base - 12)
        else:
            max_new = (48, 28, 32, 36)
        jobs = [
            Job(input_ids=prompt.clone(), max_new_tokens=max_new[row],
                sampler=GreedySampler())
            for row, prompt in enumerate(prompts)
        ]
        job_index = {id(job): row for row, job in enumerate(jobs)}
        generated = {row: [] for row in range(4)}
        first_stream = {}
        completion_metrics = {}
        enqueue_times = {}
        occupancy = {}
        timed_by_occupancy = {}
        seen_b4 = False
        b4_steps = 0
        cancel_done = False
        admitted_rest = False
        primary_tokens = 0
        wave_t0 = time.perf_counter()
        enqueue_times[0] = wave_t0
        gen.enqueue(jobs[0])

        while gen.num_remaining_jobs():
            t0 = time.perf_counter()
            results = gen.iterate()
            t1 = time.perf_counter()
            n_stream = 0
            for result in results:
                if result.get("stage") != "streaming":
                    continue
                ids = result.get("token_ids")
                if ids is None or not ids.numel():
                    continue
                row = job_index.get(id(result.get("job")))
                if row is None:
                    continue
                tokens = [int(token) for token in ids.flatten().tolist()]
                generated[row].extend(tokens)
                n_stream += 1
                first_stream.setdefault(row, t1)
                if row == 0:
                    primary_tokens += len(tokens)
                if result.get("eos"):
                    completion_metrics[row] = {
                        key: result.get(key)
                        for key in (
                            "time_enqueued", "time_prefill", "time_generate",
                            "cached_pages", "cached_tokens", "kv_ram_pages",
                            "kv_ram_tokens", "eos_reason", "full_completion",
                        )
                    }

            occupancy[n_stream] = occupancy.get(n_stream, 0) + 1
            if seen_b4 and n_stream:
                timed_by_occupancy.setdefault(n_stream, []).append(t1 - t0)
            if n_stream == 4:
                seen_b4 = True
                b4_steps += 1
                if wave_idx == cancel_wave and b4_steps == 8 and not cancel_done:
                    gen.cancel(jobs[1])
                    cancel_done = True
                    print(
                        f"[wave{wave_idx + 1}] cancelled job1 after "
                        f"{b4_steps} full-B4 steps",
                        flush=True,
                    )
            if not admitted_rest and primary_tokens >= 2:
                admitted_rest = True
                admitted_at = time.perf_counter()
                for row in range(1, 4):
                    enqueue_times[row] = admitted_at
                    gen.enqueue(jobs[row])
                print(
                    f"[wave{wave_idx + 1}] admitted jobs1-3 after "
                    f"{primary_tokens} B1 tokens",
                    flush=True,
                )

        torch.cuda.synchronize()
        graph_after = segment_graph_snapshot(gen.model)
        graph_delta = segment_graph_delta(graph_before, graph_after)
        memory = {
            str(dev): {
                "allocated": torch.cuda.memory_allocated(dev),
                "max_allocated": torch.cuda.max_memory_allocated(dev),
                "reserved": torch.cuda.memory_reserved(dev),
                "max_reserved": torch.cuda.max_memory_reserved(dev),
            }
            for dev in range(torch.cuda.device_count())
        }
        ttft = {
            row: first_stream[row] - enqueue_times[row]
            for row in first_stream
        }
        aggregate_ttft = max(first_stream.values()) - wave_t0
        aggregate_prefill = sum(prompt.shape[1] for prompt in prompts) / aggregate_ttft
        timing = {}
        for active, values in sorted(timed_by_occupancy.items()):
            stable = values[2:] if len(values) > 2 else values
            mean = sum(stable) / len(stable) if stable else float("nan")
            timing[active] = {
                "samples": len(values),
                "measured_samples": len(stable),
                "mean_ms": mean * 1000.0,
                "aggregate_tok_s": active / mean if mean > 0 else float("nan"),
            }
        stats = {}
        for row in range(4):
            row_stats = token_stats(generated[row])
            row_stats["sha256"] = hashlib.sha256(
                json.dumps(generated[row], separators=(",", ":")).encode()
            ).hexdigest()
            row_stats["head"] = generated[row][:8]
            row_stats["cancelled"] = wave_idx == cancel_wave and row == 1
            stats[row] = row_stats
            row_ttft = ttft.get(row, float("nan"))
            print(
                f"[wave{wave_idx + 1}] job{row}: prompt={prompts[row].shape[1]} "
                f"TTFT={row_ttft * 1000:.1f} ms "
                f"prefill={prompts[row].shape[1] / row_ttft:.1f} tok/s "
                f"stats={row_stats}",
                flush=True,
            )
        noncancelled = [
            generated[row]
            for row in range(4)
            if not (wave_idx == cancel_wave and row == 1)
        ]
        private_streams_distinct = len({tuple(tokens) for tokens in noncancelled}) \
            == len(noncancelled)
        print(
            f"[wave{wave_idx + 1}] aggregate_prefill={aggregate_prefill:.1f} tok/s "
            f"aggregate_TTFT={aggregate_ttft * 1000:.1f} ms "
            f"occupancy={occupancy} timing={timing} "
            f"private_streams_distinct={private_streams_distinct} "
            f"graph_delta={graph_delta}",
            flush=True,
        )
        all_waves.append({
            "wave": wave_idx + 1,
            "cancelled_row": 1 if wave_idx == cancel_wave else None,
            "ttft_s": ttft,
            "aggregate_ttft_s": aggregate_ttft,
            "aggregate_prefill_tok_s": aggregate_prefill,
            "occupancy": occupancy,
            "timing": timing,
            "stats": stats,
            "private_streams_distinct": private_streams_distinct,
            "completion_metrics": completion_metrics,
            "graph_delta": graph_delta,
            "memory": memory,
        })
    return all_waves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=PROD_MODEL)
    ap.add_argument("--placement_yaml", default=PROD_YAML)
    ap.add_argument("-L", "--ctx", type=int, default=33024)
    ap.add_argument("--cache_tokens", type=int, default=40960)
    ap.add_argument("--max_chunk", type=int, default=1024)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--prof", type=int, default=24)
    ap.add_argument("--phases", default="1,4",
                    help="comma list of batch sizes to run in order")
    ap.add_argument(
        "--phase_prompt_specs", default="",
        help=(
            "optional semicolon-separated per-phase prompt lengths, with "
            "comma-separated rows; e.g. '33024,4094;4094,4094'"
        ),
    )
    ap.add_argument(
        "--max_batch_size", type=int, default=0,
        help="cache/generator slots; defaults to the largest phase",
    )
    ap.add_argument("--extra_new", type=int, default=16)
    ap.add_argument("--wave_gate", action="store_true")
    ap.add_argument("--wave_count", type=int, default=3)
    ap.add_argument("--private_tail", type=int, default=256)
    ap.add_argument(
        "--wave_max_new", type=int, default=0,
        help="base max_new_tokens per wave job (0 keeps the legacy 48/28/32/36)",
    )
    ap.add_argument(
        "--phase_modes", default="",
        help="optional comma list matching --phases: row or batched",
    )
    ap.add_argument(
        "--dual_forward_parity", action="store_true",
        help="run row then candidate concurrent forward at the same cache position",
    )
    ap.add_argument(
        "--dual_forward_candidate", choices=("row", "batched"),
        default="batched",
        help="second same-state forward used by --dual_forward_parity",
    )
    ap.add_argument("--json_out", default="")
    args = ap.parse_args()

    if args.wave_gate and args.dual_forward_parity:
        raise ValueError("wave gate does not support dual-forward parity")
    prompt_specs = None
    if args.phase_prompt_specs:
        prompt_specs = [
            [int(value) for value in phase.split(",")]
            for phase in args.phase_prompt_specs.split(";")
        ]
        if any(not phase or min(phase) < 1 for phase in prompt_specs):
            raise ValueError("--phase_prompt_specs lengths must be positive")
        phases = [len(phase) for phase in prompt_specs]
    else:
        phases = [int(x) for x in args.phases.split(",")]
    phase_modes = args.phase_modes.split(",") if args.phase_modes else [
        "batched" if os.environ.get("GLM_CONCURRENT_BATCHED_MLA", "1") != "0"
        else "row"
    ] * len(phases)
    if len(phase_modes) != len(phases) or any(
        mode not in ("row", "batched") for mode in phase_modes
    ):
        raise ValueError("--phase_modes must match --phases and use row or batched")
    print("=" * 78)
    print(f"model : {args.model_dir}")
    print(f"yaml  : {args.placement_yaml}")
    print(f"ctx={args.ctx} cache={args.cache_tokens} chunk={args.max_chunk} "
          f"warm={args.warm} prof={args.prof} phases={phases} "
          f"phase_modes={phase_modes} prompt_specs={prompt_specs}")
    print(f"gpus  : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("=" * 78, flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    max_b = max(max(phases), args.max_batch_size, 4 if args.wave_gate else 1)
    cache = Cache(
        model, max_num_tokens=args.cache_tokens, layer_type=CacheLayer_quant,
        k_bits=8, v_bits=8, max_batch_size=max_b,
    )
    t0 = time.time()
    model.load(
        progressbar=False,
        autosplit_no_forward=True,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=True,
    )
    print(f"[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}",
          flush=True)

    mlas = [m for m in model if isinstance(m, MLA)]
    mlps = [m for m in model if isinstance(m, BlockSparseMLP)]
    print(f"[mla] modules={len(mlas)} b12x_latent="
          f"{sum(m._b12x_latent_wanted for m in mlas)} "
          f"sparse={sum(m._b12x_sparse_decode() for m in mlas)}")
    print(f"[moe] modules={len(mlps)}")

    tokenizer = Tokenizer.from_config(config)
    wave_prompts = None
    if args.wave_gate:
        if args.ctx <= args.private_tail or args.wave_count < 1:
            raise ValueError("wave gate requires ctx > private_tail and waves >= 1")
        shared = args.ctx - args.private_tail
        source_len = shared + args.wave_count * 4 * args.private_tail
        prompt_ids = build_prompt_ids(tokenizer, source_len)
        wave_prompts = []
        for wave in range(args.wave_count):
            prompts = []
            for row in range(4):
                tail_idx = wave * 4 + row
                tail_start = shared + tail_idx * args.private_tail
                tail = prompt_ids[:, tail_start:tail_start + args.private_tail]
                prompts.append(torch.cat([prompt_ids[:, :shared], tail], dim=1))
            wave_prompts.append(prompts)
        phase_prompts = []
        print(
            f"[prompt] waves={args.wave_count} ctx={args.ctx} "
            f"shared={shared} private_tail={args.private_tail}"
        )
    elif prompt_specs is None:
        prompt_ids = build_prompt_ids(tokenizer, args.ctx)
        phase_prompts = [prompt_ids] * len(phases)
        print(f"[prompt] {prompt_ids.shape[1]} tokens (wiki.utf8 head)")
    else:
        prompt_ids = build_prompt_ids(tokenizer, max(max(p) for p in prompt_specs))
        phase_prompts = [
            [prompt_ids[:, :length].contiguous() for length in phase]
            for phase in prompt_specs
        ]
        print(f"[prompt] specs={prompt_specs} (wiki.utf8 head)")

    gen = Generator(
        model=model, cache=cache, tokenizer=tokenizer,
        max_batch_size=max_b, max_chunk_size=args.max_chunk,
    )
    print(f"[gen] max_batch_size={gen.max_batch_size} "
          f"paged_indexer={gen.glm_paged_indexer_cache}", flush=True)

    parity = {
        "steps": 0,
        "rows": 0,
        "mismatched_steps": 0,
        "mismatched_rows": 0,
        "examples": [],
        "drift_examples": [],
        "cosine_min": 1.0,
        "cosine_sum": 0.0,
        "top32_overlap_min": 1.0,
        "top32_overlap_sum": 0.0,
        "symmetric_kl_max": 0.0,
        "symmetric_kl_sum": 0.0,
        "max_abs_delta": 0.0,
        "mean_abs_delta_sum": 0.0,
    }
    original_forward = None
    if args.dual_forward_parity:
        original_forward = install_dual_forward_parity(
            model, parity, args.dual_forward_candidate
        )
        print(
            "[parity] same-state row/"
            f"{args.dual_forward_candidate} concurrent forward enabled",
            flush=True,
        )

    if args.wave_gate:
        # The opt-in concurrent graph profile now defaults to throughput-first
        # batch math. GLM_CONCURRENT_BATCHED_MLA=0 restores the exact row path.
        print(
            "[wave] concurrent_batched_mla="
            f"{int(_glm_concurrent_batched_mla_enabled())} "
            f"override={os.environ.get('GLM_CONCURRENT_BATCHED_MLA', '<unset>')}",
            flush=True,
        )
        out = [{"wave_gate": run_wave_gate(
            gen, wave_prompts, max_new_base=args.wave_max_new
        )}]
    else:
        out = []
        for i, (b, mode, prompts) in enumerate(zip(phases, phase_modes, phase_prompts)):
            os.environ["GLM_CONCURRENT_BATCHED_MLA"] = \
                "1" if mode == "batched" else "0"
            lengths = (
                [int(prompts.shape[1])] * b
                if isinstance(prompts, torch.Tensor)
                else [int(prompt.shape[1]) for prompt in prompts]
            )
            out.append(run_phase(gen, prompts, b, args.warm, args.prof,
                                 f"B{b}-{mode}#{i}-L{'+'.join(map(str, lengths))}",
                                 mode, extra_new=args.extra_new))

    if original_forward is not None:
        model.forward = original_forward

    print("\n=== SUMMARY ===")
    if args.wave_gate:
        print(f"waves_completed={len(out[0]['wave_gate'])}")
    else:
        for r in out:
            print(f"{r['tag']}: {r['step_ms']:.2f} ms/step over {r['rec_steps']} steps "
                  f"-> aggregate {r['n_jobs'] / (r['step_ms'] / 1000):.2f} tok/s"
                  if r["step_ms"] == r["step_ms"] else f"{r['tag']}: no window")
        for i, ref in enumerate(out):
            if ref["mode"] != "row":
                continue
            candidate = next(
                (
                    item for item in out[i + 1:]
                    if item["n_jobs"] == ref["n_jobs"] and item["mode"] == "batched"
                ),
                None,
            )
            if candidate is not None:
                phase_parity = candidate["generated"] == ref["generated"]
                print(
                    f"PARITY B{ref['n_jobs']} row={ref['tag']} "
                    f"batched={candidate['tag']} identical={phase_parity}"
                )
    if args.dual_forward_parity:
        rows = max(1, parity["rows"])
        parity["argmax_agreement"] = \
            1.0 - parity["mismatched_rows"] / rows
        parity["cosine_mean"] = parity.pop("cosine_sum") / rows
        parity["top32_overlap_mean"] = \
            parity.pop("top32_overlap_sum") / rows
        parity["symmetric_kl_mean"] = \
            parity.pop("symmetric_kl_sum") / rows
        parity["mean_abs_delta"] = \
            parity.pop("mean_abs_delta_sum") / rows
        parity["quality_contract"] = {
            "argmax_agreement_min": 0.99,
            "top32_overlap_mean_min": 0.90,
            "symmetric_kl_mean_max": 0.05,
        }
        parity["quality_pass"] = bool(
            parity["argmax_agreement"] >= 0.99
            and parity["top32_overlap_mean"] >= 0.90
            and parity["symmetric_kl_mean"] <= 0.05
        )
        print(
            "DUAL PARITY "
            f"steps={parity['steps']} rows={parity['rows']} "
            f"mismatched_steps={parity['mismatched_steps']} "
            f"mismatched_rows={parity['mismatched_rows']} "
            f"argmax_agreement={parity['argmax_agreement']:.6f} "
            f"top32_overlap_min/mean="
            f"{parity['top32_overlap_min']:.6f}/"
            f"{parity['top32_overlap_mean']:.6f} "
            f"sym_kl_max/mean={parity['symmetric_kl_max']:.8g}/"
            f"{parity['symmetric_kl_mean']:.8g} "
            f"cosine_min/mean={parity['cosine_min']:.6f}/"
            f"{parity['cosine_mean']:.6f} "
            f"max/mean_abs={parity['max_abs_delta']:.6f}/"
            f"{parity['mean_abs_delta']:.6f} "
            f"quality_pass={parity['quality_pass']} "
            f"examples={parity['examples']} "
            f"drift_examples={parity['drift_examples']}"
        )
        out.append({"dual_forward_parity": parity})
    graph_state = segment_graph_snapshot(model)
    print(f"SEGMENT GRAPH STATE {graph_state}")
    out.append({"segment_graph_state": graph_state})
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"[json] {args.json_out}")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
