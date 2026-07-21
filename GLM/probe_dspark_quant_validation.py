#!/usr/bin/env python3
"""Phase-4 raw-BF16 versus 8-bit DSpark production-placement gate."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.util import cuda_sync_active

from GLM.bench_dflash_verify_window import _rewind_glm, _verify_params
from GLM.bench_mtp_verify_window import (
    build_input_ids,
    parse_reserve,
    round_page,
    set_sparse_config,
)
from GLM.probe_dspark_runtime import (
    RuntimeRecorder,
    cache_position_summary,
    capture_union_prefill,
    drain_job,
    git_rev,
    populate_draft_cache,
    print_gpu_inventory,
    tensor_summary,
)


TARGET = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
RAW_DRAFT = "/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark"
QUANT_DRAFT = "/mnt/nvme2n1/gallama2/models/GLM-5.2-DSpark-exl3-8bit-mul1-markov-bf16"
PLACEMENT = "GLM/glm5_2_placement_8gpu_3bpw.yaml"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--raw-draft", default=RAW_DRAFT)
    parser.add_argument("--quant-draft", default=QUANT_DRAFT)
    parser.add_argument("--placement-yaml", default=PLACEMENT)
    parser.add_argument("--reserve", default="8,8,2,1,1,1,1,1")
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--second-length", type=int, default=192)
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument("--max-chunk", type=int, default=256)
    parser.add_argument("--cache-tokens", type=int, default=32768)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--natural-text", action="store_true")
    return parser.parse_args()


def allocated_bytes() -> list[int]:
    cuda_sync_active()
    return [torch.cuda.memory_allocated(index) for index in range(torch.cuda.device_count())]


def byte_delta(after: list[int], before: list[int]) -> list[int]:
    return [right - left for right, left in zip(after, before)]


def cache_bytes(cache: Cache) -> int:
    seen = set()
    total = 0
    for layer in cache.layers.values():
        for tensor in (layer.k, layer.v):
            if tensor is None or tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            total += tensor.numel() * tensor.element_size()
    return total


def candidate_from_captures(
    label,
    model,
    draft_cache,
    target,
    target_cache,
    block_table,
    cache_position,
    current_id,
    captures,
    export_map,
    block_size,
    target_logits_override=None,
):
    population, _ = populate_draft_cache(
        model,
        draft_cache,
        block_table,
        captures,
        export_map,
        export_map,
    )
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": draft_cache,
        "cache_seqlens": torch.tensor([cache_position], dtype=torch.int32),
    }
    state = model.forward(input_ids=current_id, params=params)
    result, debug = model.output_head.sample(
        state,
        params["dspark_anchor_token_ids"],
        params=params,
        return_debug=True,
    )
    query_cache = cache_position_summary(draft_cache, params, block_size)

    if target_logits_override is None:
        window_ids = torch.cat((current_id, result.tokens.detach().cpu()), dim=-1)
        verify_params = _verify_params(
            target_cache,
            block_table,
            cache_position,
            block_size,
            export_map,
        )
        try:
            target_logits = target.forward(input_ids=window_ids, params=verify_params)
            cuda_sync_active()
            proposal_logits = target_logits[:, :block_size - 1].float()
        finally:
            _rewind_glm(target, block_size)
    else:
        proposal_logits = target_logits_override.float()
    proposals = result.tokens.to(proposal_logits.device)
    target_ids = proposal_logits.argmax(dim=-1)
    target_log_probs = F.log_softmax(proposal_logits, dim=-1).gather(
        -1,
        proposals.unsqueeze(-1),
    ).squeeze(-1)
    matches = target_ids == proposals
    accepted = 0
    for match in matches[0].tolist():
        if not match:
            break
        accepted += 1

    confidence = result.confidence.detach().cpu()
    match_labels = matches.detach().cpu().float()
    summary = {
        "label": label,
        "state": tensor_summary(state),
        "population": population,
        "query_cache": query_cache,
        "draft_ids": result.tokens.detach().cpu().reshape(-1).tolist(),
        "confidence": confidence.reshape(-1).tolist(),
        "fixed_lengths": result.lengths.detach().cpu().reshape(-1).tolist(),
        "target_ids": target_ids.detach().cpu().reshape(-1).tolist(),
        "accepted_prefix": accepted,
        "top1_matches": int(matches.sum().item()),
        "mean_target_log_prob": float(target_log_probs.mean().item()),
        "diagnostic_brier": float((confidence - match_labels).square().mean().item()),
    }
    print(f"[candidate {label}] {json.dumps(summary, sort_keys=True)}", flush=True)
    return {
        "summary": summary,
        "base_logits": debug["base_logits"].detach().cpu(),
        "biased_logits": debug["biased_logits"].detach().cpu(),
        "confidence": confidence,
        "target_logits": proposal_logits.detach().cpu(),
    }


def topk_overlap(left: torch.Tensor, right: torch.Tensor, top_k: int) -> list[float]:
    left_ids = left.float().topk(top_k, dim=-1).indices.reshape(-1, top_k)
    right_ids = right.float().topk(top_k, dim=-1).indices.reshape(-1, top_k)
    overlaps = []
    for left_row, right_row in zip(left_ids, right_ids):
        overlaps.append(
            len(set(left_row.tolist()).intersection(right_row.tolist())) / top_k
        )
    return overlaps


def selected_reach_lengths(confidence: torch.Tensor) -> dict[str, int]:
    reach = confidence.float().cumprod(dim=-1)[0]
    return {
        str(threshold): max(1, int((reach >= threshold).sum().item()))
        for threshold in (0.2, 0.1, 0.05, 0.01)
    }


def compare_candidates(raw, quant, top_k: int) -> dict:
    raw_base = raw["base_logits"]
    quant_base = quant["base_logits"]
    raw_biased = raw["biased_logits"]
    quant_biased = quant["biased_logits"]
    confidence_delta = (raw["confidence"].float() - quant["confidence"].float()).abs()
    raw_lengths = selected_reach_lengths(raw["confidence"])
    quant_lengths = selected_reach_lengths(quant["confidence"])
    base_overlaps = topk_overlap(raw_base, quant_base, top_k)
    biased_overlaps = topk_overlap(raw_biased, quant_biased, top_k)
    raw_ids = raw["summary"]["draft_ids"]
    quant_ids = quant["summary"]["draft_ids"]
    exact_prefix = 0
    for raw_id, quant_id in zip(raw_ids, quant_ids):
        if raw_id != quant_id:
            break
        exact_prefix += 1
    # At the first mismatching proposal, both arms still use the same previous
    # token and their biased logits are comparable. All later Markov rows are
    # conditioned on different tokens, so top-k overlap there is not a valid
    # quantization metric.
    comparable_biased_rows = min(exact_prefix + 1, len(biased_overlaps))
    comparison = {
        "draft_token_matches": sum(
            left == right
            for left, right in zip(
                raw_ids,
                quant_ids,
            )
        ),
        "draft_exact_prefix": exact_prefix,
        "base_top1_matches": int(
            (raw_base.argmax(dim=-1) == quant_base.argmax(dim=-1)).sum().item()
        ),
        "biased_top1_matches": int(
            (raw_biased.argmax(dim=-1) == quant_biased.argmax(dim=-1)).sum().item()
        ),
        "base_topk_overlap": base_overlaps,
        "biased_topk_overlap": biased_overlaps,
        "biased_topk_comparable_rows": comparable_biased_rows,
        "biased_topk_overlap_comparable": biased_overlaps[
            :comparable_biased_rows
        ],
        "base_logit_max_abs": float((raw_base.float() - quant_base.float()).abs().max().item()),
        "biased_logit_max_abs": float((raw_biased.float() - quant_biased.float()).abs().max().item()),
        "confidence_max_abs": float(confidence_delta.max().item()),
        "confidence_mean_abs": float(confidence_delta.mean().item()),
        "diagnostic_brier_delta": abs(
            raw["summary"]["diagnostic_brier"]
            - quant["summary"]["diagnostic_brier"]
        ),
        "reach_selected_lengths_raw": raw_lengths,
        "reach_selected_lengths_quant": quant_lengths,
        "reach_selected_length_agreement": sum(
            raw_lengths[key] == quant_lengths[key] for key in raw_lengths
        ),
    }
    return comparison


def finish_job(generator):
    while generator.num_remaining_jobs():
        generator.iterate()


def recorder_health(recorder: RuntimeRecorder, arm: str) -> dict:
    records = recorder.records[arm]
    forward_nonfinite = []
    forward_zero_cache = []
    for index, forward in enumerate(records["forwards"]):
        if not forward["output"]["finite"] or not forward["cache"]["finite"]:
            forward_nonfinite.append(index)
        if not forward["cache"]["nonzero"]:
            forward_zero_cache.append(index)

    sample_nonfinite = []
    sample_bad_confidence = []
    for index, sample in enumerate(records["samples"]):
        if not sample["debug_finite"]:
            sample_nonfinite.append(index)
        if not all(0.0 <= value <= 1.0 for value in sample["confidence"]):
            sample_bad_confidence.append(index)

    update_nonfinite = []
    update_nonfinite_details = []
    update_postconsume_tap_nonfinite = []
    update_postconsume_tap_nonfinite_details = []
    update_zero_cache = []
    for index, update in enumerate(records["updates"]):
        if (
            not update["taps_finite_before"]
            or not update["projected"]["finite"]
            or not update["cache"]["finite"]
        ):
            update_nonfinite.append(index)
            update_nonfinite_details.append({
                "index": index,
                "base_cache_seqlen": update["base_cache_seqlen"],
                "accepted_length": update["accepted_length"],
                "tap_summaries_before": update["tap_summaries_before"],
                "tap_summaries_after": update["tap_summaries_after"],
                "projected": update["projected"],
                "cache": update["cache"],
            })
        if not update["taps_finite_after"]:
            update_postconsume_tap_nonfinite.append(index)
            update_postconsume_tap_nonfinite_details.append({
                "index": index,
                "base_cache_seqlen": update["base_cache_seqlen"],
                "accepted_length": update["accepted_length"],
                "tap_summaries_before": update["tap_summaries_before"],
                "tap_summaries_after": update["tap_summaries_after"],
            })
        if not update["cache"]["nonzero"]:
            update_zero_cache.append(index)

    return {
        "forward_nonfinite": forward_nonfinite,
        "forward_zero_cache": forward_zero_cache,
        "sample_nonfinite": sample_nonfinite,
        "sample_bad_confidence": sample_bad_confidence,
        "update_nonfinite": update_nonfinite,
        "update_nonfinite_details": update_nonfinite_details,
        "update_postconsume_tap_nonfinite": update_postconsume_tap_nonfinite,
        "update_postconsume_tap_nonfinite_details": (
            update_postconsume_tap_nonfinite_details
        ),
        "update_zero_cache": update_zero_cache,
        "all_finite": not any(
            (
                forward_nonfinite,
                sample_nonfinite,
                sample_bad_confidence,
                update_nonfinite,
            )
        ),
        "all_cache_samples_nonzero": not any(
            (forward_zero_cache, update_zero_cache)
        ),
    }


def main():
    args = parse_args()
    if args.cache_tokens < 32768:
        raise ValueError("Phase-4 fit gate requires at least a 32k draft cache")
    if not 1 <= args.top_k <= 128:
        raise ValueError("--top-k must be in [1, 128]")

    raw_config = Config.from_directory(args.raw_draft)
    quant_config = Config.from_directory(args.quant_draft)
    if raw_config.block_size != quant_config.block_size:
        raise ValueError(
            "raw/quant DSpark block-size mismatch: "
            f"{raw_config.block_size} != {quant_config.block_size}"
        )
    if raw_config.target_layer_ids != quant_config.target_layer_ids:
        raise ValueError("raw/quant DSpark target export maps differ")
    block_size = raw_config.block_size
    num_draft_tokens = raw_config.default_draft_size
    export_map = tuple(raw_config.target_layer_ids)

    cache_size = round_page(
        max(
            args.cache_tokens + args.new_tokens + block_size,
            args.length + args.new_tokens + block_size,
            args.second_length + args.new_tokens + block_size,
        )
    )
    print(
        f"[config] code={git_rev(Path(__file__).resolve().parents[1])} "
        f"target={args.target} raw={args.raw_draft} quant={args.quant_draft} "
        f"placement={args.placement_yaml} reserve={args.reserve} "
        f"lengths={args.length}/{args.second_length} new={args.new_tokens} "
        f"cache={cache_size} chunk={args.max_chunk} block={block_size} "
        f"proposals={num_draft_tokens} exports={export_map}",
        flush=True,
    )
    print_gpu_inventory()
    draft_device = torch.device(args.draft_device)

    # Stage A: capture one raw-BF16 target/draft reference. Target taps and
    # verifier logits are retained on CPU so Stage B can replay exactly the
    # same target state without keeping both draft models resident.
    reference_initial = allocated_bytes()

    target_config = Config.from_directory(args.target)
    target = Model.from_config(target_config)
    target_cache = Cache(
        target,
        max_num_tokens=cache_size,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    target.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml,
        tensor_p=True,
        max_chunk_size=args.max_chunk,
        max_output_size=block_size,
    )
    set_sparse_config(
        [module for module in target if isinstance(module, MLA)],
        sparse=True,
    )
    after_target = allocated_bytes()
    print(f"[reference target load] devices={target.active_devices}", flush=True)

    raw_model = Model.from_config(raw_config)
    raw_cache = Cache(
        raw_model,
        max_num_tokens=cache_size,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    before_raw = allocated_bytes()
    raw_model.load(
        device=draft_device,
        progressbar=True,
        max_chunk_size=block_size,
        max_output_size=block_size,
    )
    after_raw = allocated_bytes()
    reference_memory = {
        "target_and_32k_cache_delta": byte_delta(after_target, reference_initial),
        "target_cache_storage": cache_bytes(target_cache),
        "raw_weight_and_32k_cache_delta": byte_delta(after_raw, before_raw),
        "raw_cache_storage": cache_bytes(raw_cache),
        "allocated": after_raw,
    }
    print(f"[reference memory] {json.dumps(reference_memory, sort_keys=True)}", flush=True)
    print_gpu_inventory()

    tokenizer = Tokenizer.from_config(target_config)
    raw_generator = Generator(
        model=target,
        cache=target_cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
        max_batch_size=1,
        draft_model=raw_model,
        draft_cache=raw_cache,
        num_draft_tokens=num_draft_tokens,
        dspark_mode="shadow",
    )
    input_ids = build_input_ids(
        tokenizer,
        target,
        args.length,
        natural_text=args.natural_text,
    )
    raw_job, raw_seq, captures = capture_union_prefill(
        raw_generator,
        raw_model,
        input_ids,
        export_map,
    )
    cache_position = int(raw_seq.kv_position)
    current_id = input_ids[:, -1:].contiguous()
    block_table = raw_seq.block_index_tensor.detach().cpu().clone()
    print(
        f"[capture] chunks={len(captures)} cache_position={cache_position} "
        f"tap_shapes={[list(t.shape) for t in captures[-1]['states']]}",
        flush=True,
    )

    raw = candidate_from_captures(
        "raw_bf16",
        raw_model,
        raw_cache,
        target,
        target_cache,
        block_table,
        cache_position,
        current_id,
        captures,
        export_map,
        block_size,
    )
    reference_target_logits = raw["target_logits"]

    finish_job(raw_generator)
    raw_model.unload()
    target.unload()
    del raw_generator, raw_job, raw_seq, raw_cache, raw_model
    del target_cache, target
    gc.collect()
    torch.cuda.empty_cache()

    # Stage B: clean production target + quantized draft, both with 32k FP16
    # caches. This is the actual placement/fit and generation configuration.
    production_initial = allocated_bytes()
    target_config = Config.from_directory(args.target)
    target = Model.from_config(target_config)
    target_cache = Cache(
        target,
        max_num_tokens=cache_size,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    target.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml,
        tensor_p=True,
        max_chunk_size=args.max_chunk,
        max_output_size=block_size,
    )
    set_sparse_config(
        [module for module in target if isinstance(module, MLA)],
        sparse=True,
    )
    after_production_target = allocated_bytes()
    print(f"[production target load] devices={target.active_devices}", flush=True)

    quant_model = Model.from_config(quant_config)
    quant_cache = Cache(
        quant_model,
        max_num_tokens=cache_size,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    before_quant = allocated_bytes()
    quant_model.load(
        device=draft_device,
        progressbar=True,
        max_chunk_size=block_size,
        max_output_size=block_size,
    )
    after_quant = allocated_bytes()
    quant_model.attach_to(target)

    production_memory = {
        "target_and_32k_cache_delta": byte_delta(
            after_production_target,
            production_initial,
        ),
        "target_cache_storage": cache_bytes(target_cache),
        "quant_weight_and_32k_cache_delta": byte_delta(after_quant, before_quant),
        "quant_cache_storage": cache_bytes(quant_cache),
        "allocated": after_quant,
    }
    memory = {
        "reference": reference_memory,
        "production": production_memory,
    }
    print(f"[production memory] {json.dumps(production_memory, sort_keys=True)}", flush=True)
    print_gpu_inventory()

    quant = candidate_from_captures(
        "quant_8bit_mul1",
        quant_model,
        quant_cache,
        None,
        None,
        block_table,
        cache_position,
        current_id,
        captures,
        export_map,
        block_size,
        target_logits_override=reference_target_logits,
    )
    comparison = compare_candidates(raw, quant, args.top_k)
    print(f"[comparison] {json.dumps(comparison, sort_keys=True)}", flush=True)

    minimum_top1_matches = max(1, num_draft_tokens - 2)
    if comparison["draft_token_matches"] < minimum_top1_matches:
        raise AssertionError(f"catastrophic draft top-1 loss: {comparison}")
    if (
        comparison["base_top1_matches"] < minimum_top1_matches
        or comparison["biased_top1_matches"] < minimum_top1_matches
    ):
        raise AssertionError(f"catastrophic head top-1 loss: {comparison}")
    if min(
        comparison["base_topk_overlap"]
        + comparison["biased_topk_overlap_comparable"]
    ) < 0.5:
        raise AssertionError(f"catastrophic top-k overlap loss: {comparison}")
    if comparison["confidence_max_abs"] > 0.08:
        raise AssertionError(f"excessive confidence drift: {comparison}")
    if comparison["reach_selected_length_agreement"] < 3:
        raise AssertionError(f"unstable diagnostic depth selection: {comparison}")
    if quant["summary"]["accepted_prefix"] + 1 < raw["summary"]["accepted_prefix"]:
        raise AssertionError("quantized short-fixture accepted prefix regressed by >1")

    quant_generator = Generator(
        model=target,
        cache=target_cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
        max_batch_size=1,
        draft_model=quant_model,
        draft_cache=quant_cache,
        num_draft_tokens=num_draft_tokens,
        dspark_mode="shadow",
    )
    recorder = RuntimeRecorder(quant_model, quant_cache)
    recorder.install()
    requests = []
    try:
        for arm, length, natural in (
            ("quant_request_1", args.length, args.natural_text),
            ("quant_request_2", args.second_length, False),
        ):
            request_ids = build_input_ids(
                tokenizer,
                target,
                length,
                natural_text=natural,
            )
            job = Job(
                input_ids=request_ids,
                max_new_tokens=args.new_tokens,
                sampler=GreedySampler(),
                use_prompt_cache=False,
                use_partial_prompt_cache=False,
            )
            quant_generator.enqueue(job)
            requests.append(drain_job(quant_generator, job, recorder, arm, tokenizer))
    finally:
        recorder.restore()

    health = {
        request["arm"]: recorder_health(recorder, request["arm"])
        for request in requests
    }
    print(f"[runtime health] {json.dumps(health, sort_keys=True)}", flush=True)

    for request in requests:
        if request["generated_tokens"] < 4 or request["unique"] < 4:
            raise AssertionError(f"degenerate quantized generation: {request}")
        if request["max_run"] > 4:
            raise AssertionError(f"repetitive quantized generation: {request}")
        if not health[request["arm"]]["all_finite"] or not request["tap_count_ok"]:
            raise AssertionError(f"invalid quantized runtime state: {request}")
        if not health[request["arm"]]["all_cache_samples_nonzero"]:
            raise AssertionError(f"zero quantized cache sample: {request}")
        if not request["continuity"]:
            raise AssertionError(f"quantized cache continuity failure: {request}")
    if not any(request["partial_acceptance_seen"] for request in requests):
        raise AssertionError("quantized generation did not exercise partial acceptance")

    final = {
        "gate": "PASS",
        "cache_tokens": cache_size,
        "memory": memory,
        "raw": raw["summary"],
        "quant": quant["summary"],
        "comparison": comparison,
        "requests": requests,
        "runtime_health": health,
    }
    print(f"[final] {json.dumps(final, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
