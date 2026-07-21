#!/usr/bin/env python3
"""Phase-3 BF16 runtime/tap gate for the GLM-5.2 DSpark checkpoint."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.util import cuda_sync_active

from GLM.bench_dflash_verify_window import _rewind_glm, _verify_params
from GLM.bench_mtp_verify_window import (
    build_input_ids,
    max_repeat_run,
    parse_reserve,
    round_page,
    set_sparse_config,
)


TARGET = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
DRAFT = "/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark"
PLACEMENT = "GLM/glm5_2_placement_8gpu_3bpw.yaml"
EXPECTED_MAP = (7, 22, 38, 54, 69)
WRONG_MAP = (8, 23, 39, 55, 70)
SPECULATORS_COMMIT = "6030a44f2f25c53c031d82caa46631311c1a920a"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--draft", default=DRAFT)
    parser.add_argument("--placement-yaml", default=PLACEMENT)
    parser.add_argument("--reserve", default="8,8,2,1,1,1,1,1")
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--second-length", type=int, default=192)
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument("--max-chunk", type=int, default=256)
    parser.add_argument("--speculators", default="/tmp/speculators-dspark-reference")
    parser.add_argument("--natural-text", action="store_true")
    return parser.parse_args()


def git_rev(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def tensor_summary(tensor: torch.Tensor) -> dict:
    finite = bool(torch.isfinite(tensor).all().item())
    summary = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "device": str(tensor.device),
        "finite": finite,
    }
    if not finite:
        summary.update({
            "nan_count": int(torch.isnan(tensor).sum().item()),
            "posinf_count": int(torch.isposinf(tensor).sum().item()),
            "neginf_count": int(torch.isneginf(tensor).sum().item()),
        })
    return summary


def max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.float() - right.float()).abs().max().item())


def projection_delta(left: torch.Tensor, right: torch.Tensor) -> dict:
    delta = (left.float() - right.float()).abs()
    return {
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
    }


def cache_position_summary(cache: Cache, params: dict, count: int) -> dict:
    if count <= 0:
        return {"finite": True, "nonzero": False, "positions": []}
    block_table = params["block_table"]
    cache_seqlens = params["cache_seqlens"]
    start = int(cache_seqlens[0].item())
    positions = sorted({start, start + count - 1})
    layer = next(iter(cache.layers.values()))
    samples = []
    finite = True
    nonzero = False
    for position in positions:
        page = int(block_table[0, position // PAGE_SIZE].item())
        offset = position % PAGE_SIZE
        tensors = [layer.k[page, offset]]
        if layer.v is not None:
            tensors.append(layer.v[page, offset])
        sample_finite = all(bool(torch.isfinite(t).all().item()) for t in tensors)
        sample_nonzero = any(bool((t != 0).any().item()) for t in tensors)
        finite &= sample_finite
        nonzero |= sample_nonzero
        samples.append({
            "logical": position,
            "page": page,
            "offset": offset,
            "finite": sample_finite,
            "nonzero": sample_nonzero,
        })
    return {"finite": finite, "nonzero": nonzero, "positions": samples}


def official_loaded_head_reference(output_head, block_hidden, anchor_token_ids, source):
    definitions_path = (
        Path(source)
        / "src/speculators/models/dspark/model_definitions.py"
    )
    spec = importlib.util.spec_from_file_location(
        "pinned_speculators_dspark_runtime_reference",
        definitions_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pinned DSpark definitions: {definitions_path}")
    definitions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(definitions)

    with torch.device("meta"):
        markov_head = definitions.MarkovHead(
            verifier_vocab_size=output_head.vocab_size,
            draft_vocab_size=output_head.vocab_size,
            markov_rank=output_head.markov_rank,
            hidden_size=output_head.hidden_size,
            head_type="vanilla",
        )
        confidence_head = definitions.ConfidenceHead(
            output_head.hidden_size + output_head.markov_rank
        )

    markov_head.markov_w1.weight = nn.Parameter(
        output_head.markov_w1_weight,
        requires_grad=False,
    )
    markov_head.markov_w2.weight = nn.Parameter(
        output_head.markov_w2_weight,
        requires_grad=False,
    )
    confidence_head.proj.weight = nn.Parameter(
        output_head.confidence_weight,
        requires_grad=False,
    )
    confidence_head.proj.bias = nn.Parameter(
        output_head.confidence_bias,
        requires_grad=False,
    )

    proposal_hidden = block_hidden[:, 1:8]
    base_logits = F.linear(
        proposal_hidden.to(output_head.raw_lm_head_weight.dtype),
        output_head.raw_lm_head_weight,
    )
    previous = anchor_token_ids.to(output_head.device)
    proposals = []
    biased_logits = []
    confidence_logits = []
    vllm_style_exact = True
    for position in range(7):
        previous_embedding = markov_head.prev_embeddings(previous)
        official_bias = markov_head.block_bias(
            prev_token_ids=previous.view(1, 1),
            hidden_states=proposal_hidden[:, position:position + 1],
            prev_emb=previous_embedding.view(1, 1, output_head.markov_rank),
        )[:, 0]
        vllm_style_bias = F.linear(
            F.embedding(previous, output_head.markov_w1_weight),
            output_head.markov_w2_weight,
        )
        vllm_style_exact &= torch.equal(official_bias, vllm_style_bias)
        logits = base_logits[:, position] + official_bias.to(base_logits.dtype)
        proposal = logits.argmax(dim=-1)
        features = torch.cat(
            [
                proposal_hidden[:, position],
                previous_embedding.to(proposal_hidden.dtype),
            ],
            dim=-1,
        )
        confidence_logit = confidence_head(
            features.to(confidence_head.proj.weight.dtype)
        ).float()
        proposals.append(proposal)
        biased_logits.append(logits)
        confidence_logits.append(confidence_logit)
        previous = proposal

    confidence_logits = torch.stack(confidence_logits, dim=1)
    return {
        "tokens": torch.stack(proposals, dim=1),
        "confidence": torch.sigmoid(confidence_logits),
        "base_logits": base_logits,
        "biased_logits": torch.stack(biased_logits, dim=1),
        "confidence_logits": confidence_logits,
        "vllm_style_exact": vllm_style_exact,
    }


def capture_union_prefill(generator, draft_model, input_ids, union_layers):
    captures = []
    original_update = draft_model.update_kv_from_target
    original_layers = set(draft_model.draft_verifier_params["export_state_layers"])

    def capture_only(target_hidden, cache, params, lengths=None):
        if lengths is not None:
            raise AssertionError("union capture is only valid during prompt prefill")
        if len(target_hidden) != len(union_layers):
            raise AssertionError(
                f"expected {len(union_layers)} target taps, got {len(target_hidden)}"
            )
        if not all(bool(torch.isfinite(t).all().item()) for t in target_hidden):
            raise AssertionError("non-finite target tap during union capture")
        captures.append({
            "states": [tensor.detach().cpu().clone() for tensor in target_hidden],
            "cache_seqlens": params["cache_seqlens"].detach().cpu().clone(),
        })

    draft_model.draft_verifier_params["export_state_layers"] = set(union_layers)
    draft_model.update_kv_from_target = capture_only
    job = Job(
        input_ids=input_ids,
        max_new_tokens=generator.num_draft_tokens + 17,
        sampler=GreedySampler(),
        use_prompt_cache=False,
        use_partial_prompt_cache=False,
    )
    generator.enqueue(job)
    generator.iterate_start_jobs([])
    try:
        while not job.is_prefill_done():
            job.prefill([])
    finally:
        draft_model.update_kv_from_target = original_update
        draft_model.draft_verifier_params["export_state_layers"] = original_layers

    if not captures:
        raise AssertionError("target prefill produced no DSpark tap captures")
    seq = job.sequences[0]
    return job, seq, captures


def populate_draft_cache(draft_model, draft_cache, block_table, captures, union, layers):
    indices = [union.index(layer) for layer in layers]
    summaries = []
    projected_states = []
    for capture in captures:
        params = {
            "block_table": block_table,
            "cache_seqlens": capture["cache_seqlens"],
        }
        draft_model.update_kv_from_target(
            target_hidden=[capture["states"][index] for index in indices],
            cache=draft_cache,
            params=params,
        )
        projected = params.get("target_hidden_cc")
        projected_states.append(projected.detach().cpu().clone())
        count = capture["states"][0].shape[1]
        summaries.append({
            "projected": tensor_summary(projected),
            "cache": cache_position_summary(draft_cache, params, count),
        })
    return summaries, projected_states


def vllm_reference_projection(draft_model, captures, union):
    """Independent fc -> RMSNorm expression for the pinned vLLM tap map."""
    indices = [union.index(layer) for layer in EXPECTED_MAP]
    projection = draft_model.input_layer.proj
    norm = draft_model.input_layer.norm
    weight = projection.inner.weight
    references = []
    for capture in captures:
        hidden = torch.cat(
            [
                capture["states"][index].to(
                    device=weight.device,
                    dtype=weight.dtype,
                )
                for index in indices
            ],
            dim=-1,
        )
        projected = torch.matmul(hidden, weight)
        variance = projected.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = projected.float() * torch.rsqrt(
            variance + norm.rms_norm_eps
        ) * norm.constant_scale
        normalized = normalized.to(projected.dtype)
        if norm.weight is not None:
            scale = (
                norm.weight
                if norm.constant_bias == 0.0
                else norm.weight + norm.constant_bias
            )
            normalized = normalized * scale
        references.append(normalized.half().detach().cpu())
    return references


def evaluate_map(
    label,
    layers,
    target,
    target_cache,
    draft_model,
    draft_cache,
    block_table,
    cache_position,
    current_id,
    captures,
    union,
    speculators,
    official_check=False,
):
    population, projected_states = populate_draft_cache(
        draft_model,
        draft_cache,
        block_table,
        captures,
        union,
        layers,
    )
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": draft_cache,
        "cache_seqlens": torch.tensor([cache_position], dtype=torch.int32),
    }
    state = draft_model.forward(input_ids=current_id, params=params)
    result, debug = draft_model.output_head.sample(
        state,
        params["dspark_anchor_token_ids"],
        params=params,
        return_debug=True,
    )
    state_summary = tensor_summary(state)
    query_cache = cache_position_summary(draft_cache, params, 8)
    debug_finite = all(
        bool(torch.isfinite(tensor).all().item()) for tensor in debug.values()
    )

    parity = None
    if official_check:
        reference = official_loaded_head_reference(
            draft_model.output_head,
            state,
            params["dspark_anchor_token_ids"],
            speculators,
        )
        parity = {
            "draft_ids_exact": bool(torch.equal(result.tokens, reference["tokens"])),
            "base_logits_max_abs": max_abs(debug["base_logits"], reference["base_logits"]),
            "biased_logits_max_abs": max_abs(
                debug["biased_logits"], reference["biased_logits"]
            ),
            "confidence_logits_max_abs": max_abs(
                debug["confidence_logits"], reference["confidence_logits"]
            ),
            "confidence_max_abs": max_abs(result.confidence, reference["confidence"]),
            "vllm_style_markov_bias_exact": reference["vllm_style_exact"],
        }

    window_ids = torch.cat((current_id, result.tokens.detach().cpu()), dim=-1)
    verify_params = _verify_params(
        target_cache,
        block_table,
        cache_position,
        8,
        EXPECTED_MAP,
    )
    try:
        target_logits = target.forward(input_ids=window_ids, params=verify_params)
        cuda_sync_active()
        proposal_logits = target_logits[:, :7].float()
        proposals = result.tokens.to(proposal_logits.device)
        target_ids = proposal_logits.argmax(dim=-1)
        proposal_log_probs = F.log_softmax(proposal_logits, dim=-1).gather(
            -1,
            proposals.unsqueeze(-1),
        ).squeeze(-1)
        matches = target_ids == proposals
        accepted = 0
        for match in matches[0].tolist():
            if not match:
                break
            accepted += 1
        target_ids_cpu = target_ids.detach().cpu().reshape(-1).tolist()
        log_probs_cpu = proposal_log_probs.detach().cpu().reshape(-1).tolist()
        top1_matches = int(matches.sum().item())
    finally:
        _rewind_glm(target, 8)

    summary = {
        "label": label,
        "layers": list(layers),
        "state": state_summary,
        "population": population,
        "query_cache": query_cache,
        "debug_finite": debug_finite,
        "draft_ids": result.tokens.detach().cpu().reshape(-1).tolist(),
        "confidence": result.confidence.detach().cpu().reshape(-1).tolist(),
        "target_ids": target_ids_cpu,
        "accepted_prefix": accepted,
        "top1_matches": top1_matches,
        "proposal_target_log_probs": log_probs_cpu,
        "mean_target_log_prob": sum(log_probs_cpu) / len(log_probs_cpu),
        "official_parity": parity,
    }
    summary["_projected_states"] = projected_states
    summary["_block_hidden"] = state.detach().cpu().clone()
    printable = {
        key: value for key, value in summary.items() if not key.startswith("_")
    }
    print(f"[map {label}] {json.dumps(printable, sort_keys=True)}", flush=True)
    return summary


class RuntimeRecorder:

    def __init__(self, draft_model, draft_cache):
        self.draft_model = draft_model
        self.draft_cache = draft_cache
        self.arm = None
        self.records = defaultdict(
            lambda: {"forwards": [], "samples": [], "updates": []}
        )
        self._original_forward = draft_model.forward
        self._original_update = draft_model.update_kv_from_target
        self._original_sample = draft_model.output_head.sample

    def install(self):
        def forward(input_ids, params):
            output = self._original_forward(input_ids=input_ids, params=params)
            cache_summary = cache_position_summary(
                self.draft_cache,
                params,
                output.shape[1],
            )
            self.records[self.arm]["forwards"].append({
                "input_shape": list(input_ids.shape),
                "cache_seqlen": int(params["cache_seqlens"][0].item()),
                "output": tensor_summary(output),
                "cache": cache_summary,
            })
            return output

        def update(target_hidden, cache, params, lengths=None):
            tap_summaries_before = [
                tensor_summary(tensor) for tensor in target_hidden
            ]
            output = self._original_update(
                target_hidden=target_hidden,
                cache=cache,
                params=params,
                lengths=lengths,
            )
            count = max(lengths) if lengths is not None else target_hidden[0].shape[1]
            tap_summaries_after = [
                tensor_summary(tensor) for tensor in target_hidden
            ]
            self.records[self.arm]["updates"].append({
                "base_cache_seqlen": int(params["cache_seqlens"][0].item()),
                "accepted_length": int(count) if lengths is not None else None,
                "tap_count": len(target_hidden),
                "tap_shapes": [list(tensor.shape) for tensor in target_hidden],
                "tap_summaries_before": tap_summaries_before,
                "tap_summaries_after": tap_summaries_after,
                "taps_finite_before": all(
                    summary["finite"] for summary in tap_summaries_before
                ),
                "taps_finite_after": all(
                    summary["finite"] for summary in tap_summaries_after
                ),
                "projected": tensor_summary(params["target_hidden_cc"]),
                "cache": cache_position_summary(cache, params, int(count)),
            })
            return output

        def sample(*args, **kwargs):
            requested_debug = kwargs.pop("return_debug", False)
            result, debug = self._original_sample(
                *args,
                **kwargs,
                return_debug=True,
            )
            self.records[self.arm]["samples"].append({
                "tokens": result.tokens.detach().cpu().reshape(-1).tolist(),
                "confidence": result.confidence.detach().cpu().reshape(-1).tolist(),
                "lengths": result.lengths.detach().cpu().reshape(-1).tolist(),
                "debug_finite": all(
                    bool(torch.isfinite(tensor).all().item())
                    for tensor in debug.values()
                ),
            })
            return (result, debug) if requested_debug else result

        self.draft_model.forward = forward
        self.draft_model.update_kv_from_target = update
        self.draft_model.output_head.sample = sample

    def restore(self):
        self.draft_model.forward = self._original_forward
        self.draft_model.update_kv_from_target = self._original_update
        self.draft_model.output_head.sample = self._original_sample

    def set_arm(self, arm):
        self.arm = arm


def drain_job(generator, job, recorder, arm, tokenizer):
    recorder.set_arm(arm)
    proposal_depth = generator.num_draft_tokens
    verify_window = proposal_depth + 1
    generated = []
    eos_result = None
    while generator.num_remaining_jobs():
        for result in generator.iterate():
            if result.get("stage") != "streaming":
                continue
            token_ids = result.get("token_ids")
            if token_ids is not None:
                generated.extend(token_ids.reshape(-1).tolist())
            if result.get("eos"):
                eos_result = result

    if eos_result is None:
        raise AssertionError(f"{arm} ended without an EOS result")
    records = recorder.records[arm]
    windows = len(records["samples"])
    verify_updates = [
        update for update in records["updates"]
        if update["accepted_length"] is not None
    ]
    continuity = True
    for index, update in enumerate(verify_updates):
        if index >= len(records["forwards"]):
            continuity = False
            break
        if records["forwards"][index]["cache_seqlen"] != update["base_cache_seqlen"]:
            continuity = False
        if index + 1 < len(records["forwards"]):
            expected = update["base_cache_seqlen"] + update["accepted_length"]
            if records["forwards"][index + 1]["cache_seqlen"] != expected:
                continuity = False

    text = tokenizer.decode(torch.tensor(generated, dtype=torch.long)) if generated else ""
    summary = {
        "arm": arm,
        "generated_tokens": len(generated),
        "unique": len(set(generated)),
        "max_run": max_repeat_run(generated),
        "text": text.replace("\x00", "<NUL>").replace("\n", "\\n")[:240],
        "accepted": int(job.accepted_draft_tokens),
        "rejected": int(job.rejected_draft_tokens),
        "windows": windows,
        "tokens_per_window": (
            1.0 + job.accepted_draft_tokens / windows if windows else None
        ),
        "continuity": continuity,
        "partial_acceptance_seen": any(
            1 <= update["accepted_length"] < verify_window
            for update in verify_updates
        ),
        "tap_count_ok": all(update["tap_count"] == 5 for update in records["updates"]),
        "finite": all(
            forward["output"]["finite"]
            and forward["cache"]["finite"]
            and forward["cache"]["nonzero"]
            for forward in records["forwards"]
        ) and all(
            sample["debug_finite"]
            and all(0.0 <= value <= 1.0 for value in sample["confidence"])
            and sample["lengths"] == [proposal_depth]
            for sample in records["samples"]
        ) and all(
            update["taps_finite_before"]
            and update["projected"]["finite"]
            and update["cache"]["finite"]
            and update["cache"]["nonzero"]
            for update in records["updates"]
        ),
    }
    print(f"[request {arm}] {json.dumps(summary, sort_keys=True)}", flush=True)
    return summary


def print_gpu_inventory():
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        print(
            f"[gpu] cuda:{index} {torch.cuda.get_device_name(index)} "
            f"free={free / 2**30:.2f}GiB total={total / 2**30:.2f}GiB",
            flush=True,
        )


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    speculators = Path(args.speculators).resolve()
    if git_rev(speculators) != SPECULATORS_COMMIT:
        raise RuntimeError("unexpected pinned Speculators revision")
    if args.length < 16 or args.second_length < 16:
        raise ValueError("both request lengths must be at least 16 tokens")
    if args.new_tokens < 8:
        raise ValueError("--new-tokens must be at least 8")

    union = tuple(sorted(set(EXPECTED_MAP) | set(WRONG_MAP)))
    cache_size = round_page(
        max(args.length, args.second_length) + args.new_tokens + 8
    )
    print(
        f"[config] code={git_rev(repo_root)} target={args.target} draft={args.draft} "
        f"placement={args.placement_yaml} reserve={args.reserve} "
        f"lengths={args.length}/{args.second_length} new={args.new_tokens} "
        f"cache={cache_size} chunk={args.max_chunk} union={union}",
        flush=True,
    )
    print_gpu_inventory()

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
        max_output_size=8,
    )
    set_sparse_config(
        [module for module in target if isinstance(module, MLA)],
        sparse=True,
    )
    print(f"[target load] devices={target.active_devices}", flush=True)
    print_gpu_inventory()

    draft_config = Config.from_directory(args.draft)
    draft_model = Model.from_config(draft_config)
    if tuple(draft_config.target_layer_ids) != EXPECTED_MAP:
        raise AssertionError(
            f"checkpoint map {draft_config.target_layer_ids} != {EXPECTED_MAP}"
        )
    draft_cache = Cache(
        draft_model,
        max_num_tokens=cache_size,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    draft_device = torch.device(args.draft_device)
    draft_model.load(
        device=draft_device,
        progressbar=True,
        max_chunk_size=8,
        max_output_size=8,
    )
    print(f"[draft load] devices={draft_model.active_devices}", flush=True)
    print_gpu_inventory()

    tokenizer = Tokenizer.from_config(target_config)
    generator = Generator(
        model=target,
        cache=target_cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
        max_batch_size=1,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=7,
        dspark_mode="shadow",
    )
    first_ids = build_input_ids(
        tokenizer,
        target,
        args.length,
        natural_text=args.natural_text,
    )
    first_job, first_seq, captures = capture_union_prefill(
        generator,
        draft_model,
        first_ids,
        union,
    )
    cache_position = int(first_seq.kv_position)
    current_id = first_ids[:, -1:].contiguous()
    print(
        f"[capture] chunks={len(captures)} cache_position={cache_position} "
        f"tap_shapes={[list(t.shape) for t in captures[-1]['states']]}",
        flush=True,
    )

    shifted = evaluate_map(
        "shifted",
        EXPECTED_MAP,
        target,
        target_cache,
        draft_model,
        draft_cache,
        first_seq.block_index_tensor,
        cache_position,
        current_id,
        captures,
        union,
        speculators,
        official_check=True,
    )
    wrong = evaluate_map(
        "wrong_unshifted",
        WRONG_MAP,
        target,
        target_cache,
        draft_model,
        draft_cache,
        first_seq.block_index_tensor,
        cache_position,
        current_id,
        captures,
        union,
        speculators,
    )
    vllm_projection = vllm_reference_projection(draft_model, captures, union)
    shifted_projection_deltas = [
        projection_delta(actual, reference)
        for actual, reference in zip(
            shifted["_projected_states"],
            vllm_projection,
        )
    ]
    wrong_projection_deltas = [
        projection_delta(actual, reference)
        for actual, reference in zip(
            wrong["_projected_states"],
            vllm_projection,
        )
    ]
    hidden_delta = projection_delta(
        shifted["_block_hidden"],
        wrong["_block_hidden"],
    )
    shifted_wins = all(
        shifted_delta["max_abs"] < wrong_delta["max_abs"]
        and shifted_delta["mean_abs"] < wrong_delta["mean_abs"]
        for shifted_delta, wrong_delta in zip(
            shifted_projection_deltas,
            wrong_projection_deltas,
        )
    ) and hidden_delta["max_abs"] > 0
    print(
        "[map reference] "
        + json.dumps({
            "shifted_projection_delta": shifted_projection_deltas,
            "wrong_projection_delta": wrong_projection_deltas,
            "shifted_vs_wrong_block_hidden": hidden_delta,
            "shifted_wins": shifted_wins,
        }, sort_keys=True),
        flush=True,
    )
    if not shifted_wins:
        raise AssertionError(
            "shifted export map did not beat the vLLM projection reference"
        )
    parity = shifted["official_parity"]
    if not parity["draft_ids_exact"] or not parity["vllm_style_markov_bias_exact"]:
        raise AssertionError(f"runtime official-reference token mismatch: {parity}")
    if max(
        parity["base_logits_max_abs"],
        parity["biased_logits_max_abs"],
        parity["confidence_logits_max_abs"],
        parity["confidence_max_abs"],
    ) > 5e-4:
        raise AssertionError(f"runtime official-reference numeric mismatch: {parity}")

    populate_draft_cache(
        draft_model,
        draft_cache,
        first_seq.block_index_tensor,
        captures,
        union,
        EXPECTED_MAP,
    )
    draft_model.draft_verifier_params["export_state_layers"] = set(EXPECTED_MAP)
    recorder = RuntimeRecorder(draft_model, draft_cache)
    recorder.install()
    try:
        first = drain_job(
            generator,
            first_job,
            recorder,
            "expected_request_1",
            tokenizer,
        )
        second_ids = build_input_ids(
            tokenizer,
            target,
            args.second_length,
            natural_text=False,
        )
        second_job = Job(
            input_ids=second_ids,
            max_new_tokens=args.new_tokens,
            sampler=GreedySampler(),
            use_prompt_cache=False,
            use_partial_prompt_cache=False,
        )
        generator.enqueue(second_job)
        second = drain_job(
            generator,
            second_job,
            recorder,
            "expected_request_2",
            tokenizer,
        )
    finally:
        recorder.restore()

    for request in (first, second):
        if request["generated_tokens"] < 4 or request["unique"] < 4:
            raise AssertionError(f"degenerate generation: {request}")
        if request["max_run"] > 4:
            raise AssertionError(f"repetitive generation: {request}")
        if not request["finite"] or not request["tap_count_ok"]:
            raise AssertionError(f"non-finite DSpark runtime state: {request}")
        if not request["continuity"]:
            raise AssertionError(f"draft-cache continuity failure: {request}")
    if not (first["partial_acceptance_seen"] or second["partial_acceptance_seen"]):
        raise AssertionError("no partial-acceptance window observed for the rewind gate")

    final = {
        "gate": "PASS",
        "shifted_map_wins": shifted_wins,
        "shifted": {
            "accepted_prefix": shifted["accepted_prefix"],
            "top1_matches": shifted["top1_matches"],
            "mean_target_log_prob": shifted["mean_target_log_prob"],
        },
        "wrong_unshifted": {
            "accepted_prefix": wrong["accepted_prefix"],
            "top1_matches": wrong["top1_matches"],
            "mean_target_log_prob": wrong["mean_target_log_prob"],
        },
        "official_parity": parity,
        "projection_reference": {
            "shifted": shifted_projection_deltas,
            "wrong_unshifted": wrong_projection_deltas,
            "block_hidden_delta": hidden_delta,
        },
        "requests": [first, second],
    }
    print(f"[final] {json.dumps(final, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
