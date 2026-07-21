#!/usr/bin/env python3
"""Run the Phase 6 multi-turn agentic RAM-L2 production gate."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import statistics
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, CacheLayer_quant, Config, Generator, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.pagetable import tensor_hash_checksum
from probe_host_l2_phase3_sparse import max_run, run_request


DEFAULT_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
DEFAULT_PLACEMENT = "GLM/glm5_2_placement_8gpu_3p1_64k_cache_balanced.yaml"
_CODE_CORPUS: str | None = None


def load_code_corpus() -> str:
    global _CODE_CORPUS
    if _CODE_CORPUS is None:
        repo_root = Path(__file__).resolve().parent.parent
        chunks = []
        for source_root in (repo_root / "exllamav3", repo_root / "GLM"):
            for path in sorted(source_root.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                chunks.append(
                    f"\n# File: {path.relative_to(repo_root)}\n"
                    f"{path.read_text(errors='replace')}\n"
                )
        _CODE_CORPUS = "".join(chunks)
        if not _CODE_CORPUS:
            raise RuntimeError("the local Python code corpus is empty")
    return _CODE_CORPUS


def exact_tokens(tokenizer, text: str, length: int) -> torch.Tensor:
    source = tokenizer.encode(text, encode_special_tokens=True)[0]
    if not source.numel():
        raise ValueError("token source is empty")
    return source.repeat(1 + length // source.numel())[:length].unsqueeze(0).contiguous()


def build_shared_prefix(tokenizer, length: int) -> torch.Tensor:
    corpus = load_code_corpus()
    return exact_tokens(
        tokenizer,
        (
            "<system> You are an engineering agent maintaining a Python CUDA inference service. "
            "The repository uses immutable 256-token cache pages, chained prefix hashes, sparse DSA "
            "selection, exact layer placement, bounded queues, and atomic publication. Inspect ownership "
            "and concurrency invariants before editing. Preserve user changes, add focused tests, measure "
            "both prompt prefill and token decode, and report coherent generation with every speed result. "
            "Repository files include a scheduler, cache manager, worker pool, CUDA graph capture, paged "
            "latent attention, and transfer metrics. </system>\n\n"
            f"{corpus}"
        ),
        length,
    )


def build_branch_prompt(
    tokenizer,
    shared: torch.Tensor,
    label: str,
    total_length: int,
) -> torch.Tensor:
    suffix_length = total_length - shared.shape[1]
    corpus = load_code_corpus()
    offset = 0 if label == "ALPHA" else len(corpus) // 3
    branch_corpus = corpus[offset:] + corpus[:offset]
    suffix = exact_tokens(
        tokenizer,
        (
            f"<conversation branch={label}> The user asks for a review of worker {label}. "
            "A worker claims a ready task, validates dependencies and capacity, runs one bounded batch, "
            "records elapsed time and correctness, then publishes either a value or a typed failure. "
            "Explain cancellation races, page ownership, rollback behavior, tests, and operational metrics. "
            "Use a concrete Python-oriented analysis and do not omit the sparse high-context path.\n\n"
            f"{branch_corpus}"
        ),
        suffix_length,
    )
    return torch.cat((shared, suffix), dim=1).contiguous()


def build_pressure_prompt(tokenizer, label: str, length: int) -> torch.Tensor:
    corpus = load_code_corpus()
    offset = len(corpus) // 2 if label == "GAMMA" else len(corpus) // 5
    pressure_corpus = corpus[offset:] + corpus[:offset]
    return exact_tokens(
        tokenizer,
        (
            f"<independent-session-{label}> This unrelated long agent session audits a distributed build "
            "coordinator. It has its own system prompt, repository state, task graph, logs, identifiers, "
            "and failure history. Review bounded admission, dependency resolution, worker shutdown, retry "
            "backoff, result durability, timing, and integration tests. Session identity is {label}; none "
            "of its prefix pages are shared with the cache-service conversations.\n\n"
            f"{pressure_corpus}"
        ),
        length,
    )


def build_tool_suffix(tokenizer, label: str, length: int) -> torch.Tensor:
    corpus = load_code_corpus()
    offset = len(corpus) // 4 if label.endswith("2") else 3 * len(corpus) // 4
    tool_snapshot = corpus[offset:] + corpus[:offset]
    return exact_tokens(
        tokenizer,
        (
            f"<tool_result id={label}> pytest completed successfully; the transfer trace reports no "
            "partial publication, no schema mismatch, bounded staging, and stable device ownership. "
            f"</tool_result> <user> Continue turn {label}: interpret the evidence, identify the remaining "
            "race, and propose the smallest validated change. </user>\n"
            "<tool_file_snapshot>\n"
            f"{tool_snapshot}"
        ),
        length,
    )


def full_page_hashes(tokens: torch.Tensor) -> list[bytes]:
    page_count = (tokens.shape[1] - 1) // PAGE_SIZE
    result = []
    previous = None
    for page_index in range(page_count):
        page = tokens[:, page_index * PAGE_SIZE:(page_index + 1) * PAGE_SIZE]
        previous = tensor_hash_checksum(page, previous)
        result.append(previous)
    return result


def append_generated(prompt: torch.Tensor, result: dict) -> torch.Tensor:
    sequence = result["sequence_ids"]
    if not torch.equal(sequence[:, :prompt.shape[1]], prompt):
        raise RuntimeError("the completed job sequence does not preserve its input prompt")
    if sequence.shape[1] != prompt.shape[1] + len(result["generated_ids"]):
        raise RuntimeError("streamed output length does not match the completed job sequence")
    return sequence.contiguous()


def current_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024**2
    raise RuntimeError("VmRSS is missing from /proc/self/status")


def resident_hashes(pagetable, phashes: list[bytes]) -> list[bytes]:
    return [
        phash
        for phash in phashes
        if phash in pagetable.referenced_pages or phash in pagetable.unreferenced_pages
    ]


def force_evict_gpu_prefix(pagetable, phashes: list[bytes]) -> int:
    pages = []
    for phash in phashes:
        page = pagetable.unreferenced_pages.get(phash)
        if page is None:
            raise RuntimeError("cold control requires every prompt page to be idle in GPU L1")
        pages.append(page)
    for page in pages:
        page.clear()
    return len(pages)


def first_topk_comparison(left: dict, right: dict) -> tuple[int, float]:
    left_probs = dict(zip(left["top_k_tokens"][0], left["top_k_probs"][0]))
    right_probs = dict(zip(right["top_k_tokens"][0], right["top_k_probs"][0]))
    shared = set(left_probs) & set(right_probs)
    shared_prob_max_abs = max(
        (abs(left_probs[token] - right_probs[token]) for token in shared),
        default=float("inf"),
    )
    return len(shared), shared_prob_max_abs


def distinct_ngram_ratio(ids: list[int], width: int = 4) -> float:
    if len(ids) < width:
        return 0.0
    ngrams = [tuple(ids[index:index + width]) for index in range(len(ids) - width + 1)]
    return len(set(ngrams)) / len(ngrams)


def coherent(result: dict) -> bool:
    ids = result["generated_ids"]
    minimum_unique = max(8, len(ids) // 8)
    return (
        len(set(ids)) >= minimum_unique
        and max_run(ids) <= 4
        and distinct_ngram_ratio(ids) >= 0.25
        and "\x00" not in result["text"]
    )


def run_gate_request(generator, prompt, label: str, n_warm: int, n_meas: int) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    result = run_request(generator, prompt, label, n_warm, n_meas)
    if len(result["generated_ids"]) != n_warm + n_meas:
        raise RuntimeError(f"{label} ended before the requested decode interval")
    if not coherent(result):
        raise RuntimeError(
            f"{label} produced degenerate output: "
            f"unique={len(set(result['generated_ids']))}/{len(result['generated_ids'])} "
            f"max_run={max_run(result['generated_ids'])} "
            f"distinct4={distinct_ngram_ratio(result['generated_ids']):.3f}"
        )
    return result


def wait_for_spill(store, label: str):
    store.notify_activity_change()
    if not store.wait_for_idle(timeout=180):
        raise RuntimeError(f"host spill did not drain after {label}")


def print_runtime_config(args, cache_pages: int, pressure_tokens: int):
    print(f"model={args.model}")
    print(f"placement={args.placement}")
    print(f"reserve={args.reserve}")
    print(
        f"context_tokens={args.context_tokens} shared_pages={args.shared_pages} "
        f"cache_pages={cache_pages} cache_tokens={cache_pages * PAGE_SIZE} "
        f"pressure_tokens={pressure_tokens} host_pages={args.host_pages} "
        f"staging_pages={args.staging_pages} max_chunk={args.max_chunk} "
        f"n_warm={args.n_warm} short_n_meas={args.n_meas} "
        f"turn1_n_meas={args.turn1_n_meas} tool_suffix_tokens={args.tool_suffix_tokens}"
    )
    print(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(
            f"gpu cuda:{index}={torch.cuda.get_device_name(index)} "
            f"vram_gib={props.total_memory / 1024**3:.3f}"
        )
    for name, value in sorted(os.environ.items()):
        if name.startswith(("GLM_", "EXL3_")):
            print(f"env.{name}={value}")


def load_runtime(args, cache_pages: int):
    reserve = [float(value) for value in args.reserve.split(",")]
    if len(reserve) != torch.cuda.device_count() or len(reserve) != 8:
        raise ValueError("the Phase 6 production gate requires eight reserve values and eight GPUs")
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(
        model,
        max_num_tokens=cache_pages * PAGE_SIZE,
        layer_type=CacheLayer_quant,
        max_batch_size=2,
        k_bits=8,
        v_bits=8,
    )
    load_started = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=reserve,
        segment_topology_yaml=args.placement,
        tensor_p=True,
        max_chunk_size=args.max_chunk,
    )
    print(f"model_load_wall_seconds={time.perf_counter() - load_started:.3f}")
    if not model.loaded_segmented or any(segment.kind != "ls" for segment in model.segments):
        raise RuntimeError("Phase 6 requires the exact parent-owned layer split")
    tokenizer = Tokenizer.from_config(config)
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=args.max_chunk,
        enable_defrag=False,
    )
    return model, cache, tokenizer, generator


def run_resume_triplet(
    generator,
    store,
    prompt: torch.Tensor,
    pressure_prompt: torch.Tensor,
    label: str,
    n_warm: int,
    n_meas: int,
) -> dict:
    prompt_hashes = full_page_hashes(prompt)
    expected_l2_prefix = 0
    for phash in prompt_hashes:
        if phash not in store:
            break
        expected_l2_prefix += 1
    if expected_l2_prefix == 0:
        raise RuntimeError(f"{label} has no continuous host prefix to restore")

    pressure = run_gate_request(
        generator,
        pressure_prompt,
        f"{label}_other_work_pressure",
        n_warm,
        n_meas,
    )
    wait_for_spill(store, f"{label} pressure")
    remaining = resident_hashes(generator.pagetable, prompt_hashes[:expected_l2_prefix])
    if remaining:
        raise RuntimeError(
            f"{label} pressure left {len(remaining)} required conversation pages in GPU L1"
        )

    l2 = run_gate_request(generator, prompt, f"{label}_ram_l2_resume", n_warm, n_meas)
    admission = l2["host_admission"]
    if not admission["restore_succeeded"]:
        raise RuntimeError(f"{label} L2 restore failed: {admission['restore_error']}")
    if admission["l2_prefix_pages"] != expected_l2_prefix:
        raise RuntimeError(
            f"{label} restored {admission['l2_prefix_pages']} pages, expected {expected_l2_prefix}"
        )
    if l2["cached_tokens"] != expected_l2_prefix * PAGE_SIZE:
        raise RuntimeError(f"{label} reported the wrong restored token count")

    l1 = run_gate_request(generator, prompt, f"{label}_gpu_l1_control", n_warm, n_meas)
    if l1["cached_tokens"] != len(prompt_hashes) * PAGE_SIZE:
        raise RuntimeError(f"{label} L1 control did not reuse the complete computed prompt")
    first_top16_overlap, shared_prob_max_abs = first_topk_comparison(l2, l1)
    if first_top16_overlap < 8:
        raise RuntimeError(
            f"{label} first-step top-16 overlap is only {first_top16_overlap}/16"
        )

    wait_for_spill(store, f"{label} L1 control")
    force_evict_gpu_prefix(generator.pagetable, prompt_hashes)
    store.drop_pages(prompt_hashes)
    cold = run_gate_request(generator, prompt, f"{label}_cold_recompute_control", n_warm, n_meas)
    if cold["cached_tokens"] != 0:
        raise RuntimeError(f"{label} cold control unexpectedly reused {cold['cached_tokens']} tokens")
    wait_for_spill(store, f"{label} cold control")

    print(
        f"{label}_summary: l2_pages={expected_l2_prefix} "
        f"cold_ttft={cold['ttft_seconds']:.6f}s l2_ttft={l2['ttft_seconds']:.6f}s "
        f"speedup={cold['ttft_seconds'] / l2['ttft_seconds']:.3f}x "
        f"l2_decode={l2['decode_tok_s']:.4f} l1_decode={l1['decode_tok_s']:.4f} "
        f"decode_delta={(l2['decode_tok_s'] / l1['decode_tok_s'] - 1) * 100:.3f}% "
        f"first_top16_overlap={first_top16_overlap}/16 "
        f"shared_prob_max_abs={shared_prob_max_abs:.9g} rss_gib={current_rss_gib():.3f}"
    )
    return {
        "pressure": pressure,
        "l2": l2,
        "l1": l1,
        "cold": cold,
        "prompt_hashes": prompt_hashes,
        "l2_prefix_pages": expected_l2_prefix,
        "first_top16_overlap": first_top16_overlap,
        "shared_prob_max_abs": shared_prob_max_abs,
    }


def validate_env():
    required = {
        "GLM_MLA_MODE": "latent",
        "GLM_MLA_CACHE_QUANT_BACKEND": "q8",
        "GLM_DSA_SPARSE": "1",
        "GLM_DSA_PREFILL_GATHER": "1",
        "GLM_DSA_GATHER": "1",
    }
    for name, expected in required.items():
        if os.environ.get(name, "").lower() != expected:
            raise RuntimeError(f"{name} must be {expected!r}")


def run_restart_check(args):
    cache_pages = (args.context_tokens + args.n_warm + args.n_meas + PAGE_SIZE) // PAGE_SIZE + 1
    print_runtime_config(args, cache_pages, 0)
    model, _, tokenizer, generator = load_runtime(args, cache_pages)
    store = generator.enable_host_page_store(
        max_pages=args.host_pages,
        pin_memory=True,
        max_staging_pages=args.staging_pages,
        max_pending_pages=args.host_pages,
    )
    initial = store.snapshot()
    if initial["pages"] or initial["bytes_used"] or initial["h2d_bytes"] or initial["d2h_bytes"]:
        raise RuntimeError("fresh-process RAM L2 was not empty")
    closed = generator.disable_host_page_store()
    if closed is not store or not closed.snapshot()["closed"]:
        raise RuntimeError("one-call GPU-only rollback did not close the RAM store")
    if generator.glm_paged_indexer_cache or generator.glm_deferred_indexer_page_write:
        raise RuntimeError("batch-one GPU-only indexer behavior was not restored")

    shared = build_shared_prefix(tokenizer, args.shared_pages * PAGE_SIZE)
    prompt = build_branch_prompt(tokenizer, shared, "RESTART", args.context_tokens + 1)
    cold = run_gate_request(
        generator,
        prompt,
        "fresh_process_gpu_only_cold",
        args.n_warm,
        args.n_meas,
    )
    if cold["cached_tokens"] != 0 or cold["host_admission"] is not None:
        raise RuntimeError("fresh-process rollback did not use the GPU-only cold path")
    print(
        f"restart_gate: initial_host_pages={initial['pages']} "
        f"initial_host_bytes={initial['bytes_used']} rollback_store_closed=True "
        f"cold_ttft={cold['ttft_seconds']:.6f}s prefill={cold['prefill_tok_s']:.1f} "
        f"decode={cold['decode_tok_s']:.2f} coherent=True"
    )
    print("RESULT: PASS fresh-process restart and GPU-only rollback")
    model.unload()


def run_agentic_gate(args):
    cache_pages = 132
    pressure_tokens = cache_pages * PAGE_SIZE - (args.n_warm + args.n_meas + 1)
    print_runtime_config(args, cache_pages, pressure_tokens)
    model, _, tokenizer, generator = load_runtime(args, cache_pages)
    # The first short sparse-extend suffix otherwise includes the b12x
    # shape-specialization/JIT cost. Project benchmark policy excludes that
    # one-time compile from measured sparse decode/prefill results.
    shape_warmup_prompt = build_pressure_prompt(
        tokenizer,
        "SHAPE-WARMUP",
        args.context_tokens + 129,
    )
    shape_warmup = run_gate_request(
        generator,
        shape_warmup_prompt,
        "sparse_suffix_128_shape_warmup",
        args.n_warm,
        args.n_meas,
    )
    if shape_warmup["cached_tokens"] != 0:
        raise RuntimeError("shape warmup unexpectedly reused prompt pages")
    store = generator.enable_host_page_store(
        max_pages=args.host_pages,
        pin_memory=True,
        max_staging_pages=args.staging_pages,
        max_pending_pages=args.host_pages,
    )
    initial = store.snapshot()
    if initial["pages"] or initial["bytes_used"]:
        raise RuntimeError("new Phase 6 RAM store must start empty")

    shared = build_shared_prefix(tokenizer, args.shared_pages * PAGE_SIZE)
    prompt_a1 = build_branch_prompt(tokenizer, shared, "ALPHA", args.context_tokens + 1)
    prompt_b1 = build_branch_prompt(tokenizer, shared, "BETA", args.context_tokens + 1)
    pressure_c = build_pressure_prompt(tokenizer, "GAMMA", pressure_tokens)
    pressure_d = build_pressure_prompt(tokenizer, "DELTA", pressure_tokens)
    tool_1 = build_tool_suffix(tokenizer, "tool-turn-2", args.tool_suffix_tokens)
    tool_2 = build_tool_suffix(tokenizer, "tool-turn-3", args.tool_suffix_tokens)

    a1 = run_gate_request(
        generator,
        prompt_a1,
        "A_turn1_cold_with_completed_decode_page",
        args.n_warm,
        args.turn1_n_meas,
    )
    a1_conversation = append_generated(prompt_a1, a1)
    a1_prompt_hashes = full_page_hashes(prompt_a1)
    a1_conversation_hashes = full_page_hashes(a1_conversation)
    completed_decode_hashes = a1_conversation_hashes[len(a1_prompt_hashes):]
    if len(completed_decode_hashes) != 1:
        raise RuntimeError(
            f"turn 1 completed {len(completed_decode_hashes)} decode pages instead of one"
        )
    wait_for_spill(store, "A turn 1")
    if completed_decode_hashes[0] not in store:
        decode_page = a1_conversation[:, -PAGE_SIZE - 1:-1]
        matching_gpu_pages = [
            {
                "page_index": page.page_index,
                "phash": page.phash.hex(),
                "prev_hash": page.prev_hash.hex() if page.prev_hash is not None else None,
                "kv_position": page.kv_position,
                "indexed": (
                    page.phash in generator.pagetable.referenced_pages
                    or page.phash in generator.pagetable.unreferenced_pages
                ),
            }
            for page in generator.pagetable.all_pages
            if torch.equal(page.sequence, decode_page)
        ]
        print(
            "completed_decode_page_diagnostic: "
            f"expected={completed_decode_hashes[0].hex()} "
            f"expected_in_l1={bool(resident_hashes(generator.pagetable, completed_decode_hashes))} "
            f"prompt_pages_in_host={sum(phash in store for phash in a1_prompt_hashes)} "
            f"conversation_pages_in_host={sum(phash in store for phash in a1_conversation_hashes)} "
            f"matching_gpu_pages={matching_gpu_pages} store={store.snapshot()}"
        )
        raise RuntimeError("the page completed during decode was not admitted to RAM L2")

    b1 = run_gate_request(
        generator,
        prompt_b1,
        "B_shared_prefix_branch_turn1",
        args.n_warm,
        args.n_meas,
    )
    b1_conversation = append_generated(prompt_b1, b1)
    wait_for_spill(store, "B turn 1")
    b1_hashes = full_page_hashes(b1_conversation)
    shared_hashes = set(a1_conversation_hashes) & set(b1_hashes)
    if len(shared_hashes) != args.shared_pages:
        raise RuntimeError(
            f"branch shares {len(shared_hashes)} pages, expected {args.shared_pages}"
        )
    unique_branch_pages = set(a1_conversation_hashes) | set(b1_hashes)
    if set(store.records) != unique_branch_pages:
        raise RuntimeError("shared branch pages were not represented exactly once in RAM L2")
    if b1["cached_tokens"] != args.shared_pages * PAGE_SIZE:
        raise RuntimeError("branch B did not reuse the full shared GPU prefix")
    print(
        f"branch_dedup: shared_pages={len(shared_hashes)} "
        f"A_pages={len(a1_conversation_hashes)} B_pages={len(b1_hashes)} "
        f"unique_host_records={len(store.records)} stored_once=True "
        f"rss_gib={current_rss_gib():.3f}"
    )

    prompt_a2 = torch.cat((a1_conversation, tool_1), dim=1).contiguous()
    turn2 = run_resume_triplet(
        generator,
        store,
        prompt_a2,
        pressure_c,
        "A_turn2_tool_resume",
        args.n_warm,
        args.n_meas,
    )
    if completed_decode_hashes[0] not in turn2["prompt_hashes"][:turn2["l2_prefix_pages"]]:
        raise RuntimeError("turn 2 did not restore the page completed during turn-1 decode")

    a2_conversation = append_generated(prompt_a2, turn2["l2"])
    prompt_a3 = torch.cat((a2_conversation, tool_2), dim=1).contiguous()
    turn3 = run_resume_triplet(
        generator,
        store,
        prompt_a3,
        pressure_d,
        "A_turn3_tool_resume",
        args.n_warm,
        args.n_meas,
    )

    resumed_l2 = [turn2["l2"], turn3["l2"]]
    resumed_l1 = [turn2["l1"], turn3["l1"]]
    resumed_cold = [turn2["cold"], turn3["cold"]]
    median_l2_ttft = statistics.median(result["ttft_seconds"] for result in resumed_l2)
    median_cold_ttft = statistics.median(result["ttft_seconds"] for result in resumed_cold)
    median_speedup = median_cold_ttft / median_l2_ttft
    decode_deltas = [
        l2["decode_tok_s"] / l1["decode_tok_s"] - 1.0
        for l2, l1 in zip(resumed_l2, resumed_l1)
    ]
    median_decode_delta = statistics.median(decode_deltas)
    if median_l2_ttft >= median_cold_ttft or median_speedup < 2.0:
        raise RuntimeError(f"median resumed-turn TTFT speedup is only {median_speedup:.3f}x")
    if median_decode_delta < -0.05:
        raise RuntimeError(
            f"median active decode regressed {median_decode_delta * 100:.3f}% after restore"
        )

    final = store.snapshot()
    if final["bytes_used"] > final["max_bytes"]:
        raise RuntimeError("RAM L2 exceeded its durable hard byte limit")
    if final["bytes_reserved"] > final["max_bytes"]:
        raise RuntimeError("RAM L2 exceeded its reserved hard byte limit")
    if final["peak_staging_bytes"] > args.staging_pages * store.page_bytes:
        raise RuntimeError("RAM L2 exceeded the pinned staging bound")
    if final["export_failures"] or final["import_failures"]:
        raise RuntimeError("Phase 6 encountered a cache transfer failure")

    closed = generator.disable_host_page_store()
    closed_snapshot = closed.snapshot()
    if not closed_snapshot["closed"] or closed_snapshot["pages"] or closed_snapshot["bytes_used"]:
        raise RuntimeError("one-call rollback did not clear all process-local RAM records")

    print(
        f"promotion_gate: resumed_turns=2 total_A_turns=3 "
        f"median_cold_ttft={median_cold_ttft:.6f}s median_l2_ttft={median_l2_ttft:.6f}s "
        f"median_speedup={median_speedup:.3f}x "
        f"median_decode_delta={median_decode_delta * 100:.3f}% "
        f"completed_decode_pages_restored=1 coherent=True"
    )
    print(
        f"memory_gate: pages={final['pages']}/{final['max_pages']} "
        f"bytes={final['bytes_used']}/{final['max_bytes']} "
        f"reserved={final['bytes_reserved']} peak_staging={final['peak_staging_bytes']} "
        f"rss_gib={current_rss_gib():.3f} rollback_cleared=True"
    )
    print(f"host_store_before_rollback={final}")
    print("RESULT: PASS Phase 6 agentic trace")
    model.unload()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--placement", default=DEFAULT_PLACEMENT)
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--shared-pages", type=int, default=96)
    parser.add_argument("--tool-suffix-tokens", type=int, default=128)
    parser.add_argument("--n-warm", type=int, default=8)
    parser.add_argument("--n-meas", type=int, default=56)
    parser.add_argument("--turn1-n-meas", type=int, default=248)
    parser.add_argument("--max-chunk", type=int, default=2048)
    parser.add_argument("--host-pages", type=int, default=512)
    parser.add_argument("--staging-pages", type=int, default=16)
    parser.add_argument("--reserve", default="0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25")
    parser.add_argument("--restart-check", action="store_true")
    args = parser.parse_args()

    validate_env()
    if args.context_tokens != 32768:
        raise ValueError("the Phase 6 fast-iterate gate is pinned to 32k")
    if not 0 < args.shared_pages * PAGE_SIZE < args.context_tokens:
        raise ValueError("shared pages must form a non-empty strict prefix")
    if args.n_warm + args.turn1_n_meas != PAGE_SIZE:
        raise ValueError("turn 1 must generate exactly one full page")
    if args.host_pages < 424:
        raise ValueError("Phase 6 needs at least 424 host pages for its bounded trace")
    if args.context_tokens < int(os.environ["GLM_DSA_GATHER_MIN_CTX"]):
        raise ValueError("Phase 6 must exercise sparse gather decode")

    if args.restart_check:
        run_restart_check(args)
    else:
        run_agentic_gate(args)


if __name__ == "__main__":
    main()
