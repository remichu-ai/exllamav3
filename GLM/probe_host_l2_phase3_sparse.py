#!/usr/bin/env python3
"""Validate GLM latent+indexer host restore above the sparse gather threshold."""

from __future__ import annotations

import argparse
import hashlib
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.sampler import GreedySampler


DEFAULT_MODEL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"


def roundup(value: int) -> int:
    return (value + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE


def build_prompt(tokenizer, label: str, length: int) -> torch.Tensor:
    source = tokenizer.encode(
        (
            f"Repository {label} implements a resilient task scheduler in Python. "
            "The design uses immutable task identifiers, bounded worker queues, explicit cancellation, "
            "and structured result records. A worker claims one ready task, validates its dependencies, "
            "runs the function, records elapsed time, and publishes either a value or a typed failure. "
            "Retries use exponential backoff with a fixed cap, while shutdown stops admission before "
            "joining active workers. The following review explains invariants, race conditions, tests, "
            "and operational metrics for this implementation.\n"
        ) * 8,
        encode_special_tokens=True,
    )[0]
    tokens = source.repeat(1 + length // source.numel())[:length]
    return tokens.unsqueeze(0).contiguous()


def max_run(tokens: list[int]) -> int:
    best = 0
    run = 0
    previous = None
    for token in tokens:
        run = run + 1 if token == previous else 1
        best = max(best, run)
        previous = token
    return best


def run_request(generator, prompt, label: str, n_warm: int, n_meas: int) -> dict:
    job = Job(
        input_ids=prompt,
        # Job internally reserves the prompt's final input token, so request
        # one extra generation step to obtain exactly n_warm + n_meas outputs.
        max_new_tokens=n_warm + n_meas + 1,
        sampler=GreedySampler(),
        identifier=label,
        return_top_tokens=16,
        use_partial_prompt_cache=False,
    )
    generator.enqueue(job)
    generated = []
    timed_tokens = 0
    timed_wall = 0.0
    final = None
    top_k_tokens = []
    top_k_probs = []
    physical_prompt_pages = None
    while generator.num_remaining_jobs():
        started = time.perf_counter()
        results = generator.iterate()
        elapsed = time.perf_counter() - started
        iteration_tokens = []
        for result in results:
            if result.get("stage") == "started":
                full_pages = (prompt.shape[1] - 1) // PAGE_SIZE
                physical_prompt_pages = [
                    page.page_index
                    for page in job.sequences[0].allocated_pages[:full_pages]
                ]
            token_ids = result.get("token_ids")
            if token_ids is not None:
                iteration_tokens.extend(int(token) for token in token_ids.reshape(-1).tolist())
            held = result.get("held")
            if held and held.get("token_ids") is not None:
                iteration_tokens.extend(
                    int(token) for token in held["token_ids"].reshape(-1).tolist()
                )
            for container in (result, held or {}):
                if container.get("top_k_tokens") is not None:
                    top_k_tokens.extend(
                        container["top_k_tokens"].reshape(-1, 16).tolist()
                    )
                    top_k_probs.extend(
                        container["top_k_probs"].reshape(-1, 16).tolist()
                    )
            if result.get("eos"):
                final = result
        before = len(generated)
        generated.extend(iteration_tokens)
        measured_start = max(n_warm - before, 0)
        measured = max(len(iteration_tokens) - measured_start, 0)
        if measured:
            timed_tokens += measured
            timed_wall += elapsed * measured / len(iteration_tokens)

    assert final is not None
    assert physical_prompt_pages is not None
    admission_wait = float(final["time_enqueued"])
    model_prefill = float(final["time_prefill"])
    ttft = admission_wait + model_prefill
    admission = generator.pagetable.last_host_admission
    metrics = {
        "label": label,
        "prompt_tokens": prompt.shape[1],
        "cached_tokens": int(final["cached_tokens"]),
        "prefill_tok_s": prompt.shape[1] / ttft,
        "ttft_seconds": ttft,
        "admission_wait_seconds": admission_wait,
        "model_prefill_seconds": model_prefill,
        "decode_tok_s": timed_tokens / timed_wall,
        "timed_decode_tokens": timed_tokens,
        "timed_decode_wall_seconds": timed_wall,
        "generated_ids": generated,
        "top_k_tokens": top_k_tokens,
        "top_k_probs": top_k_probs,
        "unique_tokens": len(set(generated)),
        "max_run": max_run(generated),
        "physical_prompt_pages": physical_prompt_pages,
        "prompt_hashes": list(job.sequences[0].page_hashes),
        "sequence_ids": job.sequences[0].sequence_ids.torch().clone(),
        "host_admission": dict(admission) if admission is not None else None,
        "text": final.get("full_completion", ""),
    }
    print(
        f"{label}: prefill={metrics['prefill_tok_s']:.1f} tok/s "
        f"TTFT={metrics['ttft_seconds']:.6f}s decode={metrics['decode_tok_s']:.2f} tok/s "
        f"timed={timed_tokens}/{timed_wall:.6f}s "
        f"cached={metrics['cached_tokens']} unique={metrics['unique_tokens']}/{len(generated)} "
        f"max_run={metrics['max_run']}",
        flush=True,
    )
    print(
        f"{label}: admission_wait={metrics['admission_wait_seconds']:.6f}s "
        f"model_prefill={metrics['model_prefill_seconds']:.6f}s",
        flush=True,
    )
    print(f"{label}: admission={metrics['host_admission']}", flush=True)
    print(f"{label}: physical_pages[:8]={physical_prompt_pages[:8]}", flush=True)
    print(f"{label}: text={metrics['text'][:400]!r}", flush=True)
    return metrics


def gpu_prefix_digests(cache, pagetable, phashes: list[bytes]) -> dict:
    page_indices = []
    for phash in phashes:
        page = pagetable.referenced_pages.get(phash)
        if page is None:
            page = pagetable.unreferenced_pages[phash]
        page_indices.append(page.page_index)

    digests = {}
    for instance, layer in cache.layers.items():
        payload = layer.export_pages(page_indices, pin_memory=False)
        try:
            for spec in payload.schema:
                digest = hashlib.sha256()
                tensor = payload.tensors[spec.name]
                for page in tensor:
                    digest.update(page.contiguous().numpy().tobytes())
                digests[instance, spec.name] = digest.hexdigest()
        finally:
            payload.release()
    return digests


def host_prefix_digests(store, phashes: list[bytes]) -> dict:
    digests = {}
    for instance, layer in store.cache.layers.items():
        for spec in layer.page_schema():
            digest = hashlib.sha256()
            for phash in phashes:
                tensor = store.records[phash].payloads[instance].tensors[spec.name]
                digest.update(tensor[0].contiguous().numpy().tobytes())
            digests[instance, spec.name] = digest.hexdigest()
    return digests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-tokens", type=int, default=32769)
    parser.add_argument("--n-warm", type=int, default=4)
    parser.add_argument("--n-meas", type=int, default=12)
    parser.add_argument("--max-chunk", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    gather_min = int(os.environ.get("GLM_DSA_GATHER_MIN_CTX", "32768"))
    assert args.prompt_tokens - 1 >= gather_min
    assert os.environ.get("GLM_MLA_MODE", "").lower() == "latent"
    assert os.environ.get("GLM_DSA_SPARSE", "0") == "1"
    assert os.environ.get("GLM_DSA_PREFILL_GATHER", "0") == "1"
    assert os.environ.get("GLM_DSA_GATHER", "0") == "1"

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    cache_tokens = roundup(args.prompt_tokens + args.n_warm + args.n_meas) + PAGE_SIZE
    cache = Cache(model, max_num_tokens=cache_tokens, max_batch_size=1)
    device = torch.device(args.device)
    model.load(
        progressbar=True,
        device=device,
        max_batch_size=1,
        max_chunk_size=args.max_chunk,
    )
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=args.max_chunk,
        enable_defrag=False,
    )
    full_prompt_pages = (args.prompt_tokens - 1) // PAGE_SIZE
    store = generator.enable_host_page_store(
        max_pages=full_prompt_pages,
        pin_memory=True,
    )
    prompt_a = build_prompt(tokenizer, "ALPHA", args.prompt_tokens)
    prompt_b = build_prompt(tokenizer, "BETA", args.prompt_tokens)

    indexer_layers = sum(
        any(spec.name == "indexer_k" for spec in layer.page_schema())
        for layer in cache.layers.values()
    )
    print(f"model={args.model}")
    print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"cache_tokens={cache_tokens} prompt_tokens={args.prompt_tokens} "
        f"host_pages={store.max_pages} host_page_bytes={store.page_bytes} "
        f"host_max_bytes={store.max_bytes} indexer_layers={indexer_layers} "
        f"gather_min={gather_min} max_chunk={args.max_chunk} "
        f"n_warm={args.n_warm} n_meas={args.n_meas}"
    )
    assert indexer_layers == 3

    cold_a = run_request(generator, prompt_a, "A_cold_sparse", args.n_warm, args.n_meas)
    evict_b = run_request(generator, prompt_b, "B_evicts_A_sparse", args.n_warm, args.n_meas)
    l2_a = run_request(generator, prompt_a, "A_l2_sparse", args.n_warm, args.n_meas)

    gpu_l2_digests = gpu_prefix_digests(cache, generator.pagetable, l2_a["prompt_hashes"])
    host_digests = host_prefix_digests(store, l2_a["prompt_hashes"])
    assert gpu_l2_digests == host_digests

    l1_a = run_request(generator, prompt_a, "A_l1_sparse", args.n_warm, args.n_meas)
    gpu_l1_digests = gpu_prefix_digests(cache, generator.pagetable, l1_a["prompt_hashes"])

    assert cold_a["cached_tokens"] == 0
    assert evict_b["cached_tokens"] == 0
    assert l2_a["cached_tokens"] == full_prompt_pages * PAGE_SIZE
    assert l1_a["cached_tokens"] == full_prompt_pages * PAGE_SIZE
    assert l2_a["host_admission"]["l2_prefix_pages"] == full_prompt_pages
    assert l2_a["host_admission"]["restored_pages"] == full_prompt_pages
    assert l2_a["host_admission"]["restore_succeeded"] is True
    assert l1_a["host_admission"]["l1_prefix_pages"] == full_prompt_pages
    assert l1_a["host_admission"]["restore_attempted"] is False
    assert cold_a["physical_prompt_pages"] != l2_a["physical_prompt_pages"]
    assert gpu_l2_digests == gpu_l1_digests
    assert l2_a["generated_ids"] == l1_a["generated_ids"]
    assert l2_a["top_k_tokens"] == l1_a["top_k_tokens"]
    top_k_max_abs = max(
        abs(left - right)
        for left_row, right_row in zip(l2_a["top_k_probs"], l1_a["top_k_probs"])
        for left, right in zip(left_row, right_row)
    )
    assert top_k_max_abs <= 1e-6
    assert all(
        result["unique_tokens"] > 1 and result["max_run"] < len(result["generated_ids"])
        for result in (cold_a, evict_b, l2_a, l1_a)
    )

    print(f"canonical_digest_count={len(gpu_l2_digests)} exact_l2_host_l1=True")
    print(f"nonidentity_restore_pages={sum(a != b for a, b in zip(cold_a['physical_prompt_pages'], l2_a['physical_prompt_pages']))}")
    print(f"l2_vs_l1_top16_prob_max_abs={top_k_max_abs:.9g}")
    print(f"host_store={store.snapshot()}")
    print("RESULT: PASS")
    generator.pagetable.set_host_page_store(None)
    model.unload()


if __name__ == "__main__":
    main()
