#!/usr/bin/env python3
"""Gate Phase 4 background spill, staging bounds, and sparse L2 parity."""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from probe_host_l2_phase3_sparse import (
    DEFAULT_MODEL,
    build_prompt,
    gpu_prefix_digests,
    host_prefix_digests,
    roundup,
    run_request,
)


def median_metric(results: list[dict], name: str) -> float:
    return statistics.median(result[name] for result in results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-tokens", type=int, default=32769)
    parser.add_argument("--n-warm", type=int, default=8)
    parser.add_argument("--n-meas", type=int, default=64)
    parser.add_argument("--l1-repeats", type=int, default=3)
    parser.add_argument("--max-chunk", type=int, default=512)
    parser.add_argument("--staging-pages", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    gather_min = int(os.environ.get("GLM_DSA_GATHER_MIN_CTX", "32768"))
    assert args.prompt_tokens - 1 >= gather_min
    assert args.l1_repeats >= 3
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
    prompt_a = build_prompt(tokenizer, "ALPHA", args.prompt_tokens)
    prompt_b = build_prompt(tokenizer, "BETA", args.prompt_tokens)

    print(f"model={args.model}")
    print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"cache_tokens={cache_tokens} prompt_tokens={args.prompt_tokens} "
        f"full_prompt_pages={full_prompt_pages} gather_min={gather_min} "
        f"max_chunk={args.max_chunk} n_warm={args.n_warm} "
        f"n_meas={args.n_meas} l1_repeats={args.l1_repeats}"
    )

    # GPU-only control before the host tier forces the page-owned indexer
    # sidecar. Cold throughput is recorded because every performance arm must
    # report both prefill and decode; the hot medians are the Phase 4 <1% gate.
    baseline_cold = run_request(
        generator,
        prompt_a,
        "baseline_cold_sparse",
        args.n_warm,
        args.n_meas,
    )
    baseline_l1 = [
        run_request(
            generator,
            prompt_a,
            f"baseline_l1_sparse_r{repeat + 1}",
            args.n_warm,
            args.n_meas,
        )
        for repeat in range(args.l1_repeats)
    ]

    store = generator.enable_host_page_store(
        max_pages=full_prompt_pages * 2,
        pin_memory=True,
        max_staging_pages=args.staging_pages,
        max_pending_pages=full_prompt_pages * 2,
    )
    store.set_spill_paused(True)
    indexer_layers = sum(
        any(spec.name == "indexer_k" for spec in layer.page_schema())
        for layer in cache.layers.values()
    )
    assert indexer_layers == 3
    print(
        f"host_pages={store.max_pages} host_page_bytes={store.page_bytes} "
        f"host_max_bytes={store.max_bytes} staging_pages={store.max_staging_pages} "
        f"max_pending_pages={store.max_pending_pages} indexer_layers={indexer_layers}"
    )

    host_cold = run_request(
        generator,
        prompt_a,
        "host_cold_sparse",
        args.n_warm,
        args.n_meas,
    )
    host_l1 = [
        run_request(
            generator,
            prompt_a,
            f"host_l1_paused_sparse_r{repeat + 1}",
            args.n_warm,
            args.n_meas,
        )
        for repeat in range(args.l1_repeats)
    ]
    paused_snapshot = store.snapshot()
    assert paused_snapshot["d2h_transfer_batches"] == 0
    assert paused_snapshot["pending_pages"] == full_prompt_pages
    assert paused_snapshot["cancelled_transfers"] >= full_prompt_pages * args.l1_repeats

    baseline_decode = median_metric(baseline_l1, "decode_tok_s")
    host_decode = median_metric(host_l1, "decode_tok_s")
    hot_decode_delta = host_decode / baseline_decode - 1.0
    baseline_ttft = median_metric(baseline_l1, "ttft_seconds")
    host_ttft = median_metric(host_l1, "ttft_seconds")
    hot_ttft_delta = host_ttft / baseline_ttft - 1.0
    print(
        f"hot_gate: baseline_decode_median={baseline_decode:.4f} "
        f"host_decode_median={host_decode:.4f} delta={hot_decode_delta * 100:.3f}% "
        f"baseline_l1_ttft_median={baseline_ttft * 1000:.3f}ms "
        f"host_l1_ttft_median={host_ttft * 1000:.3f}ms "
        f"delta={hot_ttft_delta * 100:.3f}%"
    )
    assert hot_decode_delta >= -0.01

    # The queued A pages now spill without useful work on the calling thread.
    store.set_spill_paused(False)
    store.notify_activity_change()
    drain_started = time.perf_counter()
    assert store.wait_for_idle(timeout=30)
    a_spill_wall = time.perf_counter() - drain_started
    a_hashes = host_l1[-1]["prompt_hashes"]
    assert all(phash in store for phash in a_hashes)
    gpu_a_digests = gpu_prefix_digests(cache, generator.pagetable, a_hashes)
    host_a_digests = host_prefix_digests(store, a_hashes)
    assert gpu_a_digests == host_a_digests
    a_snapshot = store.snapshot()
    assert a_snapshot["bytes_used"] <= a_snapshot["max_bytes"]
    assert a_snapshot["bytes_reserved"] <= a_snapshot["max_bytes"]
    assert a_snapshot["peak_staging_bytes"] <= args.staging_pages * store.page_bytes

    # B displaces A from GPU. Two-prefix host capacity keeps both immutable
    # chains, so A can then exercise a full non-identity RAM-L2 restore.
    evict_b = run_request(
        generator,
        prompt_b,
        "B_evicts_A_sparse",
        args.n_warm,
        args.n_meas,
    )
    assert store.wait_for_idle(timeout=30)
    l2_a = run_request(
        generator,
        prompt_a,
        "A_l2_background_sparse",
        args.n_warm,
        args.n_meas,
    )
    gpu_l2_digests = gpu_prefix_digests(cache, generator.pagetable, a_hashes)
    assert gpu_l2_digests == host_a_digests
    l1_a = run_request(
        generator,
        prompt_a,
        "A_l1_after_restore_sparse",
        args.n_warm,
        args.n_meas,
    )
    gpu_l1_digests = gpu_prefix_digests(cache, generator.pagetable, a_hashes)

    assert baseline_cold["cached_tokens"] == 0
    assert host_cold["cached_tokens"] == 0
    assert evict_b["cached_tokens"] == 0
    assert l2_a["cached_tokens"] == full_prompt_pages * PAGE_SIZE
    assert l1_a["cached_tokens"] == full_prompt_pages * PAGE_SIZE
    assert l2_a["host_admission"]["l2_prefix_pages"] == full_prompt_pages
    assert l2_a["host_admission"]["restored_pages"] == full_prompt_pages
    assert l2_a["host_admission"]["restore_succeeded"] is True
    assert l1_a["host_admission"]["l1_prefix_pages"] == full_prompt_pages
    assert l1_a["host_admission"]["restore_attempted"] is False
    assert host_cold["physical_prompt_pages"] != l2_a["physical_prompt_pages"]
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
        for result in (baseline_cold, *baseline_l1, host_cold, *host_l1, evict_b, l2_a, l1_a)
    )

    final_snapshot = store.snapshot()
    assert final_snapshot["bytes_used"] <= final_snapshot["max_bytes"]
    assert final_snapshot["bytes_reserved"] <= final_snapshot["max_bytes"]
    assert final_snapshot["export_failures"] == 0
    assert final_snapshot["import_failures"] == 0
    print(f"a_background_drain_wall={a_spill_wall:.6f}s")
    print(f"canonical_digest_count={len(gpu_l2_digests)} exact_l2_host_l1=True")
    print(
        "nonidentity_restore_pages="
        f"{sum(a != b for a, b in zip(host_cold['physical_prompt_pages'], l2_a['physical_prompt_pages']))}"
    )
    print(f"l2_vs_l1_top16_prob_max_abs={top_k_max_abs:.9g}")
    print(f"host_store={final_snapshot}")
    print("RESULT: PASS")
    generator.pagetable.set_host_page_store(None)
    model.unload()


if __name__ == "__main__":
    main()
