#!/usr/bin/env python3
"""Gate the host-RAM L2 on the exact production GLM layer split."""

from __future__ import annotations

import argparse
import gc
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, CacheLayer_quant, Config, Generator, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from probe_host_l2_phase3_sparse import (
    gpu_prefix_digests,
    host_prefix_digests,
    max_run,
    roundup,
    run_request,
)


DEFAULT_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
DEFAULT_PLACEMENT = "GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml"


def build_agent_prompt(tokenizer, label: str, length: int) -> torch.Tensor:
    source = tokenizer.encode(
        (
            f"<agent-session-{label}> You are maintaining a Python inference service. "
            "The repository contains a paged KV cache, a scheduler, CUDA graph capture, "
            "and sparse attention kernels. Inspect the cache ownership rules before editing. "
            "Every completed cache page is immutable, every shared prefix is reference-counted, "
            "and a failed transfer must fall back to recomputation without exposing partial state. "
            "The current task is to review a worker that claims queued jobs, validates capacity, "
            "executes one bounded batch, records timing and correctness metrics, then publishes an "
            "atomic result. Explain the race conditions, propose focused tests, and preserve exact "
            "layer placement while measuring both prompt prefill and token decode throughput.\n"
        ) * 8,
        encode_special_tokens=True,
    )[0]
    tokens = source.repeat(1 + length // source.numel())[:length]
    return tokens.unsqueeze(0).contiguous()


def probability_max_abs(left: dict, right: dict) -> float:
    return max(
        abs(a - b)
        for left_row, right_row in zip(left["top_k_probs"], right["top_k_probs"])
        for a, b in zip(left_row, right_row)
    )


def run_gate_request(generator, prompt, label: str, n_warm: int, n_meas: int) -> dict:
    # Match the production benchmark's between-arm allocator hygiene. This is
    # important after graph recapture on the tightly packed RTX 5090 stage.
    gc.collect()
    torch.cuda.empty_cache()
    return run_request(generator, prompt, label, n_warm, n_meas)


def force_evict_gpu_prefix(pagetable, phashes: list[bytes]) -> int:
    """Remove an idle prefix from GPU L1 after its host spill is durable."""
    pages = []
    for phash in phashes:
        page = pagetable.unreferenced_pages.get(phash)
        if page is None:
            raise RuntimeError("forced eviction requires an idle GPU-L1 page")
        pages.append(page)
    for page in pages:
        page.clear()
    return len(pages)


def print_runtime_config(args, cache_tokens: int):
    print(f"model={args.model}")
    print(f"placement={args.placement}")
    print(f"reserve={args.reserve}")
    print(
        f"prompt_tokens={args.prompt_tokens} cached_prefix_tokens={args.prompt_tokens - 1} "
        f"cache_tokens={cache_tokens} max_chunk={args.max_chunk} "
        f"n_warm={args.n_warm} n_meas={args.n_meas} staging_pages={args.staging_pages}"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--placement", default=DEFAULT_PLACEMENT)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--n-warm", type=int, default=4)
    parser.add_argument("--n-meas", type=int, default=48)
    parser.add_argument("--max-chunk", type=int, default=2048)
    parser.add_argument("--reserve", default="0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25")
    parser.add_argument("--staging-pages", type=int, default=16)
    args = parser.parse_args()

    assert args.prompt_tokens > 1
    assert (args.prompt_tokens - 1) % PAGE_SIZE == 0
    assert os.environ.get("GLM_MLA_MODE", "").lower() == "latent"
    assert os.environ.get("GLM_MLA_CACHE_QUANT_BACKEND", "").lower() == "q8"
    assert os.environ.get("GLM_DSA_SPARSE") == "1"
    assert os.environ.get("GLM_DSA_PREFILL_GATHER") == "1"
    assert os.environ.get("GLM_DSA_GATHER") == "1"
    assert args.prompt_tokens - 1 >= int(os.environ["GLM_DSA_GATHER_MIN_CTX"])
    reserve = [float(value) for value in args.reserve.split(",")]
    assert len(reserve) == torch.cuda.device_count() == 8

    cache_tokens = roundup(args.prompt_tokens + args.n_warm + args.n_meas) + PAGE_SIZE
    print_runtime_config(args, cache_tokens)
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_quant,
        # Allocate GLM's canonical paged indexer sidecar during model load,
        # before the exact layer split consumes the remaining device headroom.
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
    assert model.loaded_segmented
    assert all(segment.kind == "ls" for segment in model.segments)
    tokenizer = Tokenizer.from_config(config)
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
        max_pages=full_prompt_pages * 2,
        pin_memory=True,
        max_staging_pages=args.staging_pages,
        max_pending_pages=full_prompt_pages * 2,
    )
    store.set_spill_paused(True)

    layer_counts = {}
    indexer_layers = 0
    for layer in cache.layers.values():
        device = str(layer.get_tensors()[0].device)
        layer_counts[device] = layer_counts.get(device, 0) + 1
        indexer_layers += any(spec.name == "indexer_k" for spec in layer.page_schema())
    initial_store = store.snapshot()
    assert tuple(initial_store["devices"]) == tuple(f"cuda:{index}" for index in range(8))
    assert indexer_layers == 21
    print(f"layer_counts={layer_counts}")
    print(f"indexer_layers={indexer_layers}")
    print(
        f"host_pages={store.max_pages} host_page_bytes={store.page_bytes} "
        f"host_max_bytes={store.max_bytes} page_bytes_by_device="
        f"{initial_store['page_bytes_by_device']}"
    )

    prompt_a = build_agent_prompt(tokenizer, "ALPHA", args.prompt_tokens)
    cold_a = run_gate_request(
        generator, prompt_a, "A_cold_production", args.n_warm, args.n_meas
    )
    l1_a = run_gate_request(
        generator, prompt_a, "A_gpu_l1_production", args.n_warm, args.n_meas
    )
    assert cold_a["cached_tokens"] == 0
    assert l1_a["cached_tokens"] == args.prompt_tokens - 1
    assert l1_a["host_admission"]["l1_prefix_pages"] == full_prompt_pages
    assert l1_a["host_admission"]["restore_attempted"] is False

    store.set_spill_paused(False)
    store.notify_activity_change()
    a_spill_started = time.perf_counter()
    assert store.wait_for_idle(timeout=120)
    a_spill_wait = time.perf_counter() - a_spill_started
    a_hashes = l1_a["prompt_hashes"]
    assert len(a_hashes) == full_prompt_pages
    assert all(phash in store for phash in a_hashes)
    host_a_digests = host_prefix_digests(store, a_hashes)
    after_a_spill = store.snapshot()

    forced_eviction_pages = force_evict_gpu_prefix(generator.pagetable, a_hashes)
    remaining_a_l1 = sum(
        phash in generator.pagetable.referenced_pages
        or phash in generator.pagetable.unreferenced_pages
        for phash in a_hashes
    )
    assert remaining_a_l1 == 0, f"B left {remaining_a_l1} A pages in GPU L1"

    l2_a = run_gate_request(
        generator, prompt_a, "A_ram_l2_production", args.n_warm, args.n_meas
    )
    if not l2_a["host_admission"]["restore_succeeded"]:
        print(f"failed_restore_host_store={store.snapshot()}")
        raise RuntimeError(
            f"production L2 restore failed: {l2_a['host_admission']['restore_error']}"
        )
    l1_after = run_gate_request(
        generator,
        prompt_a,
        "A_gpu_l1_after_restore_production",
        args.n_warm,
        args.n_meas,
    )
    admission = l2_a["host_admission"]
    assert l2_a["cached_tokens"] == args.prompt_tokens - 1
    assert admission["preflight_l1_pages"] == 0
    assert admission["preflight_l2_pages"] == full_prompt_pages
    assert admission["preflight_cold_pages"] == 0
    assert admission["l2_prefix_pages"] == full_prompt_pages
    assert admission["restored_pages"] == full_prompt_pages
    assert admission["restore_succeeded"] is True
    assert admission["reserved_destination_pages"] == admission["destination_pages"]
    assert admission["reserved_suffix_output_pages"] == admission["requested_suffix_output_pages"]
    assert l1_after["cached_tokens"] == args.prompt_tokens - 1

    gpu_l2_digests = gpu_prefix_digests(cache, generator.pagetable, a_hashes)
    assert gpu_l2_digests == host_a_digests
    changed_pages = sum(
        left != right
        for left, right in zip(l1_a["physical_prompt_pages"], l2_a["physical_prompt_pages"])
    )
    assert changed_pages == full_prompt_pages
    assert l2_a["generated_ids"] == l1_after["generated_ids"]
    assert l2_a["top_k_tokens"] == l1_after["top_k_tokens"]
    top_k_max_abs = probability_max_abs(l2_a, l1_after)
    print(f"l2_vs_l1_top16_prob_max_abs={top_k_max_abs:.9g}")
    # The first post-restore token is deliberately eager while the following
    # L1 control can use the production outer graph. GLM correctness policy
    # therefore requires identical generated/top-k IDs and bounded probability
    # drift, not exact graph-vs-eager floating-point equality.
    assert top_k_max_abs <= 0.05
    for result in (cold_a, l1_a, l2_a, l1_after):
        assert result["unique_tokens"] > 1
        assert max_run(result["generated_ids"]) < len(result["generated_ids"])

    final_store = store.snapshot()
    speedup = cold_a["ttft_seconds"] / l2_a["ttft_seconds"]
    decode_delta = l2_a["decode_tok_s"] / l1_after["decode_tok_s"] - 1.0
    assert speedup >= 10.0, f"L2 speedup {speedup:.3f}x indicates a transfer-layout defect"
    assert decode_delta >= -0.05, f"post-hydration decode regressed {decode_delta * 100:.3f}%"
    assert final_store["bytes_used"] <= final_store["max_bytes"]
    assert final_store["bytes_reserved"] <= final_store["max_bytes"]
    assert final_store["peak_staging_bytes"] <= args.staging_pages * store.page_bytes
    assert final_store["export_failures"] == 0
    assert final_store["import_failures"] == 0
    assert set(final_store["d2h_by_device"]) == {f"cuda:{index}" for index in range(8)}
    assert set(final_store["h2d_by_device"]) == {f"cuda:{index}" for index in range(8)}

    print(f"a_spill_caller_wait_seconds={a_spill_wait:.6f}")
    print(f"forced_gpu_eviction_pages={forced_eviction_pages}")
    print(
        f"a_spill_delta_bytes={after_a_spill['d2h_bytes']} "
        f"a_spill_delta_wall_seconds={after_a_spill['d2h_wall_seconds']:.6f} "
        "d2h_overlapped_useful_work=False"
    )
    print(f"nonidentity_restore_pages={changed_pages}")
    print(f"canonical_digest_count={len(gpu_l2_digests)} exact_host_l2=True")
    print(
        f"value_gate: cold_ttft={cold_a['ttft_seconds']:.6f}s "
        f"l2_ttft={l2_a['ttft_seconds']:.6f}s speedup={speedup:.3f}x "
        f"l1_ttft={l1_after['ttft_seconds']:.6f}s "
        f"l2_decode={l2_a['decode_tok_s']:.4f} "
        f"l1_decode={l1_after['decode_tok_s']:.4f} "
        f"decode_delta={decode_delta * 100:.3f}%"
    )
    print(f"host_store={final_store}")
    print("RESULT: PASS")
    generator.pagetable.set_host_page_store(None)
    model.unload()


if __name__ == "__main__":
    main()
