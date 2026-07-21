#!/usr/bin/env python
"""Two-request GLM prompt-cache concurrency correctness probe.

Loads the indexer-bearing four-layer minimodel, enqueues two identical prompts
at once, verifies that their complete prompt pages are physically shared, and
lets both requests decode in the same scheduler iterations. The probe reports
prefill/TTFT, aggregate decode throughput, token diversity and sidecar presence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.sampler import GreedySampler


DEFAULT_MODEL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"


def build_prompt(tokenizer, length: int) -> torch.Tensor:
    base = tokenizer.encode(
        "The quick brown fox jumps over the lazy dog near the old bridge. " * 8,
        encode_special_tokens=True,
    )
    reps = (length + base.shape[1] - 1) // base.shape[1]
    return base.repeat(1, reps)[:, :length].contiguous()


def max_run(ids: list[int]) -> int:
    best = run = 0
    previous = None
    for token in ids:
        run = run + 1 if token == previous else 1
        best = max(best, run)
        previous = token
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--cache-size", type=int, default=2048)
    parser.add_argument("--max-chunk", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    assert args.cache_size % PAGE_SIZE == 0
    assert args.prompt_tokens > PAGE_SIZE

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    device = torch.device(args.device)
    cache = Cache(
        model,
        max_num_tokens=args.cache_size,
        max_batch_size=2,
    )
    model.load(
        progressbar=True,
        device=device,
        max_batch_size=2,
        max_chunk_size=args.max_chunk,
    )
    tokenizer = Tokenizer.from_config(config)
    prompt = build_prompt(tokenizer, args.prompt_tokens)
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=2,
        max_chunk_size=args.max_chunk,
        enable_defrag=False,
    )

    serials = []
    for label in ("A", "B"):
        serial = generator.enqueue(Job(
            input_ids=prompt.clone(),
            max_new_tokens=args.decode_tokens,
            sampler=GreedySampler(),
            identifier=label,
        ))
        serials.append(serial)

    started = time.perf_counter()
    first_token_at = {}
    finished_at = {}
    output_ids = defaultdict(list)
    shared_pages = 0
    shared_refcount = 0
    saw_batched_decode = False

    while generator.num_remaining_jobs():
        results = generator.iterate()
        active_ready = [job for job in generator.active_jobs if job.is_prefill_done()]
        if len(active_ready) == 2:
            saw_batched_decode = True
        if len(generator.active_jobs) == 2:
            seq_a = generator.active_jobs[0].sequences[0]
            seq_b = generator.active_jobs[1].sequences[0]
            if seq_a.allocated_pages is not None and seq_b.allocated_pages is not None:
                shared_pages = sum(
                    page_a is page_b
                    for page_a, page_b in zip(seq_a.allocated_pages, seq_b.allocated_pages)
                )
                shared_refcount = max(
                    (page.ref_count for page in seq_a.allocated_pages), default=0
                )
        now = time.perf_counter()
        for result in results:
            serial = result.get("serial")
            token_ids = result.get("token_ids")
            if token_ids is not None:
                values = token_ids.reshape(-1).tolist()
                if values:
                    first_token_at.setdefault(serial, now)
                    output_ids[serial].extend(int(v) for v in values)
            held = result.get("held")
            if held and held.get("token_ids") is not None:
                values = held["token_ids"].reshape(-1).tolist()
                if values:
                    first_token_at.setdefault(serial, now)
                    output_ids[serial].extend(int(v) for v in values)
            if result.get("eos"):
                finished_at[serial] = now

    torch.cuda.synchronize()
    ended = time.perf_counter()

    sidecars = [
        layer.indexer_k
        for layer in cache.layers.values()
        if getattr(layer, "indexer_k", None) is not None
    ]
    ttfts = [first_token_at[s] - started for s in serials]
    last_first = max(first_token_at.values())
    total_decode = sum(len(output_ids[s]) for s in serials)
    decode_wall = max(ended - last_first, 1e-9)
    aggregate_prefill = args.prompt_tokens * len(serials) / max(ttfts)
    aggregate_decode = total_decode / decode_wall

    print(f"model={args.model}")
    print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"prompt_tokens={args.prompt_tokens} decode_tokens={args.decode_tokens} "
        f"cache_size={args.cache_size} max_chunk={args.max_chunk}"
    )
    print(
        f"shared_pages={shared_pages} shared_refcount={shared_refcount} "
        f"batched_decode={saw_batched_decode} sidecars={len(sidecars)}"
    )
    print(
        f"ttft_a_ms={ttfts[0] * 1000:.2f} ttft_b_ms={ttfts[1] * 1000:.2f} "
        f"aggregate_prefill_tok_s={aggregate_prefill:.2f}"
    )
    print(
        f"aggregate_decode_tok_s={aggregate_decode:.2f} "
        f"decode_wall_s={decode_wall:.4f} total_wall_s={ended - started:.4f}"
    )
    for label, serial in zip(("A", "B"), serials):
        ids = output_ids[serial]
        print(
            f"request_{label}: tokens={len(ids)} unique={len(set(ids))} "
            f"max_run={max_run(ids)} ids={ids}"
        )

    assert shared_pages >= 1, "identical concurrent prompts did not share a cache page"
    assert shared_refcount >= 2, "shared prompt page was not referenced by both requests"
    assert saw_batched_decode, "requests did not overlap in the decode batch"
    assert sidecars, "no paged GLM indexer sidecar was allocated"
    # The dynamic generator reserves the prompt's final token as the first
    # cache-writing/sample step, so streaming exposes max_new_tokens - 1 here.
    assert all(len(output_ids[s]) >= args.decode_tokens - 1 for s in serials)
    assert all(max_run(output_ids[s]) < args.decode_tokens for s in serials)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
