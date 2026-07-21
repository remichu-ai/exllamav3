#!/usr/bin/env python3
"""Force one prompt out of GPU L1 and validate the Phase 0 shadow observer."""

from __future__ import annotations

import argparse
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.sampler import GreedySampler


DEFAULT_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer"


def roundup(value: int) -> int:
    return (value + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE


def build_prompt(tokenizer, label: str, length: int) -> torch.Tensor:
    passage = tokenizer.encode(
        (
            f"Archive {label} contains engineering notes about a fictional orbital telescope. "
            f"Every record in archive {label} is independent from the other test archive. "
        ) * 16,
        encode_special_tokens=True,
    )[0]
    tokens = passage.repeat(1 + length // passage.numel())[:length]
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
        max_new_tokens=n_warm + n_meas,
        sampler=GreedySampler(),
        identifier=label,
        use_partial_prompt_cache=False,
    )
    generator.enqueue(job)
    generated = []
    timed_tokens = 0
    timed_wall = 0.0
    final = None
    while generator.num_remaining_jobs():
        started = time.perf_counter()
        results = generator.iterate()
        elapsed = time.perf_counter() - started
        iteration_tokens = []
        for result in results:
            token_ids = result.get("token_ids")
            if token_ids is not None:
                iteration_tokens.extend(int(token) for token in token_ids.reshape(-1).tolist())
            held = result.get("held")
            if held and held.get("token_ids") is not None:
                iteration_tokens.extend(int(token) for token in held["token_ids"].reshape(-1).tolist())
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
    ttft = float(final["time_prefill"])
    metrics = {
        "label": label,
        "prompt_tokens": prompt.shape[1],
        "cached_tokens": int(final["cached_tokens"]),
        "prefill_tok_s": prompt.shape[1] / ttft,
        "ttft_seconds": ttft,
        "decode_tok_s": timed_tokens / timed_wall,
        "timed_decode_tokens": timed_tokens,
        "timed_decode_wall_seconds": timed_wall,
        "generated_tokens": len(generated),
        "unique_tokens": len(set(generated)),
        "max_run": max_run(generated),
        "paged_cache_trace": final.get("paged_cache_trace"),
        "text": final.get("full_completion", ""),
    }
    print(
        f"{label}: prefill={metrics['prefill_tok_s']:.1f} tok/s "
        f"TTFT={metrics['ttft_seconds']:.4f}s decode={metrics['decode_tok_s']:.2f} tok/s "
        f"cached={metrics['cached_tokens']} unique={metrics['unique_tokens']}/{metrics['generated_tokens']} "
        f"max_run={metrics['max_run']}",
        flush=True,
    )
    print(f"{label}: trace={metrics['paged_cache_trace']}", flush=True)
    print(f"{label}: text={metrics['text'][:240]!r}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-tokens", type=int, default=4097)
    parser.add_argument("--n-warm", type=int, default=4)
    parser.add_argument("--n-meas", type=int, default=16)
    parser.add_argument("--max-chunk", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    assert args.prompt_tokens > PAGE_SIZE

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    cache_tokens = roundup(args.prompt_tokens + args.n_warm + args.n_meas)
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
    prompt_a = build_prompt(tokenizer, "ALPHA", args.prompt_tokens)
    prompt_b = build_prompt(tokenizer, "BETA", args.prompt_tokens)

    print(f"model={args.model}")
    print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"cache_tokens={cache_tokens} prompt_tokens={args.prompt_tokens} "
        f"max_chunk={args.max_chunk} n_warm={args.n_warm} n_meas={args.n_meas}"
    )
    cold_a = run_request(generator, prompt_a, "A_cold", args.n_warm, args.n_meas)
    run_request(generator, prompt_b, "B_evicts_A", args.n_warm, args.n_meas)
    shadow_a = run_request(generator, prompt_a, "A_shadow_replay", args.n_warm, args.n_meas)
    l1_a = run_request(generator, prompt_a, "A_l1_control", args.n_warm, args.n_meas)

    trace = shadow_a["paged_cache_trace"]
    assert trace is not None
    assert trace["hypothetical_l2_pages"] > 0
    assert shadow_a["cached_tokens"] == 0
    assert l1_a["cached_tokens"] >= trace["hypothetical_l2_tokens"]
    assert all(result["unique_tokens"] > 1 and result["max_run"] < result["generated_tokens"]
               for result in (cold_a, shadow_a, l1_a))

    exact_avoided = shadow_a["ttft_seconds"] - l1_a["ttft_seconds"]
    print(
        f"exact_hypothetical_l2_avoided_seconds={exact_avoided:.6f} "
        f"shadow_ttft={shadow_a['ttft_seconds']:.6f} l1_ttft={l1_a['ttft_seconds']:.6f}"
    )
    print(f"trace_snapshot={generator.pagetable.trace.snapshot()}")
    print("RESULT: PASS")

    model.unload()


if __name__ == "__main__":
    main()
