#!/usr/bin/env python3
"""Force and validate a synchronous single-device Phase 2 host-cache hit."""

from __future__ import annotations

import argparse
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache import HostPageStore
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
        "host_admission": dict(admission) if admission is not None else None,
        "text": final.get("full_completion", ""),
    }
    print(
        f"{label}: prefill={metrics['prefill_tok_s']:.1f} tok/s "
        f"TTFT={metrics['ttft_seconds']:.6f}s decode={metrics['decode_tok_s']:.2f} tok/s "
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
    print(f"{label}: text={metrics['text'][:240]!r}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-tokens", type=int, default=4097)
    parser.add_argument("--n-warm", type=int, default=4)
    parser.add_argument("--n-meas", type=int, default=16)
    parser.add_argument("--max-chunk", type=int, default=512)
    parser.add_argument("--host-pages", type=int, default=0)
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
    full_prompt_pages = (args.prompt_tokens - 1) // PAGE_SIZE
    host_pages = args.host_pages or full_prompt_pages
    store = HostPageStore(
        cache,
        max_pages=host_pages,
        pin_memory=True,
    )
    generator.pagetable.set_host_page_store(store)
    prompt_a = build_prompt(tokenizer, "ALPHA", args.prompt_tokens)
    prompt_b = build_prompt(tokenizer, "BETA", args.prompt_tokens)

    print(f"model={args.model}")
    print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"cache_tokens={cache_tokens} prompt_tokens={args.prompt_tokens} "
        f"host_pages={host_pages} host_page_bytes={store.page_bytes} "
        f"host_max_bytes={store.max_bytes} max_chunk={args.max_chunk} "
        f"n_warm={args.n_warm} n_meas={args.n_meas}"
    )
    cold_a = run_request(generator, prompt_a, "A_cold", args.n_warm, args.n_meas)
    evict_b = run_request(generator, prompt_b, "B_evicts_A", args.n_warm, args.n_meas)
    l2_a = run_request(generator, prompt_a, "A_l2_restore", args.n_warm, args.n_meas)
    l1_a = run_request(generator, prompt_a, "A_l1_control", args.n_warm, args.n_meas)

    assert cold_a["cached_tokens"] == 0
    assert evict_b["cached_tokens"] == 0
    assert l2_a["cached_tokens"] == full_prompt_pages * PAGE_SIZE
    assert l1_a["cached_tokens"] == full_prompt_pages * PAGE_SIZE
    assert l2_a["host_admission"]["l2_prefix_pages"] == full_prompt_pages
    assert l2_a["host_admission"]["restored_pages"] == full_prompt_pages
    assert l2_a["host_admission"]["restore_succeeded"] is True
    assert l1_a["host_admission"]["l1_prefix_pages"] == full_prompt_pages
    assert l1_a["host_admission"]["restore_attempted"] is False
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

    print(f"l2_vs_l1_top16_prob_max_abs={top_k_max_abs:.9g}")
    print(f"host_store={store.snapshot()}")
    print("RESULT: PASS")
    generator.pagetable.set_host_page_store(None)
    model.unload()


if __name__ == "__main__":
    main()
