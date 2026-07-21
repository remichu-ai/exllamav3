#!/usr/bin/env python
"""Send overlapping identical OpenAI requests to a Gallama GLM server."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import time

import httpx


def quality(text: str) -> dict:
    words = text.split()
    trigrams = Counter(tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2)))
    return {
        "chars": len(text),
        "words": len(words),
        "nul": text.count("\x00"),
        "unique_words": len(set(words)),
        "max_trigram_repeats": max(trigrams.values(), default=0),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="local")
    parser.add_argument(
        "--corpus",
        default="exllamav3/conversion/standard_cal_data/wiki.utf8",
    )
    parser.add_argument("--chars", type=int, default=150000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    assert args.concurrency >= 1

    with open(args.corpus, "r", encoding="utf-8", errors="replace") as handle:
        passage = handle.read(args.chars)
    prompt = (
        "Read the source passage below. Then give a concise, coherent account "
        "of its three most important themes and cite one concrete example for "
        "each. Do not copy long spans or discuss these instructions.\n\n"
        "SOURCE PASSAGE\n" + passage + "\nEND SOURCE PASSAGE"
    )
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": None,
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(900.0)) as client:
        ready = asyncio.Event()

        async def request(label: str):
            await ready.wait()
            started = time.perf_counter()
            first_token_at = None
            text_parts = []
            reasoning_parts = []
            usage = {}
            async with client.stream("POST", args.url, json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    payload = json.loads(data)
                    if payload.get("usage"):
                        usage = payload["usage"]
                    for choice in payload.get("choices", []):
                        delta = choice.get("delta") or {}
                        text = delta.get("content") or ""
                        reasoning = (
                            delta.get("reasoning_content")
                            or delta.get("reasoning")
                            or ""
                        )
                        if text or reasoning:
                            first_token_at = first_token_at or time.perf_counter()
                        if text:
                            text_parts.append(text)
                        if reasoning:
                            reasoning_parts.append(reasoning)
            ended = time.perf_counter()
            assert first_token_at is not None, f"request {label} streamed no text"
            assert usage, f"request {label} returned no usage"
            return {
                "label": label,
                "started": started,
                "first_token_at": first_token_at,
                "ended": ended,
                "text": "".join(text_parts),
                "reasoning": "".join(reasoning_parts),
                "usage": usage,
            }

        labels = [chr(ord("A") + index) for index in range(args.concurrency)]
        tasks = [asyncio.create_task(request(label)) for label in labels]
        ready.set()
        results = await asyncio.gather(*tasks)

    earliest_start = min(result["started"] for result in results)
    earliest_first = min(result["first_token_at"] for result in results)
    latest_first = max(result["first_token_at"] for result in results)
    earliest_end = min(result["ended"] for result in results)
    latest_end = max(result["ended"] for result in results)
    total_prompt_tokens = sum(result["usage"]["prompt_tokens"] for result in results)
    total_output_tokens = sum(result["usage"]["completion_tokens"] for result in results)
    aggregate_decode_wall = latest_end - earliest_first
    benchmark_wall = latest_end - earliest_start
    all_decode_overlap = max(0.0, earliest_end - latest_first)

    print(
        f"url={args.url} corpus={args.corpus} chars={args.chars} "
        f"concurrency={args.concurrency} max_tokens={args.max_tokens}"
    )
    for result in results:
        label = result["label"]
        text = result["text"]
        reasoning = result["reasoning"]
        usage = result["usage"]
        ttft = result["first_token_at"] - result["started"]
        decode_wall = result["ended"] - result["first_token_at"]
        elapsed = result["ended"] - result["started"]
        prefill_tok_s = usage["prompt_tokens"] / ttft
        decode_tok_s = usage["completion_tokens"] / decode_wall
        combined = reasoning + "\n" + text
        print(
            f"request_{label}: elapsed_s={elapsed:.3f} ttft_s={ttft:.3f} "
            f"prefill_tok_s={prefill_tok_s:.2f} decode_wall_s={decode_wall:.3f} "
            f"decode_tok_s={decode_tok_s:.2f} usage={usage} quality={quality(combined)}"
        )
        print(f"--- request_{label} reasoning ---\n{reasoning}")
        print(f"--- request_{label} answer ---\n{text}")
        assert combined.strip(), f"request {label} returned no text"
        metrics = quality(combined)
        assert metrics["nul"] == 0
        assert metrics["unique_words"] >= 20
        assert metrics["max_trigram_repeats"] < 8
    print(
        f"aggregate: prompt_tokens={total_prompt_tokens} "
        f"output_tokens={total_output_tokens} "
        f"all_first_tokens_wall_s={latest_first - earliest_start:.3f} "
        f"aggregate_prefill_tok_s={total_prompt_tokens / (latest_first - earliest_start):.2f} "
        f"aggregate_decode_wall_s={aggregate_decode_wall:.3f} "
        f"aggregate_decode_tok_s={total_output_tokens / aggregate_decode_wall:.2f} "
        f"end_to_end_output_tok_s={total_output_tokens / benchmark_wall:.2f} "
        f"all_decode_overlap_s={all_decode_overlap:.3f} "
        f"benchmark_wall_s={benchmark_wall:.3f}"
    )
    print("RESULT: PASS")


if __name__ == "__main__":
    asyncio.run(main())
