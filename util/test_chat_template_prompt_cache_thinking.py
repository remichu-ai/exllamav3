#!/usr/bin/env python3
"""Exercise Gallama prompt-cache reuse with MiniMax-M3 thinking history.

This sends a small sequence of OpenAI-compatible chat-completions requests to a
running Gallama server and prints local tokenizer common-prefix expectations plus
API usage/response snippets. Backend cache_tok/cache_pg still need to be read
from server logs (or strace) for authoritative cache reuse.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from copy import deepcopy
from collections.abc import Mapping
from typing import Any

from transformers import AutoTokenizer
from pathlib import Path

PAGE_SIZE = 256
DEFAULT_MODEL_DIR = "/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"


def repeated(label: str, words: str, repeats: int) -> str:
    return f"{label}: " + " ".join([words] * repeats)


def build_transcripts(marker: str) -> dict[str, list[dict[str, Any]]]:
    user1 = repeated(
        f"CACHE-THINKING {marker} user one",
        "alpha beta gamma delta epsilon zeta eta theta",
        24,
    )
    user2 = repeated(
        f"CACHE-THINKING {marker} user two",
        "red blue green yellow orange purple black white",
        24,
    )
    user3 = repeated(
        f"CACHE-THINKING {marker} user three",
        "short follow up cache probe",
        4,
    )

    reasoning1 = repeated(
        f"CACHE-THINKING {marker} assistant one hidden reasoning",
        "r1 step check cache template exact replay",
        48,
    )
    reasoning2 = repeated(
        f"CACHE-THINKING {marker} assistant two hidden reasoning",
        "r2 step check cache template exact replay",
        48,
    )
    final1 = f"CACHE-THINKING {marker} assistant one final answer."
    final2 = f"CACHE-THINKING {marker} assistant two final answer."

    full = [
        {"role": "user", "content": user1},
        {"role": "assistant", "content": f"<mm:think>{reasoning1}</mm:think>{final1}"},
        {"role": "user", "content": user2},
        {"role": "assistant", "content": f"<mm:think>{reasoning2}</mm:think>{final2}"},
        {"role": "user", "content": user3},
    ]

    strip_assistant2 = deepcopy(full)
    strip_assistant2[3] = {"role": "assistant", "content": final2}

    strip_both = deepcopy(strip_assistant2)
    strip_both[1] = {"role": "assistant", "content": final1}

    reasoning_content = [
        {"role": "user", "content": user1},
        {"role": "assistant", "reasoning_content": reasoning1, "content": final1},
        {"role": "user", "content": user2},
        {"role": "assistant", "reasoning_content": reasoning2, "content": final2},
        {"role": "user", "content": user3},
    ]

    return {
        "full": full,
        "strip_assistant2": strip_assistant2,
        "strip_both": strip_both,
        "reasoning_content": reasoning_content,
    }


def render_tokens(tokenizer: Any, messages: list[dict[str, Any]], thinking_mode: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        conversation=messages,
        add_generation_prompt=True,
        thinking_mode=thinking_mode,
        tokenize=True,
    )
    if isinstance(rendered, Mapping):
        return list(rendered["input_ids"])
    return list(rendered)


def common_prefix(a: list[int], b: list[int]) -> int:
    prefix = 0
    for left, right in zip(a, b):
        if left != right:
            break
        prefix += 1
    return prefix


def expected_cache_summary(tokenizer: Any, transcripts: dict[str, list[dict[str, Any]]], thinking_mode: str) -> dict[str, Any]:
    rendered = {name: render_tokens(tokenizer, messages, thinking_mode) for name, messages in transcripts.items()}
    full = rendered["full"]
    summary: dict[str, Any] = {
        "thinking_mode": thinking_mode,
        "page_size": PAGE_SIZE,
        "lengths": {name: len(tokens) for name, tokens in rendered.items()},
        "common_prefix_vs_full": {},
    }

    for name, tokens in rendered.items():
        prefix = common_prefix(full, tokens)
        first_diff = None
        if prefix < min(len(full), len(tokens)):
            first_diff = {
                "index": prefix,
                "full_id": full[prefix],
                "variant_id": tokens[prefix],
                "full_token": tokenizer.decode([full[prefix]]),
                "variant_token": tokenizer.decode([tokens[prefix]]),
            }
        summary["common_prefix_vs_full"][name] = {
            "tokens": prefix,
            "full_pages": prefix // PAGE_SIZE,
            "partial_page_tokens": prefix % PAGE_SIZE,
            "first_diff": first_diff,
        }

    return summary


def post_chat_completion(base_url: str, model: str, messages: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": None,
        "temperature": 0,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer test"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc
    elapsed = time.perf_counter() - started
    parsed = json.loads(body)
    parsed["client_elapsed_s"] = elapsed
    return parsed


def response_summary(name: str, response: dict[str, Any]) -> dict[str, Any]:
    message = response.get("choices", [{}])[0].get("message", {})
    content = message.get("content", "") or ""
    return {
        "case": name,
        "id": response.get("id"),
        "usage": response.get("usage"),
        "finish_reason": response.get("choices", [{}])[0].get("finish_reason"),
        "client_elapsed_s": round(response.get("client_elapsed_s", 0), 3),
        "content_snippet": content[:120],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="local")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--marker", default=f"run-{int(time.time())}")
    parser.add_argument("--thinking-mode", choices=["enabled", "disabled", "adaptive"], default="disabled")
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--output", help="Optional JSONL output path")
    parser.add_argument("--skip-api", action="store_true", help="Only print local tokenizer expectations")
    args = parser.parse_args()

    output_file = open(args.output, "w", encoding="utf-8") if args.output else None

    def emit(record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        print(line)
        if output_file:
            output_file.write(line + "\n")
            output_file.flush()

    try:
        transcripts = build_transcripts(args.marker)
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        if not tokenizer.chat_template:
            tokenizer.chat_template = Path(args.model_dir, "chat_template.jinja").read_text(encoding="utf-8")
        expected = expected_cache_summary(tokenizer, transcripts, args.thinking_mode)
        emit({"marker": args.marker, "expected": expected})
        if args.skip_api:
            return

        sequence = [
            ("warm_full", transcripts["full"]),
            ("repeat_full", transcripts["full"]),
            ("reasoning_content", transcripts["reasoning_content"]),
            ("strip_assistant2", transcripts["strip_assistant2"]),
            ("strip_both", transcripts["strip_both"]),
        ]
        for name, messages in sequence:
            response = post_chat_completion(args.base_url, args.model, messages, args.max_tokens)
            emit(response_summary(name, response))
    finally:
        if output_file:
            output_file.close()


if __name__ == "__main__":
    main()
