from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer
from transformers.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration


DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer"
DEFAULT_OUTPUT = "tests/fixtures/minimax_m3_mini4_hf_reference.json"
DEFAULT_SEQ_LENS = "1024,1025,2048,2049,4096,4097,8192,8193,16384,16385"
DEFAULT_MAX_NEW_TOKENS = 32


SYSTEM_PROMPT = "You are a deterministic MiniMax-M3 reference runner."
USER_PROMPT = (
    "Reference task: remember the code MINI-M3-REF-2026 and answer only by continuing normally.\n"
    "The following deterministic filler fixes the token sequence for backend correctness tests."
)
FILLER_LINE = (
    "\nFact {idx:05d}: MiniMax-M3 reference fixture line. "
    "alpha={alpha:05d} beta={beta:05d} gamma={gamma:05d}."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record deterministic Hugging Face references for the 4-layer MiniMax-M3 minimodel"
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seq-lens", default=DEFAULT_SEQ_LENS, help="Comma-separated exact input token lengths")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def dtype_from_arg(dtype: str) -> torch.dtype | str:
    if dtype == "auto":
        return "auto"
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float16":
        return torch.float16
    if dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def parse_seq_lens(seq_lens: str) -> list[int]:
    result = [int(part.strip()) for part in seq_lens.split(",") if part.strip()]
    if not result:
        raise ValueError("--seq-lens must include at least one length")
    if any(seq_len <= 0 for seq_len in result):
        raise ValueError(f"--seq-lens must be positive: {result}")
    return result


def build_base_prompt(tokenizer: AutoTokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        thinking_mode="disabled",
    )


def make_fixed_input_ids(tokenizer: AutoTokenizer, seq_len: int) -> list[int]:
    prompt = build_base_prompt(tokenizer)
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    filler_idx = 1
    while len(input_ids) < seq_len:
        line = FILLER_LINE.format(
            idx=filler_idx,
            alpha=(filler_idx * 17) % 100000,
            beta=(filler_idx * 31) % 100000,
            gamma=(filler_idx * 43) % 100000,
        )
        input_ids.extend(tokenizer.encode(line, add_special_tokens=False))
        filler_idx += 1
    return input_ids[:seq_len]


def stable_sha256(values: list[int]) -> str:
    payload = ",".join(str(v) for v in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tensor_topk(logits: torch.Tensor, top_k: int) -> list[dict[str, float | int]]:
    values, indices = torch.topk(logits.float().cpu(), k=top_k)
    return [
        {"token_id": int(token_id), "logit": round(float(logit), 6)}
        for token_id, logit in zip(indices.tolist(), values.tolist(), strict=True)
    ]


def logits_stats(logits: torch.Tensor) -> dict[str, float]:
    logits_f = logits.float().cpu()
    return {
        "mean": round(float(logits_f.mean()), 6),
        "std": round(float(logits_f.std()), 6),
        "min": round(float(logits_f.min()), 6),
        "max": round(float(logits_f.max()), 6),
    }


def run_reference(
    model: MiniMaxM3SparseForConditionalGeneration,
    input_ids: list[int],
    device: str,
    max_new_tokens: int,
    top_k: int,
) -> dict[str, Any]:
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    generated_ids: list[int] = []
    step_topk: list[dict[str, Any]] = []
    step_stats: list[dict[str, Any]] = []

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    run_start = time.perf_counter()
    with torch.inference_mode():
        # Avoid materializing logits for every prompt token. At 16k context,
        # full vocab logits would add multiple GiB and can OOM the HF reference run.
        outputs = model(input_ids=input_tensor, use_cache=True, logits_to_keep=1)
        past_key_values = outputs.past_key_values
        next_logits = outputs.logits[0, -1, :]
        prefill_topk = tensor_topk(next_logits, top_k)
        prefill_stats = logits_stats(next_logits)
        next_token = int(torch.argmax(next_logits).item())

        for step in range(max_new_tokens):
            generated_ids.append(next_token)
            step_topk.append({
                "step": step,
                "topk": tensor_topk(next_logits, top_k),
            })
            step_stats.append({
                "step": step,
                "stats": logits_stats(next_logits),
            })
            token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
            outputs = model(
                input_ids=token_tensor,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            past_key_values = outputs.past_key_values
            next_logits = outputs.logits[0, -1, :]
            next_token = int(torch.argmax(next_logits).item())

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    run_s = time.perf_counter() - run_start

    return {
        "input_ids": input_ids,
        "input_len": len(input_ids),
        "input_sha256": stable_sha256(input_ids),
        "generated_ids": generated_ids,
        "generated_len": len(generated_ids),
        "generated_sha256": stable_sha256(generated_ids),
        "prefill_next_token_topk": prefill_topk,
        "prefill_next_token_stats": prefill_stats,
        "per_step_topk": step_topk,
        "per_step_stats": step_stats,
        "timing": {
            "prefill_plus_decode_s": round(run_s, 6),
        },
    }


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir).resolve()
    output = Path(args.output).resolve()
    seq_lens = parse_seq_lens(args.seq_lens)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    fixed_inputs = {str(seq_len): make_fixed_input_ids(tokenizer, seq_len) for seq_len in seq_lens}

    load_start = time.perf_counter()
    model = MiniMaxM3SparseForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=dtype_from_arg(args.dtype),
        trust_remote_code=False,
    )
    model.to(args.device)
    model.eval()
    load_s = time.perf_counter() - load_start

    results = {}
    for seq_len in seq_lens:
        input_ids = fixed_inputs[str(seq_len)]
        print(f"running seq_len {seq_len} input_sha256 {stable_sha256(input_ids)}", flush=True)
        results[str(seq_len)] = run_reference(
            model=model,
            input_ids=input_ids,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            top_k=args.top_k,
        )
        print(
            f"seq_len {seq_len} generated_sha256 {results[str(seq_len)]['generated_sha256']} "
            f"generated_ids {results[str(seq_len)]['generated_ids']}",
            flush=True,
        )

    result = {
        "format_version": 2,
        "description": "Hugging Face dense references for the 4-layer MiniMax-M3 minimodel. Output quality is intentionally irrelevant; use token/logit stability as a backend correctness target.",
        "model_dir": str(model_dir),
        "model_class": "transformers.models.minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration",
        "device": args.device,
        "dtype": args.dtype,
        "seq_lens": seq_lens,
        "max_new_tokens": args.max_new_tokens,
        "top_k": args.top_k,
        "tokenizer_class": tokenizer.__class__.__name__,
        "fixed_prompt_seed": {
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": USER_PROMPT,
            "filler_line": FILLER_LINE,
        },
        "timing": {
            "load_s": round(load_s, 6),
        },
        "cases": results,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    print(f"wrote {output}")
    print(f"load_s {load_s:.3f}")


if __name__ == "__main__":
    main()
