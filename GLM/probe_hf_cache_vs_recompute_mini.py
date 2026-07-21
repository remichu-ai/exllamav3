#!/usr/bin/env python
"""
Compare HF GLM full-prefix recompute against cached final-token decode.

This is the Step 1 oracle for the attention cache-vs-recompute phase. It uses
the repaired HF mini model and records the final token at key boundaries.
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from exllamav3 import Config, Model, Tokenizer
from GLM.probe_mtp_same_prefix_logits import (
    PREFIX_CASES,
    PrefixCase,
    add_suffix,
    candidate_map,
    topk_pairs,
)
from GLM.probe_mtp_target_recompute_oracle import ENV_KEYS_TO_LOG, PROMPT, build_input_ids


DEFAULT_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx"


@dataclass
class TensorRecord:
    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    tensor: torch.Tensor


class TraceCollector:
    def __init__(self) -> None:
        self.records: list[TensorRecord] = []

    def clear(self) -> None:
        self.records.clear()

    def record(self, name: str, x: torch.Tensor) -> None:
        y = x.detach()
        if y.dim() >= 3:
            y = y[:, -1:, :]
        elif y.dim() == 2:
            y = y[-1:, :]
        self.records.append(
            TensorRecord(
                name=name,
                shape=tuple(x.shape),
                dtype=str(x.dtype),
                device=str(x.device),
                tensor=y.float().cpu().contiguous(),
            )
        )

    def by_name(self) -> dict[str, TensorRecord]:
        return {rec.name: rec for rec in self.records}


def selected_case(raw: str) -> PrefixCase:
    matches = [case for case in PREFIX_CASES if case.name == raw]
    if not matches:
        raise ValueError(f"unknown prefix case {raw!r}; choices={[case.name for case in PREFIX_CASES]}")
    return matches[0]


def parse_dtype(raw: str) -> torch.dtype:
    if raw == "auto":
        return torch.bfloat16
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if raw not in mapping:
        raise ValueError(f"unknown dtype {raw!r}")
    return mapping[raw]


def parse_device_map(raw: str) -> str | None:
    if raw in ("none", "None", ""):
        return None
    return raw


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    return float(F.cosine_similarity(af, bf, dim=0).item())


def kl_div(ref: torch.Tensor, cur: torch.Tensor) -> float:
    ref_logp = F.log_softmax(ref, dim=-1)
    cur_logp = F.log_softmax(cur, dim=-1)
    return float(F.kl_div(cur_logp, ref_logp.exp(), reduction="sum").item())


def js_div(ref: torch.Tensor, cur: torch.Tensor) -> float:
    ref_logp = F.log_softmax(ref, dim=-1)
    cur_logp = F.log_softmax(cur, dim=-1)
    ref_p = ref_logp.exp()
    cur_p = cur_logp.exp()
    mix = 0.5 * (ref_p + cur_p)
    return float(
        0.5 * F.kl_div(mix.log(), ref_p, reduction="sum").item()
        + 0.5 * F.kl_div(mix.log(), cur_p, reduction="sum").item()
    )


def compare_tensor(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float]:
    diff = (cur.float() - ref.float()).abs()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "cosine": cosine(ref, cur),
    }


def compare_logits(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float | int]:
    out: dict[str, float | int] = compare_tensor(ref, cur)
    ref_top20 = set(torch.topk(ref, k=20).indices.tolist())
    cur_top20 = set(torch.topk(cur, k=20).indices.tolist())
    out["kl_vs_ref"] = kl_div(ref, cur)
    out["js_vs_ref"] = js_div(ref, cur)
    out["top20_overlap_vs_ref"] = len(ref_top20 & cur_top20)
    return out


def print_metrics(prefix: str, metrics: dict[str, float | int]) -> None:
    print(
        prefix
        + " "
        + " ".join(
            f"{key}={value:.8g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in metrics.items()
        ),
        flush=True,
    )


def print_logits(label: str, case: PrefixCase, vec: torch.Tensor, ref: torch.Tensor | None) -> None:
    top20 = topk_pairs(vec, 20)
    margin = top20[0][1] - top20[1][1] if len(top20) >= 2 else math.nan
    print(f"[{label}] argmax={top20[0][0]} margin_top1_top2={margin:.8g}", flush=True)
    print(f"[{label}] top20={top20}", flush=True)
    print(f"[{label}] candidate_logits={candidate_map(vec, case.candidates)}", flush=True)
    if ref is not None:
        print_metrics(f"[{label}] logits_vs_full", compare_logits(ref, vec))


def install_hooks(model: torch.nn.Module, collector: TraceCollector) -> list[torch.utils.hooks.RemovableHandle]:
    handles: list[torch.utils.hooks.RemovableHandle] = []
    layers = model.model.layers

    def layer_pre_hook(layer_idx: int):
        def hook(_module, args):
            if args and torch.is_tensor(args[0]):
                collector.record(f"layer{layer_idx}.input", args[0])

        return hook

    def layer_hook(layer_idx: int):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(hidden):
                collector.record(f"layer{layer_idx}.output", hidden)

        return hook

    def attn_hook(layer_idx: int):
        def hook(_module, _args, output):
            attn_out = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(attn_out):
                collector.record(f"layer{layer_idx}.attn_out", attn_out)

        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(layer_pre_hook(idx)))
        handles.append(layer.register_forward_hook(layer_hook(idx)))
        handles.append(layer.self_attn.register_forward_hook(attn_hook(idx)))
    return handles


def build_ids(model_dir: str, prompt: str, case: PrefixCase) -> torch.Tensor:
    config = Config.from_directory(model_dir)
    exl_model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(exl_model, tokenizer, prompt)
    return add_suffix(input_ids, case.suffix)


@torch.inference_mode()
def forward_full(model: torch.nn.Module, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    outputs = model(
        input_ids=ids.to(device),
        use_cache=False,
        logits_to_keep=1,
        return_dict=True,
    )
    return outputs.logits[0, -1, :].detach().float().cpu()


@torch.inference_mode()
def forward_cached(
    model: torch.nn.Module,
    ids: torch.Tensor,
    device: torch.device,
    collector: TraceCollector,
) -> torch.Tensor:
    prefix = ids[:, :-1].to(device)
    token = ids[:, -1:].to(device)
    prefill = model(
        input_ids=prefix,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    cache_pos = prefix.shape[1]
    collector.clear()
    decode = model(
        input_ids=token,
        past_key_values=prefill.past_key_values,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    print(f"cache_pos  : {cache_pos}", flush=True)
    return decode.logits[0, -1, :].detach().float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--prefix_case", default="initial")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--device_map", default="none")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn_implementation", default="eager", choices=("eager", "sdpa"))
    args = ap.parse_args()

    case = selected_case(args.prefix_case)
    ids = build_ids(args.model_dir, args.prompt, case)
    device = torch.device(args.device)
    device_map = parse_device_map(args.device_map)
    dtype = parse_dtype(args.dtype)

    print("=" * 74)
    print("GLM HF cache-vs-recompute mini probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"prefix     : {args.prefix_case}")
    print(f"tokens     : {ids.shape[1]}")
    print(f"cache mode : full-prefix no-cache vs prefill+single-token cached")
    print(f"device     : {device}")
    print(f"device_map : {device_map}")
    print(f"dtype      : {dtype}")
    print(f"attn_impl  : {args.attn_implementation}")
    print("env        : " + " ".join(
        f"{key}={os.environ[key]}" for key in ENV_KEYS_TO_LOG if key in os.environ
    ))

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    if device_map is None:
        model.to(device)
    else:
        device = next(model.parameters()).device
        print(f"input dev  : {device}", flush=True)
    model.eval()

    collector = TraceCollector()
    handles = install_hooks(model, collector)
    try:
        collector.clear()
        full_logits = forward_full(model, ids, device)
        full_records = collector.by_name()

        collector.clear()
        cached_logits = forward_cached(model, ids, device, collector)
        cached_records = collector.by_name()
    finally:
        for handle in handles:
            handle.remove()

    print_logits("full", case, full_logits, None)
    print_logits("cached", case, cached_logits, full_logits)

    first_divergent = "none"
    for name in sorted(full_records):
        ref = full_records[name]
        cur = cached_records.get(name)
        if cur is None:
            print(f"[compare] name={name} missing_cached=True", flush=True)
            continue
        metrics = compare_tensor(ref.tensor, cur.tensor)
        print(
            f"[compare] name={name} ref_shape={ref.shape} cur_shape={cur.shape} "
            f"ref_dtype={ref.dtype} cur_dtype={cur.dtype} "
            f"max_abs_diff={metrics['max_abs_diff']:.8g} "
            f"mean_abs_diff={metrics['mean_abs_diff']:.8g} cosine={metrics['cosine']:.8g}",
            flush=True,
        )
        if first_divergent == "none" and metrics["max_abs_diff"] != 0.0:
            first_divergent = name

    print(f"first_divergent_boundary={first_divergent}", flush=True)
    print("prefill/decode tok/s: N/A", flush=True)


if __name__ == "__main__":
    main()
