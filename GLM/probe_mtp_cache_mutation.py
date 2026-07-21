#!/usr/bin/env python
"""
Probe whether a GLM-5.2 MTP draft pass mutates target-visible state.

This is intentionally narrower than the generator-level speculative probe. It
builds the post-first-token state directly, compares the next target token with
and without an intervening MTP draft pass, and fingerprints target cache/module
state before and after the draft pass.
"""
from __future__ import annotations

import argparse
import os
import time
import contextlib
import atexit
import inspect
from collections.abc import Iterable
import types

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler  # noqa: F401
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.util.tensor import g_tensor_cache

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = (
    "Write a concise technical note about why speculative decoding preserves "
    "greedy output when every drafted token is verified by the target model."
)

MODULE_ATTRS = (
    "_glm_idx_kcache",
    "_glm_idx_kcache_len",
    "_glm_idx_cached_topk",
    "_glm_gather_cached_pos",
    "_glm_gather_cached_idx",
    "_glm_gather_cached_k",
    "_glm_gather_cached_v",
    "_b12x_cache",
    "_b12x_idx",
    "_latent_contig_cache",
    "_decode_graph_T",
    "_latent_graph_idx",
    "_segment_graph_active",
    "_prefill_graph_active",
    "_idx_tail_graphs",
    "_idx_tail_outs",
)


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def cache_size_for(prompt_len: int, extra_tokens: int) -> int:
    needed = prompt_len + extra_tokens + 2
    return ((needed + PAGE - 1) // PAGE) * PAGE


def build_input_ids(model: Model, tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    text = model.default_chat_prompt(prompt, None)
    return tokenizer.encode(text, encode_special_tokens=True).contiguous()


def reset_glm_runtime_state(model: Model) -> None:
    g_tensor_cache.drop_all()
    for name in list(vars(model)):
        if name.startswith("_prefill_graph_seg_") or name.startswith("_ls_graph_"):
            delattr(model, name)
    for module in model:
        begin_sequence = getattr(module, "_glm_begin_sequence", None)
        if begin_sequence is not None:
            begin_sequence()
        if hasattr(module, "_latent_contig_cache"):
            module._latent_contig_cache = None
            module._latent_contig_cache_capacity_tokens = 0
        for name in (
            "_b12x_cache",
            "_b12x_static_q",
            "_b12x_static_active",
            "_b12x_graph",
            "_b12x_graph_pv",
            "_idx_graph",
            "_idx_static_x",
            "_idx_static_qr",
            "_idx_static_pos",
            "_idx_out_q",
            "_idx_out_k",
            "_idx_out_wp",
            "_idx_score_out",
            "_idx_score_tdev",
            "_idx_score_graph",
            "_decode_graph_T",
            "_latent_graph_idx",
            "_prefill_graph_cs",
        ):
            if hasattr(module, name):
                setattr(module, name, None)
        if hasattr(module, "_segment_graph_active"):
            module._segment_graph_active = False
        if hasattr(module, "_prefill_graph_active"):
            module._prefill_graph_active = False
        if hasattr(module, "_idx_tail_graphs"):
            module._idx_tail_graphs = {}
        if hasattr(module, "_idx_tail_outs"):
            module._idx_tail_outs = {}


def zero_cache(cache: Cache) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    with torch.inference_mode():
        for layer in cache.layers.values():
            if layer.k is not None:
                layer.k.zero_()
            if layer.v is not None:
                layer.v.zero_()


def block_table(cache_tokens: int) -> torch.Tensor:
    return torch.arange(cache_tokens // PAGE, dtype=torch.int32).view(1, -1)


def cache_storage_summary(cache: Cache | None) -> tuple[int, int, list[str]]:
    if cache is None:
        return 0, 0, []
    tensor_count = 0
    byte_count = 0
    devices = set()
    for layer in cache.layers.values():
        for tensor in (layer.k, layer.v):
            if tensor is None:
                continue
            tensor_count += 1
            byte_count += tensor.numel() * tensor.element_size()
            devices.add(str(tensor.device))
    return tensor_count, byte_count, sorted(devices)


def print_cache_summary(label: str, cache: Cache | None) -> None:
    tensor_count, byte_count, devices = cache_storage_summary(cache)
    print(
        f"[{label}] tensors={tensor_count} bytes={byte_count} "
        f"mib={byte_count / (1024 * 1024):.2f} devices={devices}"
    )



def materialize_loaded_cache(cache: Cache, label: str) -> None:
    """Allocate tensors for a cache attached after its model was already loaded."""
    if cache is None:
        return
    allocated = 0
    missing_devices = []
    for instance, layer in cache.layers.items():
        if layer.k is not None and layer.v is not None:
            continue
        attn = layer.attention
        device = getattr(attn, "device", None)
        if device is None:
            missing_devices.append((instance, getattr(attn, "key", None)))
            continue
        layer.alloc(device)
        allocated += 1
    print(f"[{label}] materialized_layers={allocated} missing_devices={missing_devices[:8]}")
    print_cache_summary(label, cache)


def allocate_dummy_cuda(devices: str, mib: float) -> list[torch.Tensor]:
    if mib <= 0:
        return []
    byte_count = int(mib * 1024 * 1024)
    allocs = []
    for raw_device in devices.split(","):
        device = raw_device.strip()
        if not device:
            continue
        tensor = torch.empty(byte_count, dtype=torch.uint8, device=torch.device(device))
        allocs.append(tensor)
        print(f"[dummy alloc] device={device} bytes={byte_count} data_ptr={tensor.data_ptr()}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return allocs


def tensor_trace_stats(tensor: torch.Tensor) -> str:
    with torch.inference_mode():
        flat = tensor.detach().float().reshape(-1)
        if tensor.is_cuda:
            torch.cuda.synchronize(tensor.device)
        finite = torch.isfinite(flat)
        finite_count = int(finite.sum().item())
        if finite_count:
            finite_flat = flat[finite]
            sum_v = float(finite_flat.sum().item())
            mean_v = float(finite_flat.mean().item())
            max_abs = float(finite_flat.abs().max().item())
            sample = finite_flat[:4].detach().cpu().tolist()
        else:
            sum_v = float("nan")
            mean_v = float("nan")
            max_abs = float("nan")
            sample = []
        data_ptr = tensor.data_ptr() if tensor.is_cuda else 0
        return (
            f"shape={tuple(tensor.shape)} dtype={tensor.dtype} dev={tensor.device} ptr={data_ptr} "
            f"finite={finite_count}/{flat.numel()} sum={sum_v:.8e} mean={mean_v:.8e} "
            f"maxabs={max_abs:.8e} sample={sample}"
        )


def install_forward_ls_trace(model: Model, label: str) -> None:
    orig_forward_ls = model.forward_ls
    call_state = {"call": 0}

    def traced_forward_ls(self, x: torch.Tensor, params: dict, fwd_modules: list | None = None):
        if fwd_modules is None:
            fwd_modules = self.fwd_modules
        call_state["call"] += 1
        call_id = call_state["call"]
        cache_seqlens = params.get("cache_seqlens")
        cache_pos = None
        if cache_seqlens is not None:
            cache_pos = [int(v) for v in cache_seqlens.detach().cpu().flatten().tolist()]
        print(
            f"[trace {label}] call={call_id} begin cache_pos={cache_pos} "
            f"input {tensor_trace_stats(x)}",
            flush=True,
        )
        for module, instance, idx in fwd_modules:
            params["layer_instance"] = instance
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                x = x[..., -num:, :].contiguous()
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
            module_name = type(module).__name__
            print(
                f"[trace {label}] call={call_id} idx={idx} inst={instance} module={module_name} "
                f"{tensor_trace_stats(x)}",
                flush=True,
            )
        return x

    model.forward_ls = types.MethodType(traced_forward_ls, model)
    model._mtp_probe_orig_forward_ls = orig_forward_ls


def _is_cuda_device_arg(device) -> bool:
    if device is None:
        return False
    dev = torch.device(device)
    return dev.type == "cuda"


@contextlib.contextmanager
def zero_cuda_empty_context(enabled: bool, filters: str = ""):
    if not enabled:
        yield
        return
    orig_empty = torch.empty
    orig_empty_like = torch.empty_like
    counts = {"empty": 0, "empty_like": 0, "skipped_filter": 0}
    filter_parts = [part.strip() for part in filters.split(",") if part.strip()]
    zero_sites = {}

    def passes_filter() -> bool:
        if not filter_parts:
            return True
        for frame in inspect.stack()[2:]:
            filename = frame.filename
            function = frame.function
            frame_key = f"{filename}:{function}"
            if any(part in filename or part == function or part in frame_key for part in filter_parts):
                return True
        counts["skipped_filter"] += 1
        return False

    def record_zero_site(kind: str) -> None:
        stack = inspect.stack()
        site = "unknown"
        for frame in stack[2:]:
            if frame.filename != __file__:
                site = f"{frame.filename}:{frame.lineno}:{frame.function}:{kind}"
                break
        zero_sites[site] = zero_sites.get(site, 0) + 1

    def patched_empty(*args, **kwargs):
        device = kwargs.get("device")
        if device is None:
            return orig_empty(*args, **kwargs)
        if _is_cuda_device_arg(device) and passes_filter():
            counts["empty"] += 1
            record_zero_site("empty")
            return torch.zeros(*args, **kwargs)
        return orig_empty(*args, **kwargs)

    def patched_empty_like(input_tensor, *args, **kwargs):
        device = kwargs.get("device", input_tensor.device)
        if _is_cuda_device_arg(device) and passes_filter():
            counts["empty_like"] += 1
            record_zero_site("empty_like")
            return torch.zeros_like(input_tensor, *args, **kwargs)
        return orig_empty_like(input_tensor, *args, **kwargs)

    torch.empty = patched_empty
    torch.empty_like = patched_empty_like
    try:
        print(f"[zero empty] enabled for CUDA torch.empty/empty_like filters={filter_parts}")
        yield
    finally:
        torch.empty = orig_empty
        torch.empty_like = orig_empty_like
        print(f"[zero empty] disabled counts={counts}")
        for site, count in sorted(zero_sites.items(), key=lambda item: item[1], reverse=True)[:40]:
            print(f"[zero empty site] count={count} site={site}")


def target_params(cache: Cache, cache_seqlen: int, blocks: torch.Tensor) -> dict:
    params = {
        "attn_mode": "flash_attn",
        "block_table": blocks,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_seqlen], dtype=torch.int32),
    }
    apply_minimax_m3_env_params(params)
    return params


def greedy_token(logits: torch.Tensor) -> int:
    return int(torch.argmax(logits[:, -1, :], dim=-1).item())


def run_prefix_to_token0(
    model: Model,
    draft_model: Model | None,
    cache: Cache,
    input_ids: torch.Tensor,
    blocks: torch.Tensor,
    target_hidden_capture: str = "clone",
    target_hidden_buffer: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor]:
    prompt_len = input_ids.shape[1]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    reset_glm_runtime_state(model)
    if draft_model is not None:
        reset_glm_runtime_state(draft_model)
    zero_cache(cache)

    if prompt_len > 1:
        params = target_params(cache, 0, blocks)
        model.prefill(input_ids[:, :-1], params=params)

    params = target_params(cache, prompt_len - 1, blocks)
    if draft_model is not None:
        params.update(draft_model.draft_verifier_params)
    logits = model.forward(input_ids[:, -1:], params=params)
    token0 = greedy_token(logits)
    if target_hidden_capture == "clone":
        target_hidden = params["export_states"][-1].clone() \
            if "export_states" in params else torch.empty(0)
    elif "export_states" in params:
        exported = params["export_states"][-1]
        if target_hidden_capture == "cpu":
            target_hidden = exported.detach().cpu().clone()
        elif target_hidden_capture == "none":
            target_hidden = torch.empty(0, dtype=exported.dtype, device=exported.device)
        elif target_hidden_capture in ("prealloc_out", "prealloc_draft"):
            assert target_hidden_buffer is not None, "preallocated target_hidden buffer is required"
            target_hidden_buffer.copy_(exported)
            target_hidden = target_hidden_buffer
        else:
            raise ValueError(f"unknown target_hidden_capture={target_hidden_capture!r}")
    else:
        target_hidden = torch.empty(0)
    return token0, target_hidden


def run_target_next(
    model: Model,
    draft_model: Model | None,
    cache: Cache,
    token0: int,
    prompt_len: int,
    blocks: torch.Tensor,
) -> tuple[int, torch.Tensor]:
    params = target_params(cache, prompt_len, blocks)
    if draft_model is not None:
        params.update(draft_model.draft_verifier_params)
    logits = model.forward(
        torch.tensor([[token0]], dtype=torch.long),
        params=params,
    )
    return greedy_token(logits), logits.detach().float().cpu()


def run_mtp_draft(
    model: Model,
    draft_model: Model,
    draft_cache: Cache,
    token0: int,
    target_hidden: torch.Tensor,
    prompt_len: int,
    blocks: torch.Tensor,
    sample: bool,
    sample_stage: str,
    clean_sample_params: bool,
    sample_reconstruct: bool,
    drop_tensor_cache_after_sample: bool,
) -> tuple[int | None, str]:
    params = {
        "target_hidden": target_hidden,
        "attn_mode": "flash_attn",
        "block_table": blocks,
        "cache": draft_cache,
        "cache_seqlens": torch.tensor([prompt_len], dtype=torch.int32),
    }
    state = draft_model.forward(
        torch.tensor([[token0]], dtype=torch.long),
        params=params,
    )
    if not sample:
        return None, "draft_forward"
    lm_head = model.modules[model.logit_layer_idx]
    if clean_sample_params or sample_reconstruct:
        sample_params = {}
        if sample_reconstruct:
            sample_params["reconstruct"] = True
        logits = lm_head.prepare_for_device(state, sample_params)
        if sample_stage == "prepare":
            return None, "lm_head_prepare"
        logits = lm_head.forward(logits, sample_params)
        if sample_stage == "forward":
            return None, "lm_head_forward"
        if sample_stage == "cpu_argmax":
            new_id = int(torch.argmax(logits.detach().float().cpu(), dim=-1)[0, 0].item())
            return new_id, "cpu_argmax"
        new_id = int(torch.argmax(logits, dim=-1)[0, 0].item())
        return new_id, "argmax"
    else:
        state = lm_head.prepare_for_device(state, params)
        if sample_stage == "prepare":
            return None, "lm_head_prepare"
        if sample_stage in ("forward", "argmax", "cpu_argmax"):
            logits = lm_head.forward(state, params)
            if sample_stage == "forward":
                return None, "lm_head_forward"
            if sample_stage == "cpu_argmax":
                new_id = int(torch.argmax(logits.detach().float().cpu(), dim=-1)[0, 0].item())
                return new_id, "cpu_argmax"
            return int(torch.argmax(logits, dim=-1)[0, 0].item()), "argmax"
        new_ids = draft_model.sample_from_state(state, params)
        new_id = int(new_ids[0, 0].item())
    if drop_tensor_cache_after_sample:
        torch.cuda.synchronize()
        g_tensor_cache.drop_all()
    return new_id, "sample_from_state"


def copy_cache_page(cache: Cache, from_page: int, to_page: int, num_tokens: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cache.copy_page(cache, from_page, to_page, num_tokens)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def tensor_fingerprint(t: torch.Tensor) -> tuple:
    if t.numel() == 0:
        return (tuple(t.shape), str(t.dtype), str(t.device), t.data_ptr(), 0.0, 0.0)
    x = t.detach()
    sample = x.reshape(-1)
    if sample.numel() > 4096:
        stride = max(1, sample.numel() // 4096)
        sample = sample[::stride][:4096]
    sample_f = sample.float()
    return (
        tuple(x.shape),
        str(x.dtype),
        str(x.device),
        x.data_ptr(),
        float(sample_f.sum().item()),
        float(sample_f.abs().sum().item()),
    )


def value_fingerprint(value) -> tuple:
    if torch.is_tensor(value):
        return ("tensor", tensor_fingerprint(value))
    if isinstance(value, dict):
        return ("dict", id(value), len(value), sorted(map(str, value.keys()))[:8])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, id(value), len(value))
    return (type(value).__name__, id(value), repr(value)[:120])


def target_state_fingerprint(model: Model, cache: Cache, touched_pages: Iterable[int]) -> dict:
    fp = {}
    for key, layer in sorted(cache.layers.items(), key=lambda item: str(item[0])):
        for page in touched_pages:
            if layer.k is not None:
                fp[("cache_k", key, page)] = tensor_fingerprint(layer.k[page])
            if layer.v is not None:
                fp[("cache_v", key, page)] = tensor_fingerprint(layer.v[page])

    for mod_idx, module in enumerate(model):
        for name in MODULE_ATTRS:
            if hasattr(module, name):
                fp[("module", mod_idx, getattr(module, "key", ""), name)] = \
                    value_fingerprint(getattr(module, name))

    for name, value in vars(model).items():
        if (
            name.startswith("_ls_graph_")
            or name.startswith("_prefill_graph_seg_")
            or name in ("_segment_graph_active", "_prefill_graph_active")
        ):
            fp[("model", name)] = value_fingerprint(value)

    fp[("torch", "current_device")] = torch.cuda.current_device() if torch.cuda.is_available() else -1
    return fp


def print_state_diff(before: dict, after: dict, limit: int) -> int:
    keys = sorted(set(before) | set(after), key=str)
    diffs = [key for key in keys if before.get(key) != after.get(key)]
    print(f"[state] changed_entries={len(diffs)}")
    for key in diffs[:limit]:
        print(f"[state] {key}:")
        print(f"        before={before.get(key)}")
        print(f"        after ={after.get(key)}")
    if len(diffs) > limit:
        print(f"[state] ... {len(diffs) - limit} more")
    return len(diffs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--draft_device", default="cuda:0")
    ap.add_argument(
        "--setup_stage",
        choices=("none", "construct", "load", "attach"),
        default="attach",
        help="How far to initialize MTP setup before target-only/direct probes.",
    )
    ap.add_argument("--mode", choices=("both", "direct", "draft"), default="both")
    ap.add_argument("--no_sample", action="store_true")
    ap.add_argument(
        "--sample_stage",
        choices=("full", "prepare", "forward", "argmax", "cpu_argmax"),
        default="full",
        help=(
            "How far to run borrowed target lm_head sampling after the MTP block. "
            "full uses draft_model.sample_from_state; argmax computes logits directly."
        ),
    )
    ap.add_argument("--clean_sample_params", action="store_true")
    ap.add_argument("--sample_reconstruct", action="store_true")
    ap.add_argument("--drop_tensor_cache_after_sample", action="store_true")
    ap.add_argument("--reset_target_after_sample", action="store_true")
    ap.add_argument("--skip_mtp_action", action="store_true")
    ap.add_argument(
        "--target_hidden_capture",
        choices=("clone", "cpu", "none", "prealloc_out", "prealloc_draft"),
        default="clone",
        help="How run_prefix_to_token0 retains the verifier-exported target hidden state.",
    )
    ap.add_argument("--diff_limit", type=int, default=40)
    ap.add_argument(
        "--prefix_repeats",
        type=int,
        default=0,
        help="Repeat target-only prefix->token0->token1 after reset, then exit.",
    )
    ap.add_argument(
        "--single_prefix_branch",
        action="store_true",
        help=(
            "Run prefix once, snapshot its cache page, then restore the same page "
            "before comparing branch token1 without replaying the prefix."
        ),
    )
    ap.add_argument(
        "--target_blind_to_draft",
        action="store_true",
        help="Construct/load MTP but run target helpers as if no draft model exists.",
    )
    ap.add_argument(
        "--skip_unused_draft_cache",
        action="store_true",
        help="Do not allocate draft cache unless the attached MTP action path needs it.",
    )
    ap.add_argument(
        "--defer_draft_cache_alloc",
        action="store_true",
        help="Allocate draft cache after target/draft model load instead of before target load.",
    )
    ap.add_argument(
        "--defer_draft_cache_after_prefix",
        action="store_true",
        help="With --single_prefix_branch, allocate draft cache after target token0 and before token1.",
    )
    ap.add_argument(
        "--materialize_late_draft_cache",
        action="store_true",
        help="Manually allocate tensors for draft caches created after draft_model.load().",
    )
    ap.add_argument(
        "--materialize_late_draft_cache_after_direct",
        action="store_true",
        help="With --single_prefix_branch, postpone late draft-cache tensor allocation until after the direct token1 branch.",
    )
    ap.add_argument(
        "--empty_cache_after_draft_load",
        action="store_true",
        help="Call torch.cuda.empty_cache() immediately after draft_model.load().",
    )
    ap.add_argument(
        "--sync_after_draft_load",
        action="store_true",
        help="Call torch.cuda.synchronize() immediately after draft_model.load().",
    )
    ap.add_argument(
        "--sync_after_draft_cache",
        action="store_true",
        help="Call torch.cuda.synchronize() immediately after draft-cache construction.",
    )
    ap.add_argument(
        "--empty_cache_after_draft_cache",
        action="store_true",
        help="Call torch.cuda.empty_cache() immediately after draft-cache construction.",
    )
    ap.add_argument(
        "--dummy_cuda_alloc_mib",
        type=float,
        default=0.0,
        help="Allocate and retain this many MiB of dummy uint8 CUDA memory before target prefix.",
    )
    ap.add_argument(
        "--dummy_cuda_alloc_devices",
        default="cuda:0",
        help="Comma-separated devices for --dummy_cuda_alloc_mib.",
    )
    ap.add_argument(
        "--trace_prefix_modules",
        action="store_true",
        help="Trace forward_ls module output stats during target prefix/token forwards.",
    )
    ap.add_argument(
        "--zero_cuda_empty_prefix",
        action="store_true",
        help="After model/draft setup, monkeypatch CUDA torch.empty/empty_like to zeros during target prefix/decode.",
    )
    ap.add_argument(
        "--zero_cuda_empty_filter",
        default="",
        help="Comma-separated filename substrings; only zero CUDA empty calls whose stack includes one.",
    )
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    print("=" * 74)
    print("GLM-5.2 MTP target-state mutation probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"reserve    : {reserve_per_device}")
    print(f"placement  : {args.placement_yaml}")
    print(f"tensor_p   : {args.tensor_p}")
    print(f"draft dev  : {args.draft_device}")
    print(f"setup stg  : {args.setup_stage}")
    print(f"mode       : {args.mode}")
    print(f"sample mtp : {not args.no_sample}")
    print(f"sample stg : {args.sample_stage}")
    print(f"clean samp : {args.clean_sample_params}")
    print(f"reconstruct: {args.sample_reconstruct}")
    print(f"drop gtc   : {args.drop_tensor_cache_after_sample}")
    print(f"reset post : {args.reset_target_after_sample}")
    print(f"skip mtp action: {args.skip_mtp_action}")
    print(f"hidden cap : {args.target_hidden_capture}")
    print(f"single br  : {args.single_prefix_branch}")
    print(f"target blind: {args.target_blind_to_draft}")
    print(f"skip dcache: {args.skip_unused_draft_cache}")
    print(f"defer dcache: {args.defer_draft_cache_alloc}")
    print(f"prefix dcache: {args.defer_draft_cache_after_prefix}")
    print(f"mat late dc: {args.materialize_late_draft_cache}")
    print(f"mat after direct: {args.materialize_late_draft_cache_after_direct}")
    print(f"empty load : {args.empty_cache_after_draft_load}")
    print(f"empty cache: {args.empty_cache_after_draft_cache}")
    print(f"sync load  : {args.sync_after_draft_load}")
    print(f"sync cache : {args.sync_after_draft_cache}")
    print(f"dummy MiB  : {args.dummy_cuda_alloc_mib}")
    print(f"dummy devs : {args.dummy_cuda_alloc_devices}")
    print(f"trace mods : {args.trace_prefix_modules}")
    print(f"zero empty : {args.zero_cuda_empty_prefix}")
    print(f"zero filter: {args.zero_cuda_empty_filter}")
    print(f"visible    : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"             cuda:{i} = {torch.cuda.get_device_name(i)}")

    config = Config.from_directory(args.model_dir)
    if args.setup_stage != "none" and "mtp" not in config.model_classes:
        raise RuntimeError("This config does not expose an MTP component")

    model = Model.from_config(config)
    draft_model = Model.from_config(config, component="mtp") \
        if args.setup_stage != "none" else None
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    cache_tokens = max(cache_size_for(input_ids.shape[1], 4), args.max_chunk)
    cache_tokens = ((cache_tokens + PAGE - 1) // PAGE) * PAGE
    blocks = block_table(cache_tokens)
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")

    target_cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=1,
        max_batch_size=1,
    )
    need_draft_cache = (
        draft_model is not None and
        (not args.skip_unused_draft_cache or args.setup_stage == "attach")
    )
    draft_cache = None
    if need_draft_cache and not args.defer_draft_cache_alloc:
        draft_cache = Cache(
            draft_model,
            max_num_tokens=cache_tokens,
            layer_type=CacheLayer_fp16,
            max_batch_size=1,
        )
        print_cache_summary("draft cache before load", draft_cache)
        if args.empty_cache_after_draft_cache:
            torch.cuda.empty_cache()
            print("[draft cache] torch.cuda.empty_cache() after pre-load allocation")
        if args.sync_after_draft_cache:
            torch.cuda.synchronize()
            print("[draft cache] torch.cuda.synchronize() after pre-load allocation")

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=reserve_per_device,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"\n[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")
    print_cache_summary("target cache after load", target_cache)

    if draft_model is not None and args.setup_stage in ("load", "attach"):
        t0 = time.perf_counter()
        draft_model.load(device=torch.device(args.draft_device), progressbar=True)
        print(f"\n[draft load] {time.perf_counter() - t0:.1f}s; devices={draft_model.active_devices}")
        if args.empty_cache_after_draft_load:
            torch.cuda.empty_cache()
            print("[draft load] torch.cuda.empty_cache() after draft_model.load()")
        if args.sync_after_draft_load:
            torch.cuda.synchronize()
            print("[draft load] torch.cuda.synchronize() after draft_model.load()")
    if draft_model is not None and args.setup_stage == "attach":
        draft_model.attach_to(model)
        print("[draft attach] attached")

    target_hidden_buffer = None
    if args.target_hidden_capture in ("prealloc_out", "prealloc_draft"):
        if args.target_hidden_capture == "prealloc_out":
            target_hidden_device = torch.device(model.output_device)
        else:
            target_hidden_device = torch.device(args.draft_device)
        target_hidden_buffer = torch.empty(
            (1, 1, model.config.hidden_size),
            dtype=torch.half,
            device=target_hidden_device,
        )
        print(
            f"[target hidden] preallocated capture buffer "
            f"shape={tuple(target_hidden_buffer.shape)} device={target_hidden_buffer.device}"
        )
    if need_draft_cache and draft_cache is None and not args.defer_draft_cache_after_prefix:
        draft_cache = Cache(
            draft_model,
            max_num_tokens=cache_tokens,
            layer_type=CacheLayer_fp16,
            max_batch_size=1,
        )
        print("[draft cache] allocated after model load")
        print_cache_summary("draft cache after model load", draft_cache)
        if args.materialize_late_draft_cache and not args.materialize_late_draft_cache_after_direct:
            materialize_loaded_cache(draft_cache, "draft cache after model-load materialize")
        if args.empty_cache_after_draft_cache:
            torch.cuda.empty_cache()
            print("[draft cache] torch.cuda.empty_cache() after model-load allocation")
        if args.sync_after_draft_cache:
            torch.cuda.synchronize()
            print("[draft cache] torch.cuda.synchronize() after model-load allocation")

    dummy_allocs = allocate_dummy_cuda(args.dummy_cuda_alloc_devices, args.dummy_cuda_alloc_mib)
    if args.trace_prefix_modules:
        install_forward_ls_trace(model, "target")
        print("[trace target] installed forward_ls tracer")

    target_draft_model = None if args.target_blind_to_draft else draft_model

    prompt_len = input_ids.shape[1]
    if args.zero_cuda_empty_prefix:
        zero_empty_cm = zero_cuda_empty_context(True, args.zero_cuda_empty_filter)
        zero_empty_cm.__enter__()
        atexit.register(lambda: zero_empty_cm.__exit__(None, None, None))

    if args.prefix_repeats:
        print("\n--- target replay repeat check ---")
        pairs = []
        for i in range(args.prefix_repeats):
            token0, _ = run_prefix_to_token0(
                model,
                target_draft_model,
                target_cache,
                input_ids,
                blocks,
                target_hidden_capture=args.target_hidden_capture,
                target_hidden_buffer=target_hidden_buffer,
            )
            token1, _ = run_target_next(
                model,
                target_draft_model,
                target_cache,
                token0,
                prompt_len,
                blocks,
            )
            pairs.append((token0, token1))
            print(f"[repeat {i}] token0={token0} token1={token1}")
        print(f"[repeat] unique_pairs={sorted(set(pairs))}")
        if len(set(pairs)) != 1:
            raise SystemExit(4)
        return

    if args.single_prefix_branch:
        if cache_tokens < PAGE * 2:
            raise RuntimeError("--single_prefix_branch needs at least two cache pages")
        print("\n--- single-prefix copied-cache branch check ---")
        print("[branch] base prefix page0, scratch snapshot page1, restore page0 before branch B")
        token0, hidden = run_prefix_to_token0(
            model,
            target_draft_model,
            target_cache,
            input_ids,
            blocks,
            target_hidden_capture=args.target_hidden_capture,
            target_hidden_buffer=target_hidden_buffer,
        )
        if need_draft_cache and draft_cache is None and args.defer_draft_cache_after_prefix:
            draft_cache = Cache(
                draft_model,
                max_num_tokens=cache_tokens,
                layer_type=CacheLayer_fp16,
                max_batch_size=1,
            )
            print("[draft cache] allocated after target token0")
            print_cache_summary("draft cache after target token0", draft_cache)
            if args.materialize_late_draft_cache and not args.materialize_late_draft_cache_after_direct:
                materialize_loaded_cache(draft_cache, "draft cache after target-token0 materialize")
            if args.empty_cache_after_draft_cache:
                torch.cuda.empty_cache()
                print("[draft cache] torch.cuda.empty_cache() after post-prefix allocation")
            if args.sync_after_draft_cache:
                torch.cuda.synchronize()
                print("[draft cache] torch.cuda.synchronize() after post-prefix allocation")
        copy_cache_page(target_cache, 0, 1, prompt_len)
        print(f"[branch] base token0={token0}; copied {prompt_len} cache rows page0->scratch page1")

        reset_glm_runtime_state(model)
        if target_draft_model is not None:
            reset_glm_runtime_state(target_draft_model)
        token1_direct, logits_direct = run_target_next(
            model,
            target_draft_model,
            target_cache,
            token0,
            prompt_len,
            blocks,
        )
        print(f"[branch direct] token0={token0} token1={token1_direct}")
        if args.materialize_late_draft_cache and args.materialize_late_draft_cache_after_direct:
            materialize_loaded_cache(draft_cache, "draft cache after direct-token1 materialize")

        copy_cache_page(target_cache, 1, 0, prompt_len)
        reset_glm_runtime_state(model)
        if target_draft_model is not None:
            reset_glm_runtime_state(target_draft_model)
        draft_id = None
        draft_stage = "no_mtp_action"
        changed = 0
        if (
            not args.skip_mtp_action and
            not args.target_blind_to_draft and
            draft_model is not None and
            draft_cache is not None and
            args.setup_stage == "attach"
        ):
            zero_cache(draft_cache)
            before = target_state_fingerprint(model, target_cache, touched_pages=(0,))
            draft_id, draft_stage = run_mtp_draft(
                model,
                draft_model,
                draft_cache,
                token0,
                hidden,
                prompt_len,
                blocks,
                sample=not args.no_sample,
                sample_stage=args.sample_stage,
                clean_sample_params=args.clean_sample_params,
                sample_reconstruct=args.sample_reconstruct,
                drop_tensor_cache_after_sample=args.drop_tensor_cache_after_sample,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            after = target_state_fingerprint(model, target_cache, touched_pages=(0,))
            changed = print_state_diff(before, after, args.diff_limit)
            if args.reset_target_after_sample:
                reset_glm_runtime_state(model)
        else:
            print("[branch mtp] no MTP action; copied-cache target-only control")
        token1_branch, logits_branch = run_target_next(
            model,
            target_draft_model,
            target_cache,
            token0,
            prompt_len,
            blocks,
        )
        max_logit_diff = float((logits_direct - logits_branch).abs().max().item())
        print(
            f"[branch mtp] token0={token0} mtp_draft={draft_id} "
            f"sample_stage={draft_stage} token1_after_branch={token1_branch}"
        )
        print(f"[compare] token1_match={token1_direct == token1_branch}")
        print(f"[compare] max_logit_diff={max_logit_diff:.6g}")
        if token1_direct != token1_branch:
            raise SystemExit(2)
        if changed:
            raise SystemExit(3)
        _ = dummy_allocs
        return

    if args.mode == "direct":
        print("\n--- direct: target token1 without MTP draft ---")
        token0, _ = run_prefix_to_token0(
            model,
            target_draft_model,
            target_cache,
            input_ids,
            blocks,
            target_hidden_capture=args.target_hidden_capture,
            target_hidden_buffer=target_hidden_buffer,
        )
        token1, _ = run_target_next(
            model,
            target_draft_model,
            target_cache,
            token0,
            prompt_len,
            blocks,
        )
        print(f"[direct] token0={token0} token1={token1}")
        return

    if args.mode == "draft":
        if draft_model is None or draft_cache is None or args.setup_stage != "attach":
            raise RuntimeError("--mode draft requires --setup_stage attach")
        print("\n--- draft: MTP draft between target token0 and token1 ---")
        token0, hidden = run_prefix_to_token0(
            model,
            target_draft_model,
            target_cache,
            input_ids,
            blocks,
            target_hidden_capture=args.target_hidden_capture,
            target_hidden_buffer=target_hidden_buffer,
        )
        zero_cache(draft_cache)
        before = target_state_fingerprint(model, target_cache, touched_pages=(0,))
        draft_token = run_mtp_draft(
            model,
            draft_model,
            draft_cache,
            token0,
            hidden,
            prompt_len,
            blocks,
            sample=not args.no_sample,
            sample_stage=args.sample_stage,
            clean_sample_params=args.clean_sample_params,
            sample_reconstruct=args.sample_reconstruct,
            drop_tensor_cache_after_sample=args.drop_tensor_cache_after_sample,
        )
        torch.cuda.synchronize()
        after = target_state_fingerprint(model, target_cache, touched_pages=(0,))
        changed = print_state_diff(before, after, args.diff_limit)
        if args.reset_target_after_sample:
            reset_glm_runtime_state(model)
        token1, _ = run_target_next(
            model,
            target_draft_model,
            target_cache,
            token0,
            prompt_len,
            blocks,
        )
        draft_id, draft_stage = draft_token
        print(
            f"[draft] token0={token0} mtp_draft={draft_id} "
            f"sample_stage={draft_stage} token1_after_draft={token1}"
        )
        if changed:
            raise SystemExit(3)
        return

    print("\n--- branch A: target token1 directly ---")
    token0_a, _ = run_prefix_to_token0(
        model,
        target_draft_model,
        target_cache,
        input_ids,
        blocks,
        target_hidden_capture=args.target_hidden_capture,
        target_hidden_buffer=target_hidden_buffer,
    )
    token1_a, logits_a = run_target_next(
        model,
        target_draft_model,
        target_cache,
        token0_a,
        prompt_len,
        blocks,
    )
    print(f"direct token0={token0_a} token1={token1_a}")

    print("\n--- branch B: MTP draft between target token0 and token1 ---")
    if draft_model is None or draft_cache is None or args.setup_stage != "attach":
        raise RuntimeError("--mode both requires --setup_stage attach")
    token0_b, hidden_b = run_prefix_to_token0(
        model,
        target_draft_model,
        target_cache,
        input_ids,
        blocks,
        target_hidden_capture=args.target_hidden_capture,
        target_hidden_buffer=target_hidden_buffer,
    )
    zero_cache(draft_cache)
    before = target_state_fingerprint(model, target_cache, touched_pages=(0,))
    draft_token = run_mtp_draft(
        model,
        draft_model,
        draft_cache,
        token0_b,
        hidden_b,
        prompt_len,
        blocks,
        sample=not args.no_sample,
        sample_stage=args.sample_stage,
        clean_sample_params=args.clean_sample_params,
        sample_reconstruct=args.sample_reconstruct,
        drop_tensor_cache_after_sample=args.drop_tensor_cache_after_sample,
    )
    torch.cuda.synchronize()
    after = target_state_fingerprint(model, target_cache, touched_pages=(0,))
    changed = print_state_diff(before, after, args.diff_limit)
    if args.reset_target_after_sample:
        reset_glm_runtime_state(model)
    token1_b, logits_b = run_target_next(
        model,
        target_draft_model,
        target_cache,
        token0_b,
        prompt_len,
        blocks,
    )
    max_logit_diff = float((logits_a - logits_b).abs().max().item())
    draft_id, draft_stage = draft_token
    print(
        f"draft token0={token0_b} mtp_draft={draft_id} "
        f"sample_stage={draft_stage} token1_after_draft={token1_b}"
    )
    print(f"[compare] token0_match={token0_a == token0_b}")
    print(f"[compare] token1_match={token1_a == token1_b}")
    print(f"[compare] max_logit_diff={max_logit_diff:.6g}")

    if token0_a != token0_b:
        raise SystemExit("prefix branches did not produce the same token0")
    if token1_a != token1_b:
        raise SystemExit(2)
    if changed:
        raise SystemExit(3)
    _ = dummy_allocs


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
