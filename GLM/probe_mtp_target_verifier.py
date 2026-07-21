#!/usr/bin/env python
"""
GLM-5.2 target-only verifier-window probe.

This isolates the speculative verifier question without loading or running the
MTP draft head:

  sequential: prefill prompt[:-1], forward prompt[-1], forward accepted_token
  verifier  : prefill prompt[:-1], forward [prompt[-1], accepted_token]

The two verifier logits must match the two sequential single-token forwards.
The sequential-verifier mode is the first safe milestone: it verifies a depth-1
draft with decode-style seqlen == 1 target calls only, using normal greedy
target decode as the oracle.
The probe also simulates rejecting the verifier's second token and checks that
MLA.rewind_speculative() restores GLM DSA side-cache lengths and clears cached
top-k/gather state.
"""
from __future__ import annotations

import argparse
import os
import time
from contextlib import contextmanager

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = (
    "Write a concise technical note about why speculative decoding must verify "
    "every drafted token against the target model before accepting it."
)
DEFAULT_TRACE_LAYERS = "0,27,58,59,68,76,77"


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def build_input_ids(model: Model, tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    text = model.default_chat_prompt(prompt, None)
    return tokenizer.encode(text, encode_special_tokens=True).contiguous()


def make_block_table(cache_tokens: int) -> torch.Tensor:
    pages = cache_tokens // PAGE
    return torch.arange(pages, dtype=torch.int32).view(1, pages)


@contextmanager
def temporary_env(overrides: dict[str, str]):
    old = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_params(
    cache: Cache,
    block_table: torch.Tensor,
    cache_pos: int,
    seq_len: int = 1,
    explicit_position_ids: bool = False,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    target_verify: bool = False,
    target_verify_num_tokens: int | None = None,
) -> dict:
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
    }
    if explicit_position_ids:
        params["position_ids"] = torch.arange(
            cache_pos, cache_pos + seq_len, dtype=torch.int32
        ).view(1, seq_len)
    if trace_layers:
        params["export_state_layers"] = set(trace_layers)
    if trace_block_layers:
        params["export_block_trace_layers"] = set(trace_block_layers)
    if target_verify:
        verify_tokens = seq_len if target_verify_num_tokens is None else target_verify_num_tokens
        verify_offsets = torch.arange(verify_tokens, dtype=torch.int32)
        verify_locs = torch.tensor([cache_pos], dtype=torch.int32).view(1, 1) + verify_offsets.view(1, -1)
        params["glm_forward_mode"] = "target_verify"
        params["glm_verify_num_tokens"] = verify_tokens
        params["glm_verify_cache_locs"] = verify_locs
        params["glm_verify_positions"] = verify_locs
        params["glm_verify_allow_mask"] = None
        params["glm_capture_hidden"] = True
        params["glm_target_verify"] = True
        params["glm_target_verify_num_tokens"] = verify_tokens
    apply_minimax_m3_env_params(params)
    return params


def greedy_id(logits: torch.Tensor, pos: int) -> int:
    return int(torch.argmax(logits[0, pos, :]).item())


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def topk(logits: torch.Tensor, pos: int, k: int = 5) -> list[int]:
    return torch.topk(logits[0, pos, :].float(), k=k, dim=-1).indices.cpu().tolist()


def mla_state(mlas: list[MLA]) -> list[dict]:
    out = []
    for m in mlas:
        out.append({
            "layer": m.layer_idx,
            "idx_len": int(getattr(m, "_glm_idx_kcache_len", 0)),
            "idx_cached": getattr(m, "_glm_idx_cached_topk", None) is not None,
            "gather_cached": getattr(m, "_glm_gather_cached_latent", None) is not None,
        })
    return out


def snapshot_mla_side_state(mlas: list[MLA]) -> list[dict]:
    out = []
    for m in mlas:
        idx_cache = getattr(m, "_glm_idx_kcache", None)
        idx_len = int(getattr(m, "_glm_idx_kcache_len", 0))
        b12x_cache = getattr(m, "_b12x_cache", None)
        gather_latent = getattr(m, "_glm_gather_cached_latent", None)
        out.append({
            "module": m,
            "idx_len": idx_len,
            "idx_data": idx_cache[:idx_len].clone() if idx_cache is not None and idx_len > 0 else None,
            "idx_topk": getattr(m, "_glm_idx_cached_topk", None),
            "idx_topk_pos": int(getattr(m, "_glm_idx_cached_topk_pos", -1)),
            "gather_topk": getattr(m, "_glm_gather_cached_topk", None),
            "gather_topk_pos": int(getattr(m, "_glm_gather_cached_topk_pos", -1)),
            "gather_latent": gather_latent.clone() if gather_latent is not None else None,
            "gather_l": int(getattr(m, "_glm_gather_cached_L", -1)),
            "b12x_data": b12x_cache.clone() if b12x_cache is not None else None,
        })
    return out


@torch.inference_mode()
def restore_mla_side_state(snapshot: list[dict]) -> None:
    for s in snapshot:
        m = s["module"]
        idx_data = s["idx_data"]
        idx_cache = getattr(m, "_glm_idx_kcache", None)
        m._glm_idx_kcache_len = s["idx_len"]
        if idx_data is not None and idx_data.numel() > 0:
            if idx_cache is None or idx_cache.shape[0] < idx_data.shape[0]:
                m._glm_idx_kcache = idx_data.clone()
            else:
                idx_cache[:idx_data.shape[0]].copy_(idx_data)
        m._glm_idx_cached_topk = s["idx_topk"]
        m._glm_idx_cached_topk_pos = s["idx_topk_pos"]
        m._glm_gather_cached_topk = s["gather_topk"]
        m._glm_gather_cached_topk_pos = s["gather_topk_pos"]
        m._glm_gather_cached_latent = (
            s["gather_latent"].clone() if s["gather_latent"] is not None else None
        )
        m._glm_gather_cached_L = s["gather_l"]
        b12x_data = s["b12x_data"]
        b12x_cache = getattr(m, "_b12x_cache", None)
        if b12x_data is not None and b12x_cache is not None:
            b12x_cache[:b12x_data.shape[0]].copy_(b12x_data)
        elif b12x_data is None and b12x_cache is not None:
            b12x_cache.zero_()


def snapshot_cache_tensors(cache: Cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(t, t.clone()) for t in cache.get_all_tensors() if t is not None]


@torch.inference_mode()
def restore_cache_tensors(snapshot: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for target, source in snapshot:
        target.copy_(source)


def parse_layers(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def state_by_layer(params: dict, trace_layers: list[int]) -> dict[int, torch.Tensor]:
    states = params.get("export_states") or []
    return {layer: state.detach() for layer, state in zip(trace_layers, states)}


def block_trace_by_layer(params: dict) -> dict[int, dict[str, torch.Tensor]]:
    out = {}
    for rec in params.get("export_block_traces") or []:
        layer = rec["layer"]
        event = rec["event"]
        out.setdefault(layer, {})[event] = rec["tensor"]
    return out


def summarize_mla_lengths(label: str, before: list[dict], after: list[dict], limit: int = 12) -> None:
    changed = []
    by_layer = {s["layer"]: s for s in before}
    for s in after:
        ref = by_layer.get(s["layer"])
        if ref is None:
            continue
        if (
            s["idx_len"] != ref["idx_len"] or
            s["idx_cached"] != ref["idx_cached"] or
            s["gather_cached"] != ref["gather_cached"]
        ):
            changed.append((ref, s))
    print(f"[mla:{label}] changed_layers={len(changed)}")
    for ref, got in changed[:limit]:
        print(
            f"  layer={got['layer']} idx_len {ref['idx_len']}->{got['idx_len']} "
            f"idx_cached {ref['idx_cached']}->{got['idx_cached']} "
            f"gather_cached {ref['gather_cached']}->{got['gather_cached']}"
        )
    if len(changed) > limit:
        print(f"  ... {len(changed) - limit} more")


def compare_layer_states(
    label: str,
    trace_layers: list[int],
    seq_states: dict[int, torch.Tensor],
    seq_pos: int,
    ver_states: dict[int, torch.Tensor],
    ver_pos: int,
    threshold: float,
) -> None:
    if not trace_layers:
        return
    print(f"\n--- {label}: traced layer hidden-state diffs ---")
    first_bad = None
    for layer in trace_layers:
        a = seq_states.get(layer)
        b = ver_states.get(layer)
        if a is None or b is None:
            print(f"[trace:{label}] layer={layer} missing seq={a is not None} ver={b is not None}")
            continue
        aa = a[:, seq_pos:seq_pos + 1, :].float()
        bb = b[:, ver_pos:ver_pos + 1, :].float()
        diff = (aa - bb).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        seq_norm = float(aa.norm(dim=-1).mean().item())
        ver_norm = float(bb.norm(dim=-1).mean().item())
        if first_bad is None and max_diff > threshold:
            first_bad = layer
        print(
            f"[trace:{label}] layer={layer} max={max_diff:.6g} mean={mean_diff:.6g} "
            f"seq_norm={seq_norm:.6g} ver_norm={ver_norm:.6g} "
            f"shape_seq={tuple(a.shape)} shape_ver={tuple(b.shape)}"
        )
    if first_bad is None:
        print(f"[trace:{label}] first_bad_layer=none threshold={threshold:.6g}")
    else:
        print(f"[trace:{label}] first_bad_layer={first_bad} threshold={threshold:.6g}")


def compare_block_traces(
    label: str,
    trace_block_layers: list[int],
    seq_traces: dict[int, dict[str, torch.Tensor]],
    seq_pos: int,
    ver_traces: dict[int, dict[str, torch.Tensor]],
    ver_pos: int,
    threshold: float,
) -> None:
    if not trace_block_layers:
        return
    print(f"\n--- {label}: traced block-stage diffs ---")
    first_bad = None
    event_order = [
        "layer_input",
        "layer_after_input_transforms",
        "attn_input",
        "attn_norm",
        "attn_out",
        "attn_residual",
        "mlp_input",
        "mlp_norm",
        "mlp_out",
        "mlp_residual",
        "layer_output",
    ]
    for layer in trace_block_layers:
        seq_layer = seq_traces.get(layer, {})
        ver_layer = ver_traces.get(layer, {})
        seen = set(seq_layer) | set(ver_layer)
        ordered = [e for e in event_order if e in seen]
        ordered.extend(sorted(seen - set(ordered)))
        if not ordered:
            print(f"[block:{label}] layer={layer} missing both traces")
            continue
        for event in ordered:
            a = seq_layer.get(event)
            b = ver_layer.get(event)
            if a is None or b is None:
                print(
                    f"[block:{label}] layer={layer} event={event} "
                    f"missing seq={a is not None} ver={b is not None}"
                )
                continue
            aa = a[:, seq_pos:seq_pos + 1, :].float()
            bb = b[:, ver_pos:ver_pos + 1, :].float()
            diff = (aa - bb).abs()
            max_diff = float(diff.max().item())
            mean_diff = float(diff.mean().item())
            seq_norm = float(aa.norm(dim=-1).mean().item())
            ver_norm = float(bb.norm(dim=-1).mean().item())
            if first_bad is None and max_diff > threshold:
                first_bad = (layer, event)
            print(
                f"[block:{label}] layer={layer} event={event} "
                f"max={max_diff:.6g} mean={mean_diff:.6g} "
                f"seq_norm={seq_norm:.6g} ver_norm={ver_norm:.6g} "
                f"shape_seq={tuple(a.shape)} shape_ver={tuple(b.shape)}"
            )
    if first_bad is None:
        print(f"[block:{label}] first_bad=none threshold={threshold:.6g}")
    else:
        layer, event = first_bad
        print(f"[block:{label}] first_bad=layer{layer}:{event} threshold={threshold:.6g}")


def assert_rewound(before: list[dict], after: list[dict]) -> None:
    bad = []
    by_layer = {s["layer"]: s for s in before}
    for s in after:
        ref = by_layer[s["layer"]]
        if s["idx_len"] != ref["idx_len"] or s["idx_cached"] or s["gather_cached"]:
            bad.append((ref, s))
    if bad:
        print("[rewind] mismatched MLA state:")
        for ref, got in bad[:12]:
            print(f"  layer={got['layer']} before={ref} after={got}")
        raise SystemExit(4)


@torch.inference_mode()
def prefill_prefix(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
    explicit_position_ids: bool = False,
) -> int:
    prefix_len = input_ids.shape[1] - 1
    for start in range(0, prefix_len, max_chunk):
        end = min(start + max_chunk, prefix_len)
        ids = input_ids[:, start:end].contiguous()
        model.prefill(
            ids,
            make_params(
                cache,
                block_table,
                start,
                ids.shape[1],
                explicit_position_ids,
            ),
        )
    return prefix_len


@torch.inference_mode()
def target_forward(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    ids: torch.Tensor,
    cache_pos: int,
    explicit_position_ids: bool = False,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    target_verify: bool = False,
    target_verify_num_tokens: int | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[int, dict[str, torch.Tensor]], dict]:
    params = make_params(
        cache,
        block_table,
        cache_pos,
        ids.shape[1],
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
        target_verify,
        target_verify_num_tokens,
    )
    logits = model.forward(
        ids.contiguous(),
        params,
    )
    return logits, state_by_layer(params, trace_layers or []), block_trace_by_layer(params), params


def run_compare_case(
    label: str,
    model: Model,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    cache_tokens: int,
    max_chunk: int,
    explicit_position_ids: bool = False,
    env_overrides: dict[str, str] | None = None,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    mlas: list[MLA] | None = None,
    trace_diff_threshold: float = 1e-3,
) -> dict:
    env_overrides = env_overrides or {}
    with temporary_env(env_overrides):
        seq_cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
        ver_cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
        for cache in (seq_cache, ver_cache):
            for layer in cache.layers.values():
                layer.alloc(layer.attention.device)

        current = input_ids[:, -1:].contiguous()
        print(f"\n--- {label}: sequential target decode ---")
        seq_pos = prefill_prefix(
            model, seq_cache, block_table, input_ids, max_chunk, explicit_position_ids
        )
        state_before = mla_state(mlas) if mlas else []
        seq_logits0, seq_states0, seq_block0, seq_params0 = target_forward(
            model, seq_cache, block_table, current, seq_pos, explicit_position_ids, trace_layers, trace_block_layers
        )
        if mlas:
            summarize_mla_lengths(f"{label}:seq0", state_before, mla_state(mlas))
        token0 = greedy_id(seq_logits0, 0)
        proposed = torch.tensor([[token0]], dtype=torch.long)
        state_before = mla_state(mlas) if mlas else []
        seq_logits1, seq_states1, seq_block1, seq_params1 = target_forward(
            model, seq_cache, block_table, proposed, seq_pos + 1, explicit_position_ids, trace_layers, trace_block_layers
        )
        if mlas:
            summarize_mla_lengths(f"{label}:seq1", state_before, mla_state(mlas))
        token1 = greedy_id(seq_logits1, 0)
        print(f"[seq:{label}] token0={token0} token1={token1}")
        print(f"[seq:{label}] top0={topk(seq_logits0, 0)} top1={topk(seq_logits1, 0)}")
        print(
            f"[seq:{label}] cache_seqlens0={seq_params0['cache_seqlens'].tolist()} "
            f"cache_seqlens1={seq_params1['cache_seqlens'].tolist()} "
            f"topk0={seq_params0.get('_glm_dsa_topk') is not None} "
            f"topk1={seq_params1.get('_glm_dsa_topk') is not None}"
        )

        print(f"\n--- {label}: two-token verifier window ---")
        ver_pos = prefill_prefix(
            model, ver_cache, block_table, input_ids, max_chunk, explicit_position_ids
        )
        window = torch.cat((current, proposed), dim=-1)
        state_before = mla_state(mlas) if mlas else []
        ver_logits, ver_states, ver_block, ver_params = target_forward(
            model, ver_cache, block_table, window, ver_pos, explicit_position_ids, trace_layers, trace_block_layers
        )
        if mlas:
            summarize_mla_lengths(f"{label}:ver", state_before, mla_state(mlas))
        ver_token0 = greedy_id(ver_logits, 0)
        ver_token1 = greedy_id(ver_logits, 1)
        diff0 = max_abs_diff(seq_logits0[:, :1, :], ver_logits[:, :1, :])
        diff1 = max_abs_diff(seq_logits1[:, :1, :], ver_logits[:, 1:2, :])
        print(f"[ver:{label}] token0={ver_token0} token1={ver_token1}")
        print(f"[ver:{label}] top0={topk(ver_logits, 0)} top1={topk(ver_logits, 1)}")
        print(
            f"[ver:{label}] cache_seqlens={ver_params['cache_seqlens'].tolist()} "
            f"position_ids={None if ver_params.get('position_ids') is None else ver_params['position_ids'].tolist()} "
            f"topk={ver_params.get('_glm_dsa_topk') is not None}"
        )
        print(f"[cmp:{label}] diff0={diff0:.6g} diff1={diff1:.6g}")
        compare_layer_states(
            f"{label}:token0", trace_layers or [], seq_states0, 0, ver_states, 0,
            trace_diff_threshold,
        )
        compare_layer_states(
            f"{label}:token1", trace_layers or [], seq_states1, 0, ver_states, 1,
            trace_diff_threshold,
        )
        compare_block_traces(
            f"{label}:token0", trace_block_layers or [], seq_block0, 0, ver_block, 0,
            trace_diff_threshold,
        )
        compare_block_traces(
            f"{label}:token1", trace_block_layers or [], seq_block1, 0, ver_block, 1,
            trace_diff_threshold,
        )
        return {
            "label": label,
            "seq": (token0, token1),
            "ver": (ver_token0, ver_token1),
            "diff0": diff0,
            "diff1": diff1,
            "greedy_match": token0 == ver_token0 and token1 == ver_token1,
        }


def run_sequential_verifier_case(
    model: Model,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    cache_tokens: int,
    max_chunk: int,
    explicit_position_ids: bool = False,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    mlas: list[MLA] | None = None,
    trace_diff_threshold: float = 1e-3,
) -> dict:
    all_mlas = [m for m in model if isinstance(m, MLA)]
    cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    for layer in cache.layers.values():
        layer.alloc(layer.attention.device)

    current = input_ids[:, -1:].contiguous()
    source_block_table = torch.tensor([[0]], dtype=torch.int32)
    prefix_pos = prefill_prefix(
        model, cache, source_block_table, input_ids, max_chunk, explicit_position_ids
    )
    prefix_cache_state = snapshot_cache_tensors(cache)
    prefix_side_state = snapshot_mla_side_state(all_mlas)

    print("\n--- sequential oracle decode ---")
    state_before = mla_state(mlas) if mlas else []
    oracle_logits0, oracle_states0, oracle_block0, oracle_params0 = target_forward(
        model,
        cache,
        source_block_table,
        current,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("seqver:oracle0", state_before, mla_state(mlas))
    draft_token = greedy_id(oracle_logits0, 0)
    draft = torch.tensor([[draft_token]], dtype=torch.long)
    state_before = mla_state(mlas) if mlas else []
    oracle_logits1, oracle_states1, oracle_block1, oracle_params1 = target_forward(
        model,
        cache,
        source_block_table,
        draft,
        prefix_pos + 1,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("seqver:oracle1", state_before, mla_state(mlas))
    oracle_next = greedy_id(oracle_logits1, 0)
    print(f"[oracle] draft_token={draft_token} next_token={oracle_next}")
    print(f"[oracle] top0={topk(oracle_logits0, 0)} top1={topk(oracle_logits1, 0)}")
    print(
        f"[oracle] cache_seqlens0={oracle_params0['cache_seqlens'].tolist()} "
        f"cache_seqlens1={oracle_params1['cache_seqlens'].tolist()} "
        f"topk0={oracle_params0.get('_glm_dsa_topk') is not None} "
        f"topk1={oracle_params1.get('_glm_dsa_topk') is not None}"
    )

    print("\n--- sequential verifier depth=1 ---")
    restore_cache_tensors(prefix_cache_state)
    restore_mla_side_state(prefix_side_state)
    state_before = mla_state(mlas) if mlas else []
    verify_logits0, verify_states0, verify_block0, verify_params0 = target_forward(
        model,
        cache,
        source_block_table,
        current,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("seqver:verify0", state_before, mla_state(mlas))
    verify_target = greedy_id(verify_logits0, 0)
    accepted = int(verify_target == draft_token)
    verify_logits1 = None
    verify_states1 = {}
    verify_block1 = {}
    verify_params1 = None
    verify_next = None
    if accepted:
        state_before = mla_state(mlas) if mlas else []
        verify_logits1, verify_states1, verify_block1, verify_params1 = target_forward(
            model,
            cache,
            source_block_table,
            draft,
            prefix_pos + 1,
            explicit_position_ids,
            trace_layers,
            trace_block_layers,
        )
        if mlas:
            summarize_mla_lengths("seqver:verify1", state_before, mla_state(mlas))
        verify_next = greedy_id(verify_logits1, 0)

    diff0 = max_abs_diff(oracle_logits0[:, :1, :], verify_logits0[:, :1, :])
    diff1 = (
        max_abs_diff(oracle_logits1[:, :1, :], verify_logits1[:, :1, :])
        if verify_logits1 is not None else float("inf")
    )
    print(
        f"[seqver] draft_token={draft_token} target_token={verify_target} "
        f"accepted={accepted} next_token={verify_next}"
    )
    print(f"[seqver] top0={topk(verify_logits0, 0)}")
    if verify_logits1 is not None:
        print(f"[seqver] top1={topk(verify_logits1, 0)}")
    print(
        f"[seqver] cache_seqlens0={verify_params0['cache_seqlens'].tolist()} "
        f"cache_seqlens1={None if verify_params1 is None else verify_params1['cache_seqlens'].tolist()} "
        f"topk0={verify_params0.get('_glm_dsa_topk') is not None} "
        f"topk1={None if verify_params1 is None else verify_params1.get('_glm_dsa_topk') is not None}"
    )
    print(f"[cmp:seqver] diff_current={diff0:.6g} diff_next={diff1:.6g}")

    compare_layer_states(
        "seqver:current", trace_layers or [], oracle_states0, 0, verify_states0, 0,
        trace_diff_threshold,
    )
    compare_layer_states(
        "seqver:next", trace_layers or [], oracle_states1, 0, verify_states1, 0,
        trace_diff_threshold,
    )
    compare_block_traces(
        "seqver:current", trace_block_layers or [], oracle_block0, 0, verify_block0, 0,
        trace_diff_threshold,
    )
    compare_block_traces(
        "seqver:next", trace_block_layers or [], oracle_block1, 0, verify_block1, 0,
        trace_diff_threshold,
    )

    return {
        "accepted": accepted,
        "draft_token": draft_token,
        "target_token": verify_target,
        "oracle_next": oracle_next,
        "verify_next": verify_next,
        "diff_current": diff0,
        "diff_next": diff1,
        "greedy_match": accepted == 1 and oracle_next == verify_next,
    }


def run_target_verify_mode_case(
    model: Model,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    cache_tokens: int,
    max_chunk: int,
    explicit_position_ids: bool = False,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    mlas: list[MLA] | None = None,
    trace_diff_threshold: float = 1e-3,
) -> dict:
    all_mlas = [m for m in model if isinstance(m, MLA)]
    cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    for layer in cache.layers.values():
        layer.alloc(layer.attention.device)

    current = input_ids[:, -1:].contiguous()
    prefix_pos = prefill_prefix(
        model, cache, block_table, input_ids, max_chunk, explicit_position_ids
    )
    prefix_cache_state = snapshot_cache_tensors(cache)
    prefix_side_state = snapshot_mla_side_state(all_mlas)

    print("\n--- target-verify oracle: normal sequential target decode ---")
    state_before = mla_state(mlas) if mlas else []
    oracle_logits0, oracle_states0, oracle_block0, oracle_params0 = target_forward(
        model,
        cache,
        block_table,
        current,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("tv:oracle0", state_before, mla_state(mlas))
    draft_token = greedy_id(oracle_logits0, 0)
    draft = torch.tensor([[draft_token]], dtype=torch.long)
    state_before = mla_state(mlas) if mlas else []
    oracle_logits1, oracle_states1, oracle_block1, oracle_params1 = target_forward(
        model,
        cache,
        block_table,
        draft,
        prefix_pos + 1,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("tv:oracle1", state_before, mla_state(mlas))
    oracle_next = greedy_id(oracle_logits1, 0)
    print(f"[tv_oracle] draft_token={draft_token} next_token={oracle_next}")
    print(f"[tv_oracle] top0={topk(oracle_logits0, 0)} top1={topk(oracle_logits1, 0)}")
    print(
        f"[tv_oracle] cache_seqlens0={oracle_params0['cache_seqlens'].tolist()} "
        f"cache_seqlens1={oracle_params1['cache_seqlens'].tolist()} "
        f"topk0={oracle_params0.get('_glm_dsa_topk') is not None} "
        f"topk1={oracle_params1.get('_glm_dsa_topk') is not None}"
    )

    print("\n--- explicit target-verify mode: decode-style depth=1 ---")
    restore_cache_tensors(prefix_cache_state)
    restore_mla_side_state(prefix_side_state)
    state_before = mla_state(mlas) if mlas else []
    verify_logits0, verify_states0, verify_block0, verify_params0 = target_forward(
        model,
        cache,
        block_table,
        current,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
        target_verify=True,
        target_verify_num_tokens=1,
    )
    if mlas:
        summarize_mla_lengths("tv:verify0", state_before, mla_state(mlas))
    verify_target = greedy_id(verify_logits0, 0)
    accepted = int(verify_target == draft_token)
    verify_logits1 = None
    verify_states1 = {}
    verify_block1 = {}
    verify_params1 = None
    verify_next = None
    if accepted:
        state_before = mla_state(mlas) if mlas else []
        verify_logits1, verify_states1, verify_block1, verify_params1 = target_forward(
            model,
            cache,
            block_table,
            draft,
            prefix_pos + 1,
            explicit_position_ids,
            trace_layers,
            trace_block_layers,
            target_verify=True,
            target_verify_num_tokens=1,
        )
        if mlas:
            summarize_mla_lengths("tv:verify1", state_before, mla_state(mlas))
        verify_next = greedy_id(verify_logits1, 0)

    diff0 = max_abs_diff(oracle_logits0[:, :1, :], verify_logits0[:, :1, :])
    diff1 = (
        max_abs_diff(oracle_logits1[:, :1, :], verify_logits1[:, :1, :])
        if verify_logits1 is not None else float("inf")
    )
    print(
        f"[target_verify] draft_token={draft_token} target_token={verify_target} "
        f"accepted={accepted} next_token={verify_next}"
    )
    print(f"[target_verify] top0={topk(verify_logits0, 0)}")
    if verify_logits1 is not None:
        print(f"[target_verify] top1={topk(verify_logits1, 0)}")
    print(
        f"[target_verify] cache_seqlens0={verify_params0['cache_seqlens'].tolist()} "
        f"cache_seqlens1={None if verify_params1 is None else verify_params1['cache_seqlens'].tolist()} "
        f"flag0={verify_params0.get('glm_target_verify') is True} "
        f"flag1={False if verify_params1 is None else verify_params1.get('glm_target_verify') is True} "
        f"topk0={verify_params0.get('_glm_dsa_topk') is not None} "
        f"topk1={None if verify_params1 is None else verify_params1.get('_glm_dsa_topk') is not None}"
    )
    print(f"[cmp:target_verify] diff_current={diff0:.6g} diff_next={diff1:.6g}")

    compare_layer_states(
        "target_verify:current", trace_layers or [], oracle_states0, 0, verify_states0, 0,
        trace_diff_threshold,
    )
    compare_layer_states(
        "target_verify:next", trace_layers or [], oracle_states1, 0, verify_states1, 0,
        trace_diff_threshold,
    )
    compare_block_traces(
        "target_verify:current", trace_block_layers or [], oracle_block0, 0, verify_block0, 0,
        trace_diff_threshold,
    )
    compare_block_traces(
        "target_verify:next", trace_block_layers or [], oracle_block1, 0, verify_block1, 0,
        trace_diff_threshold,
    )

    return {
        "accepted": accepted,
        "draft_token": draft_token,
        "target_token": verify_target,
        "oracle_next": oracle_next,
        "verify_next": verify_next,
        "diff_current": diff0,
        "diff_next": diff1,
        "greedy_match": accepted == 1 and oracle_next == verify_next,
    }


def run_target_verify_window_case(
    model: Model,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    cache_tokens: int,
    max_chunk: int,
    explicit_position_ids: bool = False,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    mlas: list[MLA] | None = None,
    trace_diff_threshold: float = 1e-3,
) -> dict:
    all_mlas = [m for m in model if isinstance(m, MLA)]
    cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    for layer in cache.layers.values():
        layer.alloc(layer.attention.device)

    current = input_ids[:, -1:].contiguous()
    prefix_pos = prefill_prefix(
        model, cache, block_table, input_ids, max_chunk, explicit_position_ids
    )
    prefix_cache_state = snapshot_cache_tensors(cache)
    prefix_side_state = snapshot_mla_side_state(all_mlas)

    print("\n--- target-verify window oracle: normal sequential target decode ---")
    state_before = mla_state(mlas) if mlas else []
    oracle_logits0, oracle_states0, oracle_block0, oracle_params0 = target_forward(
        model,
        cache,
        block_table,
        current,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("tvwin:oracle0", state_before, mla_state(mlas))
    draft_token = greedy_id(oracle_logits0, 0)
    draft = torch.tensor([[draft_token]], dtype=torch.long)
    state_before = mla_state(mlas) if mlas else []
    oracle_logits1, oracle_states1, oracle_block1, oracle_params1 = target_forward(
        model,
        cache,
        block_table,
        draft,
        prefix_pos + 1,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("tvwin:oracle1", state_before, mla_state(mlas))
    oracle_next = greedy_id(oracle_logits1, 0)
    print(f"[tvwin_oracle] draft_token={draft_token} next_token={oracle_next}")
    print(f"[tvwin_oracle] top0={topk(oracle_logits0, 0)} top1={topk(oracle_logits1, 0)}")
    print(
        f"[tvwin_oracle] cache_seqlens0={oracle_params0['cache_seqlens'].tolist()} "
        f"cache_seqlens1={oracle_params1['cache_seqlens'].tolist()} "
        f"topk0={oracle_params0.get('_glm_dsa_topk') is not None} "
        f"topk1={oracle_params1.get('_glm_dsa_topk') is not None}"
    )

    print("\n--- explicit target-verify window: seqlen=2 candidate ---")
    restore_cache_tensors(prefix_cache_state)
    restore_mla_side_state(prefix_side_state)
    window = torch.cat((current, draft), dim=-1)
    state_before = mla_state(mlas) if mlas else []
    verify_logits, verify_states, verify_block, verify_params = target_forward(
        model,
        cache,
        block_table,
        window,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
        target_verify=True,
        target_verify_num_tokens=window.shape[-1],
    )
    if mlas:
        summarize_mla_lengths("tvwin:window", state_before, mla_state(mlas))
    verify_target = greedy_id(verify_logits, 0)
    accepted = int(verify_target == draft_token)
    verify_next = greedy_id(verify_logits, 1)
    diff0 = max_abs_diff(oracle_logits0[:, :1, :], verify_logits[:, :1, :])
    diff1 = max_abs_diff(oracle_logits1[:, :1, :], verify_logits[:, 1:2, :])
    print(
        f"[target_verify_window] draft_token={draft_token} target_token={verify_target} "
        f"accepted={accepted} next_token={verify_next}"
    )
    print(f"[target_verify_window] top0={topk(verify_logits, 0)} top1={topk(verify_logits, 1)}")
    print(
        f"[target_verify_window] cache_seqlens={verify_params['cache_seqlens'].tolist()} "
        f"position_ids={None if verify_params.get('position_ids') is None else verify_params['position_ids'].tolist()} "
        f"flag={verify_params.get('glm_target_verify') is True} "
        f"verify_tokens={verify_params.get('glm_target_verify_num_tokens')} "
        f"topk={verify_params.get('_glm_dsa_topk') is not None}"
    )
    print(f"[cmp:target_verify_window] diff_current={diff0:.6g} diff_next={diff1:.6g}")

    compare_layer_states(
        "target_verify_window:current", trace_layers or [], oracle_states0, 0,
        verify_states, 0, trace_diff_threshold,
    )
    compare_layer_states(
        "target_verify_window:next", trace_layers or [], oracle_states1, 0,
        verify_states, 1, trace_diff_threshold,
    )
    compare_block_traces(
        "target_verify_window:current", trace_block_layers or [], oracle_block0, 0,
        verify_block, 0, trace_diff_threshold,
    )
    compare_block_traces(
        "target_verify_window:next", trace_block_layers or [], oracle_block1, 0,
        verify_block, 1, trace_diff_threshold,
    )

    return {
        "accepted": accepted,
        "draft_token": draft_token,
        "target_token": verify_target,
        "oracle_next": oracle_next,
        "verify_next": verify_next,
        "diff_current": diff0,
        "diff_next": diff1,
        "greedy_match": accepted == 1 and oracle_next == verify_next,
    }


def run_target_verify_draft_only_case(
    model: Model,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    cache_tokens: int,
    max_chunk: int,
    explicit_position_ids: bool = False,
    trace_layers: list[int] | None = None,
    trace_block_layers: list[int] | None = None,
    mlas: list[MLA] | None = None,
    trace_diff_threshold: float = 1e-3,
) -> dict:
    all_mlas = [m for m in model if isinstance(m, MLA)]
    cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    for layer in cache.layers.values():
        layer.alloc(layer.attention.device)

    current = input_ids[:, -1:].contiguous()
    prefix_pos = prefill_prefix(
        model, cache, block_table, input_ids, max_chunk, explicit_position_ids
    )

    print("\n--- draft-only target-verify oracle: current target step ---")
    state_before = mla_state(mlas) if mlas else []
    current_logits, current_states, current_block, current_params = target_forward(
        model,
        cache,
        block_table,
        current,
        prefix_pos,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("tvdraft:current", state_before, mla_state(mlas))
    draft_token = greedy_id(current_logits, 0)
    draft = torch.tensor([[draft_token]], dtype=torch.long)
    after_current_cache_state = snapshot_cache_tensors(cache)
    after_current_side_state = snapshot_mla_side_state(all_mlas)

    print("\n--- draft-only target-verify oracle: normal sequential draft decode ---")
    state_before = mla_state(mlas) if mlas else []
    oracle_logits, oracle_states, oracle_block, oracle_params = target_forward(
        model,
        cache,
        block_table,
        draft,
        prefix_pos + 1,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
    )
    if mlas:
        summarize_mla_lengths("tvdraft:oracle", state_before, mla_state(mlas))
    oracle_next = greedy_id(oracle_logits, 0)
    print(f"[tvdraft_oracle] draft_token={draft_token} next_token={oracle_next}")
    print(f"[tvdraft_oracle] current_top={topk(current_logits, 0)} next_top={topk(oracle_logits, 0)}")
    print(
        f"[tvdraft_oracle] current_cache_seqlens={current_params['cache_seqlens'].tolist()} "
        f"oracle_cache_seqlens={oracle_params['cache_seqlens'].tolist()} "
        f"current_topk={current_params.get('_glm_dsa_topk') is not None} "
        f"oracle_topk={oracle_params.get('_glm_dsa_topk') is not None}"
    )

    print("\n--- explicit target-verify draft-only: seqlen=1 candidate ---")
    restore_cache_tensors(after_current_cache_state)
    restore_mla_side_state(after_current_side_state)
    state_before = mla_state(mlas) if mlas else []
    verify_logits, verify_states, verify_block, verify_params = target_forward(
        model,
        cache,
        block_table,
        draft,
        prefix_pos + 1,
        explicit_position_ids,
        trace_layers,
        trace_block_layers,
        target_verify=True,
        target_verify_num_tokens=1,
    )
    if mlas:
        summarize_mla_lengths("tvdraft:verify", state_before, mla_state(mlas))
    verify_next = greedy_id(verify_logits, 0)
    diff = max_abs_diff(oracle_logits[:, :1, :], verify_logits[:, :1, :])
    print(f"[target_verify_draft_only] draft_token={draft_token} next_token={verify_next}")
    print(f"[target_verify_draft_only] top={topk(verify_logits, 0)}")
    print(
        f"[target_verify_draft_only] cache_seqlens={verify_params['cache_seqlens'].tolist()} "
        f"flag={verify_params.get('glm_target_verify') is True} "
        f"verify_tokens={verify_params.get('glm_target_verify_num_tokens')} "
        f"topk={verify_params.get('_glm_dsa_topk') is not None}"
    )
    print(f"[cmp:target_verify_draft_only] diff_next={diff:.6g}")

    compare_layer_states(
        "target_verify_draft_only:next", trace_layers or [], oracle_states, 0,
        verify_states, 0, trace_diff_threshold,
    )
    compare_block_traces(
        "target_verify_draft_only:next", trace_block_layers or [], oracle_block, 0,
        verify_block, 0, trace_diff_threshold,
    )

    return {
        "draft_token": draft_token,
        "oracle_next": oracle_next,
        "verify_next": verify_next,
        "diff_next": diff,
        "greedy_match": oracle_next == verify_next,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument(
        "--diagnostic_variants",
        action="store_true",
        help="After the default check, run narrow same-load variants for position/precision isolation.",
    )
    ap.add_argument(
        "--sequential_verifier",
        action="store_true",
        help="Run only the safe depth-1 sequential target verifier oracle.",
    )
    ap.add_argument(
        "--target_verify_mode",
        action="store_true",
        help="Run explicit GLM target-verify params over decode-style single-token target calls.",
    )
    ap.add_argument(
        "--target_verify_window",
        action="store_true",
        help="Run a seqlen=2 explicit GLM target-verify window candidate against the sequential oracle.",
    )
    ap.add_argument(
        "--target_verify_draft_only",
        action="store_true",
        help="Run a SGLang-shaped draft-only target-verify candidate after the current token is in cache.",
    )
    ap.add_argument(
        "--num_draft_tokens",
        type=int,
        default=1,
        help="Draft depth for --sequential_verifier. Only depth 1 is implemented.",
    )
    ap.add_argument(
        "--trace_layers",
        default=DEFAULT_TRACE_LAYERS,
        help="Comma-separated TransformerBlock layer indices to export and compare.",
    )
    ap.add_argument(
        "--trace_mla_state",
        action="store_true",
        help="Print per-MLA side-cache length changes around each target call.",
    )
    ap.add_argument(
        "--trace_block_layers",
        default="",
        help="Comma-separated TransformerBlock layer indices for inside-block stage comparisons.",
    )
    ap.add_argument(
        "--trace_diff_threshold",
        type=float,
        default=1e-3,
        help="Max hidden-state diff above which a traced layer is treated as meaningfully divergent.",
    )
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    trace_layers = parse_layers(args.trace_layers)
    trace_block_layers = parse_layers(args.trace_block_layers)

    print("=" * 74)
    print("GLM-5.2 target-only verifier-window probe")
    print("=" * 74)
    print(f"model     : {args.model_dir}")
    print(f"reserve   : {reserve_per_device}")
    print(f"placement : {args.placement_yaml}")
    print(f"tensor_p  : {args.tensor_p}")
    print(f"max_chunk : {args.max_chunk}")
    print(f"trace     : {trace_layers}")
    print(f"blocktrace: {trace_block_layers}")
    print(f"seqver    : {args.sequential_verifier}")
    print(f"targetver : {args.target_verify_mode}")
    print(f"targetwin : {args.target_verify_window}")
    print(f"targetdo  : {args.target_verify_draft_only}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    if input_ids.shape[1] < 2:
        raise RuntimeError("Prompt must encode to at least two tokens")
    cache_tokens = max(round_page(input_ids.shape[1] + 8), round_page(args.max_chunk))
    block_table = make_block_table(cache_tokens)

    seq_cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    ver_cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)
    rewind_cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16)

    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=reserve_per_device,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"\n[load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    print(f"[mla] layers={len(mlas)}")
    traced_mlas = mlas if args.trace_mla_state else None

    if args.sequential_verifier:
        if args.num_draft_tokens != 1:
            raise SystemExit("--sequential_verifier currently supports --num_draft_tokens 1 only")
        r = run_sequential_verifier_case(
            model=model,
            block_table=block_table,
            input_ids=input_ids,
            cache_tokens=cache_tokens,
            max_chunk=args.max_chunk,
            trace_layers=trace_layers,
            trace_block_layers=trace_block_layers,
            mlas=traced_mlas,
            trace_diff_threshold=args.trace_diff_threshold,
        )
        if not r["greedy_match"]:
            print(
                f"[FAIL] sequential verifier greedy mismatch: "
                f"draft={r['draft_token']} target={r['target_token']} "
                f"oracle_next={r['oracle_next']} verify_next={r['verify_next']}"
            )
            raise SystemExit(2)
        if r["diff_current"] > args.atol or r["diff_next"] > args.atol:
            print("[FAIL] sequential verifier logits differ beyond tolerance")
            raise SystemExit(3)
        print("[PASS] sequential verifier depth=1 is token/logit identical")
        return

    if args.target_verify_mode:
        if args.num_draft_tokens != 1:
            raise SystemExit("--target_verify_mode currently supports --num_draft_tokens 1 only")
        r = run_target_verify_mode_case(
            model=model,
            block_table=block_table,
            input_ids=input_ids,
            cache_tokens=cache_tokens,
            max_chunk=args.max_chunk,
            trace_layers=trace_layers,
            trace_block_layers=trace_block_layers,
            mlas=traced_mlas,
            trace_diff_threshold=args.trace_diff_threshold,
        )
        if not r["greedy_match"]:
            print(
                f"[FAIL] target-verify greedy mismatch: "
                f"draft={r['draft_token']} target={r['target_token']} "
                f"oracle_next={r['oracle_next']} verify_next={r['verify_next']}"
            )
            raise SystemExit(2)
        if r["diff_current"] > args.atol or r["diff_next"] > args.atol:
            print("[FAIL] target-verify logits differ beyond tolerance")
            raise SystemExit(3)
        print("[PASS] explicit target-verify depth=1 is token/logit identical")
        return

    if args.target_verify_window:
        if args.num_draft_tokens != 1:
            raise SystemExit("--target_verify_window currently supports --num_draft_tokens 1 only")
        r = run_target_verify_window_case(
            model=model,
            block_table=block_table,
            input_ids=input_ids,
            cache_tokens=cache_tokens,
            max_chunk=args.max_chunk,
            trace_layers=trace_layers,
            trace_block_layers=trace_block_layers,
            mlas=traced_mlas,
            trace_diff_threshold=args.trace_diff_threshold,
        )
        if not r["greedy_match"]:
            print(
                f"[FAIL] target-verify window greedy mismatch: "
                f"draft={r['draft_token']} target={r['target_token']} "
                f"oracle_next={r['oracle_next']} verify_next={r['verify_next']}"
            )
            raise SystemExit(2)
        if r["diff_current"] > args.atol or r["diff_next"] > args.atol:
            print("[FAIL] target-verify window logits differ beyond tolerance")
            raise SystemExit(3)
        print("[PASS] explicit target-verify window depth=1 is token/logit identical")
        return

    if args.target_verify_draft_only:
        if args.num_draft_tokens != 1:
            raise SystemExit("--target_verify_draft_only currently supports --num_draft_tokens 1 only")
        r = run_target_verify_draft_only_case(
            model=model,
            block_table=block_table,
            input_ids=input_ids,
            cache_tokens=cache_tokens,
            max_chunk=args.max_chunk,
            trace_layers=trace_layers,
            trace_block_layers=trace_block_layers,
            mlas=traced_mlas,
            trace_diff_threshold=args.trace_diff_threshold,
        )
        if not r["greedy_match"]:
            print(
                f"[FAIL] target-verify draft-only greedy mismatch: "
                f"draft={r['draft_token']} oracle_next={r['oracle_next']} "
                f"verify_next={r['verify_next']}"
            )
            raise SystemExit(2)
        if r["diff_next"] > args.atol:
            print("[FAIL] target-verify draft-only logits differ beyond tolerance")
            raise SystemExit(3)
        print("[PASS] explicit target-verify draft-only depth=1 is token/logit identical")
        return

    if args.diagnostic_variants:
        cases = [
            ("env", False, {}),
            ("explicit_pos", True, {}),
            ("densepf", False, {"GLM_DSA_PREFILL_GATHER": "0"}),
            ("densepf_explicit_pos", True, {"GLM_DSA_PREFILL_GATHER": "0"}),
            (
                "densepf_no_decode_fp16",
                False,
                {"GLM_DSA_PREFILL_GATHER": "0", "GLM_MLA_DECODE_EINSUM_FP16": "0"},
            ),
            (
                "densepf_fp32_tail",
                False,
                {
                    "GLM_DSA_PREFILL_GATHER": "0",
                    "GLM_MLA_DECODE_EINSUM_FP16": "0",
                    "GLM_F9_NONSM120_TF32": "0",
                    "GLM_F9_NONSM120_MATMUL": "fp32",
                },
            ),
        ]
        results = []
        for label, explicit_position_ids, env_overrides in cases:
            results.append(
                run_compare_case(
                    label=label,
                    model=model,
                    block_table=block_table,
                    input_ids=input_ids,
                    cache_tokens=cache_tokens,
                    max_chunk=args.max_chunk,
                    explicit_position_ids=explicit_position_ids,
                    env_overrides=env_overrides,
                    trace_layers=trace_layers,
                    trace_block_layers=trace_block_layers,
                    mlas=traced_mlas,
                    trace_diff_threshold=args.trace_diff_threshold,
                )
            )
        print("\n--- diagnostic summary ---")
        for r in results:
            verdict = "GREEDY_OK" if r["greedy_match"] else "GREEDY_FAIL"
            print(
                f"[{verdict}] {r['label']}: seq={r['seq']} verifier={r['ver']} "
                f"diff0={r['diff0']:.6g} diff1={r['diff1']:.6g}"
            )
        if any(not r["greedy_match"] for r in results):
            raise SystemExit(2)
        if any(r["diff0"] > args.atol or r["diff1"] > args.atol for r in results):
            raise SystemExit(3)
        print("[PASS] all diagnostic variants are token/logit identical")
        return

    current = input_ids[:, -1:].contiguous()

    print("\n--- sequential target decode ---")
    seq_pos = prefill_prefix(model, seq_cache, block_table, input_ids, args.max_chunk)
    state_before = mla_state(traced_mlas) if traced_mlas else []
    seq_logits0, seq_states0, seq_block0, seq_params0 = target_forward(
        model, seq_cache, block_table, current, seq_pos, trace_layers=trace_layers,
        trace_block_layers=trace_block_layers,
    )
    if traced_mlas:
        summarize_mla_lengths("seq0", state_before, mla_state(traced_mlas))
    token0 = greedy_id(seq_logits0, 0)
    proposed = torch.tensor([[token0]], dtype=torch.long)
    state_before = mla_state(traced_mlas) if traced_mlas else []
    seq_logits1, seq_states1, seq_block1, seq_params1 = target_forward(
        model, seq_cache, block_table, proposed, seq_pos + 1, trace_layers=trace_layers,
        trace_block_layers=trace_block_layers,
    )
    if traced_mlas:
        summarize_mla_lengths("seq1", state_before, mla_state(traced_mlas))
    token1 = greedy_id(seq_logits1, 0)
    print(f"[seq] token0={token0} token1={token1}")
    print(f"[seq] top0={topk(seq_logits0, 0)} top1={topk(seq_logits1, 0)}")
    print(
        f"[seq] cache_seqlens0={seq_params0['cache_seqlens'].tolist()} "
        f"cache_seqlens1={seq_params1['cache_seqlens'].tolist()} "
        f"topk0={seq_params0.get('_glm_dsa_topk') is not None} "
        f"topk1={seq_params1.get('_glm_dsa_topk') is not None}"
    )

    print("\n--- two-token verifier window ---")
    ver_pos = prefill_prefix(model, ver_cache, block_table, input_ids, args.max_chunk)
    window = torch.cat((current, proposed), dim=-1)
    state_before = mla_state(traced_mlas) if traced_mlas else []
    ver_logits, ver_states, ver_block, ver_params = target_forward(
        model, ver_cache, block_table, window, ver_pos, trace_layers=trace_layers,
        trace_block_layers=trace_block_layers,
    )
    if traced_mlas:
        summarize_mla_lengths("ver", state_before, mla_state(traced_mlas))
    ver_token0 = greedy_id(ver_logits, 0)
    ver_token1 = greedy_id(ver_logits, 1)
    diff0 = max_abs_diff(seq_logits0[:, :1, :], ver_logits[:, :1, :])
    diff1 = max_abs_diff(seq_logits1[:, :1, :], ver_logits[:, 1:2, :])
    print(f"[ver] token0={ver_token0} token1={ver_token1}")
    print(f"[ver] top0={topk(ver_logits, 0)} top1={topk(ver_logits, 1)}")
    print(
        f"[ver] cache_seqlens={ver_params['cache_seqlens'].tolist()} "
        f"position_ids={None if ver_params.get('position_ids') is None else ver_params['position_ids'].tolist()} "
        f"topk={ver_params.get('_glm_dsa_topk') is not None}"
    )
    print(f"[cmp] diff0={diff0:.6g} diff1={diff1:.6g} atol={args.atol:.6g}")
    compare_layer_states(
        "token0", trace_layers, seq_states0, 0, ver_states, 0,
        args.trace_diff_threshold,
    )
    compare_layer_states(
        "token1", trace_layers, seq_states1, 0, ver_states, 1,
        args.trace_diff_threshold,
    )
    compare_block_traces(
        "token0", trace_block_layers, seq_block0, 0, ver_block, 0,
        args.trace_diff_threshold,
    )
    compare_block_traces(
        "token1", trace_block_layers, seq_block1, 0, ver_block, 1,
        args.trace_diff_threshold,
    )

    if token0 != ver_token0 or token1 != ver_token1:
        print(
            f"[FAIL] verifier greedy mismatch: "
            f"seq=({token0}, {token1}) verifier=({ver_token0}, {ver_token1})"
        )
        raise SystemExit(2)
    if diff0 > args.atol or diff1 > args.atol:
        print("[FAIL] verifier logits differ beyond tolerance")
        raise SystemExit(3)
    print("[PASS] verifier window is token/logit identical")

    print("\n--- simulated reject rewind ---")
    rewind_pos = prefill_prefix(model, rewind_cache, block_table, input_ids, args.max_chunk)
    _logits, _states, _block, _params = target_forward(model, rewind_cache, block_table, current, rewind_pos)
    before = mla_state(mlas)
    _logits, _states, _block, _params = target_forward(model, rewind_cache, block_table, proposed, rewind_pos + 1)
    advanced = mla_state(mlas)
    for m in mlas:
        m.rewind_speculative(1)
    after = mla_state(mlas)
    assert_rewound(before, after)
    advanced_lens = sorted({s["idx_len"] for s in advanced})
    after_lens = sorted({s["idx_len"] for s in after})
    print(f"[rewind] advanced_lens={advanced_lens} after_lens={after_lens}")
    print("[PASS] MLA DSA side state rewound and cached selections cleared")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
