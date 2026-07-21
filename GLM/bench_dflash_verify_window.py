#!/usr/bin/env python
"""Quality and cost gate for a DFlash-shaped GLM target-verify window.

This harness does not load a drafter. It prefills the target once, derives a
sequential greedy oracle from that exact cache state, rewinds GLM side caches,
then verifies the synthetic ``[current, draft x 15]`` window. This isolates the
S=16 target cost and cache contract before DFlash acceptance can confound it.
"""
from __future__ import annotations

import argparse
import os
import time
from contextlib import contextmanager

import torch

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.mla import MLA
from exllamav3.modules import _region_profiler as _rp
from exllamav3.util import cuda_sync_active

from GLM.bench_mtp_verify_window import (
    FULL_QUANT,
    build_input_ids,
    parse_reserve,
    round_page,
    set_sparse_config,
)


DFLASH_EXPORT_LAYERS = {1, 20, 38, 56, 75}
NUMERIC_STACK_FLAGS = (
    "GLM_MLA_MODE",
    "GLM_MLA_B12X_LATENT",
    "GLM_MLA_B12X_EXTEND",
    "GLM_DSA_SPARSE",
    "GLM_DSA_GATHER",
    "GLM_DSA_GATHER_MIN_CTX",
    "GLM_DSA_PREFILL_GATHER",
    "GLM_MLA_DECODE_EINSUM_FP16",
    "GLM_MLA_DECODE_BMM",
    "GLM_MLA_SINGLE_SEQ_CONTIG_CACHE",
    "GLM_IDX_SCORE_KERNEL",
    "GLM_IDX_TOPK_KERNEL",
    "GLM_MTP_TV_EXTEND",
    "GLM_MTP_TV_GRAPH",
    "GLM_MTP_TV_INDEXER_SCORE_KERNEL",
    "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS",
    "GLM_MTP_VERIFY_MOE_BATCH",
    "GLM_MTP_VERIFY_MOE_TEMP_ROWS",
    "GLM_MTP_VERIFY_SHARED_TOPK",
    "GLM_DECODE_SEGMENT_GRAPH",
    "EXL_BSM_F_THRESHOLD",
    "EXL3_GEMV_BSZ1",
    "EXL3_INT8_GEMV",
)


@contextmanager
def _temporary_env(overrides):
    previous = {name: os.environ.get(name) for name in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _temporary_moe_f_threshold(model, threshold):
    modules = [module for module in model if isinstance(module, BlockSparseMLP)]
    previous = [module.f_threshold for module in modules]
    try:
        if threshold is not None:
            for module in modules:
                module.f_threshold = threshold
        yield
    finally:
        for module, value in zip(modules, previous):
            module.f_threshold = value


def _parse_window_sizes(raw):
    sizes = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not sizes or any(size < 2 for size in sizes):
        raise ValueError("window sizes must be comma-separated integers >= 2")
    if len(set(sizes)) != len(sizes):
        raise ValueError("window sizes must not repeat")
    return sizes


def _forward_params(cache, block_table, cache_position):
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_position], dtype=torch.int32),
    }
    apply_minimax_m3_env_params(params)
    return params


def _indexer_lengths(model):
    return {
        int(module.layer_idx): int(module._glm_idx_kcache_len)
        for module in model
        if isinstance(module, MLA) and module._glm_idx_kcache is not None
    }


def _rewind_glm(model, num_tokens):
    for module in model:
        rewind = getattr(module, "rewind_speculative", None)
        if rewind is not None:
            rewind(num_tokens)


def _logical_page_lengths(seq):
    return [int(page.kv_position) for page in seq.allocated_pages]


def _install_topk_capture(model, layers):
    state = {"phase": None, "records": {}}
    for module in model:
        if not isinstance(module, MLA) or module.layer_idx not in layers:
            continue
        if module.glm_indexer_wq_b is None:
            continue
        original = module._glm_indexer_forward

        def capture(*args, _original=original, _layer=int(module.layer_idx), **kwargs):
            topk = _original(*args, **kwargs)
            phase = state["phase"]
            if phase is not None and topk is not None:
                x = args[0]
                q_resid = args[1]
                state["records"].setdefault((phase, _layer), []).append(
                    {
                        "topk": topk.detach().to(dtype=torch.int32, device="cpu").clone(),
                        "x0": x[:, :1].detach().float().cpu().clone(),
                        "q_resid0": q_resid[:, :1].detach().float().cpu().clone(),
                    }
                )
            return topk

        module._glm_indexer_forward = capture
    return state


def _print_topk_capture(state, window_size, layers):
    for layer in sorted(layers):
        oracle = state["records"].get(("oracle", layer), [])
        verify = state["records"].get((f"verify_{window_size}", layer), [])
        if not oracle or not verify:
            print(
                f"[S={window_size} topk L{layer}] missing "
                f"oracle_calls={len(oracle)} verify_calls={len(verify)}"
            )
            continue
        oracle_topk = oracle[0]["topk"]
        verify_topk = verify[0]["topk"]
        oracle_row = set(oracle_topk[0].tolist())
        verify_row = set(verify_topk[0].tolist())
        x_delta = (verify[0]["x0"] - oracle[0]["x0"]).abs()
        q_delta = (verify[0]["q_resid0"] - oracle[0]["q_resid0"]).abs()
        print(
            f"[S={window_size} topk L{layer}] row0_overlap="
            f"{len(oracle_row & verify_row)}/{len(oracle_row)} "
            f"oracle_shape={tuple(oracle_topk.shape)} "
            f"verify_shape={tuple(verify_topk.shape)} "
            f"x0_max={x_delta.max().item():.6g} x0_mean={x_delta.mean().item():.6g} "
            f"q0_max={q_delta.max().item():.6g} q0_mean={q_delta.mean().item():.6g}"
        )


def _time_verify_windows(
    model,
    cache,
    block_table,
    cache_position,
    window_ids,
    window_size,
    export_layers,
    n_warm,
    n_meas,
    record_regions=False,
):
    timings = []
    if record_regions:
        _rp._REGION_EVENTS.clear()
    for iteration in range(n_warm + n_meas):
        params = _verify_params(
            cache, block_table, cache_position, window_size, export_layers
        )
        cuda_sync_active()
        if record_regions and iteration >= n_warm:
            _rp._REGION_RECORDING = True
        start = time.perf_counter()
        try:
            model.forward(input_ids=window_ids, params=params)
            cuda_sync_active()
        finally:
            _rp._REGION_RECORDING = False
        elapsed = (time.perf_counter() - start) * 1000.0
        _rewind_glm(model, window_size)
        if iteration >= n_warm:
            timings.append(elapsed)
    return timings


def _run_verify_arm(
    model,
    cache,
    block_table,
    cache_position,
    window_ids,
    window_size,
    export_layers,
    prefix_indexer_lengths,
    prefix_pages,
    seq,
    n_warm,
    n_meas,
    env,
    moe_f_threshold=None,
):
    with _temporary_env(env), _temporary_moe_f_threshold(model, moe_f_threshold):
        params = _verify_params(
            cache, block_table, cache_position, window_size, export_layers
        )
        logits = model.forward(input_ids=window_ids, params=params)
        cuda_sync_active()
        logits_cpu = logits.detach().float().cpu()
        exported = params.get("export_states", [])
        end_lengths = _indexer_lengths(model)
        _rewind_glm(model, window_size)
        rewind_lengths = _indexer_lengths(model)
        timings = _time_verify_windows(
            model,
            cache,
            block_table,
            cache_position,
            window_ids,
            window_size,
            export_layers,
            n_warm,
            n_meas,
        )

    growth_ok = all(
        end_lengths.get(layer) == length + window_size
        for layer, length in prefix_indexer_lengths.items()
    )
    rewind_ok = (
        rewind_lengths == prefix_indexer_lengths
        and _indexer_lengths(model) == prefix_indexer_lengths
        and _logical_page_lengths(seq) == prefix_pages
    )
    export_ok = not export_layers or len(exported) == len(DFLASH_EXPORT_LAYERS)
    return {
        "logits": logits_cpu,
        "timings": timings,
        "growth_ok": growth_ok,
        "rewind_ok": rewind_ok,
        "export_ok": export_ok,
    }


def _print_region_summary(window_size, n_meas):
    rows = []
    for name, entries in _rp._REGION_EVENTS.items():
        total_ms = sum(entry[0].elapsed_time(entry[1]) for entry in entries)
        rows.append((total_ms / n_meas, name, len(entries)))
    print(f"[S={window_size} regions] top per-window CUDA-event totals")
    for per_window, name, count in sorted(rows, reverse=True)[:30]:
        print(
            f"[S={window_size} region] {name} count={count} "
            f"ms_per_window={per_window:.3f}"
        )


def _run_sequential_oracle(model, cache, block_table, cache_position, current_id, window_size):
    logits = []
    tokens = []
    input_id = current_id
    first_done = None
    for offset in range(window_size):
        params = _forward_params(cache, block_table, cache_position + offset)
        row_logits = model.forward(input_ids=input_id, params=params)
        if first_done is None:
            cuda_sync_active()
            first_done = time.perf_counter()
        logits.append(row_logits.detach().float().cpu())
        input_id = row_logits.argmax(dim=-1).to(dtype=torch.long, device="cpu")
        tokens.append(int(input_id.item()))
    cuda_sync_active()
    return torch.cat(logits, dim=1), tokens, first_done


def _verify_params(cache, block_table, cache_position, window_size, export_layers):
    params = _forward_params(cache, block_table, cache_position)
    offsets = torch.arange(window_size, dtype=torch.int32).view(1, -1)
    positions = params["cache_seqlens"].view(-1, 1) + offsets
    params.update({
        "glm_forward_mode": "target_verify",
        "glm_verify_num_tokens": window_size,
        "glm_verify_cache_locs": positions.clone(),
        "glm_verify_positions": positions.clone(),
        "glm_verify_allow_mask": None,
        "glm_capture_hidden": True,
    })
    if export_layers:
        params["export_state_layers"] = set(export_layers)
    return params


def _compare_logits(oracle, candidate, topk):
    oracle_top = oracle.topk(topk, dim=-1).indices
    candidate_top = candidate.topk(topk, dim=-1).indices
    overlaps = []
    for row in range(oracle.shape[1]):
        expected = set(oracle_top[0, row].tolist())
        actual = set(candidate_top[0, row].tolist())
        overlaps.append(len(expected & actual))
    oracle_argmax = oracle.argmax(dim=-1)
    candidate_argmax = candidate.argmax(dim=-1)
    delta = (candidate - oracle).abs()
    return {
        "top1_agree": float((oracle_argmax == candidate_argmax).float().mean().item()),
        "topk_mean_overlap": sum(overlaps) / len(overlaps),
        "topk_min_overlap": min(overlaps),
        "topk_overlaps": overlaps,
        "max_abs_logit": float(delta.max().item()),
        "mean_abs_logit": float(delta.mean().item()),
        "row_max_abs_logit": delta.amax(dim=-1).reshape(-1).tolist(),
        "oracle_argmax": oracle_argmax.reshape(-1).tolist(),
        "candidate_argmax": candidate_argmax.reshape(-1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_dir", default=FULL_QUANT)
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--window_size", type=int, default=None,
                        help="Single window size (compatibility alias).")
    parser.add_argument("--window_sizes", default="16",
                        help="Comma-separated verifier sizes, e.g. 2,4,8,16.")
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--n_warm", type=int, default=3)
    parser.add_argument("--n_meas", type=int, default=6)
    parser.add_argument("--max_chunk", type=int, default=2048)
    parser.add_argument("--reserve", default="16,16,5,2,2")
    parser.add_argument("--placement_yaml", default="")
    parser.add_argument("--tensor_p", action="store_true")
    parser.add_argument("--natural_text", action="store_true")
    parser.add_argument("--parity_mode", choices=("strict", "report"), default="strict",
                        help="Strict makes parity a hard gate; report treats it as a numeric envelope.")
    parser.add_argument("--cost_limit_ms", type=float, default=140.0)
    parser.add_argument("--enforce_cost", action="store_true",
                        help="Return exit code 4 when a window exceeds --cost_limit_ms.")
    parser.add_argument("--capture_topk_layers", default="",
                        help="Comma-separated full-indexer layers for oracle/verify row-0 overlap.")
    parser.add_argument("--record_regions", action="store_true",
                        help="Profile measured verifier calls; requires GLM_PROFILE_REGIONS=1 at launch.")
    parser.add_argument("--compare_no_export", action="store_true",
                        help="Also time the same window without DFlash state exports.")
    parser.add_argument(
        "--verifier_lever_ab",
        action="store_true",
        help=(
            "Time ungrouped+legacy, grouped+legacy, and grouped+chunked-fused "
            "arms against one loaded/prefilled target."
        ),
    )
    parser.add_argument(
        "--no_export_states",
        action="store_true",
        help="Omit five DFlash target snapshots (use only for minimodel parity).",
    )
    args = parser.parse_args()

    window_sizes = (
        [args.window_size]
        if args.window_size is not None
        else _parse_window_sizes(args.window_sizes)
    )
    if any(size < 2 for size in window_sizes):
        raise ValueError("window sizes must be at least 2")
    max_window_size = max(window_sizes)
    if args.topk < 1:
        raise ValueError("--topk must be positive")
    if os.environ.get("GLM_MTP_TV_GRAPH", "0") != "0":
        raise RuntimeError("initial DFlash gate requires GLM_MTP_TV_GRAPH=0")
    if args.record_regions and not _rp._REGION_TIMING:
        raise RuntimeError("--record_regions requires GLM_PROFILE_REGIONS=1 before process start")
    if (
        args.verifier_lever_ab
        and os.environ.get("GLM_MTP_VERIFY_MOE_TEMP_ROWS", "128") != "128"
    ):
        raise RuntimeError("--verifier_lever_ab requires 128-row verifier MoE workspaces")
    capture_topk_layers = {
        int(value.strip())
        for value in args.capture_topk_layers.split(",")
        if value.strip()
    }

    reserve = parse_reserve(args.reserve)
    cache_size = round_page(args.length + max_window_size + 512)
    print("=" * 88)
    print("GLM DFlash-shaped target verifier gate")
    print(f"model={args.model_dir}")
    print(
        f"length={args.length} windows={window_sizes} topk={args.topk} "
        f"n_warm/n_meas={args.n_warm}/{args.n_meas} max_chunk={args.max_chunk} "
        f"parity_mode={args.parity_mode} cost_limit_ms={args.cost_limit_ms}"
    )
    print(
        f"cache_size={cache_size} reserve={reserve} "
        f"placement={args.placement_yaml or 'single/autosplit'} tensor_p={args.tensor_p}"
    )
    print(
        "flags="
        + " ".join(
            f"{name}={os.environ.get(name, '<unset>')}"
            for name in NUMERIC_STACK_FLAGS
        )
    )
    for device_idx in range(torch.cuda.device_count()):
        print(f"cuda:{device_idx}={torch.cuda.get_device_name(device_idx)}")
    print("=" * 88, flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    load_start = time.perf_counter()
    if args.placement_yaml:
        model.load(
            progressbar=True,
            autosplit_no_forward=True,
            reserve_per_device=reserve,
            segment_topology_yaml=args.placement_yaml,
            tensor_p=args.tensor_p,
        )
    else:
        model.load(progressbar=True, autosplit_no_forward=True, reserve_per_device=reserve)
    print(f"[load] {time.perf_counter() - load_start:.1f}s devices={model.active_devices}")

    tokenizer = Tokenizer.from_config(config)
    mlas = [module for module in model if isinstance(module, MLA)]
    set_sparse_config(mlas, True)
    topk_capture = _install_topk_capture(model, capture_topk_layers)
    input_ids = build_input_ids(tokenizer, model, args.length, args.natural_text)
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
    )
    generator.enqueue(
        Job(
            input_ids=input_ids,
            max_new_tokens=max_window_size + 1,
            sampler=GreedySampler(),
            use_prompt_cache=False,
        )
    )
    start_results = []
    generator.iterate_start_jobs(start_results)
    job = generator.active_jobs[0]

    cuda_sync_active()
    prefill_start = time.perf_counter()
    while not job.is_prefill_done():
        job.prefill([])
    prefill_done = time.perf_counter()

    seq = job.sequences[0]
    cache_position = int(seq.kv_position)
    block_table = seq.block_index_tensor
    current_id = input_ids[:, -1:].contiguous()
    prefix_indexer_lengths = _indexer_lengths(model)
    prefix_pages = _logical_page_lengths(seq)
    gather_min_ctx = int(os.environ.get("GLM_DSA_GATHER_MIN_CTX", "0") or "0")
    crosses_gather_boundary = (
        gather_min_ctx > 0
        and cache_position < gather_min_ctx <= cache_position + max_window_size
    )
    print(
        f"[prefill] cached={cache_position} wall={prefill_done - prefill_start:.3f}s "
        f"tok_s={cache_position / (prefill_done - prefill_start):.1f}"
    )
    print(
        f"[prefix] pages_tail={prefix_pages[-3:]} "
        f"indexer_len_range={min(prefix_indexer_lengths.values(), default=-1)}.."
        f"{max(prefix_indexer_lengths.values(), default=-1)} "
        f"crosses_gather_boundary={crosses_gather_boundary}"
    )

    topk_capture["phase"] = "oracle" if capture_topk_layers else None
    oracle_logits, oracle_tokens, first_done = _run_sequential_oracle(
        model,
        cache,
        block_table,
        cache_position,
        current_id,
        max_window_size,
    )
    topk_capture["phase"] = None
    ttft = first_done - prefill_start
    print(
        f"[ttft] {ttft * 1000.0:.1f} ms prefill_tok_s={args.length / ttft:.1f} "
        f"oracle_tokens={oracle_tokens}"
    )
    sequential_end_lengths = _indexer_lengths(model)
    _rewind_glm(model, max_window_size)
    sequential_rewind_lengths = _indexer_lengths(model)

    export_layers = set() if args.no_export_states else DFLASH_EXPORT_LAYERS
    sequential_growth_ok = all(
        sequential_end_lengths.get(layer) == length + max_window_size
        for layer, length in prefix_indexer_lengths.items()
    )
    sequential_rewind_ok = sequential_rewind_lengths == prefix_indexer_lengths
    contract_failed = not (sequential_growth_ok and sequential_rewind_ok)
    parity_failed = False
    lever_parity_failed = False
    cost_failed = False

    for window_size in window_sizes:
        print(f"\n=== S={window_size} ({window_size - 1} drafts) ===")
        window_ids = torch.tensor(
            [[int(current_id.item()), *oracle_tokens[:window_size - 1]]],
            dtype=torch.long,
        )
        verify_params = _verify_params(
            cache, block_table, cache_position, window_size, export_layers
        )
        topk_capture["phase"] = f"verify_{window_size}" if capture_topk_layers else None
        combined_env = (
            {
                "GLM_MTP_VERIFY_MOE_BATCH": "1",
                "GLM_MTP_TV_INDEXER_SCORE_KERNEL": "1",
                "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS": "1",
            }
            if args.verifier_lever_ab
            else {}
        )
        combined_moe_f_threshold = max_window_size + 1 if args.verifier_lever_ab else None
        with _temporary_env(combined_env), _temporary_moe_f_threshold(
            model, combined_moe_f_threshold
        ):
            candidate_logits = model.forward(input_ids=window_ids, params=verify_params)
            cuda_sync_active()
        topk_capture["phase"] = None
        candidate_logits_cpu = candidate_logits.detach().float().cpu()
        exported = verify_params.get("export_states", [])
        verify_end_lengths = _indexer_lengths(model)
        _rewind_glm(model, window_size)
        verify_rewind_lengths = _indexer_lengths(model)

        metrics = _compare_logits(
            oracle_logits[:, :window_size], candidate_logits_cpu, args.topk
        )
        explicit = torch.arange(
            cache_position, cache_position + window_size, dtype=torch.int32
        ).view(1, -1)
        explicit_ok = (
            torch.equal(verify_params["glm_verify_cache_locs"], explicit)
            and torch.equal(verify_params["glm_verify_positions"], explicit)
        )
        rewind_ok = (
            verify_rewind_lengths == prefix_indexer_lengths
            and _logical_page_lengths(seq) == prefix_pages
        )
        growth_ok = all(
            verify_end_lengths.get(layer) == length + window_size
            for layer, length in prefix_indexer_lengths.items()
        )
        parity_ok = (
            metrics["top1_agree"] == 1.0
            and metrics["topk_mean_overlap"] >= args.topk * 0.9
            and metrics["topk_min_overlap"] >= args.topk * 0.75
        )
        export_ok = args.no_export_states or len(exported) == len(DFLASH_EXPORT_LAYERS)

        print(
            f"[S={window_size} parity] top1={metrics['top1_agree']:.3f} "
            f"top{args.topk}_mean={metrics['topk_mean_overlap']:.2f}/{args.topk} "
            f"min={metrics['topk_min_overlap']}/{args.topk} "
            f"max_abs={metrics['max_abs_logit']:.6g} "
            f"mean_abs={metrics['mean_abs_logit']:.6g}"
        )
        print(f"[S={window_size} parity] overlaps={metrics['topk_overlaps']}")
        print(f"[S={window_size} parity] row_max_abs={metrics['row_max_abs_logit']}")
        print(f"[S={window_size} parity] oracle_argmax={metrics['oracle_argmax']}")
        print(f"[S={window_size} parity] verify_argmax={metrics['candidate_argmax']}")
        _print_topk_capture(topk_capture, window_size, capture_topk_layers)
        print(
            f"[S={window_size} contract] explicit={explicit_ok} growth={growth_ok} "
            f"rewind={rewind_ok} exported_states={len(exported)} export_ok={export_ok}"
        )

        with _temporary_env(combined_env), _temporary_moe_f_threshold(
            model, combined_moe_f_threshold
        ):
            timings = _time_verify_windows(
                model,
                cache,
                block_table,
                cache_position,
                window_ids,
                window_size,
                export_layers,
                args.n_warm,
                args.n_meas,
            )
        timing_rewind_ok = _indexer_lengths(model) == prefix_indexer_lengths
        mean_ms = sum(timings) / len(timings)
        cost_ok = mean_ms <= args.cost_limit_ms
        contract_ok = (
            explicit_ok and growth_ok and rewind_ok and export_ok and timing_rewind_ok
        )
        print(
            f"[S={window_size} timing] mean={mean_ms:.3f} ms "
            f"min={min(timings):.3f} max={max(timings):.3f} "
            f"n={len(timings)} rewind={timing_rewind_ok}"
        )
        print(
            f"[S={window_size} gate] contract={'PASS' if contract_ok else 'FAIL'} "
            f"parity={'PASS' if parity_ok else 'FAIL'} mode={args.parity_mode} "
            f"cost={'PASS' if cost_ok else 'FAIL'} limit_ms={args.cost_limit_ms}"
        )
        if args.verifier_lever_ab:
            extra_arms = {}
            for arm_name, arm_env in (
                (
                    "current_fused_legacy",
                    {
                        "GLM_MTP_VERIFY_MOE_BATCH": "0",
                        "GLM_MTP_TV_INDEXER_SCORE_KERNEL": "1",
                        "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS": "0",
                    },
                ),
                (
                    "ungrouped_legacy",
                    {
                        "GLM_MTP_VERIFY_MOE_BATCH": "0",
                        "GLM_MTP_TV_INDEXER_SCORE_KERNEL": "1",
                        "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS": "0",
                    },
                ),
                (
                    "grouped_legacy",
                    {
                        "GLM_MTP_VERIFY_MOE_BATCH": "1",
                        "GLM_MTP_TV_INDEXER_SCORE_KERNEL": "1",
                        "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS": "0",
                    },
                ),
                (
                    "current_fused_chunked",
                    {
                        "GLM_MTP_VERIFY_MOE_BATCH": "0",
                        "GLM_MTP_TV_INDEXER_SCORE_KERNEL": "1",
                        "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS": "1",
                    },
                ),
            ):
                moe_f_threshold = (
                    4 if arm_name.startswith("current_fused") else max_window_size + 1
                )
                arm = _run_verify_arm(
                    model,
                    cache,
                    block_table,
                    cache_position,
                    window_ids,
                    window_size,
                    export_layers,
                    prefix_indexer_lengths,
                    prefix_pages,
                    seq,
                    args.n_warm,
                    args.n_meas,
                    arm_env,
                    moe_f_threshold,
                )
                extra_arms[arm_name] = arm
                arm_metrics = _compare_logits(
                    oracle_logits[:, :window_size], arm["logits"], args.topk
                )
                arm_mean = sum(arm["timings"]) / len(arm["timings"])
                arm_contract_ok = (
                    arm["growth_ok"] and arm["rewind_ok"] and arm["export_ok"]
                )
                arm_parity_ok = (
                    arm_metrics["top1_agree"] == 1.0
                    and arm_metrics["topk_mean_overlap"] >= args.topk * 0.9
                    and arm_metrics["topk_min_overlap"] >= args.topk * 0.75
                )
                print(
                    f"[S={window_size} arm={arm_name}] mean={arm_mean:.3f} ms "
                    f"min={min(arm['timings']):.3f} max={max(arm['timings']):.3f} "
                    f"contract={'PASS' if arm_contract_ok else 'FAIL'} "
                    f"oracle_parity={'PASS' if arm_parity_ok else 'FAIL'}"
                )
                contract_failed |= not arm_contract_ok
                parity_failed |= args.parity_mode == "strict" and not arm_parity_ok

            ungrouped = extra_arms["ungrouped_legacy"]
            grouped = extra_arms["grouped_legacy"]
            current_legacy = extra_arms["current_fused_legacy"]
            current_chunked = extra_arms["current_fused_chunked"]
            grouped_exact = torch.equal(ungrouped["logits"], grouped["logits"])
            grouped_max_abs = (
                grouped["logits"] - ungrouped["logits"]
            ).abs().max().item()
            combined_max_abs = (
                candidate_logits_cpu - grouped["logits"]
            ).abs().max().item()
            ungrouped_mean = sum(ungrouped["timings"]) / len(ungrouped["timings"])
            grouped_mean = sum(grouped["timings"]) / len(grouped["timings"])
            current_legacy_mean = (
                sum(current_legacy["timings"]) / len(current_legacy["timings"])
            )
            current_chunked_mean = (
                sum(current_chunked["timings"]) / len(current_chunked["timings"])
            )
            v1_saving = ungrouped_mean - grouped_mean
            v2_saving = grouped_mean - mean_ms
            v1_state = (
                "PASS"
                if v1_saving >= 15.0
                else "CONTINUE" if v1_saving >= 5.0 else "KILL"
            )
            v2_state = (
                "PASS"
                if v2_saving >= 10.0
                else "CONTINUE" if v2_saving >= 5.0 else "KILL"
            )
            print(
                f"[S={window_size} lever parity] grouped_vs_ungrouped_exact="
                f"{grouped_exact} max_abs={grouped_max_abs:.6g} "
                f"combined_vs_grouped_legacy_max_abs={combined_max_abs:.6g}"
            )
            print(
                f"[S={window_size} lever savings] V1={v1_saving:+.3f} ms "
                f"status={v1_state} V2={v2_saving:+.3f} ms status={v2_state} "
                f"combined={ungrouped_mean - mean_ms:+.3f} ms"
            )
            print(
                f"[S={window_size} honest-current savings] "
                f"V2={current_legacy_mean - current_chunked_mean:+.3f} ms "
                f"V1_after_V2={current_chunked_mean - mean_ms:+.3f} ms "
                f"combined_vs_threshold4_legacy="
                f"{current_legacy_mean - mean_ms:+.3f} ms"
            )
            lever_parity_failed |= not grouped_exact
        if args.compare_no_export:
            no_export_timings = _time_verify_windows(
                model,
                cache,
                block_table,
                cache_position,
                window_ids,
                window_size,
                set(),
                args.n_warm,
                args.n_meas,
            )
            no_export_mean = sum(no_export_timings) / len(no_export_timings)
            print(
                f"[S={window_size} no_export] mean={no_export_mean:.3f} ms "
                f"min={min(no_export_timings):.3f} max={max(no_export_timings):.3f} "
                f"delta_vs_export={mean_ms - no_export_mean:+.3f} ms"
            )
        if args.record_regions:
            profiled_timings = _time_verify_windows(
                model,
                cache,
                block_table,
                cache_position,
                window_ids,
                window_size,
                export_layers,
                args.n_warm,
                args.n_meas,
                record_regions=True,
            )
            print(
                f"[S={window_size} profiled] mean={sum(profiled_timings) / len(profiled_timings):.3f} ms"
            )
            _print_region_summary(window_size, args.n_meas)
        contract_failed |= not contract_ok
        parity_failed |= args.parity_mode == "strict" and not parity_ok
        cost_failed |= args.enforce_cost and not cost_ok

    if contract_failed:
        raise SystemExit(2)
    if parity_failed:
        raise SystemExit(3)
    if cost_failed:
        raise SystemExit(4)
    if lever_parity_failed:
        raise SystemExit(5)


if __name__ == "__main__":
    main()
