"""Exact eager-vs-graph parity gate for GLM MTP depth-3 target verify.

The probe prefills the target once, then replays the same teacher-forced S=4
verify windows from that exact cache state. A mixed advance schedule exercises
speculative rejection, stale-row overwrite, changing cache positions, graph
capture, and pure graph reuse without introducing target-prefill nondeterminism
between arms.

This is a correctness diagnostic. It copies internal state to CPU after every
window and must not be used for throughput measurements.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.modules.mla import MLA
from GLM.quality_gate_r2 import (
    configure_sparse_modules,
    load_corpus_ids,
    make_block_table,
    prefill_teacher_context,
    reset_runtime_state,
    round_page,
)


DEFAULT_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
DEFAULT_PLACEMENT = Path("GLM/glm5_2_placement_8gpu_3bpw_64k.yaml")
WINDOW_SIZE = 4


def parse_reserve(raw: str) -> list[float]:
    return [float(value) for value in raw.split(",")]


def parse_advances(raw: str) -> list[int]:
    advances = [int(value.strip()) for value in raw.split(",")]
    if not advances or any(value < 1 or value > WINDOW_SIZE for value in advances):
        raise ValueError("advances must be comma-separated values in 1..4")
    return advances


def sync_visible_devices() -> None:
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def clear_graph_state(model: Model) -> None:
    for name in list(vars(model)):
        if name.startswith("_ls_graph_") or name.startswith("_tv_graph_"):
            delattr(model, name)


def reset_graph_counters(model: Model) -> None:
    model._seg_graph_debug_counts = {}
    model._tv_graph_debug_counts = {}


def install_topk_capture(model: Model) -> dict:
    """Retain replay-updated ordered top-k from every full indexer layer."""
    state = {"latest": {}, "calls": {}}
    for module in model:
        if not isinstance(module, MLA) or module.glm_indexer_wq_b is None:
            continue
        original = module._glm_indexer_forward
        layer = int(module.layer_idx)

        def capture(*args, _original=original, _layer=layer, **kwargs):
            topk = _original(*args, **kwargs)
            if topk is not None:
                buffer = state["latest"].get(_layer)
                if (
                    buffer is None
                    or buffer.shape != topk.shape
                    or buffer.dtype != topk.dtype
                    or buffer.device != topk.device
                ):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            f"top-k diagnostic buffer for layer {_layer} "
                            "was not preallocated before CUDA capture"
                        )
                    buffer = torch.empty_like(topk)
                    state["latest"][_layer] = buffer
                buffer.copy_(topk)
                state["calls"][_layer] = state["calls"].get(_layer, 0) + 1
            return topk

        module._glm_indexer_forward = capture
    return state


def reset_topk_capture(state: dict) -> None:
    state["calls"].clear()
    for tensor in state["latest"].values():
        tensor.fill_(-1)


def install_layer_capture(model: Model) -> dict:
    """Copy every transformer-block output into a replay-updated buffer."""
    from exllamav3.modules.transformer import TransformerBlock

    state = {"latest": {}}
    for module in model:
        if not isinstance(module, TransformerBlock):
            continue
        original = module.forward
        layer = int(module.layer_idx)

        def capture(*args, _original=original, _layer=layer, **kwargs):
            output = _original(*args, **kwargs)
            if not isinstance(output, torch.Tensor):
                return output
            buffer = state["latest"].get(_layer)
            if (
                buffer is None
                or buffer.shape != output.shape
                or buffer.dtype != output.dtype
                or buffer.device != output.device
            ):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        f"layer trace buffer for layer {_layer} "
                        "was not preallocated before CUDA capture"
                    )
                buffer = torch.empty_like(output)
                state["latest"][_layer] = buffer
            buffer.copy_(output)
            return output

        module.forward = capture
    return state


def reset_layer_capture(state: dict) -> None:
    for tensor in state["latest"].values():
        tensor.fill_(float("nan"))


def snapshot_layer_capture(state: dict) -> dict:
    return {
        str(layer): tensor.detach().cpu().clone()
        for layer, tensor in state["latest"].items()
    }


def logical_cache_rows(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    start: int,
    count: int,
) -> torch.Tensor:
    positions = torch.arange(start, start + count, device=cache.device, dtype=torch.long)
    page_offsets = torch.div(positions, 256, rounding_mode="floor")
    token_offsets = positions - page_offsets * 256
    pages = block_table[0].to(cache.device, dtype=torch.long).index_select(0, page_offsets)
    return cache[pages, token_offsets].detach().cpu().clone()


@torch.inference_mode()
def poison_cache_tail(
    model: Model,
    block_table: torch.Tensor,
    start: int,
    count: int,
) -> None:
    """Poison every writable cache tail so stale rows cannot pass parity."""
    for module in model:
        if not isinstance(module, MLA):
            continue
        if module.cache_layers and module.cache_layers[0].k is not None:
            cache = module.cache_layers[0].k
            positions = torch.arange(
                start, start + count, device=cache.device, dtype=torch.long
            )
            page_offsets = torch.div(positions, 256, rounding_mode="floor")
            token_offsets = positions - page_offsets * 256
            pages = block_table[0].to(cache.device, dtype=torch.long).index_select(
                0, page_offsets
            )
            physical = pages * 256 + token_offsets
            cache.view(-1, *cache.shape[2:]).index_fill_(
                0, physical, float("nan")
            )
        idx_cache = getattr(module, "_glm_idx_kcache", None)
        if idx_cache is not None:
            idx_cache[start:start + count].fill_(float("nan"))
        b12x_cache = getattr(module, "_b12x_cache", None)
        if b12x_cache is not None:
            b12x_cache[start:start + count].fill_(0xA5)
        contig_cache = getattr(module, "_latent_contig_cache", None)
        if contig_cache is not None:
            contig_cache[start:start + count].fill_(float("nan"))
    sync_visible_devices()


def snapshot_window_state(
    model: Model,
    block_table: torch.Tensor,
    topk_state: dict,
    start: int,
) -> dict:
    layers = {}
    for module in model:
        if not isinstance(module, MLA):
            continue
        record = {
            "idx_len": int(getattr(module, "_glm_idx_kcache_len", 0)),
            "idx_cached_pos": int(getattr(module, "_glm_idx_cached_topk_pos", -1)),
        }
        if module.cache_layers and module.cache_layers[0].k is not None:
            record["latent"] = logical_cache_rows(
                module.cache_layers[0].k, block_table, start, WINDOW_SIZE
            )
        idx_cache = getattr(module, "_glm_idx_kcache", None)
        if idx_cache is not None:
            record["indexer"] = idx_cache[
                start:start + WINDOW_SIZE
            ].detach().cpu().clone()
        b12x_cache = getattr(module, "_b12x_cache", None)
        if b12x_cache is not None:
            record["b12x"] = b12x_cache[
                start:start + WINDOW_SIZE
            ].detach().cpu().clone()
        contig_cache = getattr(module, "_latent_contig_cache", None)
        if contig_cache is not None:
            record["contig"] = contig_cache[
                start:start + WINDOW_SIZE
            ].detach().cpu().clone()
        topk = topk_state["latest"].get(int(module.layer_idx))
        if topk is not None:
            record["topk"] = topk.detach().to(dtype=torch.int32, device="cpu").clone()
        layers[str(module.layer_idx)] = record
    return layers


def rewind_glm(model: Model, num_tokens: int) -> None:
    if num_tokens <= 0:
        return
    for module in model:
        rewind = getattr(module, "rewind_speculative", None)
        if rewind is not None:
            rewind(num_tokens)


def snapshot_rewind_state(model: Model) -> dict:
    return {
        str(module.layer_idx): {
            "idx_len": int(getattr(module, "_glm_idx_kcache_len", 0)),
            "idx_cached_pos": int(getattr(module, "_glm_idx_cached_topk_pos", -1)),
            "gather_cached_L": int(getattr(module, "_glm_gather_cached_L", -1)),
        }
        for module in model
        if isinstance(module, MLA)
    }


def tensor_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    metrics = {
        "same_shape": reference.shape == candidate.shape,
        "exact": False,
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
    }
    if reference.shape != candidate.shape:
        return metrics
    metrics["exact"] = torch.equal(reference, candidate)
    if reference.numel() and reference.is_floating_point():
        delta = (reference.float() - candidate.float()).abs()
        metrics["max_abs"] = float(delta.max().item())
        metrics["mean_abs"] = float(delta.mean().item())
    if reference.ndim == 2 and reference.dtype in (
        torch.int32,
        torch.int64,
        torch.long,
    ):
        metrics["ordered_exact"] = metrics["exact"]
        metrics["set_exact"] = torch.equal(
            reference.sort(dim=-1).values,
            candidate.sort(dim=-1).values,
        )
    return metrics


def compare_nested(reference, candidate, path: str, failures: list, counts: dict) -> None:
    if isinstance(reference, torch.Tensor) and isinstance(candidate, torch.Tensor):
        metrics = tensor_metrics(reference, candidate)
        counts["tensors"] += 1
        if metrics["exact"]:
            counts["exact_tensors"] += 1
        elif len(failures) < 32:
            failures.append({"path": path, **metrics})
        return
    if isinstance(reference, dict) and isinstance(candidate, dict):
        keys = sorted(
            set(reference) | set(candidate),
            key=lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value)),
        )
        for key in keys:
            child = f"{path}.{key}" if path else str(key)
            if key not in reference or key not in candidate:
                counts["values"] += 1
                if len(failures) < 32:
                    failures.append({"path": child, "reason": "missing"})
                continue
            compare_nested(reference[key], candidate[key], child, failures, counts)
        return
    if isinstance(reference, (list, tuple)) and isinstance(candidate, (list, tuple)):
        if len(reference) != len(candidate):
            counts["values"] += 1
            if len(failures) < 32:
                failures.append({
                    "path": path,
                    "reason": "length_mismatch",
                    "reference": len(reference),
                    "candidate": len(candidate),
                })
            return
        for index, (reference_item, candidate_item) in enumerate(zip(reference, candidate)):
            compare_nested(
                reference_item,
                candidate_item,
                f"{path}[{index}]",
                failures,
                counts,
            )
        return
    counts["values"] += 1
    if reference == candidate:
        counts["exact_values"] += 1
    elif len(failures) < 32:
        failures.append({
            "path": path,
            "reason": "value_mismatch",
            "reference": reference,
            "candidate": candidate,
        })


def compare_branches(reference: dict, candidate: dict) -> dict:
    failures = []
    counts = {"tensors": 0, "exact_tensors": 0, "values": 0, "exact_values": 0}
    compare_nested(
        reference["windows"], candidate["windows"], "windows", failures, counts
    )
    return {"passed": not failures, **counts, "first_failures": failures}


def graph_counters(model: Model) -> dict:
    return {
        "segment": dict(getattr(model, "_seg_graph_debug_counts", {})),
        "target_verify": dict(getattr(model, "_tv_graph_debug_counts", {})),
    }


def expected_segment_devices(model: Model) -> list[int]:
    from exllamav3.modules.transformer import TransformerBlock

    return sorted({
        int(module.device.index)
        for module in model
        if isinstance(module, TransformerBlock) and module.device.type == "cuda"
    })


def expected_full_indexer_layers(model: Model) -> list[int]:
    return sorted({
        int(module.layer_idx)
        for module in model
        if isinstance(module, MLA) and module.glm_indexer_wq_b is not None
    })


def validate_graph_engagement(
    route: str,
    capture_counters: dict,
    replay_counters: dict,
    expected_devices: list[int],
) -> dict:
    if route == "eager":
        return {"passed": True, "capture": capture_counters, "replay": replay_counters}
    capture = capture_counters.get("segment", {})
    replay = replay_counters.get("segment", {})
    capture_ok = all(int(capture.get(device, (0, 0))[0]) >= 1 for device in expected_devices)
    replay_ok = all(int(replay.get(device, (0, 0))[1]) >= 1 for device in expected_devices)
    return {
        "passed": capture_ok and replay_ok,
        "expected_devices": expected_devices,
        "capture": capture_counters,
        "replay": replay_counters,
        "capture_ok": capture_ok,
        "replay_ok": replay_ok,
    }


def validate_topk_coverage(branches: dict, expected_layers: list[int]) -> dict:
    result = {}
    for name, branch in branches.items():
        missing = branch["topk_missing_windows"]
        result[name] = {
            "passed": not missing,
            "expected_layers": expected_layers,
            "calls": branch["topk_capture_calls"],
            "missing_windows": missing,
        }
    return {"passed": all(item["passed"] for item in result.values()), "branches": result}


def configure_route(route: str) -> None:
    os.environ["GLM_MTP_TV_GRAPH"] = "0"
    os.environ["GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH"] = "1" if route == "full" else "0"
    os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1" if route == "full" else "0"
    os.environ["GLM_IDX_TOPK_CAPTURE_TORCH"] = "1"
    os.environ["GLM_MTP_TV_EXTEND"] = "1"
    os.environ["GLM_MTP_TV_INDEXER_FULL_SCORE"] = "1"
    os.environ["GLM_MTP_TV_INDEXER_SCORE_KERNEL"] = "1"
    os.environ["GLM_MTP_VERIFY_MOE_BATCH"] = "1"
    os.environ["GLM_MTP_VERIFY_MOE_BATCH_CAPTURE"] = "1"
    os.environ["GLM_DECODE_SEGMENT_GRAPH_DEBUG"] = "1"


@torch.inference_mode()
def run_branch(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    corpus_ids: torch.Tensor,
    prefix_length: int,
    windows: int,
    advances: list[int],
    route: str,
    topk_state: dict,
    layer_state: dict,
    expected_topk_layers: list[int],
    clear_graphs: bool,
) -> dict:
    configure_route(route)
    if clear_graphs:
        clear_graph_state(model)
    reset_graph_counters(model)
    reset_topk_capture(topk_state)
    reset_layer_capture(layer_state)
    target_norm = model.modules[model.logit_layer_idx - 1]
    position = prefix_length
    records = []

    for window in range(windows):
        input_ids = corpus_ids[position:position + WINDOW_SIZE].view(1, WINDOW_SIZE)
        offsets = torch.arange(WINDOW_SIZE, dtype=torch.int32).view(1, -1)
        positions = torch.tensor([[position]], dtype=torch.int32) + offsets
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([position], dtype=torch.int32),
            "glm_forward_mode": "target_verify",
            "glm_verify_num_tokens": WINDOW_SIZE,
            "glm_verify_cache_locs": positions.clone(),
            "glm_verify_positions": positions.clone(),
            "glm_verify_allow_mask": None,
            "glm_capture_hidden": True,
            "export_state_norm_keys": {target_norm.key},
        }
        apply_minimax_m3_env_params(params)
        logits = model.forward(input_ids=input_ids, params=params)
        sync_visible_devices()
        missing_topk = [
            layer
            for layer in expected_topk_layers
            if layer not in topk_state["latest"]
            or bool((topk_state["latest"][layer] < 0).any().item())
        ]
        exports = params.get("export_states") or []
        if not exports:
            raise RuntimeError("target verify did not export final target hidden state")
        advance = advances[window % len(advances)]
        state_before_rewind = snapshot_window_state(
            model, block_table, topk_state, position
        )
        rejected = WINDOW_SIZE - advance
        rewind_glm(model, rejected)
        state_after_rewind = snapshot_rewind_state(model)
        records.append({
            "window": window,
            "position": position,
            "advance": advance,
            "input_ids": input_ids.cpu().clone(),
            "logits": logits.detach().float().cpu().clone(),
            "hidden": exports[-1].detach().cpu().clone(),
            "layer_hidden": snapshot_layer_capture(layer_state),
            "missing_topk": missing_topk,
            "state_before_rewind": state_before_rewind,
            "state_after_rewind": state_after_rewind,
        })
        position += advance

    return {
        "route": route,
        "logical_advance": position - prefix_length,
        "windows": records,
        "graph_counters": graph_counters(model),
        "topk_capture_calls": dict(topk_state["calls"]),
        "topk_missing_windows": [
            record["window"] for record in records if record["missing_topk"]
        ],
    }


def public_branch(branch: dict) -> dict:
    return {
        key: branch[key]
        for key in (
            "route",
            "logical_advance",
            "graph_counters",
            "topk_capture_calls",
            "topk_missing_windows",
        )
    }


def atomic_json_dump(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--context-tokens", type=int, default=4096)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--advances", default="4,1,3,2,4,2,1,3")
    parser.add_argument("--max-chunk", type=int, default=2048)
    parser.add_argument(
        "--reserve", default="4,4,1,0.5,0.5,0.5,0.5,0.5"
    )
    parser.add_argument("--placement-yaml", type=Path, default=DEFAULT_PLACEMENT)
    parser.add_argument("--tensor-p", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.context_tokens < 2 or args.windows < 2:
        parser.error("context-tokens and windows must be at least 2")
    advances = parse_advances(args.advances)
    cache_tokens = round_page(
        args.context_tokens + sum(
            advances[index % len(advances)] for index in range(args.windows)
        ) + WINDOW_SIZE
    )

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=str(args.placement_yaml),
        tensor_p=args.tensor_p,
    )
    tokenizer = Tokenizer.from_config(config)
    configure_sparse_modules(model)
    corpus_ids = load_corpus_ids(tokenizer)
    needed = args.context_tokens + cache_tokens
    if corpus_ids.numel() < needed:
        raise RuntimeError(
            f"WikiText fixture has {corpus_ids.numel()} tokens, need {needed}"
        )

    block_table = make_block_table(cache_tokens)
    reset_runtime_state(model)
    configure_route("eager")
    prefill_teacher_context(
        model,
        cache,
        block_table,
        corpus_ids[:args.context_tokens + 1].view(1, -1),
        args.max_chunk,
    )
    sync_visible_devices()

    topk_state = install_topk_capture(model)
    layer_state = install_layer_capture(model)
    expected_devices = expected_segment_devices(model)
    expected_topk_layers = expected_full_indexer_layers(model)
    total_advance = sum(
        advances[index % len(advances)] for index in range(args.windows)
    )

    eager = run_branch(
        model, cache, block_table, corpus_ids, args.context_tokens,
        args.windows, advances, "eager", topk_state, layer_state,
        expected_topk_layers, clear_graphs=True,
    )
    rewind_glm(model, total_advance)
    poison_cache_tail(model, block_table, args.context_tokens, total_advance + WINDOW_SIZE)
    eager_poison = run_branch(
        model, cache, block_table, corpus_ids, args.context_tokens,
        args.windows, advances, "eager", topk_state, layer_state,
        expected_topk_layers, clear_graphs=True,
    )
    rewind_glm(model, total_advance)
    poison_cache_tail(model, block_table, args.context_tokens, total_advance + WINDOW_SIZE)
    candidate = run_branch(
        model, cache, block_table, corpus_ids, args.context_tokens,
        args.windows, advances, "full", topk_state, layer_state,
        expected_topk_layers, clear_graphs=True,
    )
    rewind_glm(model, total_advance)
    poison_cache_tail(model, block_table, args.context_tokens, total_advance + WINDOW_SIZE)
    candidate_replay = run_branch(
        model, cache, block_table, corpus_ids, args.context_tokens,
        args.windows, advances, "full", topk_state, layer_state,
        expected_topk_layers, clear_graphs=False,
    )

    comparisons = {
        "eager_poison": compare_branches(eager, eager_poison),
        "capture": compare_branches(eager, candidate),
        "pure_replay": compare_branches(eager, candidate_replay),
    }
    engagement = validate_graph_engagement(
        "full",
        candidate["graph_counters"],
        candidate_replay["graph_counters"],
        expected_devices,
    )
    branches = {
        "eager": eager,
        "eager_poison": eager_poison,
        "candidate": candidate,
        "candidate_replay": candidate_replay,
    }
    topk_coverage = validate_topk_coverage(branches, expected_topk_layers)
    passed = (
        all(result["passed"] for result in comparisons.values())
        and engagement["passed"]
        and topk_coverage["passed"]
    )
    artifact = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "model_dir": str(Path(args.model_dir).resolve()),
        "placement_yaml": str(args.placement_yaml.resolve()),
        "context_tokens": args.context_tokens,
        "window_size": WINDOW_SIZE,
        "windows": args.windows,
        "advances": advances,
        "cache_tokens": cache_tokens,
        "expected_segment_devices": expected_devices,
        "expected_full_indexer_layers": expected_topk_layers,
        "branches": {name: public_branch(branch) for name, branch in branches.items()},
        "comparisons": comparisons,
        "graph_engagement": engagement,
        "topk_coverage": topk_coverage,
        "passed": passed,
    }
    atomic_json_dump(artifact, args.output)
    print(json.dumps(artifact, indent=2, sort_keys=True))
    print(f"artifact={args.output}")
    return 0 if passed else 2


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    raise SystemExit(main())
