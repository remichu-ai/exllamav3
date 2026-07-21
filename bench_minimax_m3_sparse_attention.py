import argparse
import json
import os
import time

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE


DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"
DEFAULT_USE_PER_DEVICE = "88,28,21,21,21,21"
DEFAULT_TP_DEV_LIMITS = "attn=4,moe=6,mlp=4,linear=4"


def parse_key_int_map(value):
    result = {}
    if not value:
        return result
    for item in value.split(","):
        key, raw_int = item.split("=", 1)
        result[key.strip()] = int(raw_int)
    return result


def parse_layer_list(value):
    if value is None or value.strip().lower() == "all":
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def load_token_list(path):
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [int(x) for x in data]
    if isinstance(data, dict):
        for key in ("decode_token_ids", "tokens", "token_ids"):
            if key in data:
                return [int(x) for x in data[key]]
    raise ValueError(f"Could not read token list from {path}")


def compare_token_lists(got, expected):
    expected_prefix = expected[:len(got)]
    if got == expected_prefix and len(expected) >= len(got):
        return {
            "token_match": True,
            "token_mismatch_pos": None,
            "expected_token": None,
            "got_token": None,
        }
    max_len = max(len(got), len(expected_prefix))
    for idx in range(max_len):
        got_token = got[idx] if idx < len(got) else None
        expected_token = expected_prefix[idx] if idx < len(expected_prefix) else None
        if got_token != expected_token:
            return {
                "token_match": False,
                "token_mismatch_pos": idx,
                "expected_token": expected_token,
                "got_token": got_token,
            }
    return {
        "token_match": False,
        "token_mismatch_pos": len(got),
        "expected_token": expected[len(got)] if len(got) < len(expected) else None,
        "got_token": None,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark MiniMax-M3 dense vs sparse attention")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=4096)
    parser.add_argument("--min-prompt-tokens", type=int, default=2048)
    parser.add_argument(
        "--min-prompt-tokens-list",
        default=None,
        help="Comma-separated prompt sizes to benchmark with one model load",
    )
    parser.add_argument("--use-per-device", default=DEFAULT_USE_PER_DEVICE)
    parser.add_argument("--reserve-per-device", default=None, help="Comma-separated GB to reserve per CUDA device; overrides --use-per-device")
    parser.add_argument("--max-chunk-size", type=int, default=None)
    parser.add_argument("--prefill-chunk-size", type=int, default=None, help="Split prompt prefill into chunks of this many tokens")
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--modes", default="dense,index,triton", help="Comma-separated: dense,index,triton,hybrid,hybrid_sparse_decode,hybrid_exact,hybrid_kv_outer,hybrid_qtile,ref")
    parser.add_argument("--decode-tokens", type=int, default=64, help="One-token decode steps to benchmark")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--validate-topk", action="store_true")
    parser.add_argument("--tensor-p", action="store_true")
    parser.add_argument("--tp-dev-limits", default=DEFAULT_TP_DEV_LIMITS)
    parser.add_argument("--tp-backend", default="native")
    parser.add_argument("--tp-output-device", type=int, default=None)
    parser.add_argument("--moe-tensor-split", action="store_true")
    parser.add_argument("--placement-yaml", default=None, help="YAML file with manual TP placement overrides")
    parser.add_argument(
        "--hybrid-pp-tp",
        action="store_true",
        help="Hybrid pipeline+tensor-parallel: TP2 fast pair for the first layers, layer-split overflow for the rest",
    )
    parser.add_argument(
        "--hybrid-tp-pair",
        default=None,
        help="Comma-separated two CUDA device ordinals forming the TP2 fast pair, e.g. 0,3",
    )
    parser.add_argument(
        "--hybrid-tp-layers",
        type=int,
        default=None,
        help="Number of inner transformer layers to place in the TP2 region (rest overflows)",
    )
    parser.add_argument(
        "--segment-topology-yaml",
        default=None,
        help="Segmented PP+TP topology YAML (interleaved whole-layer 'ls' and tensor-parallel 'tp' segments on disjoint device sets)",
    )
    parser.add_argument("--sparse-prefill-block-n", type=int, default=None)
    parser.add_argument("--sparse-prefill-block-dv", type=int, default=None)
    parser.add_argument("--sparse-decode-block-n", type=int, default=None)
    parser.add_argument("--sparse-decode-block-dv", type=int, default=None)
    parser.add_argument("--sparse-decode-topk-chunks", type=int, default=None)
    parser.add_argument("--sparse-kv-outer-block-q", type=int, default=4)
    parser.add_argument("--sparse-kv-outer-block-d", type=int, default=None)
    parser.add_argument(
        "--hybrid-dense-final-partial-chunk",
        action="store_true",
        help="Diagnostic: for hybrid mode, run only the final partial sparse block with dense attention while still updating the index cache",
    )
    parser.add_argument("--save-tokens", default=None, help="Path prefix to save greedy token IDs")
    parser.add_argument("--compare-tokens", default=None, help="JSON token list to compare each generated sequence against")
    parser.add_argument("--fail-on-token-mismatch", action="store_true", help="Exit nonzero if --compare-tokens mismatches")
    parser.add_argument("--teacher-force-compare-tokens", action="store_true", help="Feed --compare-tokens as decode inputs while still recording argmax outputs")
    parser.add_argument("--decode-topk", type=int, default=0, help="Record top-k token IDs/logits for each decode step")
    parser.add_argument("--hidden-trace-path", default=None, help="JSONL output for per-layer hidden tensors at one decode step")
    parser.add_argument("--hidden-trace-decode-step", type=int, default=-1, help="Decode step to capture with --hidden-trace-path")
    parser.add_argument("--hidden-trace-layers", default="all", help="Layer list for hidden trace, e.g. all or 0,1,58")
    parser.add_argument("--hidden-trace-no-values", action="store_true", help="Only save hidden trace stats, not full vectors")
    parser.add_argument("--decode-indexer-backend", choices=("torch", "triton", "triton-fused"), default=None, help="Indexer backend for sparse decode")
    parser.add_argument("--indexer-backend", choices=("torch", "triton", "triton-fused-prefill"), default=None, help="Prefill indexer backend for sparse MiniMax-M3 modes")
    parser.add_argument("--index-score-backend", choices=("serial", "parallel_blocks"), default="serial", help="Triton index score backend (affects prefill and Triton decode indexer)")
    parser.add_argument("--decode-profile", action="store_true", help="Collect per-layer decode indexer/sparse-attn timing")
    parser.add_argument("--indexer-profile", action="store_true", help="Collect MiniMax-M3 indexer timing split by projection/cache-update/score/top-k")
    parser.add_argument("--topk-refresh-interval", type=int, default=1, help="Decode steps between MiniMax-M3 topk indexer refresh (1 = every token, 2 = every other, etc.)")
    parser.add_argument("--compare-sparse-ref-layer", default=None, help="Diagnostic layer index or 'all': compare sampled sparse Triton output to Torch reference")
    parser.add_argument("--compare-sparse-ref-queries", default=None, help="Comma-separated query indices for sparse reference compare")
    parser.add_argument("--compare-sparse-ref-heads", default=None, help="Comma-separated head indices for sparse reference compare")
    parser.add_argument("--compare-sparse-ref-q-len", default=None, help="Only run sparse reference compare when attention query length matches this value")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def render_prompt(tokenizer, min_prompt_tokens):
    filler_lines = []
    for idx in range(1, 20000):
        filler_lines.append(f"Line {idx}: MiniMax-M3 sparse attention benchmark filler text.")
        user_prompt = (
            "Remember this validation code: SPARSE-BENCH-42.\n"
            + "\n".join(filler_lines)
            + "\nQuestion: What code did I ask you to remember?"
        )
        prompt = tokenizer.hf_render_chat_template(
            [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": user_prompt},
            ],
            add_generation_prompt=True,
            thinking_mode="disabled",
        )
        input_ids = tokenizer.encode(prompt, encode_special_tokens=True)
        if input_ids.shape[-1] >= min_prompt_tokens:
            return prompt, input_ids

    return prompt, input_ids

def summarize_decode_profile(stats):
    summary = {}
    for name, phase in stats.items():
        count = phase.get("count", 0)
        layers = phase.get("layers", {})
        top_layers = sorted(
            (
                {
                    "layer": int(layer_idx),
                    "ms": layer_stats.get("ms", 0.0),
                    "count": layer_stats.get("count", 0),
                    "avg_ms": layer_stats.get("ms", 0.0) / max(1, layer_stats.get("count", 0)),
                    "max_ms": layer_stats.get("max_ms", 0.0),
                }
                for layer_idx, layer_stats in layers.items()
            ),
            key=lambda item: item["ms"],
            reverse=True,
        )[:5]
        summary[name] = {
            "ms": phase.get("ms", 0.0),
            "count": count,
            "avg_ms": phase.get("ms", 0.0) / max(1, count),
            "max_ms": phase.get("max_ms", 0.0),
            "top_layers": top_layers,
        }
    return summary


def summarize_indexer_profile(stats):
    summary = {}
    for name, phase in stats.items():
        count = phase.get("count", 0)
        layers = phase.get("layers", {})
        top_layers = sorted(
            (
                {
                    "layer": int(layer_idx),
                    "cuda_ms": layer_stats.get("cuda_ms", 0.0),
                    "wall_ms": layer_stats.get("wall_ms", 0.0),
                    "count": layer_stats.get("count", 0),
                    "avg_cuda_ms": layer_stats.get("cuda_ms", 0.0) / max(1, layer_stats.get("count", 0)),
                    "avg_wall_ms": layer_stats.get("wall_ms", 0.0) / max(1, layer_stats.get("count", 0)),
                    "max_cuda_ms": layer_stats.get("max_cuda_ms", 0.0),
                    "max_wall_ms": layer_stats.get("max_wall_ms", 0.0),
                }
                for layer_idx, layer_stats in layers.items()
            ),
            key=lambda item: item["wall_ms"],
            reverse=True,
        )[:5]
        summary[name] = {
            "cuda_ms": phase.get("cuda_ms", 0.0),
            "wall_ms": phase.get("wall_ms", 0.0),
            "count": count,
            "avg_cuda_ms": phase.get("cuda_ms", 0.0) / max(1, count),
            "avg_wall_ms": phase.get("wall_ms", 0.0) / max(1, count),
            "max_cuda_ms": phase.get("max_cuda_ms", 0.0),
            "max_wall_ms": phase.get("max_wall_ms", 0.0),
            "top_layers": top_layers,
        }
    return summary


def reset_runtime_state(model, cache):
    """Clear KV and MiniMax-M3 side caches between benchmark runs.

    The benchmark may run multiple modes/prompts on one loaded model. Reusing
    cache tensors can contaminate correctness comparisons if a path fails to
    overwrite every slot it later reads, so reset outside the measured region.
    """
    with torch.inference_mode():
        for tensor in cache.get_all_tensors():
            if tensor is not None:
                tensor.zero_()
        for module in getattr(model, "modules", []):
            index_caches = getattr(module, "minimax_m3_index_k_caches", None)
            if isinstance(index_caches, dict):
                index_caches.clear()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_params(mode, cache, block_table, cache_seqlens, validate_topk, args):
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": cache_seqlens,
    }
    if mode in ("triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile"):
        params["minimax_m3_sparse_attention"] = mode
    elif mode == "ref":
        params["minimax_m3_sparse_attention"] = "ref"
    elif mode == "index":
        params["minimax_m3_dense_attn"] = True
        params["minimax_m3_run_indexer"] = True
    elif mode in ("dense", "hybrid-decode"):
        params["minimax_m3_dense_attn"] = True
    else:
        raise ValueError(f"Unknown benchmark mode: {mode}")
    if mode in ("triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile"):
        if args.sparse_prefill_block_n is not None:
            params["minimax_m3_sparse_prefill_block_n"] = args.sparse_prefill_block_n
        if args.sparse_prefill_block_dv is not None:
            params["minimax_m3_sparse_prefill_block_dv"] = args.sparse_prefill_block_dv
    if mode in ("triton", "hybrid_sparse_decode"):
        if args.sparse_decode_block_n is not None:
            params["minimax_m3_sparse_decode_block_n"] = args.sparse_decode_block_n
        if args.sparse_decode_block_dv is not None:
            params["minimax_m3_sparse_decode_block_dv"] = args.sparse_decode_block_dv
        if args.sparse_decode_topk_chunks is not None:
            params["minimax_m3_sparse_decode_topk_chunks"] = args.sparse_decode_topk_chunks
    if mode == "hybrid_kv_outer":
        params["minimax_m3_sparse_kv_outer_block_q"] = args.sparse_kv_outer_block_q
        if args.sparse_kv_outer_block_d is not None:
            params["minimax_m3_sparse_kv_outer_block_d"] = args.sparse_kv_outer_block_d
    if mode == "hybrid_qtile":
        params["minimax_m3_sparse_qtile_block_q"] = args.sparse_kv_outer_block_q  # reuse same arg
    if validate_topk and mode in ("index", "triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile", "ref"):
        params["minimax_m3_validate_topk"] = True
    if args.indexer_backend is not None and mode in ("triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile", "ref"):
        params["minimax_m3_indexer_backend"] = args.indexer_backend
    if args.decode_indexer_backend is not None:
        params["minimax_m3_decode_indexer_backend"] = args.decode_indexer_backend
    if args.index_score_backend != "serial":
        params["minimax_m3_index_score_backend"] = args.index_score_backend
    if args.topk_refresh_interval > 1:
        params["minimax_m3_sparse_topk_refresh_interval"] = args.topk_refresh_interval
    if args.compare_sparse_ref_layer is not None:
        params["minimax_m3_sparse_ref_compare_layer"] = args.compare_sparse_ref_layer
        params["minimax_m3_sparse_ref_compare_queries"] = args.compare_sparse_ref_queries
        params["minimax_m3_sparse_ref_compare_heads"] = args.compare_sparse_ref_heads
        params["minimax_m3_sparse_ref_compare_q_len"] = args.compare_sparse_ref_q_len
    return params


def run_mode(model, cache, input_ids, mode, block_table, validate_topk, args):
    prefill_ids = input_ids[:, :-1]
    decode_ids = input_ids[:, -1:]
    reset_runtime_state(model, cache)
    indexer_profile_stats = {}

    prefill_chunk_size = args.prefill_chunk_size or prefill_ids.shape[-1]
    torch.cuda.synchronize()
    start = time.perf_counter()
    def run_prefill_chunk(chunk_ids, chunk_start, prefill_mode):
        prefill_params = make_params(
            prefill_mode,
            cache,
            block_table,
            torch.full((input_ids.shape[0],), chunk_start, dtype=torch.int32),
            validate_topk,
            args,
        )
        if args.indexer_profile:
            prefill_params["minimax_m3_indexer_profile"] = True
            prefill_params["_minimax_m3_indexer_profile_stats"] = indexer_profile_stats
        model.prefill(chunk_ids, params=prefill_params)

    for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
        chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
        chunk_ids = prefill_ids[:, chunk_start:chunk_end]
        dense_final_partial_block = (
            args.hybrid_dense_final_partial_chunk and
            mode == "hybrid" and
            chunk_end == prefill_ids.shape[-1] and
            chunk_ids.shape[-1] % 128 != 0
        )
        if dense_final_partial_block:
            aligned_len = (chunk_ids.shape[-1] // 128) * 128
            if aligned_len > 0:
                run_prefill_chunk(chunk_ids[:, :aligned_len], chunk_start, mode)
            run_prefill_chunk(chunk_ids[:, aligned_len:], chunk_start + aligned_len, "index")
        else:
            run_prefill_chunk(chunk_ids, chunk_start, mode)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - start

    decode_tokens = args.decode_tokens
    torch.cuda.synchronize()
    start = time.perf_counter()
    decode_token_tensors = []
    decode_profile_stats = {}
    decode_topk_records = []
    for decode_idx in range(decode_tokens):
        decode_params = make_params(
            mode,
            cache,
            block_table,
            torch.full(
                (input_ids.shape[0],),
                prefill_ids.shape[-1] + decode_idx,
                dtype=torch.int32,
            ),
            validate_topk,
            args,
        )
        if args.decode_profile:
            decode_params["minimax_m3_decode_profile"] = True
            decode_params["_minimax_m3_decode_profile_stats"] = decode_profile_stats
        if args.indexer_profile:
            decode_params["minimax_m3_indexer_profile"] = True
            decode_params["_minimax_m3_indexer_profile_stats"] = indexer_profile_stats
        if args.hidden_trace_path and decode_idx == args.hidden_trace_decode_step:
            decode_params["debug_hidden_trace"] = {
                "path": args.hidden_trace_path,
                "mode": mode,
                "prompt_target": input_ids.shape[-1],
                "decode_step": decode_idx,
                "layers": args.hidden_trace_layers_parsed,
                "save_values": not args.hidden_trace_no_values,
            }
        logits = model.forward(decode_ids, params=decode_params)
        if logits is not None:
            step_logits = logits[:, -1].float()
            if args.decode_topk:
                vals, inds = torch.topk(step_logits, k=args.decode_topk, dim=-1)
                decode_topk_records.append({
                    "step": decode_idx,
                    "token_ids": [int(x) for x in inds[0].detach().cpu().tolist()],
                    "logits": [float(x) for x in vals[0].detach().cpu().tolist()],
                })
            next_tokens = step_logits.argmax(dim=-1)
            decode_token_tensors.append(next_tokens[0].detach())
            if args.teacher_force_compare_tokens:
                forced_token = args.compare_token_ids[decode_idx]
                decode_ids = torch.tensor([[forced_token]], device=next_tokens.device, dtype=next_tokens.dtype)
            else:
                decode_ids = next_tokens[:, None]
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - start
    if decode_token_tensors:
        decode_tokens_list = torch.stack(decode_token_tensors).cpu().tolist()
    else:
        decode_tokens_list = []

    result = {
        "mode": mode,
        "prefill_tokens": prefill_ids.shape[-1],
        "prefill_s": prefill_s,
        "prefill_tok_s": prefill_ids.shape[-1] / prefill_s,
        "decode_tokens": decode_tokens,
        "decode_s": decode_s,
        "decode_tok_s": decode_tokens / decode_s,
    }
    if mode == "hybrid" and args.hybrid_dense_final_partial_chunk:
        result["hybrid_dense_final_partial_chunk"] = True
    if decode_tokens_list:
        result["decode_token_ids"] = decode_tokens_list
        expected_tokens = getattr(args, "compare_token_ids", None)
        if expected_tokens is not None:
            result.update(compare_token_lists(decode_tokens_list, expected_tokens))
        if args.teacher_force_compare_tokens:
            result["teacher_forced_compare_tokens"] = True
    if decode_topk_records:
        result["decode_topk"] = decode_topk_records
    if args.decode_profile:
        result["decode_profile"] = summarize_decode_profile(decode_profile_stats)
    if args.indexer_profile:
        result["indexer_profile"] = summarize_indexer_profile(indexer_profile_stats)
    return result


def main():
    args = parse_args()
    if args.cache_size % PAGE_SIZE != 0:
        raise ValueError(f"--cache-size must be a multiple of PAGE_SIZE={PAGE_SIZE}")

    if args.min_prompt_tokens_list:
        prompt_sizes = [int(part.strip()) for part in args.min_prompt_tokens_list.split(",") if part.strip()]
    else:
        prompt_sizes = [args.min_prompt_tokens]
    if not prompt_sizes:
        raise ValueError("No prompt sizes requested")
    modes = [mode.strip().lower() for mode in args.modes.split(",") if mode.strip()]
    for mode in modes:
        if mode not in ("dense", "index", "triton", "hybrid", "hybrid_sparse_decode", "hybrid_exact", "hybrid_kv_outer", "hybrid_qtile", "ref"):
            raise ValueError(f"Unsupported mode in --modes: {mode}")

    args.compare_token_ids = None
    if args.compare_tokens:
        args.compare_token_ids = load_token_list(args.compare_tokens)
        if len(args.compare_token_ids) < args.decode_tokens:
            raise ValueError(
                f"--compare-tokens has only {len(args.compare_token_ids)} tokens, "
                f"but --decode-tokens requested {args.decode_tokens}"
            )
        print(f"compare_tokens {args.compare_tokens} ({len(args.compare_token_ids)} tokens)", flush=True)
    if args.teacher_force_compare_tokens and args.compare_token_ids is None:
        raise ValueError("--teacher-force-compare-tokens requires --compare-tokens")

    args.hidden_trace_layers_parsed = parse_layer_list(args.hidden_trace_layers)
    if args.hidden_trace_path:
        if args.hidden_trace_decode_step < 0 or args.hidden_trace_decode_step >= args.decode_tokens:
            raise ValueError("--hidden-trace-decode-step must be within requested --decode-tokens")
        os.makedirs(os.path.dirname(args.hidden_trace_path) or ".", exist_ok=True)
        with open(args.hidden_trace_path, "w"):
            pass
        print(f"hidden_trace {args.hidden_trace_path} decode_step={args.hidden_trace_decode_step} layers={args.hidden_trace_layers}", flush=True)
    reserve_per_device = None
    if args.reserve_per_device is not None:
        reserve_per_device = [float(part) for part in args.reserve_per_device.split(",")]
        use_per_device = None
    else:
        use_per_device = [float(part) for part in args.use_per_device.split(",")]
    print("model_dir", args.model_dir, flush=True)
    print(
        "cuda devices",
        torch.cuda.device_count(),
        [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        flush=True,
    )

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=args.max_batch_size)
    max_chunk_size = args.max_chunk_size or min(args.cache_size, 2048)
    use_tensor_p = args.tensor_p or args.hybrid_pp_tp or bool(args.segment_topology_yaml)
    tp_dev_limits = parse_key_int_map(args.tp_dev_limits) if use_tensor_p else None
    if use_tensor_p:
        tp_options = {"moe_tensor_split": args.moe_tensor_split}
        if args.placement_yaml:
            tp_options["placement_yaml"] = args.placement_yaml
    else:
        tp_options = None

    hybrid_tp_pair = None
    if args.hybrid_pp_tp:
        if args.hybrid_tp_pair is None or args.hybrid_tp_layers is None:
            raise ValueError("--hybrid-pp-tp requires --hybrid-tp-pair and --hybrid-tp-layers")
        hybrid_tp_pair = [int(part.strip()) for part in args.hybrid_tp_pair.split(",") if part.strip()]
        if len(hybrid_tp_pair) != 2:
            raise ValueError("--hybrid-tp-pair must specify exactly two devices, e.g. 0,3")

    print(
        "loading",
        "hybrid_pp_tp" if args.hybrid_pp_tp else ("tensor_p" if args.tensor_p else "layer_split"),
        "use_per_device",
        use_per_device,
        "reserve_per_device",
        reserve_per_device,
        "tp_dev_limits",
        tp_dev_limits,
        "tp_options",
        tp_options,
        "hybrid_tp_pair",
        hybrid_tp_pair,
        "hybrid_tp_layers",
        args.hybrid_tp_layers,
        flush=True,
    )

    start = time.perf_counter()
    model.load(
        reserve_per_device=reserve_per_device,
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=args.max_batch_size,
        max_chunk_size=max_chunk_size,
        verbose=args.verbose,
        tensor_p=use_tensor_p,
        tp_dev_limits=tp_dev_limits,
        tp_backend=args.tp_backend,
        tp_output_device=args.tp_output_device,
        tp_options=tp_options,
        hybrid_pp_tp=args.hybrid_pp_tp,
        hybrid_tp_pair=hybrid_tp_pair,
        hybrid_tp_layers=args.hybrid_tp_layers,
        segment_topology_yaml=args.segment_topology_yaml,
    )
    print(f"loaded in {time.perf_counter() - start:.1f}s", flush=True)

    tokenizer = Tokenizer.from_config(config)
    prompts = []
    for prompt_size in prompt_sizes:
        _, input_ids = render_prompt(tokenizer, prompt_size)
        required_cache_tokens = input_ids.shape[-1] + args.decode_tokens - 1
        if required_cache_tokens > args.cache_size:
            raise RuntimeError(
                f"Prompt target {prompt_size} plus {args.decode_tokens} decode tokens requires "
                f"{required_cache_tokens} cache tokens but cache size is {args.cache_size}; increase --cache-size"
            )
        prompts.append((prompt_size, input_ids))

    num_pages = args.cache_size // PAGE_SIZE
    block_table = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)

    results = []
    for prompt_size, input_ids in prompts:
        print(
            "prompt_target",
            prompt_size,
            "prompt_tokens",
            input_ids.shape[-1],
            "prefill_tokens",
            input_ids.shape[-1] - 1,
            "decode_tokens",
            args.decode_tokens,
            flush=True,
        )
        if args.prefill_chunk_size is not None:
            print("prefill_chunk_size", args.prefill_chunk_size, flush=True)
        for mode in modes:
            for warmup_idx in range(args.warmups):
                result = run_mode(model, cache, input_ids, mode, block_table, args.validate_topk, args)
                result["prompt_target"] = prompt_size
                print("warmup", warmup_idx + 1, json.dumps(result), flush=True)
            for repeat_idx in range(args.repeats):
                result = run_mode(model, cache, input_ids, mode, block_table, args.validate_topk, args)
                result["prompt_target"] = prompt_size
                result["repeat"] = repeat_idx + 1
                results.append(result)
                print("result", json.dumps(result), flush=True)
                if args.fail_on_token_mismatch and result.get("token_match") is False:
                    raise RuntimeError(
                        f"Token mismatch for target={prompt_size} mode={mode} "
                        f"at pos={result.get('token_mismatch_pos')}: "
                        f"got={result.get('got_token')} expected={result.get('expected_token')}"
                    )

    print("summary")
    for prompt_size in prompt_sizes:
        for mode in modes:
            mode_results = [
                result for result in results
                if result["mode"] == mode and result["prompt_target"] == prompt_size
            ]
            if not mode_results:
                continue
            prefill_avg = sum(result["prefill_s"] for result in mode_results) / len(mode_results)
            decode_avg = sum(result["decode_s"] for result in mode_results) / len(mode_results)
            prefill_tokens = mode_results[0]["prefill_tokens"]
            decode_tokens = mode_results[0]["decode_tokens"]
            print(
                f"target {prompt_size} {mode}: "
                f"prefill {prefill_tokens / prefill_avg:.1f} tok/s, "
                f"decode {decode_tokens / decode_avg:.1f} tok/s",
                flush=True,
            )

    if args.save_tokens:
        all_token_modes = {}
        for result in results:
            if "decode_token_ids" in result:
                key = (result["prompt_target"], result["mode"])
                all_token_modes[key] = result["decode_token_ids"]
        targets = sorted({prompt_target for prompt_target, _ in all_token_modes})
        for prompt_target in targets:
            target_modes = {
                mode: toks
                for (target, mode), toks in all_token_modes.items()
                if target == prompt_target
            }
            if len(target_modes) >= 2:
                modes_list = list(target_modes.keys())
                ref_tokens = target_modes[modes_list[0]]
                match = True
                for m in modes_list[1:]:
                    if target_modes[m] != ref_tokens:
                        match = False
                        for i, (a, b) in enumerate(zip(ref_tokens, target_modes[m])):
                            if a != b:
                                print(f"TOKEN_MISMATCH target={prompt_target} pos={i} {modes_list[0]}={a} {m}={b}")
                                break
                if match:
                    print(
                        f"TOKEN_MATCH target={prompt_target}: "
                        f"All {len(modes_list)} modes produce identical {len(ref_tokens)} greedy tokens"
                    )
            for m, toks in target_modes.items():
                fp = f"{args.save_tokens}_{prompt_target}_{m}.tokens"
                with open(fp, "w") as f:
                    json.dump(toks, f)
                print(f"Saved {len(toks)} tokens to {fp}")


if __name__ == "__main__":
    main()
