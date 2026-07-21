"""
CUDA graph replay-safety diagnostic for one MiniMax-M3 transformer layer scope.

This is intentionally narrower than test_cuda_graph_decode.py. It loads the model,
prefills a short prompt, advances one decode token to a target transformer block,
and captures/replays only one subsection of that block. Use it to isolate the
layer-40 cuda:1 illegal-memory-access before attempting per-device graphs.
"""

import argparse
import time

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from test_cuda_graph_decode import DEFAULT_MODEL_DIR, find_transformer_block, render_prompt


GRAPH_SCOPES = ("attn_norm", "qkv", "attention", "mlp_norm", "mlp", "block")


def parse_args():
    parser = argparse.ArgumentParser(description="Layer-scope CUDA graph diagnostic")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=512)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--reserve-per-device", default="3,2,1,1,1,1")
    parser.add_argument("--prefill-chunk-size", type=int, default=64)
    parser.add_argument("--layer-idx", type=int, default=40)
    parser.add_argument("--scope", choices=GRAPH_SCOPES, default="block")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--replays", type=int, default=1)
    parser.add_argument("--advance-replay-seqlen", action="store_true",
                        help="Increment cache_seqlens/positions before each replay to test dynamic-position graph replay")
    parser.add_argument("--autosplit-no-forward", action="store_true")
    return parser.parse_args()


def make_decode_params(params_template, cache, block_table, cache_seqlens, positions, instance):
    params = dict(params_template)
    params["layer_instance"] = instance
    params["cache"] = cache
    params["block_table"] = block_table
    params["cache_seqlens"] = cache_seqlens
    params["positions"] = positions
    params.pop("dev_cache", None)
    return params


@torch.inference_mode()
def prefill_model(model, cache, input_ids, block_table, prefill_chunk_size):
    prefill_ids = input_ids[:, :-1]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
        chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
        chunk = prefill_ids[:, chunk_start:chunk_end]
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.full((1,), chunk_start, dtype=torch.int32),
            "positions": torch.full((1,), chunk_start, dtype=torch.int32),
            "minimax_m3_sparse_attention": "hybrid_qtile",
        }
        model.prefill(chunk, params=params)
    torch.cuda.synchronize()
    return time.perf_counter() - start


@torch.inference_mode()
def get_target_input(
    model,
    cache,
    decode_ids,
    params_template,
    block_table,
    cache_seqlens,
    positions,
    target,
):
    x = decode_ids.clone()
    for module, instance, idx in model.fwd_modules:
        params = make_decode_params(
            params_template,
            cache,
            block_table,
            cache_seqlens,
            positions,
            instance,
        )

        if module.caps.get("logits_output") and params.get("last_tokens_only"):
            num = params.get("last_tokens_only")
            x = x[..., -num:, :].contiguous() if num else x

        x = module.prepare_for_device(x, params)
        if (module, instance, idx) == target:
            return x, params

        x = module.forward(x, params)

    raise RuntimeError("Target module was not reached")


def run_attention_prefix(block, x, params):
    if block.attn is None:
        return x

    if block.attn_norm:
        y = block.attn_norm.forward(x, params, out_dtype=torch.half)
    else:
        y = x.half()

    y = block.attn.forward(y, params)
    if params.get("prefill"):
        return x
    if block.attn_resid_scalar is not None:
        y *= block.attn_resid_scalar
    if block.attn_post_norm:
        block.attn_post_norm.forward(y, params, residual=x)
    else:
        x += y
    return x


def build_scope_callable(block, scope, x, params):
    if scope == "block":
        return x, lambda inp: block.forward(inp, params), False

    if scope == "attn_norm":
        if block.attn_norm is None:
            raise RuntimeError("Target block has no attention norm")
        return x, lambda inp: block.attn_norm.forward(inp, params, out_dtype=torch.half), True

    if scope in ("qkv", "attention"):
        if block.attn is None:
            raise RuntimeError("Target block has no attention module")
        if block.attn_norm:
            attn_input = block.attn_norm.forward(x.clone(), params, out_dtype=torch.half)
        else:
            attn_input = x.clone().half()
        if scope == "qkv":
            return attn_input, lambda inp: block.attn.project_qkv(inp, params), True
        return attn_input, lambda inp: block.attn.forward(inp, params), False

    if scope in ("mlp_norm", "mlp"):
        if block.mlp is None:
            raise RuntimeError("Target block has no MLP module")
        mlp_input = run_attention_prefix(block, x.clone(), params)
        params["residual"] = mlp_input
        if scope == "mlp_norm":
            if block.mlp_norm is None:
                raise RuntimeError("Target block has no MLP norm")
            return mlp_input, lambda inp: block.mlp_norm.forward(inp, params, out_dtype=torch.half), True
        if block.mlp_norm:
            mlp_hidden = block.mlp_norm.forward(mlp_input, params, out_dtype=torch.half)
        else:
            mlp_hidden = mlp_input.half()
        return mlp_hidden, lambda inp: block.mlp.forward(inp, params), True

    raise ValueError(f"Unknown scope: {scope}")


def clone_output(output):
    if isinstance(output, torch.Tensor):
        return output.detach().clone()
    if isinstance(output, (tuple, list)):
        return type(output)(clone_output(item) for item in output)
    return output


def describe_output(output):
    if isinstance(output, torch.Tensor):
        return f"Tensor(shape={tuple(output.shape)}, dtype={output.dtype}, device={output.device})"
    if isinstance(output, (tuple, list)):
        inner = ", ".join(describe_output(item) for item in output)
        return f"{type(output).__name__}({inner})"
    return repr(output)


def max_abs_diff(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (a.float() - b.float()).abs().max().item()
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return max(max_abs_diff(x, y) for x, y in zip(a, b))
    raise TypeError(f"Cannot compare outputs: {type(a)} vs {type(b)}")


@torch.inference_mode()
def run_scope_graph(block, scope, x, params, device, warmups, replays, advance_replay_seqlen=False):
    scope_input, scope_fn, compare_ref = build_scope_callable(block, scope, x, params)
    static_input = torch.empty_like(scope_input)

    ref_output = None
    if compare_ref:
        ref_output = clone_output(scope_fn(scope_input.clone()))
        print(f"  [scope] Reference output: {describe_output(ref_output)}", flush=True)

    print(f"  [scope] Input: {describe_output(scope_input)}", flush=True)
    for warmup_idx in range(warmups):
        static_input.copy_(scope_input)
        torch.cuda.synchronize(device)
        _ = scope_fn(static_input)
        torch.cuda.synchronize(device)
        print(f"  [graph] Warmup {warmup_idx + 1}/{warmups} done", flush=True)

    static_input.copy_(scope_input)
    torch.cuda.synchronize(device)
    print("  [graph] Capturing graph...", flush=True)
    with torch.cuda.device(device):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = scope_fn(static_input)
    torch.cuda.synchronize(device)
    print(f"  [graph] Capture output: {describe_output(static_output)}", flush=True)

    replay_output = None
    for replay_idx in range(replays):
        if advance_replay_seqlen:
            params["cache_seqlens"][0] += 1
            params["positions"][0] += 1
            print(
                f"  [graph] Advanced seqlen to {int(params['cache_seqlens'][0].item())}",
                flush=True,
            )
        static_input.copy_(scope_input)
        torch.cuda.synchronize(device)
        print(f"  [graph] Replaying {replay_idx + 1}/{replays}...", flush=True)
        with torch.cuda.device(device):
            graph.replay()
        torch.cuda.synchronize(device)
        replay_output = clone_output(static_output)
        print(f"  [graph] Replay {replay_idx + 1}/{replays} completed", flush=True)

    if ref_output is not None and replay_output is not None:
        diff = max_abs_diff(ref_output, replay_output)
        print(f"  [check] Max abs diff reference vs replay: {diff}", flush=True)


def main():
    args = parse_args()
    if args.cache_size % PAGE_SIZE != 0:
        raise ValueError(f"--cache-size must be a multiple of PAGE_SIZE={PAGE_SIZE}")

    reserve = [float(x) for x in args.reserve_per_device.split(",")]
    print(f"Model dir: {args.model_dir}", flush=True)
    print(
        f"CUDA devices: {torch.cuda.device_count()} "
        f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}",
        flush=True,
    )

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=1)

    max_chunk_size = min(args.cache_size, 2048)
    start = time.perf_counter()
    model.load(
        reserve_per_device=reserve,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=max_chunk_size,
        autosplit_no_forward=args.autosplit_no_forward,
    )
    print(f"Loaded in {time.perf_counter() - start:.1f}s", flush=True)

    tokenizer = Tokenizer.from_config(config)
    _, input_ids = render_prompt(tokenizer, args.prompt_tokens)
    print(f"Prompt tokens: {input_ids.shape[-1]}", flush=True)

    target = find_transformer_block(model, args.layer_idx)
    if target is None:
        raise RuntimeError(f"No GPU TransformerBlock found for layer {args.layer_idx}")
    target_module, target_instance, target_idx = target
    target_device = target_module.device
    print(
        f"Target layer: idx={target_module.layer_idx} device={target_device} "
        f"scope={args.scope}",
        flush=True,
    )

    num_pages = args.cache_size // PAGE_SIZE
    block_table = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)
    prefill_elapsed = prefill_model(
        model,
        cache,
        input_ids,
        block_table,
        args.prefill_chunk_size or input_ids.shape[-1] - 1,
    )
    prefill_len = input_ids.shape[-1] - 1
    print(
        f"Prefill: {prefill_len} tokens in {prefill_elapsed:.2f}s "
        f"({prefill_len / prefill_elapsed:.1f} tok/s)",
        flush=True,
    )

    cache_seqlens = torch.full((1,), prefill_len, dtype=torch.int32, device=target_device)
    positions = torch.full((1,), prefill_len, dtype=torch.int32, device=target_device)
    params_template = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "minimax_m3_sparse_attention": "hybrid_qtile",
    }
    decode_ids = input_ids[:, -1:]

    x, params = get_target_input(
        model,
        cache,
        decode_ids,
        params_template,
        block_table,
        cache_seqlens,
        positions,
        target,
    )
    print(f"Reached target input: {describe_output(x)}", flush=True)

    run_scope_graph(
        target_module,
        args.scope,
        x,
        params,
        target_device,
        args.warmups,
        args.replays,
        args.advance_replay_seqlen,
    )
    print("OK: graph capture/replay diagnostic completed", flush=True)


if __name__ == "__main__":
    main()
