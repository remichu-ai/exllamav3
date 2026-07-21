"""
Phase 2: Same-device segment CUDA graph capture prototype for MiniMax-M3 decode.

Captures a consecutive range of TransformerBlock modules on one CUDA device as a
single CUDA graph and replays it during decode, comparing greedy tokens against a
non-graph baseline.
"""

import argparse
import json
import time

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.transformer import TransformerBlock
from test_cuda_graph_decode import DEFAULT_MODEL_DIR, prefill_cache, render_prompt, run_decode_baseline


def parse_args():
    parser = argparse.ArgumentParser(description="Same-device segment CUDA graph decode prototype")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=12800)
    parser.add_argument("--prompt-tokens", type=int, default=12000)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--reserve-per-device", default="3,2,1,1,1,1")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096)
    parser.add_argument("--segment-start-layer", type=int, default=48)
    parser.add_argument("--segment-end-layer", type=int, default=55)
    parser.add_argument("--second-segment-start-layer", type=int, default=None)
    parser.add_argument("--second-segment-end-layer", type=int, default=None)
    parser.add_argument("--save-tokens", default=None, help="Prefix for saving token files")
    parser.add_argument("--verbose-load", action="store_true", help="Enable verbose autosplit loader diagnostics")
    parser.add_argument("--sparse-attention", default="hybrid_qtile",
                        help="MiniMax-M3 sparse attention mode for prefill/decode params")
    parser.add_argument("--dense-attn", action="store_true",
                        help="Set minimax_m3_dense_attn=True to bypass MiniMax-M3 sparse/indexer paths")
    parser.add_argument("--graph-sync-all-devices", action="store_true",
                        help="Synchronize all CUDA devices around graph replay instead of only segment device")
    parser.add_argument("--graph-progress-every", type=int, default=0,
                        help="Print graph decode progress every N steps; 0 disables")
    parser.add_argument("--graph-warmups", type=int, default=3,
                        help="Number of warmup segment forwards before graph capture")
    parser.add_argument("--separate-decode-cache", action="store_true",
                        help="Use a separately-prefilled cache for graph decode after baseline decode")
    parser.add_argument("--graph-cpu-argmax", action="store_true",
                        help="Copy logits to CPU before argmax instead of launching CUDA argmax")
    parser.add_argument("--graph-no-replay-sync", action="store_true",
                        help="Skip diagnostic synchronizations immediately before/after graph replay")
    return parser.parse_args()


def sync_graph_boundary(device, sync_all_devices):
    if sync_all_devices:
        torch.cuda.synchronize()
    else:
        torch.cuda.synchronize(device)


def make_decode_params(params_template, cache, block_table, cache_seqlens, positions, instance):
    params = dict(params_template)
    params["layer_instance"] = instance
    params["cache"] = cache
    params["block_table"] = block_table
    params["cache_seqlens"] = cache_seqlens
    params["positions"] = positions
    params.pop("dev_cache", None)
    return params


def find_transformer_segment(model, start_layer, end_layer):
    if end_layer < start_layer:
        raise ValueError("--segment-end-layer must be >= --segment-start-layer")

    layer_to_entry = {}
    for module, instance, idx in model.fwd_modules:
        if not isinstance(module, TransformerBlock):
            continue
        if module.layer_idx is None:
            continue
        if module.device is None or module.device.type != "cuda":
            continue
        layer_to_entry[module.layer_idx] = (module, instance, idx)

    missing = [layer for layer in range(start_layer, end_layer + 1) if layer not in layer_to_entry]
    if missing:
        raise RuntimeError(f"Missing CUDA TransformerBlock layer(s): {missing}")

    segment = [layer_to_entry[layer] for layer in range(start_layer, end_layer + 1)]
    devices = {entry[0].device for entry in segment}
    if len(devices) != 1:
        details = ", ".join(f"{entry[0].layer_idx}:{entry[0].device}" for entry in segment)
        raise RuntimeError(f"Requested segment is not on one CUDA device: {details}")

    fwd_indices = [entry[2] for entry in segment]
    expected = list(range(fwd_indices[0], fwd_indices[-1] + 1))
    if fwd_indices != expected:
        details = ", ".join(f"layer {entry[0].layer_idx} fwd_idx {entry[2]}" for entry in segment)
        raise RuntimeError(f"Requested layers are not consecutive fwd_modules: {details}")

    return segment


def make_segment_params(segment, params_template, cache, block_table, cache_seqlens, positions):
    return [
        make_decode_params(params_template, cache, block_table, cache_seqlens, positions, instance)
        for _, instance, _ in segment
    ]


def run_segment_forward(segment, segment_params, x):
    for (module, _, _), params in zip(segment, segment_params):
        x = module.prepare_for_device(x, params)
        x = module.forward(x, params)
    return x


@torch.inference_mode()
def run_decode_graph_segment(
    model,
    cache,
    decode_ids,
    params_template,
    num_steps,
    block_table,
    prefill_len,
    segment,
    segment_device,
    sync_all_devices=False,
    progress_every=0,
    graph_warmups=3,
    cpu_argmax=False,
    sync_replay=True,
):
    tokens = []

    first_entry = segment[0]
    last_entry = segment[-1]
    first_key = (first_entry[0], first_entry[1], first_entry[2])
    last_key = (last_entry[0], last_entry[1], last_entry[2])

    cache_seqlens = torch.zeros(1, dtype=torch.int32, device=segment_device)
    positions = torch.zeros(1, dtype=torch.int32, device=segment_device)

    static_input = None
    static_output = None
    graph = None
    segment_params = make_segment_params(
        segment, params_template, cache, block_table, cache_seqlens, positions,
    )

    torch.cuda.synchronize()
    start = time.perf_counter()

    current_ids = decode_ids.clone()
    for step in range(num_steps):
        seqlen = prefill_len + step
        cache_seqlens[0] = seqlen
        positions[0] = seqlen
        if progress_every and (step < 5 or step % progress_every == 0):
            print(f"  [graph] step={step} seqlen={seqlen}", flush=True)

        x = current_ids
        in_segment = False
        for module, instance, idx in model.fwd_modules:
            key = (module, instance, idx)
            params = make_decode_params(params_template, cache, block_table, cache_seqlens, positions, instance)

            if module.caps.get("logits_output") and params.get("last_tokens_only"):
                x = x[..., -num:, :].contiguous() if (num := params.get("last_tokens_only")) else x

            if key == first_key:
                x = module.prepare_for_device(x, params)
                if graph is None:
                    if static_input is None:
                        static_input = torch.empty_like(x)
                    static_input.copy_(x)
                    sync_graph_boundary(segment_device, sync_all_devices)
                    print(
                        f"  [graph] Warmup segment layers "
                        f"{segment[0][0].layer_idx}-{segment[-1][0].layer_idx} "
                        f"on {segment_device} (seqlen={seqlen})...",
                        flush=True,
                    )
                    for warmup_i in range(graph_warmups):
                        static_input.copy_(x)
                        sync_graph_boundary(segment_device, sync_all_devices)
                        _ = run_segment_forward(segment, segment_params, static_input)
                        sync_graph_boundary(segment_device, sync_all_devices)
                        print(f"  [graph] Warmup {warmup_i + 1}/{graph_warmups} done", flush=True)

                    static_input.copy_(x)
                    print("  [graph] Capturing segment graph...", flush=True)
                    sync_graph_boundary(segment_device, sync_all_devices)
                    try:
                        with torch.cuda.device(segment_device):
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                static_output = run_segment_forward(segment, segment_params, static_input)
                        sync_graph_boundary(segment_device, sync_all_devices)
                        print("  [graph] Segment graph captured successfully", flush=True)
                    except Exception as e:
                        print(f"  [graph] Segment graph capture FAILED: {e}", flush=True)
                        raise

                    static_input.copy_(x)
                    if sync_replay:
                        sync_graph_boundary(segment_device, sync_all_devices)
                    with torch.cuda.device(segment_device):
                        graph.replay()
                    if sync_replay:
                        sync_graph_boundary(segment_device, sync_all_devices)
                    x = static_output
                else:
                    static_input.copy_(x)
                    if sync_replay:
                        sync_graph_boundary(segment_device, sync_all_devices)
                    with torch.cuda.device(segment_device):
                        graph.replay()
                    if sync_replay:
                        sync_graph_boundary(segment_device, sync_all_devices)
                    x = static_output

                in_segment = True
                if key == last_key:
                    in_segment = False
                continue

            if in_segment:
                if key == last_key:
                    in_segment = False
                continue

            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)

        logits = x
        if logits is not None:
            if cpu_argmax:
                next_token = logits[:, -1].cpu().float().argmax(dim=-1)
                tokens.append(next_token[0].item())
                current_ids = decode_ids.new_tensor([[tokens[-1]]])
            else:
                next_token = logits[:, -1].float().argmax(dim=-1)
                tokens.append(next_token[0].item())
                current_ids = next_token[:, None]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return tokens, elapsed


def make_segment_state(segment, params_template, cache, block_table, sync_all_devices):
    device = segment[0][0].device
    cache_seqlens = torch.zeros(1, dtype=torch.int32, device=device)
    positions = torch.zeros(1, dtype=torch.int32, device=device)
    return {
        "segment": segment,
        "device": device,
        "first_key": (segment[0][0], segment[0][1], segment[0][2]),
        "last_key": (segment[-1][0], segment[-1][1], segment[-1][2]),
        "cache_seqlens": cache_seqlens,
        "positions": positions,
        "params": make_segment_params(segment, params_template, cache, block_table, cache_seqlens, positions),
        "static_input": None,
        "static_output": None,
        "graph": None,
        "sync_all_devices": sync_all_devices,
    }


@torch.inference_mode()
def run_decode_graph_segments(
    model,
    cache,
    decode_ids,
    params_template,
    num_steps,
    block_table,
    prefill_len,
    segments,
    sync_all_devices=False,
    progress_every=0,
    graph_warmups=3,
    cpu_argmax=False,
    sync_replay=True,
):
    tokens = []
    states = [make_segment_state(segment, params_template, cache, block_table, sync_all_devices) for segment in segments]
    first_key_to_state = {state["first_key"]: state for state in states}
    has_cross_device_segments = len({state["device"] for state in states}) > 1

    default_device = states[0]["device"]
    default_cache_seqlens = torch.zeros(1, dtype=torch.int32, device=default_device)
    default_positions = torch.zeros(1, dtype=torch.int32, device=default_device)

    torch.cuda.synchronize()
    start = time.perf_counter()

    current_ids = decode_ids.clone()
    for step in range(num_steps):
        seqlen = prefill_len + step
        default_cache_seqlens[0] = seqlen
        default_positions[0] = seqlen
        for state in states:
            state["cache_seqlens"][0] = seqlen
            state["positions"][0] = seqlen
        if progress_every and (step < 5 or step % progress_every == 0):
            print(f"  [graph] step={step} seqlen={seqlen}", flush=True)

        x = current_ids
        skip_until_key = None
        for module, instance, idx in model.fwd_modules:
            key = (module, instance, idx)
            if skip_until_key is not None:
                if key == skip_until_key:
                    skip_until_key = None
                continue

            state = first_key_to_state.get(key)
            if state is not None:
                segment = state["segment"]
                device = state["device"]
                first_params = state["params"][0]
                x = module.prepare_for_device(x, first_params)

                just_captured = False
                if state["graph"] is None:
                    if state["static_input"] is None:
                        state["static_input"] = torch.empty_like(x)
                    state["static_input"].copy_(x)
                    sync_graph_boundary(device, sync_all_devices)
                    print(
                        f"  [graph] Warmup segment layers "
                        f"{segment[0][0].layer_idx}-{segment[-1][0].layer_idx} "
                        f"on {device} (seqlen={seqlen})...",
                        flush=True,
                    )
                    for warmup_i in range(graph_warmups):
                        state["static_input"].copy_(x)
                        sync_graph_boundary(device, sync_all_devices)
                        _ = run_segment_forward(segment, state["params"], state["static_input"])
                        sync_graph_boundary(device, sync_all_devices)
                        print(f"  [graph] Warmup {warmup_i + 1}/{graph_warmups} done", flush=True)

                    state["static_input"].copy_(x)
                    print("  [graph] Capturing segment graph...", flush=True)
                    sync_graph_boundary(device, sync_all_devices)
                    try:
                        with torch.cuda.device(device):
                            state["graph"] = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(state["graph"]):
                                state["static_output"] = run_segment_forward(
                                    segment, state["params"], state["static_input"],
                                )
                        sync_graph_boundary(device, sync_all_devices)
                        print("  [graph] Segment graph captured successfully", flush=True)
                        just_captured = True
                    except Exception as e:
                        print(f"  [graph] Segment graph capture FAILED: {e}", flush=True)
                        raise

                if just_captured and has_cross_device_segments:
                    # Avoid replaying one device graph immediately before capturing the
                    # next device graph during step-0 multi-segment setup. Subsequent
                    # steps replay all captured graphs.
                    x = state["static_output"]
                else:
                    state["static_input"].copy_(x)
                    if sync_replay:
                        sync_graph_boundary(device, sync_all_devices)
                    with torch.cuda.device(device):
                        state["graph"].replay()
                    if sync_replay:
                        sync_graph_boundary(device, sync_all_devices)
                    x = state["static_output"]
                if state["last_key"] != key:
                    skip_until_key = state["last_key"]
                continue

            params = make_decode_params(
                params_template, cache, block_table, default_cache_seqlens, default_positions, instance,
            )
            if module.caps.get("logits_output") and params.get("last_tokens_only"):
                x = x[..., -num:, :].contiguous() if (num := params.get("last_tokens_only")) else x
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)

        logits = x
        if logits is not None:
            if cpu_argmax:
                next_token = logits[:, -1].cpu().float().argmax(dim=-1)
                tokens.append(next_token[0].item())
                current_ids = decode_ids.new_tensor([[tokens[-1]]])
            else:
                next_token = logits[:, -1].float().argmax(dim=-1)
                tokens.append(next_token[0].item())
                current_ids = next_token[:, None]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return tokens, elapsed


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
    print(f"Sparse attention: {args.sparse_attention}, dense_attn={args.dense_attn}", flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    baseline_cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=1)
    graph_cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=1) if args.separate_decode_cache else baseline_cache

    max_chunk_size = min(args.cache_size, 2048)
    start = time.perf_counter()
    model.load(
        reserve_per_device=reserve,
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=max_chunk_size,
        verbose=args.verbose_load,
    )
    print(f"Loaded in {time.perf_counter() - start:.1f}s", flush=True)

    tokenizer = Tokenizer.from_config(config)
    _, input_ids = render_prompt(tokenizer, args.prompt_tokens)

    required_cache = input_ids.shape[-1] + args.decode_tokens - 1
    if required_cache > args.cache_size:
        raise RuntimeError(f"Need {required_cache} cache tokens but cache size is {args.cache_size}")

    print(f"Prompt tokens: {input_ids.shape[-1]}, decode tokens: {args.decode_tokens}", flush=True)

    segment = find_transformer_segment(model, args.segment_start_layer, args.segment_end_layer)
    segments = [segment]
    if (args.second_segment_start_layer is None) != (args.second_segment_end_layer is None):
        raise RuntimeError("Both --second-segment-start-layer and --second-segment-end-layer are required")
    if args.second_segment_start_layer is not None:
        segments.append(find_transformer_segment(model, args.second_segment_start_layer, args.second_segment_end_layer))

    segment_descriptions = []
    for seg in segments:
        layers = [entry[0].layer_idx for entry in seg]
        segment_descriptions.append(f"{layers[0]}-{layers[-1]}@{seg[0][0].device}")
    print(f"Target segment(s): {', '.join(segment_descriptions)}", flush=True)

    prefill_ids = input_ids[:, :-1]
    decode_ids = input_ids[:, -1:]
    prefill_len = prefill_ids.shape[-1]

    num_pages = args.cache_size // PAGE_SIZE
    block_table = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)

    prefill_chunk_size = args.prefill_chunk_size or prefill_ids.shape[-1]
    attention_params = {
        "minimax_m3_sparse_attention": args.sparse_attention,
    }
    if args.dense_attn:
        attention_params["minimax_m3_dense_attn"] = True

    prefill_elapsed = prefill_cache(
        model, baseline_cache, prefill_ids, block_table, prefill_chunk_size, attention_params,
    )
    if args.separate_decode_cache:
        graph_prefill_elapsed = prefill_cache(
            model, graph_cache, prefill_ids, block_table, prefill_chunk_size, attention_params,
        )
    else:
        graph_prefill_elapsed = prefill_elapsed
    print(
        f"Prefill: {prefill_len} tokens in {prefill_elapsed:.2f}s "
        f"({prefill_len / prefill_elapsed:.1f} tok/s)",
        flush=True,
    )
    if args.separate_decode_cache:
        print(
            f"Graph cache prefill: {prefill_len} tokens in {graph_prefill_elapsed:.2f}s "
            f"({prefill_len / graph_prefill_elapsed:.1f} tok/s)",
            flush=True,
        )

    params_template = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        **attention_params,
    }

    print("\n--- Baseline decode (model.forward, no CUDA graph) ---", flush=True)
    baseline_tokens, baseline_time = run_decode_baseline(
        model, baseline_cache, decode_ids, params_template, args.decode_tokens,
        block_table, prefill_len,
    )
    print(
        f"Baseline: {args.decode_tokens} tokens in {baseline_time:.2f}s "
        f"({args.decode_tokens / baseline_time:.1f} tok/s)",
        flush=True,
    )
    print(f"First 20 tokens: {baseline_tokens[:20]}", flush=True)

    print(
        f"\n--- CUDA graph decode (segment(s) {', '.join(segment_descriptions)} captured) ---",
        flush=True,
    )
    graph_tokens, graph_time = run_decode_graph_segments(
        model, graph_cache, decode_ids, params_template, args.decode_tokens,
        block_table, prefill_len, segments,
        sync_all_devices=args.graph_sync_all_devices,
        progress_every=args.graph_progress_every,
        graph_warmups=args.graph_warmups,
        cpu_argmax=args.graph_cpu_argmax,
        sync_replay=not args.graph_no_replay_sync,
    )
    print(
        f"Graph:   {args.decode_tokens} tokens in {graph_time:.2f}s "
        f"({args.decode_tokens / graph_time:.1f} tok/s)",
        flush=True,
    )
    print(f"First 20 tokens: {graph_tokens[:20]}", flush=True)

    match = baseline_tokens == graph_tokens
    if match:
        print(f"\nOK TOKEN MATCH: All {len(baseline_tokens)} tokens identical", flush=True)
    else:
        print("\nX TOKEN MISMATCH:", flush=True)
        for i, (a, b) in enumerate(zip(baseline_tokens, graph_tokens)):
            if a != b:
                print(f"  pos={i} baseline={a} graph={b}", flush=True)
                break

    if args.save_tokens:
        for name, toks in [("baseline", baseline_tokens), ("graph", graph_tokens)]:
            fp = f"{args.save_tokens}_{name}.tokens"
            with open(fp, "w") as f:
                json.dump(toks, f)
            print(f"Saved {len(toks)} tokens to {fp}")

    print("\n--- Summary ---")
    print(f"Baseline: {args.decode_tokens / baseline_time:.1f} tok/s")
    print(f"Graph:    {args.decode_tokens / graph_time:.1f} tok/s")
    print(f"Match:    {'YES' if match else 'NO'}")


if __name__ == "__main__":
    main()
