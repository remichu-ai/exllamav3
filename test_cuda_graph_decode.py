"""
Phase 1: Layer-local CUDA graph capture prototype for MiniMax-M3 decode.

Captures one TransformerBlock's forward pass as a CUDA graph and replays it
during decode, comparing output tokens against non-graph baseline.

Key finding: TransformerBlock.forward() modifies its input in-place (residual add),
so static_input must be re-copied before each warmup/capture call. The model uses
float32 (not half), so static_input dtype must match.

Usage:
  CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. conda run -n exl_minimax \
    python test_cuda_graph_decode.py \
    --reserve-per-device 3,2,1,1,1,1 \
    --cache-size 12800 --prompt-tokens 12000 --decode-tokens 64
"""

import argparse
import json
import time

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.transformer import TransformerBlock

DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"


def parse_args():
    parser = argparse.ArgumentParser(description="CUDA graph decode prototype")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=12800)
    parser.add_argument("--prompt-tokens", type=int, default=12000)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--reserve-per-device", default="3,2,1,1,1,1")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096)
    parser.add_argument("--layer-idx", type=int, default=None,
                        help="Which transformer layer to graph-capture (default: first one)")
    parser.add_argument("--save-tokens", default=None, help="Prefix for saving token files")
    parser.add_argument("--verbose-load", action="store_true", help="Enable verbose autosplit loader diagnostics")
    parser.add_argument("--sparse-attention", default="hybrid_qtile",
                        help="MiniMax-M3 sparse attention mode for prefill/decode params")
    parser.add_argument("--dense-attn", action="store_true",
                        help="Set minimax_m3_dense_attn=True to bypass MiniMax-M3 sparse/indexer paths")
    parser.add_argument("--graph-sync-all-devices", action="store_true",
                        help="Synchronize all CUDA devices around graph replay instead of only target device")
    parser.add_argument("--graph-progress-every", type=int, default=0,
                        help="Print graph decode progress every N steps; 0 disables")
    parser.add_argument("--graph-warmups", type=int, default=3,
                        help="Number of warmup forwards before graph capture")
    parser.add_argument("--separate-decode-cache", action="store_true",
                        help="Use a separately-prefilled cache for graph decode after baseline decode")
    parser.add_argument("--graph-stop-after-target", action="store_true",
                        help="Diagnostic mode: replay the target layer graph, then stop before downstream modules and drive the next step from baseline tokens")
    parser.add_argument("--graph-stop-after-target-plus-modules", type=int, default=0,
                        help="With --graph-stop-after-target, run this many downstream fwd_modules after the target graph replay before stopping")
    parser.add_argument("--graph-force-baseline-tokens", action="store_true",
                        help="Diagnostic mode: run full graph decode logits but feed baseline tokens as the next inputs")
    parser.add_argument("--graph-sync-after-logits", action="store_true",
                        help="Diagnostic mode: synchronize after graph logits/argmax before the next decode step")
    parser.add_argument("--graph-cpu-argmax", action="store_true",
                        help="Diagnostic mode: copy logits to CPU before argmax instead of launching CUDA argmax")
    return parser.parse_args()


def render_prompt(tokenizer, min_prompt_tokens):
    filler_lines = []
    for idx in range(1, 20000):
        filler_lines.append(f"Line {idx}: MiniMax-M3 CUDA graph benchmark filler text.")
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


def find_transformer_block(model, target_layer_idx):
    """Find a TransformerBlock module that resides on a GPU."""
    best = None
    for module, instance, idx in model.fwd_modules:
        if not isinstance(module, TransformerBlock):
            continue
        if module.layer_idx is None:
            continue
        if module.device is None or module.device.type != "cuda":
            continue
        info = (module, instance, idx)
        if target_layer_idx is not None and module.layer_idx == target_layer_idx:
            return info
        if best is None:
            best = info
    return best


@torch.inference_mode()
def run_decode_baseline(model, cache, decode_ids, params_template, num_steps, block_table, prefill_len):
    """Run decode without CUDA graph, returning token IDs and timing."""
    tokens = []

    torch.cuda.synchronize()
    start = time.perf_counter()

    current_ids = decode_ids.clone()
    for step in range(num_steps):
        params = dict(params_template)
        params["layer_instance"] = 0
        params["cache"] = cache
        params["block_table"] = block_table

        seqlen = prefill_len + step
        cache_seqlens = torch.tensor([seqlen], dtype=torch.int32)
        positions = torch.tensor([seqlen], dtype=torch.int32)
        params["cache_seqlens"] = cache_seqlens
        params["positions"] = positions
        params.pop("dev_cache", None)

        logits = model.forward(current_ids, params=params)
        if logits is not None:
            next_token = logits[:, -1].float().argmax(dim=-1)
            tokens.append(next_token[0].item())
            current_ids = next_token[:, None]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return tokens, elapsed


@torch.inference_mode()
def prefill_cache(model, cache, prefill_ids, block_table, prefill_chunk_size, attention_params):
    torch.cuda.synchronize()
    prefill_start = time.perf_counter()
    for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
        chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
        chunk = prefill_ids[:, chunk_start:chunk_end]
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.full((1,), chunk_start, dtype=torch.int32),
            "positions": torch.full((1,), chunk_start, dtype=torch.int32),
            **attention_params,
        }
        model.prefill(chunk, params=params)
    torch.cuda.synchronize()
    return time.perf_counter() - prefill_start


def sync_graph_boundary(device, sync_all_devices):
    if sync_all_devices:
        torch.cuda.synchronize()
    else:
        torch.cuda.synchronize(device)

@torch.inference_mode()
def run_decode_graph_layer(
    model,
    cache,
    decode_ids,
    params_template,
    num_steps,
    block_table,
    prefill_len,
    target_module,
    target_instance,
    target_idx,
    hidden_size,
    target_device,
    sync_all_devices=False,
    progress_every=0,
    graph_warmups=3,
    stop_after_target=False,
    drive_tokens=None,
    stop_after_target_plus_modules=0,
    force_drive_tokens=False,
    sync_after_logits=False,
    cpu_argmax=False,
):
    """
    Run decode with CUDA graph capture on ONE transformer layer.
    Other layers run normally. The target layer uses graph replay.
    """
    tokens = []

    # Graph-friendly persistent tensors
    cache_seqlens = torch.zeros(1, dtype=torch.int32, device=target_device)
    positions = torch.zeros(1, dtype=torch.int32, device=target_device)

    # Static tensors for graph — created on first use with correct dtype
    static_input = None
    static_output = None
    graph = None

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
        stopped_for_diagnostic = False
        target_replayed = False
        downstream_after_target = 0
        for module, instance, idx in model.fwd_modules:
            params = dict(params_template)
            params["layer_instance"] = instance
            params["cache"] = cache
            params["block_table"] = block_table
            params["cache_seqlens"] = cache_seqlens
            params["positions"] = positions
            params.pop("dev_cache", None)

            if module.caps.get("logits_output") and params.get("last_tokens_only"):
                x = x[..., -num:, :].contiguous() if (num := params.get("last_tokens_only")) else x

            x = module.prepare_for_device(x, params)

            if (module, instance, idx) == (target_module, target_instance, target_idx):
                if graph is None:
                    # CRITICAL: TransformerBlock.forward() modifies input in-place (residual add).
                    # Must re-copy static_input before each warmup call and before capture.
                    if static_input is None:
                        static_input = torch.empty_like(x)
                    static_input.copy_(x)
                    sync_graph_boundary(target_device, sync_all_devices)
                    print(f"  [graph] Warmup on {target_device} (seqlen={seqlen})...", flush=True)
                    for warmup_i in range(graph_warmups):
                        static_input.copy_(x)
                        sync_graph_boundary(target_device, sync_all_devices)
                        _ = module.forward(static_input, params)
                        sync_graph_boundary(target_device, sync_all_devices)
                        print(f"  [graph] Warmup {warmup_i + 1}/{graph_warmups} done", flush=True)
                    static_input.copy_(x)
                    print(f"  [graph] Capturing graph...", flush=True)
                    sync_graph_boundary(target_device, sync_all_devices)
                    try:
                        with torch.cuda.device(target_device):
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                static_output = module.forward(static_input, params)
                        sync_graph_boundary(target_device, sync_all_devices)
                        print(f"  [graph] Graph captured successfully", flush=True)
                    except Exception as e:
                        print(f"  [graph] Graph capture FAILED: {e}", flush=True)
                        raise

                    # Do not use the output produced during capture. The captured call
                    # can see capture-time side effects/cache state differently; replay
                    # is the path we need to validate and the path used after step 0.
                    static_input.copy_(x)
                    sync_graph_boundary(target_device, sync_all_devices)
                    with torch.cuda.device(target_device):
                        graph.replay()
                    sync_graph_boundary(target_device, sync_all_devices)
                    x = static_output
                else:
                    static_input.copy_(x)
                    sync_graph_boundary(target_device, sync_all_devices)
                    with torch.cuda.device(target_device):
                        graph.replay()
                    sync_graph_boundary(target_device, sync_all_devices)
                    x = static_output

                target_replayed = True
                if stop_after_target and stop_after_target_plus_modules <= 0:
                    if drive_tokens is None or step >= len(drive_tokens):
                        raise RuntimeError("--graph-stop-after-target requires baseline drive tokens")
                    tokens.append(drive_tokens[step])
                    current_ids = decode_ids.new_tensor([[drive_tokens[step]]])
                    stopped_for_diagnostic = True
                    break
            else:
                x = module.forward(x, params)
                if stop_after_target and target_replayed:
                    downstream_after_target += 1
                    if getattr(module, "device", None) is not None and module.device.type == "cuda":
                        sync_graph_boundary(module.device, sync_all_devices)
                    else:
                        torch.cuda.synchronize()
                    if downstream_after_target >= stop_after_target_plus_modules:
                        if drive_tokens is None or step >= len(drive_tokens):
                            raise RuntimeError("--graph-stop-after-target requires baseline drive tokens")
                        tokens.append(drive_tokens[step])
                        current_ids = decode_ids.new_tensor([[drive_tokens[step]]])
                        stopped_for_diagnostic = True
                        break

        if stop_after_target:
            if not stopped_for_diagnostic:
                raise RuntimeError("Diagnostic stop point was not reached")
            continue

        logits = x
        if logits is not None:
            if cpu_argmax:
                next_token = logits[:, -1].cpu().float().argmax(dim=-1)
            else:
                next_token = logits[:, -1].float().argmax(dim=-1)
            tokens.append(next_token[0].item())
            if force_drive_tokens:
                if drive_tokens is None or step >= len(drive_tokens):
                    raise RuntimeError("--graph-force-baseline-tokens requires baseline drive tokens")
                current_ids = decode_ids.new_tensor([[drive_tokens[step]]])
            else:
                if cpu_argmax:
                    current_ids = decode_ids.new_tensor([[tokens[-1]]])
                else:
                    current_ids = next_token[:, None]
            if sync_after_logits:
                if logits.device.type == "cuda":
                    sync_graph_boundary(logits.device, sync_all_devices)
                else:
                    torch.cuda.synchronize()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return tokens, elapsed


def main():
    args = parse_args()

    if args.cache_size % PAGE_SIZE != 0:
        raise ValueError(f"--cache-size must be a multiple of PAGE_SIZE={PAGE_SIZE}")

    reserve = [float(x) for x in args.reserve_per_device.split(",")]

    print(f"Model dir: {args.model_dir}", flush=True)
    print(f"CUDA devices: {torch.cuda.device_count()} "
          f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)
    print(f"Sparse attention: {args.sparse_attention}, dense_attn={args.dense_attn}", flush=True)

    # ---- Load model ----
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

    # ---- Find target transformer block ----
    target = find_transformer_block(model, args.layer_idx)
    if target is None:
        raise RuntimeError("No TransformerBlock found on a GPU device")
    target_module, target_instance, target_idx = target
    target_device = target_module.device
    target_layer_idx = target_module.layer_idx

    if target_module.attn is not None:
        hidden_size = target_module.attn.hidden_size
    else:
        hidden_size = None
        for m in target_module.modules:
            if hasattr(m, 'in_features'):
                hidden_size = m.in_features
                break
        if hidden_size is None:
            raise RuntimeError("Cannot determine hidden_size for target layer")

    print(f"Target layer: idx={target_layer_idx} device={target_device} hidden_size={hidden_size}", flush=True)

    # ---- Prefill ----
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
    print(f"Prefill: {prefill_len} tokens in {prefill_elapsed:.2f}s "
          f"({prefill_len / prefill_elapsed:.1f} tok/s)", flush=True)
    if args.separate_decode_cache:
        print(f"Graph cache prefill: {prefill_len} tokens in {graph_prefill_elapsed:.2f}s "
              f"({prefill_len / graph_prefill_elapsed:.1f} tok/s)", flush=True)

    # ---- Baseline decode ----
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
    print(f"Baseline: {args.decode_tokens} tokens in {baseline_time:.2f}s "
          f"({args.decode_tokens / baseline_time:.1f} tok/s)", flush=True)
    print(f"First 20 tokens: {baseline_tokens[:20]}", flush=True)

    # ---- Graph decode ----
    if args.graph_stop_after_target:
        mode_label = f"stop-after-target diagnostic (+{args.graph_stop_after_target_plus_modules} downstream modules)"
    elif args.graph_force_baseline_tokens:
        mode_label = "full decode logits, baseline-driven next tokens"
    else:
        mode_label = "full decode"
    print(f"\n--- CUDA graph decode ({mode_label}, layer {target_layer_idx} captured) ---", flush=True)
    graph_tokens, graph_time = run_decode_graph_layer(
        model, graph_cache, decode_ids, params_template, args.decode_tokens,
        block_table, prefill_len,
        target_module, target_instance, target_idx,
        hidden_size, target_device,
        sync_all_devices=args.graph_sync_all_devices,
        progress_every=args.graph_progress_every,
        graph_warmups=args.graph_warmups,
        stop_after_target=args.graph_stop_after_target,
        drive_tokens=baseline_tokens if (args.graph_stop_after_target or args.graph_force_baseline_tokens) else None,
        stop_after_target_plus_modules=args.graph_stop_after_target_plus_modules,
        force_drive_tokens=args.graph_force_baseline_tokens,
        sync_after_logits=args.graph_sync_after_logits,
        cpu_argmax=args.graph_cpu_argmax,
    )
    print(f"Graph:   {args.decode_tokens} tokens in {graph_time:.2f}s "
          f"({args.decode_tokens / graph_time:.1f} tok/s)", flush=True)
    print(f"First 20 tokens: {graph_tokens[:20]}", flush=True)

    # ---- Verify ----
    match = baseline_tokens == graph_tokens
    if args.graph_stop_after_target:
        print(
            "\nDIAGNOSTIC ONLY: target graph replay stopped before full decode completion "
            f"after {args.graph_stop_after_target_plus_modules} downstream modules; "
            "tokens were baseline-driven, not graph-generated",
            flush=True,
        )
    elif match:
        print(f"\nOK TOKEN MATCH: All {len(baseline_tokens)} tokens identical", flush=True)
    else:
        print(f"\nX TOKEN MISMATCH:", flush=True)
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

    print(f"\n--- Summary ---")
    print(f"Baseline: {args.decode_tokens / baseline_time:.1f} tok/s")
    print(f"Graph:    {args.decode_tokens / graph_time:.1f} tok/s")
    print(f"Match:    {'N/A (baseline-driven stop diagnostic)' if args.graph_stop_after_target else ('YES' if match else 'NO')}")


if __name__ == "__main__":
    main()
