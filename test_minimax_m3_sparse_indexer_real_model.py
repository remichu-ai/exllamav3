import argparse
import math
import time

import torch

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE


DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"
DEFAULT_USE_PER_DEVICE = "88,28,21,21,21,21"


def parse_key_int_map(value):
    result = {}
    if not value:
        return result
    for item in value.split(","):
        key, raw_int = item.split("=", 1)
        result[key.strip()] = int(raw_int)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="MiniMax-M3 sparse indexer real-model smoke test")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=1024)
    parser.add_argument("--min-prompt-tokens", type=int, default=320)
    parser.add_argument("--use-per-device", default=DEFAULT_USE_PER_DEVICE)
    parser.add_argument("--max-chunk-size", type=int, default=None)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--tensor-p", action="store_true")
    parser.add_argument("--tp-dev-limits", default="attn=4,moe=6,mlp=4,linear=4")
    parser.add_argument("--tp-backend", default="native")
    parser.add_argument("--tp-output-device", type=int, default=None)
    parser.add_argument("--moe-tensor-split", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--decode", action="store_true", help="Also run one-token decode after prefill")
    parser.add_argument("--sparse-attn", choices=("dense", "ref", "triton"), default=None, help="Runtime sparse-attention mode")
    parser.add_argument("--sparse-attn-ref", action="store_true", help="Use Phase 4A PyTorch sparse attention reference path")
    parser.add_argument("--sparse-attn-triton", action="store_true", help="Use Triton sparse attention path")
    return parser.parse_args()


def render_prompt(tokenizer, min_prompt_tokens):
    filler_lines = []
    for idx in range(1, 400):
        filler_lines.append(f"Line {idx}: MiniMax-M3 sparse indexer validation filler text.")
        user_prompt = (
            "Remember this validation code: INDEXER-42.\n"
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


def validate_topk(params, config, query_len, max_seq_len):
    expected_layers = [
        idx
        for idx, enabled in enumerate(config.sparse_attention_freq)
        if enabled
    ]
    topk_by_layer = params.get("minimax_m3_topk", {})
    missing = [idx for idx in expected_layers if idx not in topk_by_layer]
    if missing:
        raise RuntimeError(f"Missing top-k output for sparse layers: {missing[:10]}")

    expected_topk = config.sparse_topk_blocks
    max_sparse_blocks = math.ceil(max_seq_len / config.sparse_block_size)
    for layer_idx in expected_layers:
        topk = topk_by_layer[layer_idx]
        if topk.ndim != 3:
            raise RuntimeError(f"Layer {layer_idx} top-k rank mismatch: {tuple(topk.shape)}")
        if topk.shape[1] != query_len:
            raise RuntimeError(
                f"Layer {layer_idx} query length mismatch: expected {query_len}, got {topk.shape[1]}"
            )
        if topk.shape[2] != expected_topk:
            raise RuntimeError(
                f"Layer {layer_idx} top-k count mismatch: expected {expected_topk}, got {topk.shape[2]}"
            )
        if topk.shape[0] <= 0:
            raise RuntimeError(f"Layer {layer_idx} has no index heads")
        valid = topk[topk >= 0]
        if valid.numel() and valid.max().item() >= max_sparse_blocks:
            raise RuntimeError(f"Layer {layer_idx} has out-of-range sparse block id")

    sample_layer = expected_layers[0]
    sample = topk_by_layer[sample_layer][0, -1].detach().cpu().tolist()
    print(
        "topk",
        "layers",
        len(expected_layers),
        "sample_layer",
        sample_layer,
        "shape",
        tuple(topk_by_layer[sample_layer].shape),
        "last_query_head0",
        sample,
        flush=True,
    )


def main():
    args = parse_args()
    if args.cache_size % PAGE_SIZE != 0:
        raise ValueError(f"--cache-size must be a multiple of PAGE_SIZE={PAGE_SIZE}")

    use_per_device = [float(part) for part in args.use_per_device.split(",")]
    print("model_dir", args.model_dir, flush=True)
    print(
        "cuda devices",
        torch.cuda.device_count(),
        [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        flush=True,
    )

    config = Config.from_directory(args.model_dir)
    print(
        "config",
        type(config).__name__,
        config.arch_string,
        getattr(config, "tensor_prefix", None),
        config.hidden_size,
        config.num_hidden_layers,
        "sparse_layers",
        sum(1 for enabled in config.sparse_attention_freq if enabled),
        flush=True,
    )

    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=args.max_batch_size)
    max_chunk_size = args.max_chunk_size or min(args.cache_size, 2048)
    tp_dev_limits = parse_key_int_map(args.tp_dev_limits) if args.tensor_p else None
    tp_options = {"moe_tensor_split": args.moe_tensor_split} if args.tensor_p else None
    print(
        "loading",
        "tensor_p" if args.tensor_p else "layer_split",
        "use_per_device",
        use_per_device,
        "tp_dev_limits",
        tp_dev_limits,
        "tp_options",
        tp_options,
        flush=True,
    )

    start = time.time()
    model.load(
        use_per_device=use_per_device,
        progressbar=True,
        max_batch_size=args.max_batch_size,
        max_chunk_size=max_chunk_size,
        verbose=args.verbose,
        tensor_p=args.tensor_p,
        tp_dev_limits=tp_dev_limits,
        tp_backend=args.tp_backend,
        tp_output_device=args.tp_output_device,
        tp_options=tp_options,
    )
    print(f"loaded in {time.time() - start:.1f}s", flush=True)

    tokenizer = Tokenizer.from_config(config)
    _, input_ids = render_prompt(tokenizer, args.min_prompt_tokens)
    if input_ids.shape[-1] >= args.cache_size:
        raise RuntimeError(
            f"Prompt has {input_ids.shape[-1]} tokens but cache size is {args.cache_size}; increase --cache-size"
        )

    prefill_ids = input_ids[:, :-1]
    num_pages = args.cache_size // PAGE_SIZE
    block_table = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)
    cache_seqlens = torch.zeros((1,), dtype=torch.int32)
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": cache_seqlens,
        "minimax_m3_run_indexer": True,
        "minimax_m3_validate_topk": True,
    }
    sparse_attn_mode = args.sparse_attn
    if sparse_attn_mode is None and args.sparse_attn_triton:
        sparse_attn_mode = "triton"
    elif sparse_attn_mode is None and args.sparse_attn_ref:
        sparse_attn_mode = "ref"
    if sparse_attn_mode == "dense":
        params["minimax_m3_dense_attn"] = True
    elif sparse_attn_mode is not None:
        params["minimax_m3_sparse_attention"] = sparse_attn_mode

    print("prefill_tokens", prefill_ids.shape[-1], flush=True)
    start = time.time()
    model.prefill(prefill_ids, params=params)
    torch.cuda.synchronize()
    print(f"prefill_with_indexer in {time.time() - start:.2f}s", flush=True)
    if args.tensor_p:
        print("topk validation skipped: TP worker top-k is local to worker params", flush=True)
    else:
        validate_topk(params, config, prefill_ids.shape[-1], args.cache_size)

    if args.decode:
        decode_params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([prefill_ids.shape[-1]], dtype=torch.int32),
            "minimax_m3_run_indexer": True,
            "minimax_m3_validate_topk": True,
        }
        if sparse_attn_mode == "dense":
            decode_params["minimax_m3_dense_attn"] = True
        elif sparse_attn_mode is not None:
            decode_params["minimax_m3_sparse_attention"] = sparse_attn_mode
        start = time.time()
        model.forward(input_ids[:, -1:], params=decode_params)
        torch.cuda.synchronize()
        print(f"decode_with_indexer in {time.time() - start:.2f}s", flush=True)
        if args.tensor_p:
            print("decode topk validation skipped: TP worker top-k is local to worker params", flush=True)
        else:
            validate_topk(decode_params, config, 1, args.cache_size)


if __name__ == "__main__":
    main()
