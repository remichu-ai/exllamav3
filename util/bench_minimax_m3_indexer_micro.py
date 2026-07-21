from __future__ import annotations

import argparse
import json
import math
import time

import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.minimax_m3_indexer import SPARSE_BLOCK_SIZE
from exllamav3.modules.minimax_m3_indexer_triton import (
    minimax_m3_index_score_triton,
    minimax_m3_index_score_triton_parallel_blocks,
    minimax_m3_index_topk_triton,
)


def _parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _make_block_table(num_pages: int, layout: str, device: torch.device) -> torch.Tensor:
    if layout == "contiguous":
        pages = torch.arange(num_pages, dtype=torch.int32, device=device)
    elif layout == "reversed":
        pages = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=device)
    elif layout == "shuffled":
        pages = torch.randperm(num_pages, device=device).to(torch.int32)
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return pages.unsqueeze(0).contiguous()


def _time_cuda(fn, repeat: int) -> tuple[float, float, object]:
    elapsed = []
    result = None
    for _ in range(repeat):
        torch.cuda.synchronize()
        start_wall = time.perf_counter()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        elapsed.append((start.elapsed_time(end), (time.perf_counter() - start_wall) * 1000.0))
    cuda_ms = sum(item[0] for item in elapsed) / len(elapsed)
    wall_ms = sum(item[1] for item in elapsed) / len(elapsed)
    return cuda_ms, wall_ms, result


def _bench_case(
    q_len: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    topk: int,
    layout: str,
    prefix_mode: str,
    warmups: int,
    repeats: int,
    device: torch.device,
    score_backend: str,
) -> dict:
    num_pages = math.ceil(seq_len / PAGE_SIZE)
    max_seq_len = num_pages * PAGE_SIZE
    if prefix_mode == "late":
        prefix_len = max(0, seq_len - q_len)
    elif prefix_mode == "zero":
        prefix_len = 0
    else:
        raise ValueError(f"Unsupported prefix mode: {prefix_mode}")

    index_q = torch.randn((q_len, num_heads, head_dim), dtype=torch.float16, device=device)
    index_k_cache = torch.randn((num_pages, PAGE_SIZE, head_dim), dtype=torch.float16, device=device)
    block_table = _make_block_table(num_pages, layout, device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    prefix_lens = torch.tensor([prefix_len], dtype=torch.int32, device=device)

    score_fn = minimax_m3_index_score_triton
    if score_backend == "parallel_blocks":
        score_fn = minimax_m3_index_score_triton_parallel_blocks
    elif score_backend != "serial":
        raise ValueError(f"Unsupported score backend: {score_backend}")

    for _ in range(warmups):
        score = score_fn(
            index_q,
            index_k_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            q_len,
            max_seq_len,
        )
        topk_idx = minimax_m3_index_topk_triton(
            score,
            cu_seqlens_q,
            prefix_lens,
            q_len,
            topk,
            local_blocks=1,
        )
        _ = topk_idx
    torch.cuda.synchronize()

    score_ms, score_wall_ms, score = _time_cuda(
        lambda: score_fn(
            index_q,
            index_k_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            q_len,
            max_seq_len,
        ),
        repeats,
    )
    topk_ms, topk_wall_ms, topk_idx = _time_cuda(
        lambda: minimax_m3_index_topk_triton(
            score,
            cu_seqlens_q,
            prefix_lens,
            q_len,
            topk,
            local_blocks=1,
        ),
        repeats,
    )
    both_ms, both_wall_ms, both_topk = _time_cuda(
        lambda: minimax_m3_index_topk_triton(
            score_fn(
                index_q,
                index_k_cache,
                block_table,
                cu_seqlens_q,
                seq_lens,
                prefix_lens,
                q_len,
                max_seq_len,
            ),
            cu_seqlens_q,
            prefix_lens,
            q_len,
            topk,
            local_blocks=1,
        ),
        repeats,
    )
    torch.cuda.synchronize()

    same_topk = bool(torch.equal(topk_idx, both_topk))
    visible_blocks_last_q = math.ceil(seq_len / SPARSE_BLOCK_SIZE)
    score_bytes = score.numel() * score.element_size()
    return {
        "q_len": q_len,
        "seq_len": seq_len,
        "prefix_len": prefix_len,
        "max_seq_len": max_seq_len,
        "layout": layout,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "topk": topk,
        "score_backend": score_backend,
        "visible_blocks_last_q": visible_blocks_last_q,
        "score_shape": list(score.shape),
        "score_bytes": score_bytes,
        "score_cuda_ms": score_ms,
        "score_wall_ms": score_wall_ms,
        "topk_cuda_ms": topk_ms,
        "topk_wall_ms": topk_wall_ms,
        "score_plus_topk_cuda_ms": both_ms,
        "score_plus_topk_wall_ms": both_wall_ms,
        "topk_repeat_equal": same_topk,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic MiniMax-M3 Triton indexer microbenchmark")
    parser.add_argument("--q-lens", default="128,512,2048")
    parser.add_argument("--seq-lens", default="2048,8192,16384")
    parser.add_argument("--index-heads", type=int, default=4)
    parser.add_argument("--index-dim", type=int, default=128)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--layouts", default="contiguous")
    parser.add_argument("--prefix-mode", choices=["late", "zero"], default="late")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-backend", choices=["serial", "parallel_blocks"], default="serial")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(1234)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    print(
        json.dumps(
            {
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device),
                "page_size": PAGE_SIZE,
                "sparse_block_size": SPARSE_BLOCK_SIZE,
            }
        ),
        flush=True,
    )
    results = []
    for layout in [item.strip() for item in args.layouts.split(",") if item.strip()]:
        for seq_len in _parse_int_list(args.seq_lens):
            for q_len in _parse_int_list(args.q_lens):
                if q_len > seq_len:
                    continue
                result = _bench_case(
                    q_len=q_len,
                    seq_len=seq_len,
                    num_heads=args.index_heads,
                    head_dim=args.index_dim,
                    topk=args.topk,
                    layout=layout,
                    prefix_mode=args.prefix_mode,
                    warmups=args.warmups,
                    repeats=args.repeats,
                    device=device,
                    score_backend=args.score_backend,
                )
                results.append(result)
                print(json.dumps(result), flush=True)

    print(json.dumps({"summary": results}, indent=2))


if __name__ == "__main__":
    main()
