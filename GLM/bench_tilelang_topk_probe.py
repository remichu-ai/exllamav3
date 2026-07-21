#!/usr/bin/env python3
"""Bounded correctness/latency probe for TileLang's DeepSeek-V3.2 top-k."""

from __future__ import annotations

import argparse
import importlib.util
import statistics
from pathlib import Path

import torch


TILELANG_TOPK = Path(
    "/mnt/nvme2n1/gallama2/minimaxm3/tilelang/examples/deepseek_v32/topk_selector.py"
)
TILELANG_SCRATCH_INDICES = 4096


def load_tilelang_topk():
    spec = importlib.util.spec_from_file_location("tilelang_topk_selector", TILELANG_TOPK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {TILELANG_TOPK}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.tl_topk_impl


def threshold_bucket_size(scores: torch.Tensor, k: int) -> tuple[int, int, int]:
    """Replicate TileLang's initial float16-high-byte radix pass on CPU."""
    row = scores.detach().float().cpu().contiguous()
    half_bits = row.half().contiguous().view(torch.uint16).to(torch.int32)
    sortable = torch.where(row < 0, (~half_bits) & 0xFFFF, half_bits | 0x8000)
    high_byte = sortable >> 8
    counts = torch.bincount(high_byte, minlength=256)
    suffix = counts.flip(0).cumsum(0).flip(0)
    strict_above = torch.cat((suffix[1:], torch.zeros(1, dtype=suffix.dtype)))
    threshold = ((suffix >= k) & (strict_above < k)).nonzero().flatten()
    if threshold.numel() != 1:
        raise RuntimeError(f"expected one threshold bucket, got {threshold.tolist()}")
    bucket = int(threshold.item())
    return bucket, int(counts[bucket].item()), int(strict_above[bucket].item())


def median_us(fn, repeats: int) -> float:
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) * 1000 for start, end in zip(starts, ends))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--widths", type=int, nargs="+", default=(32768, 65536))
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--graph-replays", type=int, default=100)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("/home/remichu/logs/glm-vllm-layer1-scores.pt"),
    )
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    print(
        f"device={device} name={torch.cuda.get_device_name(device)!r} "
        f"capability={torch.cuda.get_device_capability(device)} source={TILELANG_TOPK}",
        flush=True,
    )

    fixture = torch.load(args.fixture, map_location="cpu", weights_only=False)["scores"]
    bucket, candidates, above = threshold_bucket_size(fixture[0], args.k)
    print(
        f"fixture={args.fixture} width={fixture.shape[1]} threshold_bucket={bucket} "
        f"candidates={candidates} strict_above={above} scratch={TILELANG_SCRATCH_INDICES} "
        f"safe_to_launch={candidates <= TILELANG_SCRATCH_INDICES}",
        flush=True,
    )

    kernel = load_tilelang_topk()
    for width in args.widths:
        generator = torch.Generator(device=device)
        generator.manual_seed(1234 + width)
        scores = torch.randn(1, width, dtype=torch.float32, device=device, generator=generator)
        bucket, candidates, above = threshold_bucket_size(scores[0], args.k)
        if candidates > TILELANG_SCRATCH_INDICES:
            print(
                f"width={width} SKIP threshold_bucket={bucket} candidates={candidates} "
                f"scratch={TILELANG_SCRATCH_INDICES}",
                flush=True,
            )
            continue

        starts = torch.zeros(1, dtype=torch.int32, device=device)
        ends = torch.full((1,), width, dtype=torch.int32, device=device)
        output = torch.empty(1, args.k, dtype=torch.int32, device=device)

        def run_tilelang():
            kernel(scores, output, starts, ends)

        for _ in range(args.warmup):
            run_tilelang()
        torch.cuda.synchronize()
        reference = scores.topk(args.k, dim=-1).indices.to(torch.int32)
        set_exact = torch.equal(output.long().sort().values, reference.long().sort().values)

        tilelang_us = median_us(run_tilelang, args.repeats)
        torch_us = median_us(lambda: scores.topk(args.k, dim=-1), args.repeats)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_tilelang()
        graph.replay()
        torch.cuda.synchronize()
        first = output.clone()
        ordered_changes = 0
        set_changes = 0
        for _ in range(args.graph_replays):
            graph.replay()
            torch.cuda.synchronize()
            ordered_changes += int(not torch.equal(output, first))
            set_changes += int(
                not torch.equal(output.long().sort().values, first.long().sort().values)
            )

        print(
            f"width={width} threshold_bucket={bucket} candidates={candidates} "
            f"strict_above={above} set_exact={set_exact} tilelang_us={tilelang_us:.2f} "
            f"torch_us={torch_us:.2f} same_input_graph_replays={args.graph_replays} "
            f"ordered_changes={ordered_changes} set_changes={set_changes}",
            flush=True,
        )


if __name__ == "__main__":
    main()
