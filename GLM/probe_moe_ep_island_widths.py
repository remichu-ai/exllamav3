#!/usr/bin/env python3
"""Width-scaling and producer-dependency realism probe for the two-PRO EP island.

Extends GLM/probe_moe_ep_island_two_gpu.py with three measurements the plan
left open:

1. `*_ordered` cases replay the exact runtime event sequence from
   PLAN_SM120_P2P_EP_ISLAND_RUNTIME_2026-07-14.md section 4.3: the owner stream
   first produces the hidden state with a real kernel, records `input_ready`,
   the peer stream waits on it before its P2P copies, and the owner waits on
   `peer_done` before combining. The original probe read a pre-materialized
   source with no cross-device ordering.
2. Arbitrary row widths (S=8, S=16) to test whether the EP saving scales into
   the speculative-decoding window sizes targeted by the verifier cost-down
   plan. The eager grouped kernel has no TEMP_ROWS_GRAPH cap.
3. A chunk-sized (2048 x 6144) P2P copy in both directions to bound the
   prefill dispatch/return transport cost per MoE layer.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from bench_bsz1_mgemm_splitk import load_experts
from probe_moe_ep_island_two_gpu import make_patterns, slice_projections, summarize
from probe_moe_sidecar_sm120_sm86 import (
    DEFAULT_MODEL,
    LS_BASELINE_MS,
    MEDIUM_MOE_LAYERS,
    GroupedExpertRunner,
    correctness_metrics,
    sync_devices,
)


def time_case(
    fn: Callable[[int], None],
    devices: tuple[torch.device, torch.device],
    warmup: int,
    iterations: int,
    repeats: int,
) -> list[float]:
    for index in range(warmup):
        fn(index)
    sync_devices(devices)

    samples = []
    for _ in range(repeats):
        sync_devices(devices)
        started = time.perf_counter()
        for index in range(iterations):
            fn(index)
        sync_devices(devices)
        samples.append((time.perf_counter() - started) * 1e6 / iterations)
    return samples


def run_width(
    rows: int,
    projections_primary: dict[str, list[dict[str, torch.Tensor]]],
    projections_peer: dict[str, list[dict[str, torch.Tensor]]],
    primary: torch.device,
    peer: torch.device,
    experts: int,
    split_expert: int,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict:
    source_master = torch.randn(
        rows,
        1,
        6144,
        dtype=torch.half,
        device=primary,
        generator=torch.Generator(device=primary).manual_seed(20260714 + rows),
    )
    source_primary = source_master.clone()
    source_peer = torch.empty_like(source_primary, device=peer)

    runner_all = GroupedExpertRunner.create(
        projections_primary, primary, rows, 8, source_primary
    )
    runner_local = GroupedExpertRunner.create(
        slice_projections(projections_primary, 0, split_expert),
        primary,
        rows,
        8,
        source_primary,
        0,
        split_expert,
    )
    runner_peer = GroupedExpertRunner.create(
        slice_projections(projections_peer, split_expert, experts),
        peer,
        rows,
        8,
        source_peer,
        split_expert,
        experts,
    )

    pattern_count = max(warmup, iterations)
    patterns_primary, route_stats = make_patterns(
        rows, experts, pattern_count, primary, split_expert
    )
    patterns_peer = [pattern.to(peer) for pattern in patterns_primary]
    selected_peer = torch.empty(rows, 8, dtype=torch.long, device=peer)
    weights_primary = torch.full(
        (rows, 8), 1.0 / 8.0, dtype=torch.half, device=primary
    )
    weights_peer = torch.empty_like(weights_primary, device=peer)

    id_lanes = 8 * 4
    routing_lanes = id_lanes + 8
    fused_primary = torch.empty(
        rows, 6144 + routing_lanes, dtype=torch.half, device=primary
    )
    fused_peer = torch.empty_like(fused_primary, device=peer)
    fused_hidden_primary = fused_primary[:, :6144].view(rows, 1, 6144)
    fused_hidden_peer = fused_peer[:, :6144].view(rows, 1, 6144)
    fused_selected_primary = fused_primary[:, 6144:6144 + id_lanes].view(torch.long)
    fused_selected_peer = fused_peer[:, 6144:6144 + id_lanes].view(torch.long)
    fused_weights_primary = fused_primary[:, 6144 + id_lanes:]
    fused_weights_peer = fused_peer[:, 6144 + id_lanes:]
    runner_peer_fused = GroupedExpertRunner.create(
        slice_projections(projections_peer, split_expert, experts),
        peer,
        rows,
        8,
        fused_hidden_peer,
        split_expert,
        experts,
    )

    stream_primary = torch.cuda.Stream(device=primary)
    stream_peer = torch.cuda.Stream(device=peer)
    with torch.cuda.device(primary):
        events_in = [torch.cuda.Event(blocking=False) for _ in range(pattern_count)]
    with torch.cuda.device(peer):
        events_out = [torch.cuda.Event(blocking=False) for _ in range(pattern_count)]

    peer_wire = torch.empty(rows, 6144, dtype=torch.bfloat16, device=peer)
    peer_recv = torch.empty(rows, 6144, dtype=torch.bfloat16, device=primary)
    combined = torch.empty(rows, 6144, dtype=torch.float, device=primary)
    source_peer.copy_(source_primary)
    weights_peer.copy_(weights_primary)
    peer_wire.zero_()
    sync_devices((primary, peer))

    def baseline(index: int) -> None:
        with torch.cuda.stream(stream_primary):
            runner_all.run(patterns_primary[index], weights_primary)

    def ep_e2e(index: int) -> None:
        with torch.cuda.stream(stream_peer):
            source_peer.copy_(source_primary, non_blocking=True)
            selected_peer.copy_(patterns_primary[index], non_blocking=True)
            weights_peer.copy_(weights_primary, non_blocking=True)
            runner_peer.run(selected_peer, weights_peer)
            peer_wire.copy_(runner_peer.output_rows)
            events_out[index].record(stream_peer)
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_primary[index], weights_primary)
            stream_primary.wait_event(events_out[index])
            peer_recv.copy_(peer_wire, non_blocking=True)
            combined.copy_(runner_local.output_rows)
            combined.add_(peer_recv)

    def baseline_ordered(index: int) -> None:
        with torch.cuda.stream(stream_primary):
            torch.mul(source_master, 1.0, out=source_primary)
            runner_all.run(patterns_primary[index], weights_primary)

    def ep_e2e_ordered(index: int) -> None:
        with torch.cuda.stream(stream_primary):
            torch.mul(source_master, 1.0, out=source_primary)
            events_in[index].record(stream_primary)
        with torch.cuda.stream(stream_peer):
            stream_peer.wait_event(events_in[index])
            source_peer.copy_(source_primary, non_blocking=True)
            selected_peer.copy_(patterns_primary[index], non_blocking=True)
            weights_peer.copy_(weights_primary, non_blocking=True)
            runner_peer.run(selected_peer, weights_peer)
            peer_wire.copy_(runner_peer.output_rows)
            events_out[index].record(stream_peer)
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_primary[index], weights_primary)
            stream_primary.wait_event(events_out[index])
            peer_recv.copy_(peer_wire, non_blocking=True)
            combined.copy_(runner_local.output_rows)
            combined.add_(peer_recv)

    def ep_ordered_hidden_wire(index: int) -> None:
        # Upper bound for any routing-wire reduction (peer-resident routing):
        # ordered producer dependency, but only the hidden rows cross P2P.
        with torch.cuda.stream(stream_primary):
            torch.mul(source_master, 1.0, out=source_primary)
            events_in[index].record(stream_primary)
        with torch.cuda.stream(stream_peer):
            stream_peer.wait_event(events_in[index])
            source_peer.copy_(source_primary, non_blocking=True)
            runner_peer.run(patterns_peer[index], weights_peer)
            peer_wire.copy_(runner_peer.output_rows)
            events_out[index].record(stream_peer)
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_primary[index], weights_primary)
            stream_primary.wait_event(events_out[index])
            peer_recv.copy_(peer_wire, non_blocking=True)
            combined.copy_(runner_local.output_rows)
            combined.add_(peer_recv)

    def ep_ordered_runtime_wire(index: int) -> None:
        # Exact current runtime sequence: three owner-side pack kernels write
        # aliases of one persistent wire, followed by one P2P payload copy.
        with torch.cuda.stream(stream_primary):
            torch.mul(source_master, 1.0, out=source_primary)
            fused_hidden_primary.copy_(source_primary)
            fused_selected_primary.copy_(patterns_primary[index])
            fused_weights_primary.copy_(weights_primary)
            events_in[index].record(stream_primary)
        with torch.cuda.stream(stream_peer):
            stream_peer.wait_event(events_in[index])
            fused_peer.copy_(fused_primary, non_blocking=True)
            runner_peer_fused.run(fused_selected_peer, fused_weights_peer)
            peer_wire.copy_(runner_peer_fused.output_rows)
            events_out[index].record(stream_peer)
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_primary[index], weights_primary)
            stream_primary.wait_event(events_out[index])
            peer_recv.copy_(peer_wire, non_blocking=True)
            combined.copy_(runner_local.output_rows)
            combined.add_(peer_recv)

    cases = {
        "baseline_all8_primary": baseline,
        "ep_static_e2e": ep_e2e,
        "baseline_all8_ordered": baseline_ordered,
        "ep_static_e2e_ordered": ep_e2e_ordered,
        "ep_ordered_hidden_wire": ep_ordered_hidden_wire,
        "ep_ordered_runtime_wire": ep_ordered_runtime_wire,
    }
    timings = {}
    for name, fn in cases.items():
        samples = time_case(fn, (primary, peer), warmup, iterations, repeats)
        timings[name] = summarize(samples)
        print(
            f"EP_WIDTHS_SAMPLE S={rows} case={name} "
            f"median_us={timings[name]['median_us']:.3f} "
            f"min_us={timings[name]['min_us']:.3f} "
            f"max_us={timings[name]['max_us']:.3f}",
            flush=True,
        )

    baseline_ordered(0)
    sync_devices((primary, peer))
    reference = runner_all.output_rows.detach().clone()
    ep_e2e_ordered(0)
    sync_devices((primary, peer))
    candidate = combined.detach().clone()
    correctness = correctness_metrics(reference, candidate)

    baseline_us = timings["baseline_all8_ordered"]["median_us"]
    ep_us = timings["ep_static_e2e_ordered"]["median_us"]
    delta_us = ep_us - baseline_us
    projected_ms = None
    if rows in LS_BASELINE_MS:
        projected_ms = LS_BASELINE_MS[rows] + MEDIUM_MOE_LAYERS * delta_us / 1000.0
    result = {
        "rows": rows,
        "route_stats": route_stats,
        "timings": timings,
        "correctness": correctness,
        "ordered_delta_us_per_moe_layer": delta_us,
        "ordered_speedup": baseline_us / ep_us,
        "ls_baseline_ms": LS_BASELINE_MS.get(rows),
        "projected_medium26_ms": projected_ms,
    }
    print(
        f"EP_WIDTHS_RESULT S={rows} ordered_baseline_us={baseline_us:.3f} "
        f"ordered_ep_us={ep_us:.3f} delta_us={delta_us:.3f} "
        f"speedup={baseline_us / ep_us:.4f} "
        f"projected_medium26_ms="
        f"{projected_ms if projected_ms is None else round(projected_ms, 3)} "
        f"critical_routes={route_stats['critical_mean']:.4f} "
        f"finite={int(correctness['finite'])} "
        f"relmean={correctness['relmean']:.6g} "
        f"cosine={correctness['cosine']:.8f}",
        flush=True,
    )
    return result


def run_bandwidth(
    primary: torch.device,
    peer: torch.device,
    chunk_rows: int,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict:
    hidden = 6144
    outbound_src = torch.randn(chunk_rows, hidden, dtype=torch.half, device=primary)
    outbound_dst = torch.empty_like(outbound_src, device=peer)
    return_src = torch.randn(chunk_rows, hidden, dtype=torch.bfloat16, device=peer)
    return_dst = torch.empty_like(return_src, device=primary)
    stream_primary = torch.cuda.Stream(device=primary)
    stream_peer = torch.cuda.Stream(device=peer)
    sync_devices((primary, peer))

    def outbound(_index: int) -> None:
        with torch.cuda.stream(stream_peer):
            outbound_dst.copy_(outbound_src, non_blocking=True)

    def inbound(_index: int) -> None:
        with torch.cuda.stream(stream_primary):
            return_dst.copy_(return_src, non_blocking=True)

    bytes_each = chunk_rows * hidden * 2
    results = {}
    for name, fn in (("outbound_fp16", outbound), ("return_bf16", inbound)):
        samples = time_case(fn, (primary, peer), warmup, iterations, repeats)
        stats = summarize(samples)
        stats["gb_per_s"] = bytes_each / (stats["median_us"] * 1e-6) / 1e9
        results[name] = stats
        print(
            f"EP_WIDTHS_BANDWIDTH case={name} rows={chunk_rows} "
            f"mib={bytes_each / 2**20:.1f} median_us={stats['median_us']:.3f} "
            f"gb_per_s={stats['gb_per_s']:.2f}",
            flush=True,
        )
    results["chunk_rows"] = chunk_rows
    results["bytes_each"] = bytes_each
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=30)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--split_expert", type=int)
    parser.add_argument("--rows", default="1,4,8,16")
    parser.add_argument("--chunk_rows", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--primary", default="cuda:0")
    parser.add_argument("--peer", default="cuda:1")
    parser.add_argument("--output_json", type=Path)
    args = parser.parse_args()

    split_expert = args.experts // 2 if args.split_expert is None else args.split_expert
    if not 0 < split_expert < args.experts:
        raise ValueError("split_expert must divide the expert range into two nonempty parts")
    row_widths = tuple(int(value) for value in args.rows.split(","))
    if not row_widths or any(value < 1 for value in row_widths):
        raise ValueError("rows must be positive integers")

    primary = torch.device(args.primary)
    peer = torch.device(args.peer)
    if primary.type != "cuda" or peer.type != "cuda" or primary == peer:
        raise ValueError("primary and peer must be distinct CUDA devices")
    peer_access = torch.cuda.can_device_access_peer(primary.index, peer.index)
    primary_name = torch.cuda.get_device_name(primary)
    peer_name = torch.cuda.get_device_name(peer)
    print(
        f"EP_WIDTHS_START primary={primary_name!r} peer={peer_name!r} "
        f"peer_access={int(peer_access)} model={args.model} layer={args.layer} "
        f"experts={args.experts} split=[0,{split_expert})+"
        f"[{split_expert},{args.experts}) rows={row_widths} "
        f"chunk_rows={args.chunk_rows} warmup={args.warmup} "
        f"iterations={args.iterations} repeats={args.repeats}",
        flush=True,
    )

    load_started = time.perf_counter()
    projections_primary = load_experts(
        args.model, args.layer, args.experts, str(primary)
    )
    projections_peer = load_experts(args.model, args.layer, args.experts, str(peer))
    print(
        f"EP_WIDTHS_WEIGHTS_LOADED seconds={time.perf_counter() - load_started:.3f}",
        flush=True,
    )

    results = {}
    for rows in row_widths:
        results[str(rows)] = run_width(
            rows,
            projections_primary,
            projections_peer,
            primary,
            peer,
            args.experts,
            split_expert,
            args.warmup,
            args.iterations,
            args.repeats,
        )
    bandwidth = run_bandwidth(
        primary, peer, args.chunk_rows, 5, 50, args.repeats
    )

    payload = {
        "model": str(args.model),
        "layer": args.layer,
        "experts": args.experts,
        "split_expert": split_expert,
        "primary": {"device": str(primary), "name": primary_name},
        "peer": {"device": str(peer), "name": peer_name},
        "cuda_peer_access": peer_access,
        "medium_moe_layers": MEDIUM_MOE_LAYERS,
        "results": results,
        "bandwidth": bandwidth,
    }
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
