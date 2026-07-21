#!/usr/bin/env python3
"""Two-GPU whole-expert EP feasibility gate for one P2P island.

The primary GPU owns attention and one contiguous expert range. The peer owns
the complementary range. For every layer invocation the primary sends one
hidden-state batch plus routing metadata, both GPUs execute their selected
whole experts concurrently, and the peer returns one accumulated hidden row
per token.

This is still a component lower bound: it includes real static route imbalance
and both P2P transfers, but excludes persistent-worker command handling and the
full transformer runtime.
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
from probe_moe_sidecar_sm120_sm86 import (
    DEFAULT_MODEL,
    LS_BASELINE_MS,
    MEDIUM_MOE_LAYERS,
    S4_DEVELOPMENT_GATE_MS,
    GroupedExpertRunner,
    correctness_metrics,
    sync_devices,
)


def slice_projections(
    projections: dict[str, list[dict[str, torch.Tensor]]],
    start: int,
    end: int,
) -> dict[str, list[dict[str, torch.Tensor]]]:
    return {name: items[start:end] for name, items in projections.items()}


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }


def time_case(
    fn: Callable[[int, torch.cuda.Event], None],
    devices: tuple[torch.device, torch.device],
    events: list[torch.cuda.Event],
    warmup: int,
    iterations: int,
    repeats: int,
) -> list[float]:
    for index in range(warmup):
        fn(index, events[index])
    sync_devices(devices)

    samples = []
    for _ in range(repeats):
        sync_devices(devices)
        started = time.perf_counter()
        for index in range(iterations):
            fn(index, events[index])
        sync_devices(devices)
        samples.append((time.perf_counter() - started) * 1e6 / iterations)
    return samples


def make_patterns(
    rows: int,
    experts: int,
    count: int,
    device: torch.device,
    split_expert: int,
) -> tuple[list[torch.Tensor], dict[str, float | int]]:
    generator = torch.Generator().manual_seed(20260714 + rows)
    patterns = []
    local_counts = []
    for _ in range(count):
        selected = torch.stack(
            [torch.randperm(experts, generator=generator)[:8] for _ in range(rows)]
        )
        patterns.append(selected.to(device).contiguous())
        local_counts.extend((selected < split_expert).sum(dim=1).tolist())

    remote_counts = [8 - value for value in local_counts]
    critical_counts = [max(local, remote) for local, remote in zip(local_counts, remote_counts)]
    route_stats: dict[str, float | int] = {
        "samples": len(local_counts),
        "local_mean": statistics.mean(local_counts),
        "remote_mean": statistics.mean(remote_counts),
        "critical_mean": statistics.mean(critical_counts),
        "critical_max": max(critical_counts),
    }
    return patterns, route_stats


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
    source_primary = torch.randn(
        rows,
        1,
        6144,
        dtype=torch.half,
        device=primary,
        generator=torch.Generator(device=primary).manual_seed(20260714 + rows),
    )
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

    stream_primary = torch.cuda.Stream(device=primary)
    stream_peer = torch.cuda.Stream(device=peer)
    with torch.cuda.device(peer):
        events = [torch.cuda.Event(blocking=False) for _ in range(pattern_count)]

    peer_wire = torch.empty(rows, 6144, dtype=torch.bfloat16, device=peer)
    peer_recv = torch.empty(rows, 6144, dtype=torch.bfloat16, device=primary)
    combined = torch.empty(rows, 6144, dtype=torch.float, device=primary)
    source_peer.copy_(source_primary)
    weights_peer.copy_(weights_primary)
    peer_wire.zero_()
    sync_devices((primary, peer))

    def baseline(index: int, _event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_primary):
            runner_all.run(patterns_primary[index], weights_primary)

    def local_only(index: int, _event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_primary[index], weights_primary)

    def peer_only(index: int, _event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_peer):
            runner_peer.run(patterns_peer[index], weights_peer)

    def exchange_only(index: int, event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_peer):
            source_peer.copy_(source_primary, non_blocking=True)
            selected_peer.copy_(patterns_primary[index], non_blocking=True)
            weights_peer.copy_(weights_primary, non_blocking=True)
            event.record(stream_peer)
        with torch.cuda.stream(stream_primary):
            stream_primary.wait_event(event)
            peer_recv.copy_(peer_wire, non_blocking=True)

    def ep_e2e(index: int, event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_peer):
            source_peer.copy_(source_primary, non_blocking=True)
            selected_peer.copy_(patterns_primary[index], non_blocking=True)
            weights_peer.copy_(weights_primary, non_blocking=True)
            runner_peer.run(selected_peer, weights_peer)
            peer_wire.copy_(runner_peer.output_rows)
            event.record(stream_peer)
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_primary[index], weights_primary)
            stream_primary.wait_event(event)
            peer_recv.copy_(peer_wire, non_blocking=True)
            combined.copy_(runner_local.output_rows)
            combined.add_(peer_recv)

    cases = {
        "baseline_all8_primary": baseline,
        "local_static_partition": local_only,
        "peer_static_partition": peer_only,
        "exchange_roundtrip": exchange_only,
        "ep_static_e2e": ep_e2e,
    }
    timings = {}
    for name, fn in cases.items():
        samples = time_case(
            fn, (primary, peer), events, warmup, iterations, repeats
        )
        timings[name] = summarize(samples)
        print(
            f"EP_ISLAND_SAMPLE S={rows} case={name} "
            f"median_us={timings[name]['median_us']:.3f} "
            f"min_us={timings[name]['min_us']:.3f} "
            f"max_us={timings[name]['max_us']:.3f}",
            flush=True,
        )

    baseline(0, events[0])
    sync_devices((primary, peer))
    reference = runner_all.output_rows.detach().clone()
    ep_e2e(0, events[0])
    sync_devices((primary, peer))
    candidate = combined.detach().clone()
    correctness = correctness_metrics(reference, candidate)

    baseline_us = timings["baseline_all8_primary"]["median_us"]
    ep_us = timings["ep_static_e2e"]["median_us"]
    delta_us = ep_us - baseline_us
    projected_ms = LS_BASELINE_MS[rows] + MEDIUM_MOE_LAYERS * delta_us / 1000.0
    result = {
        "rows": rows,
        "route_stats": route_stats,
        "timings": timings,
        "correctness": correctness,
        "delta_us_per_moe_layer": delta_us,
        "ls_baseline_ms": LS_BASELINE_MS[rows],
        "projected_medium26_ms": projected_ms,
    }
    print(
        f"EP_ISLAND_RESULT S={rows} baseline_us={baseline_us:.3f} "
        f"ep_us={ep_us:.3f} delta_us={delta_us:.3f} "
        f"projected_medium26_ms={projected_ms:.3f} "
        f"local_routes={route_stats['local_mean']:.4f} "
        f"remote_routes={route_stats['remote_mean']:.4f} "
        f"critical_routes={route_stats['critical_mean']:.4f} "
        f"finite={int(correctness['finite'])} "
        f"relmean={correctness['relmean']:.6g} "
        f"cosine={correctness['cosine']:.8f}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=30)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--split_expert", type=int)
    parser.add_argument("--rows", default="1,4")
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
    if not row_widths or any(value not in (1, 4) for value in row_widths):
        raise ValueError("rows must be a comma-separated subset of 1,4")

    primary = torch.device(args.primary)
    peer = torch.device(args.peer)
    if primary.type != "cuda" or peer.type != "cuda" or primary == peer:
        raise ValueError("primary and peer must be distinct CUDA devices")
    peer_access = torch.cuda.can_device_access_peer(primary.index, peer.index)
    primary_name = torch.cuda.get_device_name(primary)
    peer_name = torch.cuda.get_device_name(peer)
    primary_cap = torch.cuda.get_device_capability(primary)
    peer_cap = torch.cuda.get_device_capability(peer)
    print(
        f"EP_ISLAND_START primary={primary_name!r} sm={primary_cap[0]}{primary_cap[1]} "
        f"peer={peer_name!r} sm={peer_cap[0]}{peer_cap[1]} "
        f"peer_access={int(peer_access)} model={args.model} layer={args.layer} "
        f"experts={args.experts} split=[0,{split_expert})+"
        f"[{split_expert},{args.experts}) rows={row_widths} "
        f"warmup={args.warmup} iterations={args.iterations} repeats={args.repeats}",
        flush=True,
    )

    load_started = time.perf_counter()
    projections_primary = load_experts(
        args.model, args.layer, args.experts, str(primary)
    )
    projections_peer = load_experts(args.model, args.layer, args.experts, str(peer))
    load_seconds = time.perf_counter() - load_started
    print(f"EP_ISLAND_WEIGHTS_LOADED seconds={load_seconds:.3f}", flush=True)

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

    correctness_pass = all(
        result["correctness"]["finite"]
        and result["correctness"]["cosine"] >= 0.999
        and result["correctness"]["relmean"] <= 0.01
        for result in results.values()
    )
    s1_limit_ms = LS_BASELINE_MS[1] * 1.05
    performance_pass = (
        "4" in results
        and results["4"]["projected_medium26_ms"] <= S4_DEVELOPMENT_GATE_MS
        and (
            "1" not in results
            or results["1"]["projected_medium26_ms"] <= s1_limit_ms
        )
    )
    decision = "PROCEED_RUNTIME_PROTOTYPE" if correctness_pass and performance_pass else "NO_GO"
    payload = {
        "model": str(args.model),
        "layer": args.layer,
        "experts": args.experts,
        "split_expert": split_expert,
        "primary": {
            "device": str(primary),
            "name": primary_name,
            "capability": list(primary_cap),
        },
        "peer": {
            "device": str(peer),
            "name": peer_name,
            "capability": list(peer_cap),
        },
        "cuda_peer_access": peer_access,
        "load_seconds": load_seconds,
        "medium_moe_layers": MEDIUM_MOE_LAYERS,
        "s4_gate_ms": S4_DEVELOPMENT_GATE_MS,
        "s1_limit_ms": s1_limit_ms,
        "correctness_pass": correctness_pass,
        "performance_pass": performance_pass,
        "decision": decision,
        "results": results,
    }
    print(
        f"EP_ISLAND_DECISION correctness_pass={int(correctness_pass)} "
        f"performance_pass={int(performance_pass)} decision={decision}",
        flush=True,
    )
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
