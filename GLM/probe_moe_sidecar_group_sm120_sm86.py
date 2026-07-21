#!/usr/bin/env python3
"""Small-width gate for one attention owner plus routed-MoE sidecars.

The owner executes four of each token's eight routed experts. Four RTX 3090
sidecars execute one route per token each. Inputs and routing metadata fan out
once per layer, all five expert bodies execute concurrently, and each sidecar
returns one BF16 accumulated hidden row per token.

The historical default is the fixed 4+1+1+1+1 route-shape lower bound. Static
whole-expert partitions can instead be supplied with ``--partition_widths``;
this is used to test the machine's native P2P islands with capacity-realistic
expert ownership. It intentionally excludes full-model runtime integration.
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


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }


def slice_projections(
    projections: dict[str, list[dict[str, torch.Tensor]]],
    start: int,
    end: int,
) -> dict[str, list[dict[str, torch.Tensor]]]:
    return {name: items[start:end] for name, items in projections.items()}


def make_patterns(
    rows: int,
    experts: int,
    count: int,
    primary: torch.device,
    num_sidecars: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]]]:
    local_routes = 8 - num_sidecars
    generator = torch.Generator().manual_seed(20260714)
    all_patterns = []
    local_patterns = []
    remote_patterns = [[] for _ in range(num_sidecars)]
    for _ in range(count):
        selected = torch.stack(
            [torch.randperm(experts, generator=generator)[:8] for _ in range(rows)]
        )
        all_patterns.append(selected.to(primary).contiguous())
        local_patterns.append(selected[:, :local_routes].to(primary).contiguous())
        for sidecar_index in range(num_sidecars):
            start = local_routes + sidecar_index
            remote_patterns[sidecar_index].append(
                selected[:, start : start + 1].to(primary).contiguous()
            )
    return all_patterns, local_patterns, remote_patterns


def time_case(
    fn: Callable[[int, list[torch.cuda.Event]], None],
    devices: tuple[torch.device, ...],
    event_sets: list[list[torch.cuda.Event]],
    warmup: int,
    iterations: int,
    repeats: int,
) -> list[float]:
    for index in range(warmup):
        fn(index, [events[index] for events in event_sets])
    sync_devices(devices)

    samples = []
    for _ in range(repeats):
        sync_devices(devices)
        started = time.perf_counter()
        for index in range(iterations):
            fn(index, [events[index] for events in event_sets])
        sync_devices(devices)
        samples.append((time.perf_counter() - started) * 1e6 / iterations)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=30)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--primary", default="cuda:0")
    parser.add_argument("--sidecars", default="cuda:1,cuda:2,cuda:3,cuda:4")
    parser.add_argument("--static_partition", action="store_true")
    parser.add_argument(
        "--partition_widths",
        help="comma-separated owner,peer... expert counts; implies --static_partition",
    )
    parser.add_argument("--cpu_bounce_returns", action="store_true")
    parser.add_argument("--cpu_bounce_inputs", action="store_true")
    parser.add_argument("--output_json", type=Path)
    args = parser.parse_args()

    primary = torch.device(args.primary)
    sidecars = tuple(torch.device(value) for value in args.sidecars.split(","))
    if args.rows not in (1, 4):
        raise ValueError("rows must be 1 or 4")
    if len(sidecars) <= 0 or len(sidecars) >= 8:
        raise ValueError("sidecars must contain between one and seven devices")
    if primary in sidecars or len(set(sidecars)) != len(sidecars):
        raise ValueError("primary and sidecar devices must be distinct")

    devices = (primary,) + sidecars
    local_routes = 8 - len(sidecars)
    partition_widths = None
    if args.partition_widths:
        partition_widths = [int(value) for value in args.partition_widths.split(",")]
        if len(partition_widths) != len(devices):
            raise ValueError("partition_widths must have one entry per owner/sidecar device")
        if partition_widths[0] < 0 or any(value <= 0 for value in partition_widths[1:]):
            raise ValueError("owner width may be zero; sidecar widths must be positive")
        if sum(partition_widths) != args.experts:
            raise ValueError("partition_widths must sum to --experts")
        args.static_partition = True
    primary_name = torch.cuda.get_device_name(primary)
    sidecar_names = [torch.cuda.get_device_name(device) for device in sidecars]
    primary_cap = torch.cuda.get_device_capability(primary)
    sidecar_caps = [torch.cuda.get_device_capability(device) for device in sidecars]
    peer_access = [
        torch.cuda.can_device_access_peer(primary.index, device.index)
        for device in sidecars
    ]
    print(
        f"SIDECAR_GROUP_START primary={primary_name!r} sm={primary_cap[0]}{primary_cap[1]} "
        f"sidecars={sidecar_names!r} sidecar_sms={sidecar_caps!r} "
        f"peer_access={peer_access!r} model={args.model} layer={args.layer} "
        f"static_partition={int(args.static_partition)} "
        f"partition_widths={partition_widths!r} "
        f"cpu_bounce_returns={int(args.cpu_bounce_returns)} "
        f"cpu_bounce_inputs={int(args.cpu_bounce_inputs)} "
        f"experts={args.experts} split={local_routes}+"
        + "+".join("1" for _ in sidecars)
        + f" rows={args.rows} warmup={args.warmup} iterations={args.iterations} "
        f"repeats={args.repeats}",
        flush=True,
    )

    load_started = time.perf_counter()
    projections_primary = load_experts(
        args.model, args.layer, args.experts, str(primary)
    )
    projections_sidecars = [
        load_experts(args.model, args.layer, args.experts, str(device))
        for device in sidecars
    ]
    load_seconds = time.perf_counter() - load_started
    print(f"SIDECAR_GROUP_WEIGHTS_LOADED seconds={load_seconds:.3f}", flush=True)

    generator = torch.Generator(device=primary).manual_seed(20260714)
    source_seed = torch.randn(
        args.rows,
        1,
        6144,
        dtype=torch.half,
        device=primary,
        generator=generator,
    )
    source_primary = torch.empty_like(source_seed)
    source_sidecars = [
        torch.empty_like(source_primary, device=device) for device in sidecars
    ]
    runner_all = GroupedExpertRunner.create(
        projections_primary, primary, args.rows, 8, source_primary
    )

    partition_ranges = None
    if args.static_partition:
        if partition_widths is None:
            if args.experts % 8:
                raise ValueError("default static partition requires experts divisible by 8")
            sidecar_width = args.experts // 8
            partition_widths = [
                args.experts - len(sidecars) * sidecar_width,
                *([sidecar_width] * len(sidecars)),
            ]
        partition_ranges = []
        partition_start = 0
        for partition_width in partition_widths:
            partition_ranges.append(
                (partition_start, partition_start + partition_width)
            )
            partition_start += partition_width
        local_projection_view = slice_projections(
            projections_primary, *partition_ranges[0]
        )
        remote_projection_views = [
            slice_projections(projections, *expert_range)
            for projections, expert_range in zip(
                projections_sidecars, partition_ranges[1:]
            )
        ]
        runner_local = (
            GroupedExpertRunner.create(
                local_projection_view,
                primary,
                args.rows,
                8,
                source_primary,
                *partition_ranges[0],
            )
            if local_projection_view["gate_proj"]
            else None
        )
        runners_remote = [
            GroupedExpertRunner.create(
                projections,
                device,
                args.rows,
                8,
                source,
                *expert_range,
            )
            for projections, device, source, expert_range in zip(
                remote_projection_views,
                sidecars,
                source_sidecars,
                partition_ranges[1:],
            )
        ]
        execution_slots = 8
    else:
        runner_local = GroupedExpertRunner.create(
            projections_primary, primary, args.rows, local_routes, source_primary
        )
        runners_remote = [
            GroupedExpertRunner.create(
                projections, device, args.rows, 1, source
            )
            for projections, device, source in zip(
                projections_sidecars, sidecars, source_sidecars
            )
        ]
        execution_slots = 1

    pattern_count = max(args.warmup, args.iterations)
    patterns_all, patterns_local, patterns_remote_src = make_patterns(
        args.rows, args.experts, pattern_count, primary, len(sidecars)
    )
    if args.static_partition:
        patterns_local_exec = patterns_all
        patterns_remote_src = [patterns_all for _ in sidecars]
        measured_routes_per_token = [
            sum(
                int(((pattern >= start) & (pattern < end)).sum().item())
                for pattern in patterns_all
            )
            / (pattern_count * args.rows)
            for start, end in partition_ranges
        ]
        print(
            "SIDECAR_GROUP_ROUTE_MEANS "
            + ",".join(f"{value:.4f}" for value in measured_routes_per_token),
            flush=True,
        )
    else:
        patterns_local_exec = patterns_local
        measured_routes_per_token = [float(local_routes)] + [
            1.0 for _ in sidecars
        ]
    patterns_remote_device = [
        [pattern.to(device) for pattern in patterns]
        for device, patterns in zip(sidecars, patterns_remote_src)
    ]
    selected_remote = [
        torch.empty(args.rows, execution_slots, dtype=torch.long, device=device)
        for device in sidecars
    ]
    weights_remote_src = torch.full(
        (args.rows, execution_slots), 1.0 / 8.0, dtype=torch.half, device=primary
    )
    weights_remote = [
        torch.empty_like(weights_remote_src, device=device) for device in sidecars
    ]
    host_sources = [
        torch.empty_like(source_primary, device="cpu", pin_memory=True)
        for _ in range(pattern_count)
    ] if args.cpu_bounce_inputs else None
    host_selected = [
        [
            torch.empty_like(pattern, device="cpu", pin_memory=True)
            for pattern in patterns
        ]
        for patterns in patterns_remote_src
    ] if args.cpu_bounce_inputs else None
    host_weights = [
        torch.empty_like(weights_remote_src, device="cpu", pin_memory=True)
        for _ in range(pattern_count)
    ] if args.cpu_bounce_inputs else None

    stream_primary = torch.cuda.Stream(device=primary)
    streams_sidecar = [torch.cuda.Stream(device=device) for device in sidecars]
    event_sets = []
    for device in sidecars:
        with torch.cuda.device(device):
            event_sets.append(
                [torch.cuda.Event(blocking=False) for _ in range(pattern_count)]
            )
    with torch.cuda.device(primary):
        input_ready_events = [
            torch.cuda.Event(blocking=False) for _ in range(pattern_count)
        ]

    remote_wire = [
        torch.empty(args.rows, 6144, dtype=torch.bfloat16, device=device)
        for device in sidecars
    ]
    remote_recv = [
        torch.empty(args.rows, 6144, dtype=torch.bfloat16, device=primary)
        for _ in sidecars
    ]
    host_returns = [
        torch.empty(
            args.rows,
            6144,
            dtype=torch.bfloat16,
            device="cpu",
            pin_memory=True,
        )
        for _ in sidecars
    ] if args.cpu_bounce_returns else None
    combined = torch.empty(args.rows, 6144, dtype=torch.float, device=primary)

    source_primary.copy_(source_seed)
    for source in source_sidecars:
        source.copy_(source_primary)
    for wire in remote_wire:
        wire.zero_()
    sync_devices(devices)

    def produce_input(index: int, stage_host: bool = False) -> None:
        with torch.cuda.stream(stream_primary):
            source_primary.copy_(source_seed)
            if stage_host and host_sources is not None:
                host_sources[index].copy_(source_primary, non_blocking=True)
                for sidecar_patterns, patterns in zip(
                    host_selected, patterns_remote_src
                ):
                    sidecar_patterns[index].copy_(patterns[index], non_blocking=True)
                host_weights[index].copy_(weights_remote_src, non_blocking=True)
            input_ready_events[index].record(stream_primary)

    def baseline(index: int, _events: list[torch.cuda.Event]) -> None:
        produce_input(index)
        with torch.cuda.stream(stream_primary):
            runner_all.run(patterns_all[index])

    def local_only(index: int, _events: list[torch.cuda.Event]) -> None:
        produce_input(index)
        with torch.cuda.stream(stream_primary):
            if runner_local is None:
                combined.zero_()
            else:
                runner_local.run(patterns_local_exec[index])

    def remote_parallel(index: int, _events: list[torch.cuda.Event]) -> None:
        produce_input(index)
        for runner, stream, patterns in zip(
            runners_remote, streams_sidecar, patterns_remote_device
        ):
            with torch.cuda.stream(stream):
                stream.wait_event(input_ready_events[index])
                runner.run(patterns[index])

    def exchange_fanout(index: int, events: list[torch.cuda.Event]) -> None:
        produce_input(index, stage_host=True)
        for sidecar_index, (stream, event) in enumerate(
            zip(streams_sidecar, events)
        ):
            with torch.cuda.stream(stream):
                stream.wait_event(input_ready_events[index])
                source_sidecars[sidecar_index].copy_(
                    host_sources[index]
                    if host_sources is not None
                    else source_primary,
                    non_blocking=True,
                )
                selected_remote[sidecar_index].copy_(
                    host_selected[sidecar_index][index]
                    if host_selected is not None
                    else patterns_remote_src[sidecar_index][index],
                    non_blocking=True,
                )
                weights_remote[sidecar_index].copy_(
                    host_weights[index]
                    if host_weights is not None
                    else weights_remote_src,
                    non_blocking=True,
                )
                if host_returns is not None:
                    host_returns[sidecar_index].copy_(
                        remote_wire[sidecar_index], non_blocking=True
                    )
                event.record(stream)
        with torch.cuda.stream(stream_primary):
            for sidecar_index, (event, recv, wire) in enumerate(
                zip(events, remote_recv, remote_wire)
            ):
                stream_primary.wait_event(event)
                recv.copy_(
                    host_returns[sidecar_index]
                    if host_returns is not None
                    else wire,
                    non_blocking=True,
                )

    def sidecar_e2e(index: int, events: list[torch.cuda.Event]) -> None:
        produce_input(index, stage_host=True)
        for sidecar_index, (runner, stream, event) in enumerate(
            zip(runners_remote, streams_sidecar, events)
        ):
            with torch.cuda.stream(stream):
                stream.wait_event(input_ready_events[index])
                source_sidecars[sidecar_index].copy_(
                    host_sources[index]
                    if host_sources is not None
                    else source_primary,
                    non_blocking=True,
                )
                selected_remote[sidecar_index].copy_(
                    host_selected[sidecar_index][index]
                    if host_selected is not None
                    else patterns_remote_src[sidecar_index][index],
                    non_blocking=True,
                )
                weights_remote[sidecar_index].copy_(
                    host_weights[index]
                    if host_weights is not None
                    else weights_remote_src,
                    non_blocking=True,
                )
                runner.run(
                    selected_remote[sidecar_index], weights_remote[sidecar_index]
                )
                remote_wire[sidecar_index].copy_(runner.output_rows)
                if host_returns is not None:
                    host_returns[sidecar_index].copy_(
                        remote_wire[sidecar_index], non_blocking=True
                    )
                event.record(stream)
        with torch.cuda.stream(stream_primary):
            if runner_local is None:
                combined.zero_()
            else:
                runner_local.run(patterns_local_exec[index])
                combined.copy_(runner_local.output_rows)
            for sidecar_index, (event, recv, wire) in enumerate(
                zip(events, remote_recv, remote_wire)
            ):
                stream_primary.wait_event(event)
                recv.copy_(
                    host_returns[sidecar_index]
                    if host_returns is not None
                    else wire,
                    non_blocking=True,
                )
                combined.add_(recv)

    cases = {
        "baseline_all8_owner": baseline,
        "local_partition_owner": local_only,
        "remote_partitions_parallel": remote_parallel,
        "exchange_fanout_roundtrip": exchange_fanout,
        "sidecar_group_e2e": sidecar_e2e,
    }
    timings = {}
    for name, fn in cases.items():
        samples = time_case(
            fn,
            devices,
            event_sets,
            args.warmup,
            args.iterations,
            args.repeats,
        )
        timings[name] = summarize(samples)
        print(
            f"SIDECAR_GROUP_SAMPLE case={name} "
            f"median_us={timings[name]['median_us']:.3f} "
            f"min_us={timings[name]['min_us']:.3f} "
            f"max_us={timings[name]['max_us']:.3f}",
            flush=True,
        )

    baseline(0, [events[0] for events in event_sets])
    sync_devices(devices)
    reference = runner_all.output_rows.detach().clone()
    sidecar_e2e(0, [events[0] for events in event_sets])
    sync_devices(devices)
    candidate = combined.detach().clone()
    correctness = correctness_metrics(reference, candidate)

    baseline_us = timings["baseline_all8_owner"]["median_us"]
    sidecar_us = timings["sidecar_group_e2e"]["median_us"]
    delta_us = sidecar_us - baseline_us
    projected_ms = LS_BASELINE_MS[args.rows] + MEDIUM_MOE_LAYERS * delta_us / 1000.0
    correctness_pass = (
        correctness["finite"]
        and correctness["cosine"] >= 0.999
        and correctness["relmean"] <= 0.01
    )
    width_gate_ms = (
        S4_DEVELOPMENT_GATE_MS
        if args.rows == 4
        else LS_BASELINE_MS[1] / 0.90
    )
    performance_pass = projected_ms <= width_gate_ms
    decision = (
        "PROCEED_VARIABLE_ROUTE_PROTOTYPE"
        if correctness_pass and performance_pass
        else "NO_GO"
    )
    payload = {
        "model": str(args.model),
        "layer": args.layer,
        "rows": args.rows,
        "experts_loaded_per_device": args.experts,
        "primary": {
            "device": str(primary),
            "name": primary_name,
            "capability": list(primary_cap),
        },
        "sidecars": [
            {
                "device": str(device),
                "name": name,
                "capability": list(capability),
                "cuda_peer_access": access,
            }
            for device, name, capability, access in zip(
                sidecars, sidecar_names, sidecar_caps, peer_access
            )
        ],
        "split": {
            "local_routes_per_token": local_routes,
            "remote_routes_per_sidecar": 1,
            "num_sidecars": len(sidecars),
        },
        "static_partition": args.static_partition,
        "cpu_bounce_returns": args.cpu_bounce_returns,
        "cpu_bounce_inputs": args.cpu_bounce_inputs,
        "partition_ranges": partition_ranges,
        "measured_routes_per_token": measured_routes_per_token,
        "load_seconds": load_seconds,
        "timings": timings,
        "correctness": correctness,
        "delta_us_per_moe_layer": delta_us,
        "medium_moe_layers": MEDIUM_MOE_LAYERS,
        "ls_baseline_width_ms": LS_BASELINE_MS[args.rows],
        "projected_medium26_width_ms": projected_ms,
        "width_gate_ms": width_gate_ms,
        "correctness_pass": correctness_pass,
        "performance_pass": performance_pass,
        "decision": decision,
    }
    print(
        f"SIDECAR_GROUP_RESULT baseline_us={baseline_us:.3f} "
        f"sidecar_us={sidecar_us:.3f} delta_us={delta_us:.3f} "
        f"projected_medium26_width_ms={projected_ms:.3f} "
        f"finite={int(correctness['finite'])} relmean={correctness['relmean']:.6g} "
        f"cosine={correctness['cosine']:.8f}",
        flush=True,
    )
    print(
        f"SIDECAR_GROUP_DECISION correctness_pass={int(correctness_pass)} "
        f"performance_pass={int(performance_pass)} decision={decision}",
        flush=True,
    )
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
