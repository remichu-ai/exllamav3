#!/usr/bin/env python3
"""Feasibility gate for an SM120 owner with an SM86 routed-MoE sidecar.

This is deliberately an optimistic lower-bound probe, not a runtime prototype:

* attention, routing, shared expert, norms, and residuals remain on SM120;
* routed experts are split between SM120 and SM86 (default six/two);
* the SM120 input and tiny routing metadata cross PCIe once per layer;
* local and remote expert work overlap on independent CUDA streams;
* the SM86 returns one BF16 accumulated hidden row per token.

The probe uses real GLM-5.2 3.0-bpw MUL1 layer weights and the production
grouped routed-GEMV kernels at S=1 and S=4. It compares the overlapped sidecar
path with all eight routed experts on SM120, then projects the delta across the
23 MoE layers in the medium-26 verifier fixture.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from bench_bsz1_mgemm_splitk import load_experts, ptr_list
from exllamav3.ext import exllamav3_ext as ext


DEFAULT_MODEL = Path(
    "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
)
MEDIUM_MOE_LAYERS = 23
LS_BASELINE_MS = {1: 14.769, 4: 24.437}
S4_DEVELOPMENT_GATE_MS = 23.2


def projection_meta(items: list[dict[str, torch.Tensor]]) -> tuple[int, int, int, bool, bool]:
    first = items[0]
    size_k = first["trellis"].shape[0] * 16
    size_n = first["trellis"].shape[1] * 16
    bits = first["trellis"].shape[2] // 16
    return size_k, size_n, bits, "mcg" in first, "mul1" in first


@dataclass
class GroupedExpertRunner:
    device: torch.device
    rows: int
    slots: int
    source: torch.Tensor
    weights: torch.Tensor
    gate_ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    up_ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    down_ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    gate_meta: tuple[int, int, int, bool, bool]
    up_meta: tuple[int, int, int, bool, bool]
    down_meta: tuple[int, int, int, bool, bool]
    source_had: torch.Tensor
    interm_gate: torch.Tensor
    interm_up: torch.Tensor
    interm_act: torch.Tensor
    output: torch.Tensor
    min_expert: int
    max_expert: int

    @classmethod
    def create(
        cls,
        projections: dict[str, list[dict[str, torch.Tensor]]],
        device: torch.device,
        rows: int,
        slots: int,
        source: torch.Tensor,
        min_expert: int = -1,
        max_expert: int = -1,
    ) -> "GroupedExpertRunner":
        gate_meta = projection_meta(projections["gate_proj"])
        up_meta = projection_meta(projections["up_proj"])
        down_meta = projection_meta(projections["down_proj"])
        hidden = gate_meta[0]
        intermediate = gate_meta[1]
        num_slots = rows * slots

        def pointers(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            items = projections[name]
            return (
                ptr_list(items, "trellis", device),
                ptr_list(items, "suh", device),
                ptr_list(items, "svh", device),
            )

        return cls(
            device=device,
            rows=rows,
            slots=slots,
            source=source,
            weights=torch.full(
                (rows, slots), 1.0 / 8.0, dtype=torch.half, device=device
            ),
            gate_ptrs=pointers("gate_proj"),
            up_ptrs=pointers("up_proj"),
            down_ptrs=pointers("down_proj"),
            gate_meta=gate_meta,
            up_meta=up_meta,
            down_meta=down_meta,
            source_had=torch.empty(
                num_slots, 1, hidden, dtype=torch.half, device=device
            ),
            interm_gate=torch.empty(
                num_slots, 1, intermediate, dtype=torch.half, device=device
            ),
            interm_up=torch.empty(
                num_slots, 1, intermediate, dtype=torch.half, device=device
            ),
            interm_act=torch.empty(
                num_slots, 1, intermediate, dtype=torch.half, device=device
            ),
            output=torch.empty(
                num_slots, 1, hidden, dtype=torch.float, device=device
            ),
            min_expert=min_expert,
            max_expert=max_expert,
        )

    @property
    def output_rows(self) -> torch.Tensor:
        return self.output[0 :: self.slots, 0, :]

    @staticmethod
    def _run_projection(
        source: torch.Tensor,
        output: torch.Tensor,
        source_had: torch.Tensor,
        pointers: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        meta: tuple[int, int, int, bool, bool],
        selected: torch.Tensor,
        weights: torch.Tensor | None,
        input_per_token: bool,
        slots: int,
        min_expert: int,
        max_expert: int,
    ) -> None:
        _size_k, _size_n, bits, mcg, mul1 = meta
        trellis, suh, svh = pointers
        ext.exl3_gemv_mgemm_gr_grouped(
            source,
            trellis,
            output,
            suh,
            source_had,
            svh,
            selected,
            weights,
            bits,
            mcg,
            mul1,
            min_expert,
            max_expert,
            input_per_token,
            slots,
        )

    def run(self, selected: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        route_weights = self.weights if weights is None else weights
        self._run_projection(
            self.source,
            self.interm_gate,
            self.source_had,
            self.gate_ptrs,
            self.gate_meta,
            selected,
            None,
            True,
            self.slots,
            self.min_expert,
            self.max_expert,
        )
        self._run_projection(
            self.source,
            self.interm_up,
            self.source_had,
            self.up_ptrs,
            self.up_meta,
            selected,
            None,
            True,
            self.slots,
            self.min_expert,
            self.max_expert,
        )
        ext.silu_mul(self.interm_gate, self.interm_up, self.interm_act, 0.0)
        self._run_projection(
            self.interm_act,
            self.output,
            self.interm_act,
            self.down_ptrs,
            self.down_meta,
            selected,
            route_weights,
            False,
            self.slots,
            self.min_expert,
            self.max_expert,
        )


def sync_devices(devices: tuple[torch.device, torch.device]) -> None:
    for device in devices:
        torch.cuda.synchronize(device)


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


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }


def correctness_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float | bool]:
    ref = reference.float()
    cur = candidate.float()
    delta = (ref - cur).abs()
    denom = ref.abs().mean().clamp_min(1e-8)
    cosine = torch.nn.functional.cosine_similarity(
        ref.reshape(1, -1), cur.reshape(1, -1), dim=1
    ).item()
    return {
        "finite": bool(torch.isfinite(cur).all()),
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "relmean": (delta.mean() / denom).item(),
        "cosine": cosine,
    }


def make_patterns(
    rows: int,
    experts: int,
    count: int,
    device: torch.device,
    local_routes: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    generator = torch.Generator().manual_seed(20260713 + rows)
    all_patterns = []
    local_patterns = []
    remote_patterns = []
    for _ in range(count):
        selected = torch.stack(
            [torch.randperm(experts, generator=generator)[:8] for _ in range(rows)]
        )
        all_patterns.append(selected.to(device).contiguous())
        local_patterns.append(selected[:, :local_routes].to(device).contiguous())
        remote_patterns.append(selected[:, local_routes:].to(device).contiguous())
    return all_patterns, local_patterns, remote_patterns


def run_width(
    rows: int,
    projections_primary: dict[str, list[dict[str, torch.Tensor]]],
    projections_sidecar: dict[str, list[dict[str, torch.Tensor]]],
    primary: torch.device,
    sidecar: torch.device,
    experts: int,
    warmup: int,
    iterations: int,
    repeats: int,
    remote_routes: int,
) -> dict:
    local_routes = 8 - remote_routes
    generator = torch.Generator(device=primary).manual_seed(20260713 + rows)
    source_primary = torch.randn(
        rows, 1, 6144, dtype=torch.half, device=primary, generator=generator
    )
    source_sidecar = torch.empty_like(source_primary, device=sidecar)

    runner_all = GroupedExpertRunner.create(
        projections_primary, primary, rows, 8, source_primary
    )
    runner_local = GroupedExpertRunner.create(
        projections_primary, primary, rows, local_routes, source_primary
    )
    runner_remote = GroupedExpertRunner.create(
        projections_sidecar, sidecar, rows, remote_routes, source_sidecar
    )

    pattern_count = max(warmup, iterations)
    patterns_all, patterns_local, patterns_remote_src = make_patterns(
        rows, experts, pattern_count, primary, local_routes
    )
    selected_remote = torch.empty(
        rows, remote_routes, dtype=torch.long, device=sidecar
    )
    weights_remote_src = torch.full(
        (rows, remote_routes), 1.0 / 8.0, dtype=torch.half, device=primary
    )
    weights_remote = torch.empty_like(weights_remote_src, device=sidecar)

    stream_primary = torch.cuda.Stream(device=primary)
    stream_sidecar = torch.cuda.Stream(device=sidecar)
    with torch.cuda.device(sidecar):
        events = [torch.cuda.Event(blocking=False) for _ in range(pattern_count)]

    remote_wire = torch.empty(rows, 6144, dtype=torch.bfloat16, device=sidecar)
    remote_recv = torch.empty_like(remote_wire, device=primary)
    combined = torch.empty(rows, 6144, dtype=torch.float, device=primary)
    source_sidecar.copy_(source_primary)
    remote_wire.zero_()
    sync_devices((primary, sidecar))

    def baseline(index: int, _event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_primary):
            runner_all.run(patterns_all[index])

    def local_only(index: int, _event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_local[index])

    def remote_only(index: int, _event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_sidecar):
            selected_remote.copy_(patterns_remote_src[index], non_blocking=True)
            runner_remote.run(selected_remote, runner_remote.weights)

    def exchange_only(index: int, event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_sidecar):
            source_sidecar.copy_(source_primary, non_blocking=True)
            selected_remote.copy_(patterns_remote_src[index], non_blocking=True)
            weights_remote.copy_(weights_remote_src, non_blocking=True)
            event.record(stream_sidecar)
        with torch.cuda.stream(stream_primary):
            stream_primary.wait_event(event)
            remote_recv.copy_(remote_wire, non_blocking=True)

    def sidecar_case(index: int, event: torch.cuda.Event) -> None:
        with torch.cuda.stream(stream_sidecar):
            source_sidecar.copy_(source_primary, non_blocking=True)
            selected_remote.copy_(patterns_remote_src[index], non_blocking=True)
            weights_remote.copy_(weights_remote_src, non_blocking=True)
            runner_remote.run(selected_remote, weights_remote)
            remote_wire.copy_(runner_remote.output_rows)
            event.record(stream_sidecar)
        with torch.cuda.stream(stream_primary):
            runner_local.run(patterns_local[index])
            stream_primary.wait_event(event)
            remote_recv.copy_(remote_wire, non_blocking=True)
            combined.copy_(runner_local.output_rows)
            combined.add_(remote_recv)

    cases = {
        "baseline_all8_sm120": baseline,
        f"local{local_routes}_sm120": local_only,
        f"remote{remote_routes}_sm86": remote_only,
        "exchange_roundtrip": exchange_only,
        "sidecar_e2e": sidecar_case,
    }
    timings = {}
    for name, fn in cases.items():
        samples = time_case(
            fn, (primary, sidecar), events, warmup, iterations, repeats
        )
        timings[name] = summarize(samples)
        print(
            f"SIDECAR_SAMPLE S={rows} case={name} "
            f"median_us={timings[name]['median_us']:.3f} "
            f"min_us={timings[name]['min_us']:.3f} "
            f"max_us={timings[name]['max_us']:.3f}",
            flush=True,
        )

    baseline(0, events[0])
    sync_devices((primary, sidecar))
    reference = runner_all.output_rows.detach().clone()
    sidecar_case(0, events[0])
    sync_devices((primary, sidecar))
    candidate = combined.detach().clone()
    correctness = correctness_metrics(reference, candidate)

    delta_us = (
        timings["sidecar_e2e"]["median_us"]
        - timings["baseline_all8_sm120"]["median_us"]
    )
    projected_ms = LS_BASELINE_MS[rows] + MEDIUM_MOE_LAYERS * delta_us / 1000.0
    result = {
        "rows": rows,
        "timings": timings,
        "correctness": correctness,
        "delta_us_per_moe_layer": delta_us,
        "projected_medium26_ms": projected_ms,
        "ls_baseline_ms": LS_BASELINE_MS[rows],
    }
    print(
        f"SIDECAR_RESULT S={rows} baseline_us="
        f"{timings['baseline_all8_sm120']['median_us']:.3f} "
        f"sidecar_us={timings['sidecar_e2e']['median_us']:.3f} "
        f"delta_us={delta_us:.3f} projected_medium26_ms={projected_ms:.3f} "
        f"finite={int(correctness['finite'])} relmean={correctness['relmean']:.6g} "
        f"cosine={correctness['cosine']:.8f}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=30)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--remote_routes", type=int, default=2)
    parser.add_argument("--rows", default="1,4")
    parser.add_argument("--primary", default="cuda:0")
    parser.add_argument("--sidecar", default="cuda:1")
    parser.add_argument("--output_json", type=Path)
    args = parser.parse_args()
    if args.remote_routes <= 0 or args.remote_routes >= 8:
        raise ValueError("remote_routes must be between 1 and 7")
    row_widths = tuple(int(value) for value in args.rows.split(","))
    if not row_widths or any(value not in (1, 4) for value in row_widths):
        raise ValueError("rows must be a comma-separated subset of 1,4")
    local_routes = 8 - args.remote_routes

    primary = torch.device(args.primary)
    sidecar = torch.device(args.sidecar)
    if primary.type != "cuda" or sidecar.type != "cuda" or primary == sidecar:
        raise ValueError("primary and sidecar must be different CUDA devices")
    peer_access = torch.cuda.can_device_access_peer(primary.index, sidecar.index)

    primary_name = torch.cuda.get_device_name(primary)
    sidecar_name = torch.cuda.get_device_name(sidecar)
    primary_cap = torch.cuda.get_device_capability(primary)
    sidecar_cap = torch.cuda.get_device_capability(sidecar)
    print(
        f"SIDECAR_START primary={primary_name!r} sm={primary_cap[0]}{primary_cap[1]} "
        f"sidecar={sidecar_name!r} sm={sidecar_cap[0]}{sidecar_cap[1]} "
        f"peer_access={int(peer_access)} "
        f"model={args.model} layer={args.layer} experts={args.experts} "
        f"split={local_routes}_local_{args.remote_routes}_remote "
        f"rows={row_widths} warmup={args.warmup} "
        f"iterations={args.iterations} repeats={args.repeats}",
        flush=True,
    )

    load_started = time.perf_counter()
    projections_primary = load_experts(
        args.model, args.layer, args.experts, str(primary)
    )
    projections_sidecar = load_experts(
        args.model, args.layer, args.experts, str(sidecar)
    )
    load_seconds = time.perf_counter() - load_started
    print(f"SIDECAR_WEIGHTS_LOADED seconds={load_seconds:.3f}", flush=True)

    results = {}
    for rows in row_widths:
        results[str(rows)] = run_width(
            rows,
            projections_primary,
            projections_sidecar,
            primary,
            sidecar,
            args.experts,
            args.warmup,
            args.iterations,
            args.repeats,
            args.remote_routes,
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
        "experts_loaded_per_device": args.experts,
        "primary": {
            "device": str(primary),
            "name": primary_name,
            "capability": list(primary_cap),
        },
        "sidecar": {
            "device": str(sidecar),
            "name": sidecar_name,
            "capability": list(sidecar_cap),
        },
        "split": {
            "local_routes_per_token": local_routes,
            "remote_routes_per_token": args.remote_routes,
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
        f"SIDECAR_DECISION correctness_pass={int(correctness_pass)} "
        f"performance_pass={int(performance_pass)} decision={decision}",
        flush=True,
    )
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
