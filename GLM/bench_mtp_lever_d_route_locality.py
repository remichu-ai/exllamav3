#!/usr/bin/env python3
"""Lever-D realistic route-locality gate for the grouped expert GEMV.

Uses 32 route slots with 23 unique experts and nine duplicate slots, matching
the aggregate duplicate rate measured in the 32k D3 trace. The same route/input
pairs are timed in token-major and expert-major order. Route reduction is
excluded from both arms so this isolates expert-weight locality.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch

from exllamav3.ext import exllamav3_ext as ext

from bench_mtp_lever_d_grouped_gemv import (
    DEFAULT_MODEL,
    PROJECTIONS,
    load_index,
    load_projection,
    pointer_list,
    time_run,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    weight_map = load_index(model_dir)
    gpu = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(
        f"ROUTE_LOCALITY_START gpu={gpu!r} capability={capability[0]}.{capability[1]} "
        f"model={model_dir} layer={args.layer}",
        flush=True,
    )

    # Four token rows, eight unique routes per token, 23 unique experts total.
    # Experts 0-8 each recur once on another token: 9/32 duplicate slots.
    token_major_cpu = torch.tensor(
        list(range(0, 8))
        + list(range(8, 16))
        + list(range(16, 23)) + [0]
        + list(range(1, 9)),
        dtype=torch.long,
    )
    order_cpu = torch.argsort(token_major_cpu, stable=True)

    for projection_name in PROJECTIONS:
        projections = [
            load_projection(
                model_dir,
                weight_map,
                f"model.layers.{args.layer}.mlp.experts.{expert}.{projection_name}",
            )
            for expert in range(23)
        ]
        first = projections[0]
        size_k = first["trellis"].shape[0] * 16
        size_n = first["trellis"].shape[1] * 16
        bits = first["trellis"].shape[2] // 16
        mcg = "mcg" in first
        mul1 = "mul1" in first
        output_dtype = torch.float if projection_name == "down_proj" else torch.half

        generator = torch.Generator(device="cuda").manual_seed(
            3000 + PROJECTIONS.index(projection_name)
        )
        if projection_name == "down_proj":
            source_token_major = torch.randn(
                32, 1, size_k, dtype=torch.half, device="cuda", generator=generator
            )
        else:
            token_source = torch.randn(
                4, 1, size_k, dtype=torch.half, device="cuda", generator=generator
            )
            source_token_major = token_source.repeat_interleave(8, dim=0)

        token_major = token_major_cpu.to("cuda").view(4, 8)
        order = order_cpu.to("cuda")
        expert_major = token_major_cpu[order_cpu].to("cuda").view(4, 8)
        source_expert_major = source_token_major.index_select(0, order)
        trellis = pointer_list(projections, "trellis")
        suh = pointer_list(projections, "suh")
        svh = pointer_list(projections, "svh")

        outputs = {}
        timings = {}
        for case_name, source, selected in (
            ("token_major", source_token_major, token_major),
            ("expert_major", source_expert_major, expert_major),
        ):
            source_had = torch.empty_like(source)
            output = torch.empty(32, 1, size_n, dtype=output_dtype, device="cuda")

            def run():
                ext.exl3_gemv_mgemm_gr_grouped(
                    source,
                    trellis,
                    output,
                    suh,
                    source_had,
                    svh,
                    selected,
                    None,
                    bits,
                    mcg,
                    mul1,
                    -1,
                    -1,
                    False,
                    8,
                )

            samples = time_run(run, args.warmup, args.iterations, args.repeats)
            timings[case_name] = statistics.median(samples)
            outputs[case_name] = output.detach().clone()
            print(
                f"ROUTE_LOCALITY_SAMPLE projection={projection_name} case={case_name} "
                f"median_us={timings[case_name]:.3f} min_us={min(samples):.3f} "
                f"max_us={max(samples):.3f}",
                flush=True,
            )

        expected_sorted = outputs["token_major"].index_select(0, order)
        max_abs = (
            outputs["expert_major"].float() - expected_sorted.float()
        ).abs().max().item()
        delta = timings["expert_major"] - timings["token_major"]
        speedup = timings["token_major"] / timings["expert_major"]
        print(
            f"ROUTE_LOCALITY_RESULT projection={projection_name} unique=23 duplicates=9 "
            f"token_major_us={timings['token_major']:.3f} "
            f"expert_major_us={timings['expert_major']:.3f} delta_us={delta:.3f} "
            f"speedup={speedup:.3f} row_parity_max_abs={max_abs:.6g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
