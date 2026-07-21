#!/usr/bin/env python3
"""Lever-D grouped-GEMV scaling gate on real GLM-5.2 MUL1 weights.

Measures the existing grouped routed-expert kernel at verifier row counts S=1
and S=4 for:

* one shared-expert matrix reused by every row (the load-amortization target),
* the same eight routed-expert matrices reused by every row (the production
  top-k shape, deliberately favorable to matrix reuse).

Gate/up use one input row per token. Down uses one input row per routed slot
and includes the production weighted route reduction for the routed-eight case.
All S=4 inputs repeat the S=1 inputs, so row zero must match as a sanity check.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open

from exllamav3.ext import exllamav3_ext as ext


DEFAULT_MODEL = Path(
    "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
)
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
TENSOR_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1")


def load_index(model_dir: Path) -> dict[str, str]:
    with (model_dir / "model.safetensors.index.json").open() as handle:
        return json.load(handle)["weight_map"]


def load_projection(
    model_dir: Path,
    weight_map: dict[str, str],
    prefix: str,
) -> dict[str, torch.Tensor]:
    tensors = {}
    for suffix in TENSOR_SUFFIXES:
        key = f"{prefix}.{suffix}"
        shard_name = weight_map.get(key)
        if shard_name is None:
            continue
        with safe_open(model_dir / shard_name, framework="pt", device="cpu") as handle:
            tensors[suffix] = handle.get_tensor(key).to("cuda").contiguous()
    missing = set(TENSOR_SUFFIXES[:3]) - tensors.keys()
    if missing:
        raise RuntimeError(f"Missing {prefix} tensors: {sorted(missing)}")
    return tensors


def pointer_list(
    projections: list[dict[str, torch.Tensor]],
    suffix: str,
) -> torch.Tensor:
    return torch.tensor(
        [projection[suffix].data_ptr() for projection in projections],
        dtype=torch.long,
        device="cuda",
    )


def make_run(
    projections: list[dict[str, torch.Tensor]],
    projection_name: str,
    rows: int,
    slots_per_token: int,
    seed: int,
    expert_major: bool = False,
):
    first = projections[0]
    size_k = first["trellis"].shape[0] * 16
    size_n = first["trellis"].shape[1] * 16
    bits = first["trellis"].shape[2] // 16
    mcg = "mcg" in first
    mul1 = "mul1" in first
    if any(
        (item["trellis"].shape != first["trellis"].shape)
        or (("mcg" in item) != mcg)
        or (("mul1" in item) != mul1)
        for item in projections
    ):
        raise RuntimeError("Projection formats differ within the pointer list")

    num_slots = rows * slots_per_token
    generator = torch.Generator(device="cuda").manual_seed(seed)
    input_per_token = projection_name != "down_proj" and not expert_major
    input_rows = rows if input_per_token else num_slots
    base = torch.randn(
        input_rows,
        1,
        size_k,
        dtype=torch.half,
        device="cuda",
        generator=generator,
    )
    source = base
    output_dtype = torch.float if projection_name == "down_proj" else torch.half
    output = torch.empty(num_slots, 1, size_n, dtype=output_dtype, device="cuda")
    source_had = torch.empty(num_slots, 1, size_k, dtype=torch.half, device="cuda")
    if expert_major:
        selected = torch.arange(
            slots_per_token, dtype=torch.long, device="cuda"
        ).repeat_interleave(rows).view(rows, slots_per_token)
    else:
        selected = torch.arange(
            slots_per_token, dtype=torch.long, device="cuda"
        ).repeat(rows, 1)
    weights = None
    if projection_name == "down_proj" and slots_per_token > 1 and not expert_major:
        weights = torch.full(
            (rows, slots_per_token),
            1.0 / slots_per_token,
            dtype=torch.half,
            device="cuda",
        )

    trellis = pointer_list(projections, "trellis")
    suh = pointer_list(projections, "suh")
    svh = pointer_list(projections, "svh")

    def run():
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
            -1,
            -1,
            input_per_token,
            slots_per_token,
        )

    metadata = {
        "size_k": size_k,
        "size_n": size_n,
        "bits": bits,
        "mcg": int(mcg),
        "mul1": int(mul1),
        "input_rows": input_rows,
        "output": output,
    }
    return run, metadata


def make_mgemm_run(
    projection: dict[str, torch.Tensor],
    projection_name: str,
    rows: int,
    seed: int,
):
    size_k = projection["trellis"].shape[0] * 16
    size_n = projection["trellis"].shape[1] * 16
    bits = projection["trellis"].shape[2] // 16
    mcg = "mcg" in projection
    mul1 = "mul1" in projection
    generator = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(
        1,
        1,
        size_k,
        dtype=torch.half,
        device="cuda",
        generator=generator,
    )
    source = base.repeat(1, rows, 1)
    output_dtype = torch.float if projection_name == "down_proj" else torch.half
    output = torch.empty(1, rows, size_n, dtype=output_dtype, device="cuda")
    source_had = torch.empty(1, rows, size_k, dtype=torch.half, device="cuda")
    projections = [projection]
    trellis = pointer_list(projections, "trellis")
    suh = pointer_list(projections, "suh")
    svh = pointer_list(projections, "svh")

    def run():
        ext.exl3_mgemm(
            source,
            trellis,
            output,
            suh,
            source_had,
            svh,
            None,
            None,
            bits,
            -1,
            int(mcg),
            int(mul1),
            -1,
            -1,
            0,
        )

    return run, output


def time_run(run, warmup: int, iterations: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iterations)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()

    torch.manual_seed(20260713)
    weight_map = load_index(args.model_dir)
    gpu = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(
        f"LEVER_D_START gpu={gpu!r} capability={capability[0]}.{capability[1]} "
        f"model={args.model_dir} layer={args.layer} warmup={args.warmup} "
        f"iterations={args.iterations} repeats={args.repeats}",
        flush=True,
    )

    rows_by_key = {}
    for projection_name in PROJECTIONS:
        shared_prefix = (
            f"model.layers.{args.layer}.mlp.shared_experts.{projection_name}"
        )
        shared = [load_projection(args.model_dir, weight_map, shared_prefix)]
        routed = [
            load_projection(
                args.model_dir,
                weight_map,
                f"model.layers.{args.layer}.mlp.experts.{expert}.{projection_name}",
            )
            for expert in range(args.experts)
        ]

        for case_name, projections, slots_per_token, expert_major in (
            ("same_matrix", shared, 1, False),
            ("routed8", routed, args.experts, False),
            ("routed8_expert_major", routed, args.experts, True),
        ):
            timings = {}
            outputs = {}
            metadata = None
            for rows in (1, 4):
                run, metadata = make_run(
                    projections,
                    projection_name,
                    rows,
                    slots_per_token,
                    seed=1000 + PROJECTIONS.index(projection_name),
                    expert_major=expert_major,
                )
                samples = time_run(
                    run, args.warmup, args.iterations, args.repeats
                )
                timings[rows] = statistics.median(samples)
                outputs[rows] = metadata["output"].detach().clone()
                print(
                    f"SAMPLE projection={projection_name} case={case_name} S={rows} "
                    f"median_us={timings[rows]:.3f} min_us={min(samples):.3f} "
                    f"max_us={max(samples):.3f} samples_us="
                    + ",".join(f"{sample:.3f}" for sample in samples),
                    flush=True,
                )

            ratio = timings[4] / timings[1]
            if expert_major:
                max_abs = float("nan")
            else:
                first_slot_s4 = outputs[4][0]
                first_slot_s1 = outputs[1][0]
                max_abs = (
                    first_slot_s4.float() - first_slot_s1.float()
                ).abs().max().item()
            finite = bool(torch.isfinite(outputs[1]).all() and torch.isfinite(outputs[4]).all())
            rows_by_key[(projection_name, case_name)] = ratio
            print(
                f"RESULT projection={projection_name} case={case_name} "
                f"shape={metadata['size_k']}x{metadata['size_n']} "
                f"bits={metadata['bits']} mcg={metadata['mcg']} mul1={metadata['mul1']} "
                f"s1_us={timings[1]:.3f} s4_us={timings[4]:.3f} ratio={ratio:.3f} "
                f"row0_max_abs={max_abs:.6g} finite={int(finite)}",
                flush=True,
            )

        mgemm_timings = {}
        mgemm_outputs = {}
        for rows in (1, 4):
            run, output = make_mgemm_run(
                shared[0],
                projection_name,
                rows,
                seed=2000 + PROJECTIONS.index(projection_name),
            )
            samples = time_run(run, args.warmup, args.iterations, args.repeats)
            mgemm_timings[rows] = statistics.median(samples)
            mgemm_outputs[rows] = output.detach().clone()
        mgemm_ratio = mgemm_timings[4] / mgemm_timings[1]
        mgemm_max_abs = (
            mgemm_outputs[4][0, 0].float() - mgemm_outputs[1][0, 0].float()
        ).abs().max().item()
        print(
            f"SYNTHETIC_MGEMM projection={projection_name} case=same_matrix "
            f"s1_us={mgemm_timings[1]:.3f} s4_us={mgemm_timings[4]:.3f} "
            f"ratio={mgemm_ratio:.3f} row0_max_abs={mgemm_max_abs:.6g}",
            flush=True,
        )

    same_ratios = [
        ratio
        for (projection_name, case_name), ratio in rows_by_key.items()
        if case_name == "same_matrix"
    ]
    if min(same_ratios) >= 2.0:
        decision = "PROCEED"
    elif max(same_ratios) <= 1.5:
        decision = "KILL"
    else:
        decision = "MIXED"
    print(
        f"LEVER_D_DECISION gpu={gpu!r} same_ratio_min={min(same_ratios):.3f} "
        f"same_ratio_median={statistics.median(same_ratios):.3f} "
        f"same_ratio_max={max(same_ratios):.3f} decision={decision}",
        flush=True,
    )


if __name__ == "__main__":
    main()
