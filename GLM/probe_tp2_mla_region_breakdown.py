#!/usr/bin/env python
"""Within-MLA region breakdown for the medium26 LS-vs-TP2 verifier comparison.

Reuses the frozen bench_tp2_verifier_scaling fixture (same model, placement,
input hash, prefill schedule, env) but records the existing GLM_PROFILE_REGIONS
CUDA-event regions over the measured S1/S4 windows, averaged over many calls.

In TP mode only the in-process pseudo output rank is recorded; both ranks run
the identical replicated indexer + full-cache gather + half-head MLA, so one
rank's breakdown is representative for the head-invariant question.

This is diagnostic instrumentation: latencies here are instrumented, not clean.
"""
from __future__ import annotations

import os
os.environ["GLM_PROFILE_REGIONS"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_tp2_verifier_scaling as bench  # noqa: E402  (sets PRODUCTION_ENV)

import torch  # noqa: E402

from exllamav3 import Cache, Config, Model, Tokenizer  # noqa: E402
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401,E402
from exllamav3.cache.fp16 import CacheLayer_fp16  # noqa: E402
from exllamav3.modules import _region_profiler as _rp  # noqa: E402


def collect_regions(meas: int) -> list[dict]:
    rows = []
    for name, pairs in _rp._REGION_EVENTS.items():
        total = 0.0
        for entry in pairs:
            start, end = entry[0], entry[1]
            total += start.elapsed_time(end)
        rows.append({
            "region": name,
            "ms_per_window": total / meas,
            "calls_per_window": len(pairs) / meas,
        })
    rows.sort(key=lambda r: -r["ms_per_window"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ls", "tp"), required=True)
    parser.add_argument("--tp-backend", choices=("nccl", "native", "b12x_oneshot"), default="b12x_oneshot")
    parser.add_argument("-m", "--model", default=bench.MODEL)
    parser.add_argument("--placement", default=None)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--widths", default="1,4")
    parser.add_argument("--warm", type=int, default=8)
    parser.add_argument("--meas", type=int, default=32)
    parser.add_argument("--max_chunk", type=int, default=2048)
    parser.add_argument("--reserve", default="4,4")
    parser.add_argument("--result-json", default=None)
    parser.add_argument(
        "--profile-kind", choices=("regions", "busy"), default="regions",
        help="regions: per-MLA-region CUDA events. busy: torch.profiler GPU "
        "kernel busy time + launch counts per window (host overhead inflates "
        "wall, not the busy sum).",
    )
    args = parser.parse_args()

    widths = [int(v) for v in args.widths.split(",") if v.strip()]
    placement_key = "ls" if args.mode == "ls" else f"tp_{args.tp_backend}"
    placement = args.placement or bench.PLACEMENTS[placement_key]

    total_advance = 1 + sum((args.warm + args.meas + 1) * w for w in widths) + 8
    cache_size = bench.round_page(args.ctx + total_advance)
    need_ids = args.ctx + total_advance + 8

    print(f"[probe] mode={args.mode} backend={args.tp_backend if args.mode == 'tp' else 'none'} "
          f"placement={placement} ctx={args.ctx} widths={widths} warm/meas={args.warm}/{args.meas}",
          flush=True)

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=bench.parse_reserve(args.reserve),
        segment_topology_yaml=placement,
        tensor_p=True,
        max_chunk_size=args.max_chunk,
    )
    print(f"[load] {time.perf_counter() - t0:.1f}s active_devices={model.active_devices}", flush=True)

    tokenizer = Tokenizer.from_config(config)
    ids = bench.load_wikitext_ids(tokenizer, need_ids)
    print(f"[input] sha256={bench.input_hash(ids)}", flush=True)
    blocks = torch.arange(cache_size // bench.PAGE, dtype=torch.int32).view(1, -1)

    position = 0
    t0 = time.perf_counter()
    while position < args.ctx:
        end = min(position + args.max_chunk, args.ctx)
        model.prefill(
            ids[:, position:end],
            params=bench.make_params(cache, position, blocks, end - position, target_verify=False),
        )
        position = end
    bench.sync_all()
    print(f"[prefill] {time.perf_counter() - t0:.1f}s", flush=True)

    logits = model.forward(ids[:, position:position + 1], params=bench.make_params(cache, position, blocks, 1))
    bench.require_finite(model, logits, "first token")
    position += 1

    all_results = {}
    for width in widths:
        for _ in range(args.warm):
            feed = ids[:, position:position + width]
            logits = model.forward(feed, params=bench.make_params(cache, position, blocks, width))
            position += width
        bench.sync_all()

        if args.profile_kind == "busy":
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                t0 = time.perf_counter()
                for _ in range(args.meas):
                    feed = ids[:, position:position + width]
                    logits = model.forward(feed, params=bench.make_params(cache, position, blocks, width))
                    position += width
                bench.sync_all()
                wall_ms = (time.perf_counter() - t0) * 1000.0 / args.meas
            bench.require_finite(model, logits, f"S={width} final")

            busy_us = 0.0
            launch_count = 0
            top = []
            for row in prof.key_averages():
                dev_us = float(getattr(row, "device_time_total", 0.0) or 0.0)
                if dev_us > 0.0 and row.key not in ("cudaLaunchKernel",):
                    busy_us += dev_us
                    launch_count += row.count
                    top.append((dev_us, row.key, row.count))
            top.sort(reverse=True)
            busy_ms = busy_us / 1000.0 / args.meas
            all_results[str(width)] = {
                "profiled_wall_ms": wall_ms,
                "gpu_busy_ms_per_window": busy_ms,
                "gpu_launches_per_window": launch_count / args.meas,
            }
            print(f"\n[S={width}] profiled wall {wall_ms:.3f} ms/window; "
                  f"GPU busy {busy_ms:.3f} ms/window; "
                  f"{launch_count / args.meas:.0f} device launches/window "
                  f"(pseudo/output rank only in TP mode)")
            for dev_us, key, count in top[:15]:
                print(f"  {dev_us / 1000.0 / args.meas:8.3f} ms  x{count / args.meas:6.1f}  {key[:90]}")
            continue

        _rp._REGION_EVENTS.clear()
        _rp._REGION_RECORDING = True
        t0 = time.perf_counter()
        for _ in range(args.meas):
            feed = ids[:, position:position + width]
            logits = model.forward(feed, params=bench.make_params(cache, position, blocks, width))
            position += width
        bench.sync_all()
        wall_ms = (time.perf_counter() - t0) * 1000.0 / args.meas
        _rp._REGION_RECORDING = False
        bench.require_finite(model, logits, f"S={width} final")

        rows = collect_regions(args.meas)
        region_total = sum(r["ms_per_window"] for r in rows)
        all_results[str(width)] = {
            "instrumented_wall_ms": wall_ms,
            "region_total_ms": region_total,
            "regions": rows,
        }
        print(f"\n[S={width}] instrumented wall {wall_ms:.3f} ms/window; "
              f"region sum {region_total:.3f} ms (regions may nest)")
        for r in rows:
            print(f"  {r['region']:<24} {r['ms_per_window']:8.3f} ms  x{r['calls_per_window']:.1f}/window")

    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.result_json, "w") as handle:
            json.dump({
                "mode": args.mode,
                "tp_backend": args.tp_backend if args.mode == "tp" else "none",
                "placement": placement,
                "ctx": args.ctx,
                "warm": args.warm,
                "meas": args.meas,
                "widths": all_results,
            }, handle, indent=2, sort_keys=True)
        print(f"[result] saved {args.result_json}")

    model.unload()


if __name__ == "__main__":
    main()
