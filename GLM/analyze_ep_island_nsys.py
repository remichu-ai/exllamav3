#!/usr/bin/env python3
"""Summarize the bounded two-GPU EP-island Nsight Systems capture."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def interval_total(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in intervals)


def intersection_total(
    left: list[tuple[int, int]],
    right: list[tuple[int, int]],
) -> int:
    total = 0
    left_i = 0
    right_i = 0
    while left_i < len(left) and right_i < len(right):
        left_start, left_end = left[left_i]
        right_start, right_end = right[right_i]
        total += max(0, min(left_end, right_end) - max(left_start, right_start))
        if left_end <= right_end:
            left_i += 1
        else:
            right_i += 1
    return total


def clipped_interval(start: int, end: int, range_start: int, range_end: int):
    start = max(start, range_start)
    end = min(end, range_end)
    return (start, end) if end > start else None


def analyze(path: Path, range_name: str, windows: int, layers: int) -> dict:
    connection = sqlite3.connect(path)
    cursor = connection.cursor()
    row = cursor.execute(
        "SELECT start, end FROM NVTX_EVENTS WHERE text = ? AND end IS NOT NULL",
        (range_name,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"NVTX range {range_name!r} not found in {path}")
    range_start, range_end = row

    tables = {
        item[0]
        for item in cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    activity: dict[int, list[tuple[int, int]]] = {}
    launches: dict[int, int] = {}
    for table in (
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    ):
        if table not in tables:
            continue
        for start, end, device in cursor.execute(
            f"SELECT start, end, deviceId FROM {table} "
            "WHERE start < ? AND end > ?",
            (range_end, range_start),
        ):
            interval = clipped_interval(start, end, range_start, range_end)
            if interval is not None:
                activity.setdefault(device, []).append(interval)
                launches[device] = launches.get(device, 0) + 1

    merged = {device: merge_intervals(values) for device, values in activity.items()}
    wall_ns = range_end - range_start
    devices = {}
    for device, intervals in sorted(merged.items()):
        busy_ns = interval_total(intervals)
        first = intervals[0][0]
        last = intervals[-1][1]
        span_ns = last - first
        devices[str(device)] = {
            "activity_count": launches[device],
            "busy_ms_per_window": busy_ns / windows / 1e6,
            "span_ms_per_window": span_ns / windows / 1e6,
            "internal_gap_ms_per_window": (span_ns - busy_ns) / windows / 1e6,
            "range_prolog_ms": (first - range_start) / 1e6,
            "range_tail_ms": (range_end - last) / 1e6,
        }

    overlap_ns = 0
    device_ids = sorted(merged)
    if len(device_ids) == 2:
        overlap_ns = intersection_total(merged[device_ids[0]], merged[device_ids[1]])

    p2p = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        query = (
            "SELECT srcDeviceId, dstDeviceId, COUNT(*), SUM(bytes), SUM(end-start) "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE start < ? AND end > ? AND srcDeviceId != dstDeviceId "
            "GROUP BY srcDeviceId, dstDeviceId ORDER BY srcDeviceId, dstDeviceId"
        )
        for src, dst, count, num_bytes, duration_ns in cursor.execute(
            query, (range_end, range_start)
        ):
            p2p.append({
                "src": src,
                "dst": dst,
                "count": count,
                "count_per_window": count / windows,
                "mib_per_window": num_bytes / windows / 2**20,
                "busy_ms_per_window": duration_ns / windows / 1e6,
            })

    connection.close()
    return {
        "sqlite": str(path),
        "range": range_name,
        "windows": windows,
        "moe_layers": layers,
        "wall_ms_per_window": wall_ns / windows / 1e6,
        "devices": devices,
        "cross_device_overlap_ms_per_window": overlap_ns / windows / 1e6,
        "cross_device_overlap_us_per_moe_layer": overlap_ns / windows / layers / 1e3,
        "p2p": p2p,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--range", default="ep_island_s4_batch")
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--layers", type=int, default=23)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.windows < 1 or args.layers < 1:
        raise ValueError("windows and layers must be positive")

    result = analyze(args.sqlite, args.range, args.windows, args.layers)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
