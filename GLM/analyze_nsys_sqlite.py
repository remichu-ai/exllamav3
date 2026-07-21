#!/usr/bin/env python
"""
Analyze an nsys sqlite export from GLM/probe_nsys_profile.py.

Splits the trace by the NVTX "prefill" / "decode" ranges and reports, per phase
and per device:
  - wall time, GPU busy time (union of kernel+memcpy intervals), idle %
  - top kernels by total time
  - memcpy breakdown (D2D/H2D/D2H) + sync API time
  - per-token stats for decode (from decode_tok ranges): kernel count,
    launch count, busy per device
  - segment-graph boundary gaps, eager kernel count, and graph-launch/API time

Usage: python GLM/analyze_nsys_sqlite.py GLM/logs/nsys_hybrid_16k.sqlite
"""
from __future__ import annotations
import sqlite3
import sys
from collections import defaultdict


def union_len(intervals):
    if not intervals:
        return 0
    intervals.sort()
    tot = 0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    tot += ce - cs
    return tot


def median(values):
    values = sorted(values)
    if not values:
        return float("nan")
    n = len(values)
    if n % 2:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2


def main(path):
    con = sqlite3.connect(path)
    cur = con.cursor()

    tables = {r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    print(f"tables: {sorted(t for t in tables if 'CUPTI' in t or 'NVTX' in t)}")

    # --- NVTX phase ranges ---
    nvtx = list(cur.execute(
        "SELECT text, start, end FROM NVTX_EVENTS "
        "WHERE text IN ('prefill','decode','decode_tok') AND end IS NOT NULL"))
    phases = {}
    tok_ranges = []
    for text, s, e in nvtx:
        if text == 'decode_tok':
            tok_ranges.append((s, e))
        else:
            phases[text] = (s, e)
    for name, (s, e) in phases.items():
        print(f"phase {name}: {(e - s) / 1e6:.1f} ms")
    print(f"decode_tok ranges: {len(tok_ranges)}")

    # --- string map ---
    strings = dict(cur.execute("SELECT id, value FROM StringIds"))

    # --- kernels ---
    kern = list(cur.execute(
        "SELECT start, end, deviceId, shortName, gridX*gridY*gridZ "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    # --- memcpy ---
    memcpy = list(cur.execute(
        "SELECT start, end, deviceId, copyKind, bytes "
        "FROM CUPTI_ACTIVITY_KIND_MEMCPY")) if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables else []
    # --- runtime API ---
    runtime = list(cur.execute(
        "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME")) \
        if 'CUPTI_ACTIVITY_KIND_RUNTIME' in tables else []

    copykind = {0: 'unk', 1: 'H2D', 2: 'D2H', 8: 'D2D', 10: 'P2P(D2D)',
                11: 'P2P(D2D)'}

    for name, (ps, pe) in sorted(phases.items()):
        wall = pe - ps
        print("\n" + "=" * 78)
        print(f"PHASE {name}  wall={wall / 1e6:.1f} ms")
        print("=" * 78)

        by_dev = defaultdict(list)
        ktime = defaultdict(float)
        kcount = defaultdict(int)
        for s, e, dev, sn, _grid in kern:
            if s >= ps and s < pe:
                by_dev[dev].append((s, e))
                key = (dev, strings.get(sn, sn))
                ktime[key] += (e - s)
                kcount[key] += 1

        mtime = defaultdict(float)
        mbytes = defaultdict(float)
        for s, e, dev, ck, b in memcpy:
            if s >= ps and s < pe:
                by_dev[dev].append((s, e))
                k = (dev, copykind.get(ck, str(ck)))
                mtime[k] += (e - s)
                mbytes[k] += b

        print(f"{'dev':>4} {'busy ms':>10} {'busy %':>8}")
        total_busy = 0
        for dev in sorted(by_dev):
            busy = union_len(by_dev[dev])
            total_busy += busy
            print(f"{dev:>4} {busy / 1e6:>10.1f} {100.0 * busy / wall:>7.1f}%")
        print(f" sum {total_busy / 1e6:>10.1f}")

        print(f"\nTop kernels ({name}):")
        top = sorted(ktime.items(), key=lambda kv: -kv[1])[:25]
        for (dev, kname), t in top:
            n = kcount[(dev, kname)]
            print(f"  dev{dev} {t / 1e6:>9.2f} ms {n:>7}x {t / n / 1e3:>8.1f} us/call  {kname[:80]}")

        if mtime:
            print(f"\nMemcpy ({name}):")
            for (dev, kind), t in sorted(mtime.items(), key=lambda kv: -kv[1]):
                gb = mbytes[(dev, kind)] / 1e9
                print(f"  dev{dev} {kind:>9} {t / 1e6:>9.2f} ms  {gb:.3f} GB")

        if runtime:
            rt = defaultdict(float)
            rc = defaultdict(int)
            for s, e, nid in runtime:
                if s >= ps and s < pe:
                    nm = strings.get(nid, str(nid))
                    rt[nm] += (e - s)
                    rc[nm] += 1
            print(f"\nTop CUDA API (CPU time, {name}):")
            for nm, t in sorted(rt.items(), key=lambda kv: -kv[1])[:12]:
                print(f"  {t / 1e6:>9.2f} ms {rc[nm]:>8}x  {nm[:70]}")

    # --- per-token decode detail ---
    if tok_ranges:
        print("\n" + "=" * 78)
        print(f"PER-TOKEN decode detail ({len(tok_ranges)} tokens)")
        print("=" * 78)
        walls = [(e - s) / 1e6 for s, e in tok_ranges]
        walls_sorted = sorted(walls)
        print(f"wall/tok ms: mean={sum(walls)/len(walls):.2f} "
              f"p50={walls_sorted[len(walls)//2]:.2f} "
              f"min={walls_sorted[0]:.2f} max={walls_sorted[-1]:.2f}")
        # busy per device within token ranges (use median token)
        med_s, med_e = sorted(tok_ranges, key=lambda r: r[1] - r[0])[len(tok_ranges) // 2]
        by_dev = defaultdict(list)
        nk = 0
        for s, e, dev, sn, _g in kern:
            if s >= med_s and s < med_e:
                by_dev[dev].append((s, e))
                nk += 1
        nmc = 0
        for s, e, dev, ck, b in memcpy:
            if s >= med_s and s < med_e:
                by_dev[dev].append((s, e))
                nmc += 1
        print(f"median token: wall={(med_e - med_s) / 1e6:.2f} ms "
              f"kernels={nk} memcpys={nmc}")
        for dev in sorted(by_dev):
            busy = union_len(by_dev[dev])
            print(f"  dev{dev} busy={busy / 1e6:.2f} ms")
        if runtime:
            nlaunch = sync_t = 0
            for s, e, nid in runtime:
                if s >= med_s and s < med_e:
                    nm = strings.get(nid, str(nid))
                    if 'LaunchKernel' in nm:
                        nlaunch += 1
                    if 'Synchronize' in nm:
                        sync_t += (e - s)
            print(f"  launches={nlaunch} syncCPU={sync_t / 1e6:.2f} ms")

    # --- segment-graph replay/handoff detail ---
    # This estimates the upper bound for collapsing host-dispatched per-device
    # graph replays. CUDA API duration can include time blocked behind useful GPU
    # work, so report it separately from actual graph-to-graph device gaps.
    if tok_ranges and 'graphId' in {
            r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}:
        graph_kern = list(cur.execute(
            "SELECT start, end, deviceId, graphId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL"))
        memcpy_detail = list(cur.execute(
            "SELECT start, end, graphNodeId, correlationId "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY")) \
            if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables else []
        runtime_corr = {}
        if 'CUPTI_ACTIVITY_KIND_RUNTIME' in tables:
            for s, e, nid, corr in cur.execute(
                    "SELECT start, end, nameId, correlationId "
                    "FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
                if corr is not None:
                    runtime_corr[corr] = (s, e, strings.get(nid, str(nid)))

        token_stats = []
        for ts, te in sorted(tok_ranges):
            spans = {}
            eager_kernels = 0
            all_activity = []
            for s, e, dev, graph_id in graph_kern:
                if ts <= s < te:
                    all_activity.append((s, e))
                    if graph_id is None:
                        eager_kernels += 1
                    elif dev not in spans:
                        spans[dev] = [s, e]
                    else:
                        spans[dev][0] = min(spans[dev][0], s)
                        spans[dev][1] = max(spans[dev][1], e)

            token_memcpy = []
            for s, e, graph_node_id, corr in memcpy_detail:
                if ts <= s < te:
                    all_activity.append((s, e))
                    token_memcpy.append((s, e, graph_node_id, corr))

            ordered = sorted(
                ((s, e, dev) for dev, (s, e) in spans.items()),
                key=lambda x: x[0])
            if len(ordered) < 2:
                continue

            boundary_gaps = []
            boundary_memcpy_busy = []
            boundary_api_ns = []
            boundary_api_calls = []
            for (_, prev_e, _), (next_s, _, _) in zip(ordered, ordered[1:]):
                boundary_gaps.append(next_s - prev_e)
                gap_copies = [
                    (s, e) for s, e, graph_node_id, _ in token_memcpy
                    if graph_node_id is None and prev_e <= s < next_s]
                boundary_memcpy_busy.append(union_len(gap_copies))
                correlations = {
                    corr for s, _, graph_node_id, corr in token_memcpy
                    if graph_node_id is None and prev_e <= s < next_s
                    and corr is not None}
                api = [runtime_corr[corr] for corr in correlations
                       if corr in runtime_corr]
                boundary_api_ns.append(sum(e - s for s, e, _ in api))
                boundary_api_calls.append(len(api))

            graph_api = [
                (s, e) for s, e, nid in runtime
                if ts <= s < te and 'cudaGraphLaunch' in strings.get(nid, str(nid))]
            first_activity = min(s for s, _ in all_activity)
            last_activity = max(e for _, e in all_activity)
            token_stats.append({
                "ts": ts,
                "te": te,
                "first_activity": first_activity,
                "last_activity": last_activity,
                "ordered": ordered,
                "eager_kernels": eager_kernels,
                "boundary_gaps": boundary_gaps,
                "boundary_memcpy_busy": boundary_memcpy_busy,
                "boundary_api_ns": boundary_api_ns,
                "boundary_api_calls": boundary_api_calls,
                "graph_api_ns": sum(e - s for s, e in graph_api),
                "graph_api_calls": len(graph_api),
            })

        if token_stats:
            print("\n" + "=" * 78)
            print(f"SEGMENT-GRAPH decode detail ({len(token_stats)} tokens)")
            print("=" * 78)
            replay_counts = [len(t["ordered"]) for t in token_stats]
            eager_counts = [t["eager_kernels"] for t in token_stats]
            graph_api_ms = [t["graph_api_ns"] / 1e6 for t in token_stats]
            graph_api_calls = [t["graph_api_calls"] for t in token_stats]
            print(f"graph replays/tok p50={median(replay_counts):.1f}; "
                  f"eager kernels/tok p50={median(eager_counts):.1f}")
            print(f"cudaGraphLaunch CPU/tok p50={median(graph_api_ms):.3f} ms "
                  f"in {median(graph_api_calls):.1f} calls "
                  "(blocking-inclusive, not removable wall)")

            num_boundaries = min(len(t["boundary_gaps"]) for t in token_stats)
            for i in range(num_boundaries):
                devices = [(t["ordered"][i][2], t["ordered"][i + 1][2])
                           for t in token_stats]
                src_dev, dst_dev = max(set(devices), key=devices.count)
                gaps_ms = [t["boundary_gaps"][i] / 1e6 for t in token_stats]
                copy_ms = [t["boundary_memcpy_busy"][i] / 1e6
                           for t in token_stats]
                api_ms = [t["boundary_api_ns"][i] / 1e6 for t in token_stats]
                api_calls = [t["boundary_api_calls"][i] for t in token_stats]
                print(f"  boundary {src_dev}->{dst_dev}: gap p50={median(gaps_ms):.3f} ms; "
                      f"copy busy={median(copy_ms):.3f} ms; "
                      f"copy API={median(api_ms):.3f} ms/{median(api_calls):.1f} calls")

            total_gap_ms = [sum(t["boundary_gaps"]) / 1e6 for t in token_stats]
            total_copy_ms = [sum(t["boundary_memcpy_busy"]) / 1e6
                             for t in token_stats]
            total_api_ms = [sum(t["boundary_api_ns"]) / 1e6 for t in token_stats]
            total_api_calls = [sum(t["boundary_api_calls"]) for t in token_stats]
            prolog_ms = [(t["ordered"][0][0] - t["ts"]) / 1e6
                         for t in token_stats]
            graph_tail_ms = [(t["te"] - t["ordered"][-1][1]) / 1e6
                             for t in token_stats]
            print(f"boundary total/tok p50: gap={median(total_gap_ms):.3f} ms; "
                  f"copy busy={median(total_copy_ms):.3f} ms; "
                  f"copy API={median(total_api_ms):.3f} ms/"
                  f"{median(total_api_calls):.1f} calls")
            print(f"NVTX prolog->first graph p50={median(prolog_ms):.3f} ms; "
                  f"last graph->NVTX end p50={median(graph_tail_ms):.3f} ms")

            inter_token_idle_ms = []
            for current, nxt in zip(token_stats, token_stats[1:]):
                inter_token_idle_ms.append(
                    (nxt["first_activity"] - current["last_activity"]) / 1e6)
            if inter_token_idle_ms:
                print("epilog GPU end->next-token GPU prolog p50="
                      f"{median(inter_token_idle_ms):.3f} ms")


if __name__ == "__main__":
    main(sys.argv[1])
