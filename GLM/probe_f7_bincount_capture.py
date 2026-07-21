#!/usr/bin/env python
"""
F7_moe_kernel §4 verification: is torch.scatter_add_ capture-safe (replaces
the capture-hostile torch.bincount)?

The de-risk failed at `torch.bincount(...)` because bincount on a CUDA tensor
reads input.max() (D2H sync) to size its output. The fix replaced it with a
fixed-size scatter_add_. This probe verifies scatter_add_ is cleanly capturable
(no host readback / sync during capture) AND replays correctly.

This isolates the counting-op question from the full b12x/indexer capture
(which has separate stateful-cache issues tracked in F7_graph_handover §4.2/4.3).

Usage:
  CUDA_VISIBLE_DEVICES=0 python GLM/probe_f7_bincount_capture.py
"""
import torch

def main():
    dev = torch.device("cuda:0")
    E = 256  # num_experts

    # Simulate flat_expert_local (int64, values in [0, E])
    torch.manual_seed(0)
    flat = torch.randint(0, E, (2048 * 8,), device=dev, dtype=torch.int64)

    # Fixed-address static input/output for the graph
    static_flat = torch.empty_like(flat)
    static_flat.copy_(flat)
    static_count = torch.zeros(E + 1, dtype=torch.int64, device=dev)

    def count_op(inp):
        c = torch.zeros(E + 1, dtype=torch.int64, device=inp.device)
        c.scatter_add_(0, inp, torch.ones_like(inp))
        return c

    # Eager reference
    ref = count_op(flat)

    # Warmup
    for _ in range(3):
        static_count.zero_()
        static_count.scatter_add_(0, static_flat, torch.ones_like(static_flat))
    torch.cuda.synchronize()

    # Capture
    graph = torch.cuda.CUDAGraph()
    cap = torch.cuda.Stream(device=dev)
    cap.wait_stream(torch.cuda.current_stream(dev))
    try:
        with torch.cuda.device(dev), torch.cuda.graph(graph, stream=cap):
            static_count.zero_()
            static_count.scatter_add_(0, static_flat, torch.ones_like(static_flat))
    except RuntimeError as e:
        print(f"RESULT: FAIL -- capture raised: {e}")
        return
    torch.cuda.current_stream(dev).wait_stream(cap)
    print("[capture] scatter_add_ graph captured OK (no host sync)")

    # Replay with same input
    static_flat.copy_(flat)
    graph.replay()
    torch.cuda.synchronize()
    same_ok = torch.equal(static_count, ref)
    print(f"[same-x ] equal to eager reference: {same_ok}")

    # Replay with a DIFFERENT input (different distribution)
    flat2 = torch.randint(0, E, (2048 * 8,), device=dev, dtype=torch.int64)
    ref2 = count_op(flat2)
    static_flat.copy_(flat2)
    graph.replay()
    torch.cuda.synchronize()
    diff_ok = torch.equal(static_count, ref2)
    print(f"[diff-x ] equal to eager reference: {diff_ok}")

    print()
    print(f"RESULT: {'PASS' if same_ok and diff_ok else 'FAIL'}")
    if same_ok and diff_ok:
        print("  -> scatter_add_ is graph-capturable and replays correctly.")
        print("     The bincount capture blocker is resolved.")

if __name__ == "__main__":
    main()
