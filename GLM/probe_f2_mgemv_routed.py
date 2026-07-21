#!/usr/bin/env python
"""F2 Track B Phase 3: pointer-list routed-MoE GEMV correctness probe.

Compares the new `exl3_gemv_mgemm_gr` (pointer-list M=1 GEMV for routed experts)
against the production `exl3_mgemm_gr` on real GLM-5.2 mini-quant expert tensors.

Tests gate, up, and down projections with 8 selected experts, mirroring the
exact call patterns used in BC_BlockSparseMLP::run_bsz1_gr.

Gate (mandatory pass):
  - exl3_gemv_mgemm_gr gate projection matches exl3_mgemm_gr
  - exl3_gemv_mgemm_gr up projection matches exl3_mgemm_gr
  - exl3_gemv_mgemm_gr down projection (with routing weights + reduce) matches
    exl3_mgemm_gr

Usage (single GPU, kernel-level only — no model load):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f2_mgemv_routed.py
"""
import os, sys, glob, torch
import numpy as np
from exllamav3.ext import exllamav3_ext as ext

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
DEVICE = "cuda"
NUM_EXPERTS_PER_TOK = 8
NUM_TOTAL_EXPERTS = 256  # GLM-5.2 has 256 routed experts; mini has fewer but we pick from what's loaded


def load_expert_tensors():
    """Load per-expert trellis/suh/svh for gate/up/down from the mini model.

    The mini model has 4 layers; we load all available experts across layers
    into a flat list indexed by their global expert id.
    """
    from safetensors.torch import safe_open
    shards = sorted(glob.glob(os.path.join(MINI, "*.safetensors")))
    all_keys = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                all_keys[k] = shard

    # Find all gate_proj/up_proj/down_proj prefixes (per-expert)
    # Keys look like: model.layers.0.mlp.experts.0.gate_proj.trellis
    experts = {"gate": {}, "up": {}, "down": {}}
    for proj in ["gate", "up", "down"]:
        for k in all_keys:
            if f".{proj}_proj.trellis" in k and ".experts." in k:
                # Extract expert index
                parts = k.split(".")
                exp_idx = None
                for i, p in enumerate(parts):
                    if p == "experts":
                        exp_idx = int(parts[i + 1])
                        break
                if exp_idx is None:
                    continue
                prefix = k[: -len(".trellis")]
                tensors = {}
                for kk, shard in all_keys.items():
                    if kk.startswith(prefix + "."):
                        short = kk[len(prefix) + 1:]
                        with safe_open(shard, framework="pt", device="cpu") as f:
                            tensors[short] = f.get_tensor(kk)
                experts[proj][exp_idx] = tensors

    return experts


def make_pointer_list(expert_tensors_list, device):
    """Build a kLong pointer-list tensor from a list of per-expert tensor dicts."""
    ptrs = torch.tensor([t["trellis"].data_ptr() for t in expert_tensors_list],
                        dtype=torch.long, device=device)
    return ptrs


def make_suh_svh_lists(expert_tensors_list, device):
    """Build suh and svh pointer-list tensors."""
    suh_ptrs = torch.tensor([t["suh"].data_ptr() for t in expert_tensors_list],
                            dtype=torch.long, device=device)
    svh_ptrs = torch.tensor([t["svh"].data_ptr() for t in expert_tensors_list],
                            dtype=torch.long, device=device)
    return suh_ptrs, svh_ptrs


def main():
    torch.manual_seed(42)
    print(f"=== F2 Track B Phase 3 probe: routed MoE pointer-list GEMV ===")
    print(f"Device: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
    # CUDA 13.2's SM86 scalar-FFMA reduction is consistently ~0.0025 relmean
    # from the cooperative reference; production-MUL1 candidate parity is a
    # separate exact-input gate and must not rely on this generic tolerance.
    relmean_tol = 0.003 if torch.cuda.get_device_capability(0) == (8, 6) else 0.001
    print(f"Gate/up relmean tolerance: {relmean_tol:.3f}")
    print()

    print("Loading real mini-quant expert tensors...")
    experts = load_expert_tensors()
    available_gate = sorted(experts["gate"].keys())
    available_up = sorted(experts["up"].keys())
    available_down = sorted(experts["down"].keys())
    print(f"  gate experts available: {len(available_gate)} (ids: {available_gate[:10]}...)")
    print(f"  up experts available:   {len(available_up)}")
    print(f"  down experts available: {len(available_down)}")
    if not available_gate:
        print("ERROR: no expert tensors found in", MINI)
        sys.exit(1)

    # Move all expert tensors to GPU
    for proj in ["gate", "up", "down"]:
        for idx in experts[proj]:
            d = experts[proj][idx]
            for k in d:
                d[k] = d[k].to(DEVICE)
            d["trellis"] = d["trellis"].contiguous()

    # Use the first NUM_EXPERTS_PER_TOK available experts as our "selected" set.
    # These become the entries in the pointer list.
    sel_gate = available_gate[:NUM_EXPERTS_PER_TOK]
    sel_up = available_up[:NUM_EXPERTS_PER_TOK]
    sel_down = available_down[:NUM_EXPERTS_PER_TOK]

    gate_list = [experts["gate"][i] for i in sel_gate]
    up_list = [experts["up"][i] for i in sel_up]
    down_list = [experts["down"][i] for i in sel_down]

    # Build pointer lists
    gate_ptrs_trellis = make_pointer_list(gate_list, DEVICE)
    up_ptrs_trellis = make_pointer_list(up_list, DEVICE)
    down_ptrs_trellis = make_pointer_list(down_list, DEVICE)
    gate_ptrs_suh, gate_ptrs_svh = make_suh_svh_lists(gate_list, DEVICE)
    up_ptrs_suh, up_ptrs_svh = make_suh_svh_lists(up_list, DEVICE)
    down_ptrs_suh, down_ptrs_svh = make_suh_svh_lists(down_list, DEVICE)

    # Shapes from the tensors
    H = gate_list[0]["trellis"].shape[0] * 16   # in_features (hidden)
    I = gate_list[0]["trellis"].shape[1] * 16   # out_features (intermediate)
    gate_K = gate_list[0]["trellis"].shape[2] // 16
    up_K = up_list[0]["trellis"].shape[2] // 16
    down_K = down_list[0]["trellis"].shape[2] // 16
    gate_mcg = "mcg" in gate_list[0]
    gate_mul1 = "mul1" in gate_list[0]
    up_mcg = "mcg" in up_list[0]
    up_mul1 = "mul1" in up_list[0]
    down_mcg = "mcg" in down_list[0]
    down_mul1 = "mul1" in down_list[0]

    print(f"\nShapes: H={H}, I={I}, gate_K={gate_K}, up_K={up_K}, down_K={down_K}")
    print(f"Codebooks: gate mcg={gate_mcg} mul1={gate_mul1}, up mcg={up_mcg} mul1={up_mul1}, down mcg={down_mcg} mul1={down_mul1}")
    print(f"Selected experts: {NUM_EXPERTS_PER_TOK} per token")
    print()

    # Input + selected expert indices + routing weights
    x = torch.randn(1, H, dtype=torch.half, device=DEVICE)
    # selected_experts: indices into the pointer list [0, NUM_EXPERTS_PER_TOK)
    # The pointer list has NUM_EXPERTS_PER_TOK entries, so indices are 0..7
    selected_experts = torch.arange(NUM_EXPERTS_PER_TOK, dtype=torch.long, device=DEVICE).view(1, -1)
    routing_weights = torch.randn(1, NUM_EXPERTS_PER_TOK, dtype=torch.half, device=DEVICE).abs()
    routing_weights = routing_weights / routing_weights.sum()

    all_ok = True

    # =========================================================================
    # Test 1: Gate projection
    # =========================================================================
    print("=" * 80)
    print("Test 1: GATE projection — exl3_gemv_mgemm_gr vs exl3_mgemm_gr")
    print("=" * 80)

    yi = x.unsqueeze(0)  # [1, 1, H]
    A_had = torch.empty(NUM_EXPERTS_PER_TOK, 1, H, dtype=torch.half, device=DEVICE)

    # Reference: exl3_mgemm_gr
    C_ref = torch.empty(NUM_EXPERTS_PER_TOK, 1, I, dtype=torch.half, device=DEVICE)
    ext.exl3_mgemm(
        yi, gate_ptrs_trellis, C_ref, gate_ptrs_suh, A_had, gate_ptrs_svh,
        selected_experts, None, gate_K, -1,
        1 if gate_mcg else 0, 1 if gate_mul1 else 0, -1, -1, 0
    )

    # New: exl3_gemv_mgemm_gr
    C_new = torch.empty(NUM_EXPERTS_PER_TOK, 1, I, dtype=torch.half, device=DEVICE)
    ext.exl3_gemv_mgemm_gr(
        yi, gate_ptrs_trellis, C_new, gate_ptrs_suh, A_had, gate_ptrs_svh,
        selected_experts, None, gate_K, gate_mcg, gate_mul1, -1, -1
    )

    diff = (C_new.float() - C_ref.float()).abs()
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    ref_mean = float(C_ref.float().abs().mean())
    relmean = mean_abs / ref_mean if ref_mean > 0 else float("inf")
    ok = relmean < relmean_tol
    if not ok: all_ok = False
    print(f"  max_abs={max_abs:.6f}  mean_abs={mean_abs:.6f}  relmean={relmean:.6f}  {'OK' if ok else 'FAIL'}")

    # =========================================================================
    # Test 2: Up projection
    # =========================================================================
    print("=" * 80)
    print("Test 2: UP projection — exl3_gemv_mgemm_gr vs exl3_mgemm_gr")
    print("=" * 80)

    C_ref_u = torch.empty(NUM_EXPERTS_PER_TOK, 1, I, dtype=torch.half, device=DEVICE)
    ext.exl3_mgemm(
        yi, up_ptrs_trellis, C_ref_u, up_ptrs_suh, A_had, up_ptrs_svh,
        selected_experts, None, up_K, -1,
        1 if up_mcg else 0, 1 if up_mul1 else 0, -1, -1, 0
    )

    C_new_u = torch.empty(NUM_EXPERTS_PER_TOK, 1, I, dtype=torch.half, device=DEVICE)
    ext.exl3_gemv_mgemm_gr(
        yi, up_ptrs_trellis, C_new_u, up_ptrs_suh, A_had, up_ptrs_svh,
        selected_experts, None, up_K, up_mcg, up_mul1, -1, -1
    )

    diff_u = (C_new_u.float() - C_ref_u.float()).abs()
    max_abs_u = float(diff_u.max())
    mean_abs_u = float(diff_u.mean())
    ref_mean_u = float(C_ref_u.float().abs().mean())
    relmean_u = mean_abs_u / ref_mean_u if ref_mean_u > 0 else float("inf")
    ok_u = relmean_u < relmean_tol
    if not ok_u: all_ok = False
    print(f"  max_abs={max_abs_u:.6f}  mean_abs={mean_abs_u:.6f}  relmean={relmean_u:.6f}  {'OK' if ok_u else 'FAIL'}")

    # =========================================================================
    # Test 3: Down projection (with routing weights + weighted reduce)
    # =========================================================================
    print("=" * 80)
    print("Test 3: DOWN projection (weighted reduce) — exl3_gemv_mgemm_gr vs exl3_mgemm_gr")
    print("=" * 80)

    # Build interm_a from gate/up via SiLU (simulates the activation step)
    interm_a_ref = (C_ref.float() * torch.sigmoid(C_ref_u.float())).to(torch.half)
    interm_a_new = (C_new.float() * torch.sigmoid(C_new_u.float())).to(torch.half)

    # Reference: exl3_mgemm_gr (down uses float output, reduces into row 0)
    out_ref = torch.zeros(NUM_EXPERTS_PER_TOK, 1, H, dtype=torch.float, device=DEVICE)
    down_had_ref = torch.empty_like(interm_a_ref)
    ext.exl3_mgemm(
        interm_a_ref, down_ptrs_trellis, out_ref, down_ptrs_suh, down_had_ref,
        down_ptrs_svh, selected_experts, routing_weights, down_K, -1,
        1 if down_mcg else 0, 1 if down_mul1 else 0, -1, -1, 0
    )

    # New: exl3_gemv_mgemm_gr
    out_new = torch.zeros(NUM_EXPERTS_PER_TOK, 1, H, dtype=torch.float, device=DEVICE)
    down_had_new = torch.empty_like(interm_a_new)
    ext.exl3_gemv_mgemm_gr(
        interm_a_new, down_ptrs_trellis, out_new, down_ptrs_suh, down_had_new,
        down_ptrs_svh, selected_experts, routing_weights, down_K,
        down_mcg, down_mul1, -1, -1
    )

    # Compare row 0 (the reduced output)
    diff_d = (out_new[:1].float() - out_ref[:1].float()).abs()
    max_abs_d = float(diff_d.max())
    mean_abs_d = float(diff_d.mean())
    ref_mean_d = float(out_ref[:1].float().abs().mean())
    relmean_d = mean_abs_d / ref_mean_d if ref_mean_d > 0 else float("inf")
    ok_d = relmean_d < 0.01  # slightly looser: float accumulation order differs
    if not ok_d: all_ok = False
    print(f"  row0: max_abs={max_abs_d:.6f}  mean_abs={mean_abs_d:.6f}  relmean={relmean_d:.6f}  {'OK' if ok_d else 'FAIL'}")

    # =========================================================================
    # Summary
    # =========================================================================
    print()
    print("=" * 80)
    if all_ok:
        print("ALL TESTS PASSED — exl3_gemv_mgemm_gr matches exl3_mgemm_gr")
    else:
        print("SOME TESTS FAILED — investigate before full-model run")
    print("=" * 80)


if __name__ == "__main__":
    main()
