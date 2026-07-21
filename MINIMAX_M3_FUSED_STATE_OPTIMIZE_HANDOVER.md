# MiniMax-M3 Fused-State KV-Outer Optimization Handover

Date: 2026-06-21

This handover continues from commit:

```text
fa7b15a Add slot-serial fused-state KV-outer prefill path for MiniMax-M3
```

## TL;DR

The slot-serial fused-state KV-outer path (`params["minimax_m3_sparse_kv_outer_fused_state"] = True`) is **correct** but ~5% slower than the old two-kernel KV-outer on mini 32k. Two fixable bottlenecks:

1. **Builder overhead 25.8ms** → single sort + per-slot slicing (target: <3ms)
2. **State update 30.7ms** → fp16 state_acc (target: ~15ms)

Combined target: sparse layer ~20ms → total tok/s ~32.7k+ (matching or beating two-kernel).

## Required first reads

In the new session:

```text
experiment_result.md           # latest entry at the top
MINIMAX_M3_KV_OUTER_FUSED_HANDOVER.md
MINIMAX_M3_KV_OUTER_FUSED_STATE_HANDOVER.md
exllamav3/modules/minimax_m3_sparse_attn.py
```

Inspect commit:

```bash
git show --stat fa7b15a
```

## Current code state

### `exllamav3/modules/minimax_m3_sparse_attn.py`

Key symbols from commit `fa7b15a`:

```text
_minimax_m3_sparse_prefill_kv_outer_state_update_kernel     # state update Triton kernel
_minimax_m3_sparse_prefill_kv_outer_state_finalize_kernel   # finalize Triton kernel
_minimax_m3_build_kv_outer_slot_tiles                       # per-slot builder (in use)
_minimax_m3_build_kv_outer_slot_serial_tiles                # batch builder (written but UNUSED)
minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton  # wrapper
```

The wrapper currently calls `_minimax_m3_build_kv_outer_slot_tiles` **64 times per sparse layer** (16 slots × 4 kv_heads on mini). Each call does a GPU `argsort`.

### `exllamav3/modules/attn.py`

Dispatch (inside `hybrid_kv_outer` aligned-prefill branch):

```python
if params.get("minimax_m3_sparse_kv_outer_fused_state", False):
    kv_outer_func = minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton
    kv_outer_kwargs = {
        "block_q": params.get("minimax_m3_sparse_kv_outer_block_q", 4),
        "block_d": params.get("minimax_m3_sparse_kv_outer_block_d"),
    }
elif params.get("minimax_m3_sparse_kv_outer_fused", False):
    # direct fused path
else:
    # old two-kernel KV-outer
```

### Scripts

Both have `--sparse-kv-outer-fused-state` flag:

- `util/compare_minimax_m3_exl3_hf_reference.py`
- `util/profile_minimax_m3_hybrid_kv_outer.py`

### Tests

- `tests/test_minimax_m3_sparse_attn.py` — `test_fused_state_kv_outer_matches_two_kernel` compares fused_state vs two-kernel with duplicate top-k blocks.
- Baseline: 31 passed.

## Bottleneck 1: Builder overhead (fix first)

### Problem

Each call to `_minimax_m3_build_kv_outer_slot_tiles` does:

```python
order = torch.argsort(sort_keys, stable=True)  # GPU launch
counts = torch.bincount(...)                    # another GPU launch
```

64 calls per sparse layer = 128 GPU launches for builder alone. On the full model (40 sparse layers), this would be 5120 launches just for building tiles. The two-kernel path does 4 `argsort`s total.

### Fix: wire up the batch builder

The function `_minimax_m3_build_kv_outer_slot_serial_tiles` is already written in the file. It does ONE `argsort` per kv_head (4 total on mini) by sorting with a composite key:

```python
sort_keys = valid_s * max_entries_per_slot + valid_batch * max_sparse_blocks + valid_blocks
```

It returns per-slot tile structures that need to be fed to the update kernel.

**What needs to change in the wrapper:**

The current loop:

```python
for slot in range(topk_blocks):
    for kv_head in range(num_kv_heads):
        tiles = _minimax_m3_build_kv_outer_slot_tiles(topk[index_head], slot, ...)
        if tiles is None: continue
        tile_keys, tile_starts, row_offsets, sorted_queries = tiles
        _minimax_m3_sparse_prefill_kv_outer_state_update_kernel[(tile_keys.numel(),)](
            ... sorted_queries=sorted_queries, row_offsets=row_offsets, ...
        )
```

Needs to become:

```python
for kv_head in range(num_kv_heads):
    serial = _minimax_m3_build_kv_outer_slot_serial_tiles(topk[index_head], batch, query_len, max_sparse_blocks, block_q)
    if serial is None: continue
    tile_keys_list, tile_starts_list, sorted_queries, slot_boundaries, slot_inner = serial
    
    for slot in range(topk_blocks):
        tile_keys = tile_keys_list[slot]
        if tile_keys is None: continue
        tile_starts = tile_starts_list[slot]
        # tile_starts are LOCAL offsets within the slot's segment
        s_start = int(slot_boundaries[slot].item())
        s_end = int(slot_boundaries[slot + 1].item())
        
        # Build per-slot row_offsets: counts of entries per (batch,block) within this slot
        slot_s_inner = slot_inner[s_start:s_end].to(torch.int32)
        num_rows = batch * max_sparse_blocks
        counts = torch.bincount(slot_s_inner, minlength=num_rows).to(torch.int32)
        row_offsets = torch.empty((num_rows + 1,), dtype=torch.int32, device=q.device)
        row_offsets[0] = 0
        row_offsets[1:] = torch.cumsum(counts, dim=0)
        
        # Pass sorted_queries[s_start:s_end] so tile_starts are local within the slot slice
        _minimax_m3_sparse_prefill_kv_outer_state_update_kernel[(tile_keys.numel(),)](
            ... sorted_queries=sorted_queries[s_start:], row_offsets=row_offsets, ...
        )
```

The `row_offsets` must be computed per-slot because the kernel uses `row_key = tile_keys[pid]` (in range `[0, max_entries_per_slot)`) to look up row boundaries. The batch builder doesn't precompute these; the wrapper needs to compute them from `slot_inner[s_start:s_end]`.

**Alternative simpler fix:** The batch builder could also return precomputed per-slot `row_offsets` lists to avoid the `bincount` in the wrapper loop. The `bincount` is fast enough (it's on already-sorted data), but if profiling shows it adds up, precompute them.

### Expected result

Builder time should drop from 25.8ms to ~2-3ms per sparse layer (matching the old builder). Total sparse layer time should drop from ~58.8ms to ~35-38ms.

## Bottleneck 2: fp32 state_acc traffic (fix second)

### Problem

`state_acc` is fp32, shape `[total_q, num_q_heads, head_dim]`. At 32k tokens with 64 q-heads and 128-dim heads: 32768×64×128×4 = 1.07 GB. It's read+written once per slot = 16× = ~34 GB total traffic per sparse layer.

The old two-kernel path writes `partial_out` (fp16) once and reads it during merge. Total traffic: ~17 GB per sparse layer. So fused_state has ~2× the state traffic.

### Fix: fp16 state_acc

Change the allocation in the wrapper:

```python
state_acc = torch.zeros((total_q, num_q_heads, head_dim), dtype=torch.float16, device=q.device)
```

And update the kernel to handle fp16 accumulation. The update kernel does:

```python
old_acc = tl.load(state_acc + ...)
...
new_acc = old_acc * alpha[:, None] + block_acc * beta[:, None]
tl.store(state_acc + ..., new_acc.to(state_acc.dtype.element_ty), ...)
```

**Correctness concern:** fp16 accumulation may drift over 16 slots. Solutions:
- Keep state_m and state_l as fp32 (they're small, ~16 MB total).
- Test generation correctness at 16385/32769 after the change.
- If drift causes mismatch, consider fp32 accumulation with fp16 storage (load fp16 → convert to fp32 → compute → store fp16). The kernel already has `to(state_acc.dtype.element_ty)` on store.

### Expected result

State update time should roughly halve from ~30.7ms to ~15ms, because half the memory traffic.

## Combined target

| Component | Current | After builder fix | After both fixes |
|---|---:|---:|---:|
| Cache update | 0.17ms | 0.17ms | 0.17ms |
| Builder | 25.8ms | ~2.5ms | ~2.5ms |
| State update | 30.7ms | ~30.7ms | ~15ms |
| Finalize | 1.1ms | ~1.1ms | ~1.1ms |
| **Total** | **~58.8ms** | **~35ms** | **~19ms** |

At ~19ms per sparse layer, fused_state would be ~15% faster than the old two-kernel path (~24ms) and competitive with hybrid Q-outer (~24ms).

## Validation plan

### After each fix, run:

1. **Unit tests** (baseline: 31 passed):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

2. **Mini generation correctness at 16385** (must exact-match HF):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 --modes hybrid,hybrid_kv_outer --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_fused_state_<descriptor>_16385_20260621.json
```

3. **Warmed mini profile at 32769** (compare tok/s):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_profile_fused_state_<descriptor>_32769_20260621.json
```

## Important: no full model until mini is faster

Do not benchmark the full model at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090` until the mini profile shows fused_state matching or beating the two-kernel path. The full model will amplify any performance issues.

## Mandatory repo instructions

- Log every experiment/test/benchmark in `experiment_result.md`.
- Do not report speed success without correctness.
- Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for all MiniMax-M3 runs.
- Prefer GPU: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4`. Verify logs show `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`.
- Commit completed validated changes incrementally.
- No semicolons in Python code.

## Quick reference: key commands

```bash
# Test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q

# Correctness check at 16385
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 --modes hybrid,hybrid_kv_outer --use-per-device 80 \
  --sparse-kv-outer-fused-state --output runs/<name>.json

# Warmed profile at 32769
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state --output runs/<name>.json
```

## Current baselines (for comparison after fixes)

| Path | tok/s | sparse layer ms |
|---|---|---|
| hybrid | 32,629 | ~24.3 |
| two-kernel kv_outer | 32,686 | ~24.1 |
| direct fused kv_outer | 32,118 | ~24.4 |
| **fused_state kv_outer** | **31,059** | **~58.8** |
