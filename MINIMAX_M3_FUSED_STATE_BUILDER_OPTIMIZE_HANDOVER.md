# MiniMax-M3 Fused-State Builder Optimization Handover

Date: 2026-06-21

Continues from:

```text
7dbdb2e Update experiment_result.md with fused-state optimization results
b61d639 Optimize fused-state KV-outer: batch builder + fp16 state_acc
```

## TL;DR

The fused-state KV-outer path is **correct** (exact HF match at 16385). Current status:

| Metric | Original | After batch builder + fp16 | Target |
|---:|---:|---:|---:|
| Build time | 25.8ms | 15.4ms | ~3ms |
| State update | 30.7ms | 18.7ms | ~15ms |
| Total sparse layer | 58.8ms | 36.9ms | ~25ms |
| Prefill tok/s | 31,059 | 32,020 | ~33k+ |

The builder (15.4ms) is still the bottleneck vs the old two-kernel builder (2.4ms). Two approaches below.

## Required first reads

```text
experiment_result.md
exllamav3/modules/minimax_m3_sparse_attn.py
```

## Code map

| Function | Lines | Role |
|---|---|---|
| `_minimax_m3_build_kv_outer_tiles` | 1381–1444 | Old two-kernel builder (1 bincount for ALL slots, 2.4ms) |
| `_minimax_m3_build_kv_outer_slot_serial_tiles` | 1586–1665 | Current batch builder (per-slot bincount × 16, 15.4ms) |
| Wrapper | 1948–2032 | Iterates kv_heads → calls builder → iterates slots → launches kernel |
| `_minimax_m3_sparse_prefill_kv_outer_state_update_kernel` | ~1716 | Triton kernel for online-softmax state update |

## Why the builder is 6× slower

```
Old two-kernel:  argsort → bincount → cumsum → repeat_interleave         ≈ 4 GPU launches
Current:         argsort → searchsorted → (bincount + cumsum + repeat_interleave) × 16  ≈ 52 launches
```

16 small `repeat_interleave` calls are much slower than one large one.

## Approach A (lower-hanging, modest gain)

Change tile_starts from GLOBAL to LOCAL. Currently:
- Builder returns GLOBAL `tile_starts` (offsets into full `sorted_queries`)
- Wrapper subtracts `s_start` to make them local

Change the builder to compute `tile_starts` directly from per-slot `row_offsets` (making them LOCAL), and remove the `- s_start` in the wrapper. Expected: ~1-2ms savings.

In the builder (around line 1658), change:
```python
# OLD: tile_starts via inner_offsets (GLOBAL)
tile_starts = (inner_offsets[row_offsets[tile_keys.to(torch.long)] + tile_idx * block_q]).contiguous()

# NEW: direct from row_offsets (LOCAL)
tile_starts = (row_offsets[tile_keys.to(torch.long)] + tile_idx * block_q).contiguous()
```

In the wrapper (line 1978), change:
```python
# OLD:
tile_starts_local = (tile_starts - s_start).to(torch.int64)

# NEW:
tile_starts_local = tile_starts.to(torch.int64)
```

Also move `slot_inner.to(torch.int32)` outside the per-slot loop (do it once before the loop).

## Approach B (bigger gain, more complex): kernel-level slot filtering

The fundamental problem: the kernel processes one slot at a time and needs per-slot tile structures. This forces per-slot `repeat_interleave`.

**Idea**: Change the kernel to accept GLOBAL tile structures (one per kv_head, covering all slots) plus a `slot_id` parameter. The kernel internally filters tiles/entries to only the current slot.

Required changes:
1. Builder: use the old `_minimax_m3_build_kv_outer_tiles` with `deduplicate_blocks=False`. Returns global `tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots`. Build time: ~2.5ms.
2. Kernel: add `slot_id` parameter. For each tile, check if any entries belong to `slot_id` by comparing `sorted_slots` positions. Only process matching entries.
3. Kernel needs access to `sorted_slots` or the slot-partitioned row_offsets to know which entries belong to the current slot.

The tricky part: the global `row_offsets` spans all slots. For a tile with key `(batch, block)`, entries from multiple slots may be interleaved. But since sorting is by `(batch, block)` not `(slot, batch, block)`, entries for different slots within the same `(batch, block)` group ARE adjacent. The kernel would need:
- `per_slot_start[tile_key]` = first entry index in this tile for the current slot
- `per_slot_count[tile_key]` = number of entries in this tile for the current slot

These can be precomputed as arrays passed to the kernel.

**If you want the biggest speedup with moderate work, go with Approach B.**

## Validation plan

Both approaches:

```bash
# Unit tests
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q

# Correctness at 16385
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

## Pitfalls

- int32 for bincount (int64 is 75× slower)
- Don't delete old builder functions
- No semicolons
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` always
- Commit after validation
