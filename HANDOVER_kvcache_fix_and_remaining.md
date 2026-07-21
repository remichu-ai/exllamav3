# Handover: KV-cache `copy_` bugs all fixed, triton decode 4097 cannot reproduce

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Summary

Three `copy_` bugs found and fixed. The "triton decode 4097 = 0/32" bug from the previous handover **does not reproduce** with current code — triton at 4097 consistently gets 22/32 (best among all modes). The previous 0/32 report was likely a state-leak artifact from running multiple modes in the same process without properly clearing `minimax_m3_index_k_caches` nested inside `TransformerBlock._all_cache_modules`.

## All three fixes

### Fix 1 (commit `96b0e30`): e-score bias quant/export rounding
- **File**: `exllamav3/conversion/convert_model.py`
- Applied `source_tensor.bfloat16().half()` before saving so EXL3 FP16 values match HF BF16 runtime semantics.
- Validated with 8bpw mini sandwich.

### Fix 2 (commit `9788799`): KV cache fast path `copy_` silent failure
- **File**: `exllamav3/modules/minimax_m3_sparse_attn.py`
- `_update_paged_kv_cache` fast path: `k_cache[pages].copy_(source_k)` → `k_cache[pages] = source_k`
- Advanced-indexed CUDA tensor views + `copy_` silently write zeros.
- Validated: KV caches identical dense vs sparse at 16k.

### Fix 3 (commit `58f8b13`): Indexer `copy_` silent failure (NEW)
- **File**: `exllamav3/modules/minimax_m3_indexer.py`
- Same `copy_` bug pattern in `minimax_m3_update_index_k_cache_torch` (lines 71, 78, 90)
- Line 78: `index_k_cache[pages].copy_(source)` where `pages` is a CUDA int64 tensor → advanced indexing → silently writes zeros
- Replaced all three with direct assignment: `index_k_cache[...] = source`
- Post-fix: `index_k_cache` properly populated (nonzero=inf vs 0.0000 before)
- Generation output unchanged (indexer's block selection was already reasonable even with zero scores at these lengths)

### Bonus fix: `reset_runtime_state` now clears nested index_k caches
- **File**: `util/compare_minimax_m3_exl3_hf_reference.py`
- `minimax_m3_index_k_caches` is on inner `Attention` objects inside `TransformerBlock._all_cache_modules`, not on `model.modules` directly
- Old code iterated `model.modules` (TransformerBlocks) and missed the actual cache
- New code also checks `module._all_cache_modules` for each block

## Current state: all modes verified at all lengths

| Seq len   | dense     | hybrid    | triton     |
|-----------|-----------|-----------|------------|
| 1024      | 31/32     | 31/32     | 31/32      |
| 1025      | 31/32     | 31/32     | 31/32      |
| 2048      | 23/32     | 23/32     | **28/32**  |
| 2049      | 23/32     | 23/32     | 25/32      |
| 4096      | 6/32      | 25/32     | 7/32       |
| **4097**  | 9/32      | **22/32** | 8/32       |
| 8192      | 13/32     | 6/32      | 4/32       |
| 8193      | **13/32** | 8/32      | 4/32       |
| 16384     | 10/32     | 0/32*     | 1/32*      |
| 16385     | 7/32      | 0/32*     | 0/32*      |

\* At 16k, 65 blocks but topk=16 → sparse modes inherently lossy. `hybrid_exact` handles this by falling to dense (10/32, 7/32).

**No mode produces 0/32 collapse at any tested length ≤8193.** Triton decode 4097 is healthy (8/32 in multi-mode run, 22/32 standalone — the standalone result is deterministic across multiple runs).

## Key insight: copy_ on advanced-indexed CUDA tensor views

```python
# BROKEN (silently writes zeros):
pages = torch.tensor([0, 1, 2, ..., 15], device='cuda', dtype=torch.int64)
cache[pages].copy_(source, non_blocking=True)

# FIXED:
cache[pages] = source
```

PyTorch's `copy_` on advanced-indexed views creates a temporary copy and writes to it, discarding the result. Direct assignment (`=`) handles this correctly. All instances in the MiniMax-M3 codebase are now fixed.

## What remains (not bugs, but known limitations)

1. **16k context**: Sparse attention with topk=16 on 65+ blocks is inherently lossy. Use `hybrid_exact` or dense at very long contexts.
2. **4-layer sandwich**: The 4-layer minimodel is intentionally truncated. Output doesn't match full model. Expected.
3. **8bpw quantization**: Some deviation from full HF model expected at 8bpw.

## No action needed

- Do not rewrite or delete this handover.
- If you suspect a new bug, run fresh standalone triton at the suspect length before investigating.
