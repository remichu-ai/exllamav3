# MiniMax-M3 KV-Outer Builder Bottleneck: Problem & Proposed Solution

**Date:** 2026-06-19
**Repo:** `exllamav3` (ExLlamaV3)
**Context:** Optimizing sparse attention prefill for MiniMax-M3 model on multi-GPU (RTX 6000 Ada × 6)

---

## 1. Background: Two Sparse Attention Approaches

MiniMax-M3 uses sparse attention with a learned indexer that selects the top-16 KV blocks
(each 128 tokens) per query, instead of attending to all tokens.

### Q-outer (stable, recommended mode: `hybrid`)

The **query is the outer loop**. Each query independently iterates over its 16 selected
KV blocks, computes local attention via online softmax, and writes its output row directly.

```
for each query q:
    for each selected KV block:
        compute attention(q, K_block, V_block)   # 16 independent K/V loads per query
    write out[q]                                  # online softmax → no intermediate buffer
```

- One Triton kernel per layer (GQA: 16 Q-heads share each KV-head's K/V load)
- No builder, no intermediate buffers
- **Cost at 12k context: ~2.96 ms/layer** (single kernel, all 64 Q-heads)

### KV-outer (experimental mode: `hybrid_kv_outer`)

The **KV block is the outer loop**. A builder preprocesses the topk selections into a
"reverse index" that groups queries sharing the same KV block into tiles. Then two kernels
process tiles and merge results.

```
Step 1: Builder (2.53 ms)
    For each KV head:
        Flatten topk → 65K (query, sparse_block, slot) tuples
        torch.argsort(stable) by (batch, sparse_block)
        torch.bincount → row_offsets per bucket
        repeat_interleave × 2 → tile_keys, tile_starts
        → 11 GPU kernel launches per KV head × 4 KV heads

Step 2: Partial kernel (1.56 ms)
    For each tile (group of queries sharing a KV block):
        Load K_tile, V_tile once
        Compute local softmax for all queries in tile
        Write partial_out[tile, query, head]  ← 256 MB buffer
        Write partial_lse[tile, query, head]  ← 4 MB buffer

Step 3: Merge kernel (0.93 ms)
    For each query:
        Read all 16 slots from partial_out/lse
        Weighted average via LSE  →  final out[query]
```

- Motivation: K/V blocks loaded once per tile instead of once per query
- **Cost at 12k context: ~5.22 ms/layer** (1.76× slower than Q-outer)

---

## 2. The Problem: Builder is the Bottleneck

| Component | Time (ms) | % of KV-outer | % of Q-outer |
|-----------|:---------:|:-------------:|:------------:|
| Cache update | 0.08 | 2% | — |
| **Builder** | **2.53** | **48%** | **85%** |
| Partial kernel | 1.56 | 30% | 53% |
| Merge kernel | 0.93 | 18% | 31% |
| **Total** | **5.22** | **100%** | **176%** |

The builder alone (2.53 ms) is 85% of the entire Q-outer's cost. If we could eliminate
it, KV-outer would drop to ~2.7 ms and potentially beat Q-outer.

### Builder step-by-step breakdown (per KV head, 12k context)

Each KV head processes 65,536 entries (4096 queries × 16 topk blocks) into ~64 unique
buckets (one per sparse block within the visible context window).

| Step | PyTorch Op | Time (μs) | % |
|------|-----------|:---------:|:--:|
| 1 | `torch.argsort(sort_keys, stable=True)` – 65K int64 | 93 | 14 |
| 2 | `valid_queries[order].to(int32).contiguous()` – gather | 70 | 11 |
| 3 | `slots[order]` compute – gather + subtract + cast | 57 | 9 |
| 4 | `torch.bincount(sorted_keys, minlength=64)` + cast | 104 | 16 |
| 5 | `torch.cumsum(counts)` → row_offsets | 39 | 6 |
| 6 | `torch.div(counts + BQ - 1, BQ)` → tile_counts | 30 | 5 |
| 7 | `torch.repeat_interleave(row_ids, tile_counts)` – tile_keys | 117 | 18 |
| 8 | `torch.cumsum(tile_counts) - tile_counts` → tile_base | 19 | 3 |
| 9 | `torch.repeat_interleave(tile_base, tile_counts)` | 57 | 9 |
| 10 | `torch.arange - tile_base_ft` → tile_idx | 11 | 2 |
| 11 | `row_offsets[tile_keys] + tile_idx * BLOCK_Q` → tile_starts | 22 | 3 |
| | **Total per KV head** | **640** | **100** |
| | × 4 KV heads | **2,560** μs = **2.56 ms** | |

**Key insight: No single step dominates.** The builder is slow because it launches
**11 separate GPU kernels per KV head** (44 total per layer), each doing ~10-120 μs
of work. Kernel launch overhead and intermediate tensor allocations add up.

The actual GPU work per step is tiny:
- `torch.argsort(65K, stable)` = 93 μs (the stable sort itself is fast)
- `torch.bincount` = 104 μs
- Each `repeat_interleave` = 57-117 μs

---

## 3. Why KV-Outer *Should* Be Faster (in theory)

The KV-outer design has a legitimate advantage: K/V block reuse.

At 12k context, 4096 queries, topk=16, 4 KV heads:
- Each of ~64 unique sparse blocks is selected by ~1024 queries on average
- **Q-outer** loads each block 1024 times → 4096 K/V loads per KV head
- **KV-outer** loads each block once per tile → ~64 K/V loads per KV head
- **16× fewer K/V loads** (saves ~0.13 ms in memory bandwidth)

But this savings is buried under:
- Builder overhead: 2.53 ms (19× larger than the bandwidth savings)
- Partial buffer traffic: ~0.58 ms (256 MB written + 256 MB read for partial_out)

If both overheads were eliminated, KV-outer could theoretically run at ~1 ms/layer
(3× faster than Q-outer).

---

## 4. Proposed Solution: Fused Triton Counting-Sort Builder

### Why counting sort?

At 12k context, there are only **64 unique bucket keys** (`batch × max_sparse_blocks`
= 1 × (4096/128 + 4096/128) = 64). A general stable sort is massive overkill.
A GPU counting sort with block-local histograms is the textbook approach for
few-unique-keys sorting.

### The fused kernel

Replace all 11 PyTorch ops with **one Triton kernel** that does:

```
Input:  topk_head [4096 queries × 16 slots]  →  65,536 (query, sparse_block, slot) tuples

Kernel (single launch, grid = ceil(65536 / BLOCK)):
  1. LOAD: each thread loads one tuple (sparse_block, query_id, slot_id)
  2. HISTOGRAM: per-threadblock shared-memory count of entries per bucket (64 buckets)
  3. REDUCE: atomic-add block histograms → global bucket_counts[64]
  4. PREFIX-SUM: exclusive scan on bucket_counts → bucket_offsets[64]
     (Only 64 elements — a single warp can do this with warp shuffle)
  5. SCATTER: each thread computes its output position from bucket_offsets,
     writes query_id → sorted_queries, slot_id → sorted_slots
     (Use atomic-add on bucket_offsets to assign positions)
  6. TILES: from bucket_counts, compute tile_counts = ceil(count/16),
     then output tile_keys, tile_starts via simple arithmetic
```

Estimated time: **~50-100 μs per KV head** (vs current 640 μs)

- One kernel launch instead of 11
- No intermediate tensor allocations (all in registers/shared memory)
- 65K elements × 64 buckets → ~1024 elements/bucket, minimal atomic contention
- Grid of ~256 threadblocks, each processes ~256 elements

### Expected impact

| | Current | With fused builder |
|---|---|---|
| Builder | 2.53 ms | ~0.2-0.4 ms |
| Partial | 1.56 ms | 1.56 ms (unchanged) |
| Merge | 0.93 ms | 0.93 ms (unchanged) |
| Cache update | 0.08 ms | 0.08 ms |
| **KV-outer total** | **5.2 ms** | **~2.8-3.0 ms** |
| Q-outer (baseline) | **2.96 ms** | **2.96 ms** |

With a fused builder, KV-outer becomes competitive with Q-outer. Further fusing
partial+merge (Phase 2 from the handover) could then push it well below Q-outer.

---

## 5. Additional Constraints & Gotchas

### Stable sort requirement

The handover notes: "Do NOT try unstable argsort — it changes generation output."
The fused counting sort must preserve the relative order of entries within each bucket
to maintain bit-identical output. Since counting sort naturally preserves input order
within buckets (it writes in the order elements are processed), this is satisfied.

### Variable bucket count

At longer contexts, `max_sparse_blocks` grows:
- 12k context: 64 buckets
- 64k context: 512 buckets
- 128k context: 1024 buckets

The counting sort scales to any bucket count as long as shared memory can hold
the per-block histogram. With 1024 buckets × 4 bytes (int32 count), that's 4 KB —
well within the 48 KB shared memory budget.

At very large bucket counts, a two-level histogram (block-local + global) or
a radix-sort approach may be needed.

### Entries per KV head is constant

`entries = q_len × topk_blocks = 4096 × 16 = 65,536` regardless of context length.
Only the bucket count changes with context length.

---

## 6. Alternatives Considered

| Approach | Savings | Effort | Risk |
|----------|:-------:|:------:|:----:|
| **Fused counting sort (proposed)** | ~2.0 ms | Medium | Low |
| Fuse builder into indexer (C++) | ~2.5 ms | High | Medium |
| Fuse partial+merge kernels | ~0.5-1.5 ms | High | Medium |
| CUDA stream parallelism across KV heads | ~0.0 ms | Low | Low |
| Accept Q-outer as winner, abandon KV-outer | ~0 ms | None | None |

CUDA stream parallelism doesn't help because each builder step already saturates
the GPU for its short duration (the ops are too small to overlap meaningfully
with each other, and the GPU is occupied by the surrounding attention compute).

Fusing the builder into the C++ indexer would be the biggest win but requires
modifying complex indexing code.

---

## 7. Questions for the Expert

1. **Counting sort approach**: Is a single-Triton-kernel counting sort the right call
   for 65K elements into 64-1024 buckets? Are there Triton-specific pitfalls
   (shared memory atomics, warp-level prefix sum for 64 elements)?

2. **Alternative sorting**: Could `torch.searchsorted` on pre-computed bucket boundaries
   be faster than a custom kernel? Or a segmented sort?

3. **Bucket count scaling**: At 128k context (1024 buckets), would a two-pass approach
   (histogram then scatter with two kernels) be better than one fused kernel?

4. **End-to-end**: Is there a fundamentally different sparse attention formulation
   that avoids the reverse-index problem entirely while preserving K/V reuse?

5. **Triton persistent kernels**: Could a persistent kernel that processes all tiles
   for one KV head eliminate both the builder AND the partial/merge split?

---

## 8. Key Files

```
exllamav3/modules/minimax_m3_sparse_attn.py
  _minimax_m3_build_kv_outer_tiles()        — builder (line 952)
  _minimax_m3_sparse_prefill_kv_outer_partial_kernel  — partial (line 583)
  _minimax_m3_sparse_prefill_kv_outer_merge_kernel    — merge (line 681)
  minimax_m3_sparse_attention_prefill_kv_outer_triton — top-level (line 1018)
  minimax_m3_sparse_attention_prefill_triton          — Q-outer GQA (line 798)

bench_builder_steps.py                       — per-step profiling script
experiment_result.md                         — experiment log
MINIMAX_M3_KV_OUTER_PHASE2_HANDOVER.md       — original handover document
```
