# MiniMax-M3 Q-Tile Local KV Reuse — Implementation Handover

**Date:** 2026-06-19
**Repo:** `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
**Head commit:** `1c24aa8 Add Q-tile local KV reuse analysis`

---

## Context: What came before

### The KV-outer experiment

We explored `hybrid_kv_outer` — a sparse attention mode that groups queries sharing
the same KV block into tiles (reverse-index), loads each block once, computes partial
softmax per tile, then merges across tiles via LSE weighting.

**Why it lost:** Three overheads killed it:

| Component | Cost (12k, per layer) | % |
|-----------|---:|:--:|
| Builder (reverse-index construction) | 2.1 ms | 40% |
| Partial kernel (writes 256 MB partial_out) | 1.6 ms | 31% |
| Merge kernel (reads 256 MB, LSE-weighted combine) | 0.9 ms | 17% |
| Cache update | 0.1 ms | 2% |
| **KV-outer total** | **5.2 ms** | |
| **Q-outer GQA (baseline)** | **2.96 ms** | |

### Builder optimization attempts (all failed)

1. **Stable bucket-scan** (expert recommendation): 1.8× slower than original.
   Each of 64 bucket programs re-reads all 65K entries — 4.2M redundant reads.

2. **CUDA stream parallel across KV heads**: No speedup. Each builder op is ~10-100μs,
   GPU serializes them.

3. **Original builder is already near-optimal**: 11 PyTorch ops at 0.53ms/KV-head,
   perfectly linear scaling. The argsort (0.09ms) and bincount (0.10ms) are the
   fastest CUDA primitives available.

**Conclusion from expert review:** "Builder micro-optimization is not the main path.
KV-outer only wins meaningfully if partial+merge stops materializing partial_out."

### Oracle bound

Even with a magically free builder, KV-outer = partial(1.6) + merge(0.9) + cache(0.1)
= 2.57 ms vs Q-outer 2.96 ms. Only 13% improvement. Not decisive.

---

## The Q-Tile Approach

### Core idea

Instead of **global** reverse-indexing (KV-outer) or **per-query** processing (Q-outer),
process queries in **small groups** (BLOCK_Q queries per tile) and deduplicate K/V
loads **locally within each tile**.

```
for each tile of BLOCK_Q queries:           # 4096/BLOCK_Q tiles
    init online softmax state per query
    for slot in 0..15:                       # topk slots
        find the set of unique sparse blocks
          selected by any query in this tile for this slot
        for each unique block:
            load K[block], V[block] ONCE
            for each query in tile that needs this block:
                compute local attention  # masked by need
                update online softmax state
    write final out[tile]                     # direct write, no intermediate buffer
```

### Why it works

```
               Builder?   partial_out?   merge?   K/V sharing?   Complexity
Q-outer         No          No            No       0%             Simple
Q-tile          No          No            No       ~94%           Medium
KV-outer        Yes (2.1ms) Yes (256MB)   Yes      ~97%           High
```

Q-tile captures most of KV-outer's K/V sharing benefit with none of its overhead.
It's a middle ground: local reuse without global regrouping.

### K/V reuse analysis

With synthetic locality (queries within 32 positions share similar sparse blocks):

| BLOCK_Q | Avg unique blocks/query | K/V load reduction |
|:-------:|:-----------------------:|:------------------:|
| 1 (Q-outer) | 1.000 | 0% |
| 4 | 0.250 | **75%** |
| 8 | 0.125 | **87%** |
| 16 | 0.063 | **94%** |
| 32 | 0.031 | 97% |
| 64 | 0.029 | 97% |
| 128 | 0.028 | 97% |
| 256 | 0.028 | 97% |

At BLOCK_Q=16, **100% of (tile, slot) pairs have exactly 1 unique block** (with this
locality pattern). Real indexer output may have less locality; the tile size should be
tunable.

**Recommendation:** Start with BLOCK_Q=8 or 16. Diminishing returns beyond 16.

### Expected performance

```
Q-outer GQA:       ~2.96 ms/layer  (per-query, 16 K/V loads each)
Q-tile (BQ=8):     ~1.5-2.5 ms/layer  (tentative estimate)
Q-tile (BQ=16):    ~1.0-2.0 ms/layer  (tentative estimate)
```

The actual speed depends on:
- Real indexer locality (how much do nearby queries share blocks?)
- Triton implementation efficiency (shared memory usage, masked dot products)
- K/V block size (128 tokens × 128 dims fits well in shared memory)

---

## Implementation Plan

### Kernel design

```
@triton.jit
def _minimax_m3_sparse_prefill_qtile_kernel(
    q, k_cache, v_cache, block_table, cache_seqlens,
    topk, out,
    q_len, total_q, n_q_heads, n_kv_heads,
    num_pages_per_seq, page_size, head_dim,
    topk_blocks, sparse_block_size, sm_scale,
    BLOCK_Q,    # queries per tile
    BLOCK_H,    # Q-heads per group (= group_size, usually 16)
    BLOCK_D,    # head_dim tiling dim (32 or 64)
)
```

**Grid:** `(n_kv_heads, batch * n_tiles)` where `n_tiles = q_len / BLOCK_Q`

**Per-program flow:**

```
1. Load Q tile [BLOCK_Q, BLOCK_H, BLOCK_D] into registers or shared memory
   - If too large for shared memory, tile over head_dim in chunks of BLOCK_D
   - Q is [batch, q_len, n_q_heads, head_dim], layout is contiguous

2. Initialize online softmax state per query:
   m[BLOCK_Q, BLOCK_H] = -inf
   lse[BLOCK_Q, BLOCK_H] = -inf (log2 scale)
   acc[BLOCK_Q, BLOCK_H, BLOCK_D] = 0

3. For slot in 0..topk_blocks-1:
   a. Load topk[pid_kh, tile_start:tile_end, slot] → blocks[BLOCK_Q]
   b. Find unique blocks among blocks[]:
      - With BLOCK_Q ≤ 16, can use simple pairwise comparison in registers
      - Or use a small shared-memory bitmap if blocks are in [0, max_sparse_blocks)
      - Output: unique_blocks[BLOCK_Q], and a query→unique_idx mapping
   
   c. For each unique block b:
      - Which queries need it? → need_mask[BLOCK_Q] (from query→unique_idx mapping)
      - Load K[b], V[b] from paged cache
        (Use same page-table logic as existing partial kernel, lines 643-670)
      
      - Compute scores: Q_tile @ K_b^T → [BLOCK_Q, BLOCK_H, SPARSE_BLOCK_SIZE]
        Only compute for queries where need_mask[q] is true
      
      - Apply causal mask:
        visible_len = prefix_len + tile_start + q_idx + 1
        token_pos = block_start..block_end
      
      - Online softmax update (log2 scale, matching existing kernels):
        m_new = max(m[q], max(scores, dim=1))
        alpha = exp2(m[q] - m_new[q])
        e_s = exp2(scores - m_new[q])
        lse_new = alpha * exp2(lse[q] - m[q]) + sum(e_s, dim=1)
        acc[q] = alpha * acc[q] + dot(e_s, V_b)
        m[q] = m_new
        lse[q] = log2(lse_new) + m_new[q]

4. Finalize: normalize acc and write to out
   norm = where(lse > -inf, exp2(m - lse), 0)
   out[tile_start:tile_end, first_q_head:first_q_head+BLOCK_H, :] = acc * norm
```

### Key design decisions

**1. Block deduplication within the tile**

For BLOCK_Q ≤ 16, the simplest approach is to sort or compare within registers:

```
Option A: Build a "need matrix" — for each unique block, which queries need it.
  - Load blocks[BLOCK_Q] from topk
  - Compare pairwise to find unique set → unique_blocks[], unique_count
  - For each query, find its position in unique_blocks → query_to_unique[BLOCK_Q]
  - Then mask computation: for unique block u, queries where query_to_unique == u

Option B: Use shared memory as a "seen" bitmap.
  - Shared: seen[BLOCK_Q] initialized to 0
  - For each query i, if blocks[i] not seen yet, mark it and add to unique list
  - This is O(BLOCK_Q^2) but BLOCK_Q is small
```

Option A is simpler and works with BLOCK_Q ≤ 16.

**2. Q tensor layout and loading**

The existing Q-outer GQA kernel loads one query at a time per program. The Q-tile
kernel loads BLOCK_Q queries. Q layout: `[batch, q_len, n_q_heads, head_dim]`.

For one KV head, the relevant Q-heads are `kv_head * group_size : (kv_head+1) * group_size`.
Load BLOCK_Q × BLOCK_H × head_dim data. For BLOCK_Q=16, BLOCK_H=16, head_dim=128:
16×16×128 = 32,768 floats = 128 KB — too large for shared memory (48 KB limit).

**Solution:** Tile over head_dim. Process head_dim in chunks of BLOCK_D (32 or 64).
With BLOCK_D=32: 16×16×32×4 = 32 KB — fits in shared memory with room for K tile.

**3. Shared memory budget (48 KB on most GPUs)**

With BLOCK_Q=16, BLOCK_H=16, BLOCK_D=32:
- Q tile: 16×16×32×4 = 32 KB
- K tile: SPARSE_BLOCK_SIZE=128, BLOCK_D=32 → 128×32×2 = 8 KB (fp16)
- V tile: 128×32×2 = 8 KB
- Topk: 16×4 = 64 bytes
- Unique block tracking: ~16×4 = 64 bytes
- Total: ~48 KB — tight but feasible

With BLOCK_Q=8: half the Q tile → 16 KB. Much more comfortable.

**Recommendation:** Start with BLOCK_Q=8 for implementation simplicity, optimize to
BLOCK_Q=16 if shared memory permits.

**4. Paged cache addressing**

Use the same page-table lookup as the existing partial kernel (lines 643-670).
The block-to-page mapping for block_start:
```
page = block_start // page_size
page_off = block_start % page_size
phys_page = block_table[batch, page]
```

K/V loads for `phys_page × page_size + page_off` through `block_end - block_start` tokens.

The K tile may span page boundaries if sparse_block_size > remaining page tokens.
For sparse_block_size=128 and page_size=256, a block always fits within one page.

**5. Causal masking**

Each query q at position `tile_start + q_idx` in the batch sees tokens up to
`prefix_len + tile_start + q_idx + 1`. Tokens in the sparse block at positions
`block_start..block_start+sparse_block_size` are visible if they're within this range.

**6. Online softmax (log2 scale)**

Use log2/exponential2 like the existing kernels (not natural log/exp).
This matches `1.4426950408889634` scaling factor used in the partial kernel.
The existing Q-outer GQA kernel uses natural log/exp (different convention).
For consistency with KV-outer, use log2 scale.

Actually, check `_minimax_m3_sparse_prefill_gqa_kernel` to see which convention it uses
and match that, since Q-tile replaces Q-outer.

**7. BLOCK_Q=1 fallback**

When BLOCK_Q=1, the kernel degenerates to per-query processing (no dedup needed).
This should produce identical output to the existing Q-outer GQA kernel.

### Implementation steps

```
1. Write the Triton kernel (new file or add to minimax_m3_sparse_attn.py)
   - Start with BLOCK_Q=4, BLOCK_H=16, BLOCK_D=32
   - Implement per-slot unique block detection (pairwise comparison)
   - Implement per-unique-block masked attention + online softmax
   - Implement final output write

2. Write a correctness test against Q-outer GQA
   - Use synthetic data with known block selection patterns
   - Verify bit-identical output for BLOCK_Q=1 vs Q-outer
   - Verify correct output for BLOCK_Q > 1 (should match Q-outer up to fp precision)

3. Add runtime parameter plumbing
   - New mode: "qtile" or "hybrid_qtile"
   - New param: "minimax_m3_sparse_qtile_block_q" (default 8)
   - Dispatch in attn.py next to hybrid and hybrid_kv_outer

4. Benchmark at 12k
   - Compare qtile vs hybrid (Q-outer) vs hybrid_kv_outer
   - Measure prefill throughput and per-layer profiling
   - Test at multiple BLOCK_Q values: 4, 8, 16

5. Correctness validation
   - Run greedy generation at 8k, 12k, 64k
   - Compare tokens vs hybrid (must match)
   - Run existing unit tests

6. If successful, make qtile the new default and deprecate hybrid_kv_outer
```

---

## Key Files

```
exllamav3/modules/minimax_m3_sparse_attn.py
  _minimax_m3_sparse_prefill_gqa_kernel          — Q-outer GQA (line ~870)
  _minimax_m3_sparse_prefill_kv_outer_partial_kernel  — KV-outer partial (line 583)
  minimax_m3_sparse_attention_prefill_triton     — Q-outer dispatch (line 798)
  minimax_m3_sparse_attention_prefill_kv_outer_triton — KV-outer dispatch (line 1018)

exllamav3/modules/attn.py
  Line ~1040: KV-outer dispatch
  Line ~1050: Q-outer dispatch
  Add Q-tile dispatch here

proto_qtile_kv_reuse.py         — K/V reuse ratio analysis (committed)
bench_builder_steps.py          — Builder step-by-step profiling
bench_builder_batched.py        — Stream parallel / batched builder tests
KV_OUTER_BUILDER_BOTTLENECK.md  — Builder bottleneck analysis document
experiment_result.md            — Experiment log

tests/test_minimax_m3_sparse_attn.py     — Existing sparse attention tests
tests/test_minimax_m3_runtime_toggles.py — Mode dispatch tests
```

---

## Useful Commands

### Run existing tests (must pass before and after)

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Expected: `27 passed`.

### Speed benchmark (hybrid baseline at 12k)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 \
  --min-prompt-tokens-list 12000 \
  --decode-tokens 64 \
  --warmups 1 --repeats 1 \
  --modes hybrid \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096
```

### Profile a specific layer (reuse existing profiling)

```python
params["minimax_m3_sparse_kv_outer_profile"] = 3  # profiles layer 3
```

This param is already wired for both Q-outer and KV-outer profiling.
Add `qtile` profiling in the new dispatch code.

### K/V reuse ratio analysis

```bash
PYTHONPATH=. conda run -n exl_minimax python proto_qtile_kv_reuse.py
```

---

## Gotchas & Constraints

### Things that MUST be preserved

1. **Stable output**: Q-tile must produce identical tokens to Q-outer GQA.
   If not bit-identical, at minimum greedy generation must match.
   The online softmax with log2 scale and the slot iteration order must match.

2. **Causal masking**: Each query sees only tokens before its position.
   The mask logic must use `prefix_len + tile_start + local_q_idx + 1` as limit.

3. **BLOCK_Q must divide sparse_block_size alignment**: Like KV-outer,
   tail chunks with `seqlen % sparse_block_size != 0` should fall back to Q-outer.

4. **GQA group_size=16**: Each KV head serves 16 Q-heads. The kernel processes
   all 16 Q-heads for BLOCK_Q queries in one program.

5. **Paged cache**: K/V are stored in paged format `[batch, num_pages, n_kv_heads,
   page_size, head_dim]`. Use block_table for logical→physical page mapping.
   With sparse_block_size=128 and page_size=256, each block fits in one page.

### Things NOT to do

- Do NOT build a global reverse-index (that's KV-outer, which we know loses)
- Do NOT use atomic scatter for output accumulation (unstable order)
- Do NOT materialize partial_out or partial_lse buffers
- Do NOT use shared memory atomics for block dedup (use register comparisons)
- Do NOT change the online softmax log2 convention (must match existing kernels)

### Open questions

1. **Real indexer locality**: The synthetic analysis assumed queries within 32 positions
   share blocks. Real MiniMax-M3 indexer output may have different locality patterns.
   Profile the actual unique-block-per-slot distribution with real topk data.

2. **Masked dot product efficiency**: Computing `Q @ K^T` for all queries but masking
   out the ones that don't need this block wastes compute. For BLOCK_Q=8 with 1 unique
   block/slot, this is fine. If real data has 4-5 unique blocks per tile, the wasted
   computation may offset K/V load savings.

3. **BLOCK_Q vs shared memory budget**: BLOCK_Q=16 with 48KB shared memory is tight.
   Might need BLOCK_Q=8 on some GPUs.

4. **Interaction with prefill chunking**: Does Q-tile work correctly across chunk
   boundaries? The per-tile grouping should be within a single chunk.

---

## Reference: Existing Kernel Signatures

### Q-outer GQA kernel (what we're replacing)

```python
@triton.jit
def _minimax_m3_sparse_prefill_gqa_kernel(
    q, k_cache, v_cache, block_table, cache_seqlens,
    topk, out,
    query_len, total_q, n_q_heads, n_kv_heads,
    num_pages_per_seq, page_size, head_dim,
    topk_blocks, sparse_block_size, sm_scale,
    BLOCK_H, BLOCK_D, BLOCK_N,
)
# Grid: (query_len, n_kv_heads, batch)
# One program per (query, kv_head, batch)
```

### KV-outer partial kernel (for K/V loading reference)

```python
@triton.jit
def _minimax_m3_sparse_prefill_kv_outer_partial_kernel(
    q, k_cache, v_cache, block_table, cache_seqlens,
    tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots,
    partial_out, partial_lse,
    q_len, total_q, kv_head, group_size, n_q_heads, n_kv_heads,
    num_pages_per_seq, max_sparse_blocks, page_size, head_dim,
    topk_blocks, sparse_block_size, scale,
    BLOCK_Q, BLOCK_H, BLOCK_D, BLOCK_N,
)
# Grid: (num_tiles,)
# K/V loading with paged cache at lines 643-670
```
