# MiniMax-M3 KV-Outer Phase 2 Handover: Fused Partial + Merge Kernel

Date: 2026-06-19
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
Head commit: `4e655b5 MiniMax KV-outer builder: use int32 for bincount (micro-optimization)`
Parent fix: `b19f8a6 Fix MiniMax KV-outer hybrid dispatch semantics`

## Goal

Fuse the KV-outer `_minimax_m3_sparse_prefill_kv_outer_partial_kernel` and
`_minimax_m3_sparse_prefill_kv_outer_merge_kernel` into a single kernel that
computes the full sparse softmax attention for one (or a group of) queries
directly, using the same reverse-index tile layout the builder already
produces.  Avoid writing/reading the large `partial_out` + `partial_lse`
intermediate buffers entirely.

## Important rules

Read `AGENTS.md` first.
- After every experiment, update `experiment_result.md`.
- Include exact settings, commands, speed, correctness, and conclusion.
- Commit completed code/test/docs changes.
- Do not call a speed result successful unless correctness is noted.

## Current status

### Stable best option

`hybrid` is the stable recommendation.
At 8k (cache 8448, chunk 4096): ~1636 tok/s prefill, ~54 tok/s decode.

### Experimental KV-outer status

`hybrid_kv_outer` correctness:

- Patched in `b19f8a6` to match stable `hybrid` duplicate-block semantics
  (`deduplicate_blocks=False` in runtime path).
- Only used for sparse-block-aligned prefill chunks
  (`seqlen % sparse_block_size == 0`); tail chunks fall back to Q-outer.
- 27 unit tests pass.
- Real greedy output matched `hybrid` tokens at 64k (same harness, same
  bad text in both modes — harness issue, not KV-outer-specific).

`hybrid_kv_outer` speed:

- At 8k: ~1575 tok/s prefill, ~54 tok/s decode
  (~4% slower than `hybrid` at 8k; gap wider at 64k).
- Profiling shows per-layer (layer 3, 8k, post-compile):

```
cache_update_ms  0.07
build_ms         2.51   (argsort + tile construction, 4 KV heads)
partial_ms       1.56   (partial softmax per selected block)
merge_ms         0.93   (combine partials via LSE weighting)
total_ms         5.18
```

The partial + merge pair accounts for ~2.5 ms/layer.  Fusing them should
eliminate the partial buffer overhead and reduce total KV-outer per-layer
time, closing some of the gap vs Q-outer GQA (which writes output directly
in one kernel).

## What Phase 2 should do

### Current flow (two kernels)

For each KV head:
1. **Builder:** sorts top-k entries into `(sorted_queries, sorted_slots, tile_keys, tile_starts, row_offsets)`.
2. **Partial kernel:** for each KV-block tile (a group of up to `block_q` queries that selected the same KV block), computes local softmax attention over just that KV block.  Writes:
   - `partial_out[t, q, h, d]` — local attention output for query `q`, Q-head `h`, slot `t`
   - `partial_lse[t, q, h]` — log-sum-exp for that partial
3. **Merge kernel:** per query, loads all `partial_lse` for that query's selected slots, computes LSE-weighted combination of `partial_out` across slots, writes final `out`.

Buffer sizes (per KV head, aligned chunk 4096, head_dim=128, group_size=16, topk_blocks=16):
- `partial_out`:  [16, 4096, 16, 128] × fp16  ≈ 256 MB (!!)
- `partial_lse`:  [16, 4096, 16]       × fp32  ≈ 4 MB

That 256 MB is the biggest single allocation in KV-outer and is read/written
twice (write in partial, read in merge).

### Fused approach

A single Triton kernel per query (or per small query group) that:

```
for each selected slot t for this query:
    for each sparse block assigned to slot t for this query:
        compute local softmax scores against K_tile, V_tile
        update running (acc, m, l) — standard online softmax
write final acc to output
```

The kernel needs:
- `q`, `k_cache`, `v_cache`, `block_table`, `cache_seqlens` (same as partial kernel)
- The tile reverse-index: `tile_keys`, `tile_starts`, `row_offsets`, `sorted_queries`, `sorted_slots`
- `block_q`, `group_size`, all the same constexprs

### Why this helps

1. **Eliminates `partial_out` allocation** (~256 MB per KV head, freed immediately — currently the biggest single intermediate tensor).
2. **Reduces memory bandwidth**: partial kernel writes 256 MB, merge reads 256 MB.  Fused kernel writes only final output (~64 MB for this head).
3. **One fewer kernel launch per KV head** → 4 fewer launches per layer.
4. **No Python-side tensor allocation between the two steps** — only the builder's small index tensors remain.

### Key design decisions

**Option A: per-query kernel (simpler, closer to Q-outer)**

Launch one Triton program per query (total_q programs).  Each program iterates over that query's selected blocks (walking tile structure), computes online softmax, writes output row directly.

- Pros: simplest to implement and verify; already know the math is identical to Q-outer per-row.
- Cons: many small programs (4096 per chunk) — but Q-outer already does this and is fast.

**Option B: per-tile kernel (closer to current partial kernel)**

Launch one program per tile, but instead of writing partial buffers, each tile program updates the output in-place using atomics or a two-pass approach.

- Pros: fewer programs (65536 tiles vs 4096 queries)
- Cons: needs atomics or careful synchronization for output writes; complex.

**Recommendation: start with Option A** — it's a proven pattern (Q-outer uses exactly this per-query approach with GQA), the only change is the outer loop now walks the reverse-index tiles instead of iterating topk slots directly.

### Pseudocode for Option A

```python
@triton.jit
def _kv_outer_fused_kernel(
    q, k_cache, v_cache, block_table, cache_seqlens,
    tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots,
    out,
    q_len, total_q, kv_head, group_size, n_q_heads, n_kv_heads,
    num_pages_per_seq, max_sparse_blocks, page_size,
    head_dim, topk_blocks, sparse_block_size, scale,
    BLOCK_Q, BLOCK_H, BLOCK_D, BLOCK_N,
):
    pid = tl.program_id(0)  # query index within this KV head's batch
    # pid maps to a query within the current device's batch shard
    batch = pid // q_len
    query_offset = pid - batch * q_len

    # Load Q rows for this query (all Q-heads in this KV-head group)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    h_mask = offs_h < group_size
    d_mask = offs_d < head_dim
    first_q_head = kv_head * group_size
    q_ptrs = q + ((batch * q_len + query_offset) * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)

    prefix_len = tl.load(cache_seqlens + batch).to(tl.int64)
    visible_len = prefix_len + query_offset + 1

    # Running online softmax state for each Q-head
    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    lse = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    global_q = batch * q_len + query_offset

    # Walk the tile structure to find this query's selected blocks
    # For each (sparse_block, slot) that this query selected:
    #   compute local scores, update online softmax

    # ... (iterate over tiles, filter to entries matching this query)

    # Finalize
    acc = acc * tl.exp2(m - lse)[:, None]
    out_ptrs = out + ((batch * q_len + query_offset) * n_q_heads + first_q_head + offs_h[:, None]) * head_dim + offs_d[None, :]
    tl.store(out_ptrs, acc.to(out.dtype.element_ty), mask=h_mask[:, None] & d_mask[None, :])
```

### How to walk the tile structure for a single query

The current partial kernel processes tiles FROM the KV-block side:

```
for each tile (a group of queries that selected block X):
    compute local softmax for those queries vs block X's K/V
```

The fused kernel needs the opposite view: FROM the query side:

```
for a given query global_q:
    which tiles include global_q?
    extract the (sparse_block, slot) for each such tile
```

The tile structure is:

```
tile_keys[t]     = batch * max_sparse_blocks + sparse_block
tile_starts[t]   = start index in sorted_queries/sorted_slots
row_offsets[row] = offset where row's entries begin
sorted_queries[i] = global query index
sorted_slots[i]   = topk slot index
```

To find query `global_q`'s entries:

1. Compute `query_key = global_q` (same as query_global in partial kernel)
2. Search `sorted_queries` for entries matching `global_q`
   - Since `sorted_queries` is sorted by (batch, sparse_block), not by query, a linear scan is needed per query.
   - This is the reverse-index problem: the builder is KV→Q, but the fused kernel needs Q→KV.

**This is the core challenge.** Options:

**A) Build a Q→KV lookup** — add a second indexing pass in the builder:
   - `query_offsets[total_q + 1]` where `query_offsets[q]..query_offsets[q+1]` gives entries for query q
   - `query_entries[...]` gives (sparse_block, slot) for each entry
   - This is extra builder work but enables O(1) per-query lookup in the fused kernel.

**B) Keep the current tile list but iterate with early exit** — since tiles are sorted by block, for each query we need to scan all tiles and check if the query appears in the tile's entry range.  This is O(tiles × queries) which is too slow.

**C) Launch one threadblock per query, each scanning sorted_queries** — with 4096 queries and 65536 entries, each query scans ~16 entries on average.  4096 threads × 16 entries is manageable with shared memory or direct global reads.

**Recommendation: Option C is simplest for Phase 2.**  The average fan-in per query is `total_entries / total_q = 65536 / 4096 = 16` (exactly `topk_blocks`).  So each query just needs to find its ~16 entries in `sorted_queries`.

Since entries are grouped by (batch, sparse_block), not by query, a query's 16 entries are scattered across the sorted array.  But the query can load its top-k from the original topk tensor directly, which already gives (sparse_block, slot) per query.  Wait — **that's the key insight!**

The fused kernel doesn't need to walk the reverse-index at all!  It can use the **original topk tensor** directly, just like Q-outer does.  For each query, iterate topk[0..topk_blocks-1], load the sparse_block, compute attention vs that block's K/V, do online softmax.  This is exactly what `_minimax_m3_sparse_prefill_gqa_kernel` already does!

The difference from Q-outer would be:
- KV-outer batches queries into tiles that share the same KV block, reducing K/V reloads.
- Q-outer processes each query independently, reloading K/V for each query.

For a fused "per-query" kernel, the K/V reload pattern is the same as Q-outer — each query independently loads the K/V blocks it needs.  This means the fused per-query kernel would be **functionally identical to Q-outer GQA** in its memory access pattern!

**This means Option A (per-query, using original topk) IS just Q-outer.**  The whole point of KV-outer was to share K/V loads across queries that selected the same block.  A per-query kernel loses that advantage entirely.

### Revised plan: Query group fusion

Instead of per-query, fuse at the **query group** level within each tile.  Process one tile at a time, but instead of writing partial buffers per block, accumulate directly into a per-query running softmax state held in registers (or shared memory for larger groups).

This requires the kernel to:
1. Load a tile (block_q queries, one KV block)
2. Compute local softmax attention for those queries vs that block
3. But instead of writing partial_out/lse, accumulate into a persistent accumulator for each query

The accumulator needs to persist across tiles.  If a query appears in multiple tiles (multiple selected blocks), its accumulator must survive between tile dispatches.

**This is the fundamental tension**: KV-outer's advantage comes from the tile structure (grouped by KV block), but merging partials per query requires either:
- Large intermediate buffers (current approach)
- Persistent accumulators that span multiple kernel launches (hard in Triton without persistent kernels)
- A single persistent kernel that processes all tiles for a query group

### Most practical Phase 2: Tile-local fusion with block_d-parallel merge

Current merge kernel divides output by `block_d` (head_dim chunks).  We can:

1. **Keep the partial kernel as-is** (one launch per tile, writes partials).
2. **Replace the merge kernel** with a kernel that fuses the merge into the partial output write.  But the partial and merge kernels are launched separately...

Actually, the simplest Phase 2 win might be:

**Keep partial kernel, but eliminate `partial_out` allocation by in-place accumulation into `partial_lse` + a smaller buffer.**

No wait, the math doesn't work that way.  The merge needs both LSE (scalar per query-head) AND partial output (vector per query-head-dim).

### Actual practical Phase 2 plan (revised):

**Merge the two kernels into a single launch per KV head, using shared memory for the accumulator.**

Current approach: N tiles → N partial kernel launches, then 1 merge kernel launch.
Fused approach: partition queries into groups that fit in shared memory, launch one kernel that processes all tiles for that query group.

For group_size=16 (Q-heads per KV-head), head_dim=128, fp32 accumulator:
- Per query accumulator: 16 heads × 128 dims × 4 bytes = 8 KB
- Per query LSE: 16 × 4 bytes = 64 bytes

With 48 KB shared memory (typical):
- Can hold 48KB / 8KB ≈ 6 queries' accumulators
- So process queries in groups of 6

For 4096 queries: 4096/6 ≈ 683 groups.  Each group kernel:
1. Initialize accumulators in shared memory
2. For each tile, check if any of the group's queries are in that tile
3. If yes, compute local softmax for those queries, update shared-memory accumulators
4. After all tiles, write final output

The challenge is step 2: finding which tiles contain which queries efficiently.

**Alternative simpler approach: split the problem differently.**

Instead of KV-block tiles, build **query tiles** in the builder:
- Group queries that share many KV blocks
- This is essentially graph partitioning and is way more complex

### Simplest Phase 2 that actually works:

**Fuse partial + merge by processing all tiles inline for a batch of queries, keeping accumulators in registers (not shared memory).**

Launch one program per query (like Q-outer GQA).  But instead of iterating topk directly, iterate the tile list and filter to tiles containing this query.  This maintains K/V reuse within a warp (since the tile structure groups queries by KV block), while avoiding intermediate buffers.

This is actually feasible if each warp processes one tile and accumulates into warp-local registers.  But Triton's programming model makes this tricky.

### Honest assessment for the next agent

Phase 2 (fused partial+merge) is genuinely hard in Triton because:
1. The tile structure is a reverse-index (KV→Q), but the merge needs Q→KV.
2. Triton doesn't have persistent threadblocks that easily span multiple tile dispatches.
3. Simply copying Q-outer's per-query approach loses KV-outer's theoretical advantage.

**The most productive next steps are probably:**

1. **Profile Q-outer GQA per-layer time at 8k** to establish the exact gap.
   - If Q-outer GQA is only ~0.5ms/layer vs KV-outer's ~5ms, then the gap is large enough that fusion alone won't close it — we'd need a completely different scheduler.

2. **Try a small fused kernel for a synthetic single-layer comparison first** before attempting full model integration.

3. **Consider whether the current KV-outer design can be simplified**: maybe the reverse-index overhead is fundamentally too high for Triton, and a different sparse attention formulation would work better.

## Useful commands

### Unit/regression tests

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Expected: `27 passed`.

### 8k speed benchmark (hybrid baseline)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 8448 \
  --min-prompt-tokens-list 8192 \
  --decode-tokens 64 \
  --warmups 1 --repeats 1 \
  --modes hybrid \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096
```

Expected: ~1636 tok/s prefill, ~54 tok/s decode.

### 8k speed benchmark (hybrid_kv_outer)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 8448 \
  --min-prompt-tokens-list 8192 \
  --decode-tokens 64 \
  --warmups 1 --repeats 1 \
  --modes hybrid_kv_outer \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096
```

Expected: ~1575 tok/s prefill, ~54 tok/s decode.

### Profile a specific layer

Use the `minimax_m3_sparse_kv_outer_profile` param.  Set to an integer for a single layer, or `True` for all layers:

```python
params["minimax_m3_sparse_kv_outer_profile"] = 3  # profile only layer 3
```

During prefill, each profiled chunk prints:

```
KV_OUTER_PROFILE layer 3 cache_seqlens [4096] q_len 4096 kv_heads 4
  entries 262144 tiles 65536 empty_heads 0
  cache_update_ms 0.069 build_ms 2.51 partial_ms 1.564 merge_ms 0.928 total_ms 5.181
```

### Quick inline synthetic comparison

```bash
PYTHONPATH=. conda run -n exl_minimax python -c '
# Import and compare kv_outer vs q_outer directly (no model)
# See committed test: tests/test_minimax_m3_sparse_attn.py
#   test_sparse_attention_kv_outer_can_match_q_outer_duplicate_semantics()
```

## Key files

```
exllamav3/modules/minimax_m3_sparse_attn.py  — all KV-outer kernels + builder
exllamav3/modules/attn.py                     — dispatch logic (line 1022)
tests/test_minimax_m3_sparse_attn.py          — unit tests
tests/test_minimax_m3_runtime_toggles.py      — dispatch toggle tests
bench_minimax_m3_sparse_attention.py          — speed benchmark
experiment_result.md                          — experiment log
MINIMAX_M3_KV_OUTER_HANDOVER.md              — original handover
```

## Key symbols

```
_minimax_m3_build_kv_outer_tiles()           — tile/reverse-index builder
_minimax_m3_sparse_prefill_kv_outer_partial_kernel — per-block local softmax
_minimax_m3_sparse_prefill_kv_outer_merge_kernel   — LSE-weighted combine
minimax_m3_sparse_attention_prefill_kv_outer_triton — top-level function
minimax_m3_sparse_attention_prefill_triton         — stable Q-outer for comparison
```

## Things not to redo

- Do NOT try `torch.bincount` with `minlength` on int64 GPU tensors — it's pathologically slow (22ms).
- Do NOT try unstable argsort — it changes generation output.
- Do NOT try histogram+scatter as a builder replacement — it's slower than argsort.
- Do NOT remove the `seqlen % sparse_block_size == 0` guard — tail chunks must fall back to Q-outer.
- Do NOT change `deduplicate_blocks` default in the runtime path — it must match Q-outer semantics.

## Current recommendation

Keep `hybrid` as the stable serving mode.  Continue `hybrid_kv_outer` as an experimental path.
Phase 2 (fused partial+merge) is the right direction but is non-trivial.
Start with profiling Q-outer GQA to quantify the exact gap, then design the fused kernel on synthetic data before integrating into the full model.
