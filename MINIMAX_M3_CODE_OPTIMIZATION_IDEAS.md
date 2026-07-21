# MiniMax-M3 Code-Level Optimization Ideas

This note documents five code-level optimization ideas for the current MiniMax-M3 ExLlamaV3 implementation, especially the `minimax_m3_sparse_attention="hybrid"` path. These are intentionally focused on implementation changes, not inference-setting changes such as layer split, tensor parallel layout, batch sizing, or GPU selection.

Correctness must remain gated by the MiniMax-M3 sandwich minimodel fixture and real greedy generation checks. Do not report a speed improvement as successful unless generated tokens/correctness are also documented in `experiment_result.md`.

## Current architecture mapping

The MiniMax-M3 sparse-attention diagram has two conceptual sides:

1. **Indexer / scorer side**
   - Project hidden states into `index_q` and `index_k`
   - Apply index norms and RoPE
   - Compute `Score = Q_idx K_idx^T`
   - Block-max pool scores over sparse KV blocks
   - Select top-k sparse block ids

2. **Sparse attention side**
   - Use regular attention `Q`
   - Gather selected regular attention `K/V` blocks
   - Run sparse softmax attention over selected blocks
   - Produce attention output

In the current code, these map mostly to:

- `exllamav3/modules/attn.py`
  - `project_qkv()`
  - `project_minimax_m3_index_qk()`
  - `get_minimax_m3_index_k_cache()`
  - `run_minimax_m3_indexer()`
  - `decode_flash_attn()`
- `exllamav3/modules/minimax_m3_indexer.py`
  - PyTorch reference index-cache update, scoring, top-k
- `exllamav3/modules/minimax_m3_indexer_triton.py`
  - Triton prefill/decode indexer kernels
- `exllamav3/modules/minimax_m3_sparse_attn.py`
  - Triton sparse prefill/decode attention kernels

Important distinction:

- The scorer side cannot reuse the normal attention K/V cache directly.
- It needs a separate **index-K cache** containing `index_k_proj + index_k_norm + RoPE` outputs.
- The normal paged attention K/V cache is used by the sparse-attention side after top-k block selection.

---

## Idea 1: Skip index Q/K work during hybrid dense decode

### Summary

For `minimax_m3_sparse_attention="hybrid"`, prefill uses sparse attention, but single-token decode normally falls back to dense attention. However, the current projection path can still compute raw MiniMax-M3 index Q/K projections when `attn_mode == "flash_attn"`, even if the indexer will not run for `seqlen == 1`.

Avoid computing `index_q_proj` and `index_k_proj` unless `should_run_minimax_m3_indexer(params, q_len)` is true.

### Why this should help

Index projections are extra quantized matrix multiplications on the hidden state. During standard hybrid dense decode, top-k sparse blocks are not consumed, so these projections are wasted.

Expected benefit:

- Lower per-token decode latency in stable hybrid mode
- Fewer matmul launches
- Less temporary memory traffic

This is likely the lowest-risk optimization in this list.

### Current relevant code

In `exllamav3/modules/attn.py`, `project_qkv()` currently has logic like:

```python
if self.has_minimax_m3_indexer() and params.get("attn_mode", "") == "flash_attn":
    self._mm3_idx_q_raw = self.index_q_proj.forward(x, params)
    self._mm3_idx_k_raw = self.index_k_proj.forward(x, params)
else:
    self._mm3_idx_q_raw = None
    self._mm3_idx_k_raw = None
```

A similar block exists in `fused_qkv_decode_flash_attn()`.

### Proposed implementation

Change the condition to require that the indexer will actually run for the current sequence length:

```python
run_mm3_indexer = self.should_run_minimax_m3_indexer(params, q_len)
if self.has_minimax_m3_indexer() and run_mm3_indexer:
    self._mm3_idx_q_raw = self.index_q_proj.forward(x, params)
    self._mm3_idx_k_raw = self.index_k_proj.forward(x, params)
else:
    self._mm3_idx_q_raw = None
    self._mm3_idx_k_raw = None
```

For `fused_qkv_decode_flash_attn()`, use its local `seqlen`.

### Caveats

- Make sure paths that explicitly request `minimax_m3_run_indexer`, sparse debug, validation, or sparse decode still compute index Q/K.
- Check that `_mm3_idx_q_raw` and `_mm3_idx_k_raw` are always reset to `None` when skipped, to avoid stale tensor reuse.
- If future hybrid decode changes to sparse decode, this optimization should naturally disable itself because `should_run_minimax_m3_indexer()` should return true.

### Suggested validation

1. Run runtime toggle/unit tests for MiniMax-M3 sparse mode selection.
2. Run mini4 sandwich dense/hybrid correctness at `seq_len=1024`.
3. Benchmark decode latency with `hybrid` before/after.
4. Confirm profiler no longer shows index projection work during hybrid dense decode.

---

## Idea 2: Fuse prefill score + top-k selection

### Summary

The current Triton prefill indexer computes a full score tensor, then runs a separate top-k selection kernel:

```text
index_q + index_k_cache -> score[num_index_heads, total_q, max_sparse_blocks]
score -> topk block ids
```

For long context, materializing the full score tensor is expensive. Instead, stream sparse blocks and maintain a running top-k in one fused kernel, similar to the existing fused decode indexer.

### Why this should help

The score tensor size scales with:

```text
num_index_heads * total_query_tokens * max_sparse_blocks
```

At long context, this causes:

- Large global memory writes for scores
- Large global memory reads for top-k
- Extra kernel launch overhead
- Extra allocation pressure

A fused prefill indexer can avoid writing most intermediate scores to memory.

### Current relevant code

In `exllamav3/modules/minimax_m3_indexer_triton.py`:

- `minimax_m3_index_prefill_triton()` calls:
  - `minimax_m3_index_score_triton()` or `minimax_m3_index_score_triton_parallel_blocks()`
  - then `minimax_m3_index_topk_triton()`
- `minimax_m3_index_decode_fused_triton()` already fuses decode scoring and top-k selection.

In `exllamav3/modules/attn.py`:

- `run_minimax_m3_indexer()` chooses prefill indexer backend and stores top-k in `params["minimax_m3_topk"][layer]`.

### Proposed implementation

Add a new Triton prefill indexer path:

```python
minimax_m3_index_prefill_fused_triton(...)
```

Conceptually:

```text
for each batch, index head, query tile:
    initialize running top-k values and ids
    for each sparse block visible to the query tile:
        load index K block
        compute q @ k
        causal-mask within block
        block-max pool over tokens
        merge block score into running top-k
    store top-k ids only
```

Start with a conservative query tile shape matching the existing score kernel, likely `BLOCK_SIZE_Q` queries by one sparse block. Keep top-k in registers if possible.

Add a backend flag first, for example:

```python
params["minimax_m3_indexer_backend"] = "triton-fused-prefill"
```

or:

```python
params["minimax_m3_index_prefill_fused"] = True
```

Do not replace the stable prefill path until correctness and speed are proven.

### Caveats

- Prefill has causal masking per query row. The fused kernel must exactly match existing block validity semantics.
- Forced init blocks and local blocks must preserve the same priorities as current top-k:
  - init blocks: high priority
  - local blocks: high priority, with local priority behavior matching current implementation
- Stable tie-breaking matters. Existing code may rely on deterministic/stable top-k ordering. The fused kernel must be compared carefully.
- Odd/non-block-aligned lengths must be tested.

### Suggested validation

Use the MiniMax-M3 sandwich fixture progression:

```text
1024 -> 1025 -> 2048 -> 2049 -> 4096 -> 4097 -> 8192 -> 8193 -> 16384 -> 16385
```

For each relevant run, log:

- mode/backend
- sparse block size
- top-k blocks
- init/local blocks
- prefill chunk size
- prefill throughput
- generated token correctness

Also compare top-k ids against the existing unfused path for selected layers and sequence lengths before using generation-only checks.

---

## Idea 3: Pack/fuse index_q_proj + index_k_proj

### Summary

The indexer side currently computes `index_q_proj` and `index_k_proj` as separate projections from the same hidden state. These could be packed into one multi-output projection, reducing launch overhead and rereads of the hidden-state input.

### Why this should help

Both projections consume the same `x`:

```text
x -> index_q_proj -> index_q_raw
x -> index_k_proj -> index_k_raw
```

A packed projection can become:

```text
x -> packed_index_qk_proj -> [index_q_raw, index_k_raw]
```

Expected benefit:

- One quantized matmul launch instead of two
- Better input reuse
- Less scheduling overhead
- Helps sparse prefill and any sparse decode/indexer path

### Current relevant code

In `exllamav3/modules/attn.py`:

- `project_qkv()` optionally precomputes `_mm3_idx_q_raw` and `_mm3_idx_k_raw`
- `project_minimax_m3_index_qk()` either consumes the precomputed raw tensors or runs the two projections itself

Model allocation/storage code also accounts for:

- `index_q_proj`
- `index_k_proj`

### Proposed implementation

Investigate whether the existing ExLlamaV3 quantized linear/multi-projection machinery can pack the two projections similarly to existing Q/G or K/V multi paths.

Target behavior:

```python
index_qk = self.index_qk_proj.forward(x, params)
index_q_raw, index_k_raw = split(index_qk, [index_q_dim, index_k_dim])
```

Then reshape as today:

```python
index_q = index_q_raw.view(bsz, q_len, num_index_heads, index_dim)
index_k = index_k_raw.view(bsz, q_len, index_dim)
```

Keep a fallback path for models/checkpoints where packed metadata is unavailable.

### Caveats

- This may require builder/loader changes, not just runtime changes.
- Quantized weight packing must preserve exact dequant behavior.
- Tensor parallel allocation must be checked. `index_k_proj` may have different per-device placement assumptions than `index_q_proj`.
- Correctness risks are higher than Ideas 1 and 2 because this touches quantized projection plumbing.

### Suggested validation

1. Add a small deterministic test that compares packed vs separate projections on the same input.
2. Run MiniMax-M3 mini4 sandwich `dense` and `hybrid` at `1024`.
3. Compare top-k ids and generated tokens before/after.
4. Benchmark indexer projection time specifically with profiling enabled.

---

## Idea 4: Improve sparse attention with Q-tile / KV reuse

### Summary

The current stable hybrid sparse prefill path is mostly Q-outer: each query row consumes its own selected top-k KV blocks. Neighboring queries often select overlapping sparse blocks, so K/V loads are repeated.

Use query tiling and KV block reuse so multiple queries share loaded K/V blocks when possible.

### Why this should help

Sparse attention is memory-heavy. If nearby queries select the same sparse block, loading the same K/V block repeatedly wastes bandwidth.

The desired direction is:

```text
process BLOCK_Q queries together
collect selected sparse blocks for the tile
deduplicate/reuse K/V block loads
compute attention for all queries in the tile
```

This better matches the diagram's query-group view, where groups of queries share selected key blocks.

### Current relevant code

In `exllamav3/modules/attn.py`, mode selection already has experimental paths:

- `hybrid`
- `hybrid_qtile`
- `hybrid_kv_outer`

In `exllamav3/modules/minimax_m3_sparse_attn.py`:

- `minimax_m3_sparse_attention_prefill_triton()` is the stable-ish Q-outer path
- `minimax_m3_sparse_attention_prefill_qtile_triton()` is an experimental Q-tile path
- `minimax_m3_sparse_attention_prefill_kv_outer_triton()` and fused variants are experimental KV-outer paths

### Proposed implementation

Use the existing experimental Q-tile/KV-outer kernels as the starting point, but optimize toward a conservative, correctness-first default candidate:

1. Prefer Q-tile over aggressive KV-outer if it has simpler merge/state semantics.
2. Keep tile sizes small at first, for example `BLOCK_Q=4` or `BLOCK_Q=8`.
3. Deduplicate selected sparse blocks within a query tile and KV head.
4. Reuse loaded K/V across query heads in the same GQA group where possible.
5. Keep the original Q-outer kernel available as fallback.

Potential promotion path:

```text
hybrid_qtile experimental -> validated qtile -> default hybrid prefill kernel
```

### Current recommendation

Implement and validate Idea 4 next, using the existing `hybrid_qtile` path as the base rather than starting from `hybrid_kv_outer` or the failed fused prefill indexer. The immediate goal should be a conservative Q-tile prefill kernel that is a drop-in replacement for the current Q-outer sparse prefill attention kernel, not a broader sparse-runtime redesign.

Recommended implementation details:

1. Keep backend selection gated by `minimax_m3_sparse_attention="hybrid_qtile"` until current full 3.0bpw validation proves it is both correct and faster.
2. Start with `minimax_m3_sparse_qtile_block_q=4` and `8`; do not spend time on larger `BLOCK_Q` values until memory use and correctness are stable.
3. Reuse/deduplicate K/V loads only within one query tile and one KV/GQA group. Do not deduplicate across batches, layers, or chunks.
4. Preserve per-query selected block ids exactly. Deduplication may change load order internally, but each query/head must attend to the same top-k sparse blocks as the current `hybrid` path.
5. Keep softmax state independent per query/head. Shared K/V loads must not imply shared max/sum/normalization state.
6. Keep the current Q-outer `hybrid` path as the fallback and baseline. Promotion should require full-model greedy token comparison, not only speed.
7. Benchmark against current `hybrid` on the full 3.0bpw model at minimum at 8k and one longer context, recording generated tokens and speed in `experiment_result.md`.

### Caveats

- Top-k differs per query and index head, so deduplication must not change the selected set for each query.
- Softmax normalization is per query/head. Sharing K/V loads must not share softmax state incorrectly.
- Partial final sparse blocks and odd sequence lengths are historically bug-prone.
- `hybrid_kv_outer` is marked experimental and should remain gated by long-context correctness checks.

### Suggested validation

- Compare output against sparse PyTorch reference for sampled queries/heads.
- Use aligned and odd lengths:

```text
1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385
```

- Run real greedy generation, not just prefill throughput.
- Log symptoms such as repeated tokens, repeated newlines, or NUL output as failures even if speed improves.

---

## Idea 5: Avoid current-chunk cache roundtrip where possible

### Summary

Sparse prefill currently writes the current chunk's regular attention K/V into the paged cache, then sparse attention immediately reads selected K/V blocks back from that cache.

For blocks that belong to the current contiguous prefill chunk, the kernel could read directly from the contiguous `k`/`v` tensors instead of going through the paged cache.

### Why this should help

The current flow does:

```text
compute k/v for current chunk
write k/v to paged cache
read selected k/v from paged cache for sparse attention
```

For selected blocks inside the current chunk, this is a write-then-read roundtrip with page-table indirection. Direct reads can reduce:

- cache write/read bandwidth pressure
- page table lookups
- memory latency for current-chunk local blocks

This may be especially useful because local blocks are often forced/selected.

### Current relevant code

In `exllamav3/modules/minimax_m3_sparse_attn.py`:

- `_update_paged_kv_cache()` writes `k` and `v` into the paged cache
- `minimax_m3_sparse_attention_prefill_triton()` calls `_update_paged_kv_cache()` before launching sparse attention
- Sparse kernels read from `k_cache` and `v_cache` using `block_table`

### Proposed implementation

Add a kernel path that can choose source per sparse block:

```text
if selected sparse block is fully inside current chunk:
    read from contiguous k/v tensor
else:
    read from paged k/v cache
```

Needed metadata:

- `prefix_len = cache_seqlens[batch]`
- current chunk covers `[prefix_len, prefix_len + query_len)`
- sparse block covers `[block_start, block_end)`

If:

```text
block_start >= prefix_len and block_end <= prefix_len + query_len
```

then map directly to:

```text
chunk_offset = block_start - prefix_len
k[batch, chunk_offset:chunk_offset + block_len]
v[batch, chunk_offset:chunk_offset + block_len]
```

Otherwise read from paged cache as today.

Start by supporting full sparse blocks inside the current chunk. Keep partial/mixed blocks on the paged-cache path until correctness is proven.

### Caveats

- The cache still must be updated for future layers/tokens unless attention and cache update are fused carefully.
- Mixed blocks crossing `prefix_len` are tricky and should initially fall back to paged cache.
- This adds branches inside Triton kernels; the benefit must exceed branch overhead.
- Page/cache semantics must remain correct for chunked prefill and prompt caching.

### Suggested validation

1. Compare sparse attention output against current kernel for selected layers/queries.
2. Test chunked prefill and non-zero `cache_seqlens`.
3. Test odd lengths and partial final chunks.
4. Run real greedy generation against the golden fixture.
5. Benchmark prefill throughput at short and long contexts to ensure branch overhead does not hurt small contexts.

---

## Recommended execution order

Recommended order for an implementation agent:

1. **Idea 1: skip index Q/K during hybrid dense decode**
   - Lowest risk
   - Decode speed win
   - Small localized change

2. **Idea 2: fused prefill score + top-k**
   - Likely largest indexer prefill win
   - Avoids materializing full score tensor
   - Existing fused decode indexer provides a template

3. **Idea 4: Q-tile / KV reuse sparse attention**
   - Potentially large sparse-attention memory-bandwidth win
   - Build from existing experimental paths

4. **Idea 5: avoid current-chunk cache roundtrip**
   - Potentially useful, but more invasive kernel logic

5. **Idea 3: pack/fuse index Q/K projections**
   - Useful but may require loader/builder/quantized projection plumbing
   - Higher integration risk

## Required experiment logging

After every benchmark or correctness run, update `experiment_result.md` with:

- date/time if known
- code state/change being tested
- exact command or script summary
- model path and runtime mode
- GPU/device settings including `CUDA_VISIBLE_DEVICES` and `PYTORCH_CUDA_ALLOC_CONF`
- layer split / tensor parallel settings if applicable
- cache size
- prompt/prefill tokens
- decode tokens
- prefill chunk size
- sparse knobs such as block size, top-k, init/local blocks, backend flags
- measured prefill/decode throughput and timing
- correctness result and generated-text symptoms
- conclusion and next action

Use the stable recommendation unless a newer documented experiment proves otherwise:

```text
Keep dense or minimax_m3_sparse_attention="hybrid" as the stable baseline.
hybrid_kv_outer remains experimental and must be gated by long-context correctness checks.
```
