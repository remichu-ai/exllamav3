# MiniMax-M3 Integration in ExLlamaV3: `hybrid_exact` Approach

## Background

MiniMax-M3 is a sparse-attention model. Each layer has:
- A main attention path (Q/K/V/O projections)
- A small **indexer network** that scores which KV blocks are most relevant
- `sparse_block_size = 128` (KV cache is chunked into 128-token blocks)
- `sparse_topk_blocks = 16` (each query attends to at most 16 selected blocks)

Dense attention is O(n²). Sparse attention with topk=16 is roughly O(n × 16 × 128) = O(2048n), which is much faster at long context.

## The core observation

If the visible context fits within `topk_blocks × sparse_block_size` = 16 × 128 = **2048 tokens**, then every query already sees all available KV blocks. Sparse prefill produces output that is **mathematically equivalent to dense prefill** in this regime.

Beyond 2048 tokens, topk=16 cannot cover all blocks, so sparse prefill diverges from dense.

## `hybrid_exact` implementation

We added a single new sparse mode `hybrid_exact` that uses sparse prefill only when it is provably equivalent to dense, and falls back to dense prefill otherwise.

### Decision logic

```python
def should_run_minimax_m3_hybrid_exact_sparse_prefill(
    self,
    seqlen: int | None,
    cache_seqlens: torch.Tensor | None,
) -> bool:
    if seqlen is None or seqlen <= 1 or cache_seqlens is None:
        return False
    max_visible_len = int(cache_seqlens.max().item()) + seqlen
    visible_blocks = (max_visible_len + self.minimax_m3_sparse_block_size - 1) // self.minimax_m3_sparse_block_size
    return visible_blocks <= self.minimax_m3_sparse_topk_blocks
```

`hybrid_exact` dispatches into the existing sparse prefill Triton kernel when this returns `True`, otherwise falls through to the existing dense prefill path. Decode always uses dense/flash attention (seqlen=1, no benefit from sparse).

### Why chunked prefill is still correct

Prefill is processed in chunks of `max_chunk_size` (default 2048). For a 4096-token prompt:
- Chunk 1 (tokens 0–2047): `cache_seqlens=[0]`, `seqlen=2048` → `visible_blocks=16` → **sparse prefill** (equivalent to dense)
- Chunk 2 (tokens 2048–4095): `cache_seqlens=[2048]`, `seqlen=2048` → `visible_blocks=32` → **dense prefill**

Each chunk's attention output is dense-equivalent when sparse is used. The output of the model for tokens 0–2047 is identical to all-dense; tokens 2048–4095 use dense attention. The final logits match all-dense prefill.

### Measured results

| Context | Mode | Prefill tok/s | Decode tok/s | Correctness |
|---|---|---|---|---|
| 1024 | dense | 729.6 | 14.3 | baseline |
| 1024 | hybrid_exact | 783.8 | 48.6 | matches dense |
| 2048 | dense | 1009.4 | 14.3 | baseline |
| 2048 | hybrid_exact | 1031.8 | 49.6 | matches dense |
| 8192 | dense | 1244.9 | 40.2 | baseline |
| 8192 | hybrid_exact | 1226.2 | 43.0 | matches dense |
| 32768 | hybrid | 1437.7 | 37.9 | diverges from dense |
| 32768 | hybrid_qtile | 1462.4 | 37.7 | diverges from dense |
| 65536 | dense | 735.1 | 32.9 | baseline (repetitive on synthetic prompt) |
| 65536 | hybrid | 1083.7 | 33.1 | diverges from dense |
| 65536 | hybrid_qtile | 1091.7 | 33.0 | diverges from dense |
| 65536 | hybrid_kv_outer | 1243.0 | 38.0 | correctness failed |

`hybrid_exact` is slightly faster than dense at short context (sparse prefill when topk covers all blocks) and matches dense tokens at all tested contexts. At long context (32k+), `hybrid` and `hybrid_qtile` are ~1.5x faster than dense for prefill but diverge from dense; `hybrid_exact` falls back to dense prefill and matches dense tokens.

## Other modes tried

| Mode | Algorithm | Status | Notes |
|---|---|---|---|
| `dense` | Standard O(n²) attention. Each query attends to all keys. No sparse logic. | baseline | The reference for correctness |
| `hybrid` | Sparse prefill + dense decode. Indexer selects topk=16 blocks per query; sparse prefill kernel runs Q-outer GQA (each query iterates over its topk blocks). Dense decode uses flash attention. | stable | Diverges from dense beyond 2048 tokens because topk=16 cannot cover all blocks |
| `hybrid_qtile` | Like `hybrid` but with Q-tile optimization. Processes queries in tiles of BLOCK_Q=8, deduplicating K/V loads within each tile. Reduces memory bandwidth. | stable | +5.2% prefill at 12k vs `hybrid`; diverges from dense beyond 2048 tokens |
| `hybrid_kv_outer` | Like `hybrid` but with KV-outer layout. Iterates over KV blocks; for each block, finds queries that need it. Avoids loading the same KV block multiple times for different queries. | experimental | Builder is the bottleneck (~2.5ms/layer); diverges at long context |
| `triton` | Full sparse prefill+decode using Triton kernels. Indexer selects topk=16 blocks; sparse attention runs in Triton for both prefill and decode. | diverges | Produces degenerate tokens at 2k+; sparse decode path has correctness bugs |
| `index` | Indexer-only mode. Runs the indexer to compute topk blocks, but uses dense attention. | diverges | Token-identical to dense but heavy (indexer overhead without sparse speedup) |

### Algorithm differences from `hybrid_exact`

**`hybrid_exact`**: Sparse prefill only when `visible_blocks <= topk_blocks` (i.e., when topk covers all blocks). Falls back to dense prefill otherwise. Decode always uses dense/flash attention. This guarantees dense-equivalent output.

**`hybrid`**: Sparse prefill at all contexts, regardless of whether topk covers all blocks. Faster than `hybrid_exact` at long context (1.47x at 64k) but diverges from dense beyond 2048 tokens because topk=16 cannot cover all blocks at long context.

**`hybrid_qtile`**: Same as `hybrid` but with Q-tile optimization. Processes queries in tiles of BLOCK_Q=8, deduplicating K/V loads within each tile. Slightly faster than `hybrid` at long context (+1.7% at 32k, +0.7% at 64k). Same divergence behavior as `hybrid`.

**`hybrid_kv_outer`**: Same as `hybrid` but with KV-outer layout. Instead of Q-outer (each query iterates over its topk blocks), KV-outer iterates over KV blocks and for each block finds the queries that need it. This avoids loading the same KV block multiple times for different queries. Builder is the bottleneck (~2.5ms/layer). Fastest at 64k (1.69x dense) but correctness failed.

**`triton`**: Full sparse prefill+decode using Triton kernels. Indexer selects topk=16 blocks; sparse attention runs in Triton for both prefill and decode. Diverges from dense at 2k+ because of bugs in the sparse decode path.

**`index`**: Indexer-only mode. Runs the indexer to compute topk blocks, but uses dense attention. Token-identical to dense but heavy (indexer overhead without sparse speedup).

### Speed vs correctness tradeoff

| Mode | Short context (≤2k) | Long context (32k+) | Correctness |
|---|---|---|---|
| `dense` | baseline | baseline | always correct |
| `hybrid_exact` | faster than dense | same as dense | always correct |
| `hybrid` | faster than dense | 1.47x faster than dense | diverges beyond 2k |
| `hybrid_qtile` | faster than dense | 1.48x faster than dense | diverges beyond 2k |
| `hybrid_kv_outer` | faster than dense | 1.69x faster than dense | diverges at long context |
| `triton` | faster than dense | faster than dense | diverges at 2k+ |

## Integration points

- `exllamav3/modules/attn.py`: sparse prefill dispatch in `Attention.forward()`
- `exllamav3/modules/minimax_m3_sparse_attn.py`: Triton sparse prefill kernels
- `exllamav3/modules/minimax_m3_indexer.py`: indexer network
- `exllamav3/architecture/minimax_m3.py`: model config parsing
- `exllamav3/generator/minimax_m3_env.py`: env-based mode selector (`EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION`)

## Current state

- `hybrid_exact` is the recommended stable mode for production use.
- `hybrid` / `hybrid_qtile` are stable for speed experiments but diverge from dense at long context.
- `hybrid_kv_outer` is experimental; builder cost is the bottleneck.
- `triton` sparse decode diverges from dense; being debugged.
- CUDA graph decode works single-device; cross-device capture is blocked by cuBLAS hgemm issues.

## Questions for feedback

1. Is the `hybrid_exact` approach (sparse when topk covers all blocks, dense otherwise) sound? Or is there a better way to gate sparse prefill?

2. Should the indexer be exposed as a standalone API, or is the current `should_run_minimax_m3_indexer` gating sufficient?

3. The sparse prefill Triton kernel currently uses GQA grouping (q_heads=128, kv_heads=4, group_size=32). Is there a better layout for the sparse kernel?

4. Decode always uses dense/flash attention. Is there value in adding sparse decode, or is the speedup not worth the complexity?

5. The chunked prefill boundary (`max_chunk_size=2048`) means the first chunk of any long prompt uses sparse prefill. Is this the right default, or should we align `max_chunk_size` with `topk_blocks × sparse_block_size`?

6. Are there any ExLlamaV3 hooks we should be using that we're not? For example, `prepare_inputs`, `recurrent_state`, or TP-specific paths?