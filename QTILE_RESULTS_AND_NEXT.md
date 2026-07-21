# Q-Tile Results & Inference Speed Roadmap

**Date:** 2026-06-19
**Repo:** `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
**Commits:** `1c24aa8` → `5806b9d`

---

## 1. What We Achieved: Q-Tile Local KV Reuse

### The idea

Process queries in small groups (BLOCK_Q queries per tile) and deduplicate K/V loads locally within each tile — a middle ground between per-query Q-outer and global reverse-indexing KV-outer. No builder, no partial buffer, no merge kernel.

### Implementation

| File | Change |
|------|--------|
| `exllamav3/modules/minimax_m3_sparse_attn.py` | +267 lines — kernel `_minimax_m3_sparse_prefill_qtile_kernel` + dispatch wrapper |
| `exllamav3/modules/attn.py` | +26 lines — mode dispatch `"hybrid_qtile"` / `"qtile"` / `"prefill_qtile"` |
| `bench_minimax_m3_sparse_attention.py` | +44 lines — hybrid_qtile support, `--save-tokens`, token comparison |
| `tests/test_minimax_m3_sparse_attn.py` | +254 lines — 4 correctness tests |
| `tests/test_minimax_m3_runtime_toggles.py` | +4 lines — mode aliases |

### Kernel design

```
Grid: (n_kv_heads, batch × n_tiles)  where n_tiles = q_len // BLOCK_Q
BLOCK_Q=8, BLOCK_H=16, BLOCK_D=head_dim, BLOCK_N=128

For each tile of BLOCK_Q queries:
  For each topk slot:
    Load per-query sparse blocks
    Find unique blocks (pairwise comparison in registers)
    For each unique block:
      Load K[block], V[block] ONCE
      Compute Q_tile @ K^T → scores
      Apply causal mask per query
      Update online softmax (log2 scale)
  Write final output
```

**Triton workarounds:** `continue` and vector indexing (`blocks[i]`) not supported → used scalar `tl.load` with nested `if not dup:` blocks.

### How to use

```bash
# Set mode in params:
params["minimax_m3_sparse_attention"] = "hybrid_qtile"
params["minimax_m3_sparse_qtile_block_q"] = 8   # optional, default 8

# Mode aliases: "qtile", "prefill_qtile", "hybrid_qtile"

# Benchmark:
python bench_minimax_m3_sparse_attention.py --modes hybrid_qtile
```

### Constraints

- `query_len` must be divisible by `BLOCK_Q` (validated)
- `BLOCK_Q` must be a power of two (validated)
- `seqlen % sparse_block_size == 0` required (same as KV-outer)
- BLOCK_Q=16 OOMs (shared memory budget) — would need head-dim tiling

---

## 2. Benchmark Results

**Hardware:** 6 GPUs — RTX PRO 6000 (98GB), RTX 5090 (32GB), RTX 4090 (24GB), 3× RTX 3090 (24GB)
**Model:** MiniMax-M3-exl3-3bpw, layer split: [3,2,1,1,1,1]
**Test:** `bench_minimax_m3_sparse_attention.py`, prefill_chunk=4096, warmup=1, repeat=1

### Speed

| Context | Mode | Prefill tok/s | Decode tok/s | Gain |
|---------|------|--------------|--------------|------|
| 12k | hybrid (Q-outer) | 1502.1 | 53.1 | baseline |
| 12k | hybrid_qtile (BQ=4) | 1575.2 | 53.7 | +4.9% |
| 12k | **hybrid_qtile (BQ=8)** | **1580.5** | 53.7 | **+5.2%** |
| 12k | hybrid_qtile (BQ=16) | OOM | — | — |
| 32k | hybrid (Q-outer) | 1437.7 | 37.9 | baseline |
| 32k | **hybrid_qtile (BQ=8)** | **1462.4** | 37.7 | **+1.7%** |

### Correctness

- **Unit tests:** 31/31 pass — BLOCK_Q=1 bit-identical to Q-outer, BLOCK_Q=4/8 match within fp16 tolerance, worst-case (all-different blocks per tile) matches
- **32k greedy generation:** **TOKEN_MATCH** — 512 greedy tokens byte-identical between hybrid and hybrid_qtile
- Token files saved: `run32k_hybrid.tokens`, `run32k_hybrid_qtile.tokens`

### Analysis

- Gain is modest (+1.7–5.2%) because attention is only ~30-40% of prefill time (MLP, linear projections, chunk orchestration don't benefit)
- Gain shrinks at longer contexts — more chunks → attention fraction shrinks
- Decode is unaffected (uses separate sparse decode kernel, not our prefill kernel)
- Q-tile is **safe to enable by default** — identical output, no extra memory, no regression

---

## 3. What's Next: Inference Speed Roadmap

### Quick wins (parameter tuning — do any time)

| Change | Expected gain | How |
|--------|--------------|-----|
| N-gram speculation | 1.5–2× decode | ExLlama built-in, no model needed |
| FP8 KV cache | ~10-20% decode | Config `cache_mode: "FP8"` |
| Reduce 3090 layers | ~10-20% overall | `--reserve-per-device 5,2,1,0.5,0.3,0.2` |

### Inference code improvements (requires development)

#### 3.1 CUDA graphs for decode — HIGHEST IMPACT

**What:** Capture entire decode step as a CUDA graph, eliminating CPU kernel-launch overhead.
**Why:** Each decode step launches ~720 small kernels (projections, attention, MLP × 80 layers). At batch=1, CPU launch latency is a meaningful fraction of total time.
**Expected gain:** ~15-25% decode speedup at batch=1.
**Effort:** Medium. ExLlama needs graph capture/recapture logic, careful with dynamic shapes (KV cache growth).
**Relevant files:** `exllamav3/model/model_ls.py` `forward_ls()`, `exllamav3/modules/transformer.py`
**Risk:** High — CUDA graphs are finicky with dynamic memory allocations, varying sequence lengths, and multi-GPU.

#### 3.2 Profile the decode indexer

**What:** Measure `minimax_m3_index_decode_torch` cost per decode step.
**Why:** If the indexer takes >1ms per step at 32k, it's worth optimizing (Triton port, caching).
**Expected gain:** 0–4% (unknown until measured).
**Effort:** Trivial — add timing around line 724 of `attn.py`.
**How:**
```python
t0 = time.perf_counter()
topk = minimax_m3_index_decode_torch(...)
torch.cuda.synchronize()
print(f"decode_indexer_ms={1000*(time.perf_counter()-t0):.3f}")
```

#### 3.3 Fused QKV projection + attention

**What:** Combine Q, K, V linear projections into a single matmul, then slice. Possibly fuse with attention.
**Why:** Fewer kernel launches, better tensor core utilization.
**Expected gain:** ~5-10% per layer.
**Effort:** Medium. ExLlama has `key_fused_qkv` plumbing — check if enabled for MiniMax-M3.
**Status:** Check `config.json` or model init for `"key_fused_qkv": "qkv_proj"` or similar.

#### 3.4 Async pipeline across GPUs

**What:** Overlap GPU-to-GPU transfers with computation. When layer N finishes on GPU A and sends hidden state to GPU B, GPU A should start layer N+1 immediately (not wait for GPU B's layer to finish).
**Why:** With 6 mismatched GPUs, the 3090s bottleneck the pipeline. Async transfers hide some of this.
**Expected gain:** ~5-15% overall, depending on load balance.
**Effort:** High — requires restructuring the layer iteration loop with CUDA streams/events.
**Risk:** Bugs from overlapping memory transfers with computation are hard to debug.

#### 3.5 Block-sparse MLP for prefill

**What:** Expert-choice sparse MLP (MoE-style, even if the model isn't MoE). Only compute top-k MLP neurons per token.
**Why:** MLP is >50% of prefill time. If MiniMax-M3 activations are sparse, this is a big win.
**Expected gain:** 10-40% if sparsity >50%.
**Effort:** Very high — would need activation analysis, custom kernels, and may not apply to MiniMax-M3.
**Risk:** High — MiniMax-M3 may not have sparse activations. Needs measurement first.

### Applicable ideas from MiniMax MSA SM100 repo

Source reviewed: `/mnt/nvme2n1/gallama2/minimaxm3/MSA`. It is SM100/CuTe/TMA-oriented, so treat it as design reference, not drop-in code for the current mixed RTX setup.

| Idea | Applicability | Notes |
|------|---------------|-------|
| GPU-side q2k → k2q CSR builder | Later, for KV-outer only | MSA's `build_k2q_csr.cu` uses row-map → histogram → row-prefix → tile-prefix → sorted scatter, with optional fused schedule emission. This directly targets our old KV-outer builder bottleneck and preserves q-sorted duplicate semantics, but KV-outer is currently slower than restored `hybrid`, so do not prioritize before decode work. |
| Histogram/threshold top-k selection | Possible decode-indexer optimization | MSA's `sparse_topk_select` avoids `torch.argsort`-style selection and fuses valid-page clamping. First measure `minimax_m3_index_decode_torch`; only port this idea if decode indexer cost is meaningful. |
| CUDA-graph-friendly fixed schedules | Useful for CUDA graph decode work | MSA's decode scheduler pads work buffers and keeps shapes stable when `enable_cuda_graph` is enabled. This supports the planned decode CUDA graph direction: preallocate buffers, avoid per-token dynamic allocation, and make recapture rules explicit. |
| Split-KV decode schedule | Low priority | Interesting scheduling heuristics, but less directly useful because our sparse decode attends to selected top-k blocks rather than full long KV. Maybe revisit when tuning `num_topk_chunks`. |

Do not copy SM100-specific CuTe/TMA kernels directly. Keep `hybrid_qtile` as primary and `hybrid` as fallback; use MSA mainly as reference for decode indexer/top-k and CUDA graph scheduling ideas.

### Prioritized plan

```
1. Measure decode indexer cost (5 min) — see if it's worth optimizing
2. Profile decode layer-by-layer (10 min) — confirm what dominates
3. If indexer < 2%: start CUDA graphs
4. If indexer > 5%: Triton-port the decode indexer
5. Try async pipeline if GPU imbalance is confirmed bottleneck
```

---

## 4. Key Files Reference

```
exllamav3/modules/minimax_m3_sparse_attn.py
  _minimax_m3_sparse_prefill_qtile_kernel        — NEW Q-tile kernel (line ~285)
  minimax_m3_sparse_attention_prefill_qtile_triton — NEW dispatch (line ~1100)
  _minimax_m3_sparse_decode_gqa_kernel           — existing decode kernel
  minimax_m3_sparse_attention_decode_triton      — existing decode dispatch

exllamav3/modules/attn.py
  minimax_m3_sparse_attention_mode()             — mode recognition (line ~597)
  forward()                                      — main attention forward (line ~480)
  decode_flash_attn()                            — decode dispatch (line ~1049)

exllamav3/model/model_ls.py
  forward_ls()                                   — decode layer loop (line 241)
  prefill_ls()                                   — prefill layer loop (line 224)

exllamav3/modules/module.py
  prepare_for_device()                           — GPU-to-GPU transfer (line 71)

bench_minimax_m3_sparse_attention.py             — benchmark (supports hybrid_qtile)
tests/test_minimax_m3_sparse_attn.py              — 4 new Q-tile tests
tests/test_minimax_m3_runtime_toggles.py          — mode alias tests
QTILE_KV_REUSE_HANDOVER.md                        — original design doc
experiment_result.md                              — experiment log
```

---

## 5. Useful Commands

### Run all tests (must pass before/after changes)
```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py
# Expected: 31 passed
```

### Speed benchmark (Q-tile at 12k)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 64 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096
```

### Speed + correctness (compare tokens at 32k)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 32768 --min-prompt-tokens-list 32000 --decode-tokens 512 \
  --warmups 1 --repeats 1 --modes hybrid,hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens run32k
```

### Profile a specific layer
```python
params["minimax_m3_sparse_kv_outer_profile"] = 3  # profiles layer 3
```
This param works for both Q-outer and Q-tile profiling.
