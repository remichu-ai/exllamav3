# HANDOVER: D5 decode graph progress (2026-07-03)

**Branch:** `glm5.2-phase1`
**Origin:** `GLM/HANDOVER_decode_graph_sizing.md` (the D5 sizing doc)
**Commits this session:**
- `5980cf8` — sync elimination (+17.8% decode, the real win)
- `86d0bab` — graph prototype code + findings (gated off, default=0)

---

## Where we are

### Step 1: DONE — sync elimination (+17.8% decode, committed and shipped)

Profiled the full 5-GPU model at 8192 ctx. Found `cudaStreamSynchronize` was
the #1 CPU consumer: **92 calls/token (9.1 ms/tok)**, dominated by the
per-layer `cache_seqlens[0].item()` GPU readback in `forward_cache_latent`
(`mla.py:2257` → now line ~2319), firing **78×/token** (once per MLA layer).

**Fix:** `_cache_seqlen_host(params)` reads `cs` from the original CPU tensor
in `params["cache_seqlens"]` (the generator builds it on CPU at
`generator.py:648`; value is stable during forward; host read is sync-free).
Replaced 3 call sites: `forward_cache_latent`, `_forward_cache_absorbed_b12x`,
`forward_cache_absorbed`. Verified 0 mismatches vs GPU `.item()` over
4 layers × 19 tokens.

**Result (full model, 8192 ctx, dense BF16 latent, contig cache, fp16 einsum):**

| config | decode tok/s | wall ms/tok |
|---|---|---|
| baseline (GPU `.item()` per layer) | 25.28 | 39.6 |
| **host-read `cs` (shipped)** | **29.74** | **33.6** |

**+17.8% decode, coherent greedy output.** This is the new fast-iterate target
(updated in `AGENTS.md`).

This fix is also a **prerequisite** for CUDA graph capture (graphs cannot
capture a `.item()` CPU readback).

### Step 2: prototype done, TWO blockers found (graph code is gated OFF)

The prototype captures and replays the transformer-layer loop. On the mini
model it achieves 1.12× speedup (508→571 tok/s) **but output diverges at
token 0** due to two issues:

#### Blocker 1: EXL3 BC_*MLP internal graph conflict (WORKAROUND FOUND)

The extension's `BC_GatedMLP` / `BC_BlockSparseMLP` objects have their **own
internal CUDA graph mechanism** (`exllamav3_ext/graph.cu`). Their
`Graph::capture_begin()` calls **`cudaDeviceSynchronize()`** (graph.cu:35),
which is forbidden during PyTorch's outer graph capture →
`cudaErrorStreamCaptureInvalidated`.

**Workaround (implemented in `model_ls.py:_forward_ls_graph_core`):** disable
the BC path during graph mode:
```python
params["disable_gated_mlp_bc"] = True     # GatedMLP (mlp.py:662)
os.environ["EXL_BSM_DISABLE_BC"] = "1"    # BlockSparseMLP (block_sparse_mlp.py:1076)
```
The MLP kernels then run eager (via `ext.exl3_mgemm` direct calls) and are
captured by the outer graph instead. Capture **succeeds** with this workaround.

The `Graph.disabled` flag (graph.cuh:77) could also be set per-BC-object, but
it is **not exposed to Python** via pybind — would need a C++ change + rebuild.

#### Blocker 2: latent cache write position-dependence (NEEDS RESTRUCTURE)

`_latent_write_read_contig` (`mla.py:~1556`) writes the new latent row at
`[cs:L]` where `cs` **grows every token**. The graph captures this write at
one fixed `cs`; on replay (token 2+), the write goes to the **wrong position**
(e.g. writes at 512 when it should write at 513), corrupting the cache and
producing wrong output.

This is the fundamental T-dependence problem: the accumulating cache write
position changes every token, and a static graph can't capture a
Python-int-determined slice.

**Validated separately:** the bucketed attention alone (pad latent read to
fixed W, mask `[T:W]` to -inf, WITHOUT graph capture) is **bit-identical** to
eager — confirming the bucketing math is correct. The divergence comes
entirely from the write-position bug, not the attention bucketing.

---

## What to do next

### Immediate: restructure to split eager-write from graphed-attention

The latent cache write (`_latent_contig_cache[cs:L].copy_(latent_new)`) must
be **outside the graph**. The cleanest split per layer:

1. **Eager (before graph):** projections (`_project_latent`), RoPE
   (`_latent_rope`), compute `latent_new`, write to `[cs:L]`.
2. **Graphed:** attention read `[:W]` (fixed shape) + T-mask + scores + softmax
   + pv + v-decompress + o_proj + MLP + residual add.

This means the graph boundary moves **inside** the MLA module, not at the
`forward_ls` level. Two implementation options:

**Option A (graph inside `forward_cache_latent`):** split the method so the
projections + write run eagerly, then the attention + vdec + o_proj run inside
a per-layer graph (or a per-segment graph that covers just the
attention+MLP+residual parts). This is more surgical but harder to generalize
to multi-segment.

**Option B (two-pass per segment):** first pass runs ALL layers' projections +
writes eagerly; second pass (graphed) runs ALL layers' attention + MLP +
residual. This keeps the graph at the `forward_ls` level but requires splitting
`TransformerBlock.forward` into a "pre-attention" and "post-attention" phase.
More invasive but cleaner graph boundary.

**Recommend Option A first** (prototype on mini model), because it reuses the
existing `_b12x_decode_graphed` capture pattern (which already graphs a subset
of one layer's work) and the bucketed attention code is already written and
validated.

### After the split works on the mini model

1. **Validate bit-identical** greedy token IDs vs eager (the correctness gate).
2. **Measure speedup** — the split means the projections + writes stay eager,
   so the graph covers less. But the attention + MLP + residual are still the
   bulk of the ~2000 launches/token.
3. **Generalize to the full 5-GPU model** (per-segment capture, eager
   inter-segment copies stay as-is).
4. **A/B at 8192** vs the 29.74 tok/s target.

---

## Key file references

**Shipped code (Step 1, active):**
- `exllamav3/modules/mla.py:34-50` — `_cache_seqlen_host` (the sync-free cs read)
- `exllamav3/modules/mla.py:~2319` — `forward_cache_latent` using `_cache_seqlen_host`

**Graph prototype code (Step 2, gated OFF by default):**
- `exllamav3/modules/mla.py:1487-1526` — `_decode_graph_enabled`,
  `_decode_graph_bucket`, `_ensure_decode_graph_T`, `_decode_graph_set_T`,
  `_decode_graph_latent` (the bucketed attention read + T-mask)
- `exllamav3/modules/mla.py:~2365-2370` — `decode_graph` flag check in
  `forward_cache_latent` (pads latent to W, sets T-mask)
- `exllamav3/modules/mla.py:~2448-2454` — T-mask application in the attention
  scores (`masked_fill` with `_decode_graph_T`)
- `exllamav3/model/model_ls.py:318-497` — `_forward_ls_graphed`,
  `_forward_ls_graph_core` (the segment-level graph capture/replay)

**Env flags:**
- `GLM_MLA_DECODE_GRAPH=1` — enables MLA attention bucketing (pad to W + mask)
- `GLM_DECODE_SEGMENT_GRAPH=1` — enables model_ls graph capture of the
  transformer-layer loop
- Both default OFF; independent so bucketing can be tested without the graph.

**Validation script:**
- `GLM/probe_decode_segment_graph.py` — eager vs graphed A/B on mini model

**Profiling script:**
- `GLM/profile_full_decode_dispatch.py` — full-model dispatch share profiler

**The sizing doc (the plan):**
- `GLM/HANDOVER_decode_graph_sizing.md` — the original D5 analysis

**Proven precedents to reuse:**
- `exllamav3/modules/mla.py:997` — `_b12x_decode_graphed` (capture pattern:
  pin device → side-stream warmup → capture stream → fixed-address inputs)
- `exllamav3/modules/mla.py:1780` — `_glm_indexer_tail_graphed` (length-bucketing
  pattern: one graph per power-of-2 W, mask stale rows)

---

## Mini model details (for prototyping)

- Path: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`
- 4 layers, 1 GPU (RTX PRO 6000 Blackwell), ~0.8s load
- Layer structure: Embedding + 3×TransformerBlock(GatedMLP) +
  1×TransformerBlock(BlockSparseMLP) + RMSNorm + lm_head
- `first_tb=1, last_tb=4` in `fwd_modules` (indices 1-4 are transformer layers)
- Decode at 4096 ctx: ~508 tok/s eager, ~571 tok/s graphed (but wrong output)

**Mini model is a SPEED fixture, NOT a correctness oracle** — its output is
nonsensical by design (truncated model), so token-ID divergence on the mini
model doesn't necessarily mean the full model would diverge. But bit-identical
greedy output on the mini model IS the correctness gate for the prototype.

---

## Full model fast-iterate command (the target to beat)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 8192 --n_warm 4 --n_meas 64 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --dense_only --single_seq_contig_latent_cache
```
Current target: **29.74 tok/s** (after the sync elimination).

**Hardware note:** `CUDA_VISIBLE_DEVICES=0,5,6,2,1` maps cuda:0/1/2/3/4 to
RTX PRO 6000, RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090 under PCI order.
