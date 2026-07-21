# SIZING: Per-segment CUDA-graph for decode (idea D5)

**Date:** 2026-07-03
**Branch:** `glm5.2-phase1`
**Origin:** D2 "cut the other overhead" investigation, which found that the real
decode bottleneck is **per-launch CPU dispatch overhead**, not removable glue.

This doc sizes up a **decode-wide CUDA graph** (captured per segment) as the
recommended next decode optimization, ahead of D1 (GEMV). It states what is
*measured* vs *hypothesis* so the implementation session doesn't re-derive
facts.

---

## 0. Why this superseded D2

The D2 investigation re-profiled the **production latent path**
(`GLM_MLA_MODE=latent`, the path the 25.28 tok/s target actually uses) and found
the handover's "22% other / removable glue" picture was measured on the **wrong
code path** (decompressed `flash_attn_splitkv`, which is not what we benchmark).
On the real latent path:

- The "other" bucket is **not** removable copies/casts. It is the latent
  attention math itself (`lat_proj`, `pf_attn`, `pf_vdec`, `pf_oproj`). Genuinely
  removable glue (copy/cast/memcpy) is ~5.5% of device time.
- The two obvious D2 fusions were **already tried**: RoPE fusion (reverted, no
  win) and `GLM_FUSED_MLA_ATTN` (correct but slower, gated OFF). Both confirm the
  problem is launch overhead, not kernel-internal math.
- The decode is **launch-overhead-bound**: on the mini model the GPU sits idle
  ~55% of the per-token wall window while the CPU dispatches ~128 kernel/memcpy
  launches per token (profiler-event calls excluded — those are an artifact of
  `GLM_PROFILE_REGIONS=1` and absent from the real benchmark).

A CUDA graph collapses the entire per-token launch sequence into one replay.
There is a **proven precedent on this exact codebase**: the b12x MLA decode path
is already CUDA-graphed and got **2.7× per-call** (`_b12x_decode_graphed`,
`mla.py:997`, bit-identical verified). The dense latent path has no equivalent
graph today. That is the gap this idea fills.

---

## 1. Measured facts (mini model, single Blackwell, 4 layers, 4096 ctx, 31 tok)

Source: `GLM/profile_quant_dequant.py` re-run with production latent env flags
(`GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=0 GLM_DSA_SPARSE=0
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1`).
Trace: `GLM/logs/quant_decode_latent_trace.json`.

### 1a. CPU dispatch vs GPU work (the core number)

| | per token | share of wall |
|---|---|---|
| CPU dispatch | **3.68 ms** | ~69% |
| GPU device time | **1.66 ms** | ~31% |
| **GPU idle during dispatch** | | **~55%** |

The GPU finishes its work and then waits for the CPU to enqueue the next token's
kernels. This is the signature of launch-overhead-bound decode.

### 1b. Launches per token (inherent, profiler-events excluded)

| CUDA API | calls/tok |
|---|---|
| `cudaLaunchKernel` | 86 |
| `cudaLaunchCooperativeKernel` | 21 |
| `cudaMemcpyAsync` | 21 |
| `cudaGraphLaunch` (existing b12x/idx graphs) | 4 |
| **total inherent dispatch** | **~132/token** |

> Note: the profiler also showed ~150 `cudaEventRecordWithFlags`/token, but those
> are the `_region` profiler's start/end events and **only exist when
> `GLM_PROFILE_REGIONS=1`**. The real benchmark does not set that flag, so they
> are not part of the overhead to beat.

### 1c. Where the GPU time goes (latent path, device-time shares)

| region | ms/tok | per-layer µs | what it is |
|---|---|---|---|
| `lat_proj` (q_a/q_b/kv_a proj + norms + q_abs einsum) | 1.40 | 351 | math |
| `pf_attn` (chunked torch matmul + softmax) | 0.36 | 91 | math |
| `pf_vdec` (pv @ wv_b einsum) | 0.37 | 93 | math |
| `pf_oproj` | 0.23 | 58 | math |
| `lat.rope` | 0.34 | 84 | math |
| exl3_gemm (fused dequant+GEMM) | 0.97 | — | math |
| exl3_mgemm (MoE) | 0.30 | — | math |

Nothing here is a removable no-op. The win must come from collapsing the
**launches**, not from removing work inside them.

---

## 2. Structure: what one decode token does (and what's graphable)

Code path per token: `generator.iterate()` → `model.forward()` →
`forward_segmented()` (`model_segmented.py:506`) → loops over 4 `ls` segments →
`forward_ls()` (`model_ls.py:318`) → per-layer `module.forward()` →
`attn.forward` (`forward_cache_latent`, `mla.py:2250`) + `mlp.forward`.

### 2a. The placement is layer-split, NOT tensor-parallel

**This is the key enabler.** The production YAML
(`GLM/glm5_2_placement_5gpu.yaml`) uses `kind: ls` segments exclusively:

```
segment 0  cuda:0 (RTX PRO 6000)  layers [0,27)    27 layers + embed prolog
segment 1  cuda:1 (RTX PRO 6000)  layers [27,60)   33 layers
segment 2  cuda:2 (RTX 5090)      layers [60,70)   10 layers
segment 3  cuda:3 (RTX 4090)      layers [70,78)   8 layers + norm + lm_head
```

- **No NCCL/`all_reduce` collectives inside an `ls` segment.** The `tp_reduce`
  all-reduces in `transformer.py:498` / `mla.py:780` / `block_sparse_mlp.py:1197`
  only fire for `kind: tp` segments. The production config has none.
- Each segment is a **single GPU running a pure sequence of CUDA kernels** for
  its layer range. Inter-segment handoff is a CPU-mediated shared-memory copy
  (`producer.send(result.cpu())` → `consumer.recv(cuda=True)`), which stays
  outside any per-segment graph.

→ **The graphable unit is one segment's `forward_ls`.** No collectives, no
cross-device ops, no Python control flow that depends on tensor values (within a
fixed sequence length bucket — see 2c).

### 2b. What is T-dependent (the one real complication)

A decode token's tensor **shapes** depend on the running context length T (= the
number of cached KV rows). In `forward_cache_latent` the T-dependent piece is the
attention:

- `latent` read returns `[:L]` where `L = cs + 1` grows each token.
- `scores = matmul(Qh, lt)` → `[H, 1, L]` (L grows).
- `softmax(scores)` over L.
- `matmul(attn, V)` over L.

Everything else (the projections, q_abs einsum, RoPE, v_dec einsum, o_proj, the
whole MoE/MLP) is **shape-stationary** at seqlen=1 — its shapes depend only on
hidden/-head dims and expert counts, which are constant for the whole decode.

CUDA graphs require fixed shapes. So a single graph can't cover a growing L
indefinitely. Two ways to handle it (the b12x path already solved this — see §3):

1. **Length-bucketing** (what the indexer tail graph does, `mla.py:1780`): one
   graph per power-of-2 bucket `W = next_pow2(max(T, topk))`. The cache is padded
   to width W; stale rows ≥ T are masked to `-inf` in the softmax so they never
   affect output. Replay the bucket-appropriate graph each token. Number of
   buckets is small (e.g. for 8k ctx: buckets 1,2,4,…,8192 = ~13 graphs/segment).
   Capture cost is one-time per bucket.

2. **T read from a device pointer inside the kernel** (what the fused
   `glm_idx_score` kernel does, `mla.py` `_glm_indexer_score_kernel`): the graph
   shape is fixed at max capacity, and a `[1] int32` device tensor holds the live
   T, read in-kernel so the same graph is valid for any T ≤ capacity. This avoids
   bucketing entirely but needs a custom attention kernel that reads T from a
   pointer — i.e. it pairs naturally with the existing `GLM_FUSED_MLA_ATTN`
   kernel path, not plain torch matmul.

**Implication:** the cleanest first cut is (1) length-bucketing over the
shape-stationary projections + the attention, exactly mirroring the proven
`_idx_tail_graphs` pattern.

### 2c. What is NOT graphable as-is (must be excluded or pre-resolved)

- The Python `cs == 0` fresh-sequence reset (`mla.py:2303`) — only fires on the
  first token of a sequence; skip graphing the very first decode token.
- The DSA indexer path (`_glm_dsa_topk`) — already separately graphed for sparse
  decode; for **dense** decode (the 25.28 target) it's off entirely, so no issue.
- The `prepare_for_device` cross-segment copy — stays between segment graphs.
- `lm_head`/argmax on the last segment — shape-stationary; graphable, but it's a
  `cudaMemcpyAsync DtoH` for the sampled token id; handle as the graph's exit.

---

## 3. The b12x precedent (why 2.7× is a credible anchor)

`_b12x_decode_graphed` (`mla.py:997`) already graphs one layer's b12x MLA decode
(grid + merge custom ops). Documented result: **bit-identical + 2.7× per-call**
(`GLM/probe_b12x_graph_capture.py`). The mechanism it targets is exactly the one
in play here:

> "the dominant per-layer decode cost is ~376 us/layer of CPU dispatch INSIDE the
> b12x custom ops (cute-DSL from_dlpack + arg build), which Python memoization
> cannot touch. A graph captures the whole launch sequence once and replays it."

The dense latent path has the same disease (CPU dispatch of many small torch ops
per layer) but no graph cure yet. The 2.7× is a **per-call** number on a subset
of one layer's work, so it is an *upper* anchor for a full-segment graph, not a
guarantee — see the honest ranges in §5.

The b12x capture also established the **correct capture pattern** this effort
should reuse:
- pin the device explicitly (`with torch.cuda.device(dev):`) — graph capture
  doesn't inherit the caller's device context;
- warm up on a side stream (JIT/cublas algo selection) before capture;
- capture on a dedicated capture stream;
- hold per-token-varying inputs at fixed addresses (copy in before replay).

---

## 4. Ceiling math (unreachable, sets the bound)

If the CPU dispatch overhead vanished entirely and decode became pure GPU work:
- mini model: 3.68 ms → 1.66 ms = **2.2×** (≈ 1.66/3.68 of wall).
- That is the absolute upper bound on a graph win. Real graphs have replay cost
  (~few µs) and can't eliminate *all* dispatch (the inter-segment copies, the
  sampler copy, unavoidable synchronizations remain). So expect materially less.

---

## 5. Realistic estimate (honest ranges)

The win fraction depends on how much of the wall is dispatch (measured ~69% on
the mini model) and how much of that a per-segment graph removes. Two scenarios:

| scenario | dispatch removed | mini-model speedup | 8192 full-model tok/s (from 25.28) |
|---|---|---|---|
| Conservative (segment graphs, length-bucketed attn; inter-segment copy + sampler stay eager; ~40% of dispatch removed) | ~0.40 × 0.69 = 0.28 of wall | 1.39× | ~35 |
| **Expected** (segment graphs capture the bulk of per-layer launches; ~60% of dispatch removed) | ~0.60 × 0.69 = 0.41 of wall | **1.7×** | **~43** |
| Aggressive (also graph the attention via the fused kernel w/ device-T pointer, removing bucketing overhead; ~75% removed) | ~0.75 × 0.69 = 0.52 of wall | 2.1× | ~53 |

**Caveats (state explicitly, do not overclaim):**
- The 69%-dispatch figure is **measured on the mini model (4 layers, 1 GPU)**.
  The full model has 78 layers across 4 segments with inter-segment CPU copies.
  Those copies are dispatch overhead too, but they are **not** removable by a
  per-segment graph (they sit between graphs). So the full-model dispatch share
  may be *higher* (more layers, more amortized launches) — which would make a
  graph *more* valuable — but the non-graphable inter-segment fraction is also
  higher, which trims the realized gain. **Net direction is uncertain until
  measured on the full model.**
- The b12x 2.7× is per-call on a kernel subset, not a full decode step. Do not
  treat 2.7× as the expected step-level win.
- The estimate above is the **recommended target to validate empirically**, not
  a promise.

**Bottom line:** the expected case lands **~1.5–1.8× on decode**, i.e.
**~38–45 tok/s at 8192** from 25.28. That is substantially better than the D1
(GEMV) ceiling of ~1.15–1.25×, and it targets the mechanism the prior failed D2
fusions already pointed at. This is why it is recommended ahead of D1.

---

## 6. Why this beats D1 (GEMV) for the next effort

| | D1 GEMV | **D5 per-segment graph (this)** |
|---|---|---|
| targets | exl3_gemm kernels (26.7% of device time on the real path) | the CPU dispatch gap (the ~69% of wall the GPU is idle) |
| realistic upside | ~1.15–1.25× (GEMM is only 27% on the latent path; BW roofline caps ~2× on that 27%) | ~1.5–1.8× |
| precedent on this codebase | none (dead `exl3_gemv` kernel, unverified) | **2.7× proven** on the b12x decode graph (same disease, same cure) |
| risk | medium (CUDA template instantiation + autotune + the dead kernel may be unmaintainable) | medium (graph capture plumbing, but the pattern is already proven in `_b12x_decode_graphed`) |
| full-model dilution | high (GEMM share shrinks under TP/pipeline overhead) | lower (dispatch overhead scales with layer count, which is larger on the full model) |

D1 is still worth doing *eventually* (it's a real occupancy win on the GEMM
itself), but it is the wrong **next** move: its ceiling is lower and it doesn't
address the dominant bottleneck. Graph first; revisit GEMV after.

---

## 7. Recommended implementation plan

### Scope for the first cut (minimize risk, prove the win)
- Target: **dense BF16 latent decode, single sequence, seqlen==1** (the exact
  25.28 tok/s path). No DSA, no b12x (those are already separately graphed).
- Unit of capture: **one `ls` segment's `forward_ls`**.
- Handle growing L via **length-bucketing** (reuse the `_idx_tail_graphs`
  pattern: one graph per power-of-2 width W, mask stale rows to -inf).
- Keep inter-segment copies and the sampler **outside** the graphs.

### Steps
1. **Measure full-model dispatch share first** (de-risk the estimate). Run the
   decode bench under `torch.profiler` on the 5-GPU config and report
   `Self CPU` (dispatch) vs `Self CUDA` (device) per token. If dispatch is
   <40% of wall on the full model, downscope the expected win accordingly
   before investing in capture plumbing.
2. **Prototype a single-segment graph** on the mini model (1 segment, no
   pipeline). Capture `forward_ls` for one length bucket; verify bit-identical
   greedy output vs eager. Measure the per-token speedup. This is the fastest
   go/no-go signal and reuses the b12x capture scaffolding.
3. **Add length-bucketing** for the attention (mask stale rows ≥ T to -inf;
   confirm softmax correctness at bucket boundaries). Validate bit-identical
   output across a token stream that crosses buckets.
4. **Generalize to 4 segments** in the full model: capture per segment, keep
   the shared-memory inter-segment copy eager between replays.
5. **A/B on the full model** at the 8192 fast-iterate setting vs 25.28 tok/s.
   Only update the target if greedy output is bit-identical (token IDs match).

### Fast-iterate validation command (from AGENTS.md)
```bash
# Same env + GPU config as the decode target, just add the new graph flag(s).
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DECODE_SEGMENT_GRAPH=1 \   # <-- the new gate this effort adds
python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 8192 --n_warm 4 --n_meas 64 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --dense_only --single_seq_contig_latent_cache
```

### Correctness gate (mandatory)
Greedy token IDs over the measured window must be **bit-identical** to the eager
path. CUDA-graph replays must not change numerics. If any token diverges, the
graph is wrong (stale input, wrong bucket, ungraphed side effect) — do not ship
a speed win that changes output.

---

## 8. Key file references

Decode path:
- `exllamav3/model/model_segmented.py:506` — `forward_segmented` (segment loop)
- `exllamav3/model/model_ls.py:318` — `forward_ls` (per-segment layer loop; the
  graphable unit)
- `exllamav3/modules/transformer.py:484` — `ParallelDecoderBlock.forward`
- `exllamav3/modules/mla.py:2250` — `forward_cache_latent` (T-dependent attention)
- `exllamav3/modules/mla.py:997` — `_b12x_decode_graphed` (the proven precedent
  + the capture pattern to reuse)
- `exllamav3/modules/mla.py:1780` — `_glm_indexer_tail_graphed` (length-bucketing
  precedent)

Placement (confirms `ls`, no collectives): `GLM/glm5_2_placement_5gpu.yaml`

Profiling evidence:
- `GLM/logs/quant_decode_latent_trace.json` — production-path trace (this sizing)
- `GLM/profile_quant_dequant.py` — profiler harness (re-run with latent env)

Prior D2 work (already tried, both point at launch overhead as the real issue):
- `GLM/experiment_result.md` 2026-07-01 — RoPE fusion (reverted) +
  `GLM_FUSED_MLA_ATTN` (correct but slower, gated OFF)
