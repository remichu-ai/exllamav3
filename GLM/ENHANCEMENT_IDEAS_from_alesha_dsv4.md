# Enhancement Ideas — from alesha-pro DeepSeek-V4 llama.cpp fork

**Date:** 2026-07-08
**Source repo:** `https://github.com/alesha-pro/llama.cpp.git` (branch `ds4-longctx`)
**Local clone:** `/tmp/llama.cpp-alesha-pro`

## Evaluator decision — 2026-07-08

We decided to **explore only Idea 1 and Idea 3 first**:

1. **Idea 1: Per-Q-tile UNION dedup for prefill sparse gather** — relevant to our torch fallback `GLM_DSA_PREFILL_GATHER=1` path, especially at 64k/128k where non-b12x tail sparse prefill can become expensive. Expected gain is not the fork's full theoretical 4× end-to-end; likely modest-to-material only if profiling shows fallback gather is a meaningful TTFT slice.
2. **Idea 3: Constant-shape BF16 gather decode CUDA graph** — relevant because our promoted gather decode path is fixed-width after top-k selection but is currently excluded from `GLM_MLA_DECODE_GRAPH`. Expected gain is modest-to-medium at ≥32k, mainly from reducing launch/qsub overhead; it will not remove `lat_proj`, MoE, v-decompress, o_proj, or cross-GPU costs.

Implementation guidance for the next agent/session:

- Start with a focused profile at the target context before coding. For Idea 1, measure 64k/128k prefill split across `pf_idx`, fallback `pf_attn`/gather, b12x prefill, MoE, and pipeline waits. For Idea 3, measure ≥32k gather decode split across indexer, gather/attention, `lat_proj`, `v_decompress`, `o_proj`, and MoE.
- Use the fast-iterate rule: implement one candidate, run one quality-gated benchmark, compare against the current best setting, and log both prefill and decode in `GLM/experiment_result.md`.
- Do **not** implement Ideas 2/4/5/6/8 before these two. Idea 7 is defensive only and should be handled opportunistically if touching the relevant masked-score or graph/cache code.

**Purpose:** Catalogue ideas from the fork that are potentially applicable to our GLM-5.2 (GlmMoeDsa: 744B MoE + MLA + DSA + MTP) ExLlamaV3 stack, for evaluation by another agent. Each idea is written with: what the fork does, what we do now, the gap, the proposed enhancement, estimated effort/impact, and caveats.

> **IMPORTANT context for the evaluator:** Our stack is Python/PyTorch + CUDA
> extensions under `exllamav3/`. The fork is C++/CUDA (ggml). The *algorithms*
> transfer; the kernel code does not. All our DSA logic lives in
> `exllamav3/modules/mla.py`; the arch file `exllamav3/architecture/glm5_moe_dsa.py`
> only registers weights/dims. Read `GLM/README.md` and `AGENTS.md` first for
> project conventions, the cached-vs-recompute drift policy, and the accepted
> target prefill nondeterminism (do not gate on exact-logit equality).

---

## Why this fork is directly relevant

The fork implements the **exact architectural primitives GLM-5.2 uses**:
- **NSA/DSA sparse attention**: a lightweight "lightning indexer" head scores keys → top-k selection → sparse gather attention. This is our indexer.
- **MLA** (Multi-head Latent Attention): single-group KV, latent cache, V-as-view-of-K. Same as ours.
- **MTP** (Multi-Token Prediction / NextN): draft head. Same as ours.
- It runs the full DS-V4-Flash 284B on 4× RTX 3090 at 128–256K context — so the ideas are battle-tested on weak hardware (SM86), which matches our 3090 tail GPUs.

**Critically: the fork contains a `src/models/glm-dsa.cpp` skeleton** for GLM-5.2 (744B/A40B, 79 layers) that declares the same indexer tensors, MLA absorption, and NextN/MTP tensors as our model — but with the graph build stubbed out. The DSv3.2 model (`deepseek32.cpp:226-438`) is the cleanest reference forward for the NSA-style "indexer → top-k → mask edit" integration that GLM-5.2 follows.

### Fork architecture summary (two DSA styles)

| | Style A (DSv3.2 / GLM-5.2) — clean NSA | Style B (DSv4) — KV-compression |
|---|---|---|
| KV compression | none (indexer over full MLA cache) | softmax-pooled compressor, ratio=4, recurrent state |
| Top-k applied as | **mask edit** on MLA attention (set -inf except top-k) | **gather** of selected rows OR sparse-FA OR mask |
| GLM-5.2 uses | ✓ this style | ✗ not applicable |

**GLM-5.2 follows Style A.** Most of DSv4's compressor machinery (recurrent state, softmax pool, ratio-128 ring) does NOT apply to us. Focus on the parts that transfer: the indexer fusion, the gather decode, the sparse-FA union, the graph-replay discipline, and the MTP side-load pattern.

---

## Idea 1: Per-Q-tile UNION dedup for prefill sparse gather  ⭐ HIGH INTEREST

### What the fork does
The fork's sparse top-k FlashAttention (`fattn.cu`, `fattn-mma-f16.cuh`) has a **per-Q-tile union** path (`DSV4_FA_UNION=1`). The insight, measured via telemetry (`DSV4_UNION_STATS`):

> 8 adjacent query tokens' top-k lists **union to only 1.5–2.2× the size of a single token's list**, because adjacent queries select largely-overlapping KV blocks.

So instead of running 8 separate gathers (one per token, each fetching its own `n_top_k` rows), they:
1. Build one combined, deduplicated, address-sorted **union list** of ~2×`n_top_k` rows for an 8-query tile (via a GPU bitmap-mark → `__popc` compaction kernel, `fattn.cu:59-160`).
2. Build a **membership bitmap** `[cap, n_tiles]` — bit `j` set iff union-row `pos` is in query `j`'s own original list.
3. Run one FA tile of 8 queries (`ncols1=8`) over the union rows, forcing non-member rows to `-INF` per-query via the bitmap in the mask.
4. Result: ~4× gather efficiency (8 queries share ~2× gather instead of 8×`n_top_k`).

Cap = `3×n_top_k` rounded to 32 (generous given the 1.5–2.2× observed ratio). If any tile's union exceeds cap, the whole call falls back to per-token.

### What we do now
Our prefill sparse gather (`GLM_DSA_PREFILL_GATHER=1`, `mla.py:3099-3160, 3287-3316`) gathers **per query tile independently** — `gath = latent[sel_gather]` where `sel_gather = dsa_topk[qs:qe]` → `[qt, k, 576]`. Each query tile fetches its own `k` rows. No dedup across queries within the tile.

### The gap / proposed enhancement
Add a **per-query-tile union** to the prefill gather path:
1. For a query tile of `qt` queries each with `k_sel` selected positions, compute the union of their index lists → `u_idx [cap]` (sorted, deduped) + a membership structure.
2. Gather `latent[u_idx]` once → `[cap, 576]`.
3. Run the QK `bmm` over `[qt, H, cap]`, masking non-member positions to `-INF` per query via the membership bitmap.
4. Softmax + PV as before.

In PyTorch the union can be built with a scatter-bitset + `torch.unique` per tile, or a custom triton/torch-extension kernel mirroring the fork's bitmap approach.

### Estimated impact
Prefill gather at long context. If our `k_sel=2048` and union ratio is ~2×, a 8-query tile fetches ~4096 rows once instead of 8×2048=16384 rows → up to ~4× fewer scattered HBM reads. Prefill is dominated by this gather at 64k+ context (where `GLM_DSA_PREFILL_GATHER` matters), so this could materially help prefill TTFT.

### Effort
Medium. The union build is a new kernel (triton or torch extension). The membership masking adds complexity to the attention `bmm`. The cap/overflow-fallback logic must be robust.

### Caveats
- Our prefill is **dense by default** (`GLM_DSA_PREFILL_SPARSE` off); the gather path is opt-in. The win only matters if sparse prefill is promoted.
- Membership masking means the QK bmm runs over `cap` (potentially wider than `k_sel`) columns with some forced to `-INF` — the extra compute must be less than the gather savings. The fork found it worthwhile at 97K context.
- The fork requires `Q->ne[1] % 8 == 0` (whole tiles); ragged prompt tails fall back to per-token.

### Fork file references
- `fattn.cu:59-160` — `dsv4_topk_union_build_kernel` (bitmap-mark, popc compaction, membership bits)
- `fattn.cu:217-268` — host orchestration, overflow check, fallback
- `fattn-mma-f16.cuh:461-470` — membership bitmap forcing in mask load
- `fattn-common.cuh:22-30` — `fattn_perf_hints` struct (the index-list + membership layout)

---

## Idea 2: MLA V==K view — gather K once, reuse for V  ⭐ VERIFY FIRST

### What the fork does
Since MLA uses the **same latent tensor for K and V** (V is a view of K), the fork's sparse-FA kernel aliases V's pointer and stride to K's (`fattn-common.cuh:1076`, `fattn-mma-f16.cuh:1895, 1734, 1701`). Every top-k caller is hardwired `V_is_K_view=true`. The gathered K tile is reused for the V weighted-sum — **one scattered gather feeds both the QK and AV MMAs**. Only the tail of D beyond the K-covered extent triggers a separate V fetch (when DV > DKQ, which doesn't apply to our equal-dim case).

### What we do now
Our gather path (`mla.py:3173-3174`) does `latent = latent[sel]` → `[k_sel, 576]`, then uses this single gathered tensor for **both** the QK score and the PV weighted-sum (the latent's nope half serves as V). So **we likely already benefit** from V==K reuse implicitly — there's only one gather.

### The gap
Likely **none** for the gather path. This is more of a "confirm we're not double-gathering" check. Where it matters:
- The **b12x FP8 sparse decode** path (`forward_cache_latent_b12x`, `mla.py:1232-1298`) — verify the cute-DSL kernel isn't fetching FP8 rows twice (once for K, once for V).
- Any **triton/torch-extension sparse-FA kernel** we might write in the future (Idea 1's union gather) should be designed V-is-K-view from the start.

### Action
Audit the b12x sparse decode kernel to confirm single-gather. No action needed for the BF16 gather path.

### Fork file references
- `fattn-mma-f16.cuh:1895` — every top-k caller hardwires `V_is_K_view=true`
- `fattn-common.cuh:1076` — V pointer/stride aliased to K
- `fattn-mma-f16.cuh:1112, 941, 958` — V gather skipped where K already covers D

---

## Idea 3: Constant-shape gather decode → CUDA-graph replay  ⭐ HIGH INTEREST (if we want graph decode)

### What the fork does
Their decode gather path materializes the top-k rows into a **contiguous tensor** (`ggml_get_rows(cache, topk)`), concatenates with the local SWA window, giving a **constant `[n_raw + top_k]` attention width at any depth**. Combined with:
- **Depth-invariant masks** (`COMPRESS_FIXED`: fixed width `NC_FIXED`, rows beyond `n_comp_visible` masked to `-INF`; zero-initialized cache makes this safe).
- **Bucketed indexer-score width** (`DSV4_CS_BUCKET=2048`): score/argsort shape changes only every `bucket × ratio` tokens.
- **Per-token-varying data through input tensors** (positions, boundary flags, indices via `set_input`), never through structural view offsets.

Result: the decode graph's shape/topology is depth-invariant → CUDA graphs replay instead of recapturing → flat ~40 tok/s at all depths.

### What we do now
Our gather decode (`mla.py:3036-3180`) sets `attn_L = latent.shape[0] = k_sel` and gathers, but:
- **`gather_sparse` currently DISABLES the fused MLA path** (`use_fused_mla_attn` requires `not gather_sparse`, `mla.py:3211`).
- **`GLM_MLA_DECODE_GRAPH` is mutually exclusive with `mask_dsa`/`gather_sparse`** (`mla.py:3187-3188`).

So our gather decode falls to the plain `qsub`-loop matmul attention over `[k_sel, 576]`, with no CUDA graph. The attention width IS constant (`k_sel = min(2048, L)`), but the graph isn't captured.

### The gap / proposed enhancement
Make the gather decode path **CUDA-graphable**:
1. The gather output shape `[k_sel, 576]` is already constant (k_sel = 2048 once L ≥ 2048). The selection indices change per token but flow through a fixed-shape index buffer.
2. Capture the post-gather attention (QK bmm → softmax → PV bmm → o_proj) as a CUDA graph, with the gathered latent in a static buffer and the index buffer rewritten in place per token (like the fork's `set_rows` approach).
3. The indexer score+topk tail already has graph variants (`GLM_IDX_SCORE_GRAPH`, `GLM_IDX_TAIL_GRAPH`); the missing piece is graphing the **attention over gathered rows**.

The bucketing idea (`DSV4_CS_BUCKET`) could also apply to our indexer-score width if we ever graph that tail — currently `GLM_IDX_TAIL_GRAPH` buckets by `next_pow2(T)`, which changes more often than a fixed bucket would.

### Estimated impact
Our gather decode is ~20–25 tok/s (32k: 25.49, 64k: 18.92). The non-graph overhead (kernel launch, qsub loop) is part of why it's slower than dense decode (27.29 @16k). A graph could close some of that gap, especially at 64k+ where gather is the only option. The fork claims flat ~40 tok/s with graphs (on DSv4, different model, so not directly comparable).

### Effort
Medium-High. Requires: (a) static buffers for gathered latent + indices, (b) graph capture of the qsub attention loop, (c) handling the cross-GPU gather (the latent lives on a specific device in our TP setup). The fork notes the per-device `cudaFuncSetAttribute` for dynamic smem "breaks on the 2nd GPU of a `--split-mode` layer run" — a multi-GPU caveat directly relevant to us.

### Caveats
- Our gather decode already hits 18–25 tok/s **without** graphs. The win may be modest.
- `GLM_IDX_AMORTIZE` already reduces indexer cost; the remaining cost is the attention matmul itself, which a graph helps less with.
- The fork's constant-shape design required an **always-run compressor** (run every token, blend on boundary) to keep topology invariant — we don't have a compressor, but the analogy is "always gather, even if indices are reused" to keep the graph topology stable.

### Fork file references
- `deepseek4.cpp:2403-2414` — regime selection (const-shape vs topk-gather vs masked)
- `deepseek4.cpp:2850-2883` — gather decode (`ggml_get_rows` → concat → constant width)
- `deepseek4.cpp:2706-2717` — fixed cache view (zero-init makes rows beyond ncv safe)
- `deepseek4.cpp:197-216, 656-685` — COMPRESS_FIXED/BUCKET mask kinds + can_reuse
- `ggml-cuda.cu:4575-4640` — CUDA graph capture/replay decision (two-call warmup)
- `deepseek4.cpp:234-239` — scalar `[1]` inputs refreshed via `set_input` (POS_MOD, COMP_ROW, BOUNDARY_FLAG)

---

## Idea 4: Causal-skip early-out in the indexer kernel  ⭐ MEDIUM INTEREST

### What the fork does
The lightning indexer kernel (`lightning-indexer.cu:51-63`) has a **causal skip** (`DSV4_IDX_SKIP`): for a query at position `pos`, the visible compressed-key horizon is `n_visible = (pos+1)/ratio`. If an entire KV-score block (32 rows) is beyond this horizon, the kernel **writes zeros and exits before loading any K or doing any MMA**. The mask later turns those zeros into `-INF`. This skips the K-load + MMA for causally-invisible blocks.

### What we do now
Our indexer kernels (`glm_idx.cu`, `glm_idx.cuh`) compute scores for all `T` cache slots, then apply a causal mask (`index_scores.masked_fill(arange(T) > positions, -inf)`, `mla.py:2889-2890`). No early-out for causally-invisible blocks. The causal masking happens after the full score computation.

### The gap / proposed enhancement
Add a causal-skip early-out to our prefill indexer kernels (`glm_idx_prefill_score`): for query tile `qs:qe`, blocks of key positions beyond `qe` (the deepest query in the tile) can be zeroed and skipped. This saves the K-load + dot-product for the upper-triangular (causally masked) region.

### Estimated impact
For prefill at long context, the causal region is ~half the `[s × T]` score matrix (upper triangle). Skipping it could ~2× the indexer throughput. However:
- Our streaming top-k path (`GLM_IDX_PREFILL_KEY_TILE`) already bounds memory; the compute saving depends on whether the indexer is prefill-bottleneck.
- Our `glm_idx_prefill_score` kernel already processes per-block; adding the early-out is cheap.

### Effort
Low. It's a conditional write-zeros-and-return at the top of each key-position block in the kernel, keyed on the query tile's max position vs the block's key range.

### Caveats
- We don't have a "compress ratio" (GLM is Style A, no compression). The causal horizon is simply `query_position` — a key at position `> query_pos` is invisible. The skip condition is: if the entire key block is `> max(query_positions_in_tile)`, zero and skip.
- The decode indexer kernel (`glm_idx_score`, one block per key slot, single query) has a trivial causal mask (position `pos` sees keys `0..pos`); a skip is less impactful there since it's already O(T) for one query.

### Fork file references
- `lightning-indexer.cu:51-63` — causal skip in WMMA kernel (base)
- `lightning-indexer.cu:295-310` — causal skip in q-tiled kernel (judges by deepest query in tile)
- `lightning-indexer.cu:780-782` — host reads skip params from op_params

---

## Idea 5: Q-tiled indexer kernel for deep-context prefill  ⭐ MEDIUM INTEREST

### What the fork does
The base lightning indexer kernel does `grid = (n_kv_blocks, n_batch, n_stream)` — one block per (32 KV-rows, **single query token**), so **K is reloaded once per query token**. At deep context (200K+), the compressed-K no longer fits in L2, so the per-query K reload becomes HBM-bandwidth-bound.

The **q-tiled variant** (`DSV4_IDX_QTILE`, `lightning-indexer.cu:254-440`) scores a **tile of 16 query tokens** against 32 KV rows in one block — K is loaded to shared memory once per 16-query tile. Grid becomes `(n_kv_blocks, num_q_tiles, n_stream)`. Uses dynamic shared memory (~65 KB, exceeding the 48 KB static limit). Only engaged when `n_batch >= 16` (prefill chunks, never decode).

### What we do now
Our prefill indexer has two paths:
- **Torch query-tiled** (`GLM_IDX_PREFILL_QUERY_TILE`, `_glm_indexer_prefill_score_tiled`, `mla.py:2407-2446`): processes `[tile, nH, T]` per query tile in torch — materializes the per-tile intermediate.
- **Streaming top-k** (`GLM_IDX_PREFILL_KEY_TILE`, `_glm_indexer_prefill_topk_streamed`, `mla.py:2448-2512`): streams over key chunks, keeps running top-k — bounds memory to `[q_tile × nH × k_tile]`.
- **Fused prefill score kernel** (`GLM_IDX_PREFILL_SCORE_KERNEL`, `glm_idx.cu:145+`): writes `[s, T]` directly, no `[s, nH, T]` intermediate.

### The gap / proposed enhancement
Check whether our fused prefill score kernel reloads K per query (like the fork's base kernel) or amortizes over query tiles. If it reloads per query, a q-tiled variant (load K once per 16-query tile into shared memory) could help at 64k+ context where the indexer K-cache exceeds L2.

### Estimated impact
At 64k+ context, prefill indexer scoring is part of the TTFT. If K-reload is the bottleneck (HBM-bound), q-tiling could give a meaningful speedup. The fork ties it to "200K+ depths" where L2 eviction makes per-query reload HBM-bound. Our context targets are 16k–128k; the win may be smaller unless the indexer K-cache (128-dim × T) exceeds L2.

For reference: indexer K-cache is 128-dim × T × 2 bytes (BF16) = 256 bytes/position. At 64k that's ~16 MB, at 128k ~32 MB. RTX 6000 Pro L2 is ~96 MB, so the indexer K-cache fits in L2 up to ~390k context. **The q-tile win likely only matters beyond our current targets**, unless the MLA latent cache (576-dim × T, competing for L2) evicts it.

### Effort
Medium (if needed). Would be a new kernel variant or a modification to `glm_idx_prefill_score` with a query-tile loop and shared-memory K staging. The dynamic-smem opt-in has a per-device caveat (the fork notes it "breaks on the 2nd GPU").

### Caveats
- Measure first: is the prefill indexer actually K-bandwidth-bound at our target contexts? If it's compute-bound or latent-cache-bound, q-tiling won't help.
- Our L2 is large (96 MB on 6000 Pro); the fork's 3090s have 6 MB L2, so they hit the L2-eviction wall much earlier. Our crossover may be far beyond 128k.

### Fork file references
- `lightning-indexer.cu:244-440` — q-tiled kernel (Q_TILE=16, dynamic smem ~65 KB)
- `lightning-indexer.cu:828-856` — host dispatch (engaged when `idx_qtile && n_batch >= 16`)
- `lightning-indexer.cu:847-854` — per-device `cudaFuncSetAttribute` for dynamic smem

---

## Idea 6: fp16-accumulator for indexer scoring  ⭐ LOW-MEDIUM INTEREST

### What the fork does
The lightning indexer has an `DSV4_IDX_F16ACC` variant (`lightning-indexer.cu:873-895`) that uses **fp16 MMA accumulators** instead of fp32. Justification: "the indexer only ranks blocks" — its output feeds `argsort_top_k`, so modest per-element precision loss rarely changes the ranking. The cross-warp reduction stays fp32, bounding the precision loss. fp16 accumulate is ~2× the tensor-core throughput.

### What we do now
Our indexer kernels (`glm_idx.cu`) accumulate in FP32. The indexer dims are `nH=32, hd=128`; the dot products are `q · k` over 128 elements.

### The gap / proposed enhancement
If indexer scoring is tensor-core-bound (on SM120/SM100 cards), an fp16-accumulate variant could ~2× throughput. The ranking (top-k selection) is robust to small per-score perturbations since the selection is threshold-based.

### Estimated impact
Low-Medium. Our indexer is likely not the dominant bottleneck (attention gather is). And our drift policy (AGENTS.md) says indexer outputs are ranking-gateable, so fp16-acc precision loss is acceptable IF the top-k set is stable.

### Effort
Low-Medium. Template variant of the score kernel with `half` accumulator. Must validate top-k set stability (same selected positions) before promoting.

### Caveats
- **Must validate**: does fp16-acc change the top-k selected set? If positions shift, downstream attention changes. Gate on top-k overlap, not exact score equality (per our drift policy).
- Only worthwhile if the indexer is actually TC-bound. On SM86 (3090s), fp16 TC throughput is already the fast path; on SM120 (6000 Pro), the gain depends on kernel occupancy.

### Fork file references
- `lightning-indexer.cu:146-148` — `acc_t` conditional on `DSV4_IDX_F16ACC`
- `lightning-indexer.cu:873-895` — env-gated dispatch + template instantiation

---

## Idea 7: Correctness traps to proactively defend against  ⚠️ DEFENSIVE

These are two bugs the fork hit that are directly relevant to our masked-attention + multi-GPU setup. We should verify we don't have them and add guards.

### 7a. `0 * (-INF) = NaN` in masked-attention blends

**The bug:** The fork's boundary-blend computed `(1-flag) * score_state` where `score_state` carries `-INF` sentinels for empty slots. At a boundary (`flag=1`), this evaluates `0 * (-INF) = NaN` (IEEE-754), which propagated through softmax → degenerate `<<<<` output.

**The fix:** Clamp sentinel `-INF` values to a large finite value (`-3e4`) before any blend/multiply. Softmax treats `-3e4` identically to `-INF` (weight ≈ 0), but `0 * (-3e4) = 0` (not NaN).

**Our relevance:** Any path that multiplies a masked attention score tensor by a weight could hit this. Check:
- Our gather prefill path re-applies causality: `sel > query_pos → -inf` (`mla.py:3306-3308`). If this masked tensor is ever multiplied by a weight before softmax, we'd get NaN.
- The MTP target-verify path (`glm_mla_attn_target_verify`) — verify it doesn't blend masked scores.

**Action:** Audit masked-score multiplication sites. If any exist, clamp to `-3e4` first. Add a NaN check in the gather path as a defensive guard.

**Fork reference:** `deepseek4.cpp:1486-1500` (the fix), commit `3fc3372fd`.

### 7b. Store→read RAW race under multi-GPU

**The bug:** When a cache store runs every token (for graph-replay stability) via `set_rows`/`cpy`, and the multi-GPU routing follows the **source device**, the store can race the subsequent read on a different device → garbage without an explicit dependency edge.

**The fix:** Thread the post-store tensor into the read as an explicit dependency edge (`dsv4_store_cache_rows` returns the post-store cache tensor, used as input to the read, `deepseek4.cpp:891-900`).

**Our relevance:** Our TP setup splits layers across GPUs. The indexer K-cache append (`_glm_indexer_cache_update`, `mla.py:2083-2118`) and the latent cache write happen on specific devices. If a store and read cross device boundaries without a sync, we could get stale data.

**Action:** Verify the cache-write → attention-read path has proper cross-device synchronization (we likely do via ExLlamaV3's existing TP sync, but worth confirming for the indexer K-cache specifically).

**Fork reference:** `deepseek4.cpp:891-900` (store→read dependency edge).

### 7c. Silent stale-view bug (constant-shape masks)

**The bug:** The fork's `COMPRESS_FIXED` mask had a `can_reuse` that silently reused a fixed-width cache view after the actual visible width outgrew it — missing the newest rows until the next periodic rebuild.

**The fix:** Force `want_n0 = -1` (rebuild) when `n_comp_visible > fixed_width`, instead of silently reusing (`deepseek4.cpp:671-673`).

**Our relevance:** If we implement constant-shape decode (Idea 3) or any fixed-width cache view, this class of bug applies. The lesson: any "fixed view" must invalidate when the true width exceeds the fixed width.

**Fork reference:** `deepseek4.cpp:671-673`.

---

## Idea 8: MTP side-load + in-graph draft patterns  ℹ️ REFERENCE (limited transfer)

### What the fork does
- **Side-load** the MTP head from a separate GGUF into a private device buffer (`dsv4_mtp_get`, `deepseek4.cpp:1984-2064`) — clean pattern for bolting a draft head onto an already-loaded model.
- **Dual-outcome drafts**: draft for BOTH accept/reject outcomes in one graph (since the verify decode batches `[accepted @ pos, draft @ pos+1]`), using strict-`<` position masking so rejected-draft stale KV is invisible.
- **Recurrent-state shadow/rollback**: save/restore the compressor's recurrent state around boundary-crossing verifies.
- **Server bypass**: a dedicated `COMMON_SPECULATIVE_TYPE_DSV4_MTP` that skips per-round full-state checkpoints, using custom rollback (drop rejected KV rows + rewind position marker) instead.

### What we do now
Our MTP uses **draft-only-verify** (`iterate_mtp_draft_only_verify_gen`): each draft is verified with a sequential single-token target forward. We explicitly AVOID the seqlen>1 verifier window (batched `[accepted, draft]`) because MLA decode fast paths are seqlen==1-only. This is documented in AGENTS.md as a deliberate, hardened decision.

### The gap
**Intentionally none for the in-graph verify.** The fork's dual-outcome approach relies on the exact seqlen>1 window we've deemed unsafe for GLM MLA. Our draft-only-verify is the correct path for our architecture.

**Transferable ideas:**
- The **side-load pattern** is clean if we ever need to load the MTP head separately (we currently load it as part of the model).
- The **recurrent-state shadow** concept is N/A (we have no compressor recurrent state).
- The **custom rollback bypass** is interesting but our rollback is simpler (no compressor boundaries to worry about).

### Caveats
Do NOT adopt the dual-outcome/seqlen>1 verify for GLM MLA. AGENTS.md is explicit: "Never use the generic `[current, draft...]` seqlen>1 verifier window for GLM."

### Fork file references
- `deepseek4.cpp:1984-2064` — MTP side-load
- `deepseek4.cpp:3282-3516` — dual-outcome drafts
- `deepseek4.cpp:3603-3654` — recurrent-state shadow
- `common/speculative.cpp:828-931` — process/draft callbacks

---

## Priority summary for evaluation

| Idea | Interest | Effort | Expected win | Risk |
|---|---|---|---|---|
| **1. Per-Q-tile union gather (prefill)** | ⭐ **EXPLORE FIRST** | Medium | Potential prefill gain at 64k/128k if fallback gather is a significant TTFT slice | Must profile; b12x prefill and MoE may dominate |
| **3. Constant-shape gather decode → graph** | ⭐ **EXPLORE FIRST** | Med-High | Potential decode gain at ≥32k by graphing fixed-width BF16 gather attention | Multi-GPU graph capture/cache-state complexity |
| **7. Correctness traps (defensive)** | ⚠️ Opportunistic | Low | Prevent NaN/stale-view bugs while touching paths | No speed gain |
| **2. V==K view reuse** | DONE/VERIFY | Low | Already true in our BF16 gather path | Only audit b12x if needed |
| **4. Causal-skip indexer early-out** | LOW | Low | Limited under chunked prefill; fused prefill kernel already skips future keys | Do not prioritize before 1/3 |
| **5. Q-tiled indexer for deep ctx** | LOW | Medium | Mostly covered by current tiled/streamed torch path | Revisit only if indexer dominates at 128k+ |
| **6. fp16-acc indexer** | LOW-MED | Low-Med | Possible local indexer speedup | Needs top-k stability validation |
| **8. MTP patterns** | ℹ️ REF | — | N/A; current full-MoE draft MTP is not a speed win | Do NOT adopt seqlen>1 verify |

### Recommended first steps (for the implementing agent)
1. **Profile first, then code.** For Idea 1, use 64k/128k and confirm fallback gather/attention is large enough to matter versus b12x prefill, MoE, indexer, and pipeline waits.
2. **Prototype only one idea at a time.** If Idea 1 profiles well, implement per-Q-tile union/dedup inside the existing `gather_prefill` branch without changing b12x behavior.
3. For Idea 3, prototype graph capture around the fixed-shape BF16 gather decode path only after measuring gather decode overhead at ≥32k.
4. Run one quality-gated fast-iterate benchmark per candidate and update `GLM/experiment_result.md` with both prefill and decode numbers.

---

## Appendix: Fork repo navigation

Key files in `/tmp/llama.cpp-alesha-pro`:
- `src/models/deepseek4.cpp` — DSv4 model (KV-compression style; richest optimization set)
- `src/models/deepseek32.cpp:226-438` — DSv3.2 model (**cleanest NSA/DSA reference for GLM-5.2**)
- `src/models/glm-dsa.cpp` — GLM-5.2 skeleton (tensor declarations only, graph build stubbed)
- `ggml/src/ggml-cuda/lightning-indexer.cu` — indexer kernels (WMMA, q-tiled, fp16-acc, causal-skip)
- `ggml/src/ggml-cuda/fattn.cu` + `fattn-mma-f16.cuh` — sparse top-k FA (union, cp.async, V==K)
- `ggml/src/ggml-cuda/ggml-cuda.cu:4575-4640` — CUDA graph capture/replay
- `ggml/src/ggml.c:6276-6306` — `ggml_lightning_indexer` op constructor
- `ggml/src/ggml-cpu/ops.cpp:11821-11890` — CPU reference (clearest math statement)
- `src/llama-memory-hybrid-iswa.cpp` — hybrid KV cache (DSv4 compressed cache; N/A for GLM Style A)
- `examples/ds4-mtp-spec/` + `examples/ds4-mtp-accept/` — MTP offline tools
- `common/speculative.cpp:828-931` — MTP process/draft callbacks

Relevant commits (from `git log`):
- `6ef6c01e4` — fused lightning-indexer kills 4GB blob
- `840610eb6` — sparse top-k FA for NSA prompt chunks
- `f0cc2563f` — reuse gathered K tiles for V (MLA V==K)
- `b1ed25cc9` — cp.async gather loads on full tiles
- `efcb13304` — per-Q-tile UNION lists
- `842e67455` — top-k GATHER decode
- `22f1fae3d` — constant-shape FAST decode
- `3fc3372fd` — fix NaN from blend 0*(-INF)
- `3be74cf7a` — causal skip, fp16-acc, q-tiled variants
