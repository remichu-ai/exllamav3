# GLM-5.2 Phase 3, Step 3 — Sparse b12x decode profiling handover

**Branch:** `glm5.2-phase1`. **Worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.
**Env:** `exl_glm` = `/home/remichu/miniconda3/envs/exl_glm/bin/python` (CUDA 13.2 / torch 2.12.1+cu132).
**GPUs (SM120):** `0,3` = RTX PRO 6000 Blackwell (96 GB), `4` = RTX 5090 (32 GB).
Non-SM120 (dense-debug only, CANNOT run the sparse kernel): `1` (3090/SM86), `2` (4090/SM89).
**Every GPU run:** `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
and `PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.
**Note:** `CUDA_VISIBLE_DEVICES=0,3,4` remaps to log-reported `devices [0,1,2]` — these are
phys 0/3/4, all SM120 (correct). Do NOT run sparse on GPUs 1/2 (SM<120 -> silent dense fallback).

> **GOAL CONTEXT (user, 2026-06-25): long context is the real target — sparse's flat cost is what makes hundreds-of-k context viable, so this optimization arc is worth pursuing even though sparse won't beat dense at ≤16k.** The crossover is somewhere ~100k+; getting sparse as cheap as possible per token is the point.
>
> **STATUS — where we are (2026-06-26):** FOUR fixed-cost wins are DONE + validated (all bit-identical):
> 1. `_pack_mla_kv` vectorization -> lat_pack 397->152 us/layer.
> 2. b12x CUDA-graph (`GLM_B12X_DECODE_GRAPH=1`) -> b12x_kernel 536->214 us/layer; full-model +41.6%.
> 3. Indexer fixed-shape CUDA-graph (`GLM_IDX_DECODE_GRAPH=1`) -> idx_topk 497->298 us/layer (-40%); full-model sparse @4k 15.54->16.63 tok/s (+7.0%).
> 4. **Fused CUDA score kernel (`GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1`) -> idx_topk 283->184.7 us/layer (-35%); idx.wp ELIMINATED; BIT-EXACT at L=4k/8k/16k/32k (the FIRST tail opt bit-exact at L>4096). DONE this session.**
>
> **Cumulative sparse decode @4k: 11.09 (pre-opt) -> ~17.1 tok/s (+54%).** Minimodel bit-identical at
> every step; full-model coherence gate PASS throughout. Sparse still trails dense ≤16k (crossover far
> out) but the gap is narrowing.
>
> ## ➡️ NEXT SESSION: the T-dependent idx tail is DONE (fused kernel, bit-exact). Open levers below.
>
> Step 4 (2026-06-26) attempted the torch-op tail graph — NOT bit-exact (gated OFF, now obsolete).
> **Step 5 (2026-06-26) SOLVED it with a custom fused CUDA kernel** (`ext.glm_idx_score`, full write-up
> in `experiment_result.md` Step 5). It is bit-exact at L=4k/8k/16k/32k AND cuts minimodel idx_topk by
> -35% (the idx.wp region folded into the fused score kernel). Design: one block per cache slot, reads
> T from a device pointer (fixed grid -> ONE graph per layer, no bucketing), each t scored
> independently (no cuBLAS padding -> no algo-flip divergence), topk stays EAGER (graph-safe).
>
> **Open levers (ranked):**
> 1. **Custom topk kernel** to fold `idx.topk` (~27 us/layer, still eager) into the score graph ->
>    whole tail = one graphed launch. The kernel output is already a fixed-width buffer; a graph-safe
>    block topk (bitonic/radix) is the missing piece. Modest win (idx_topk's full-model share is small).
> 2. **Long-context measurement** (sparse's flat cost is the REAL target, per goal context). The 16k+
>    full bench OOMs — diagnosed as a genuine VRAM-headroom problem (~199 GB weights / 224 GB total
>    VRAM), NOT a code bug. **Read `GLM/HANDOVER_16k_oom_investigation.md` for the full investigation
>    bootstrap** (numbers, the reserve mechanism, partial finding that reserve=4.0 clears prefill but
>    decode still fails, reproduce commands, and ranked next steps). The per-layer idx savings
>    transfer and matter MORE at long context (sparse stays flat while dense declines).
> 3. `lat_proj` is now the largest single region (~186 us/layer, shared with dense — not sparse-specific).
>    Smaller alternative levers: FP16 indexer scoring; throttle re-selection; migrate indexer K-cache to
>    the paged cache.
>
> **IMPORTANT correctness note for multi-GPU:** the full-model (3-GPU layer-split) greedy generation is
> **non-deterministic run-to-run in BOTH the graph and non-graph paths** (diverges ~token 19–28) — this is
> PRE-EXISTING, inherent to the multi-GPU config (the b12x custom op's internal `cudaStreamSynchronize`
> calls across the split), NOT introduced by any graph. The **minimodel (single GPU) is the clean
> correctness target** — it is deterministic + bit-identical. Use the minimodel to prove any fix is
> bit-exact; use the full model only for the coherence gate (non-degenerate + coherent) and absolute tok/s.
> Do NOT chase full-model bit-exactness — it doesn't exist on 3 GPUs.
>
> **Validate any new fix (two-tier, re-use these commands):**
> ```bash
> # Minimodel (single GPU): bit-identical check + per-region profile (watch idx.* us/layer)
> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
> PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
> GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
> GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
> /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_step3_b12x_sparse.py \
>   -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 -n 24 -cs 4096 --reserve_per_device 4.0
> #   ^ expect: OVERALL: PASS, token ids [3798, 52293, 613, ...] bit-identical to baseline
> #   swap to GLM/profile_step3_sparse_decode.py (+GLM_PROFILE_REGIONS=1) for the per-region us/layer table
>
> # Full model (3 GPU): tok/s + coherence gate
> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
> PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
> GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
> GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
> /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
>   --lengths 4096 --sparse_only --n_warm 4 --n_meas 40 --reserve 2.0 --max_chunk 512
> #   ^ current graphed baseline ~16.63 tok/s @4k; swap to test_step3_b12x_sparse.py for coherence
> ```
> NB: 16k+ full bench currently OOMs during PREFILL on packed GPU0 (pre-existing weight-distribution
> pressure, unrelated to decode). Run long-context full-model in its own process + empty_cache; if still
> OOM, lower --reserve or raise --max_chunk. **Long context (sparse's flat cost) is the real target —
> re-measure 16k/32k+ once a fix lands (the minimodel profiler is fine for any L).**

---

## What's done (don't redo)

1. **b12x sparse wiring (commit `35ad9c7`).** The b12x `sparse_mla_sm120` decode kernel gathers the
   indexer's selected top-2048 keys instead of dense `arange`. Width held CONSTANT at `index_topk`
   (2048); only runtime active length varies. See "## The decode hot path".
2. **Prefill `cache_only` indexer mode (commit `ae240cb`).** During dense prefill a full layer just
   APPENDS its indexer keys to the K-cache and skips the scoring tensor (avoids OOM at long context).
3. **Correctness gate PASSED (commit `35ad9c7`).** latent+b12x+DSA-sparse greedy gen is coherent.
4. **Benchmark harness (commit `ae240cb`, `GLM/bench_step3_decode_vs_ctx.py`).**
5. **lat_pack vectorization (commits `52bf703`->`a7ee639`).** `_pack_mla_kv` -> lat_pack 397->170us/layer.
6. **b12x CUDA-graph (commit `e561bea`, `GLM_B12X_DECODE_GRAPH=1`).** `_b12x_decode_graphed` captures
   the grid+merge launch; b12x_kernel 536->214us/layer; full-model +41.6% @4k. Minimodel bit-identical.
7. **idx_topk internal profiling (this session).** Added `idx.*` sub-regions in `_glm_indexer_forward`;
   `GLM/profile_step3_sparse_decode.py` prints the breakdown. Key finding: EVERY idx sub-region is FLAT
   across L (2k->16k), i.e. the cost is GPU-starved CPU dispatch of tiny fixed-size kernels, NOT
   L-scaling compute. This is why graph works and why the per-token `torch.cat` is NOT the bottleneck.
8. **Indexer cat migration (this session).** `_glm_idx_kcache` is now a preallocated `[max_tokens, head_dim]`
   buffer with in-place row writes (no per-token `torch.cat`). Bit-identical. Prerequisite for graphing.
9. **Indexer fixed-shape CUDA-graph (this session, `GLM_IDX_DECODE_GRAPH=1`).** `_glm_indexer_decode_graphed`
   captures cossin + 4 projection forwards (wq_b/wk/k_norm/weights_proj) + RoPE; idx_topk 497->298us/layer
   (-40%); full-model sparse @4k 15.54->16.63 tok/s (+7.0%). Minimodel bit-identical; full-model coherence PASS.
10. **T-dependent idx tail graph ATTEMPTED, gated OFF (2026-06-26 Step 4).** `_glm_indexer_tail_graphed`
    (`GLM_IDX_TAIL_GRAPH`, default OFF) graphs score+relu+wp+mask per length bucket W=pow2>=max(T,topk),
    eager topk. Works + coherent (+3.6% full-model) but NOT bit-exact at L>4096: torch.topk is
    graph-unsafe (verified) AND einsum padding (W vs T) flips topk at ties. Kept opt-in + probed
    (`GLM/probe_tail_graph_correctness.py`). Real fix = custom fused ds4-style kernel (see NEXT SESSION).
11. **Fused CUDA score kernel DONE + BIT-EXACT (2026-06-26 Step 5).** `ext.glm_idx_score`
    (`exllamav3/exllamav3_ext/glm_idx.cu`+`.cuh`, registered `bindings.cpp`) fuses the idx tail
    (score einsum + relu + wp einsum + causal mask) into ONE kernel: one block per cache slot, reads T
    from a device pointer (fixed grid -> ONE graph per layer, no bucketing), each t scored independently
    (no cuBLAS padding -> no algo-flip divergence), topk stays EAGER. Wired `_glm_indexer_score_kernel`
    (`GLM_IDX_SCORE_KERNEL=1`, graphing `GLM_IDX_SCORE_GRAPH=1`) in `mla.py`. **BIT-IDENTICAL at
    L=4k/8k/16k/32k** (first tail opt bit-exact at L>4096); idx_topk 283->184.7 us/layer (-35%);
    idx.wp ELIMINATED. Strictly supersedes #10. Supersedes the Step-4 "real fix" note.

Do **not** re-validate the wiring or re-run the DSA indexer-forward / quant bring-up. Those are DONE.

## Two-tier strategy: minimodel-first, full-model-validate

Profile + iterate on the **minimodel**, then **validate** on the full model. ~30x faster to iterate; the
per-layer cost ranking transfers directly (EXCEPT idx_topk's share is LOWER on the full model: 21/78 full
layers vs 3/4 minimodel; re-measure the absolute share on the full model before claiming a final win size).
**The minimodel is CPU-bound** (small model, GPU underutilized) so its absolute tok/s is NOT representative
and graph copy_ overhead can show as a wall-clock REGRESSION even when GPU-time improves — trust the
cuda.Event per-region GPU-time + the full-model tok/s, not minimodel wall-clock.

**Minimodel (profiling/iteration target):** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`
(4 layers; layers 0,1,2 = `full` indexer, layer 3 = `shared`). Single GPU. **Do NOT trust for absolute
tok/s or coherence** (3/4 layers are indexer `full` vs 21/78 full-model; text is nonsensical).
**Full model (validation target):** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`.
**The 4090 (SM89) and 3090 (SM86) CANNOT run the sparse path** (`sparse_mla_sm120` requires SM>=120).

## The benchmark result that motivates this session

`GLM/bench_step3_decode_vs_ctx.py`, 3x SM120 GPUs, `-idx6.0`, n_warm=4 / n_meas=40, mean decode tok/s.

| Context L | Dense BF16 SDPA | Sparse b12x (pre-opt) | Sparse b12x (b12x graph) | Sparse b12x (b12x+idx graph) |
|----------:|--------------------:|----------------:|:----------------:|:----------------:|
| 4,096  | ~27 tok/s | 10.81 tok/s | 15.54 tok/s | **16.63 tok/s** |

> Sparse is still FLAT across context (the O(N x 2048) signature); three fixed-cost fixes cut the
> ~94ms/token pre-opt by ~43% (sparse @4k 10.81 -> 16.63). Dense declines with context; the crossover
> where flat-sparse beats declining-dense is far out (hundreds-of-k). 16k+ full bench OOMs during PREFILL
> on packed GPU0 (pre-existing) — re-measure long context in its own process once another fix lands.

## The decode hot path (where to profile)

Single-token sparse decode is `MLA.forward_cache_latent` -> `forward_cache_latent_b12x`. Per decode token:

1. **MLA latent projections** (`_project_latent` + `_latent_rope`): q_a, q_a_layernorm, q_b, kv_a, kv_a_layernorm. (Shared with dense.) `_region("lat_proj")`.
2. **`_b12x_pack_new`** (`_region("lat_pack")`): pack the 1 new latent row into the uint8 FP8 cache.
3. **The indexer forward** `_glm_dsa_topk` -> `_glm_indexer_forward` (`_region("idx_topk")`), on every
   "full" layer (21 of 78). **Now partly CUDA-graphed** (`_glm_indexer_decode_graphed`,
   `GLM_IDX_DECODE_GRAPH=1`): cossin + 4 projections + rope are captured; the T-dependent score/topk/wp-einsum
   still run normally. Internal sub-regions: `idx.cossin/idx.proj/idx.rope/idx.cat/idx.score/idx.wp/idx.topk`
   (cossin/proj/rope folded into the graphed `idx.proj` when the graph is on).
4. **Load the selection** into `_b12x_idx[:, :k_sel]`.
5. **b12x kernel** (`_region("b12x_kernel")`): `run_unified_decode`. **CUDA-graphed** (`GLM_B12X_DECODE_GRAPH=1`).
6. **V-decompress** (`_region("v_decompress")`): `pv_h.float() @ wv_b.float()` einsum, reshape, `.half()`.
7. **`o_proj.forward`** (`_region("o_proj")`).

## Where the cost is now (the T-dependent idx tail is the next lever)

After the three fixes, minimodel per-region (cuda.Event, ctx=4096):

| region | us/layer (current) | status |
|--------|-------------------:|--------|
| idx.proj (graphed prefix) | 114 | DONE (4 proj + rope + cossin graphed) |
| b12x_kernel | 214 | DONE (CUDA-graph) |
| lat_proj | 202 | shared w/ dense; not sparse-specific |
| lat_pack | 152 | DONE (vectorized) |
| idx.wp (einsum+mask) | 83 | T-dependent; NEXT if graphing the tail |
| idx.topk | 36 | T-dependent; NEXT |
| idx.score | 31 | T-dependent; NEXT |
| v_decompress / o_proj | 31 / 43 | small |

The **~150us/layer of T-dependent idx cost (idx.wp + idx.topk + idx.score)** is dispatch-bound + flat
(Step 1) but couldn't be graphed because T grows each token (dynamic einsum/topk shapes).

### Fix options to try (minimodel-first, then full-validate), ranked

1. **Graph the T-dependent idx tail with length-bucketing** (highest expected leverage; collapses the
   remaining ~150us/layer). Capture a graph per length tier (power-of-2 in T); within a tier score over
   the tier's fixed ceiling width W, mask positions >= current T to -inf (T as a fixed-address int32 like
   b12x's `active`). Re-capture only ~log2(max_context) times. Watch: topk width (k_sel = min(index_topk, T))
   and the `_b12x_idx` buffer width (fixed 2048) when T < 2048 (early tokens). The cat is already migrated
   (no alloc), so the score/topk ops are graph-safe EXCEPT the dynamic shape -> bucketing fixes that.

   > **Reference implementation to copy (2026-06-26):** the DwarfStar (ds4) engine solves this exact
   > "dynamic T blocks the graph" problem with a **dual-path kernel** — study and adapt its pattern, do
   > NOT depend on the project otherwise (it's a from-scratch C/CUDA native engine for DeepSeek V4 on
   > Metal/CUDA; not a PyTorch/exl3/mixed-GPU system and offers nothing else usable here). Repo:
   > `/mnt/nvme2n1/gallama2/minimaxm3/ds4`. The relevant design:
   > - **Capped graphable kernel** `attention_decode_mixed_heads8_kernel` (`ds4_cuda.cu:4657`) uses a
   >   fixed `__shared__ float scores[DS4_CUDA_ATTENTION_SCORE_CAP]` (CAP=8192, RAW_CAP=256) → fixed
   >   shapes → CUDA-graphable. Serves the common (normal-context) decode case.
   > - **Uncapped online kernel** `attention_decode_mixed_heads8_online_kernel` (`ds4_cuda.cu:5423`)
   >   streams scores with no fixed buffer; used only when context exceeds the cap. NOT graphed, but it
   >   only runs at long context where the latency budget is already lost.
   > - **Host-side gate** (`ds4_cuda.cu:276`): `n_comp <= CAP - RAW_CAP` picks capped vs online — one-line
   >   route, re-checked per token. You never graph the unbounded case; the online path is the safety net.
   > - Adapt to GLM: the capped path = a graphed fused score+topk+wp kernel with a fixed score buffer sized
   >   to a context bucket (e.g. 8192/16384 blocks); the online path = the current ungraphed fallback
   >   (already working); recapture per bucket step at bucket boundaries. This is option 1 realized as a
   >   single fused kernel + a host gate, instead of N separate length-bucket graphs.
2. **FP16/half indexer scoring** (the score einsum + wp einsum cast to `.float()`; try half). Re-check
   coherence (selection may shift). Smaller win than graphing.
3. **Skip re-score every N tokens / cache projections** — the selection is often stable across nearby
   tokens; throttle re-selection. Needs a coherence gate at long context.
4. **Migrate the indexer K-cache onto the engine paged cache** (currently a per-layer preallocated buffer;
   fine functionally, but long-context memory + cross-device story is cleaner on the paged cache).

> `lat_proj` is shared with dense (not the sparse differentiator); `v_decompress`/`o_proj` are small.

## Investigation plan (SUPERSEDED — the torch-op length-bucketed graph below is proven NOT bit-exact;
see "Fused kernel bootstrap" below for the real path)

**Step 0 — sanity on BOTH tiers (~1 min).** Confirm the graphed baseline (minimodel PASS + bit-identical;
full model ~16.63 tok/s @4k). Commands in the top "Validate any new fix" block.
**Step 1 — prototype the length-bucketed graph on the MINIMODEL.** Reuse `_b12x_decode_graphed` /
`_glm_indexer_decode_graphed` capture/replay patterns. Capture once per tier; replay per token; re-capture
when T crosses a tier boundary. Watch topk width vs `_b12x_idx` when T < 2048. Verify bit-identical.
**Step 2 — measure** idx_topk us/layer (profile) on the minimodel; the T-dependent sub-regions should drop.
**Step 3 — full-model validate:** `GLM/bench_step3_decode_vs_ctx.py` (does 16.63 tok/s @4k move up?) AND
the coherence gate. Log every run in `GLM/experiment_result.md`; commit completed work.

> NOTE: Steps 1-3 were executed 2026-06-26 (Step 4). The torch-op graph IS faster (-40% idx_topk) but is
> NOT bit-exact at L>4096 (torch.topk graph-unsafe + einsum-padding topk flips). It is gated OFF
> (`GLM_IDX_TAIL_GRAPH=0`). Do NOT repeat this path; do the custom fused kernel instead (below).

## Fused kernel bootstrap (for the new session doing the custom CUDA path)

The torch-op tail graph is proven NOT bit-exact (see NEXT SESSION above). The real fix is a **custom
fused CUDA kernel** for the idx tail (score + relu + wp + causal mask + topk over a stable shape), which
is both graph-safe (not `torch.topk`) and shape-stable (no cuBLAS-algo-flip FP drift). This section is the
self-contained bootstrap — verified 2026-06-26.

### Exact compute the kernel must replicate (decode, s==1)

From `_glm_indexer_forward` (the HF-faithful reference). Constants: `nH = 32`, `hd = 256`, `topk = 2048`,
`scale = hd ** -0.5 = 1/16`, head-weight `= nH ** -0.5 = 1/sqrt(32)`. Per decode token:

```python
# inputs (already produced by the graphed prefix, fixed addresses):
#   q  [1, nH=32, hd=256] float  (rotated indexer query)
#   wp [1, nH=32] float          (head weights from weights_proj)
#   kc [T, hd=256] float         (indexer K-cache, _glm_idx_kcache[:T]; T grows each token)
#   position = T-1               (decode position; rows >= T are future/invalid)
scores  = einsum('shd,td->sht', q, kc) * scale     # [1, 32, T]
scores  = relu(scores)                            # GLM indexer uses ReLU, not softmax
weights = wp.view(1,32) * (32 ** -0.5)            # [1, 32]
index_scores = einsum('sh,sht->st', weights, scores)   # [1, T]
# causal mask: keep rows <= position (== T-1), drop rows > position to -inf
index_scores[:, T:] = -inf                        # (kc only has T rows; for a fixed-W kernel,
                                                  #  mask rows [T, W) to -inf so they never topk)
sel_idx = index_scores.topk(min(2048, T), dim=-1).indices.to(int32)   # [1, 2048]
```

Key correctness constraints a fused kernel must honor:
- **ReLU** (not softmax) on the 32-head scores before the weighted sum.
- **topk=2048** (or `min(2048, T)` early). The selection feeds b12x which gathers exactly those keys.
- **Causal mask** drops rows `> position`; in a fixed-width (bucketed) kernel, mask the unused
  `[T, W)` tail to `-inf` so it can't be selected (same trick the torch-op graph used).
- **Bit-exactness bar:** must match the eager (HF-faithful) reference at ALL L (1024..16384+), not just
  one bucket. The eager path is the truth; the kernel is the optimization. (This is the bar the torch-op
  graph FAILED — use it as the regression gate.)

### ds4 reference design to adapt

DwarfStar (ds4, a from-scratch C/CUDA engine — study the pattern, do NOT depend on the project otherwise)
`/mnt/nvme2n1/gallama2/minimaxm3/ds4`:
- **Capped graphable kernel** `attention_decode_mixed_heads8_kernel` (`ds4_cuda.cu:4657`): fixed
  `__shared__ float scores[DS4_CUDA_ATTENTION_SCORE_CAP]` (CAP=8192, RAW_CAP=256) → fixed shapes →
  CUDA-graphable. Serves the common (normal-context) decode case.
- **Uncapped online kernel** `attention_decode_mixed_heads8_online_kernel` (`ds4_cuda.cu:5423`): streams
  scores, no fixed buffer; only when context exceeds the cap. NOT graphed — safety net for long context.
- **Host-side gate** (`ds4_cuda.cu:276`): `n_comp <= CAP - RAW_CAP` picks capped vs online; one-line route,
  re-checked per token. You never graph the unbounded case.

Adapt to GLM: capped path = a graphed fused score+relu+wp+mask+topk kernel with a fixed score buffer
sized to a context bucket (e.g. 8192/16384 blocks); online path = the current ungraphed eager fallback
(already working + bit-exact); recapture per bucket step at bucket boundaries. The fused kernel replaces
  BOTH the torch.topk-graph-unsafe problem AND the einsum-padding FP-drift problem in one move.

### How to build a CUDA kernel in THIS codebase (verified 2026-06-26)

The compiled extension is `exllamav3_ext`, built via `torch.utils.cpp_extension` in `setup.py` (which
auto-globs every `.c/.cpp/.cu` under `exllamav3/exllamav3_ext/`). To add a fused kernel:
1. Add `exllamav3/exllamav3_ext/glm_idx.cu` (+ a `.cuh`) implementing the kernel(s) + a C++ launcher
   with the `torch::Tensor` signature (mirror an existing simple one, e.g. `activation.cu`/`norm.cu`).
2. Register it in `exllamav3/exllamav3_ext/bindings.cpp`:
   `#include "glm_idx.cuh"` near the top, and `m.def("glm_idx_topk", &glm_idx_topk, "...");` in the
   `PYBIND11_MODULE(...)` block (see lines ~57-77 for the pattern).
3. **Rebuild.** In `exl_glm` the ext loads via torch's JIT cache
   (`~/.cache/torch_extensions/py312_cu132/exllamav3_ext/exllamav3_ext.so`) — editing any source under
   `exllamav3_ext/` invalidates it and it recompiles on next `import` under the run env
   (CUDA_VISIBLE_DEVICES + PYTHONPATH set, cwd = worktree). nvcc 13.2 is at `/usr/local/cuda-13.2`
  (torch 2.12.1+cu132; matches `exl_glm`). First compile is slow (~minutes); incremental is faster.
   - If the JIT doesn't pick up changes, force a clean rebuild:
     `rm -rf ~/.cache/torch_extensions/py312_cu132/exllamav3_ext` then re-run.
   - Full explicit rebuild (not usually needed): `cd <worktree> && CUDA_HOME=/usr/local/cuda-13.2
     /home/remichu/miniconda3/envs/exl_glm/bin/pip install -e . --no-build-isolation`.
4. Call from `mla.py` via `from ..ext import exllamav3_ext as ext` then `ext.glm_idx_topk(q, wp, kc, pos)`
   (the import resolves correctly when cwd = worktree + PYTHONPATH set, exactly as the run commands do).

Verify the build resolves before coding: the run command from the top "Validate any new fix" block should
print an ext path under `~/.cache/torch_extensions/py312_cu132/...`. If it instead resolves to the master
repo's stale cu128 `.so` (`/mnt/nvme2n1/gallama2/minimaxm3/exllamav3/exllamav3_ext....so`) with an ABI
`undefined symbol` error, you ran from the wrong cwd / without PYTHONPATH — re-run from the worktree dir.

## Key file locations (re-grep before editing — line numbers shift)

- `exllamav3/modules/mla.py` — the decode hot path:
  - `forward_cache_latent_b12x` — the sparse decode body; the profiled regions.
  - `_glm_dsa_topk` -> `_glm_indexer_forward` — the indexer (idx_topk). **Now partly graphed.**
  - `_glm_indexer_decode_graphed` — **the indexer fixed-shape graph harness**; the pattern
    to ADAPT for the T-dependent tail (with bucketing). Gated `GLM_IDX_DECODE_GRAPH=1` (default off).
  - `_glm_indexer_tail_graphed` — **the (gated-OFF) torch-op tail graph** (Step 4); reference for the
    bucketing + causal-mask-via-position trick; NOT bit-exact, do NOT ship as-is. **OBSOLETE — superseded by `_glm_indexer_score_kernel` (Step 5).**
  - `_glm_indexer_score_kernel` — **the fused CUDA idx-tail kernel (Step 5, DONE + bit-exact)**;
    `GLM_IDX_SCORE_KERNEL=1` (graphing `GLM_IDX_SCORE_GRAPH=1`). The validated idx-tail path.
  - `_glm_indexer_cache_update` — the preallocated in-place indexer K-cache (cat migrated).
  - `_b12x_decode_graphed` — the b12x CUDA-graph harness (commit `e561bea`); the original capture/replay pattern.
- `exllamav3/exllamav3_ext/glm_idx.cu` (+ `.cuh`) — **the fused idx-score kernel** (`ext.glm_idx_score`, Step 5).
  `bindings.cpp` registers it. See "How to build a CUDA kernel in THIS codebase" for the build flow.
- `b12x` package (installed in `exl_glm`): `b12x.attention.mla.kernel.run_unified_decode`.
- Scripts: `GLM/bench_step3_decode_vs_ctx.py` (tok/s-vs-context), `GLM/test_step3_b12x_sparse.py`
  (coherence gate), `GLM/profile_step3_sparse_decode.py` (per-region profiler; `GLM_PROFILE_REGIONS=1`
  prints the idx.* sub-region breakdown), `GLM/probe_tail_graph_correctness.py` (long-prompt bit-exact
  gate for the tail path; the template for validating the fused kernel at multiple L),
  `GLM/probe_b12x_graph_capture.py` (graph feasibility probe template).

## Don'ts

- Do NOT pass dense `arange` indices to b12x (the Step B failure — proven slower).
- Do NOT use the 4090/3090 for the sparse path (SM<120 -> silent dense fallback; hybrid measures nothing).
- Do NOT claim a speed win without re-running the coherence gate + logging it in `experiment_result.md`.
- Do NOT chase full-model bit-exactness on 3 GPUs — it's non-deterministic in BOTH paths (pre-existing);
  judge coherence via the degen report. Use the minimodel for bit-exact checks.
- Do NOT re-do the b12x wiring / the quant / the b12x-graph / the idx-prefix-graph (DONE + validated). Build
  on them, don't rebuild them.
- Do NOT revive absorbed MLA or FP8 the indexer projections (settled decisions).
- Do NOT graph `torch.topk` (or any selection op) without verifying graph-vs-eager equivalence — torch.topk
  under `torch.cuda.graph` capture returns a wholly different selection than eager (verified 2026-06-26 Step 4).
  This is why the idx tail torch-op graph (`GLM_IDX_TAIL_GRAPH`) is gated OFF; it needs a custom kernel.
- Do NOT re-attempt the torch-op length-bucketed idx tail graph expecting bit-exactness — it diverges at
  L>4096 (einsum padding W vs T flips topk at ties). See experiment_result.md 2026-06-26 Step 4.
