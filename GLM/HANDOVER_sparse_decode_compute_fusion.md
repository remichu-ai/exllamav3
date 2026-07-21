# Sparse Decode Compute-Fusion Plan: `lat_pack` + `idx.proj`

**Created:** 2026-07-03
**Branch/worktree:** `glm5.2-phase1`, `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Origin:** the sparse b12x decode dispatch profile (2026-07-03 entry in
`experiment_result.md`) which re-classified the sparse decode path as
**GPU-compute-bound**, not dispatch-bound.

---

## Why this doc (revised context from today's profile)

The 2026-07-03 dispatch profile (`profile_full_decode_dispatch.py --sparse`)
established that sparse b12x decode is **GPU-compute-bound**, the opposite of the
dense path:

| metric | sparse b12x | dense BF16 |
|---|---:|---:|
| decode tok/s (8k, clean wall) | **17.13** | **29.74** |
| Self CPU / Self CUDA | **0.57×** (GPU ≈ 2× CPU) | >1× (CPU > GPU) |

Consequence: the per-segment CUDA-graph work (D5, which won the dense path by
removing dispatch) has a **low ceiling** for sparse — dispatch is already a
minority cost. The wins for sparse must come from reducing **GPU compute**, and
the two largest reducible GPU-compute contributors are `lat_pack` (194 ms/tok
summed across GPUs, 18% of Self-CUDA) and `idx.proj` (67 ms/tok, ~6%).

This doc covers both. **Important:** neither is greenfield — both already have
gated-off partial optimizations that were implemented and benchmarked on
2026-06-26, but (a) on the pre-sync-elimination hardware baseline, and (b)
neither reached the deeper fusion that the prior handovers flagged as the real
lever. The plan below starts from where that work left off.

---

## The two targets at a glance

| region | self CUDA ms/tok | share of Self-CUDA | what it does | per-token? |
|---|---:|---:|---|---|
| **lat_pack** | 194.4 | 18% | FP8-quantize + reformat the new latent KV into the b12x uint8 cache | yes, all 78 layers |
| **idx.proj** | 66.6 | 6% | DSA indexer q/k re-projection + RoPE (4 separate linears) | yes, but only 21/78 are *full* layers |

(Shares sum >100% because Self-CUDA is summed across the 5 pipeline-parallel GPUs
with concurrent work.)

---

## Current state: both already have gated-off partial work (2026-06-26)

This is the most important thing to know before doing anything. Both targets
were already attacked in Phase C / Phase D and left gated off:

| optimization | flag | implemented | full-model result (2026-06-26, old baseline 16.24 tok/s) |
|---|---|---|---|
| Triton fused FP8 pack | `GLM_TRITON_PACK=1` | `GLM/triton_pack_kernel.py` | +0.7% alone, **+7.5% combined** with amortize |
| Indexer amortization | `GLM_IDX_AMORTIZE=N` | `mla.py:_glm_dsa_topk` | +2.7% (N=3), +5.0% (N=8) |

Combined they took 16.24 → 17.46 tok/s. But that baseline predates (a) the
sync-elimination fix (5980cf8) and (b) the current hardware reconfiguration, so
those numbers are **not** directly comparable to today's 17.13 clean-wall figure.
The first action is simply to re-measure them on the current code/hardware.

---

## Target 1: `lat_pack` — fuse the FP8 quant+pack into the projection tail

### What it does today

`_b12x_pack_new` (`mla.py:1098`) is called once per layer per decode token at
`mla.py:2349` (inside `_region("lat_pack")`). It takes the just-projected latent
`c_kv [1,1,512] half` (normalized) and `k_rope [1,1,64]` (rotated) from
`_project_latent` / `_latent_rope`, and reformats them into the 656-byte uint8
row the b12x kernel's FP8 paged cache expects:

```
[512 fp8e4m3 bytes (4 groups × 128) | 16 = 4×fp32 group scales | 128 = 64×bf16 rope]
```

The PyTorch path (`_pack_mla_kv`, `mla.py:53`) does this with ~7-8 separate
kernels: float upcast → reshape → per-group absmax → scale div → clamp → fp8
cast → bitcast → cat → slice-assign into `_b12x_cache`. The slice-assign is a
full 656-byte copy. This is the 194 ms/tok.

### What's already done (the Triton kernel)

`GLM/triton_pack_kernel.py` (gated `GLM_TRITON_PACK=1`, decode-only) fuses the
whole thing into one Triton kernel: one program per token, sequential over the 4
groups, writing directly into `_b12x_cache[cs]` with no temporaries.

- **Isolated:** 14.7 us/call vs 48.5 us PyTorch = **3.31× faster**.
- **Byte-identical** except 5/512 fp8 bytes differ by 1 ulp (Triton vs PyTorch
  rounding) — in the noise floor for attention.
- **Minimodel (8k, 32 tok):** lat_pack 154.5 → 74.4 us/layer (−52% on the region,
  −12.8% total MLA).
- **Full model (8k, old baseline):** only **+0.7%** decode end-to-end (16.24 →
  16.35). The isolated 3.3× win mostly vanishes because `lat_pack` is ~18% of
  GPU time and the Triton kernel still has ~41 us/layer CPU dispatch overhead
  (Triton launch is not free), plus the launch is per-layer so 78 launches/token.

### The real lever (unattempted): fuse quant+pack INTO `_project_latent`

Both Phase C (`HANDOVER_phase_c_b12x_decode_optimization.md` §5) and Phase D
(`HANDOVER_phase_d_triton_pack.md` next-steps) explicitly flagged this as the
highest-value remaining work and deferred it. The idea:

The FP8 quantization consumes `c_kv`, which is the output of `kv_a_proj_with_mqa`
+ `kv_a_layernorm` (`_project_latent`, `mla.py:1614-1644`). The values being
quantized don't exist until after the layernorm produces them. But the **entire
chain** — proj → norm → absmax → scale → quantize → bitcast → cache-write — is a
fixed per-token transformation that a single fused kernel could do, eliminating:
1. the intermediate `c_kv` materialization (a [1,512] half tensor),
2. all 7-8 PyTorch kernels (or the separate Triton launch + its 41 us overhead),
3. the separate slice-assign copy into `_b12x_cache`.

This is the "fuse `_project_latent` + `b12x_pack`" item from Phase C §5. It is
high-effort (custom CUDA/Triton kernel that takes the EXL3-quantized
`kv_a_proj_with_mqa` weight and the RMSNorm scale and emits the packed FP8 row
directly) but it is the only thing that materially moves `lat_pack` below its
current floor.

### Why fusion is now better-justified than in June

The June conclusion was "+0.7% full model, not worth more." That was measured
under the old dispatch-bound framing. Today's dispatch profile shows sparse is
**GPU-compute-bound** — which means a kernel that removes real GPU work (not just
dispatch) has a directly-usable ceiling, whereas a dispatch-only optimization
(the per-segment graph) does not. Fusing the quant into the projection removes
~7-8 real GPU kernels/token/layer, not just their launch overhead.

### Concrete steps for lat_pack

1. **First: re-measure `GLM_TRITON_PACK=1` on current code/hardware.** One run,
   fast-iterate sparse setting (8k, `--sparse_only`). Compare against 17.13
   tok/s. The June +0.7% may be larger now that the sync-elimination has changed
   the baseline. If it's a real win, ship it (flip the default) before doing the
   harder fusion.

2. **Then: prototype the fused proj→norm→quant→pack kernel** on the minimodel
   (`GLM-5.2-exl3-mini-4layer-idx6`, single 6000 Pro). The kv_a projection is an
   EXL3 fused-quant GEMM; the cleanest approach is a Triton kernel that takes the
   dequantized kv_a output in registers, applies RMSNorm, computes per-128-group
   absmax+scale, quantizes to fp8, and writes the 656-byte row. This avoids
   touching the EXL3 GEMM internals. The `k_rope` half (proj → rotate → bf16
   bitcast) can stay separate or fold into the same kernel.

3. **Correctness gate:** the packed bytes must be byte-identical (or within the
   same 1-ulp fp8 tolerance as the existing Triton kernel) to the current path.
   Reuse the existing `test_latent_b12x_gate.py` greedy-match gate.

4. **Full-model A/B** at 8k sparse. The minimodel shows the per-layer region
   cost; the full model determines whether the per-launch dispatch savings
   (78 fewer launch sequences/token) plus the GPU-kernel-count reduction actually
   move end-to-end tok/s.

---

## Target 2: `idx.proj` — reduce per-token DSA indexer re-projection

### What it does today

`idx.proj` (`_glm_indexer_forward`, `mla.py:2078`) runs the DSA indexer's own
q/k projection every decode token, on every full indexer layer (21 of 78 —
pattern: layers 0-2 then every 4th). Per token it runs **four separate linears**:

| op | weight | input | output |
|---|---|---|---|
| `glm_indexer_wq_b` | q_lora(2048) → nH×hd | `q_resid` (the q_a_proj+norm output, already computed by `lat_proj`) | `[1,1,nH,hd]` |
| `glm_indexer_wk` | hidden(6144) → hd | `x` (raw residual stream) | `[1,1,1,hd]` |
| `glm_indexer_k_norm` | RMSNorm | `wk` output | `[1,1,1,hd]` |
| `glm_indexer_weights_proj` | hidden(6144) → nH | `x` | `[1,nH]` |

…then a non-interleaved (rotate-half) RoPE on q/k (`mla.py:1816`), distinct from
the main latent path's GPTJ-interleaved RoPE.

These are **genuinely separate weights and subspaces** from the main latent
projection — different head counts (32 indexer vs 64 latent heads), different
dims, different rotary basis — so the indexer cannot reuse the latent q/kv.
The only shared upstream product is `q_resid`, already passed in (not recomputed).
So `idx.proj` is real, non-duplicated work.

The four linears are already CUDA-graphed (`_glm_indexer_decode_graphed`,
`mla.py:1783`) when `GLM_IDX_DECODE_GRAPH=1`, so their **dispatch** overhead is
already removed. What remains is the **GPU compute** of the four GEMMs
themselves — and that is the 67 ms/tok the dispatch profile measured.

### What's already done (amortization)

`GLM_IDX_AMORTIZE=N` (`mla.py:1693-1720`, default 0/off) skips the *entire*
`_glm_indexer_forward` for N−1 of every N tokens, reusing the cached topk
(`self._glm_idx_cached_topk`). Full layers (21/78) pay the indexer cost only
once per N tokens; shared layers already reuse the full layer's selection.

- **Minimodel (8k, all 4 layers are full):** idx_topk 237 → 79 us/layer at N=3
  (**1.24× total per-layer** speedup).
- **Full model (only 21/78 full):** +2.7% (N=3) → +5.0% (N=8). The asymptote is
  shallow because the indexer is only ~9% of per-layer cost averaged over 78
  layers (237 us × 21/78 ≈ 64 us/layer effective).

The K-cache falls N−1 rows behind (~0.02% of T at N=3/16k — negligible), and the
2026-06-26 correctness check found no quality degradation (max_run unchanged).

### The real lever (unattempted): skip the indexer on shared layers + raise N

The amortization only covers full layers. Phase C §3 noted a second opportunity:
**shared layers (57/78) still append to the indexer K-cache every token** even
though they only reuse the upstream full layer's topk. The K-cache append is
needed for future tokens, but the per-token `wk` projection on shared layers is
pure overhead if the topk is being reused anyway. Two sub-options:

- **(a) Skip shared-layer indexer projection entirely** during amortized tokens
  (the K-cache row can be back-filled lazily or left stale for N−1 tokens, since
  the stale row only matters when a future full recomputation scores against it).
  This needs a correctness check: does a 1-row-stale K-cache shift the topk?
- **(b) Raise N** (e.g. N=8 → N=16) and re-validate quality. The full-model curve
  was still rising at N=8 (+5.0%), so the ceiling may not be reached.

A third lever, flagged but never attempted: the indexer projects `wk` from the
**raw residual `x`** (hidden 6144) every token. This is a 6144×hd GEMM per token
per full layer. If `q_resid` (the q_a_proj output, 2048-dim) carried enough
information to also serve as the indexer k input, the `wk` projection could drop
from 6144→2048 input width. This is speculative and quality-changing — it would
need a full correctness evaluation and is lower priority than (a)/(b).

### Concrete steps for idx.proj

1. **First: re-measure `GLM_IDX_AMORTIZE=3` and `=8` on current code/hardware.**
   Two runs, fast-iterate sparse setting. Compare against 17.13 tok/s. The June
   numbers (+2.7%/+5.0%) may differ after the sync fix.

2. **Combine with `GLM_TRITON_PACK=1`** (the +7.5% combined config from June) and
   measure all three (triton-pack, amortize, both) in one session to get clean
   same-process A/B/C/D. This is the cheap, already-implemented win that should
   be banked before the harder fusion work.

3. **Then: prototype shared-layer indexer skip** (option a above). Gate it on
   `GLM_IDX_AMORTIZE>0` so it only fires when amortization is already accepting
   a stale topk. Correctness gate with `test_latent_b12x_gate.py` + a longer
   greedy generation (the 256-token degeneracy is a model-quality limit, not an
   indexer bug — distinguish the two).

4. **(lower priority) explore `wk` input-width reduction** only if steps 1-3
   don't yield enough and long-context sparse is still the goal.

---

## Sequencing

The cheapest, highest-confidence work comes first. All of steps 1-2 below are
**re-measuring already-shipped (gated) code** on current hardware — no new
implementation, just A/B:

1. **Re-baseline the three existing flags** on current hardware/code:
   `GLM_TRITON_PACK=1`, `GLM_IDX_AMORTIZE=3`, both combined, vs the 17.13 tok/s
   sparse baseline. One bench session, four configs. This is the fast-iterate
   rule applied: measure the best combined config against today's target.
   - If the combined +7.5% (June) holds or grows, **flip the defaults** and
     update the sparse fast-iterate target before any new fusion work.

2. **If the existing flags are banked, pursue lat_proj+lat_pack fusion**
   (Target 1, the unattempted high-value item). This is the one both prior
   handovers pointed at as the real lever. The minimodel is the prototype
   target; the correctness gate is the existing `test_latent_b12x_gate.py`.

3. **idx.proj shared-layer skip** (Target 2 option a) is parallelizable with #2
   and lower-risk, but smaller ceiling. Do it after #1 is banked and only if #2
   stalls.

---

## What NOT to do (recorded dead ends)

- **Do not fuse `wv_b` into `o_proj`** (weight absorption). Phase C §2-option-A
  explicitly warns: both are quantized EXL3 weights, multiplying them compounds
  quantization error — this is the known absorbed-path bug (7.4× divergence).
- **Do not chase the per-segment CUDA graph for the sparse path** as the primary
  lever. Today's dispatch profile shows sparse is GPU-compute-bound (Self CPU /
  Self CUDA = 0.57×); the graph removes dispatch, which is the minority cost
  here. It's correctly targeted at the dense path, not sparse.
- **Do not assume sparse will beat dense at 8k.** The 2026-06-26 analysis (Phase C
  "why 24 tok/s is structurally hard") shows even eliminating ALL b12x overhead
  yields only ~19.5 tok/s at 8k. The crossover where sparse wins is 32k+. The
  fusion work here narrows the gap and lowers the crossover, but at 8k the right
  answer may still be dense decode (the hybrid path).

---

## Key file references

**Shipped (active) sparse decode path:**
- `exllamav3/modules/mla.py:1136` — `forward_cache_latent_b12x` (the b12x decode forward)
- `exllamav3/modules/mla.py:1098` — `_b12x_pack_new` (the lat_pack entry, PyTorch + Triton gate)
- `exllamav3/modules/mla.py:53` — `_pack_mla_kv` (the PyTorch FP8 quant+pack, 7-8 kernels)
- `exllamav3/modules/mla.py:1614` — `_project_latent` (the lat_proj: kv_a_proj → norm → outputs c_kv)
- `exllamav3/modules/mla.py:2078` — `_glm_indexer_forward` (the idx.proj: 4 indexer linears)
- `exllamav3/modules/mla.py:1677` — `_glm_dsa_topk` (indexer entry, amortization gate at 1693)
- `exllamav3/modules/mla.py:1783` — `_glm_indexer_decode_graphed` (CUDA-graphs the idx.proj prefix)

**Gated-off optimizations (implemented 2026-06-26, default off):**
- `GLM/triton_pack_kernel.py` — fused Triton FP8 pack (gate: `GLM_TRITON_PACK=1`)
- `exllamav3/modules/mla.py:1693-1720` — `GLM_IDX_AMORTIZE=N` indexer amortization

**Prior handovers (the lineage):**
- `GLM/HANDOVER_phase_c_b12x_decode_optimization.md` — Phase C (indexer amortization, §5 = the lat_proj+lat_pack fusion idea)
- `GLM/HANDOVER_phase_d_triton_pack.md` — Phase D (the Triton pack kernel, full results)

**Profiling / benchmark:**
- `GLM/profile_full_decode_dispatch.py --sparse` — today's dispatch-vs-device profile (the GPU-compute-bound finding)
- `GLM/profile_sparse_decode.py` — cuda.Event region profile (per-region GPU time)
- `GLM/bench_step3_decode_vs_ctx.py --sparse_only` — the fast-iterate sparse decode benchmark

**Correctness gate:**
- `GLM/test_latent_b12x_gate.py` — b12x decode vs BF16 SDPA greedy-match
