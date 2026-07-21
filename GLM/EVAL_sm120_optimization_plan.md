# SM120 Optimization Plan — Evaluation of `EXPOERT_ADVICES_sm_120.md`

**Date:** 2026-06-25. **Branch:** `glm5.2-phase1` (worktree
`/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`). **Scope:** read the external
expert brief + the Phase-2.2 latent handover, verify against the actual installed
stack, and decide what to adopt and what the real SM120 optimization plan is.

---

## TL;DR

The expert advice is sound in **principle**. Its #1 concrete recommendation
(FlashInfer SM120 sparse MLA, **PR #3395**, merged 2026-06-15) is genuinely
relevant and legitimate — it is the **polished, maintained upstream home of the
exact kernel b12x already wraps locally** (see §1.2: b12x's `csrc/sparse_mla_sm120_
decode_dsv4.cu` cites the same `sparse_mla_sm120.cu` line-by-line). However it is
**redundant, not novel**: b12x already gives us integrated access to that same
kernel (GLM `q_head_dim=576`, arbitrary-FP32 scales, 656 B/token, decode+prefill),
and FlashInfer PR #3395 is **not in our installed `flashinfer 0.5.3`** (its MLA
decode is SM80-only; verified by kernel-exec probe). So the correct plan is **not**
"build FlashInfer from source"; it is **"reuse b12x's attention stage behind the
latent path's runtime wk_b/wv_b matmuls (Phase C)"** — already what
`HANDOVER_phase_2.2_latent.md` §4 prescribes. The expert's generic engineering
advice (FP8-cache gate, CUDA-graph decode, layer-split rebalance, correctness-
first ordering) is all adoptable and lines up 1:1 with the existing plan.

> **Net correction to my own first-pass note:** the PR is NOT "moot" — it's the
canonical upstream. It just doesn't change the plan because b12x = that kernel,
locally built. The two are not competing alternatives; b12x is one packaging of
what the PR upstreams. The absorbed-precompute bug is **orthogonal** to the
kernel choice (both expose the same QK+PV-over-latent usage model), so switching
kernels would not fix it — only the latent path's runtime `wk_b`/`wv_b` does.

---

## 1. Verification of the expert's claims against the actual installed stack

I ran capability probes in `exl_glm` against the real GPUs.

### 1.1 FlashInfer SM120 sparse MLA (PR #3395) — relevant & legitimate, but **not in our installed build, and redundant with b12x**

**PR #3395 (`feat(attention): add SM120 sparse MLA kernels`, merged 2026-06-15)**
is real and exactly on-target for GLM-5.2. Its GLM/DSv3.2 surface is:

- `flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(...)` with
  `backend="sparse"` + `sparse_mla_top_k > 0` on SM120/SM121, `d_qk=576`,
  **656 bytes/token** packed FP8, `kv_scale_format="arbitrary_fp32"` for GLM.
- Adds decode (warp-spec, split-K) **and prefill (TMA + warp-spec)**.
- End-to-end validated by serving **GLM-5.1** and **DSv4-Flash**.
- 122 tests, `compute-scheduler racecheck` clean.

This spec is **byte-for-byte the layout b12x uses** (see §1.2) — confirming b12x's
layout is the canonical one.

**But it is NOT actionable with our installed stack, and it is redundant:**

- Installed `flashinfer 0.5.3` predates the merge; it has no SM120 MLA.
  `flashinfer.mla.determine_mla_backend` returns `"fa3"` only on SM90a, else
  `"fa2"`; on all our SM120 devices → `"fa2"`.
- The BF16 MLA decode wrapper `BatchDecodeMlaWithPagedKVCacheWrapper.run(...)` is
  **gated to SM80 only**. Verified by direct kernel-exec probe on a Blackwell:
  ```
  GPUArchitectureError: MLA decode kernel is not supported on this GPU (SM120).
  Supported architecture: SM80.
  ```
- The PR's new symbols (`trtllm_batch_decode_with_kv_cache_mla` SM120 sparse
  branch, `_sparse_mla_sm120`, `sparse_mla_top_k`) do **not exist** in 0.5.3.
- The FlashInfer MLA entry points that *do* exist (`xqa_mla`, the SM80 MLA
  wrapper) are not a drop-in (XQA needs FP8 Q + FP8 paged KV; the SM80 wrapper
  rejects SM120).

**Why we do NOT build it from source:** it would only give us a *maintained-API*
packaging of the same `sparse_mla_sm120.cu` kernel b12x already builds locally
(b12x even cites that `.cu` by line number — see §1.2). The PR's real value to us
is: (a) confirmation the layout/algorithm is canonical and production-proven on
GLM-5.1, (b) benchmark targets, (c) a clean prefill kernel we could reuse later.
None of those requires adopting it over b12x. **Recommendation: track the PR as a
future "swap b12x → upstream flashinfer.mla" cleanup once a FlashInfer release
that includes #3395 is installable, but do not block Phase C on it.**

### 1.2 b12x already wraps the SAME `sparse_mla_sm120` kernel PR #3395 upstreams

`b12x/attention/mla/kernel.py:run_unified_decode` (already integrated in
`exllamav3/modules/mla.py` via `_forward_cache_absorbed_b12x`) is **not an
independent kernel** — its `csrc/sparse_mla_sm120_decode_dsv4.cu` is the same
`sparse_mla_sm120` family PR #3395 integrates. b12x cites the upstream `.cu` by
line number:
```
b12x/.../kernel.py:1604  ...requires extra_kv_cache; sparse_mla_sm120.cu:171-174)
b12x/.../kernel.py:1613  ...matching upstream sparse_mla_sm120.cu:171-174
b12x/.../kernel.py:1634  (sparse_mla_sm120_decode_dsv4.cu:128-129)
b12x/.../kernel.py:1825  torch.ops.b12x.sparse_mla_sm120_decode_grid(...)
```
So: `leavelet/sparse_mla_sm120` (standalone) == FlashInfer PR #3395 (upstreamed)
== b12x (local csrc + Python wrapper). They are the same kernel.

What b12x gives us, already wired:

- Gate-asserts **SM120**.
- Supports **q_head_dim = 576 (GLM) and 512 (DSV4)** — GLM-5.2 first-class
  (ARBITRARY_FP32 inline scales).
- Input: `q_all [rows, H, 576]` bf16 = runtime-absorbed Q (it does not care how Q
  was built), FP8-packed paged latent cache (656 B/token: 512 FP8e4m3 nope + per-
  128-group fp32 scales + 64 bf16 rope), indices, active length.
- Output: `pv [rows, H, 512]` bf16 = **latent** PV (attention weights × c_kv), NOT
  decompressed V.
- `_pack_mla_kv` in `mla.py` already produces the exact 656-B layout.
- Also exposes `run_unified_prefill` (SM120 prefill) for later prefill work.

**Critical shared property:** b12x and FlashInfer's SM120 MLA expose the **same
usage model** — runtime-absorbed Q in, latent PV `[H,512]` out, **caller does
V-expansion**. The absorbed-precompute bug is therefore **orthogonal to the
kernel choice**: switching kernels would not fix it. Only the latent path's
runtime `wk_b`/`wv_b` matmuls fix it, and they work with either kernel.

### 1.3 The latent path (Phase A) is the mathematically correct foundation

`exllamav3/modules/mla.py` (`forward_cache_latent`, `_project_latent`,
`_latent_attention_out`) already implements exactly the expert's "runtime absorb
+ runtime expand" rule:

- Q-side: `q_nope @ wk_b` (dequantized-once half slice of kv_b, **no stored
  product**) → `[1,s,H,512]`, then RoPE on the 64-d subspace → `Q [1,H,s,576]`.
- Cache: 576 latent `[c_kv(512) | k_rope(64)]`, 87.8 KiB/token (57× smaller than
  decompressed's 4992 KiB/token).
- V-side: `pv @ wv_b` (dequantized-once half slice, **no stored product**) →
  `[1,s,H*256]` → `o_proj`.

This is precisely the "allowed" pattern the expert hard-rules in §2, and it avoids
the "not allowed" precomputed `kv_b^T @ q_b` / `o_proj @ kv_b` that killed absorbed
on quant (measured 7.4× logit-std divergence). So **the algebra the expert asks for
already exists here** — it is not future work.

> Status note: the latent path code is committed-in-working-tree (uncommitted diff
> on `mla.py`, `test_latent_vs_decompressed.py` untracked). I did NOT re-run the
> Gate 1/2 validation in this session — that must precede any Phase C work (see
> §3 ordering). This doc is the SM120 *plan*, not a correctness sign-off.

---

## 2. Item-by-item adoption decision from the expert advice

| Expert item | Verdict | Reason / action |
|---|---|---|
| §0.1 Drop absorbed as main route | **ADOPT (already done)** | Absorbed proven broken on quant (7.4× divergence) + 43 GB OOM. Handover §2. Code keeps it opt-in experiment only. |
| §0.2 Latent MLA = correctness baseline | **ADOPT (already built)** | `forward_cache_latent` exists. Validate (Gates 1–3) next. |
| §0.3 FlashInfer SM120 sparse MLA first | **ADOPT IN SPIRIT, REDIRECT TO b12x** | PR #3395 is legitimate & on-target (GLM d_qk=576, 656 B/tok, arbitrary_fp32, validated on GLM-5.1) and is the upstream home of the kernel b12x wraps. But it's not in our flashinfer 0.5.3 (SM80-only gate, verified) and is redundant with the already-integrated b12x. Track as a future "swap b12x → upstream flashinfer.mla" cleanup; do not block Phase C on building it from source. |
| §0.4 Effort goes on projection glue, not the QK/PV kernel | **ADOPT** | b12x already does QK/PV. The real work is wk_b (Q in) + wv_b/o_proj (V out) glue around it — see §3. |
| §2 hard rule: no precomputed dense products on quant weights | **ADOPT (already enforced)** | Latent path uses wk_b/wv_b standalone; q_b/o_proj stay fused-quant. |
| §3.2 `leavelet/sparse_mla_sm120` reference | **LOW VALUE** | This is the standalone extract of the *same* `.cu` b12x builds locally (see §1.2). Only consult for layout/scale edge cases if b12x misbehaves. |
| §3.3 vLLM FlashInfer MLA sparse backend | **REJECT** | vLLM consumes the FlashInfer SM120 path that isn't in our flashinfer 0.5.3; same blocker as §0.3. |
| §3.4 DeepSeek FlashMLA | **REJECT for decode** | Hopper-focused. A FlashMLA SM80 fork exists locally as a Phase-C *fallback candidate* only if b12x fails. |
| §4 Phase A correctness-only latent path | **ADOPT** | Already implemented; run Gates 1–3. |
| §4 Phase B FP8 latent cache validation | **ADOPT** | This is the *one* genuinely new numeric risk (c_kv → FP8 re-quant on top of 2.25 bpw weights). Must gate before trusting b12x output. See §4. |
| §4 Phase C "use an SM120 sparse MLA kernel" | **ADOPT, but via b12x not FlashInfer** | See §3. |
| §4 Phase D fuse projection glue | **ADOPT (deferred)** | After Phase C correctness passes; reduce launch overhead, not precompute. |
| §4 Phase E1 CUDA-graph steady decode | **ADOPT (deferred)** | Highest-value *speed* lever after the path is correct and static-shaped. |
| §4 Phase E2 layer-split rebalance by KV headroom | **ADOPT** | Binding device (dev0, 31 layers) caps context; rebalance `free_bytes/layers` and per-stage latency, not weight size. |
| §4 Phase E3 avoid TP-over-PCIe first | **ADOPT** | Agreed; MLA's shared latent head weakens TP-Q-split. Keep layer split. |
| §5 prefill last | **ADOPT** | Decode is the hot path and the VRAM blocker. b12x `run_unified_prefill` exists for later. |
| §6 validation checklist | **ADOPT** | Maps directly onto existing test harnesses. |
| §7 perf priorities (KV bw → launch overhead → pipeline → boundary → python) | **ADOPT** | Correct ordering; FP8 latent cache is the big decode win. |

Net: **everything except the FlashInfer-first recommendation is adoptable, and most
of it is already implemented.** The single substantive correction to the expert's
plan is "FlashInfer → b12x."

---

## 3. The best SM120 optimization plan (corrected for our stack)

Strictly sequential; each gate must pass before the next.

```
Step 0  VALIDATE latent BF16 path (Phase A, already coded)
        Gate 1: BF16 minimodel (GPU 1/2, Ampere/Ada — proves universality)
                latent vs decompressed no-cache logits < 1e-3, top-1 agree
        Gate 2: EXL3 3bpw minimodel (GPU 0/3/4, SM120)
                latent vs decompressed within quant noise (NOT 7.4×)
        Gate 3: full 2.25bpw quant (2×6000pro + 5090)
                coherent generation + 4k/8k/16k long context now VRAM-feasible
        -> this is the permanent correctness oracle AND the Ampere/Ada path
        -> DO NOT touch SM120 kernels until Gate 2 passes

Step 1  SM120 FP8 latent attention via b12x (Phase C, the actual SM120 win)
        - Reuse _forward_cache_absorbed_b12x's machinery (plan, _b12x_cache,
          _b12x_idx, _pack_mla_kv, run_unified_decode) — it already packs the
          656-B latent and calls the GLM-576 path.
        - Feed it a RUNTIME-absorbed Q from the latent path (_project_latent's
          q_nope @ wk_b). b12x accepts [1,H,576]; it does not precompute.
        - Replace the broken `out = einsum(pv, W_out_abs_h)` line with the
          latent path's runtime `pv @ wv_b` then `o_proj` (correct on quant).
        - Gate: b12x latent-decode output == latent-SDPA reference within FP8
          tolerance (per-layer + full-model greedy coherence). Gated fallback
          to latent SDPA if b12x ever diverges (never silent).
        - Net: keep b12x's FP8 cache bandwidth win; drop only the precompute
          that corrupts. Decode stays correct because no step depends on a
          stored weight product.

Step 2  FP8 cache error budget (Phase B gate, folded into Step 1)
        - The only NEW approximation Phase C introduces is c_kv -> FP8 re-quant
          on top of 2.25 bpw weights. Validate with logits/top-k/greedy, not
          attention output alone. Keep k_rope bf16 (b12x layout already does).
        - If FP8 KV is too lossy: keep BF16 latent + BF16 QK (slower, still
          57× cache win) as fallback; investigate per-token vs per-128-group
          scales and arbitrary-FP32 scale format.

Step 3  Decode launch-overhead + CUDA-graph (Phase D/E1, the speed win)
        - Fuse q_a/q_b/wk_b/RoPE/pack into minimal launches per layer.
        - Static decode shapes + static metadata -> CUDA-graph capture of the
          one-token steady decode (b12x's fixed-width index buffer already
          makes shapes static).
        - Profile: expect attention to stop being the bottleneck after b12x;
          wk_b/wv_b/o_proj small GEMM launches then dominate.

Step 4  Layer-split rebalance (Phase E2)
        - After latent cache lands, recompute per-GPU KV budget
          (ctx_limit_i = free_bytes_i / layers_i) and rebalance to equalize it,
          plus per-stage decode latency. Current split (31/36/12) was tuned for
          decompressed weight size, not the new small-cache regime.

Step 5  Prefill (Phase E tail) — only after decode is correct + fast
        - b12x run_unified_prefill (SM120) is the target if SDPA prefill is
          slow on long prompts; reuse the same 656-B cache layout/metadata.
```

**Why this beats the expert's literal plan:** it skips a dead-end FlashInfer
integration step and goes straight to the kernel we already have, while keeping
every correctness guarantee and the identical end-state architecture (the expert's
§11 "best technical bet" — EXL3 projections + FP8 latent cache + SM120 sparse MLA
attention + runtime-only absorbed products + EXL3 o_proj — except the sparse MLA
kernel is b12x, not FlashInfer).

---

## 4. The one numeric risk to actually worry about (answers expert Q3)

The expert was non-committal on "FP8 KV cache at 2.25 bpw — second-order or avoid?"
Our answer: **it is second-order in expectation but MUST be gated**, because:

- vLLM and llama.cpp ship FP8 KV with quantized DeepSeek-V3/GLM weights in
  production → strong prior it is acceptable.
- b12x keeps k_rope in bf16 and uses per-128-group fp32 scales (arbitrary-FP32),
  which is the most forgiving FP8 KV layout → minimizes the added error.
- BUT our weights are 2.25 bpw (lower than typical 4–8 bpw FP8-KV deployments), so
  the relative weight-error floor is already high; stacking FP8 KV error could
  shift greedy tokens at the margin. Step 2's gate catches exactly this.
- Fallback if it fails: BF16 latent + BF16 QK still gives the 57× cache win (the
  whole reason for the pivot) at lower speed — decode stays correct and
  long-context-feasible. So FP8 KV is a speed optimization with a safe retreat.

---

## 5. Open question worth one targeted experiment (expert Q2/Q6)

"Is there an SM120 MLA kernel that fuses the per-token wv_b/o_proj inside, so we
avoid two extra GEMMs per token after attention?" — b12x does **not** do this (it
returns the 512 latent). The expert correctly notes fusing a per-token kv_b matmul
inside an FP8 MMA is hard. **Recommendation: do NOT attempt this kernel work in
this phase.** First measure whether wv_b+o_proj launch overhead is actually the
bottleneck after Steps 1–3; only if profiling says so is custom kernel work
justified. The most likely outcome (per expert §7) is that KV-cache bandwidth and
launch overhead dominate, not the wv_b FLOPs.

---

## 6. Action items (ordered)

1. **Run Gate 1 + Gate 2** on the existing latent path (`GLM/test_latent_vs_decompressed.py`)
   — unblock everything. Log to `GLM/experiment_result.md`.
2. Commit the working-tree latent code + test once Gate 1 passes.
3. **Phase C (Step 1):** adapt `_forward_cache_absorbed_b12x` into a
   `_forward_cache_latent_b12x` that takes the latent path's runtime-absorbed Q and
   applies runtime `wv_b`+`o_proj`. Gate against latent SDPA.
4. Phase B FP8-KV gate (folded into 3).
5. CUDA-graph + rebalance (Steps 3–4) after decode is correct.
6. Prefill (Step 5) last.

Do **not** build FlashInfer from source or vendor `leavelet/sparse_mla_sm120`.
