# GLM-5.2 Phase 2.2+ — SM120 optimization roadmap (sequential, one step per session)

**Branch:** `glm5.2-phase1`. **Worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.
**Env:** `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132).
**GPUs:** SM120 = `0,3` (RTX PRO 6000 Blackwell, 96 GB), `4` (RTX 5090, 32 GB).
Non-SM120 (FP16 minimodel validation only): `1` (3090/SM86), `2` (4090/SM89).
**Every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

> **How to use this doc:** point each new agent session at one step (A, then B, …).
> Each step is self-contained: its own goal, exact code locations, success gate, and
> explicit "don'ts." Do the steps **in order** — each one is a hard prerequisite for
> the next. Log every run in `GLM/experiment_result.md` (repo rule: never report
> speed without greedy-generation correctness).

---

## Context — what's already done, and decisions already settled (don't relitigate)

1. **Decompressed MLA** works and is correct on the 2.25 bpw quant, but its KV cache
   (4992 KiB/token) caps context at ~2–3k tokens. Unusable for real use.
2. **Absorbed MLA is DEAD on quant** — proven, not a bug. Precomputing
   `B_h = kv_b^T @ q_b` and `W_out_abs = o @ kv_b` compounds per-weight quant error
   → 7.4× logit-std divergence + 43 GB OOM. Do not revive it.
3. **Latent path (Phase A) is coded** in `exllamav3/modules/mla.py`
   (`forward_cache_latent`, `_project_latent`, `_latent_attention_out`). It caches
   the 576 latent `[c_kv(512) | k_rope(64)]` (87.8 KiB/token, 57× smaller) and keeps
   kv_b as runtime `wk_b`/`wv_b` matmuls — no stored products, correct on quant.
   **But it is NOT yet validated** (Gates 1–3 not run/logged). That's Step A.
4. **b12x already wraps the SM120 sparse MLA kernel** that FlashInfer PR #3395
   upstreams — same `sparse_mla_sm120.cu`, GLM `d_qk=576`, 656 B/token, decode +
   prefill. b12x's only flaw is the caller-side precomputed `W_out_abs`; the kernel
   itself is correct. So: **do not** build FlashInfer from source, do not vendor
   `leavelet/sparse_mla_sm120`. b12x is integrated at
   `_forward_cache_absorbed_b12x` (`mla.py:521`).
5. **The one real numeric risk** ahead is re-quantizing `c_kv` → FP8 for the b12x
   cache, on top of 2.25 bpw weights. It has a safe fallback (keep BF16 latent +
   BF16 SDPA). The b12x gate (Step B) catches it.
6. **Rule (do not break):** never precompute dense products of quantized q_b/kv_b/o.
   Runtime matmuls only (`q_nope @ wk_b`, `pv @ wv_b`, then `o_proj`).

Key file: `exllamav3/modules/mla.py`. Key ref:
`GLM/HANDOVER_phase_2.2_latent.md` (Phase A rationale + math).

---

## Step A — VALIDATE the latent BF16 path (prerequisite for everything)

**Goal:** prove `forward_cache_latent` is correct before touching SM120 kernels.
This is the permanent correctness oracle AND the Ampere/Ada path.

**Already built:** `GLM/test_latent_vs_decompressed.py` implements both gates.
Run them in order; stop if a gate fails.

**A1 — Gate 1 (FP16 minimodel, proves the algebra + universality).**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_latent_vs_decompressed.py
```
**Pass bar:** latent vs decompressed no-cache logits `max|d| < 1e-3`, top-1 agree,
top-5 overlap ≥4/5. (Absorbed got ~1e-5 on FP16; latent should be at least as
close.) If this fails, the latent algebra/RoPE/wk_b-wv_b split is wrong — fix before
touching the quant. Running on GPU 2 (4090/SM89) simultaneously proves Phase A is
universal (not SM120-only).

**A2 — Gate 2 (EXL3 3bpw minimodel, SM120 — proves no compounding).**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_latent_vs_decompressed.py \
    -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer
```
**Pass bar:** latent vs decompressed within quant noise — `max|d| < ~0.5× logit std`,
top-1 agree, high top-100 overlap. This is THE gate proving latent fixes absorbed's
compounding flaw (absorbed was 7.4×).

**A3 — Gate 3 (full 2.25bpw quant, long context now VRAM-feasible).**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_full_decompressed.py [-n 96]
# then long context:
... GLM/test_long_context_multiturn.py --lengths 4096,8192,16384 --max_new 96
```
**Pass bar:** coherent English (like Step 5's "Hello! I am GLM…"), non-degenerate
(no repeats/NUL/newline-collapse), 4k/8k/16k context now feasible. This is the Phase
A deliverable (usable long context on the existing quant).

**Commit:** latent code + test once A1 passes. Log all three gates in
`GLM/experiment_result.md`. **Do not proceed to B until A2 passes.**

---

## Step B — Phase C: b12x FP8 latent attention behind runtime absorption (the SM120 speed win)

**Goal:** reclaim b12x's FP8 cache bandwidth (656 vs 1152 B/token) and fused QK+PV
kernel, while staying correct on quant by using the latent path's runtime pieces.
This is the step that actually uses the SM120 hardware.

**What to build:** one new method `forward_cache_latent_b12x`, spliced into
`forward_cache_latent` (`mla.py:743`) as the decode fast-path — exactly mirroring how
`forward_cache_absorbed` (`mla.py:606`) dispatches to `_forward_cache_absorbed_b12x`
(`mla.py:521`) at `mla.py:627`.

`forward_cache_latent_b12x` is `_forward_cache_absorbed_b12x` with **two
substitutions** — everything else is reused as-is:

1. **Q source:** the caller passes `Q` from latent `_project_latent` (`mla.py:683`)
   = runtime `q_nope @ wk_b` + RoPE → `Q [1,H,1,576]`. (Not absorbed's precomputed
   `B_h`.) b12x takes `[1,H,576]` and does not care how Q was made.
2. **V sink:** replace the broken `out = einsum(pv, W_out_abs_h)` line (`mla.py:539`)
   with the latent path's runtime expansion from `_latent_attention_out`
   (`mla.py:714`): `pv @ wv_b` → reshape → `o_proj.forward(...)`. No stored product.

Reused unchanged: `_b12x_pack_new` (`mla.py:514`, already packs the 656-B GLM
layout), `_b12x_cache`/`_b12x_idx`, `_ensure_b12x_decode_plan` (`mla.py:486`),
`run_unified_decode` (`mla.py:527`).

**Gating/dispatch:** enable b12x-latent only when both latent-ready AND
b12x-capable (SM120). Prefill (seqlen>1) stays on the BF16 SDPA latent path (Step E
optimizes prefill later). Add a safe fallback: if a new env (e.g.
`GLM_MLA_B12X_LATENT=0`) is set, decode falls back to BF16 latent SDPA — never silent.

**Success gate (must run before claiming done):**
- `forward_cache_latent_b12x` matches `forward_cache_latent` (BF16 SDPA reference)
  within FP8 tolerance: per-layer output drift + full-model greedy generation coherent.
- This gate simultaneously validates the one real numeric risk (c_kv→FP8 on top of
  2.25 bpw). If it fails, isolate the cause with a throwaway path: BF16-SDPA reading
  FP8-dequantized cache — that tells you whether the error is FP8-rounding vs the
  b12x kernel itself.
- Log command, GPUs, generated token IDs, speed, and correctness in
  `GLM/experiment_result.md`. Decode tok/s is the headline number to beat (~39 tok/s
  is the decompressed baseline; latent-b12x should beat it materially).

**Don't:** don't build FlashInfer (b12x = same kernel); don't fuse wv_b/o_proj
inside the attention kernel (profile first, Step C); don't touch prefill.

---

## Step C — CUDA-graph steady decode + launch-overhead reduction

**Goal:** once B is correct, make single-token decode fast. After b12x, attention is
no longer the bottleneck — expect the small `wk_b`/`wv_b`/`o_proj` GEMM launches and
Python overhead to dominate.

**What to do:**
- Static decode shapes + static metadata buffers → CUDA-graph capture of the
  one-token steady decode per layer/stage. b12x's fixed-width index buffer
  (`_b12x_idx`, `mla.py:192`) already keeps shapes static.
- Fuse the query-side prep where cheap: `q_a_proj → q_a_norm → q_b_proj → split →
  RoPE → q_nope@wk_b → pack`. Reduce temporaries, avoid Python-side concat/copy in
  decode. No precomputation of quantized products (rule §6 of context).
- Profile per-layer after capture. Only if `pv @ wv_b` + `o_proj` launch overhead is
measurably the bottleneck is custom-fusion kernel work justified.

**Success gate:** graph-captured steady decode tok/s measurably higher than Step B's
ungated decode, with identical greedy output (capture must not change results —
assert token-IDs match a non-graphed run).

**Don't:** don't write a custom wv_b-fusion kernel unless profiling proves it's the
bottleneck. Don't break graph capture with dynamic metadata ops.

---

## Step D — Layer-split rebalance by KV headroom + per-stage latency

**Goal:** the current split (dev0 ≈ layers 1–31, dev1 ≈ 32–67, dev2/5090 ≈ 68–80)
was tuned for *decompressed weight size*. Under the new small-latent-cache regime the
binding constraint changes: context is now capped by `free_bytes_i / layers_i` on the
worst GPU, and decode latency by the slowest pipeline stage.

**What to do:**
- After model load, measure free VRAM per GPU. Recompute per-GPU KV budget:
  `ctx_limit_i = free_bytes_i / (layers_on_gpu_i × cache_bytes_per_token)`.
  `global_ctx = min(ctx_limit_i)`.
- Rebalance to equalize `free_bytes_i / assigned_layers_i` **and** per-stage decode
  latency (measure each GPU's per-token time). The optimum may not match weight-size
  balancing — the 5090 (32 GB, 12 layers) may now be under- or over-loaded.
- Keep layer split (do not switch to tensor-parallel MLA over PCIe — MLA's shared
  latent head weakens TP-Q-split, and per-layer collectives over PCIe will lose).

**Success gate:** higher `global_ctx` than the current split at equal free VRAM, and
no single stage dominating decode time. No correctness regression (greedy output
unchanged — this is a placement change, not math).

**Don't:** don't introduce TP over PCIe. Don't rebalance by weight size alone.

---

## Step E — Prefill (last)

**Goal:** optimize long-prompt prefill. Decode is the hot path and the VRAM blocker,
so it goes first; prefill reuses the same cache layout b12x now maintains.

**What to do:** target b12x `run_unified_prefill` (SM120, already exists in
`b12x/.../kernel.py:1912`) on the same 656-B cache + metadata that Step B populates.
Same runtime-absorbed Q in, latent PV out, runtime wv_b/o_proj — just prefill shapes.

**Success gate:** long-prompt TTFT improved vs BF16-SDPA latent prefill, with greedy
output matching (or acceptable divergence for a prefill-path numeric change, gated).

**Don't:** don't start here. Steps B–D must be done first.

---

## Decisions settled (do not reopen without a new experiment_result.md entry)

- Absorbed MLA / precompute-absorption: dead on quant. Do not revive.
- FlashInfer SM120 MLA (PR #3395): relevant & canonical, but redundant with b12x
  (same kernel) and not in installed flashinfer 0.5.3. Track as a future
  "swap b12x → upstream `flashinfer.mla`" cleanup; do not build from source now.
- Tensor-parallel MLA over PCIe: deprioritized; layer split stays.
- Re-quant at higher bitrate / selective-HP q_b/kv_b/o: out of scope unless a gate
  fails and the fallback (BF16 latent) is too slow.
