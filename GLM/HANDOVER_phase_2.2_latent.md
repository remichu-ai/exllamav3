# HANDOVER — GLM-5.2 Phase 2.2: Latent MLA path (correctness-first, universal arch)

**Written:** 2026-06-24 (end of day). **Branch:** `glm5.2-phase1` (worktree
`/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`).
**Supersedes for direction:** `HANDOVER_phase_2.1_step5.md` §5. That handover's
"next step" (long-context quality on the 2.25bpw quant) was attempted and hit a
hard VRAM wall — which forced the strategic pivot documented here. Read this doc
first; it is the current source of truth for the *next* piece of work.

---

## TL;DR

- **The 2.25bpw decompressed MLA path is correct but unusable for real context.**
  Decompressed KV cache = **4992 KiB/token** (78 layers: 64 kv_heads × 256
  head_dim × K+V × fp16). On the 2× RTX 6000 Pro + 5090 layer-split, the binding
  device caps total context at **~2–3k tokens**. Long context is VRAM-infeasible.
- **Absorbed MLA is DEAD for the quant.** I fixed the `_absorbed_capable` blocker
  (one-time dequant of q_b/kv_b/o via `LinearEXL3.get_weight_tensor()` — verified
  accurate, ~4% vs BF16). Absorbed *runs* on the quant minimodel. But it is
  **numerically broken**: absorbed vs decompressed logits diverge by **7.4× the
  logit std** (2/100 top-100 overlap) on the 3bpw minimodel. Root cause is
  **precompute-absorption weight compounding** (`B_h = kv_b^T @ q_b`,
  `W_out_abs = o @ kv_b`), NOT a bug — and it stacks across 78 layers. Plus the
  folded dense matrices need **~43 GB fp16** → OOM beside the 199 GB model. b12x
  is structurally absorbed (returns the 512 latent as V; caller must apply
  `W_out_abs_h`), so b12x inherits the same flaw. **Not fixable on quant.**
- **The viable path is LATENT attention** (what vLLM and llama.cpp ship for
  DeepSeek-V3 / GLM MLA): cache the **576-wide latent** `[c_kv(512) | k_rope(64)]`
  (57× smaller cache, same as absorbed), keep `kv_b`/`wv_b` as **separate fused
  quantized matmuls applied per-token** (dequant-on-the-fly → correct on quant,
  no compounding). This is **Phase A** — the next thing to build.
- **Phasing (agreed with user 2026-06-24):**
  - **Phase A (NOW):** latent path in `exllamav3/modules/mla.py`, plain
    flash-attn/SDPA, **correct on every arch (Ampere → Blackwell)**. This is the
    universal correctness baseline AND the Ampere/Ada path. Validate vs
    decompressed (exact oracle) before anything else.
  - **Phase C (LATER, SM120 only):** bolt b12x's FP8 **QK+PV** stage onto the
    latent path (runtime-absorbed Q in, per-token `wv_b`+`o_proj` out). Reclaims
    b12x's bandwidth win WITHOUT the precompute-absorption bug. Only after A passes.
- The user will **start a new session to implement Phase A from this doc.**

---

## ⚠️ Read first — where the code lives & which env
- **Worktree (NOT master):** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch
  `glm5.2-phase1`. Master has no GLM code.
- **Env: `exl_glm`** — `/home/remichu/miniconda3/envs/exl_glm/bin/python`.
  CUDA 13.2 / torch 2.12.1+cu132. **Do NOT use `exl_minimax`.**
- **Every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **GPUs (verify NAME not ordinal):**
  - SM120 (Blackwell) — can run the EXL3 quant + b12x: `0,3` = RTX PRO 6000 Blackwell
    (96 GB each), `4` = RTX 5090 (32 GB).
  - **NOT SM120** (cannot run the quant — "no kernel image available", but CAN run
    unquantized/FP16 minimodels and torch SDPA): `1` = RTX 3090 (SM86),
    `2` = RTX 4090 (SM89).
  - `exllamav3_ext` + b12x are **SM120-only**. The latent path with plain SDPA
    must be runnable on SM86/SM89 too — that's the whole point of Phase A being
    universal. **Ampere/Ada validation target: GPU 1 (3090) or 2 (4090)** for the
    unquantized minimodel correctness gate; the EXL3 quant minimodel is SM120-only.
- **Standard prefix:**
  ```bash
  cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  export GLM_MLA_MODE=latent        # NEW: selects the latent path (Phase A)
  PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
  ```

---

## 1. Why decompressed is unusable (the VRAM finding that forced the pivot)

Measured 2026-06-24 on the full 2.25bpw quant, autosplit dev0(layers 1-31)/
dev1(32-67)/dev2=5090(68-80):
- **Decompressed KV cache = 4992 KiB/token** for 78 layers. Formula:
  `PAGE_SIZE(256) per page × ...` → per token:
  `64 kv_heads × 256 head_dim × 2 (K+V) × 2 bytes × 78 layers = 4,992 KiB`.
- After weights load, free VRAM ≈ dev0 2.0 / dev1 2.8 / dev2(5090) 6.3 GB.
  The binding device (dev0, 31 layers) caps total cache at **~2–3k tokens**.
  My long-context/multi-turn test (`GLM/test_long_context_multiturn.py`) ran
  512/1024/2048-token prompts but **4k–16k is infeasible**.
- The latent path drops this to **576 × 2 × 78 = 87.8 KiB/token** (57× smaller),
  making 16k+ context VRAM-feasible. That is the entire reason to build it.

The long-context test still exists (`GLM/test_long_context_multiturn.py`) and is
reusable once latent lands — it already loads, generates, and checks
non-degeneracy. Re-run it on the latent path at 4k/8k/16k as the Phase A deliverable.

## 2. Why absorbed / b12x is dead for the quant (measured, not theorized)

**What I changed (committed):** `_compute_absorbed_weights()` + a new
`_get_absorption_weight()` helper in `exllamav3/modules/mla.py` now dequantize
q_b/kv_b/o via `LinearEXL3.get_weight_tensor()` (returns full `[in,out]` fp16
weight). `_absorbed_capable()` accepts EXL3 — **but ONLY opt-in**
(`GLM_MLA_ABSORBED=1`); the default on quant stays decompressed (safety guard —
absorbed produces wrong output, must not auto-activate). Verified dequant is
accurate: q_b/kv_b/o match BF16 source to ~4% (normal for 3bpw).

**The measured failure (minimodel EXL3 3bpw, GLM_MLA_ABSORBED=1):**
```
absorbed vs decompressed logits:
  max|d|=9.42   mean|d|=1.48   rel_to_logit_std=7.43x
  argmax: abs=114821 dec=75313   top-100 overlap: 2/100
  => fundamentally different output, NOT rounding noise.
```
(Decompressed logits std≈1.3; a 9.4 max diff is 7× the spread. Two random-like
distributions. The 64-token greedy output is "non-degenerate" by the simple check
but it is the WRONG distribution.)

**Root cause (fundamental, not a bug):** absorbed precomputes
`B_h = dequant(kv_b)^T @ dequant(q_b)` and `W_out_abs = dequant(o) @ dequant(kv_b_v)`
as **dense stored matrices**. Each weight has ~4% quant error; the **products
compound** it (~8%), and it stacks across 78 layers. On FP16 weights absorbed is
*exact* (Step 1 / `test_mla_absorbed.py` proved it to 1e-5) — quantization is the
necessary condition, precompute-absorption is the cause.

**Why it's not fixable by patching b12x:** b12x's `run_unified_decode` takes the
*already-absorbed* Q `[1,H,576]` as input and returns the 512 latent as V, forcing
the caller to apply the precomputed `W_out_abs_h`. The kernel cannot fuse a
per-token kv_b matmul inside its FP8 MMA. Making b12x correct-on-quant = writing a
new latent-mode kernel (Phase C), not fixing b12x. See §4.

**Second independent blocker (selective HP does NOT fix this):** the precomputed
dense folded matrices are large — `B_h` [64,512,2048] + `W_out_abs` [64,6144,512]
+ `W_qb_rope` [64,64,2048] = **276.8M params/layer → 43.2 GB fp16 across 78
layers**, held in VRAM the whole time. 199 GB model + 43 GB = 242 GB > 224 GB on
3× SM120. **OOM, independent of precision.** Keeping q_b/kv_b/o at 6-8bpw might
fix the *correctness* compounding, but the 43 GB dense storage still OOMs.

## 3. The latent path (Phase A) — what to build

The goal: a third MLA forward path that caches the **576-wide latent** (small
cache) while keeping kv_b/wv_b as **fused quantized matmuls** (correct on quant).
This is exactly vLLM's `deepseek_v2.py` MLA and llama.cpp's `deepseek2.cpp`
MLA graph — both proven correct on quantized DeepSeek-V3. We mirror llama.cpp
because its graph is the cleanest reference and it runs on every arch.

### 3a. The math (mirrors llama.cpp deepseek2 MLA)

Reference: `/home/remichu/Downloads/llama.cpp/src/models/deepseek2.cpp` lines
~233-330, and `src/llama-graph.cpp` `build_attn_mha` with `v_mla` (the K-only KV
cache path). GLM-DSA in llama.cpp reuses this exact graph
(`models.h`: `llama_model_glm_dsa` → `using graph = llama_model_deepseek2::graph`).

Per token (decode, seqlen=1) and per layer:
1. **Q:** `c_q = q_a(x)`; `c_q = q_a_norm(c_q)`; `q = q_b(c_q)` → reshape
   `[H, qk_head_dim=256]`; split `q_nope[192]`, `q_rope[64]`.
2. **Q-side absorption (RUNTIME, fused quantized — the key correctness point):**
   `q_nope_abs = q_nope @ wk_b`  (`wk_b = kv_b's nope slice`, shape `[H,192,512]`
   → `[H,512]`). This is `kv_b` applied to Q each token via the quantized matmul,
   NOT a precomputed product. Then RoPE on the 64-d rope subspace (shared k_rope).
   `Q = cat(q_nope_abs[512], q_rope[64])` → `[H,576]`.
3. **KV latent (the cache):** `kv_a = kv_a_mqa(x)` → `[576]` = `cat(c_kv[512],
   k_rope[64])`; `c_kv = kv_a_norm(c_kv[:512])`; `k_rope = kv_a[512:]` + RoPE.
   **Cache stores the full 576 latent as ONE MQA head (num_kv_heads=1).**
4. **Attention:** scores `Q @ latent_cache^T × sm_scale` (sm_scale = 256^-0.5,
   same as absorbed/decompressed — absorption preserves the QK dot product);
   causal mask; softmax; `pv = scores @ c_kv_latent` → `[H,512]`.
   V is the 512 nope latent (NOT a separate head; `v_head_dim_effective=512`).
5. **V "decompression" (RUNTIME, fused quantized — the other key point):**
   `out_h = pv @ wv_b`  (`wv_b = kv_b's v slice`, `[H,512,256]` → `[H,256]`) per
   token. This is `kv_b`'s v-role applied to the attention output, NOT
   precomputed into `W_out_abs`.
6. **Output:** `o = reshape(out_h, H*256)`; `out = o_proj(o)`.

**Why this is correct on quant (the crux):** steps 2 and 5 use kv_b as a *fused
quantized matmul* (dequant-on-the-fly during accumulation) — the numerically
correct way to use a quantized weight. There is NO stored weight product, so NO
compounding. This is exactly why vLLM/llama.cpp MLA is correct at 2-4bpw while
absorbed is not.

**Cache cost:** 576 × 2 bytes (fp16) × 78 layers = **87.8 KiB/token** (57× smaller
than decompressed's 4992 KiB). At 16k context that's ~1.4 GB KV vs 80 GB.

### 3b. Implementation location & gating

- **File:** `exllamav3/modules/mla.py` — add `forward_cache_latent()` (and a
  `forward_nc_latent()` for the no-cache/calibration path, mirroring the existing
  absorbed/decompressed pair). Reuse the existing `_project()` helpers for q/kv_a.
- **Dispatch:** add a `GLM_MLA_MODE` env: `latent` (new) / `absorbed` (broken-on-
  quant, experiment only) / default → `decompressed`. Keep decompressed as the
  safe default. The latent path is opt-in via `GLM_MLA_MODE=latent` until validated.
- **Cache layout:** the latent cache is `[max_tokens, 576]` per layer as 1 MQA
  head — a NEW cache shape, distinct from the decompressed `[max_tokens,64,256]`.
  Simplest: a dedicated tensor in the MLA module (`self.latent_cache` already
  exists for absorbed; repurpose/guard it for latent, dtype half not float). Do
  NOT try to shoehorn the latent into the existing fp16 paged cache (it sizes from
  `num_kv_heads × head_dim` and would allocate the huge decompressed shape).

### 3c. Validation gates (do these IN ORDER; stop if a gate fails)

**Gate 1 — algebra exact on BF16 minimodel (GPU 1 or 2, Ampere/Ada — proves the
math is right, no quant involved).** On the unquantized minimodel
`/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer`: latent-vs-decompressed
no-cache last-position logits must agree to **<1e-3** (absorbed got ~1e-5 on FP16;
latent uses the same algebra via runtime matmuls so should be at least as close).
If this fails, the latent algebra is wrong — fix before touching the quant.
This is also your **Ampere/Ada smoke test** (the whole point of Phase A being
universal): if it won't run on the 3090/4090, Phase A's universal claim is false.

**Gate 2 — correct on EXL3 quant minimodel (GPU 4, SM120 — proves no compounding).**
On `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer`: latent-vs-
decompressed logits must agree **within quant noise, NOT the 7.4× divergence
absorbed showed**. Concretely: max|d| < ~0.5× logit std, top-1 agree, top-100
overlap high (decompressed uses the fused quant kv_b at cache-write; latent uses
it at decode — mathematically near-identical, so they should match closely). This
is THE gate that proves latent fixes the absorbed flaw. ~90% confidence it passes
(vLLM/llama.cpp ship this at low bitrate); if it somehow compounds like absorbed,
the fallback is selective higher-precision q_b/kv_b/o — but only for the latent
path, not absorbed.

**Gate 3 — full-model coherent generation (2× RTX 6000 Pro + 5090, SM120).** Load
the full 2.25bpw quant with `GLM_MLA_MODE=latent`, run the Step 5 harness
(`GLM/test_full_decompressed.py`, which works for any mode) — expect coherent
English like Step 5. Then long context: `GLM/test_long_context_multiturn.py`
re-run at **4k/8k/16k** (now VRAM-feasible) — expect coherent + non-degenerate.
This is the Phase A deliverable (usable long context on the existing quant).

### 3d. Reuse / don't redo

- `GLM/test_absorbed_vs_decompressed.py` — the absorbed-vs-decomp logits test;
  its `no_cache_forward`, `set_absorbed`, `aggregate_token_ids`,
  `degeneracy_report` are directly reusable for a `latent_vs_decompressed` test.
  It already takes `-m <model_dir>` (I added that). Generalize `set_absorbed` →
  `set_mode(model, "latent"/"decompressed"/"absorbed")` or just set the env+flags.
- `GLM/test_full_decompressed.py` — full-model generation harness (mode-agnostic).
- `GLM/test_long_context_multiturn.py` — long-context/multi-turn (mode-agnostic,
  already reports decode tok/s + cached prefix tokens).
- `GLM/test_mla_absorbed.py` — pure-torch reference of the absorbed ALGEBRA on
  layer-0 weights (no engine). Useful as a reference oracle for the latent
  forward's math.

---

## 4. Phase C (SM120 optimization) — AFTER Phase A passes

Only once Gate 3 passes. The idea: the b12x `run_unified_decode` QK+PV stage is
bandwidth-optimal (FP8-packed 576 latent = 656 B/token) and is *numerically
fine* — its only flaw was the caller-side `W_out_abs_h` precompute. So:

- Feed b12x a **runtime-absorbed Q** (latent path step 2: `q_nope @ wk_b`, two
  fused quant GEMMs — correct). b12x accepts `[1,H,576]` Q; it does not care how Q
  was made. Its QK FP8 MMA over the packed latent is correct.
- Take b12x's `pv` output `[1,H,512]` and apply **per-token `wv_b @ pv`** (fused
  quant, correct) instead of the precomputed `W_out_abs_h`. Then `o_proj`.
- Net: keep b12x's FP8 cache bandwidth win; discard only the precompute that
  corrupts. Decode stays correct because no step depends on a precomputed product.

**Honest Phase C caveats (validate, don't assume):**
- b12x is SM120-only. Phase A (plain SDPA) remains the Ampere/Ada path.
- The FP8 latent cache re-quantizes c_kv to FP8 — a *separate* approximation
  (standard; vLLM/FlashInfer do FP8 KV too) but adds small error. Validate greedy
  coherence. Acceptable in principle; needs the check.
- Must be gated so a b12x bug falls back to flash-attn latent (never silent).
- This is genuine kernel-integration work (~1 day), not a one-liner.

**Out of scope unless asked:** re-quant at higher bitrate; selective-HP
q_b/kv_b/o for the absorbed path (two fatal flaws, only addresses one);
revisiting absorbed as a production path.

---

## 5. Key file paths

| Thing | Path |
|---|---|
| MLA module (edit here) | `exllamav3/modules/mla.py` |
| GLM arch | `exllamav3/architecture/glm5_moe_dsa.py` |
| Quant Linear (dequant API: `get_weight_tensor`) | `exllamav3/modules/quant/exl3.py:180` |
| FP16 Linear | `exllamav3/modules/quant/fp16.py` |
| Engine load / autosplit | `exllamav3/model/model_ls.py`, `exllamav3/model/model.py` |
| Reference: llama.cpp MLA graph | `/home/remichu/Downloads/llama.cpp/src/models/deepseek2.cpp:233-330`, `src/llama-graph.cpp` `build_attn_mha`+`v_mla` |
| Reference: vLLM MLA | `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/model_executor/models/deepseek_v2.py:530-560` |
| Reference: b12x MLA kernel | `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/mla/kernel.py` (`run_unified_decode:1547`) |
| Reference: FlashMLA-Ampere (Phase C candidate) | `/mnt/nvme2n1/gallama2/minimaxm3/FlashMLA` (SM80 fork; `d=576 dv=512 h_kv=1` — matches latent layout) |
| Full 2.25bpw quant | `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw` |
| Minimodel BF16 | `/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer` |
| Minimodel EXL3 3bpw | `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer` |
| Tests (reuse) | `GLM/test_absorbed_vs_decompressed.py`, `GLM/test_full_decompressed.py`, `GLM/test_long_context_multiturn.py`, `GLM/test_mla_absorbed.py` |

## 6. What changed in THIS session (already committed)

- `exllamav3/modules/mla.py`: `_absorbed_capable()` accepts EXL3 (opt-in via
  `GLM_MLA_ABSORBED=1` only; default stays decompressed for safety). New
  `_get_absorption_weight()` dequants q_b/kv_b/o via `get_weight_tensor()`.
  `_compute_absorbed_weights()` uses it. **Purpose: proved absorbed is broken on
  quant — this code is experiment scaffolding, not a production path.** Default
  behavior unchanged (absorbed off on quant).
- `GLM/test_absorbed_vs_decompressed.py`: added `-m <model_dir>` so it runs on the
  EXL3 quant minimodel (that's how the 7.4× divergence was measured).
- `GLM/test_long_context_multiturn.py`: NEW — long-context + multi-turn harness
  (mode-agnostic). Showed the ~2-3k token VRAM ceiling on decompressed.

## Mandatory rules (AGENTS.md)
- Log every run in `GLM/experiment_result.md`. **Never report speed without
  greedy-generation correctness.** The 2026-06-24 entries (decompressed
  long-context, absorbed-on-quant failure, dequant verification) are appended.
- Commit completed/tested changes on `glm5.2-phase1`.
- GLM-only work; do not touch MiniMax-M3 root files or `exl_minimax`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on every GPU run.
