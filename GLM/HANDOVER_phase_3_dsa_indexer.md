# GLM-5.2 Phase 3 — DSA sparse-attention indexer (the real SM120 speed path)

**Branch:** `glm5.2-phase1`. **Worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.
**Env:** `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132).
**GPUs (SM120):** `0,3` = RTX PRO 6000 Blackwell (96 GB), `4` = RTX 5090 (32 GB).
Non-SM120 (FP16 debug only): `1` (3090/SM86), `2` (4090/SM89).
**Every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and
`PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.

> **STATUS:** **Step 1 ✅ DONE** (commit `98885fa`, validated bit-exact vs HF).
> **Step 2: converter DONE + validated on minimodel + FULL-MODEL QUANT DONE**
> (commits `ccf5563`, `8e349a0`, `79ba3aa`; full quant run `20260625_110755`, 200 GB /
> 2.27 bpw / 294 indexer keys / exit 0 — logged in `experiment_result.md`).
> **Step 2 FULLY DONE** — converter + minimodel validation + full-model quant +
> full-model runtime E2E coherence all PASS (logged in `experiment_result.md`).
> The new `-idx6.0` quant is the correct, validated, indexer-bearing quant.
> **Proceed to Step 3** — the SM120 speed win.
>
> **Step 3 Task 1+2 DONE (2026-06-25):** BF16-sparse decode correctness + cost
> signature validated. **THREE runtime bugs were fixed that had silently made
> the indexer a complete no-op at runtime** (Steps 1 & 2 passed only because they
> ran against the BF16 source, not the EXL3 quant): (1) the registration gate
> checked `wq_b.weight` but the quant stores `wq_b.trellis`; (2) `weights_proj`
> (out=32) was zero-padded to 128 by the Linear default `pad_to`, crashing the
> indexer reshape — strip to n_heads at runtime; (3) cross-GPU device mismatch in
> the masking scatter on the layer split. With those fixed the indexer engages
> at runtime. **Validated config = dense prefill + sparse decode**
> (`GLM_DSA_PREFILL_SPARSE` defaults to 0): sparse prefill collapses generation
> (cached hidden states degrade past topk) and is deferred to Step E. Sparse
> decode is coherent, non-degenerate, matches dense within noise at L≤topk
> (proven by a `GLM_DSA_DEBUG` no-op assertion) and drifts gracefully past topk.
> **BF16-sparse is ~18% SLOWER than dense** (the SDPA computes the full matmul
> then adds the mask — no compute reduction), so the speed win REQUIRES the b12x
> kernel (Task 3, NEXT). Full details + commands in `GLM/experiment_result.md`
> (2026-06-25 entry). New test: `GLM/test_step3_bf16_sparse.py`.
> A fresh session can start at "## Step 2" below — but FIRST read "### Step 2 outcome"
> (new, below) plus "### Authoritative HF reference" and "### Step 1 outcome";
> they supersede several earlier guesses in this doc.
>
> **How to use this doc:** hand each new agent session **one step** (1 → 2 → 3).
> Each step is self-contained with its own goal, exact code locations, success gate,
> and explicit "don'ts." Log every run in `GLM/experiment_result.md`. Do the steps
> **in order** — each is a hard prerequisite for the next. A step is not done until
> its success gate passes AND it's committed + logged.

---

## Step 3 kickoff notes (for a fresh session — read FIRST, then the "## Step 3" section)

Steps 1 & 2 are DONE & validated; do not redo them. This block is the fast-path
orientation with the now-known integration mechanism + verified code locations.
Line numbers are as of commit `c278c93`; **re-grep before editing** (they shift).

**Env / GPUs (unchanged):** `exl_glm` =
`/home/remichu/miniconda3/envs/exl_glm/bin/python` (CUDA 13.2 / torch 2.12).
SM120 GPUs `CUDA_VISIBLE_DEVICES=0,3,4` = 2× RTX PRO 6000 (102 GB) + RTX 5090
(33.6 GB). **Always** set `CUDA_DEVICE_ORDER=PCI_BUS_ID` (else torch 0 = 4090/SM8.9
→ sm_120 ext "no kernel image" error) and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and
`PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.

**Use this validated quant for Step 3:**
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
(200 GB, 2.27 bpw, 294 indexer keys across 21 "full" layers @ 6 bpw).
Preserve (don't overwrite): `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw`.

**Baseline to beat:** BF16-dense latent decode ≈ **28 tok/s** (flat across
context). The E2E coherence gate on `-idx6.0` measured **≈38 tok/s** steady-state
(JIT-warm) — that is the current dense number on this quant; success = decode
cost that **stops growing with context** (sparse: O(N×2048), not O(N²)) AND/OR
higher absolute tok/s, especially at long context (8k/16k/32k).
**Known non-determinism:** two greedy runs on the 3-GPU layer split diverge mid-
sentence (MoE routing / cross-GPU reduction atomics) — expected, not a bug.

### The integration mechanism (the one fact that makes Step 3 concrete)

The DSA sparse path has TWO decode backends in `exllamav3/modules/mla.py`, both
entered from `forward_cache_latent` (`mla.py:1012`):

1. **BF16 SDPA latent path** (`mla.py:1052` onward) — the indexer selection is
   **ALREADY wired here**: `_glm_dsa_topk(...)` (`mla.py:886`, full layers compute
   via `_glm_indexer_forward` `mla.py:934`, shared layers reuse) returns the
   selected top-2048, and `_glm_dsa_mask_scores` masks non-selected keys before
   softmax. So **BF16-sparse decode over the indexer's selection is essentially
   already implemented** (gated by `GLM_DSA_SPARSE=1`). It is the *correctness*
   reference and the O(N×2048) win without FP8. **Start here**: confirm BF16-
   sparse is coherent + shows the cost-not-growing-with-context signature. This is
   the cheap correctness gate BEFORE touching the b12x kernel.
2. **b12x SM120 FP8 kernel path** (`forward_cache_latent_b12x`, `mla.py:627`) —
   this is the Step B failure site. It attends over `self._b12x_idx`
   (`mla.py:627`/`650`), and `_b12x_idx` is currently set **DENSE** =
   `arange(max_tokens)` in `_ensure_b12x_cache` (`mla.py:577`). **Step 3's core
   change: feed the indexer's selected top-2048 indices into the b12x indices
   buffer instead of dense arange.** The kernel call itself
   (`run_unified_decode`, `mla.py:638`/`650`) is unchanged; only the index source
   + the active-length argument differ.

**Hard kernel constraint (from `_ensure_b12x_decode_plan` docstring, `mla.py:561`):**
the cute-DSL SM120 kernel specializes on the index **WIDTH** + num_splits, so a
per-token-changing width triggers a ~1-2 s recompile every token. The fix (already
the design intent): hold the width **constant = `index_topk` (2048)** and vary
only the runtime active length (`swa_topk_lengths`): dense used `L`; sparse uses
`min(2048, L)`. So the Step-3 b12x indices buffer is a **fixed-width-2048** int32
buffer, written per decode token with that token's selected positions. (Today
`_b12x_idx` is width `max_tokens`; you likely want a separate fixed-2048 buffer or
resize `_b12x_idx` to 2048 — verify against the plan's `max_width` cap.)

**Indexer itself runs BF16** (it's small; do NOT FP8 it). Only the MLA QK+PV over
the selected keys uses the b12x FP8 cache. Keep the latent runtime V-sink
(`pv @ wv_b` → `o_proj`, no stored product — `mla.py:654-660`).

### Known Step-1 limitation to fix in Step 3
The indexer key cache `_glm_idx_kcache` (`mla.py:236` def; used `915`-`920`; reset
at `1052` on `cs==0`) is a **per-module append tensor** (O(L) per call, correct
but not paged). For long generation migrate it onto the engine paged cache (mirror
how `_latent_write_paged`/`_latent_read_paged` manage the 576-wide latent).

### Suggested first-session order
1. **BF16-sparse correctness first** (`GLM_DSA_SPARSE=1`, b12x OFF): greedy gen on
   `-idx6.0`, confirm coherent + non-degenerate + sparse-vs-dense drift small at
   short context and growing gracefully. This reuses the ALREADY-wired
   `_glm_dsa_mask_scores` path — no kernel work.
2. Sweep decode tok/s vs context length on that BF16-sparse path to establish the
   O(N×2048) cost signature (does decode cost flatten vs the dense O(N²)?).
3. **Then** wire the b12x kernel to the indexer indices (the `_b12x_idx` change
   above) for the FP8 absolute-speed win; gate behind `GLM_MLA_B12X_LATENT=1` +
   `GLM_DSA_SPARSE=1`. If FP8-on-quant coherence collapses, isolate via the
   Phase-2.2 throwaway: BF16-SDPA reading an FP8-dequantized cache.
4. Log every run (command, GPUs, prompt/cache, gen token IDs, tok/s vs context,
   sparse-vs-dense drift) in `GLM/experiment_result.md`; commit completed work.
Do NOT pass dense `arange` indices to b12x (that is the proven Step B failure).

---

## Why this phase exists (the Phase 2.2 lesson — do not relitigate)

GLM-5.2 is a **DeepSeek-style Sparse Attention (DSA)** model, NOT dense. Its config
defines an **indexer** that, per query token, scores every cached position with a
small/cheap attention pass and selects the **top 2048** keys; the expensive MLA
attention then runs over only those 2048 selected keys (O(N × 2048), not O(N²)).

**Phase 2.2 Step B proved the b12x SM120 FP8 kernel is SLOWER than BF16** when run
on the latent path's *dense* attention (2.4× slower: sparse kernel forced to gather
ALL tokens). Commit `f260027`. The kernel is `sparse_mla_sm120.cu` — it is built for
sparse topk selection and is only fast when fed a *selected subset* of keys.

**Root cause:** the ExLlamaV3 GLM port (`exllamav3/architecture/glm5_moe_dsa.py`)
never implemented the DSA indexer. The arch comment literally says:
*"DSA indexer / MTP fields are present in config.json but unused here."* The
conversion therefore **silently dropped the indexer weights** — the 2.25 bpw quant
on disk has **0 indexer tensors**. With no indexer, the latent path does dense
attention, so the sparse kernel can't win. **Phase 3 = build the indexer so sparse
attention is real, then the SM120 kernel finally has its native workload.**

**Current speed to beat:** BF16 latent dense decode ≈ **28 tok/s** (flat across
context). Success in Phase 3 = decode cost that stops growing with context (sparse)
AND/OR higher absolute tok/s than 28 via the b12x FP8 sparse kernel.

### Decisions already settled (do not reopen without a new experiment_result.md entry)
- Absorbed MLA: dead on quant (Phase 2.1/2.2). Do not revive.
- b12x on DENSE latent: proven slower + breaks coherence on 2.25 bpw. Do not retry dense.
- `flash_attn` cannot serve the 576-wide latent head (head_dim > 256 cap). b12x sparse
  kernel is the intended fused path; until it's wired, latent attention is plain-torch.
- No TP over PCIe; layer split stays.
- **Indexer must be quantizable at a DIFFERENT bitrate than the body** (see Step 2).

---

## Key facts (the source of truth)

### Authoritative HF reference — READ THIS FIRST (supersedes earlier guesses)

The **authoritative** indexer implementation is the installed HF `transformers`
`GlmMoeDsaIndexer` / `GlmMoeDsaAttention`, already present in `exl_glm`:
`/home/remichu/miniconda3/envs/exl_glm/lib/python3.12/site-packages/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py`
(transformers 5.12.0). Step 1 confirmed these facts against it — treat them as
ground truth and **do not re-derive from config field names**:

- **`k_norm` is `nn.LayerNorm(128, eps=1e-6)`** (has weight **and bias**), NOT RMSNorm.
- **Indexer RoPE is NON-interleaved** (`rotate_half` / Llama-style), opposite to the
  main MLA attention's *interleaved* RoPE. The config field **`indexer_rope_interleave` is
  UNUSED** by the HF reference — ignore it.
- **topk selects over ALL causal positions — there is NO recent-token sink.** The
  config fields `index_skip_topk_offset` and `index_topk_freq` are **NOT referenced** by
  the HF forward at all; do not implement a sink.
- **Scheduling is purely `indexer_types`-driven.** `indexer_types[idx] == "full"` → the
  layer has its own `GlmMoeDsaIndexer` and computes fresh top-k; `== "shared"` → it has
  no indexer and **reuses the previous full layer's top-k selection**, threaded through
  the model forward (`prev_topk_indices` / `topk_indices`). That is the ENTIRE schedule.
- **Indexer Q reuses the MLA q-latent:** `q_resid = q_a_layernorm(q_a_proj(hidden_states))`,
  then `wq_b(q_resid)`. (ExLlamaV3's `_project_latent` now returns this `q_resid`.)
- **Scoring:** `q=wq_b(q_resid)` [S,32,128]; `k=k_norm(wk(hidden))` [S,128];
  `scores = relu(q·kᵀ * head_dim^-0.5)` per head [S,32,T]; head weights =
  `weights_proj(hidden) * n_heads^-0.5`; `index_scores = Σ_heads weight·scores` [S,T];
  causal-mask; `topk(min(2048,T))`. (wq_b is 2048→4096; wk is 6144→128; weights_proj is 6144→32.)

### Step 2 outcome (converter ✅ done + minimodel-validated; full quant pending)

Commits `ccf5563` (converter + quant script + minimodel builder + strategy smoke
  test) and `8e349a0` (calibration indexer exercise + indexer qmap fix).

What now exists (a fresh session does NOT redo this):
- **`conversion/allocation.py`** `create_q_strategy` takes `indexer_bpw` and has an
  `"indexer_bits"` branch (mirrors `head_bits`/`mtp_bits`).
- **`conversion/convert_model.py`** adds `--indexer_bits` (int, default 6) +
  validation + override entry + summary print + threads it into `create_q_strategy`.
- **`GLM/quantize_glm5_2_full_2.25bpw_2xrtx6000.sh`** sets `INDEXER_BITS` (default 6),
  a new default `OUT_DIR=...-idx6.0`, `export GLM_DSA_SPARSE=1`, and passes
  `--indexer_bits` in fresh mode.
- **`GLM/build_glm5_2_minimodel.py`** has `--keep-indexer` (keeps layer 0/1/2
  indexer tensors; layer 3 is "shared" → none).
- **`modules/mla.py`**: `_project` returns `q_resid`; `forward_nc` exercises the
  indexer linears for Hessian capture via `_glm_indexer_capture_h` (batch-robust
  stub). **`architecture/glm5_moe_dsa.py`**: `wq_b` has its own qmap
  `indexer.wq_b_wts`.

**Two findings that changed the plan (read before the full run):**
1. **`indexer_bits` is an INT, not float.** Per-tensor EXL3 `K` must be integer
   (trellis pack: `256 * K // 16`). Fractional aggregate bpw is the MIX of
   integer-K tensors (how the body hits 2.25). Sweep values 4/6/8 are all ints.
2. **The calibration exercise needed real code, not just the env flag.**
   Calibration uses the *decompressed* `forward_nc` path (`GLM_MLA_ABSORBED=0` is
   required so MLA projections capture Hessians), but the indexer was only wired
   into the *latent* paths (bsz==1). So `GLM_DSA_SPARSE=1` alone did nothing during
   calibration → KeyError. Fixed by exercising the indexer linears in `forward_nc`
   (Hessian-capture stub). ALSO: all 3 indexer Linears shared qmap `indexer.wts`,
   but `wq_b` (in=2048) ≠ `wk`/`weights_proj` (in=6144) → a shared qmap shares one
   input Hessian and needs identical in_features → RuntimeError. `wq_b` now has
   its own qmap.

**Validated (cheaply, before the full run):** strategy smoke test
(`GLM/test_step2_strategy.py`, no weights) → 63 indexer Linears at 6 bpw, body
2.265. 4-layer indexer minimodel quant (body@3 + indexer@6) → both indexer
Hessians captured, all indexer keys present (42), proxy_err ~1e-6. Dense runtime
generation on that quant PASSES (coherent, non-degenerate, no regression). Both
Step 1 gates re-pass (no regression). See `GLM/experiment_result.md` 2026-06-25.

**Full-model re-quant DONE** (run `20260625_110755`, ~7h57m, exit 0):
OUT_DIR `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`, 200 GB /
29 shards / aggregate **2.27 bpw**. **294 indexer keys** across exactly the 21
"full" layers (14/layer), all 63 indexer Linears (21×3) quantized at exactly
**6.00 bpw** with proxy_err ~1e-6; both indexer qmaps captured
(`indexer.wq_b_wts` in=2048, `indexer.wts` in=6144); k_norm weight+bias stored FP.
GPUs: physical 0+3 (RTX PRO 6000) + 4 (RTX 5090), `CUDA_VISIBLE_DEVICES=0,3,4`,
ratios 1,1,1; env `exl_glm` (cu132/torch 2.12) with `GLM_MLA_ABSORBED=0
GLM_DSA_SPARSE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_DEVICE_ORDER=PCI_BUS_ID`. Old `...-2.25bpw` baseline preserved.

**Full-model runtime E2E coherence gate DONE (PASS).** Ran
`GLM/test_full_decompressed.py` on the new `-idx6.0` quant across the 3 SM120
GPUs, both dense (`GLM_DSA_SPARSE=0`) and sparse-capture (`=1`): fully coherent
English both runs ("Hello! I am GLM, a large language model trained by Z.ai..."),
no regression vs the old `...-2.25bpw` baseline structure, degeneracy clean
(70/76 unique per 95 tok, max_run=1, no cycle/NUL/newline-collapse). Decode ≈38
tok/s steady-state (matching baseline); run-1 higher TTFT is JIT compile (known).
Sparse-vs-dense drift is a Step-3 concern (latent path unavailable on quant).
**Step 2 is fully DONE. Proceed to Step 3.**

### Step 1 outcome (✅ done, commit `98885fa`)

The indexer is **implemented and validated bit-exact vs HF**. A fresh session does
NOT re-implement Step 1. What now exists:

- **`exllamav3/architecture/glm5_moe_dsa.py`**: parses `index_n_heads`, `index_head_dim`,
  `index_topk`, `indexer_types`; `GlmMoeDsaModel._register_glm_indexer()` attaches the 5
  submodules on `"full"` layers, **gated on `config.stc.has_tensor(...wq_b.weight)`** so
  models without indexer weights (Phase-1 minimodel, the 2.25 bpw quant) stay dense and
  load unchanged. Indexer Linears already carry `qbits_key = "indexer_bits"` (ready for Step 2).
- **`exllamav3/modules/mla.py`**: `MLA._glm_indexer_forward` (the validated forward),
  `MLA._glm_dsa_topk` (full layers compute + publish via `params["_glm_dsa_topk"]`;
  shared layers reuse), `MLA._glm_dsa_mask_scores` (additive mask before softmax), and a
  per-layer indexer K-cache (`_glm_idx_kcache`, reset when `cs==0`). Wired into
  `forward_nc_latent` and `forward_cache_latent`, gated by env **`GLM_DSA_SPARSE`**
  (default **OFF** → default latent path is byte-identical to before).
- **Validation scripts** (re-runnable): `GLM/test_dsa_indexer_vs_hf.py` (gate 1:
  standalone forward vs HF, bit-exact) and `GLM/test_dsa_mask_plumbing.py` (gate 2: real
  `mla.py` methods — indexer vs HF Jaccard 0.9995, masked==gathered-over-selected, and
  sparse==dense at L≤topk).
- **Known Step-1 limitation (fix in Step 3, not Step 2):** the indexer K-cache is a
  per-module append tensor (`_glm_idx_kcache`, O(L) per call). It is correct but not
  paged; long-generation memory is fine for now but Step 3 should migrate it onto the
  engine paged cache. Do NOT touch this in Step 2.
- **Env note:** `torchaudio` was uninstalled from `exl_glm` (it was cu128 vs torch cu132
  and broke the `transformers` import chain). Do not reinstall it.

### Indexer weights — they DO exist in the HF source, were just dropped
- **HF source model:** `/home/remichu/gallama/models/GLM-5.2-Full` (BF16, full 753B).
  **110 indexer weight keys.**
- **2.25 bpw EXL3 quant:** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw`
  → **0 indexer keys** (dropped because arch didn't register them).
- **Minimodels** (`GLM-5.2-full-mini-4layer`, `GLM-5.2-exl3-3bpw-mini-4layer`) →
  **0 indexer keys** (built from layers 0,1,2,3 by the minimodel builder; even the
  HF source minimodel has no indexer tensors). ⚠️ This means **you cannot validate
  the indexer on the existing minimodel** — see Step 1's validation strategy.

### Indexer structure (from `/home/remichu/gallama/models/GLM-5.2-Full/config.json`)
```
index_n_heads: 32          # indexer attention heads
index_head_dim: 128        # per head → 32*128 = 4096 indexer q dim
index_topk: 2048           # keys selected per query token
index_topk_freq: 4         # UNUSED by HF forward (see "Authoritative HF reference")
index_skip_topk_offset: 3  # UNUSED by HF forward — NO recent-token sink
index_share_for_mtp_iteration: True
indexer_types: 78 entries  # 'full' = compute fresh; 'shared' = reuse previous (ONLY mechanism)
indexer_rope_interleave: True  # GLM indexer uses interleaved RoPE (HF PR #46842)
```
**21 "full" indexer layers among the 78 main layers** (indices into the len-78
`indexer_types`): `[0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54,
58, 62, 66, 70, 74]`. (The 110 indexer weight keys = 22×5 because the MTP layer 78
also carries one indexer set; the main 78-layer body has 21. Step 2 quant covers the
main body layers; the MTP layer 78 is still skipped for v1, as before.)
**5 tensors per indexer layer** (names under `model.layers.{i}.self_attn.indexer.`):
`wq_b.weight` (2048→4096), `wk.weight` (6144→128), `weights_proj.weight` (6144→32),
`k_norm.weight`, `k_norm.bias` (LayerNorm 128, eps=1e-6).

> The earlier ⚠️ note above is now RESOLVED — the schedule semantics were confirmed
> from the HF `modeling_glm_moe_dsa.py`; see "Authoritative HF reference".

### Key code locations (confirm line numbers — they shift across commits)
- `exllamav3/architecture/glm5_moe_dsa.py` — GLM arch module. **Indexer parsing +
  `_register_glm_indexer()` are DONE (Step 1).**
- `exllamav3/modules/mla.py` — MLA module (latent + b12x paths). **Indexer forward +
  masking are DONE (Step 1):** `_glm_indexer_forward`, `_glm_dsa_topk`,
  `_glm_dsa_mask_scores`, `_glm_indexer_cos_sin`, `_glm_indexer_cache_update`,
  `_glm_idx_kcache`. Wired into `forward_nc_latent` + `forward_cache_latent` behind
  `GLM_DSA_SPARSE`. `_project_latent` also returns `q_resid` (the indexer Q input).
  - Other latent-path points: `forward_cache_latent`, `_latent_attention_out`,
    `_ensure_latent`, `_latent_write_paged`, `_latent_read_paged`.
  - b12x sparse path (Step 3 target): `forward_cache_latent_b12x`, `_b12x_pack_new`,
    `_ensure_b12x_decode_plan`, `_ensure_b12x_cache`. Enable flag: `GLM_MLA_B12X_LATENT`
    (opt-in, default OFF).
- `exllamav3/conversion/allocation.py` `create_q_strategy(...)` — **per-module bitrate
  allocator** (the mechanism for Step 2's separate indexer bitrate). Dispatches on each
  Linear's `qbits_key`: `"bits"` (budgeted avg), `"head_bits"` (fixed), `"mtp_bits"`
  (fixed). **⚠️ Currently raises `ValueError` for any other key — including
  `"indexer_bits"` which Step 1 already set on indexer Linears.** This means: until
  Step 2 adds the branch, ANY quant of a model WITH indexer tensors will FAIL. That is
  expected and is exactly what Step 2 fixes.
- `exllamav3/conversion/convert_model.py` — the `convert.py` CLI entry. **⚠️ `--bits`
  is capped at 1–8** (`convert_model.py`: `if args.bits > 8 or args.bits < 1: error`), so
  there is **no BF16/16bpw path** — runtime E2E validation with real indexer weights is
  impossible until Step 2 produces an indexer-bearing quant. Do not try to bypass this.
- `exllamav3/architecture/minimax_m3.py:_register_index_tensors` — in-repo precedent
  (was the template for Step 1's registration; no longer needed).

### Quant driver
`GLM/quantize_glm5_2_full_2.25bpw_2xrtx6000.sh` — wraps `convert.py`. Key points:
- `IN_DIR=/home/remichu/gallama/models/GLM-5.2-Full`, `OUT_DIR` on ubuntu-extra,
  `WORK_DIR` on `/` (**OUT and WORK MUST be on different filesystems** — peak ~470 GB).
- Sets `GLM_MLA_ABSORBED=0` during quant so calibration forwards all MLA projections
  (captures their Hessians). The indexer's calibration forward must likewise be
  exercised or its weights won't get Hessians → the same KeyError class of failure.
- Usage: `./...sh fresh | resume | auto | dry-run`. Override via env (`BITS=`, etc.).

---

## Step 1 — ✅ DONE (commit `98885fa`)

Indexer arch + forward implemented and **validated bit-exact vs HF**. See
"### Step 1 outcome" above for what now exists and "### Authoritative HF reference"
for the confirmed semantics. Do NOT redo this step. **Proceed to Step 2.**

(Re-run the gates anytime: `CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_dsa_indexer_vs_hf.py` and
`PYTHONPATH=... ... python GLM/test_dsa_mask_plumbing.py`.)

---

## Step 2 — Per-module indexer bitrate in the converter; re-quant (indexer @ 6.0 bpw, body @ 2.25)

**Goal:** make the EXL3 converter quantize the indexer at a **separate, configurable
bitrate** (default **6.0 bpw**) while the body stays at the script's `BITS` (2.25),
then produce a fresh quant that *includes* the indexer.

**Why separate:** the indexer drives *which* tokens get attended. Quant noise in the
indexer silently corrupts selection → quality loss. Higher indexer bitrate (6.0 bpw)
buys selection fidelity cheaply (indexer is ~small: 22 layers × ~5 small tensors).
**The user explicitly wants the ability to sweep indexer bitrate** (e.g. 4.0 / 6.0 /
8.0) to see what holds quality — so make it a CLI knob, not a hardcoded constant.

**Mechanism (use the existing allocator, do not hack bitrates manually):**
`create_q_strategy` (`conversion/allocation.py`) dispatches on each Linear's `qbits_key`:
- `"bits"` → budgeted to the global average (`--bits`).
- `"head_bits"` → fixed to `--head_bits`.
- `"mtp_bits"` → fixed to `--mtp_bits`.
- `"indexer_bits"` → **NEW (add this branch)**, fixed to `--indexer_bits`.

**Add the `"indexer_bits"` role (most of the arch side is ALREADY done in Step 1):**
1. ✅ DONE (Step 1): each indexer Linear's `qbits_key` is already `"indexer_bits"`
   (in `glm5_moe_dsa.py:_register_glm_indexer`). The arch already registers the
   submodules gated on `stc.has_tensor`, so a quant over the full HF source WILL see
   them. You do NOT need to touch the arch.
2. In `create_q_strategy`, add a branch for `qbits_key == "indexer_bits"` mirroring the
   `head_bits`/`mtp_bits` branches, using a new `indexer_bpw` parameter. (Today this
   branch is absent → the quant raises `ValueError` on the first indexer Linear. That
   is the expected failure Step 2 fixes.)
3. In `convert_model.py`, add `--indexer_bits` (float, default **6.0**) and thread it
   into `create_q_strategy(...)` (signature gains an `indexer_bpw` arg). `print_strategy`
   must show indexer modules at 6.0 bpw, body at the script's `BITS` — verify via
   `dry-run` BEFORE the long run.
4. Make the quant script pass `--indexer_bits` (env override `INDEXER_BITS=6.0`),
   default 6.0.

**⚠️ CRITICAL — calibration must exercise the indexer (else KeyError):** the indexer
Linears only get GPTQ Hessians if their `.forward(...)` actually runs during the
calibration capture pass. Step 1's indexer forward only runs when **`GLM_DSA_SPARSE=1`**,
so the quant script/calibration MUST set `GLM_DSA_SPARSE=1` (alongside the existing
`GLM_MLA_ABSORBED=0`). Without it the indexer weights load but never contribute to a
forward → no Hessian → conversion KeyError on the indexer group. Confirm in early-module
/`dry-run` logs that the indexer Linears get qmaps captured. (If setting
`GLM_DSA_SPARSE=1` during the full calibration is too slow, an alternative is a
H-capture-only stub that forces the indexer forward — but try the env flag first.)

**⚠️ Minimodel for the runtime E2E gate needs indexer weights too.** The existing
`GLM/build_glm5_2_minimodel.py` has an `INDEXER_RE` that **strips** indexer tensors
(intentional for Phase 1). For Step 2's runtime E2E coherence gate you need a minimodel
that KEEPS the layer-0/1/2 indexer tensors (layers 0,1,2 are `"full"` indexer layers in
the 4-layer minimodel). Either add a `--keep-indexer` flag to the builder or build a new
4-layer minimodel that copies layers 0–3 WITH their `indexer.*` tensors (layer 3 is
`"shared"` → no own indexer, that's fine). Then quant that minimodel with the new
`indexer_bits` branch at, say, 6.0 bpw to validate the converter end-to-end cheaply
BEFORE the full-model quant.

**The re-quant run (fresh, full model — there is no incremental append):**
- This re-quantizes the WHOLE model from `IN_DIR` (MLA at 2.25 + indexer at 6.0).
  The indexer adds ~small weight; final bpw rises only slightly.
- Reuse `GLM/quantize_glm5_2_full_2.25bpw_2xrtx6000.sh` with a new `OUT_DIR` so the
  existing 2.25 bpw quant is NOT destroyed (e.g.
  `OUT_DIR=/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`).
- Ensure `GLM_MLA_ABSORBED=0` stays set AND the calibration forward now exercises the
  indexer (else indexer Hessians are missing → KeyError). Confirm in `--dry-run` /
  early-module logs that all indexer linears get qmaps captured.
- Disk: OUT and WORK on different filesystems, ~470 GB peak. Verify free space.

**Success gate:**
- The indexer `"indexer_bits"` branch lands; `print_strategy` / metadata log shows
  indexer modules at `INDEXER_BITS` (6.0) bpw, body at `BITS` (2.25).
- New full quant loads in ExLlamaV3 with indexer tensors present (grep the output
  safetensors index for `.indexer.` keys — ~105 for the main body: 21 layers × 5).
- **Runtime E2E coherence (now possible — this is the gate Step 1 could not run):**
  - dense-latent (`GLM_DSA_SPARSE` off) greedy generation on the new quant is
    coherent, non-degenerate, and **no regression vs the old 2.25 bpw quant**
    (proves adding+quantizing the indexer didn't break load/forward).
  - `GLM_DSA_SPARSE=1` generation on the new quant is also coherent; the attended-key
    sets match the Step-1 HF-validated indexer selection (sparse-vs-dense output drift
    should be small at short context and is expected to grow gracefully with length).
- Validate the converter CHEAPLY first on the 4-layer indexer-minimodel quant before
  committing to the full-model run.

**Commit + log:** conversion code changes, the exact quant command, OUT_DIR, GPUs,
strategy printout, final bpw, indexer-key count, and the coherence check.

**Don'ts:**
- Do NOT overwrite the existing `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw`
  (use a new OUT_DIR — it's the Phase 2.2 baseline).
- Do NOT hardcode 6.0 — it's a `--indexer_bits` knob (we want to sweep it).
- Do NOT skip the calibration-forward exercise for the indexer (KeyError risk).

---

## Step 3 — Runtime sparse MLA via b12x FP8 kernel over the selected keys (the SM120 win)

**Goal:** at decode, run the indexer → top-2048 selection (from Step 1) → feed the b12x
`sparse_mla_sm120` kernel **only those 2048 selected keys** (from Step 2's quant),
using the runtime-absorbed latent Q in and the latent V-sink out. This is the workload
the b12x kernel is natively built for → expected to finally beat BF16-dense and stop
decode cost growing with context.

**What to build:**
1. A sparse decode path that, per token: runs the Step-1 indexer forward to get the
   selected top-2048 key indices (+ always-attended recent window), then calls the
   b12x kernel with those indices (not `arange`). Reuse `_b12x_pack_new`,
   `_ensure_b12x_decode_plan`, `run_unified_decode` — the only change vs Step B's
   `forward_cache_latent_b12x` (`mla.py:598`) is the **index source**: Step B passed
   dense `arange` indices (all tokens); here pass the indexer's selected indices.
2. Indexer itself runs in BF16 (it's small; do not FP8 it). Only the MLA QK+PV over
   the selected keys uses the b12x FP8 cache. Keep the latent runtime V-sink
   (`pv @ wv_b` → `o_proj`, no stored product — rule §6).
3. Gate behind `GLM_DSA_SPARSE=1` (default OFF; dense latent stays the safe default).
   Prefill can stay on the BF16 latent SDPA path for now (Step E territory).

**Success gate (must run before claiming done):**
- **Correctness:** greedy generation with `GLM_DSA_SPARSE=1` is coherent,
  non-degenerate (no repeats/NUL/newline-collapse), AND the attended-key sets match
  the Step-1 HF-validated indexer. Compare sparse vs dense-latent output drift.
- If the FP8-on-quant coherence collapse from Step B recurs for the *attended*
  values, isolate via the throwaway path from Phase 2.2: BF16-SDPA reading an
  FP8-dequantized cache → tells you FP8-rounding vs kernel. A fallback is BF16 MLA
  over the selected keys (still wins the O(N×2048) sparse cost, just not FP8 BW).
- **Speed (the headline):** decode tok/s vs context length. Sparse win = decode cost
  ~flat as context grows (selection is O(N) cheap indexer, MLA is O(2048) fixed).
  Beat the 28 tok/s BF16-dense baseline, especially at long context (8k/16k/32k).
- Log command, GPUs, indexer bitrate, generated token IDs, tok/s vs context, and the
  sparse-vs-dense drift.

**Don'ts:**
- Do NOT pass dense `arange` indices to b12x (that's the Step B failure — slower than BF16).
- Do NOT FP8 the indexer. Do NOT fuse wv_b/o_proj into the kernel yet (profile first).
- Do NOT revive absorbed MLA. Do NOT precompute dense products of quantized weights.

---

## After Step 3
- If sparse b12x beats BF16-dense: that's the SM120 speed win — update
  `GLM/README.md` and the stable recommendation.
- If correctness holds but speed doesn't beat BF16 at short context: sparse wins
  emerge at long context; characterize the crossover (it's expected — sparse has
  fixed indexer overhead that only amortizes past some N).
- Remaining optimization levers (separate future work): CUDA-graph the steady
  decode (ExLlamaV3 graph support permitting), indexer topk sweep, prefill (Step E),
  layer-split rebalance (Step D) under the new sparse-cache headroom.
