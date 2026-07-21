# HANDOVER — GLM-5.2 Phase 2.1: continue from Step 4b (b12x SM120 FP8 decode kernel)

**Written:** 2026-06-24. **Branch:** `glm5.2-phase1` (worktree, see below).
**For:** a fresh session picking up Phase 2.1. Read this fully before coding.

> **Numbering:** Phase 2.1 = "MLA absorption + b12x SM120 kernel". Sequence is
> 0 → 1 → 1.1 → 2.1-pre → **2.1 (here)** → 2.2 → 2.3 → 3 → 4 → 5. The prior
> handover `HANDOVER_phase_2.1_step4.md` covered Step 4 setup; **this one supersedes
> it for where the code actually is** (it has the lazy-init bug fix and Step 4a results).

---

## TL;DR — where things stand

Phase 2.1 has **4 steps**. **Steps 1-3 and Step 4a are DONE and validated.**

- Steps 1-3 (commits up to `4bb68da`): absorption algebra, b12x FP8 byte layout,
  and the **real SM120 MLA kernel** all proven correct on real GLM-5.2 layer-0
  weights on the 5090 (kernel cos=0.999999 vs oracle). See
  `HANDOVER_phase_2.1_step4.md` for that chain.
- **Step 4a (new, this session, committed):** an **absorbed-MLA path is integrated
  into `exllamav3/modules/mla.py`** and is **correct** end-to-end through the real
  engine: absorbed vs decompressed full-model logits max|Δ|=3.9e-3, **top-1 agree,
  top-5 overlap 5/5**, and cached greedy generation is **non-degenerate (62/63
  unique)** with the **first 6 tokens matching the HuggingFace reference exactly**.

**Next: Step 4b** — swap the absorbed decode attention to the **b12x SM120 FP8
kernel** (`run_unified_decode`, already validated standalone in Step 3) so the
absorbed path is *faster* than decompressed, then close Phase 2.1. Phase 2.2
(mixed Blackwell+Ampere dispatch) comes after.

**Why 4b is still needed:** the torch absorbed path from 4a is correct but **~4×
SLOWER** than decompressed at tiny context (57 vs 234 tok/s) — einsum projections +
manual torch attention have more overhead than fused flash_attn, and the latent-
cache bandwidth win only pays off at long context. The **fused b12x FP8 kernel** is
what delivers the decode speedup.

---

## ⚠️ Read this first — where the code lives & which env

- **Worktree (NOT master):** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`,
  branch `glm5.2-phase1`. Master (`/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`)
  is the active MiniMax-M3 work and has **no GLM code**. Always `cd` to the
  worktree or set `PYTHONPATH=.../exllamav3-glm5.2`.
- **Env: `exl_glm`** — `/home/remichu/miniconda3/envs/exl_glm/bin/python`.
  **CUDA 13.2 / torch 2.12.1+cu132.** b12x needs torch>=2.12 (cu132-only).
  Do NOT use `exl_minimax` (cu128/torch2.11 — MiniMax host, b12x not importable).
- **Required env var on every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **GPUs** (`nvidia-smi`, PCI order; **verify the NAME, do not trust the ordinal**):
  - 0, 3 = **RTX PRO 6000 Blackwell**, 96 GB, **SM120** ← Step 4a ran on device 0 (free)
  - 4 = **RTX 5090**, 32 GB, **SM120** ← Steps 1-3 used this; was occupied during 4a
  - 1 = RTX 3090 (SM86), 2 = RTX 4090 (SM89) — NOT SM120; decompressed/torch fallback only.
  - b12x kernels are **SM120-only at runtime**; the PyTorch reference is the fallback.

### Standard run prefix (for any test in this phase)
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0          # RTX PRO 6000 Blackwell, SM120 (free at 4a time)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
# (add :GLM to PYTHONPATH only if a script does `from test_mla_absorbed import ...`)
```
Check `nvidia-smi` first and pick a free SM120 device (0/3/4); device occupancy changes.

---

## What Step 4a added to `modules/mla.py` (read the file; this is the map)

The `MLA` class gained an SM120-gated absorbed path alongside the Phase-1
decompressed path (decompressed is **unchanged and intact** as the fallback):

- **`__init__`**: new attrs `absorbed_ready`, `_absorbed_wanted`, `latent_cache`,
  `B_h`, `W_out_abs_h`, `W_qb_rope_h` (all None/False until used).
- **`load()`**: sets `_absorbed_wanted = self._absorbed_capable(device)`. Does NOT
  compute matrices here (see the bug below). Still allocs cache layers + RoPE as before.
- **`_ensure_absorbed()`**: on first `forward`, computes the 2 absorbed matrices
  (`B_h=[H,512,2048]`, `W_out_abs_h=[H,6144,512]`) from the loaded fp16 weights via
  `_compute_absorbed_weights()` (mirrors `test_mla_absorbed.build_absorbed_weights`,
  proven exact to ~1e-8) and allocates `latent_cache = zeros(max_tokens, 576, float)`.
- **`_absorbed_capable(device)`**: SM>=120 (or `GLM_MLA_ABSORBED=1`) AND weights are
  directly-readable `LinearFP16`. `GLM_MLA_ABSORBED=0` force-off. **NOT yet supported
  on quantized (EXL3) storage** — `inner.weight` is not the raw tensor there.
- **`forward()`**: calls `_ensure_absorbed()`; dispatches to `forward_nc_absorbed` /
  `forward_cache_absorbed` when `absorbed_ready`, else the original decompressed methods.
- **`_project_absorbed(x)`**: q_a→q_a_ln (half→float) → `Q_nope = c_q @ B_h^T` (einsum),
  `Q_rope = c_q @ W_qb_rope_h^T`; kv_a→split(512|64)→kv_a_ln → `c_kv`, `k_rope`.
- **`_absorbed_rope(...)`**: GPTJ interleaved RoPE on the 64-d rope subspace **only**
  (runs in half via the `ext.rope` kernel; absorbed matmuls in float); latent V needs none.
- **`forward_nc_absorbed`**: no-cache causal (manual scores + causal mask + softmax +
  PV @ W_out_abs_h). Used by quant calibration. `assert bsz==1`.
- **`forward_cache_absorbed`**: writes the new latent at logical positions
  `latent_cache[cs:cs+seqlen]`, attends over `[0, cs+seqlen)`; causal mask when
  `seqlen>1` (prefill), dense when `seqlen==1` (decode). `assert bsz==1`.
- **`unload()`**: frees the absorbed tensors (also clears `_absorbed_wanted`).

**The latent cache stores `[c_kv(512) | k_rope(64)]` (width 576); the latent `c_kv`
(512) is V. `sm_scale` stays `qk_head_dim^-0.5` (256^-0.5; absorption preserves the
Q·K dot product).**

### 🔴 The critical bug Step 4a found and fixed — DO NOT regress it
**Absorbed matrices must be computed lazily on first `forward`, NOT in `load()`.**
The weight tensors are filled in a **separate pass AFTER `module.load()` returns**.
Reading `inner.weight` inside `load()` reads **zeros** for the early layers (observed:
layer-0/1 `B_h` norm == 0.0, layer-2/3 nonzero by luck). Symptom: zero attention
output for layers 0-1, logits max|Δ|=9.4, top-5 overlap 0/5. The fix is the lazy
`_ensure_absorbed()` on first forward. The standalone Step-1/4a debug scripts were
always correct because they called `_compute_absorbed_weights()` *after*
`model.load()` completed. **If you move absorbed init back into load(), it will
silently break again.**

---

## The validation chain (all DONE — SM120-kernel absorbed MLA ≈ exact float32)

| Step | What | Gate | Result |
|------|------|------|--------|
| 1 | absorbed == decompressed (pure float32, real layer-0 weights) | <1e-2 | max\|Δ\|≈3e-8 |
| 2 | our 656-byte FP8 pack byte-identical to b12x; oracle within FP8 tol | pack identical; rel<0.2 | byte-identical; ~6e-3 rel |
| 3 | real SM120 kernel `run_unified_decode` vs `sparse_mla_reference` | cos>0.995 | cos=0.999999, 7.6e-6 |
| **4a** | **absorbed path in `mla.py` (torch) vs decompressed, real engine** | **top-1 agree** | **max\|Δ\|=3.9e-3, top-5 5/5; gen non-degenerate, first 6 tok == HF** |

Test scripts (all in `GLM/`):
- `test_absorbed_vs_decompressed.py` — **the Step 4a test** (Part A logits, Part B generation).
- `test_mla_absorbed.py` — Step 1 helpers (`load_weights`, `build_absorbed_weights`, …).
- `test_mla_fp8_layout.py` — Step 2 (`our_pack`, the 656-byte packer).
- `test_mla_sm120_kernel.py` — **Step 3: the standalone b12x kernel call to copy into `mla.py` for 4b.**
- `test_minimodel_generate.py` — Phase-1.1 generation test (decompressed; use `GLM_MLA_ABSORBED=0`).

---

## Step 4b — the actual deliverable (what to do next)

Replace the **decode** attention in `forward_cache_absorbed` with the b12x
`run_unified_decode` SM120 FP8 kernel (validated in Step 3), using the **torch
absorbed path (Step 4a) as the oracle**. Goal: absorbed decode **faster than
decompressed** + still non-degenerate. Concrete plan:

1. **Reuse the standalone kernel wiring from `GLM/test_mla_sm120_kernel.py`**
   (`run_kernel` + `reference_oracle`): `B12XSparseMLAScratchCaps` →
   `plan_sparse_mla_scratch` → `plan.bind(...)` → `run_unified_decode(...)`. Keep a
   cached `plan`/`storage` on the `MLA` instance (caps depend on H, head_dim=576,
   v_head_dim=512, page=64, and max_kv_rows — recompute when the active length outgrows them).
2. **Bridge the cache layout.** This is the documented main unknown. Two viable options:
   - **(A) Keep `latent_cache` as float, gather+pack per decode call.** Each decode:
     build the 656-byte uint8 cache from `latent_cache[:L]` via `our_pack`, run the
     kernel. Simple, correct, but repacks every token (OK for a first correct+fast
     cut; pack is cheap relative to attention at long context). **Recommended to start.**
   - **(B) Maintain a b12x-native uint8 cache** (`[pages,1,656]`), packed at write time
     in `forward_cache_absorbed`. Faster (no repack) but must mirror the latent writes
     and handle the page_size=64 structure. Defer until (A) is proven.
   The exl3 generator pages KV at **PAGE_SIZE=256 with a `block_table`** and supports
   eviction/free; the current torch path **ignores paging** (flat logical-position
   buffer, `assert bsz==1`, single stream). For the minimodel generation test that is
   fine. If you want full generator compatibility you must reconcile the paging, but
   **the Phase 2.1 success bar is the single-stream minimodel** — match that first.
3. **Prefill (`seqlen>1`):** either keep the torch causal path (simplest; prefill is
   one-shot) or use `run_unified_prefill` / mode `"extend"` (see
   `b12x/tests/test_attention_mla_sm120.py::_run_unified_prefill`). Torch prefill is
   acceptable for the Phase 2.1 gate; the speed win is decode.
4. **Gate:** kernel path only when SM>=120 and b12x importable; else the 4a torch path
   (which itself falls back to decompressed off-SM120). Do NOT remove the 4a torch path
   — it is the 4b oracle and the Phase-2.2 cross-arch path.
5. **Validate** with `GLM/test_absorbed_vs_decompressed.py` (now exercising the kernel
   decode): non-degenerate greedy generation AND **decode measurably faster than the
   decompressed baseline (~234 tok/s on the minimodel)** — that closes Phase 2.1.

### b12x contract recap (NSA/unified, NOT DSV4) — for 4b
- `q_all`: `(rows, H, 576)` **bf16**; H divisible by 16 (HPB=16) — GLM's 64 ✓.
- `kv_cache`/`swa_k_cache`: `(tokens, 1, 656)` **uint8**, packed `[512 FP8e4m3 nope |
  16B = 4×FP32 per-128-group scales | 128B = 64 BF16 rope]`. Use
  `GLM/test_mla_fp8_layout.py::our_pack` (byte-identical to b12x's
  `pack_mla_kv_cache_reference`).
- `sm_scale = 256^-0.5`. `v_head_dim = 512`. `swa_page_size` (page) = 64.
- Decode (single token): `selected_indices = [0..cache_len)` (dense).
- GLM gate (b12x's own): cos>0.995, O atol 3e-2. We measured cos=0.999999 (Step 3).
- `from b12x.integration.sparse_mla_scratch import B12XSparseMLAScratchCaps, plan_sparse_mla_scratch`
  `from b12x.attention.mla.kernel import run_unified_decode`
  `from b12x.attention.mla.reference import sparse_mla_reference` (oracle)

---

## Useful existing files
- `exllamav3/modules/mla.py` — the `MLA` class (decompressed + absorbed-torch). Read fully first.
- `exllamav3/cache/fp16.py` / `exllamav3/cache/cache.py` — how the paged fp16 cache is sized/attached.
- `exllamav3/modules/attention_fn/dispatch.py` — `attn_dispatch` (the decompressed path's flash_attn).
- `GLM/test_mla_sm120_kernel.py` — **the standalone b12x kernel call to copy into `mla.py` for 4b.**
- `GLM/test_mla_fp8_layout.py` — `our_pack` (the 656-byte packer) for the cache bridge.
- `GLM/test_absorbed_vs_decompressed.py` — the Step 4a test (4b's harness + oracle).
- `exllamav3/util/rope.py` — RoPE.apply (half-only `ext.rope`; positions come from `params["positions"]`).

---

## Mandatory rules (from AGENTS.md — do not skip)
- **Log every run** in `GLM/experiment_result.md`: date, code state, command,
  model/mode, GPU/`CUDA_VISIBLE_DEVICES`/allocator, cache/prefill/decode, speed,
  correctness (token symptoms if bad), conclusion + next. **Never report a speed
  result without greedy-generation correctness.**
- **Commit** completed/tested changes on `glm5.2-phase1` (incremental commits fine).
- This is **GLM-only** work; do not touch MiniMax-M3 root files or `exl_minimax`.
