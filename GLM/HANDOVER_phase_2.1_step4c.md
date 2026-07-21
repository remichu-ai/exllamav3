# HANDOVER — GLM-5.2 Phase 2.1: continue from Step 4c (absorbed-projection fusion)

**Written:** 2026-06-24. **Branch:** `glm5.2-phase1` (worktree). **Step 4b committed:** `b48c643`.
**For:** a fresh session. Read this fully — Step 4b's speed result is a **negative
finding** that changes the plan; do NOT re-attempt the speed gate by swapping
attention backends (it cannot work, see §4).

> **Numbering:** 0→1→1.1→2.1-pre→2.1→… Steps 1-3 + 4a + **4b (here)** are DONE.
> This supersedes `HANDOVER_phase_2.1_step4b.md` for where the code actually is.

---

## TL;DR

- **Step 4b DONE & correct.** The b12x SM120 FP8 decode kernel
  (`run_unified_decode`) is integrated into `modules/mla.py` absorbed decode.
  Generation is non-degenerate, identical token stream to the torch path, first 6
  tok == HF. The real integration challenge — the **kernel recompiles per indices
  width** — is fixed (fixed-width indices + incremental FP8 pack).
- **The Phase 2.1 speed gate is NOT met and CANNOT be met by attention swaps.**
  absorbed-b12x ≈ **46 tok/s flat** (L=512→8192) vs decompressed 195–252 tok/s.
  The bottleneck is the **float32 absorbed projection einsums** (`B_h`, `W_out_abs`),
  not attention/KV-bandwidth. The b12x kernel is only **7.7%** of decode time.
- **Next (Step 4c, proposed): fuse the absorbed projections** (collapse einsums to
  batched GEMMs in fp16 + vectorize the FP8 pack) and re-measure the crossover.
- **Strategic question to resolve first:** is absorbed MLA worth it for exl3 at all?
  Its only real upside is VRAM (smaller KV cache for long context on the 744B
  model). Until projections are fused it is 4–5× slower, so decompressed stays the
  simple+fast default. See §6.

---

## ⚠️ Read first — where the code lives & which env
- **Worktree (NOT master):** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch
  `glm5.2-phase1`. Master has no GLM code. `cd` here or set `PYTHONPATH`.
- **Env: `exl_glm`** — `/home/remichu/miniconda3/envs/exl_glm/bin/python`.
  CUDA 13.2 / torch 2.12.1+cu132. b12x needs torch>=2.12. **Do NOT use `exl_minimax`.**
- **Every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **GPUs** (verify NAME, not ordinal): 0,3 = RTX PRO 6000 Blackwell (SM120, 96 GB);
  4 = RTX 5090 (SM120, 32 GB); 1 = RTX 3090 (SM86), 2 = RTX 4090 (SM89) — NOT SM120.
  4b ran on device 0. b12x kernels are SM120-only.
- **Standard prefix:**
  ```bash
  cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
  ```

---

## 1. What Step 4b added to `modules/mla.py`
- **`_pack_mla_kv(c_kv, k_rope)`** (module-level): 656-byte NSA FP8 packer,
  byte-identical to `GLM/test_mla_fp8_layout.py::our_pack`.
- **`MLA` attrs** (`__init__`): `_b12x_wanted`, `_b12x_plan`, `_b12x_storage`,
  `_b12x_cache` (`[max_tokens,1,656]` uint8), `_b12x_idx` (`[1,max_tokens]` int32).
- **`load()`**: sets `_b12x_wanted = _absorbed_wanted and _b12x_decode_capable(device)`.
- **`_b12x_decode_capable(device)`**: SM>=120 + `b12x` importable;
  `GLM_MLA_B12X_DECODE=0` force-off (→4a torch), `=1` force-on.
- **`_ensure_b12x_decode_plan()`**: one scratch plan sized for `max_tokens` +
  fixed-width `_b12x_cache` + fixed `_b12x_idx=arange(max_tokens)`.
- **`_b12x_pack_new(c_kv,k_rope,cs,seqlen)`**: packs new latent rows into the
  persistent uint8 cache at `[cs:cs+seqlen]` (prefill + decode).
- **`_forward_cache_absorbed_b12x(Q,L)`**: bf16 query → `run_unified_decode` over
  `_b12x_cache[0:L]` via fixed idx + runtime length → `einsum(rhd,hod->ro)` out.
- **`forward_cache_absorbed`**: after the latent write, if `_b12x_wanted` mirrors
  into the uint8 cache; decode (`seqlen==1`) returns `_forward_cache_absorbed_b12x`;
  prefill + b12x-disabled decode keep the 4a torch path.
- **`unload()`**: frees the b12x tensors.
- The 4a absorbed-torch path and the Phase-1 decompressed path are UNCHANGED.

## 2. 🔴 The recompile fix — DO NOT regress it
`run_unified_decode`'s cute-DSL specializes on the indices **WIDTH** (`topk` =
`swa_indices.shape[1]`) and `num_splits`. A changing width → ~1–2 s **recompile**
each call. Naively passing `idx=arange(L)` (width=L, one per generation token) made
decode **0.88 s/token**. **The width MUST stay constant** (= `max_tokens`); vary
only the runtime `swa_topk_lengths` (0.4–0.5 ms/call after one compile). Verified:
repeated identical topk → 0.4 ms; increasing topk per call → 1.7–1.9 s spikes.

## 3. Validated correctness (all PASS)
- **Probe** `GLM/probe_sm120_decode_arbitrary_len.py`: kernel vs torch absorbed
  oracle, real layer-0 weights, L∈{100,137,200,256,512,1024} → cos 0.9997–0.9998,
  max|d| 4.5e-5–1.7e-4. Kernel handles **non-multiple-of-64 L** via `swa_topk_lengths`.
- **Step 4a test** `GLM/test_absorbed_vs_decompressed.py` (b12x active): Part A
  max|Δ|=3.9e-3 top-1 agree; Part B non-degenerate 62/63 unique, token stream
  identical to torch path, first 6 tok == HF.
- Kernel/absorbed correctness validated to **L=1024** (probe) and generation to
  **L<135** (4a test). Long-context generation (L>1024) was benched for SPEED only
  — not yet generation-correctness-checked (low risk: same pack/projections).

## 4. 🔴 The speed result — a NEGATIVE finding (do not re-litigate via attention)
absorbed-b12x is **flat ~46 tok/s across L=512→8192** (not bandwidth-bound) and is
SLOWER than absorbed-torch (60 tok/s) at all L; both are 4× slower than decompressed.
Full table (`GLM/bench_decode_long_context.py`, decode tok/s):

| L | decompressed | absorbed-torch | absorbed-b12x |
|---|---|---|---|
| 512 | 252.1 | 59.9 | 47.0 |
| 4096 | 222.6 | 59.8 | 46.3 |
| 8192 | 195.4 | 59.5 | 45.5 |

**Why:** `GLM/profile_b12x_decode.py` (16 tok @ L=4096, 673 ms ≈ 42 ms/tok):
absorbed-projection **einsums** (`einsum`/`bmm`/`mm`) ≈ **56–80%**; FP8
pack/elementwise+copy ≈ 30%; **b12x kernel only 52 ms/673 ms = 7.7%**. The kernel
is irrelevant to the total. The projections (`B_h` q-side ~67 MMAC, `W_out_abs`
o-side ~201 MMAC) run as **raw float32 torch einsums** vs decompressed's fused exl3
`Linear` kernels. The 50×-smaller latent cache advantage is swamped. Also: torch's
batched-GEMM for single-query decode already matches the b12x kernel at L≤8192, and
the b12x path adds FP8-pack overhead torch doesn't pay → b12x < torch here.

**Implication:** no attention-backend change (FlashInfer, multi-split, native
fp16-attn) can make absorbed beat decompressed until the projections are fused.

## 5. Proposed Step 4c — fuse the absorbed projections (the actual speed lever)
1. **`B_h` projection**: `einsum("bsd,hod->bhso", c_q, B_h)` → a single GEMM
   `c_q [s,2048] @ B_h_flat[2048, H*512]` then reshape `[s,H,512]`, in **fp16**
   (B_h computed once in fp32, stored fp16). Similarly `W_qb_rope`.
2. **`W_out_abs` projection**: `einsum("rhd,hod->ro", PV, W_out_abs)` →
   `PV_flat[1, H*512] @ W_out_abs_flat[H*512, hidden]`, fp16.
3. **FP8 pack**: replace the 4-group Python loop in `_pack_mla_kv` with a
   vectorized group-quant (one kernel) to cut the ~30% pack/copy cost.
4. **Re-bench** with `GLM/bench_decode_long_context.py`; find the crossover L vs
   decompressed. If absorbed-b12x stays flat but at a much higher rate (e.g.
   >300 tok/s) it can overtake decompressed's degrading curve at large L.
- Keep the 4a torch path + decompressed path as oracles/baselines.

## 6. Strategic question to resolve BEFORE Step 4c
Is absorbed MLA worth pursuing for exl3 at all?
- **Pro:** 50× smaller KV cache (656 B vs 32 KB/tok) → fits far longer context in
  VRAM on the 744B model. Possibly necessary for target context lengths.
- **Con:** 4–5× slower until projections are fused; more complex code; single-stream
  only (no `block_table` paging yet — flat `latent_cache`); quantized (EXL3) weight
  storage NOT supported by absorption (`_absorbed_capable` requires directly-readable
  `LinearFP16`).
- **Decision point:** if VRAM is the binding constraint, do Step 4c + add EXL3 weight
  support + paging. If not, **keep decompressed** (simpler, faster, already works on
  quant) and shelve absorbed. Recommend confirming the target context length / VRAM
  budget for the full model before investing in 4c.

## 7. Useful files
- `exllamav3/modules/mla.py` — `MLA` (decompressed + absorbed-torch + absorbed-b12x).
- `GLM/test_absorbed_vs_decompressed.py` — 4a/4b correctness test (harness + oracle).
- `GLM/bench_b12x_decode.py` — tiny-context steady-state decode bench (warmup).
- `GLM/bench_decode_long_context.py` — decode tok/s vs L.
- `GLM/profile_b12x_decode.py` — torch.profiler op breakdown.
- `GLM/probe_sm120_decode_arbitrary_len.py` — kernel-contract probe (arbitrary L).
- `GLM/test_mla_sm120_kernel.py` / `test_mla_fp8_layout.py` / `test_mla_absorbed.py`
  — Steps 3/2/1 standalone references.

## Mandatory rules (AGENTS.md)
- Log every run in `GLM/experiment_result.md`. **Never report speed without
  greedy-generation correctness.** Step 4b's entry is the current end of that log.
- Commit completed/tested changes on `glm5.2-phase1`.
- GLM-only work; do not touch MiniMax-M3 root files or `exl_minimax`.
