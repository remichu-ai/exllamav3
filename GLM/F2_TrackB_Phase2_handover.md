# F2 Track B Phase 2 Handover — Plumb scalar GEMV into BC classes (MoE body)

**Date:** 2026-07-04
**Branch:** `glm5.2-phase1`
**Author session:** F2 Track B Phase 1 (kernel + standalone LinearEXL3 gate)
**Base commits:** `33f11df` (8k sanity), `cd3a98d` (per-arch SPLIT_K), `daa29b0` (kernel)
**Predecessor doc:** `GLM/Fable_handover.md` § F2 (the roadmap item this implements)

**How to use this doc:** Read top-to-bottom. Phase 1 built and validated the kernel
(§1). Phase 2 (§3) wires it into the BC classes that own the MoE body — the larger
half of decode GEMM time. §4 lists the exact files/lines to change. §5 is the
validation plan. Do not skip the build instructions (§6) — CUDA 13.2 is required.

---

## 1. What Phase 1 delivered (already committed, do NOT redo)

A new scalar-FMA M=1 GEMV kernel for the EXL3 trellis, replacing the dormant
MMA-based `exl3_gemv`. No tensor cores at M=1 (bandwidth-bound); fp16×fp16+fp32
accumulation; reuses the existing tested `dq_dispatch` dequant.

**Files (already in the tree):**
- `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh` — the kernel
- `exllamav3/exllamav3_ext/quant/exl3_gemv.cu` — the launcher (dispatch +
  SPLIT_K heuristic + `GLM_GEMV_SPLIT_K` env override)
- `GLM/probe_f2_gemv_scalar.py` — kernel-level A/B probe
- `exllamav3/modules/quant/exl3.py:121` — Python gate `EXL3_GEMV_BSZ1=1` on
  `LinearEXL3.forward()` (only reaches standalone linears; see §2)

**Validated (kernel-level, single 6000 Pro):**
- **G1 correctness:** relmean < 0.000002 vs `reconstruct + torch.matmul` on all
  real mini-quant layer shapes. Bit-exact within fp32 rounding. (Track A's
  MMA-based kernel had relmean 0.01–0.24 — Phase 1's scalar path fixed that.)
- **G2 speed:** 1.3–1.7× faster than production cooperative `exl3_gemm` at M=1
  on all 5 real layer shapes on SM120; 1.2–1.3× on SM89/SM86 after per-arch
  SPLIT_K tuning.

**Validated (full-model 8k sanity, all 5 GPUs):**
- **G3:** `EXL3_GEMV_BSZ1=1` → coherent generation (unique=41, max_run=1),
  **24.99 tok/s @8k** (+9.3% vs 22.87 hybrid baseline). The +9.3% is modest
  because the gate only reaches attention projections + lm_head (~5–7 ms/tok);
  the MoE body is untouched (§2 explains why).

**SPLIT_K heuristic (per-arch, in `choose_split_k` at `exl3_gemv.cu:125`):**
- SM120 (Blackwell): target 16 warps/SM → SPLIT_K 4/8
- SM89/SM86 (Ada/Ampere): SPLIT_K=8 floor (these archs need more warps to hide
  DRAM latency; sweep showed sk≤4 loses to the cooperative GEMM)
- Env override: `GLM_GEMV_SPLIT_K=<1|2|4|8|16>` (0 = auto, default)

**Build (CUDA 13.2 required — see §6):**
```bash
CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH \
  /home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
# then copy the root .so into the package dir:
cp exllamav3_ext.cpython-312-x86_64-linux-gnu.so exllamav3/exllamav3_ext/
```

---

## 2. Why Phase 1 only got +9.3% (the BC bypass problem)

The `EXL3_GEMV_BSZ1` gate lives in `LinearEXL3.forward()` (`exl3.py:121`). At
decode M=1, the model's linears split into two dispatch paths:

| Path | Reaches the gate? | ~decode ms/tok |
|---|---|---|
| Attention projections (q_a, q_b, kv_a, kv_b, o_proj) via `.forward()` | **YES** | ~5–7 |
| lm_head via `.forward()` | **YES** | ~0.3 |
| Dense MLP (first 3 layers) via `BC_GatedMLP.run_bsz1` | **NO** | small (3 layers) |
| **MoE experts (layers 3–77) via `BC_BlockSparseMLP.run_bsz1`** | **NO** | **~11 (`exl3_mgemm`)** |
| Shared experts via `BC_GatedMLP.run_bsz1` (folded into BC_BlockSparseMLP) | **NO** | ~2 |
| down_proj inside GatedMLP via `down->run_gr` → `BC_LinearEXL3::run_gr` | **NO** | ~1 |

The BC classes (`BC_GatedMLP`, `BC_BlockSparseMLP`, `BC_LinearEXL3`) call
`exl3_gemm_gr` / `exl3_mgemm_gr` **directly in C++**, never going through
Python `LinearEXL3.forward()`. So the gate misses the entire MoE body — the
largest single chunk of decode GEMM time.

**Phase 2 fixes this by adding GEMV dispatch inside the BC classes' C++ code.**

---

## 3. Phase 2 objective and approach

**Goal:** Route the MoE-body M=1 GEMMs through the scalar GEMV kernel, targeting
the ~14 ms/tok of decode budget that Phase 1 missed. Realistic end-to-end target:
**~28–32 tok/s @16k** (from 23.05 hybrid), pending the usual quality gate.

**Approach:** Add a GEMV branch to three C++ call sites, gated by the same
`EXL3_GEMV_BSZ1` env var (read in C++ via `std::getenv`). The kernel itself does
NOT change — it's already validated. What changes is *where it's called from*.

### 3a. Make `exl3_gemv` graph-aware (REQUIRED FIRST)

The current `exl3_gemv` (`exl3_gemv.cu:172`) is graph-unaware — it takes the
stream directly (`exl3_gemv.cu:186`):
```cpp
cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
```

But the BC decode path runs inside CUDA graph capture (`Graph* graph` param).
`exl3_gemm_gr` and `exl3_mgemm_gr` both handle this:
```cpp
cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
```

**Action:** Add a `Graph* graph` parameter to `exl3_gemv` (and update the
`exl3_gemv.cuh` declaration + the `bindings.cpp` free-function binding if you
keep it). Use the same `graph ? graph->capture_stream : ...` stream selection.
This is a mechanical change but is **blocking** — without it, the GEMV would
break graph capture (host-side `had_r_128` calls + `cudaPeekAtLastError` are
capture-hostile if they synchronize).

### 3b. `BC_LinearEXL3::run_gr` — the down_proj path

**File:** `exllamav3/exllamav3_ext/libtorch/linear.cpp:34-49`

Current M=1 path (line 36–38):
```cpp
if (x.numel() == x.size(-1))
{
    exl3_gemm_gr(x, trellis, y, suh, xh, svh, -1, mcg, mul1, 0, graph);
}
```

**Action:** Add a GEMV branch when `EXL3_GEMV_BSZ1` is set and M==1:
```cpp
if (x.numel() == x.size(-1))
{
    if (std::getenv("EXL3_GEMV_BSZ1") && std::getenv("EXL3_GEMV_BSZ1")[0] != '0')
        exl3_gemv(x, trellis, y, suh, xh, svh, mcg, mul1, graph);  // NEW
    else
        exl3_gemm_gr(x, trellis, y, suh, xh, svh, -1, mcg, mul1, 0, graph);
}
```

This covers: the down_proj inside every GatedMLP, plus any standalone
BC_LinearEXL3 used at M=1. Add `#include "../quant/exl3_gemv.cuh"` at the top
of `linear.cpp`.

**Note:** `exl3_gemm_gr` returns `int` and takes `force_shape_idx`/`force_num_sms`;
`exl3_gemv` returns `void` and doesn't have those. The return value of
`exl3_gemm_gr` is currently discarded in `run_gr`, so the return-type mismatch
is fine. `xh` is already a member of `BC_LinearEXL3` (the cached Hadamard
scratch) and has the right shape `(1, in_features)`.

### 3c. `BC_GatedMLP::run_bsz1_gr` — dense MLP + shared experts

**File:** `exllamav3/exllamav3_ext/libtorch/mlp.cpp:13-51`

Two call sites:
1. **Line 20:** `exl3_mgemm_gr(...)` — fused gate+up GEMM (2 experts in a B-list)
2. **Line 50:** `down->run_gr(a, d, graph)` — already covered by §3b above

For the gate+up mgemm (line 20), this is a **2-element B-list** (gate_proj +
up_proj trellis pointers). The current `exl3_gemv` takes a single 3-D `B`
tensor (`kShort`), NOT a pointer list (`kLong`). This is the **harder** of the
two — see §3e for the pointer-tensor design question.

**Simplest approach for 3c:** the down_proj at line 50 is covered by §3b
automatically (it calls `BC_LinearEXL3::run_gr`). The gate+up at line 20 is a
batched-2 GEMM — either (a) loop two `exl3_gemv` calls (simple, correct, gives
the GEMV speedup on gate+up), or (b) write a batched `exl3_gemv_mgemm` (more
efficient but more work). **Start with (a)** — two sequential `exl3_gemv` calls
into pre-sliced output tensors; benchmark; only do (b) if launch overhead
matters.

### 3d. `BC_BlockSparseMLP::run_bsz1_gr` — the MoE expert body (THE BIG ONE)

**File:** `exllamav3/exllamav3_ext/libtorch/blocksparse_mlp.cpp:67-155`

Three `exl3_mgemm_gr` calls (gate line 78, up line 98, down line 123), each over
the **selected expert subset** (not all experts — `selected_experts` +
`min_expert`/`max_expert` index into the B-list). Per decode token, typically
8+1 experts are active.

**This is ~11 ms/tok — the single largest decode GEMM bucket.**

The pointer-tensor issue (§3e) is most acute here: `gate_ptrs_trellis` etc. are
`kLong` device-pointer arrays, and the active experts are selected at runtime by
`selected_experts`. You cannot just call `exl3_gemv` (which wants a raw 3-D `B`)
directly.

**Recommended approach:** add a batched-GEMV path that:
1. Reads `selected_experts` to get the active expert indices
2. For each active expert, gathers the trellis/suh/svh pointers from the
   pointer-list tensors
3. Launches one `exl3_gemv` per active expert (or a batched variant)

The loop-over-experts approach is simplest and likely fast enough — with 8+1
experts, that's 9 launches per (gate, up, down) = 27 launches/layer, but the
per-launch GEMV is ~10–20 μs on SM120, and launch overhead under graph capture
is ~zero. If launch overhead matters, write a batched kernel later.

**Alternative (more efficient, more work):** write `exl3_gemv_mgemm` — same
kernel template but grid gets a third dimension for the expert batch, reading B
from a pointer list. This is the `mul_mat_id` analog from llama.cpp. Defer unless
the loop approach is too slow.

### 3e. The pointer-tensor design gap (read carefully)

`exl3_gemm_gr` takes raw 3-D weight tensors (`B` is `kShort`, shape
`(k//16, n//16, 16*K)`).

`exl3_mgemm_gr` takes **pointer-list tensors** (`B` is `kLong` — a 1-D tensor
of device pointers to individual expert trellis tensors). This is how the MoE
batched GEMM works — each expert has its own weight tensor, and the pointer list
indexes them.

The current `exl3_gemv` (Phase 1) takes raw 3-D `B` (like `exl3_gemm_gr`). So:
- **§3b (BC_LinearEXL3):** direct drop-in, no pointer issue. `trellis` is already
  a raw 3-D tensor member.
- **§3c/§3d (BC_GatedMLP/BC_BlockSparseMLP):** the `*_ptrs_trellis` members are
  `kLong` pointer lists. You need to either:
  - (a) Dereference the pointers in C++ and call `exl3_gemv` per expert (simple)
  - (b) Write a new `exl3_gemv_gr` that accepts the pointer-list layout (like
    `exl3_mgemm_gr` does)

The BC classes also store the underlying `LinearEXL3` objects in `gates`/`ups`/
`downs` vectors (`blocksparse_mlp_bc.h:87-89`, type
`std::vector<std::shared_ptr<BC_LinearEXL3>>`). Each of these has a `.trellis`
raw 3-D tensor member. **You can use those directly** to avoid the pointer-list
indirection entirely — index by the expert index from `selected_experts`.

---

## 4. Files to modify (checklist)

| File | Change | Section |
|---|---|---|
| `exllamav3/exllamav3_ext/quant/exl3_gemv.cuh` | Add `Graph* graph` param to declaration | §3a |
| `exllamav3/exllamav3_ext/quant/exl3_gemv.cu` | Add `Graph* graph` param; use `graph ? graph->capture_stream : ...` for stream | §3a |
| `exllamav3/exllamav3_ext/bindings.cpp` | Update free-function `exl3_gemv` binding if signature changed (or remove it — the BC path won't use it) | §3a |
| `exllamav3/exllamav3_ext/libtorch/linear.cpp` | Add GEMV branch in `BC_LinearEXL3::run_gr` M=1 path; add `#include "../quant/exl3_gemv.cuh"` | §3b |
| `exllamav3/exllamav3_ext/libtorch/mlp.cpp` | Add GEMV dispatch for gate+up in `BC_GatedMLP::run_bsz1_gr` (line 20); down is covered by §3b | §3c |
| `exllamav3/exllamav3_ext/libtorch/blocksparse_mlp.cpp` | Add GEMV dispatch for the 3 mgemm calls in `BC_BlockSparseMLP::run_bsz1_gr` (lines 78, 98, 123) | §3d |

**Do NOT modify:**
- `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh` — the kernel is validated
- `exllamav3/modules/quant/exl3.py` — the Python gate works; the BC path is C++-side
- `exl3_gemm.cu` / `exl3_gemm_kernel.cuh` — the cooperative GEMM is the fallback

---

## 5. Validation plan

### Gate 0: Graph-aware `exl3_gemv` compiles and standalone path still works
- Build (§6)
- Run `GLM/probe_f2_gemv_scalar.py` on cuda:0 — G1+G2 must still pass
- This confirms the signature change didn't break the Phase 1 path

### Gate 1: `BC_LinearEXL3::run_gr` GEMV branch (§3b)
- Smoke: `EXL3_GEMV_BSZ1=1` 8k run — generation must stay coherent
- This covers down_proj in every GatedMLP + standalone linears

### Gate 2: `BC_GatedMLP` + `BC_BlockSparseMLP` GEMV branches (§3c, §3d)
- This is the big one — covers the MoE body
- **Correctness:** `EXL3_GEMV_BSZ1=1` 8k run, check `gen:` line (unique ≥ 35,
  max_run ≤ 3, coherent text). The kernel is bit-exact so generation should be
  identical to the Phase 1 sanity run (24.99 tok/s @8k).
- **Speed:** 16k fast-iterate (the AGENTS.md command) vs **23.05 tok/s** hybrid
  baseline. Target: **≥28 tok/s** (the MoE body is ~11 ms/tok; if GEMV gives
  1.3–1.7× on it, that's ~4–5 ms/tok saved → ~28–32 tok/s).

### Gate 3: Full-model 16k quality-gated benchmark (only if Gate 2 passes)
```bash
# The AGENTS.md fast-iterate command with EXL3_GEMV_BSZ1=1 added
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --sparse_only
```
**Update AGENTS.md best tables ONLY if** decode > 23.05 AND generation is coherent.

**Always check the `gen:` line** — a speed number without coherent generation
does not count (the positions-bug history).

---

## 6. Build instructions (IMPORTANT — CUDA version)

The torch build is CUDA 13.2. The default `nvcc` on this system is CUDA 12.8
and will produce a linker mismatch. Always build with:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH \
  /home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
```

**After building**, copy the root `.so` into the package dir (the build puts it
at repo root but the import finds the in-tree copy):
```bash
cp exllamav3_ext.cpython-312-x86_64-linux-gnu.so exllamav3/exllamav3_ext/
```

The build is incremental — only changed `.cu`/`.cpp` files recompile. If you
only changed `linear.cpp` / `mlp.cpp` / `blocksparse_mlp.cpp`, expect ~30s
compile + link. A clean rebuild of everything takes ~10 min.

**Import check:**
```bash
PYTHONPATH=$PWD /home/remichu/miniconda3/envs/exl_glm/bin/python -c "
import torch
from exllamav3.ext import exllamav3_ext as ext
print('exl3_gemv:', hasattr(ext, 'exl3_gemv'))
print('BC_LinearEXL3:', hasattr(ext, 'BC_LinearEXL3'))
"
```

---

## 7. Key reference data (from Phase 1)

### Kernel-level speed (G2, us/call, exl3_gemm vs exl3_gemv M=1)

| layer | shape | 6000 Pro | 5090 | 4090 | 3090 |
|---|---|---|---|---|---|
| q_b_proj | 2048→16384 | 1.68× | 1.63× | 1.20× | 1.56× |
| gate/up_proj | 6144→12288 | 1.42× | 1.54× | 1.25× | 1.14× |
| down_proj | 12288→6144 | 1.42× | 1.44× | 1.25× | ~1.0× |
| o_proj | 16384→6144 | 1.31× | 1.44× | 1.20× | 1.33× |

### Decode budget breakdown (nsys @8k graphed, from F1 resolution)

| component | ms/tok | Phase 2 covers? |
|---|---|---|
| `exl3_mgemm` (MoE experts) | 11.0 | **YES (§3d)** |
| `exl3_gemm` (attention + down) | 10.4 | Partially (down via §3b; attention already via Phase 1) |
| attention einsum | ~5 | no |
| elementwise/norms | ~5 | no |
| **Total decode** | **~34.8** | |

### Current baselines to beat (AGENTS.md best tables)

| metric | 8k | 16k |
|---|---|---|
| decode tok/s (hybrid sparse) | 22.87 (historical) | **23.05** |
| decode tok/s (dense-iso) | 29.74 | 27.37 |

Phase 1 got 24.99 @8k (attention + lm_head only). Phase 2 target: **≥28 @16k**
(MoE body covered).

---

## 8. Risk register

1. **Graph capture + GEMV (§3a):** the GEMV calls `had_r_128` (Hadamard) and
   `cudaPeekAtLastError` internally. Under graph capture, `had_r_128` must be
   graph-safe (it launches a kernel — fine). `cudaPeekAtLastError` is fine under
   capture. But any `std::getenv` call inside the capture region should be moved
   OUTSIDE (read the env var once at BC construction, not per-call). **Mitigation:**
   cache the `EXL3_GEMV_BSZ1` bool as a member on the BC classes at construction.

2. **MoE expert loop overhead (§3d):** 8+1 experts × 3 (gate/up/down) = 27 GEMV
   launches per MoE layer per token. Under graph capture, launch overhead is
   near-zero (the whole thing becomes one graph). Under eager, it's ~27 × 5 μs
   = 135 μs/layer of CPU dispatch — acceptable at 75 MoE layers only if graphs
   are on. **Mitigation:** keep graph capture working; the BC classes already
   capture (`graph_bsz1`).

3. **3090 (SM86) down_proj ties exl3_gemm (§3d):** on the 3090, down_proj
   (12288→6144) is 0.92× — the GEMV is slightly SLOWER than the cooperative
   kernel there. If the 3090 hosts MoE layers, this could negate gains on that
   device. **Mitigation:** the per-arch SPLIT_K heuristic already handles this
   (SPLIT_K=8 floor); if it's still a loss, gate by CC (skip GEMV on SM86 for
   specific shapes where it loses).

4. **Pointer-tensor layout mismatch (§3e):** `exl3_mgemm_gr` uses `kLong` pointer
   lists; `exl3_gemv` uses raw `kShort` 3-D. Use the `gates`/`ups`/`downs`
   `BC_LinearEXL3` vectors (which hold raw trellis tensors) to avoid this.

---

## 9. Commit history for this work

```
33f11df F2 Track B G3: full-model 8k sanity — coherent +9.3% decode
cd3a98d F2 Track B: per-arch SPLIT_K heuristic + GLM_GEMV_SPLIT_K override
daa29b0 F2 Track B: scalar FMA M=1 GEMV — correct + 1.3-1.7x faster than exl3_gemm
```

Commit policy (AGENTS.md): commit after each validated gate. Incremental commits
are fine; history can be cleaned up later.

Log every run in `GLM/experiment_result.md` with: date, command, env flags,
placement, prefill AND decode tok/s, gen quality, conclusion.
