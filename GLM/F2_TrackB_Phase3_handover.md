# F2 Track B Phase 3 Handover — Routed MoE pointer-list GEMV (`exl3_gemv_mgemm_gr`)

**Date:** 2026-07-04
**Branch:** `glm5.2-phase1`
**Base commit:** `f4a00c1` — `F2 Track B: graph-safe GEMV Hadamards`
**Predecessors:** `GLM/Fable_handover.md` §F2, `GLM/F2_TrackB_Phase2_handover.md`, `GLM/F2_TrackB_Phase2_handover_2.md`

## 0. Current status / why this handover exists

F2 Track B is correct but has not delivered the big gain yet.

Current validated 16k fast-iterate with `EXL3_GEMV_BSZ1=1`:

- prefill: **594.1 tok/s** (TTFT 27.579s)
- decode: **23.78 tok/s**
- generation: coherent, `unique=41`, `max_run=1`

Baseline before F2 Track B: **23.05 tok/s @16k**, so current gain is only **+3.2%**.

Why: Phase 2 fixed standalone/attention linears, `BC_GatedMLP`, shared experts, and the graph-stale-Hadamard bug. But the large routed MoE expert body in `BC_BlockSparseMLP::run_bsz1_gr` still calls `exl3_mgemm_gr` for gate, up, and down:

- `exllamav3/exllamav3_ext/libtorch/blocksparse_mlp.cpp:78` gate
- `exllamav3/exllamav3_ext/libtorch/blocksparse_mlp.cpp:98` up
- `exllamav3/exllamav3_ext/libtorch/blocksparse_mlp.cpp:123` down

This routed expert body is the bucket Fable expected F2 to attack (`exl3_mgemm`, ~11 ms/tok in the nsys decode budget). The next session should implement a pointer-list/batched GEMV for these three calls.

## 1. Goal

Add a graph-safe M=1 pointer-list GEMV path for routed MoE experts:

```cpp
exl3_gemv_mgemm_gr(...)
```

and switch `BC_BlockSparseMLP::run_bsz1_gr` to use it when `EXL3_GEMV_BSZ1=1`.

Expected target after this phase: **~28 tok/s+ @16k** if routed expert GEMM really shrinks by the measured 1.15–1.3x kernel-level GEMV speedup. Fable's optimistic range was **28–32 tok/s**.

Do **not** claim success from speed alone. Generation must be coherent and the `gen:` line must be checked.

## 2. Important design constraint: do not CPU-read selected experts

The selected expert IDs are a CUDA tensor passed into `BC_BlockSparseMLP::run_bsz1_gr` as `selected_experts`. The new path must read them on-device, like `exl3_mgemm_gr` does.

Avoid this tempting but wrong shortcut:

```cpp
for each selected expert:
    read selected_experts on CPU
    call exl3_gemv(raw expert tensor)
```

That would add host readbacks/syncs and break graph capture / decode speed. It also defeats the reason `exl3_mgemm_gr` uses pointer-list tensors.

## 3. Current relevant code

### Scalar GEMV already exists

Files:

- `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh`
- `exllamav3/exllamav3_ext/quant/exl3_gemv.cu`
- `exllamav3/exllamav3_ext/quant/exl3_gemv.cuh`

Current `exl3_gemv` signature:

```cpp
void exl3_gemv(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1,
    Graph* graph
);
```

It only accepts a raw 3-D weight tensor `B` (`kShort`) and supports **M == 1**.

Phase 2 made the Hadamard calls graph-safe:

- input Hadamard records `GP_gemm_A`
- GEMV records `GP_gemm_A`, `GP_gemm_B_trellis`, `GP_gemm_C`
- output Hadamard records `GP_gemm_C` input/output for in-place replay

### Existing routed expert path uses pointer-list mgemm

`exl3_mgemm_gr` accepts pointer lists:

- `B`: `kLong` pointer-list tensor
- `suh`: `kLong` pointer-list tensor
- `svh`: `kLong` pointer-list tensor
- `indices`: CUDA tensor of selected expert IDs
- `weights`: optional routing weights (used for down projection)

The new `exl3_gemv_mgemm_gr` should mirror this API closely so `BC_BlockSparseMLP` can switch with minimal code.

## 4. Recommended implementation shape

### 4a. Add new exported function

Add to `exllamav3/exllamav3_ext/quant/exl3_gemv.cuh`:

```cpp
void exl3_gemv_mgemm_gr(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const at::Tensor& suh,
    const at::Tensor& A_had,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& indices,
    const c10::optional<at::Tensor>& weights,
    int K,
    bool mcg,
    bool mul1,
    int min_index,
    int max_index,
    Graph* graph
);
```

Use `K` only for consistency/checking; the bits can also be inferred from the pointed trellis shape if needed. Keep a non-graph wrapper only if Python tests need it.

### 4b. Tensor semantics to match `exl3_mgemm_gr`

For gate/up:

- `A` is `yi = y.unsqueeze(0)` with shape like `[1, 1, H]`
- `C` is `interm_g` or `interm_u`, shape `[num_experts_per_tok, 1, I]`
- `indices` is selected expert tensor
- `weights` is empty
- `bszm_in == 1`, `bszm_out == num_selected`
- same input row is used for every selected expert

For down:

- `A` is `interm_a`, shape `[num_experts_per_tok, 1, I]`
- `C` is `out_d`, shape `[num_experts_per_tok, 1, H]`
- `indices` is selected expert tensor
- `weights` is routing weights
- `bszm_in == bszm_out == num_selected`
- output must match current `exl3_mgemm_gr` semantics: weighted sum appears in `C[0]`, because Python later does `cfg.out_d[:1].view(x.shape)`.

### 4c. Kernel decomposition: simple and correct first

Do not try to fuse everything into one mega-kernel first. The current scalar GEMV kernel has a 16-column N tile, while output Hadamard mixes 128 output columns. That is why Phase 2 used graph-aware `had_r_128` instead of fusing Hadamard into GEMV.

Recommended first implementation: **three graph-capturable kernel stages** per projection:

1. **Input Hadamard stage**
   - New kernel similar to the Hadamard code inside `exl3_mgemm_kernel`.
   - For each selected expert slot `j`, load `mat_index = indices[j]`.
   - Apply `min_index/max_index` filtering like `exl3_mgemm_kernel`.
   - Use `suh_list[mat_index - min_index]`.
   - Input row is `A` if `bszm_in == 1`, else `A[j]`.
   - Write to `A_had[j]`.
   - `A_had` should be the existing scratch (`yh` for gate/up, `interm_a` can be reused for down input Hadamard as current code does, but be careful not to destroy values before they are needed).

2. **Batched scalar GEMV stage**
   - Reuse the existing `exl3_gemv_kernel` math, but add a `blockIdx.z` expert-slot dimension.
   - Read `B_list[mat_index - min_index]`.
   - Read `A_had[j]`.
   - Write `C[j]`.
   - Dispatch by `bits`, `cb`, and `SPLIT_K` exactly like `exl3_gemv`.

3. **Output Hadamard / optional weighting / optional final reduce**
   - For gate/up: apply output Hadamard with `svh_list[mat_index - min_index]` in-place to `C[j]`.
   - For down: apply output Hadamard and multiply by `weights[j]`, then reduce rows into `C[0]` so `out_d[:1]` is the final weighted MoE output.
   - You may split down into output-Hadamard-with-weight + reduction kernel. Correctness first.

This is more kernels than `exl3_mgemm_gr`, but under BC graph capture launch overhead is near-zero. The goal is lower GPU time by replacing underfed cooperative GEMM with scalar GEMV math.

### 4d. Graph param recording

The new function must be graph-safe. Recommended graph params:

- input Hadamard stage: record dynamic `A` and `indices` (and maybe `A_had` if not persistent)
- GEMV stage: record dynamic `A_had`, `C`, `indices`; B-list is static
- output/reduce stage: record dynamic `C`, `indices`, `weights`

You can reuse existing enum IDs if enough:

- `GP_mgemm_A`
- `GP_mgemm_C`
- `GP_mgemm_indices`
- `GP_mgemm_weights`
- `GP_gemm_A` / `GP_gemm_C` if easier for GEMV kernels
- always record `GP_end` at the end of each kernel group

If reuse becomes confusing, add explicit enum IDs in `exllamav3/exllamav3_ext/graph.cuh` such as `GP_mgemv_A_had`, but keep launch args ordered and documented. Graph update failures are almost always caused by missing/extra `GP_end` or mismatched param order.

## 5. Wire into `BC_BlockSparseMLP`

Add a cached constructor bool, analogous to `BC_LinearEXL3` / `BC_GatedMLP`:

```cpp
bool use_gemv_bsz1;
```

Read env once in the constructor/header:

```cpp
const char* e = std::getenv("EXL3_GEMV_BSZ1");
use_gemv_bsz1 = e && e[0] != '0';
```

Then in `BC_BlockSparseMLP::run_bsz1_gr`:

```cpp
if (use_gemv_bsz1) {
    exl3_gemv_mgemm_gr(... gate ...);
    exl3_gemv_mgemm_gr(... up ...);
} else {
    exl3_mgemm_gr(... gate ...);
    exl3_mgemm_gr(... up ...);
}

activation unchanged

if (use_gemv_bsz1) {
    exl3_gemv_mgemm_gr(... down with routing_weights ...);
} else {
    exl3_mgemm_gr(... down ...);
}
```

Then update `BC_BlockSparseMLP::run_bsz1` graph replay args. The current graph args are for three `exl3_mgemm_gr` calls plus optional shared experts:

```cpp
PPTR(GP_mgemm_A, y)
PPTR(GP_mgemm_indices, selected_experts)
GP_end
PPTR(GP_mgemm_A, y)
PPTR(GP_mgemm_indices, selected_experts)
GP_end
...
```

Add a separate `if (use_gemv_bsz1)` argument list. Do not try to make the old mgemm arg list accidentally work for the new multi-kernel graph until you have inspected the recorded param sequence.

Suggested debugging technique: temporarily enable graph inspection or add a one-shot print of recorded `graph_sites` IDs/counts after capture, then build the exact `PPTR` replay sequence.

## 6. Validation plan

### Gate 0 — build + existing scalar GEMV sanity

Build with CUDA 13.2:

```bash
CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH \
  /home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
cp exllamav3_ext.cpython-312-x86_64-linux-gnu.so exllamav3/exllamav3_ext/
```

Then run:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f2_gemv_scalar.py
```

This should still pass. It does **not** validate the new pointer-list path, but it catches regressions in the existing scalar GEMV.

### Gate 1 — add a focused pointer-list probe before full model

Create a small probe, e.g. `GLM/probe_f2_mgemv_routed.py`, that loads real mini-quant routed expert tensors and compares:

- `exl3_mgemm_gr` output
- new `exl3_gemv_mgemm_gr` output

Test cases:

1. gate projection, no weights
2. up projection, no weights
3. down projection, with routing weights and final reduce into row 0
4. with `min_index/max_index = -1,-1`
5. with a split interval if easy to construct

Tolerance target should be similar to scalar GEMV vs reconstruct: relmean around `1e-6` to `1e-4`. If down reduction uses a different FP accumulation order, allow a small FP-order difference but confirm greedy generation later.

### Gate 2 — 8k full-model smoke

Use tmux and log output:

```bash
tmux new -s f2-mgemv-8k
```

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
EXL3_GEMV_BSZ1=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 8192 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --sparse_only 2>&1 | tee ~/logs/f2-mgemv-8k.log
```

Quality gate: coherent generation, `unique >= 35`, `max_run <= 3`.

Current 8k comparison point after Phase 2: **25.07 tok/s**, coherent.

### Gate 3 — 16k fast-iterate benchmark

Use the AGENTS fast-iterate command with `EXL3_GEMV_BSZ1=1`.

Current target to beat:

- prefill **594.1 tok/s**
- decode **23.78 tok/s**
- coherent generation

A result only counts if it includes both prefill and decode and the `gen:` line is coherent.

## 7. Pitfalls from Phase 2

1. **Graph param ordering is fragile.** If full-model run fails with `RuntimeError: Graph update failed`, count recorded graph param groups and match `PPTR` order exactly.
2. **Hadamard stale pointers corrupt generation.** If text becomes repeated/garbled while kernel-level tests pass, suspect graph replay pointer update for Hadamard kernels.
3. **Do not update AGENTS best tables unless quality-gated speed wins.** Log all experiments in `GLM/experiment_result.md` regardless.
4. **Do not benchmark a full sweep.** One 8k smoke if needed, then one 16k fast-iterate run.
5. **This is single-sequence decode work.** It is gated on M=1 and is not intended to improve batched serving with batch 4–5 unless a later small-M GEMV variant is written.

## 8. Success definition

Minimum success:

- pointer-list probe matches `exl3_mgemm_gr`
- 8k generation coherent
- 16k generation coherent
- decode improves beyond **23.78 tok/s**

Expected/Fable-aligned success:

- 16k decode approaches **28 tok/s or higher**
- prefill remains near current baseline
- no generation degradation

Commit after validation and update `GLM/experiment_result.md`.
