# F2 Track B Phase 2 — Handover #2 (debugging the had_r_128 graph bug)

**Date:** 2026-07-04
**Branch:** `glm5.2-phase1`
**Predecessor:** `GLM/F2_TrackB_Phase2_handover.md` (the Phase 2 plan)
**Commits so far:** `191b4f4` (Step 0+1, working), `f4e8963` (Step 2 WIP, buggy)

**How to use this doc:** Read top-to-bottom. §1 is what works. §2 is the bug
blocking further progress. §3 is the fix — pick one of two approaches. §4 is
the remaining work after the fix. §5 has the exact validation commands.

---

## 2026-07-04 continuation result — had_r_128 graph bug fixed

The stale Hadamard capture bug described below is fixed in the current WIP. The implemented fix used **Approach B** rather than Approach A: making `had_r_128` graph-aware. Reason: the current scalar GEMV kernel computes one 16-column N tile per block, while the output Hadamard mixes 128 output columns, so fully fusing the output Hadamard into that kernel would require a larger kernel redesign.

Validation:
- Gate 0 `GLM/probe_f2_gemv_scalar.py`: PASSED; all 5 real shapes correct, GEMV 1.15–1.27x on RTX 4090.
- Gate 2a 8k full model with `EXL3_GEMV_BSZ1=1`: prefill 518.4 tok/s, decode 25.07 tok/s, `unique=41 max_run=1`, coherent.
- Gate 3 16k fast-iterate with `EXL3_GEMV_BSZ1=1`: prefill 594.1 tok/s (TTFT 27.579s), decode 23.78 tok/s, `unique=41 max_run=1`, coherent.

Conclusion: Step 2 (`BC_GatedMLP` gate+up GEMV + shared experts) is now quality-gated and no longer corrupts graph replay. The remaining major F2 work is still Step 3/4: a pointer-list/batched GEMV path for routed `BC_BlockSparseMLP` experts (`exl3_gemv_mgemm_gr`), because the main routed expert body still uses `exl3_mgemm_gr`.

## 1. What works (committed, validated)

### Step 0 — `exl3_gemv` is now graph-aware (commit 191b4f4)
The Phase 1 kernel is unchanged. The host launcher `exl3_gemv` (`exl3_gemv.cu:172`)
now:
- Takes a `Graph* graph` parameter
- Selects the stream: `graph ? graph->capture_stream : getCurrentCUDAStream()`
- Wraps the two `had_r_128` calls in a `CUDAStreamGuard` so they launch on the
  capture stream
- Flattens A/C to 2D `(1,K)` / `(1,N)` for `had_r_128` (BC path passes 4D tensors)
- Registers `GP_gemm_A/B_trellis/C/end` graph params (same IDs as `exl3_gemm_gr`)
  via `graph->record_param((void*)exl3_gemv_kernel<...>, GP_gemm_X, offset)` in
  the dispatch chain — this lets the BC `Graph::launch` patch A/B/C pointers at
  replay
- The Python free-function binding calls `exl3_gemv(..., nullptr)` via a wrapper

**Gate 0 (probe):** G1 bit-exact, G2 1.18–1.26x on 4090 — unchanged from Phase 1.

### Step 1 — `BC_LinearEXL3::run_gr` down_proj GEMV (commit 191b4f4)
`linear.cpp:35-49`: when `use_gemv_bsz1` (cached from `EXL3_GEMV_BSZ1` env at
construction), the M=1 path routes through `exl3_gemv` instead of `exl3_gemm_gr`.

Also fixed: `BC_LinearEXL3::xh` scratch must be half (was `out_dtype=fp32` for
down_proj). Changed `exl3.py:71` to `torch.half`. The cooperative `exl3_gemm_gr`
treats `xh` as raw half memory (casts the pointer), so it didn't care about
dtype — but `had_r_128` dispatches by dtype and requires input == output dtype.

**Gate 1 (8k benchmark):** decode=**24.97 tok/s** (+9.2% vs 22.87), unique=41,
max_run=1, coherent text. ✅ This covers down_proj in GatedMLP + shared experts
+ standalone linears.

### Why Step 1 works but Step 2 doesn't (the key insight)
Step 1 (down_proj) works because its input `a` (activation buffer) is a
**persistent pre-allocated member** of `BC_GatedMLP` — `a.data_ptr()` is the same
every call. So the Hadamard's stale capture-time pointer happens to be correct.

Step 2 (gate+up) fails because its input `x` is the **layer input**, freshly
allocated each forward call. `x.data_ptr()` changes every token. The Hadamard
kernel's input pointer is baked at capture time and never updated → reads stale
data at replay.

---

## 2. The bug: `had_r_128` is not graph-aware (commit f4e8963, Step 2 WIP)

### What happens
In `BC_GatedMLP::run_bsz1_gr`, when `use_gemv_bsz1`:
```cpp
exl3_gemv(x, gate->trellis, g, gate->suh, gate->xh, gate->svh, ...);
exl3_gemv(x, up->trellis, u, up->suh, up->xh, up->svh, ...);
```

Each `exl3_gemv` call internally does:
1. `had_r_128(A_2d, A_had_2d, suh, ...)` — input Hadamard (reads `x`, writes `xh`)
2. Launch GEMV kernel (reads `xh`, writes `gu`)
3. `had_r_128(C_2d, C_2d, ...)` — output Hadamard (reads/writes `gu`)

Under graph capture, all three kernels are recorded. The GEMV kernel's A/B/C
pointers ARE registered for update (via `GP_gemm_A/B/C`). But the `had_r_128`
kernels' input/output pointers are NOT registered — they're baked at capture.

At replay:
- The input Hadamard reads from the **capture-time** `x` pointer (stale!)
- The GEMV reads from `xh` (which the stale Hadamard just wrote stale data into)
- Result: garbage

**Symptom:** gen quality degrades from `unique=41, coherent` (Step 1) to
`unique=27, garbled` (Step 2). First token is OK (eager path before graph
capture), then garbage from token 3+ (graph replay).

### Why it's NOT the g_tensor_cache collision
`gate->xh` and `up->xh` share the same `g_tensor_cache` entry (same device +
`(1, in_features)` + half → same key → same buffer). This is fine for sequential
execution (gate writes→reads→up overwrites→reads). The real bug is the stale
input pointer in the Hadamard.

---

## 3. The fix (pick one — approach A is recommended)

### Approach A: Fuse the Hadamards into the GEMV kernel (RECOMMENDED)

Add `suh` and `svh` as kernel parameters and do the Hadamard inline, like the
cooperative `exl3_gemm_kernel` does (it calls `had_hf_r_128_inner` with
`cg::this_grid()->sync()` between phases). The GEMV kernel can do the same —
it's a single block per N-tile, so the Hadamard is just a pre-processing pass
over the input activations before the K-tile loop.

**Specifically**, add a new kernel `exl3_gemv_kernel_had` (or add a template
bool `has_suh`/`has_svh` to the existing kernel) that:
1. If `suh != nullptr`: each warp applies `had_hf_r_128_inner` to its K-slice of
   A, writing to a shared-memory or register buffer. Use `__syncthreads()` for
   the cross-warp barrier (the GEMV already uses `__syncthreads` for the
   reduction).
2. Do the GEMV accumulation using the Hadamard-transformed activations.
3. If `svh != nullptr`: apply the output Hadamard to the final C values before
   writing.

The `had_hf_r_128_inner` function (`hadamard_inner.cuh:92`) is a `__device__`
function that operates on 128 elements with one warp (32 threads × 4 elements).
The GEMV kernel has `SPLIT_K` warps, each owning a K-slice. A warp can apply
the Hadamard to its own 128-element chunks within its K-slice.

**Effort:** ~2-3 hours. The kernel change is localized to `exl3_gemv_kernel.cuh`.
The host launcher `exl3_gemv` no longer calls `had_r_128` at all (remove the
separate calls + the `CUDAStreamGuard`), passing `suh`/`svh` pointers as kernel
args instead. The graph param registration already works for the single-kernel
case (no multi-kernel param ordering issue).

**Advantage:** single kernel launch (faster), no graph-param-patching complexity
for the Hadamards, matches the cooperative kernel's proven design.

### Approach B: Make `had_r_128` graph-aware

Add a `Graph* graph` parameter to `had_r_128` (`hadamard.cu:88`). After each
kernel launch, register the input/output pointer params via `graph->record_param`.
The Hadamard kernel function pointer is `&had_hf_r_128_kernel<pre, post>` (or
`had_ff_r_128_kernel` for float).

The input pointer needs `GP_gemm_A` (same ID as the GEMV's A). The output
pointer needs a new param or reuse `GP_gemm_A_had`.

**Effort:** ~1-2 hours. Need to update all `had_r_128` callers (4 sites, but
only 2 in the GEMV path matter — the other 2 are in `run_single_expert_dq`
which doesn't use graphs).

**Disadvantage:** multiple kernel launches (slower), more graph-param entries
to manage, the `had_r_128` signature change ripples to other callers.

### Recommendation
**Do Approach A.** It's the right design — single kernel, no graph-param
complexity, proven pattern from the cooperative kernel. The GEMV is
bandwidth-bound anyway, so the Hadamard computation is free (hidden behind
memory latency).

---

## 4. Remaining work after the fix

### Step 2 (retry): gate+up GEMV in BC_GatedMLP
Already coded in `mlp.cpp` (commit f4e8963). Just needs the Hadamard fix from
§3. The gate/up `BC_LinearEXL3` members are already wired (Python + bindings).

After fixing §3, re-run Gate 2a (8k benchmark). Expected: coherent generation
matching Step 1 quality.

### Step 3: The batched MoE GEMV kernel (`exl3_gemv_mgemm_kernel`)
**This is the big prize (~11 ms/tok).** Write a new kernel in
`exl3_gemv_kernel.cuh` that extends the scalar GEMV with:
- `blockIdx.z` = expert batch dimension (like `exl3_mgemm_kernel`'s `gridDim.z`)
- `B_list`/`suh_list`/`svh_list` = pointer lists (`const uintptr_t*`)
- `B_indices` = device-memory expert indices (graph-updatable, read at runtime)
- `B_weights` = optional routing weights (for down_proj weighted accumulation)

The kernel reads `mat_index = B_indices[blockIdx.z]`, filters by `[min_index,
max_index)`, and dereferences `B_list[mat_index - min_index]`.

**Output write patterns:**
- gate/up: each expert writes to its own row `C + blockIdx.z * size_n`
- down: atomicAdd into the single output row, weighted by `B_weights[blockIdx.z]`

Host launcher `exl3_gemv_mgemm_gr` mirrors `exl3_mgemm_gr`'s signature. Graph
param registration uses `GP_mgemm_A/C/indices/weights` (same IDs so existing BC
launch args work unchanged).

**IMPORTANT for §3 fix:** The batched kernel MUST also fuse the Hadamards
(Approach A). Each expert has its own `suh`/`svh` from the pointer list. The
input Hadamard is the same for all experts (same input A), so do it once per
block. The output Hadamard is per-expert (different `svh`).

### Step 4: Wire batched kernel into `BC_BlockSparseMLP::run_bsz1_gr`
Replace the three `exl3_mgemm_gr` calls (gate line 78, up line 98, down line 123)
with `exl3_gemv_mgemm_gr` when `use_gemv_bsz1`. The graph launch args
(`PPTR(GP_mgemm_indices, ...)`) already match — no change needed to the launch
logic.

### Step 5: Full 16k benchmark + docs
The AGENTS.md fast-iterate command with `EXL3_GEMV_BSZ1=1`. Compare decode
vs 23.05 tok/s. Target: ≥28 tok/s.

---

## 5. Validation commands

### Build
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH \
  /home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
cp exllamav3_ext.cpython-312-x86_64-linux-gnu.so exllamav3/exllamav3_ext/
```

### Gate 0 (kernel-level probe, single GPU)
```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f2_gemv_scalar.py
```

### Gate 1/2a (8k smoke, all GPUs)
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
  --sparse_only
```
Check the `gen:` line: unique ≥ 35, max_run ≤ 3, coherent text.

### Gate 3 (16k fast-iterate, only after Gate 2 passes)
Same command with `--lengths 16384`. Compare decode tok/s vs **23.05**.

---

## 6. Key files (current state)

| File | State | Notes |
|---|---|---|
| `exl3_gemv.cu` | ✅ Step 0 done | Graph-aware, registers GP_gemm_A/B/C |
| `exl3_gemv.cuh` | ✅ Step 0 done | Graph* param added |
| `exl3_gemv_kernel.cuh` | ⚠️ needs §3 fix | Hadamard fusion (Approach A) |
| `linear.cpp` / `linear.h` | ✅ Step 1 done | use_gemv_bsz1 + GEMV branch |
| `mlp.cpp` / `mlp.h` | ⚠️ Step 2 WIP | gate+up GEMV coded, needs §3 fix |
| `mlp_bc.h` | ⚠️ Step 2 WIP | gate/up pybind args added |
| `blocksparse_mlp.cpp` | ⚠️ partial | shared_experts launch args updated; §3d not started |
| `exl3.py:71` | ✅ fixed | xh now torch.half |
| `mlp.py:592` | ⚠️ Step 2 WIP | gate/up BC objects passed to constructor |
| `bindings.cpp` | ✅ Step 0 done | wrapper passes nullptr for graph |
| `graph.cu` | ✅ clean | debug output removed |

---

## 7. Graph param IDs (reference)

From `graph.cuh:12-57`:
```
GP_end=0, GP_gemm_A=1, GP_gemm_B_trellis=2, GP_gemm_C=3,
GP_gemm_B_suh=4, GP_gemm_A_had=5, GP_gemm_B_svh=6,
GP_mgemm=7, GP_mgemm_A=8, GP_mgemm_C=9, GP_mgemm_indices=10,
GP_mgemm_weights=11, GP_silu_mul_x=12, ...
```

The GEMV registers: `GP_gemm_A(1)` at offset 0, `GP_gemm_B_trellis(2)` at
offset 1, `GP_gemm_C(3)` at offset 2. These match `exl3_gemm_gr`'s pattern.

The `BC_GatedMLP` launch (GEMV path) passes: `GP_gemm_A, GP_gemm_A, GP_gemm_C`
(gate input, up input, down output). The `BC_BlockSparseMLP` launch passes
`GP_mgemm_A/C/indices/weights` (unchanged from original).

---

## 8. Commit history

```
f4e8963 F2 Track B Phase 2 Step 2 WIP: gate+up GEMV in BC_GatedMLP — BUG: had_r_128 not graph-aware
191b4f4 F2 Track B Phase 2 Step 0+1: graph-aware exl3_gemv + BC_LinearEXL3 down_proj GEMV
f680c68 F2 Track B: Phase 2 handover — plumb scalar GEMV into BC classes (MoE body)
33f11df F2 Track B G3: full-model 8k sanity — coherent +9.3% decode
cd3a98d F2 Track B: per-arch SPLIT_K heuristic + GLM_GEMV_SPLIT_K override
daa29b0 F2 Track B: scalar FMA M=1 GEMV — correct + 1.3-1.7x faster than exl3_gemm
```
