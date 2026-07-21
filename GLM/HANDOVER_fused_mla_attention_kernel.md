# GLM-5.2 Fused MLA Attention Kernel — Handover

**Date:** 2026-06-28
**Worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-phase1`
**Goal:** implement a fused CUDA MLA attention kernel (`flash_attn_ext_f16<576,512>` equivalent) to close the ~2× dense decode gap vs llama.cpp.

---

## TL;DR

llama.cpp achieves ~47 tok/s dense GLM-5.2 decode at 8k. ExLlamaV3 gets ~23.6 tok/s.
A fused MLA attention kernel replacing ExL's 3-torch-op attention path (`Q@K^T + softmax + attn@V`)
is the highest-impact single optimization. Modeled after llama.cpp's `flash_attn_ext_f16<576,512>`
MMA-tiled kernel with `V_is_K_view` and GQA batching. Estimated gain: **+40-50% decode** (23.6 → ~30-35 tok/s).

---

## 1. The Opportunity

From profiling at 8k (dense, paged cache), the attention path costs:

| Region | ExLlamaV3 (ms/token) | What it does |
|--------|---------------------|--------------|
| `lat_cache` | 4.34 | Read K/V from paged cache → `[L,576]` |
| `pf_attn` | 4.44 | `Q@K^T + softmax + attn@V` (3 torch ops) |
| `pf_vdec` | 3.13 | `out_pv @ wv_b` (einsum) |
| `pf_oproj` | 2.28 | `o_proj.forward()` (EXL3 quant matvec) |
| **Total attention** | **~14.2** | |

With contiguous cache (`GLM_LATENT_CONTIG_CACHE=1`), `lat_cache` drops to 1.81 ms/token.
A fused kernel would eliminate the materialized-intermediate overhead of `pf_attn` +
combine with `pf_vdec` and part of cache read. Target: ~5-6 ms/token for attention + vdec.

llama.cpp spends ~33% of its decode time in `flash_attn_ext_f16<576,512>` at ~15.5 ms total per token,
so ~5 ms for the fused attention. This is the benchmark to match.

---

## 2. llama.cpp Reference Architecture

### 2.1 Data flow

```
Q: [576, n_head=64, 1]     ← [q_nope_absorbed (512); q_pe (64)], BF16
K: [576, 1, L]              ← [kv_cmpr (512); k_pe (64)], BF16, from contiguous K-cache
V: [512, 1, L]              ← view into K cache (first 512 dims), BF16
```

MQA: 1 KV head, 64 Q heads. `gqa_ratio = 64`.

### 2.2 Kernel dispatch

File: `ggml/src/ggml-cuda/fattn.cu` lines 136-187

For `DKQ=576, DV=512`:
- `ncols2` = `gqa_ratio` = 64 when `gqa_ratio % 16 == 0` → `ncols2=16`
- ncols1 depends on architecture: Blackwell/Ada → 16 or 4, Turing → 16, 32, or 4
- `V_is_K_view = true` (hardcoded when DKQ==576)

For 8k context on RTX 6000 Pro (SM120, Blackwell): likely `ncols1=4, ncols2=16`.

### 2.3 Kernel structure

File: `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (~1700 lines)

Template params: `<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup>`

**Tile parameters** (computed via `ggml_cuda_fattn_mma_get_*` helpers):
- `nbatch_fa`: K-sequence tiles per block iteration
- `nbatch_K2`, `nbatch_V2`: K/V shared memory tile widths
- `nbatch_combine`: output combine width
- `Q_in_reg`: whether Q fits entirely in registers (true for small head count)

**Shared memory layout** (for `nstages >= 2`):
- Q tile: `[ncols * (DKQ/2 + 4)]` half2
- K tile: `[nbatch_fa * (nbatch_K2 + 4)]` half2
- V tile: `[nbatch_fa * (nbatch_V2 + 4)]` half2 (when not `V_is_K_view`)
- Mask tile: `[ncols1 * (nbatch_fa/2 + 4)]` half2
- Combine buffer: `[nwarps * cols_per_warp * (nbatch_combine + 4)]` half2

When `V_is_K_view`, V shares K's shared memory tile (first `DV` dims).

**Algorithm** (`flash_attn_ext_f16_process_tile`):
1. Load Q tile into registers (or shared memory if `!Q_in_reg`)
2. Outer loop over K-sequence tiles (iter_k):
   a. Load K tile into shared memory via async copy (cp.async)
   b. Load V tile into shared memory (same data if V_is_K_view, skip)
   c. Load causal mask
   d. MMA compute: `Q @ K^T` → scores in registers, apply scale + mask
   e. Online softmax: exp + rescale accumulated output
   f. MMA compute: `attn @ V` → accumulate into output registers
3. Write output to global memory (or fixup buffer for cross-block tiles)

### 2.4 Key optimizations to replicate

1. **`V_is_K_view`**: When DKQ==576, V is the first 512 of K. The kernel reads `K[0:512]` from
   the same shared memory tile already loaded for QK^T. Zero extra global memory loads for V.
   This is critical for GLM-5.2 since `K = [kv_cmpr(512) | k_rope(64)]` and `V = kv_cmpr(512)`.

2. **GQA batching (ncols2)**: One block group processes `ncols2` Q heads per KV head.
   For gqa_ratio=64, one block iteration covers all 64 Q heads. This maximizes SM occupancy
   and amortizes K-cache loads across all heads.

3. **Online softmax rescaling**: Never materializes the full `scores [ncols, L]` tensor.
   Uses the standard online softmax algorithm: maintain running `max_score` and `sum_exp`,
   rescale accumulated output when a new max is found.

4. **MMA (tensor core) instructions**: Uses `mma.sync` for the 16×16 matmul tiles.
   On SM120 (Blackwell), this maps to the 5th-gen tensor cores.

5. **Async copy (cp.async)**: Overlaps global→shared memory loads with compute.

---

## 3. ExLlamaV3 Current State

### 3.1 Dense decode path

File: `exllamav3/modules/mla.py`, `forward_cache_latent` (line 1851)

```python
# Step 1: Read K-cache (paged or contiguous)
latent = _latent_read_paged(k_cache, L)        # [L, 576] float
# or: latent = _latent_write_read_contig(...)  # contiguous cache path

# Step 2: Split
V = latent[:, :512]                             # [L, 512] float
lt = latent.t()                                  # [576, L] float

# Step 3: Plain torch matmul attention (3 separate kernels)
for qs in range(0, seqlen, qsub):               # seqlen==1 for decode, single block
    scores = Qh @ lt                            # [64, 1, L] — MATERIALIZED
    scores = softmax(scores * sm_scale)          # [64, 1, L] — MATERIALIZED
    out_pv = scores @ V                          # [64, 1, 512]

# Step 4: V-decompress
out = einsum("hsd,hed->hse", out_pv, wv_b)      # [64, 1, 256]

# Step 5: o_proj
return o_proj.forward(out)                       # EXL3 quant matvec
```

### 3.2 Key types and dimensions

From `mla.py` class attributes:

| Symbol | Value | Description |
|--------|-------|-------------|
| `num_heads` | 64 | Number of attention heads |
| `num_kv_heads` | 1 | Number of KV heads (MQA) |
| `kv_lora_rank` | 512 | KV latent dimension (c_kv) |
| `qk_rope_dim` | 64 | RoPE component of Q/K |
| `head_dim` | `kv_lora_rank + qk_rope_dim` = **576** | Total Q/K head dimension in latent space |
| `v_head_dim` | 256 | Full V head dimension (after wv_b decompression) |
| `sm_scale` | `1/sqrt(576)` ≈ 0.04167 | Attention scale |
| `device` | varies | CUDA device for this layer |

### 3.3 K-cache layout

**Paged cache (default):**
- Page size: typically 256 tokens
- K cache is `[pages * 256, 576]` half-precision
- Read via `_latent_read_paged`: index-gather from scattered pages → contiguous `[L, 576]`

**Contiguous cache (`GLM_LATENT_CONTIG_CACHE=1`):**
- Private contiguous buffer `[max_tokens, 576]` half per layer
- Direct read: `buffer[:L]` → no gather overhead (~11% faster)
- Single-sequence only (Jarvis-style)
- Engine cache still allocated for bookkeeping

---

## 4. Proposed Kernel Design

### 4.1 Scope

A new CUDA kernel `glm_mla_fused_attn` that fuses attention + V-decompress in one launch:

**Inputs:**
- `Q`: `[num_heads=64, head_dim=576]` BF16 — one Q vector per head for the current token
- `K_cache`: `[L, head_dim=576]` BF16 — contiguous K-cache buffer
- `wv_b`: `[v_head_dim=256, kv_lora_rank=512]` — V-decompress weight (stored as... see below)
- `sm_scale`: float

**Output:**
- `out`: `[num_heads=64, v_head_dim=256]` BF16 — decompressed attention output

**What it replaces in `forward_cache_latent` (decode path, seqlen==1):**
1. `_latent_read_paged` / `_latent_write_read_contig` (K/V read)
2. `latent[:, :512]` split
3. `Qh @ lt` matmul
4. `softmax` + scale
5. `attn @ V` matmul
6. `einsum("hsd,hed->hse", out_pv, wv_b)` V-decompress
7. The o_proj call stays separate (EXL3 quant, harder to fuse)

### 4.2 Algorithm

Following llama.cpp's `flash_attn_ext_f16_process_tile` structure:

```
Input: Q[64, 576] in BF16, K_cache[L, 576] in BF16, wv_b[256, 512]

// Q stays in registers (64*576*2 = 72KB half → 36KB register file can hold it with
// careful allocation across warps, or use shared memory)
// For SM120: 128KB register file per SM, 64KB shared memory limit adjusted

// Output accumulator
O[64, 256] = 0 (FP32)
M[64] = -inf (FP32, running max)
L[64] = 0 (FP32, running sum_exp)

// Tile over K-sequence
for kv_block in 0..ceil(L / KV_TILE):
    // Async-load K tile [KV_TILE, 576] into shared memory
    cp_async(K_smem, K_cache + kv_block * KV_TILE * 576)

    // Compute QK^T with MMA tiles
    // Q is [64, 576] — tile over heads: 64/4 = 16 tiles of [4, 576]
    // K_smem is [KV_TILE, 576] — tile over KV_TILE dimension
    for each head_block:
        for each kv_subtile:
            S[head_block, kv_subtile] = MMA(Q_tile, K_tile^T)  // FP16 MMA → FP32 accum
            S *= sm_scale
            // Apply causal mask if prefill (for decode: no mask needed)
            // Online softmax
            m_new = max(M, row_max(S))
            O *= exp(M - m_new)
            O += MMA(softmax(S), V_tile)  // V_tile from same K_smem[:, :512]
            M = m_new
            L = L * exp(M - m_new) + row_sum(exp(S - m_new))

// After all KV tiles, O holds [64, 512] (FP32 accumulated, head_dim=kv_lora_rank=512)
// Now fuse V-decompress:
// O[64, 512] @ wv_b[256, 512]^T → [64, 256]
// This can be done as a final MMA pass over the wv_b weight

out[64, 256] = O @ wv_b^T

return out as BF16
```

### 4.3 Tile size selection

For SM120 (RTX PRO 6000 Blackwell / RTX 5090):

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| KV_TILE | 64 | 64×576×2 = 72KB shared mem. Fits in SM120 200KB SMEM with room for async double-buffer |
| HEAD_TILE | 4 | Process 4 heads per warp group. 64/4 = 16 iterations |
| MMA tile | 16×16×16 | Standard MMA shape for FP16 |
| Warps per block | 8 | 8×32 = 256 threads. 8 warps × 4-head tile = good occupancy |

Or simpler: follow llama.cpp's exact dispatch. For DKQ=576, DV=512, gqa_ratio=64 on SM120:
- ncols1=4 or 16, ncols2=16
- Use the same `ggml_cuda_fattn_mma_get_*` helper logic

### 4.4 wv_b weight handling

`wv_b` is `[v_head_dim=256, kv_lora_rank=512]` — this is a weight tensor, not per-token.

Options for the V-decompress fusion:
1. **Load wv_b on-the-fly**: Read wv_b tiles into shared memory during the final pass.
   Each tile is [256, 16] → 8KB half. Manageable.
2. **Precompute absorbed o_proj**: As noted in HANDOVER_dense_decode_llamacpp_gap.md 3B,
   compute `W_out_abs = o_proj @ wv_b` once, quantize the product, then the kernel outputs
   directly to `num_heads * v_head_dim` dimension without a separate decompress.
   **But**: o_proj is EXL3 quantized, making this non-trivial.
3. **Keep decompress separate initially**: Kernel outputs `[64, 512]`, then torch does
   `einsum` + o_proj. This is simpler and still captures the main attention fusion win.

**Recommendation:** Start with option 3 (kernel outputs `[64, 512]`), then fuse wv_b
as a second pass. The o_proj stays in Python for now (EXL3 integration is a separate lever).

### 4.5 V_is_K_view optimization

In the kernel, V is the first 512 columns of K. When a K-tile `[KV_TILE, 576]` is in shared memory:
- K uses `K_smem[:, :]` (all 576 columns)
- V uses `K_smem[:, :512]` (first 512 columns) — zero extra load

This is a key differentiator from the current torch path (which materializes V as a separate slice).

---

## 5. Integration Points

### 5.1 New files

```
exllamav3/exllamav3_ext/glm_mla_attn.cu      # CUDA kernel
exllamav3/exllamav3_ext/glm_mla_attn.cuh     # Header (if needed)
exllamav3/exllamav3_ext/bindings.cpp          # Add pybind11 binding (or add to existing file)
```

### 5.2 Python integration

File: `exllamav3/modules/mla.py`, `forward_cache_latent`

```python
# In the dense decode path (seqlen==1, _b12x_latent_wanted==False):
if os.environ.get("GLM_FUSED_MLA_ATTN", "0") != "0":
    # Q: [1, num_heads, head_dim] from _project_latent + _latent_rope
    # K_cache: contiguous [L, head_dim] half buffer  
    # wv_b: [v_head_dim, kv_lora_rank] BF16 weight
    with _region("pf_attn_fused"):
        out_pv = exllamav3_ext.glm_mla_fused_attn(
            Q.squeeze(0),           # [64, 576] half
            latent_contig,          # [L, 576] half (requires contig cache)
            self.wv_b,              # [256, 512] half
            self.sm_scale,
            L,
        )  # → [64, 512] half
    with _region("pf_oproj"):
        out = out_pv.reshape(1, self.num_heads * self.kv_lora_rank)  # [1, 64*512]
        # Then call existing o_proj if not absorbing wv_b, or skip if absorbed
```

### 5.3 Gate flags

| Env var | Default | Purpose |
|---------|---------|---------|
| `GLM_FUSED_MLA_ATTN` | 0 | Enable fused MLA attention kernel for dense decode |
| `GLM_LATENT_CONTIG_CACHE` | 0 | Already exists — contiguous K-cache (kernel needs this or gathers internally) |

**Important:** The kernel initially requires contiguous cache. Supporting paged cache inside the kernel
would add page-table indirection complexity. Since single-sequence contiguous cache costs only
~0.74 GiB extra at 8k (78 layers × [8448, 576] half) and gives +11% speed on its own,
this is a reasonable starting requirement.

### 5.4 Where in the extension build

Add to `exllamav3/exllamav3_ext/CMakeLists.txt` or the setup.py CUDAExtension:
```python
# example addition
sources.append("glm_mla_attn.cu")
```

Build with: `CUDA 13.2`, `nvcc -arch=sm_120` for SM120 optimization,
fallback `sm_86` for 3090, `sm_89` for 4090.

---

## 6. Implementation Plan

### Step 1 — Skeleton + Python binding (gate OFF)

1. Create `exllamav3/exllamav3_ext/glm_mla_attn.cu` with:
   - Kernel stub that copies Q→output via cudaMemcpy (no-op validation)
   - `glm_mla_fused_attn` function with the right signature
2. Add pybind11 binding in `bindings.cpp`
3. Rebuild extension, verify import
4. Add gate in `mla.py` with `GLM_FUSED_MLA_ATTN=1`, run minimodel no-cache forward
5. **Success criterion:** forward runs without crash, output equals Q[:, :512]

### Step 2 — Naive QK^T + softmax + PV (correctness baseline)

Implement the three operations in sequence in the kernel (materialized, like torch):
1. Load Q [64, 576] into shared memory
2. Loop over KV tiles: load K [TILE, 576], compute Q@K^T, softmax, attn@V
3. Output [64, 512]
4. **Success criterion:** bit-match torch dense path on 4-layer minimodel at L=4096, decode=16 (FP32 accumulators may differ from torch at ~1e-5 level — that's acceptable)

### Step 3 — Online softmax (fused, non-materializing)

Refactor to use online softmax:
1. Maintain running M (max), L (sum_exp), O (output) in registers
2. Per K-tile: compute scores, rescale, accumulate — never write scores to global memory
3. **Success criterion:** Same bit-match as Step 2, now using fewer registers and no intermediate tensors

### Step 4 — MMA tiles + async copy

1. Use MMA PTX instructions for the 16×16 matmul tiles
2. Use `cp.async` for global→shared K/V loads
3. Pipeline: overlap loads with compute (double-buffer shared memory)
4. **Success criterion:** Speed measurement. Should be faster than torch on minimodel.

### Step 5 — V-decompress fusion

1. After attention accumulation, add final MMA pass: `O[64, 512] @ wv_b[256, 512]^T`
2. Load wv_b tiles into shared memory, compute output [64, 256]
3. **Success criterion:** Match `einsum("hsd,hed->hse", out_pv, wv_b)` within FP16 precision

### Step 6 — Full-model validation

1. Benchmark on full model at 8k with `GLM_FUSED_MLA_ATTN=1` + `GLM_LATENT_CONTIG_CACHE=1`
2. Compare decode tok/s vs current 23.6 target
3. Run coherence/generation check: greedy decode 128 tokens, check non-degenerate
4. Test `--dense_only` path in `bench_step3_decode_vs_ctx.py`
5. **Success criterion:** >30 tok/s decode, non-degenerate generation, >50% token match with torch path

### Step 7 — Performance tuning

1. nsys trace on RTX 6000 Pro (SM120) to compare kernel mix vs llama.cpp
2. Profile shared memory usage, occupancy, memory bandwidth
3. Experiment with KV_TILE sizes (64, 128, 256)
4. Try ncols1/ncols2 variants from llama.cpp dispatch
5. Enable by default for SM120+ when stable

---

## 7. Correctness Gates

### Gate A — Minimodel bit-close (always run first)

Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`
Single GPU: `CUDA_VISIBLE_DEVICES=0` (RTX 6000 Pro, SM120)

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_DSA_SPARSE=0 \
GLM_MLA_B12X_LATENT=0 GLM_MLA_B12X_EXTEND=0 \
GLM_FUSED_MLA_ATTN=1 GLM_LATENT_CONTIG_CACHE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -c "
# Build minimodel, run cached forward with fused and torch path, compare outputs
# L=4096, decode=16, greedy sampler, no cache initial fill
"
```

Compare:
- Logits: max absolute difference < 1e-3 (FP16 noise acceptable)
- Greedy tokens: ≥ 90% match with torch path (some divergence from FP accumulate order OK)
- Both non-degenerate

### Gate B — Full-model coherence

Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
5-GPU pinned placement: `GLM/glm5_2_placement_5gpu.yaml`

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_DSA_SPARSE=0 \
GLM_MLA_B12X_LATENT=0 GLM_MLA_B12X_EXTEND=0 \
GLM_FUSED_MLA_ATTN=1 GLM_LATENT_CONTIG_CACHE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 8192 --n_warm 4 --n_meas 16 --max_chunk 512 --dense_only \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

Check: non-degenerate generation, decode tok/s > 30.

### Gate C — Full-model speed

Same command, compare against:
- Current dense target: **23.58 tok/s** (post-MoE-fix, 2026-06-28)
- llama.cpp IQ2_M: **~47 tok/s** (target to approach)

---

## 8. Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| FP16 accumulation differs from torch FP32 — tokens diverge | Gate A catches this. Accept < 1e-3 max diff like b12x extend (1.4% rel). Coherence is the real test. |
| Contiguous cache doubles memory | For Jarvis (single-user), 0.74 GiB extra is negligible. Paged-cache support can be added later. |
| SM120 shared memory limits | llama.cpp already handles this. Use same `nbatch_*` heuristics. SM120 has 200KB SMEM vs 90KB on SM89. |
| wv_b fusion is numerically unstable in FP16 | Validate with Gate A first. If problematic, keep wv_b in FP32 or skip fusion for V1. |
| Kernel only helps decode, not prefill | Correct — prefill uses b12x extend path. This is targeted at the decode gap specifically. |
| EXL3 o_proj overhead remains | Separate lever. The quant format gap is the next workstream after this kernel. |

---

## 9. Reference Files

| File | What to look at |
|------|----------------|
| `llama.cpp/ggml/src/ggml-cuda/fattn-mma-f16.cuh` | Full flash attention kernel (1700 lines). `flash_attn_ext_f16_process_tile` at line 987 is the core loop. `flash_attn_ext_f16` at line 1530 is the kernel entry. `ggml_cuda_flash_attn_ext_mma_f16_case` at line ~1710 is the dispatch with tile size computation. |
| `llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh` | Helper functions: `ggml_cuda_fattn_mma_get_nthreads`, `get_nbatch_fa`, `get_nbatch_K2`, `get_nbatch_V2`, etc. |
| `llama.cpp/ggml/src/ggml-cuda/fattn.cu` | Kernel dispatch logic. Lines 136-187 for DKQ=576 special case. |
| `llama.cpp/src/models/deepseek2.cpp` | Full GLM-5.2 graph: Q/K/V prep, wk_b absorption, wv_b decompression. Much simpler than ExL's MLA code. |
| `llama.cpp/src/llama-graph.cpp` | `build_attn_mha` at line 1782 — how v_mla (wv_b) feeds into flash_attn and post-attention mul_mat. |
| `exllamav3/modules/mla.py` | Current ExL MLA implementation. `forward_cache_latent` at line 1851 is the target to optimize. |
| `exllamav3/exllamav3_ext/` | Existing CUDA extension source. Look at existing kernels for coding style and build setup. |
| `GLM/HANDOVER_dense_decode_llamacpp_gap.md` | Full gap analysis and profiling data. |
| `GLM/experiment_result.md` | Latest benchmark results, correctness gates, fast-iterate targets. |

---

## 10. Quick-Start for a New Session

1. **Read this file completely** — it has the full plan.
2. **Read the llama.cpp reference**: `fattn-mma-f16.cuh` (especially `flash_attn_ext_f16_process_tile` and the dispatch in `fattn.cu` lines 136-187).
3. **Read the ExL target**: `mla.py` `forward_cache_latent` (line 1851) and `_latent_write_read_contig` (line 1196).
4. **Start with Step 1** — skeleton kernel + binding. Get the loop running.
5. **Use the minimodel for all correctness work.** Full model only for final speed benchmarks.
6. **Update `GLM/experiment_result.md`** after every significant result.
7. **Do NOT touch sparse/b12x code.** This is dense-only.

**Fast-iterate test command (Step 2+):**
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_DSA_SPARSE=0 \
GLM_FUSED_MLA_ATTN=1 GLM_LATENT_CONTIG_CACHE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_fused_mla_attn.py \
  -L 4096 --decode 16
```
(You'll need to create `GLM/test_fused_mla_attn.py` — model after existing test scripts like `GLM/test_b12x_extend_correctness.py`.)

---

## 11. Expected Timeline

| Step | Effort | Cumulative |
|------|--------|------------|
| 1. Skeleton | 1-2 hours | Kernel runs, no crash |
| 2. Naive fused | 2-3 hours | Bit-match minimodel |
| 3. Online softmax | 2-3 hours | No materialized scores |
| 4. MMA + async copy | 3-5 hours | Speed beats torch |
| 5. wv_b fusion | 1-2 hours | V-decompress fused |
| 6. Full-model | 1-2 hours | Benchmark ready |

Total: ~10-17 hours of focused implementation.
