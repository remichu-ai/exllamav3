# GLM-5.2 Tiled MMA MLA Attention Kernel — Implementation Handover

**Date:** 2026-06-28  
**Worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Prior commit:** `dd8592d Add gated GLM fused MLA attention baseline`  
**Goal:** replace the slow scalar fused MLA decode baseline with a llama.cpp-style tiled MMA/cp.async kernel for dense latent decode attention.

---

## TL;DR

A first gated fused MLA decode kernel now exists:

- CUDA: `exllamav3/exllamav3_ext/glm_mla_attn.cu/.cuh`
- Binding: `ext.glm_mla_attn_decode`
- Python gate: `GLM_FUSED_MLA_ATTN=1` in `exllamav3/modules/mla.py`
- Test: `GLM/test_fused_mla_attn.py`

It is **correct** but **slower than torch** because it is scalar/thread-reduction based, rereads K for 4 head groups, and does not use tensor cores. Do **not** tune that scalar kernel further except as a correctness reference. The next implementation should be a tiled MMA kernel modeled after llama.cpp `flash_attn_ext_f16<576,512>`.

Expected win target:

- Current dense ExL decode target: ~23.6 tok/s at 8k
- Desired first win: >30 tok/s at 8k
- llama.cpp reference: ~47 tok/s at 8k

---

## 1. Current Baseline Kernel Status

### 1.1 What exists now

`glm_mla_attn_decode(q, latent, out, kv_chunk_size, sm_scale)`:

Inputs:

```text
q      [64, 576] float32  contiguous
latent [L, 576]  float16  contiguous latent cache, [c_kv(512) | k_rope(64)]
out    [64, 512] float32  attention output before wv_b V-decompress
```

The scalar baseline:

1. Splits heads into 4 groups of 16 heads.
2. For each group/chunk, one block with 288 threads computes online softmax.
3. Each thread owns one pair of dimensions.
4. Uses `V_is_K_view`: V reads `latent[:, :512]` from the same row as K.
5. Reduces chunks in a second kernel.

Correctness vs torch synthetic attention is excellent:

```text
L=512:  max_abs=2.23517e-08
L=4096: max_abs=8.3819e-09
L=8192: max_abs=6.51926e-09
```

But speed is bad:

```text
L=512:  fused 0.169 ms vs torch 0.071 ms
L=4096: fused 0.328 ms vs torch 0.073 ms
L=8192: fused 0.330 ms vs torch 0.092 ms
```

Conclusion: keep it as a **reference path**, not a performance path.

### 1.2 Gate conditions in Python

`exllamav3/modules/mla.py`, `forward_cache_latent`:

```python
use_fused_mla_attn = (
    os.environ.get("GLM_FUSED_MLA_ATTN", "0") != "0" and
    seqlen == 1 and
    use_contig_cache and
    latent_contig is not None and
    not mask_dsa
)
```

So the tiled kernel can reuse the same binding and gate initially. It is dense decode only.

---

## 2. Target Kernel Design

Implement a new kernel path inside `glm_mla_attn.cu` using tensor-core MMA and shared-memory K tiles.

### 2.1 Fixed GLM dimensions

```text
H       = 64   query heads
KVH     = 1    KV head / MQA
D_QK    = 576  latent Q/K dim = c_kv 512 + rope 64
D_V     = 512  latent V dim = first 512 dims of K
D_OUT   = 512  kernel output before wv_b
q_len   = 1    decode only
```

Data layout:

```text
Q:      [64, 576]  float32 currently from Python
K:      [L, 576]   float16 contiguous cache
V:      [L, 512]   float16 view of K[:, :512]
Out PV: [64, 512]  float32 initially, later maybe half if validated
```

Important: Q is currently FP32 because `Q` in `mla.py` is built by `q_nope_abs.float()` + rope float. For tensor cores, convert Q to half/BF16 before the kernel or inside a staging kernel.

Recommended first tiled version:

- Add Python-side `Qh[:, 0, :].to(torch.half).contiguous()` for the experimental path.
- Binding signature can stay the same only if you add a second function, or relax the C++ dtype check to accept half for tiled path.
- Best clean option: add a new binding `glm_mla_attn_decode_tiled(q_half, latent_half, out_float, kv_tile, sm_scale)` and keep scalar `glm_mla_attn_decode` untouched as correctness fallback.

---

## 3. Reference Implementation to Study

Read these before coding:

```text
/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/ggml/src/ggml-cuda/fattn.cu
/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/ggml/src/ggml-cuda/fattn-mma-f16.cuh
/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh
```

Most important functions:

- `ggml_cuda_flash_attn_ext_mma_f16_case`
- `flash_attn_ext_f16`
- `flash_attn_ext_f16_process_tile`
- helper tile sizing in `fattn-common.cuh`

Special GLM/MLA path in llama.cpp:

```text
DKQ = 576
DV  = 512
V_is_K_view = true
gqa_ratio = 64
```

For `DKQ=576`, llama.cpp hardcodes/dispatches the `V_is_K_view=true` optimization, meaning V is loaded from the first 512 columns of the K shared-memory tile.

---

## 4. Architecture: What the Tiled Kernel Must Do

For each decode token:

```text
scores[h, t] = dot(Q[h, :], K[t, :]) * sm_scale
attn[h, t]   = softmax(scores[h, :])
out[h, d]    = sum_t attn[h, t] * V[t, d]
```

Where:

```text
h in [0, 64)
t in [0, L)
d in [0, 512)
```

Do not materialize `scores [64, L]` globally.

Use online softmax per head:

```text
m_old = running max
l_old = running sum exp
o_old = running weighted V accumulator

m_new = max(m_old, max(scores_tile))
alpha = exp(m_old - m_new)
p     = exp(scores_tile - m_new)
l_new = alpha * l_old + sum(p)
o_new = alpha * o_old + p @ V_tile
```

At end:

```text
out = o / l
```

---

## 5. Suggested First Tiled Kernel Shape

Do not try to perfectly port the full 1700-line llama.cpp kernel on the first pass. Implement a constrained GLM-only kernel with fixed dimensions.

### 5.1 Suggested block layout

Start with one CTA processing 16 heads and one KV tile range:

```text
HEAD_TILE = 16
KV_TILE   = 64 or 128
D_QK      = 576
D_V       = 512
```

Grid:

```text
grid.x = 4 head groups  (64 / 16)
grid.y = ceil(L / KV_TILE)
```

Then a second reduce kernel combines KV tiles per head, like the existing scalar baseline.

This is not fully optimal because each head group reloads the same K tile, but it is much simpler and should still beat the scalar baseline if MMA is used. After correctness, optimize to process more/all heads per K tile to amortize K loads.

### 5.2 Shared memory footprint

For `KV_TILE=64`:

```text
K_smem: 64 * 576 * 2 bytes = 73,728 B
```

This fits on SM120. Double buffering would be ~147 KiB, still OK on Blackwell if dynamic SMEM is set. For SM89/SM86, single-buffer may be safer first.

For `KV_TILE=128`:

```text
K_smem: 128 * 576 * 2 bytes = 147,456 B
```

This may be SM120-only and too large for older cards. Start with 64.

### 5.3 Output workspace

Reuse the same conceptual workspace as scalar baseline:

```text
workspace [64, n_chunks, 2 + 512] float32
```

Per head per chunk:

```text
workspace[h, chunk, 0]       = m
workspace[h, chunk, 1]       = l
workspace[h, chunk, 2:514]   = unnormalized O[512]
```

The existing 16 MiB `DevCtx` workspace is enough for 8k/16k with chunking:

```text
64 heads * n_chunks * 514 floats
```

At 8k with `KV_TILE=64`, `n_chunks=128`:

```text
64 * 128 * 514 * 4 = ~16.8 MiB
```

This slightly exceeds the 16 MiB workspace. Options:

1. Use `KV_TILE=128`: `~8.4 MiB` workspace.
2. Increase chunk size dynamically as scalar baseline does.
3. Write fewer chunk outputs by having each CTA process multiple KV tiles before writing one chunk result.

Recommendation: start with `KV_TILE=128` on SM120, and auto-fallback to `KV_TILE=256` if workspace would exceed `WORKSPACE_SIZE`. Later tune.

---

## 6. MMA Plan

### 6.1 Compute QK scores

For each head group and KV tile:

```text
Q_tile: [16, 576] half
K_tile: [KV_TILE, 576] half
S:      [16, KV_TILE] float
```

Use tensor cores as:

```text
S = Q_tile @ K_tile.T
```

Tile over K dimension `D_QK=576` in chunks of 16:

```text
576 / 16 = 36 MMA-K steps
```

MMA tile shape can be standard `m16n8k16` or `m16n16k16` depending on PTX/CUTE style. Since this repo already has many native kernels but not a simple MMA abstraction, options are:

1. **Port llama.cpp MMA fragments** from `fattn-mma-f16.cuh` for fixed DKQ=576/DV=512.
2. Use inline PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
3. Use WMMA API for first implementation, then replace with PTX if compiler output is poor.

Recommendation for speed of implementation: **port/adapt llama.cpp's fragment helpers** if possible. Otherwise use WMMA for correctness, knowing it may not reach target speed.

### 6.2 Softmax

After `S [16, KV_TILE]` is accumulated in FP32 registers/shared memory:

1. Multiply by `sm_scale`.
2. Row-wise max per head.
3. Online-softmax update against previous chunk state inside the CTA.
4. Compute `P @ V_tile`.

For a first chunked kernel, each CTA only handles one KV tile, so its local `m/l/O` starts empty and no within-CTA cross-tile online state is needed. The second reduce kernel does the online combination across chunks. This is simpler:

Per chunk CTA:

```text
m = rowmax(S)
P = exp(S - m)
l = rowsum(P)
O = P @ V_tile
write m, l, O to workspace
```

Reduce kernel combines chunks:

```text
m_new = max(m_acc, m_chunk)
O_acc = exp(m_acc - m_new) * O_acc + exp(m_chunk - m_new) * O_chunk
l_acc = exp(m_acc - m_new) * l_acc + exp(m_chunk - m_new) * l_chunk
```

Then `out = O_acc / l_acc`.

This two-stage design is easier and matches the scalar baseline. Later you can process multiple KV tiles per CTA to reduce workspace and launches.

### 6.3 Compute P @ V

`V_tile = K_tile[:, :512]`.

Compute:

```text
O [16, 512] = P [16, KV_TILE] @ V_tile [KV_TILE, 512]
```

This is also an MMA matmul. But `P` is FP32 from exp. Tensor cores need FP16/BF16 inputs. Options:

1. Convert `P` to half in shared memory and use MMA. This is what flash-attention kernels typically do.
2. Use FP32 scalar accumulation initially (correct but slow).
3. Use approximate exp/half probabilities; validate against torch.

Recommendation:

- First tiled V0: MMA for QK, scalar/warp-level `P@V` if needed to get correctness.
- Tiled V1: convert probabilities to half and MMA `P@V`.

Do not stop at QK-only MMA if speed is still poor; `P@V` is a major part of the work.

---

## 7. Integration Plan

### Step A — Add separate tiled binding

Add to `glm_mla_attn.cuh`:

```cpp
void glm_mla_attn_decode_tiled
(
    const at::Tensor& q,          // [64, 576] half
    const at::Tensor& latent,     // [L, 576] half
    const at::Tensor& out,        // [64, 512] float
    int kv_tile,
    float sm_scale
);
```

Add pybind in `bindings.cpp`:

```cpp
m.def("glm_mla_attn_decode_tiled", &glm_mla_attn_decode_tiled, "glm_mla_attn_decode_tiled");
```

Keep scalar `glm_mla_attn_decode` unchanged.

### Step B — Extend synthetic test

Update `GLM/test_fused_mla_attn.py`:

- Add `--impl scalar|tiled`
- For tiled path, pass `q.half().contiguous()`
- Compare tiled output to torch reference
- Print scalar/tiled/torch timings when useful

Example target command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_fused_mla_attn.py \
  -L 8192 --decode 32 --chunk 128 --impl tiled
```

### Step C — Python model gate

Initially use a separate env var:

```text
GLM_FUSED_MLA_ATTN=1
GLM_FUSED_MLA_ATTN_IMPL=tiled
GLM_LATENT_CONTIG_CACHE=1
```

In `mla.py`:

```python
impl = os.environ.get("GLM_FUSED_MLA_ATTN_IMPL", "scalar")
if impl == "tiled":
    fused_attn = ext.glm_mla_attn_decode_tiled
    q_in = Qh[:, 0, :].half().contiguous()
else:
    fused_attn = ext.glm_mla_attn_decode
    q_in = Qh[:, 0, :].contiguous()
```

Keep fallback to scalar/torch easy while debugging.

---

## 8. Correctness Gates

### Gate 1 — Synthetic exactness

Run:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_fused_mla_attn.py \
  -L 512 --decode 8 --chunk 128 --impl tiled

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_fused_mla_attn.py \
  -L 4096 --decode 16 --chunk 128 --impl tiled

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_fused_mla_attn.py \
  -L 8192 --decode 16 --chunk 128 --impl tiled
```

Expected tolerance if Q is half and probabilities are half:

```text
max_abs < 2e-3 initially acceptable
mean_abs < 1e-4 preferred
```

If using full FP32 softmax/PV after MMA QK, expect tighter.

### Gate 2 — Minimodel cached decode

Use mini model before full model. Suggested model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6
```

If that path is stale, inspect existing GLM tests and adapt the current mini model path. Compare fused tiled vs torch path logits/tokens for `L=4096`, decode 16.

Environment:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_DSA_SPARSE=0 \
GLM_MLA_B12X_LATENT=0 GLM_MLA_B12X_EXTEND=0 \
GLM_FUSED_MLA_ATTN=1 GLM_FUSED_MLA_ATTN_IMPL=tiled GLM_LATENT_CONTIG_CACHE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python <mini-test-script>
```

### Gate 3 — Full 8k benchmark only after correctness

Fast-iterate setting:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_DSA_SPARSE=0 \
GLM_MLA_B12X_LATENT=0 GLM_MLA_B12X_EXTEND=0 \
GLM_FUSED_MLA_ATTN=1 GLM_FUSED_MLA_ATTN_IMPL=tiled GLM_LATENT_CONTIG_CACHE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 8192 --n_warm 4 --n_meas 16 --max_chunk 512 --dense_only \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

Record both:

- prefill tok/s + TTFT
- decode tok/s
- generation/correctness symptoms

Do not update best target unless generation is non-degenerate.

---

## 9. Build Notes

The `exl_glm` torch build is CUDA 13.2. Default `nvcc` may point to CUDA 12.8 and fail with CUDA mismatch.

Use:

```bash
CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
```

The setup automatically compiles all `.cu` files under `exllamav3/exllamav3_ext`, so adding a new `.cu` is enough.

---

## 10. Common Pitfalls

### 10.1 Workspace overflow

`DevCtx` workspace is fixed at 16 MiB:

```text
exllamav3/exllamav3_ext/quant/exl3_devctx.cuh
#define WORKSPACE_SIZE (16*1024*1024)
```

If per-chunk workspace exceeds this, dynamically increase `kv_tile`/chunk size like scalar baseline. Do not silently write past workspace.

### 10.2 Q dtype mismatch

Current scalar binding checks `q` is `kFloat`. Tiled should probably require `kHalf`. Do not reuse the scalar function name unless the dtype handling is explicit.

### 10.3 Causal masking

Decode path has `seqlen==1` and attends to all `L=cs+1`, so no causal mask is needed. Do not implement prefill masking in the first tiled kernel.

### 10.4 DSA sparse mask

The fused dense path is disabled when `mask_dsa` is true. Do not mix DSA sparse attention into this kernel initially.

### 10.5 Numerical drift

Half Q and half probabilities will differ from torch FP32 path. Accept small drift only after checking mini/full generation is non-degenerate. Synthetic `allclose` alone is not enough.

### 10.6 K/V layout

V is not a separate tensor. It is always:

```cpp
V[t, d] = latent[t * 576 + d]  // d < 512
```

Do not load a separate V tile from global memory.

---

## 11. Performance Milestones

### Milestone 1 — correctness, any speed

- Tiled kernel passes synthetic `L=512/4096/8192`
- No model integration yet

### Milestone 2 — beats scalar baseline

Synthetic `L=8192`:

```text
tiled < 0.330 ms
```

### Milestone 3 — beats torch synthetic

Synthetic `L=8192`:

```text
tiled < 0.092 ms
```

This is not guaranteed because torch synthetic uses large cuBLAS ops outside full-model overhead, but it is a useful micro target.

### Milestone 4 — full model speed win

Full model 8k dense-only benchmark:

```text
decode > 23.58 tok/s with non-degenerate generation
```

### Milestone 5 — desired first success

```text
decode > 30 tok/s with non-degenerate generation
```

Only then update `GLM/experiment_result.md` best/current target sections.

---

## 12. Recommended Implementation Order

1. Add `glm_mla_attn_decode_tiled` binding with a stub that calls/duplicates scalar behavior or zeroes output.
2. Extend `GLM/test_fused_mla_attn.py --impl tiled`.
3. Implement QK MMA for one `[16 heads, KV_TILE]` chunk and write scores to temporary shared/global debug buffer if needed.
4. Validate QK scores vs torch for small `L=128` before softmax/PV.
5. Implement per-chunk softmax and scalar `P@V`; validate full output.
6. Replace scalar `P@V` with MMA using half probabilities.
7. Add Python model gate `GLM_FUSED_MLA_ATTN_IMPL=tiled`.
8. Run mini cached decode correctness.
9. Run full 8k fast-iterate benchmark once.
10. Log every run in `GLM/experiment_result.md` and commit.

---

## 13. Notes on Reusing llama.cpp Code

llama.cpp's kernel is more general and complex because it handles many head dims, masks, softcaps, layouts, and architecture-specific dispatch. For ExL GLM-5.2, hardcode aggressively:

```text
DKQ=576
DV=512
n_q_heads=64
n_kv_heads=1
q_len=1
causal=false for decode
V_is_K_view=true
```

This should make the port much smaller. Avoid building a generic attention framework unless needed.

Key thing to preserve from llama.cpp:

- MMA tiled QK
- Online softmax / no materialized global scores
- MMA tiled PV
- `V_is_K_view`
- K tile shared-memory reuse
- Eventually: process many/all Q heads per K tile to avoid rereading K 4 times

---

## 14. Final Reminder

The scalar fused baseline already proves the integration and math. The missing piece is tensor-core tiling. If a new tiled attempt is only scalar with different tile sizes, it will probably not help. Focus on MMA for both QK and PV, and use the existing scalar path only as a reference/fallback.
