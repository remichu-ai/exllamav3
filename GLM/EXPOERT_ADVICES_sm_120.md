# SM120 MLA Optimization Handoff for ExLlamaV3 / GLM-5.2

**Date:** 2026-06-25  
**Target model:** GLM-5.2 / `GlmMoeDsaForCausalLM`  
**Target hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition + RTX 5090, compute capability 12.x / SM120  
**Target runtime:** ExLlamaV3 with EXL3 / trellis quantized weights, around 2.25 bpw  
**Main goal:** Get correct long-context MLA decode with small latent KV cache, then recover SM120 FP8 attention performance.

---

## 0. Executive recommendation

The best near-term path is:

1. **Do not continue with the precomputed absorbed MLA path as the main route.**  
   It is structurally fast but numerically unsafe with EXL3 quantized weights because it precomputes dense products involving quantized matrices.

2. **Use the latent MLA path as the correctness baseline.**  
   Cache only `[c_kv, k_rope]`, keep `kv_b` as a runtime quantized matmul, and never store precomputed `kv_b^T @ q_b` or `o_proj @ kv_b` products.

3. **Before modifying b12x directly, evaluate FlashInfer's SM120 sparse MLA implementation.**  
   FlashInfer PR `#3395` was merged on 2026-06-15 and explicitly targets SM120/SM121 sparse MLA for DSv3.2 / GLM-style `d_qk=576`, including FP8 packed KV, decode, prefill, GLM arbitrary FP32 scale format, and existing Python MLA API routing.

4. **Spend most ExLlamaV3-specific engineering effort on the quantized projection glue around the attention kernel.**  
   The hard custom work is probably not QK/PV attention anymore; it is:
   - runtime `q_nope @ kv_b_k` absorption without precomputed dense products,
   - correct FP8 latent KV packing / scaling,
   - runtime latent output expansion through `kv_b_v`,
   - integration with `o_proj`,
   - CUDA graph / low-launch-overhead decode.

The practical first milestone should be:

```text
latent BF16 correctness path
  -> latent FP8 cache validation
  -> FlashInfer SM120 sparse MLA call from ExLlamaV3
  -> fused projection / packing glue
  -> graph-captured steady decode
```

---

## 1. Source assumptions from the supplied brief

The supplied model/runtime brief states:

- GLM-5.2 uses DeepSeek-style MLA.
- Per attention layer:
  - `hidden_size = 6144`
  - `num_heads = 64`
  - `qk_head_dim = 256`
  - `qk_nope_head_dim = 192`
  - `qk_rope_head_dim = 64`
  - `v_head_dim = 256`
  - `kv_lora_rank = 512`
  - `q_lora_rank = 2048`
  - `num_hidden_layers = 78`
  - RoPE is GPT-J-style interleaved and applies only to the 64-d RoPE subspace.
- The model is quantized to EXL3 / trellis around 2.25 bpw.
- The quantized model is around 199 GB.
- Hardware is 3 SM120 GPUs:
  - 2x RTX PRO 6000 Blackwell Workstation Edition, around 96 GB each.
  - 1x RTX 5090, 32 GB.
- Current deployment uses layer split, not tensor parallelism:
  - GPU0: roughly layers 1-31.
  - GPU1: roughly layers 32-67.
  - GPU2: roughly layers 68-80.
- After weight load, only around 11 GB aggregate VRAM remains for KV cache.
- Current decompressed path is coherent/correct but has huge cache:
  - `64 heads * 256 dim * (K+V) * fp16 * 78 layers`
  - about `4992 KiB/token`.
- Absorbed b12x-style path has small cache and fast SM120 kernel but is numerically broken under EXL3 quantization.
- Latent path has the same small cache target as absorbed MLA and is the intended production-correct route.

---

## 2. Why the absorbed path should not be the main route

The absorbed path precomputes products like:

```text
B_h       = kv_b^T @ q_b
W_out_abs = o_proj @ kv_b
```

This is mathematically valid for unquantized FP16/BF16 weights, but unsafe for low-bit EXL3 weights.

The supplied brief reports:

```text
absorbed vs decompressed divergence on quantized minimodel:
  about 7.4x logit standard deviation
  only 2 / 100 top-100 overlap
```

Interpretation:

- This is not an implementation bug if FP16 absorbed matches to around `1e-5`.
- It is a quantization interaction: multiplying already approximate low-bit matrices compounds weight error.
- The error is then applied repeatedly across 78 layers.
- Therefore, fixing b12x by simply adjusting scales or layouts is unlikely to restore correctness.

Hard rule for the coding agent:

```text
Never use precomputed dense products involving quantized q_b, kv_b, or o_proj
as the correctness path.
```

Allowed:

```text
runtime q_nope @ kv_b_k
runtime pv_latent @ kv_b_v
runtime o_proj
```

Not allowed as the default path:

```text
precomputed kv_b^T @ q_b
precomputed o_proj @ kv_b
```

---

## 3. Existing solution landscape checked

### 3.1 FlashInfer PR #3395: highest-priority evaluation target

Source:

- <https://github.com/flashinfer-ai/flashinfer/pull/3395>

Why it matters:

- Merged on 2026-06-15.
- Adds SM120/SM121 sparse MLA kernels.
- Covers DSv4 family with `d_qk=512`.
- Covers DSv3.2 / GLM-5.1 family with `d_qk=576`.
- Adds decode with warp specialization and split-K.
- Adds prefill with TMA and warp specialization.
- Routes through existing FlashInfer MLA Python APIs.
- For DSv3.2 / GLM-style packed sparse MLA, uses `d_qk=576` and `656 bytes/token` packed cache.
- Provides `kv_scale_format` control:
  - `pow2_fp32` / `auto` for DSv3.2-style power-of-two FP32 scales.
  - `arbitrary_fp32` for GLM-style arbitrary FP32 scales.
- PR notes mention testing for decode + prefill, single + dual cache, attention sink, top-k length masking, DSv4 / DSv3.2 / GLM-5.1 shape coverage, and racecheck cleanliness on representative shapes.

This appears to be the closest public match to the required SM120 path.

Recommended action:

```text
First try to call/adapt FlashInfer's SM120 sparse MLA path from ExLlamaV3.
Only fall back to directly modifying b12x if FlashInfer's layout/API does not fit.
```

### 3.2 leavelet/sparse_mla_sm120

Source:

- <https://github.com/leavelet/sparse_mla_sm120>

Why it matters:

- Standalone SM120 CUDA kernel library for DeepSeek-style sparse attention.
- Provides sparse MLA prefill and decode forwards.
- Uses FP8-packed KV and top-k indices.
- Targets NVIDIA compute capability 12.x / SM120 family.
- Tests compare CUDA outputs to PyTorch references with tolerances for FP8 quantization.

This may be useful as a smaller implementation to inspect if FlashInfer integration is too large.

Recommended action:

```text
Use this repo as a readable reference for layout, test cases, and packing assumptions.
Do not necessarily vendor it directly if FlashInfer already contains the upstreamed path.
```

### 3.3 vLLM FlashInfer MLA sparse backend

Source:

- <https://docs.vllm.ai/en/latest/api/vllm/v1/attention/backends/mla/flashinfer_mla_sparse/>

Why it matters:

- vLLM has a documented FlashInfer MLA sparse backend.
- The docs expose a `FlashInferMLASparseSM120Backend` class.
- It supports BF16 model dtype and KV cache dtypes including `fp8`, `fp8_e4m3`, and `fp8_ds_mla`.
- It selects compute capability major version 12 for the SM120 backend.
- It shows that query quantization may be required when the KV cache is FP8 because the underlying sparse MLA kernel may require matching query/KV dtypes.

Recommended action:

```text
Read vLLM's backend code for integration details:
  - query input shape
  - cache layout
  - scale plumbing
  - top-k / sparse metadata
  - graph-safety fixes
  - block size choices
```

### 3.4 DeepSeek FlashMLA

Source:

- <https://github.com/deepseek-ai/FlashMLA>

Why it matters:

- Important MLA reference implementation.
- Historically more Hopper/H800-focused.
- Useful for algorithmic and layout ideas.
- Less directly relevant than FlashInfer PR #3395 for SM120/Blackwell workstation GPUs.

Recommended action:

```text
Use as conceptual reference, not first integration target for SM120.
```

---

## 4. Proposed implementation roadmap

### Phase A: correctness-only latent path

Goal:

```text
Correct output, small cache, no SM120-specific kernel dependency.
```

Implement:

```text
cache per token per layer:
  c_kv    : [512], BF16 or FP16
  k_rope  : [64],  BF16 or FP16
```

At decode:

```text
1. Compute q through normal quantized EXL3 projections:
   hidden -> q_a_proj -> q_a_norm -> q_b_proj

2. Split q into:
   q_nope : [H, 192]
   q_rope : [H, 64]

3. Apply GPT-J interleaved RoPE to q_rope.

4. Runtime absorb only the query side:
   q_abs = q_nope @ kv_b_k
   where kv_b_k maps latent c_kv dimension 512 into the no-RoPE key space.

5. Attention uses:
   query: concat(q_abs[512], q_rope[64]) => [H, 576]
   key:   concat(c_kv[512], k_rope[64])  => [1, 576] shared latent KV style

6. Attention returns pv_latent: [H, 512]

7. Runtime expand value side:
   v_heads = pv_latent @ kv_b_v

8. Apply o_proj normally through EXL3 fused quant GEMM.
```

Validation:

```text
Compare against decompressed MLA path:
  - per-layer output drift
  - final logits max abs error / RMS error
  - top-k overlap
  - greedy token match on controlled prompts
```

This phase is allowed to be slow. It is the permanent oracle.

---

### Phase B: FP8 latent KV packing validation

Goal:

```text
Prove FP8 packed latent cache is numerically acceptable before using the SM120 kernel.
```

Implement or reuse packing compatible with FlashInfer / sparse_mla_sm120:

```text
packed token payload target:
  512-d latent c_kv in FP8 e4m3 with scales
  64-d rope component likely kept BF16/BF16-like depending on layout
  total around 656 bytes/token for GLM/DSv3.2-style d_qk=576 packed cache
```

Important scale detail:

```text
For GLM-style cache, prefer / verify arbitrary FP32 scale path.
Do not assume DSv3.2 power-of-two FP32 scales are equivalent.
```

Validation:

```text
latent BF16 cache reference
vs
latent FP8 packed cache + dequant reference attention
```

Acceptance should be based on logits and generated text, not attention output alone.

Suggested metrics:

```text
per layer:
  RMS(output_fp8 - output_bf16)
  max_abs(output_fp8 - output_bf16)
  cosine similarity

final logits:
  RMS(logit_diff)
  max_abs(logit_diff)
  logit_diff / logit_std
  top-10 / top-50 / top-100 overlap
  greedy next-token match rate over fixed prompts
```

If FP8 cache is bad:

```text
fallback to BF16 latent cache and accept lower speed, or investigate:
  - per-token scales
  - group size
  - keeping rope BF16
  - GLM scale format mismatch
  - q scale mismatch
```

---

### Phase C: integrate FlashInfer SM120 sparse MLA

Goal:

```text
Use existing SM120 FP8 sparse MLA decode kernel instead of writing one from scratch.
```

Expected high-level call shape:

```text
query:
  q_all = concat(q_abs[512], q_rope[64])
  shape roughly [tokens, heads, 576] or API-specific equivalent

kv cache:
  packed latent KV cache with c_kv + k_rope
  GLM-compatible arbitrary FP32 scales if needed

metadata:
  paged cache block table
  sequence lengths
  top-k / sparse indices if using sparse MLA mode
  block size likely 64 or 256 depending on backend
```

Need to check in code:

```text
- Does ExLlamaV3 need full attention or sparse top-k attention for GLM-5.2?
- If sparse metadata is required, where do top-k indices come from?
- Can FlashInfer be invoked with full-topk / dense-equivalent behavior?
- Does the API require FP8 query when KV cache is FP8?
- Does it accept BF16 query for GLM d_qk=576, or only for some DSv4 path?
- Does the kernel return latent PV [H, 512] or already expanded output?
- What exact packed page layout is expected?
```

Critical integration warning:

```text
Do not use a FlashInfer API mode that assumes matrix absorption with precomputed
B_h or W_out_abs.
```

The intended path is:

```text
runtime q_abs + runtime output expansion
```

not:

```text
stored absorbed weights
```

---

### Phase D: fuse ExLlamaV3-specific projection glue

After FlashInfer attention works, optimize the surrounding kernels.

#### D1. Fuse query-side preparation

Current conceptual work:

```text
q_a_proj
q_a_norm
q_b_proj
split q_nope/q_rope
RoPE on q_rope
runtime q_abs = q_nope @ kv_b_k
q_all packing / scaling for attention kernel
```

Potential optimized target:

```text
one or two low-launch-overhead kernels per layer that produce q_all in the layout
required by FlashInfer SM120 sparse MLA.
```

Prioritize:

```text
- correct GPT-J interleaved RoPE
- no temporary large tensors
- static shapes for CUDA graph capture
- direct write into query buffer consumed by attention kernel
- avoid Python-side concat/copy during decode
```

#### D2. Fuse output-side latent expansion

Current conceptual work:

```text
pv_latent [H, 512]
  -> runtime kv_b_v expansion
  -> per-head V result
  -> o_proj
```

Potential optimized target:

```text
fuse pv_latent @ kv_b_v with o_proj as much as possible without precomputing
quantized products.
```

Important distinction:

Allowed:

```text
runtime application of kv_b_v and o_proj inside a fused kernel sequence
```

Not allowed:

```text
precompute o_proj @ kv_b_v as a dense matrix and store it
```

Potential approach:

```text
Use EXL3 quantized matmul infrastructure for both kv_b_v and o_proj.
If direct fusion is too hard, first reduce launch overhead and memory writes.
```

---

### Phase E: runtime / scheduling optimization

#### E1. CUDA graph steady decode

Once the shapes and buffer addresses are stable:

```text
capture one-token decode per layer/stage
avoid Python overhead
avoid dynamic allocations
avoid dynamic graph-breaking metadata ops
```

FlashInfer PR #3395 mentions graph-safety work in its SM120 metadata path, so this is worth inspecting.

#### E2. Layer split rebalance by KV headroom and per-stage latency

The current split is approximately:

```text
GPU0: 31 layers
GPU1: 36 layers
GPU2: 12 layers
```

But the context limit is not based on aggregate free VRAM. It is based on the worst GPU:

```text
ctx_limit_i = free_bytes_i / (layers_on_gpu_i * cache_bytes_per_layer_token)
global_ctx  = min(ctx_limit_i)
```

For BF16 latent cache:

```text
cache_bytes_per_layer_token = 576 * 2 = 1152 bytes
```

For packed FP8 cache:

```text
cache_bytes_per_layer_token ≈ 656 bytes, if using the GLM/DSv3.2 packed layout
```

Action:

```text
After model load, measure free VRAM per GPU.
Then rebalance layers to equalize:
  free_bytes_i / assigned_layers_i
and also check per-stage decode latency.
```

The optimal split may not match weight-size balancing.

#### E3. Avoid tensor parallelism first

Recommendation:

```text
Do not prioritize tensor parallel MLA over PCIe for this setup.
```

Reasoning:

- MLA has shared latent K/V, so usual TP attention benefits are weaker.
- PCIe communication likely dominates if every layer needs synchronization.
- Current layer split avoids many per-layer collectives.

Better first:

```text
- improve per-stage balance
- reduce boundary transfer overhead
- graph capture decode
- consider speculative / MTP after single-token decode is stable
```

---

## 5. Prefill recommendation

Do not optimize prefill first.

Order:

```text
1. Correct latent decode
2. FP8 latent cache validation
3. SM120 sparse MLA decode integration
4. CUDA graph steady decode
5. Then prefill
```

Rationale:

- Current hard blocker is long-context decode with correct quantized MLA.
- Prefill is important for long prompts, but decode dominates long generations and interactive use.
- FlashInfer PR #3395 includes SM120 prefill, so once decode integration works, prefill can likely reuse much of the same cache layout and metadata work.

---

## 6. Validation checklist

The coding agent should implement tests in this order.

### 6.1 Shape/layout tests

Check:

```text
q_nope shape: [tokens, heads, 192]
q_rope shape: [tokens, heads, 64]
q_abs shape:  [tokens, heads, 512]
q_all shape:  [tokens, heads, 576]
c_kv shape:   [tokens, 512]
k_rope shape: [tokens, 64]
```

Check RoPE:

```text
- GPT-J interleaved layout
- only 64-d rope subspace affected
- exact match to decompressed path before attention
```

### 6.2 Decompressed vs latent BF16

Pass criteria:

```text
latent BF16 logits close enough to decompressed logits
high top-k overlap
greedy generation matches on deterministic prompts
no layer where residual drift explodes
```

### 6.3 Latent BF16 vs latent FP8 cache

Pass criteria:

```text
small logit_diff / logit_std
stable greedy output
no obvious degradation on long-context prompts
```

Special attention:

```text
- scale format
- per-token vs per-block scaling
- keeping k_rope higher precision
- FP8 query scale interaction
```

### 6.4 FlashInfer kernel vs FP8 reference

Pass criteria:

```text
FlashInfer attention output matches PyTorch/reference FP8-dequant attention
within expected FP8 tolerance.
```

Do this before full-model generation tests.

### 6.5 Full model tests

Use fixed prompts:

```text
- short factual prompt
- code prompt
- math/reasoning prompt
- long-context retrieval prompt
- multilingual prompt if relevant
```

Measure:

```text
- first-token latency
- steady decode tok/s
- memory per token
- max context by free VRAM
- final logit drift
- top-k overlap
- generation coherence
```

---

## 7. Performance priorities

Expected performance bottlenecks, in likely order:

1. **KV cache bandwidth during decode.**  
   FP8 packed latent cache is the major win.

2. **Tiny-kernel launch overhead around MLA glue.**  
   Runtime absorption and output expansion are small GEMMs; launch overhead may matter more than FLOPs.

3. **Layer-split pipeline bubbles.**  
   Single-token decode across 3 GPUs may underutilize stages.

4. **Boundary transfers between GPUs.**  
   Avoid unnecessary materialization/copies at stage boundaries.

5. **Python overhead and dynamic metadata.**  
   CUDA graph capture matters once the path stabilizes.

---

## 8. Risk register

### Risk 1: FlashInfer sparse MLA assumes sparse top-k metadata GLM-5.2 path does not have

Question to answer:

```text
Does GLM-5.2 expose / require sparse top-k indices for attention, or do we need full-topk / dense-equivalent behavior?
```

Mitigation:

```text
Inspect FlashInfer PR #3395 support for full-topk decode.
Check commit notes mentioning SM120 sparse MLA full-topk decode.
```

### Risk 2: Query dtype / quantization mismatch

vLLM docs suggest FP8 query quantization may be required when using FP8 KV because some kernels require matching query/KV dtypes.

Mitigation:

```text
Inspect exact FlashInfer API path for DSv3.2 / GLM d_qk=576.
Check whether BF16 query is accepted or whether q_all must be quantized.
Validate q scale application against reference.
```

### Risk 3: GLM scale format mismatch

FlashInfer distinguishes DSv3.2 power-of-two FP32 scales from GLM arbitrary FP32 scales.

Mitigation:

```text
Use kv_scale_format="arbitrary_fp32" for GLM-style cache if applicable.
Add test that intentionally switches scale format and confirms the wrong one fails.
```

### Risk 4: Accidentally reintroducing absorbed dense products

Mitigation:

```text
Add code-level assertion / configuration naming:
  absorbed_precompute = false
  runtime_absorb = true

Make precomputed B_h / W_out_abs impossible in the EXL3 path unless explicitly
hidden behind an unsafe experimental flag.
```

### Risk 5: Output-side expansion dominates after attention becomes fast

Mitigation:

```text
Profile per layer after FlashInfer decode works.
If pv_latent -> kv_b_v -> o_proj becomes visible, fuse or reduce launches.
```

### Risk 6: 5090 stage becomes bottleneck

Mitigation:

```text
Measure per-stage latency after moving to latent cache.
Rebalance layers by both free VRAM and per-token latency.
```

---

## 9. Concrete TODO list for the coding agent

### TODO 1: Build correctness harness

```text
Inputs:
  same prompt, same seed, greedy decode

Compare:
  decompressed MLA
  latent BF16 MLA
  latent FP8 MLA reference
  FlashInfer SM120 MLA

Outputs:
  per-layer drift table
  final logits diff
  top-k overlap
  generated token match
```

### TODO 2: Implement latent BF16 cache path

```text
- Store [c_kv, k_rope]
- Runtime q_abs
- Reference attention
- Runtime value expansion
- Normal o_proj
```

### TODO 3: Implement FlashInfer-compatible FP8 cache packing

```text
- Match 656 B/token layout if using GLM/DSv3.2 packed path
- Implement arbitrary FP32 scale handling if required
- Validate against BF16 latent reference
```

### TODO 4: Call FlashInfer SM120 sparse MLA decode

```text
- Minimal Python/C++ binding prototype first
- Single layer first
- Then all layers on one GPU
- Then 3-GPU layer split
```

### TODO 5: Optimize query/output glue

```text
- Fuse q_abs + RoPE + pack if possible
- Reduce pv_latent expansion launches
- Avoid temporary tensors
```

### TODO 6: Graph capture and rebalance

```text
- Static decode buffers
- Static metadata buffers
- CUDA graph capture
- Tune layer split
```

---

## 10. Suggested decision tree

```text
Can latent BF16 match decompressed?
  no  -> bug in MLA math, RoPE, kv_b split, or projection layout
  yes -> continue

Can latent FP8 packed cache match latent BF16 closely enough?
  no  -> scale/packing issue or FP8 too lossy; try GLM scale format and rope precision
  yes -> continue

Can FlashInfer SM120 kernel match FP8 reference attention?
  no  -> API/layout/scale/topk/query dtype mismatch
  yes -> continue

Is speed now dominated by attention?
  yes -> tune FlashInfer backend params / split-K / top-k / cache layout
  no  -> optimize q_abs, pv expansion, o_proj, launch overhead, graph capture

Is context still limited unexpectedly?
  yes -> compute per-GPU KV budget, rebalance layer split
  no  -> proceed to prefill and MTP/spec decode
```

---

## 11. My best technical bet

The most likely winning architecture is:

```text
EXL3 quantized projections stay in ExLlamaV3.
MLA latent KV cache uses FlashInfer-compatible FP8 packed format on SM120.
Attention QK/PV uses FlashInfer SM120 sparse MLA.
All absorbed products are computed at runtime, never precomputed from quantized weights.
Output projection remains EXL3 quantized, with runtime latent expansion fused/reduced as much as possible.
```

The project should not spend weeks writing a new SM120 attention kernel until FlashInfer PR #3395 and `leavelet/sparse_mla_sm120` have been evaluated in a minimal prototype.

---

## 12. Links for the agent

Primary:

- FlashInfer SM120 sparse MLA PR: <https://github.com/flashinfer-ai/flashinfer/pull/3395>
- Standalone SM120 sparse MLA reference: <https://github.com/leavelet/sparse_mla_sm120>
- vLLM FlashInfer MLA sparse backend docs: <https://docs.vllm.ai/en/latest/api/vllm/v1/attention/backends/mla/flashinfer_mla_sparse/>

Secondary:

- DeepSeek FlashMLA: <https://github.com/deepseek-ai/FlashMLA>
- FlashInfer project: <https://github.com/flashinfer-ai/flashinfer>
- vLLM project: <https://github.com/vllm-project/vllm>

