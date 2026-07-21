# GLM-5.2 MLA inference on ExLlamaV3 — optimization problem (SM120 focus)

> Self-contained brief for an external expert. The question is at the bottom (§6).

## 1. The model

GLM-5.2 (`GlmMoeDsaForCausalLM`), 744B-parameter Mixture-of-Experts with
Multi-head Latent Attention (MLA), the same attention family as DeepSeek-V2/V3.

Per-attention-layer MLA dimensions:
- `hidden_size` = 6144
- `num_heads` (H) = 64
- `qk_head_dim` = 256 = `qk_nope_head_dim` (192) + `qk_rope_head_dim` (64)
- `v_head_dim` = 256
- `kv_lora_rank` (the latent dim) = 512
- `q_lora_rank` = 2048
- `num_hidden_layers` = 78
- RoPE: GPTJ-style **interleaved**, applied only to the 64-d rope subspace

Projections per layer: `q_a_proj`, `q_a_norm`, `q_b_proj`, `kv_a_proj_with_mqa`,
`kv_a_norm`, `kv_b_proj`, `o_proj`. Standard DeepSeek-style MLA. v_head_dim ==
qk_head_dim == 256 here (so the decompressed cache is square).

We run it **quantized to 2.25 bits/weight (EXL3 / trellis format)** — weights are
stored compressed and dequantized on-the-fly inside fused matmul kernels. The
quantized model is 199 GB.

## 2. The hardware

- 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120, ~96 GB each)
- 1× NVIDIA RTX 5090 (SM120, 32 GB)
- (Also present but **not SM120** — cannot run the quant kernels:
  RTX 3090 SM86, RTX 4090 SM89.)

Model is split across the 3 SM120 cards via layer-split (pipeline-parallel-ish):
dev0 ≈ layers 1-31, dev1 ≈ 32-67, dev2(5090) ≈ 68-80. After weights load, only
~11 GB aggregate VRAM remains free for KV cache.

## 3. The core problem: KV-cache size vs. correctness on a quantized model

MLA can be run three ways. The tension is that the **only one with a fast
Blackwell (SM120) kernel is the one that's numerically broken on quantized
weights.**

### Path A — Decompressed (what currently works)
Apply `kv_b` at cache-write time; store full per-head K and V.
- **Cache:** `64 heads × 256 dim × (K+V) × fp16 × 78 layers` = **4992 KiB/token.**
- **Correct on quant:** YES (validated — coherent English generation).
- **Problem:** with ~11 GB free after weights, context is capped at **~2–3k
  tokens**. Unusable for real use.

### Path B — Absorbed (the "small cache + fast kernel" path) — BROKEN on quant
Precompute `B_h = kv_b^T · q_b` and `W_out_abs = o · kv_b` into dense matrices
once at load; cache only the 576-wide latent `[c_kv(512) | k_rope(64)]`.
- **Cache:** **87.8 KiB/token** (57× smaller).
- **Fast SM120 kernel:** YES — b12x (`run_unified_decode`), FP8-packed 656 B/token,
  warp-specialized, cute-DSL.
- **Correct on quant:** **NO.** We measured absorbed-vs-decompressed logit
  divergence of **7.4× the logit standard deviation** (2/100 top-100 overlap) on
  the 3bpw quantized minimodel. Fundamentally different output.
  - **Root cause:** the precomputed products compound per-weight quantization
    error. Each EXL3 weight is ~4% off vs BF16 (verified normal for 3bpw); the
    products `kv_b^T·q_b` and `o·kv_b` roughly double that, and it stacks across
    78 layers. On unquantized (FP16) weights absorbed is *exact* (verified to
    1e-5), so this is purely a quantization × precompute interaction — not a bug.
  - **Second blocker:** the dense absorbed matrices (`B_h` + `W_out_abs`) need
    **~43 GB fp16** in VRAM → OOM beside the 199 GB model.
  - b12x is *structurally* absorbed: it takes the already-absorbed Q `[1,H,576]`
    as input and returns the 512 latent as V, forcing the caller to apply the
    precomputed `W_out_abs`. So b12x inherits the flaw; making it correct-on-quant
    means a new kernel, not a patch.

### Path C — Latent (the production-correct path; what we plan to build)
Cache the 576 latent (same 57× reduction as absorbed), but keep `kv_b` as a
**separate fused quantized matmul applied per-token at decode** — never
precomputed into a stored product. This is exactly what vLLM and llama.cpp ship
for DeepSeek-V3 MLA, and it is correct at 2–4 bpw in production.
- **Cache:** 576 × fp16 × 78 = **87.8 KiB/token** (same as absorbed).
- **Correct on quant:** YES (no weight products → no compounding).
- **Kernel:** currently none — plain flash-attn / SDPA in PyTorch.
- **This is what every other framework converged on** for quantized MLA serving.

## 4. What we have on SM120 already (and why it doesn't directly help)

A working SM120 MLA decode kernel: **b12x** (`b12x/attention/mla/kernel.py`).
- `run_unified_decode`: takes `q_all [rows,H,576]` bf16, a **FP8-packed paged KV
  cache** (656 B/token: 512 FP8e4m3 nope + per-128-group fp32 scales + 64 bf16
  rope), paged indices, and returns `pv [rows,H,512]` bf16.
- It does QK (block-scaled FP8 MMA, UE8M0 scales) + online-softmax + PV in one
  warp-specialized kernel, split-K + merge. Specializes on (width, num_splits) so
  the index width is held constant and only the active length varies per token.
- **Two stages:** QK (bandwidth-bound, reads the FP8 latent — this is the valuable
  part) and PV+output (returns 512 latent as V; the *caller* must fold the
  precomputed `W_out_abs` — this is the broken part).

It is SM120-only (cute-DSL / FP8 MMA). It does not run on Ampere/Ada.

## 5. The strategy we've adopted (context for the question)

- **Phase A (now):** build Path C (latent) with plain flash-attn/SDPA — correct
  on **all** archs (Ampere → Blackwell), small cache, no new kernel. This is the
  correctness baseline and the Ampere/Ada path. Validated against decompressed.
- **Phase C (later, SM120 only):** reclaim b12x's FP8 QK bandwidth win by feeding
  it a **runtime-absorbed Q** (latent path: `q_nope @ kv_b` as a fused quant GEMM
  per token — correct) and replacing the broken `W_out_abs` post-multiply with a
  per-token `kv_b @ pv` fused quant GEMM (correct). The QK FP8 stage is
  numerically fine on its own.

## 6. Questions for the expert (SM120 optimization)

1. **Is Phase C sound?** Reusing b12x's QK+PV stage with a runtime-absorbed Q and
   a separate per-token `kv_b`/`o_proj` — any correctness/perf trap we're missing
   in feeding a non-precomputed Q into an FP8 QK MMA?

2. **Is there a better SM120 path than repurposing b12x?** e.g. is there a
   "latent MLA decode" kernel that natively takes runtime-absorbed Q + the FP8
   576 latent + applies kv_b inside (so we don't pay two extra GEMMs per token)?
   We know of FlashInfer's DSV4 MLA kernel and the original DeepSeek FlashMLA
   (Hopper), but we need **SM120/Blackwell** specifically.

3. **FP8 KV cache at 2.25bpw weights — error budget.** The latent `c_kv` would be
   re-quantized to FP8 for b12x packing. Is that a second-order concern at our
   weight bitrate, or worth avoiding (keep bf16 latent + a bf16 QK path)?

4. **Prefill.** Phase C above is decode-only. For prefill (long prompts), is there
   an SM120 FP8 MLA prefill kernel worth targeting (`run_unified_prefill` exists
   in b12x), or is the latent SDPA prefill fine and decode is the only hot path?

5. **Across the 3-GPU layer-split**, is there a tensor-parallel MLA decode
   strategy (vs our current pipeline/layer split) that would help the
   bandwidth-bound decode on SM120? MLA's single shared latent head (MQA-ish for
   K) limits the usual TP-Q-split benefit, but we'd value a read on this.

6. **Anything we're not thinking of** for squeezing decode tok/s out of quantized
   MLA on SM120 with this exact memory profile (199 GB model, ~11 GB free)?

## Appendix: numbers

| Path | KV cache | Correct @2.25bpw | SM120 fast kernel | Dense weight overhead |
|---|---|---|---|---|
| Decompressed | 4992 KiB/tok | ✅ | (standard attn) | 0 |
| Absorbed (b12x) | 87.8 KiB/tok (656 B FP8) | ❌ 7.4× divergence | ✅ b12x | 43 GB fp16 |
| Latent (planned) | 87.8 KiB/tok | ✅ (proven in vLLM/llama.cpp) | ❌ yet (SDPA) | 0 |

Measured: decompressed decode ≈ 39 tok/s, TTFT ≈ 268 ms on the 2×6000pro + 5090
split (greedy, coherent). That's our current (VRAM-capped) baseline to beat.
