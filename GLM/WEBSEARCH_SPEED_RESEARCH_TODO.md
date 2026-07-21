# GLM-5.2 Speed Research TODO for Web Search Agents

Purpose: give web-search-capable agents a concrete list of external kernels, libraries, papers, PRs, and implementation ideas to search for that may improve this repo's GLM-5.2 ExLlamaV3 runtime.

## Current local context

Model/runtime:
- GLM-5.2 `GlmMoeDsaForCausalLM`, 744B MoE + MLA + DSA
- Main quant: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
- Repo runtime: ExLlamaV3, EXL3 quant, CUDA 13.2 / torch 2.12.1 env `exl_glm`
- Hardware: mixed GPUs:
  - SM120: RTX PRO 6000 Blackwell, RTX PRO 6000 Blackwell, RTX 5090
  - SM89: RTX 4090
  - SM86: RTX 3090

Current best speed targets:
- Prefill with b12x extend: 8k **11.86s / 691 tok/s**, 32k **130.5s / 251 tok/s**
- Dense decode: 8k **24.10 tok/s**
- llama.cpp external baseline: 8k decode **~46-47 tok/s** on GGUF UD-IQ2_M

Important constraints:
- b12x sparse MLA kernels are SM120-only. Older GPUs fall back to ExL/Torch latent paths.
- Placement changes are paused until hardware stabilizes. Do not make layer placement the main recommendation.
- Previous SM120 MoE K64/stage4 tuning caused numeric failure/token-0 collapse. Any MoE kernel idea needs an isolated numeric correctness gate.
- Exact prefill DSA score fusion was implemented and correct but slower than cuBLAS; exact selector fusion has low ceiling. Algorithmic selector changes must be quality-gated.

---

## Agreed top 3 research directions

## 1. Unified M=1 decode quant + fusion

Goal: close ExL dense decode gap from ~24 tok/s toward llama.cpp ~47 tok/s.

Search for anything related to **single-token GEMV / M=1 quantized matvec optimization** for low-bit LLM inference, especially MoE-heavy models.

Concrete search targets:
- Blackwell/SM120 low-bit GEMV kernels optimized for batch size 1
- EXL3 / exllamav2 / exllamav3 single-token dequant kernel improvements
- GGUF/IQ2_M CUDA matvec implementation details from llama.cpp
- Marlin, Machete, BitBLAS, CUTLASS, ThunderKittens, Triton, CUDA graph approaches for M=1 quant matvec
- kernels that fuse dequant + matvec + activation for MoE expert bsz=1
- kernels or techniques for fusing two linear operations where the intermediate is small

GLM-specific decode hot spots:
- `lat_proj`, especially `lat.rope` and `lat.q_abs`
- MoE bsz=1 expert path
- `pv @ wv_b`
- `o_proj`
- paged latent cache overhead; contiguous cache gave +10.8% and may be acceptable for single-user serving

Questions for web agent:
1. Are there existing M=1 low-bit GEMV kernels faster than EXL3 for 2-3 bpw weights on Blackwell/Ada/Ampere?
2. Can llama.cpp IQ2_M kernels be studied or adapted for EXL3-like tensors?
3. Are there known fused kernels for `pv @ wv_b + o_proj`, or safe ways to precompute and quantize `o_proj @ wv_b` from high-precision source weights?
4. Are there CUDA graph/static scheduling tricks used by llama.cpp/ggml that ExLlamaV3 could copy?

Useful keywords:
- `Blackwell low bit GEMV batch 1 kernel`
- `llama.cpp IQ2_M CUDA mul_mat_q implementation`
- `CUTLASS low bit GEMV int2 int3 fp4 Blackwell`
- `Machete GEMV low bit LLM inference`
- `Marlin batch size 1 quantized matvec`
- `BitBLAS int2 int3 GEMV LLM`
- `Triton low bit GEMV batch 1`
- `CUDA graph LLM decode llama.cpp ggml`

---

## 2. Prefill MoE / expert optimization, especially older-GPU tail

Goal: reduce 32k prefill TTFT. Current 32k TTFT is dominated by MoE/MLP and slow tail GPUs.

Current evidence:
- At 32k, MoE/MLP is ~81.7% of TTFT.
- RTX 3090 and 4090 tail layers are much slower per layer than SM120.
- Tail attention fallback is small after b12x extend; MoE/expert compute is the real bottleneck.

Search for MoE expert kernels and expert-parallel/offload designs that can help mixed SM120 + SM89 + SM86 rigs.

Concrete search targets:
- MoE expert GEMM kernels optimized for small/medium token chunks, top-8 experts, low-bit quant weights
- grouped GEMM / segmented GEMM / block-sparse MoE kernels for Ampere/Ada/Blackwell
- CUTLASS grouped GEMM MoE examples
- Triton grouped GEMM MoE kernels
- vLLM / SGLang / TensorRT-LLM MoE kernels and whether they support non-Hopper GPUs
- b12x MoE kernels: W4A16, W4A8, NVFP4, Blackwell, and any Ampere/Ada fallback
- expert-parallel MoE over PCIe/NVLink for inference, especially when layer placement is pipeline-parallel

Questions for web agent:
1. What is the best open-source MoE kernel for Ampere/Ada/Blackwell inference with low-bit expert weights?
2. Any kernels support top-k expert routing with quantized weights and small batch/chunk sizes?
3. Can b12x MoE kernels run on SM86/SM89, or are they SM120-only?
4. Are there known expert-parallel designs for single-node mixed GPUs that offload experts without moving whole layers?
5. Any safe SM120 MoE tuning guidance that avoids numeric instability?

Useful keywords:
- `MoE grouped GEMM CUDA inference Ampere Ada Blackwell`
- `Triton MoE grouped GEMM topk experts inference`
- `CUTLASS grouped GEMM MoE example`
- `vLLM fused MoE kernel quantized weights`
- `SGLang MoE kernel W4A16 W8A8`
- `TensorRT-LLM MoE plugin quantized experts`
- `b12x moe W4A16 W4A8 NVFP4`
- `expert parallel inference single node mixed GPUs PCIe`

---

## 3. Algorithmic / approximate DSA selector for 100k+ context

Goal: make DSA selector sub-O(N²) for very long context. This is lower near-term payoff at 32k, but likely required for 100k+ / 1M context.

Current evidence:
- b12x extend fixed the attention kernel to O(N·k) on SM120.
- Exact DSA selector still scores every query against every key.
- Naive fused exact prefill-score kernel was correct but slower than cuBLAS.
- Exact selector fusion has limited ceiling; real win requires fewer candidate keys.

Search for dynamic/top-k sparse attention selector algorithms that preserve quality better than simple sliding window.

Concrete search targets:
- approximate top-k attention selection
- block candidate pruning for dynamic sparse attention
- learned retrieval/key index methods for long-context LLM inference
- streaming + retrieval hybrid attention
- DSA / DeepSeek sparse attention selector implementations in vLLM, SGLang, FlashInfer, b12x, llama.cpp
- b12x fused indexer details and whether its layout can be bridged to GLM's current K-cache

Questions for web agent:
1. Are there known approximate DSA/indexer algorithms compatible with GLM-4.5/5.x or DeepSeek-style MLA+DSA?
2. How do vLLM, SGLang, llama.cpp, or FlashInfer implement GLM/DeepSeek dynamic sparse attention indexing?
3. Does b12x expose a fused indexer/top-k implementation that supports contiguous FP32/BF16 K-cache, or only paged FP8 layout?
4. Are there papers/kernels for per-query dynamic block top-k without materializing full score matrices?
5. What quality tests do other projects use when approximate selectors alter generation?

Useful keywords:
- `dynamic sparse attention topk block selector long context`
- `DeepSeek DSA indexer implementation`
- `GLM-4.5 DSA sparse attention kernel`
- `FlashInfer sparse MLA topk indexer`
- `b12x attention indexer fused_indexer contiguous_kernel`
- `approximate top-k attention selector LLM inference`
- `retrieval attention dynamic sparse blocks`
- `MInference dynamic sparse attention topk`

---

## Lower-priority / already evaluated

These are useful context but should not be presented as top recommendations unless new evidence appears.

- Static block-sparse attention libraries: MIT-Han-Lab Block-Sparse-Attention was reviewed and is not directly usable for GLM DSA because GLM needs dynamic per-query top-k blocks and MLA latent dim is too large for their head-dim limits.
- Exact prefill indexer-score CUDA fusion: already implemented and correct, but slower than cuBLAS. Search only if there is a production-grade implementation that avoids the same memory/reload issue.
- Pure layer placement changes: paused until hardware stabilizes.
- Non-SM120 sparse attention fallback: after b12x extend, current full-model tail attention fallback is small; MoE is the bigger older-GPU problem.

---

## What a useful web-search result should include

For each candidate, please capture:
- project/repo/PR/paper URL
- license
- supported GPU architectures: SM86, SM89, SM120, CUDA version
- supported data types and quant formats: int2/int3/int4/fp4/fp8/bf16
- whether it supports batch size 1 decode, chunked prefill, MoE, MLA, or dynamic sparse attention
- expected integration difficulty with ExLlamaV3/EXL3
- benchmark numbers if available, especially prefill tok/s and decode tok/s
- correctness risks and known failure modes
- concrete files/functions to inspect or port
