I interpreted “help me find” as: find concrete external projects/papers/PRs from your uploaded GLM-5.2 speed TODO and prioritize what your coding agent should inspect first. Your TODO’s main targets are M=1 decode GEMV, MoE/expert optimization, and approximate/algorithmic DSA selector work. 

## Best finds, prioritized

### 1. **b12x** — strongest direct lead for your SM120 GLM path

This is the closest match to your current GLM-5.2 + RTX PRO 6000/5090 setup. The repo explicitly targets **SM120/SM121**, not SM100/Hopper/Ampere, and includes Sparse MLA decode/prefill, fused indexer/top-k, NVFP4/W4A16/W4A8 MoE, and runtime glue for `sglang`/`vllm`. ([GitHub][1])

Inspect these first:

| Area               | Files / symbols to inspect                                                                               | Why                                                                                                                                |
| ------------------ | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Sparse MLA         | `b12x/attention/mla/`, `sparse_mla_sm120_decode_grid`, `sparse_mla_sm120_prefill_mg`                     | Directly relevant to GLM MLA/DSA on SM120.                                                                                         |
| DSA/indexer        | `b12x/attention/indexer/fused_indexer.py`, `persistent_topk.py`, `tiled_topk.py`, `contiguous_kernel.py` | It has fused score+top-k, paged/contiguous layouts, persistent top-k 2048, and scheduled top-k paths. ([GitHub][1])                |
| MoE decode/prefill | `b12x/moe/fused/w4a16/kernel.py`, `b12x/moe/fused/w4a8/`, `b12x/integration/tp_moe.py`                   | It has W4A16 small-M direct decode, fused FC1+activation+FC2, W4A8 route/quant/act pipeline, and NVFP4 TP MoE paths. ([GitHub][1]) |

Caveat: this does **not** help your RTX 3090/4090 tail directly, because b12x says it does not target other architectures, including SM100, and is intentionally narrow for SM120/SM121. ([GitHub][1])

### 2. **BitBLAS** — best open lead for low-bit M=1 GEMV experiments

BitBLAS explicitly supports mixed-precision GEMV for the single-batch autoregressive decode phase, including low-bit formats such as `W_UINT4 A_FP16`, `W_INT2 A_FP16`, and `W_INT2 A_INT8`; it is MIT licensed. ([GitHub][2])

Why this matters: your dense decode gap is M=1 / batch-size-1. BitBLAS is one of the few projects that explicitly says GEMV, not only GEMM. I would not expect a drop-in EXL3 port, but it is a good kernel-design and benchmarking reference.

Inspect:

| Area             | What to test                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------------ |
| M=1 linear       | Build tiny shape tests matching GLM `lat_proj`, `o_proj`, and MoE expert dimensions.                               |
| Low bit          | Test `int2/int4 + fp16/bf16 activations`; compare against EXL3 decode kernels.                                     |
| Integration risk | High, because EXL3’s packing/metadata are different. Treat as a reference or prototype backend, not a quick patch. |

### 3. **llama.cpp CUDA Graph path** — likely explains part of the 24 tok/s vs 46 tok/s gap

NVIDIA’s llama.cpp CUDA Graph work targets batch-size-1 inference, reduces launch gaps, and is enabled by default for CUDA batch-1 in llama.cpp; NVIDIA reported up to 1.2× on small models, with ongoing CPU-overhead work expected to add up to about 10% more in some cases. ([NVIDIA Developer][3])

This probably will **not** double ExLlamaV3 by itself, but it is worth checking because your workload has many small decode kernels. Your agent should compare:

| Candidate optimization                     | Why                                                                                   |
| ------------------------------------------ | ------------------------------------------------------------------------------------- |
| Static decode graph replay                 | May reduce Python/CUDA launch overhead for M=1.                                       |
| Parameter patching for KV pointers/lengths | llama.cpp updates only changing graph parameters each token. ([NVIDIA Developer][3])  |
| Single-user contiguous cache mode          | Your own note says contiguous cache gave +10.8%; CUDA graph replay may stack with it. |

### 4. **FlashInfer Fused MoE** — best broad MoE kernel library to inspect for older-GPU tail

FlashInfer is Apache-2.0, supports SM75 and later through Blackwell, and exposes attention, GEMM, grouped GEMM, FP8/FP4, and fused MoE APIs. It specifically lists fused MoE, DeepSeek/Llama-4 routing, and FP8/FP4 expert weights. ([GitHub][4])

For your mixed SM120 + SM89 + SM86 rig, this is more relevant than SM100-only code. Inspect:

| Area                                                       | Why                                                                                     |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `flashinfer.fused_moe.cutlass_fused_moe`                   | CUTLASS backend for MoE.                                                                |
| `trtllm_fp4_block_scale_moe`, `trtllm_fp8_block_scale_moe` | Useful if adapting FP4/FP8 expert layouts. ([FlashInfer][5])                            |
| weight layout helpers                                      | FlashInfer has interleave/reorder helpers for MoE mixed GEMM layouts. ([FlashInfer][5]) |

Caveat: it may not understand EXL3 weights. The likely task is “repack EXL3 or original BF16/FP8/NVFP4 expert weights into FlashInfer-compatible layout,” not plug it into existing EXL3 tensors.

### 5. **vLLM Fused Experts matrix** — useful as a menu of MoE kernels

vLLM documents multiple MoE expert kernels: Triton, DeepGEMM FP8, CUTLASS FP4/FP8, FlashInfer NVFP4/FP8, GPT-OSS Triton, and Marlin. It also shows which quantization formats and activation formats each kernel supports. ([vLLM][6])

This is useful as a compatibility map. I would tell your agent to inspect the vLLM MoE dispatch logic and decide whether EXL3 can borrow:

| Kernel family           | Relevance                                                      |
| ----------------------- | -------------------------------------------------------------- |
| Triton experts          | Best fallback/reference for SM86/SM89.                         |
| FlashInfer experts      | Best bridge to FP4/FP8 MoE.                                    |
| Marlin experts          | Useful for W4A16 fallback, but not ideal for NVFP4 throughput. |
| CUTLASS FP4/FP8 experts | More Blackwell/Hopper serving-oriented.                        |

### 6. **DeepGEMM** — good reference for FP8/FP4/MoE/indexer, but probably not direct SM120

DeepGEMM is MIT licensed and includes FP8/FP4/BF16 GEMMs, fused MoE with overlapped communication, and MQA scoring kernels for the Lightning Indexer. It added lightning-indexer scoring kernels in 2025 and later added Mega MoE / FP8xFP4 work in 2026. ([GitHub][7])

Use it as a reference for:

| Area                          | Why                                                 |
| ----------------------------- | --------------------------------------------------- |
| Lightning indexer MQA scoring | Same conceptual bottleneck as DSA score generation. |
| FP8/FP4 MoE                   | Useful design for GLM/DeepSeek-style MoE.           |
| JIT kernel organization       | Could inspire shape-specialized EXL kernels.        |

Caveat: the README mentions SM90/SM100 support, so it is probably not a direct fit for RTX PRO 6000/5090 SM120 unless ported. ([GitHub][7])

### 7. **TensorRT-LLM GVR Top-K** — strongest algorithmic DSA decode lead

TensorRT-LLM’s Guess-Verify-Refine Top-K is very relevant for 100k+ decode. It is an **exact** Top-K method, not approximate: it uses previous decode step Top-K as a warm start, verifies/refines, and preserves exact outputs. NVIDIA reports 1.88× average single-operator speedup, up to 2.42× per layer/step, and up to 7.52% end-to-end TPOT reduction on DeepSeek-V3.2 Blackwell workloads. ([NVIDIA GitHub][8])

This is probably the safest DSA selector idea to port because it does not change model quality semantics.

Inspect/port idea:

| Step                                       | Action                                                    |
| ------------------------------------------ | --------------------------------------------------------- |
| Store previous `topk_idxs` per layer       | Needed for temporal warm-start.                           |
| Use previous indices to estimate threshold | GVR starts close to the current top-k boundary.           |
| Verify candidate count                     | Exactness comes from verification, not blind reuse.       |
| Fallback to existing radix/topk            | Required for early layers, low overlap, or unsupported K. |

This is decode-only. It will not fix 32k prefill TTFT much, but it matters for very long interactive sessions.

### 8. **HISA / IndexCache / StreamIndex** — best algorithmic prefill/long-context research

These are more experimental but highly relevant to your “100k+ / 1M context” direction.

| Candidate       | What it does                                                                                                                                                                                  | Why it matters                                                                                           |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **HISA**        | Hierarchical indexer: coarse block filter, then token-level refinement. Claims 2× at 32k and 4× at 128k with close quality and >99% mean IoU vs original DSA. ([arXiv][9])                    | Best candidate for reducing exact selector cost in prefill/long context.                                 |
| **IndexCache**  | Reuses sparse indices across nearby layers. Claims 75% indexer compute removal, 1.82× prefill and 1.48× decode speedup on a 30B DSA model, plus preliminary GLM-5 results. ([arXiv][10])      | Very interesting for GLM because layer-to-layer top-k redundancy may be real. Needs strict quality gate. |
| **StreamIndex** | Chunked streaming top-k that avoids materializing giant score tensors; reports running to 1,048,576 sequence length with 6.21 GB peak HBM in synthetic V4-shaped indexer tests. ([arXiv][11]) | Best for memory-bounded 1M-context selector work, but not proven as end-to-end speedup.                  |

My ranking for your coding agent:

1. **b12x indexer + MoE files**: most directly relevant to SM120 GLM-5.2.
2. **BitBLAS M=1 GEMV microbench**: best chance of learning how to close decode linear-layer gap.
3. **FlashInfer/vLLM MoE paths**: best chance to improve older-GPU MoE tail.
4. **TensorRT-LLM GVR Top-K**: safest long-context DSA decode algorithmic win.
5. **HISA / IndexCache**: promising but must be quality-gated before real use.
6. **StreamIndex**: keep for 100k–1M context memory scaling, not immediate 32k speed.

I did **not** find a clean “drop-in EXL3 2–3 bpw M=1 kernel that obviously beats ExLlamaV3 on SM120/SM89/SM86.” The strongest path is likely a mix of: b12x for SM120-specific GLM pieces, BitBLAS/Marlin/Machete ideas for M=1 quant GEMV design, and FlashInfer/vLLM/DeepGEMM/TensorRT-LLM as references for MoE/indexer scheduling.

[1]: https://github.com/lukealonso/b12x "GitHub - lukealonso/b12x · GitHub"
[2]: https://github.com/microsoft/BitBLAS "GitHub - microsoft/BitBLAS: BitBLAS is a library to support mixed-precision matrix multiplications, especially for quantized LLM deployment. · GitHub"
[3]: https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/ "Optimizing llama.cpp AI Inference with CUDA Graphs | NVIDIA Technical Blog"
[4]: https://github.com/flashinfer-ai/flashinfer "GitHub - flashinfer-ai/flashinfer: FlashInfer: Kernel Library for LLM Serving · GitHub"
[5]: https://docs.flashinfer.ai/api/fused_moe.html "flashinfer.fused_moe - FlashInfer 0.6.14 documentation"
[6]: https://docs.vllm.ai/en/latest/design/moe_kernel_features/ "Fused MoE Kernel Features - vLLM"
[7]: https://github.com/deepseek-ai/DeepGEMM "GitHub - deepseek-ai/DeepGEMM: DeepGEMM: clean and efficient BLAS kernel library on GPU · GitHub"
[8]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog21_Temporal_Correlation_Meets_Sparse_Attention.html "Temporal Correlation Meets Sparse Attention: Guess-Verify-Refine Top-K for Blackwell — TensorRT LLM"
[9]: https://arxiv.org/abs/2603.28458?utm_source=chatgpt.com "HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention"
[10]: https://arxiv.org/abs/2603.12201?utm_source=chatgpt.com "IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse"
[11]: https://arxiv.org/abs/2605.02568?utm_source=chatgpt.com "StreamIndex: Memory-Bounded Compressed Sparse Attention via Streaming Top-k"
