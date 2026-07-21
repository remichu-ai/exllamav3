# GLM-5.2 — Objectives & Key Findings

## Objective

Run GLM-5.2 (`GlmMoeDsaForCausalLM`) on Meo's mixed-GPU rig through ExLlamaV3, using optimized
SM120 kernels on the Blackwell/5090 cards and accepting a slower path on the older cards.
Target quant: **EXL3 3.0 bpw** (assume enough GPUs are added over time to fit it).

### Goals, in priority order

1. **Correctness first**: greedy generation must be non-degenerate (no repeats, no NULs) and
   match HF dense reference on a minimodel before any speed claims.
2. **Multi-GPU fit**: quantize and load across the mixed rig via ExLlamaV3's layer-split /
   tensor-parallel (the same machinery hardened for MiniMax-M3).
3. **Performance**: use SM120-optimized MLA + MoE kernels on the capable cards (b12x); tolerate
   a generic path on 3090/4090.

### What "done" looks like (eventually)

- A 3.0bpw EXL3 GLM-5.2 quant that loads across all available GPUs and produces correct output.
- MLA attention supported (the single largest piece of new work).
- (Optional) DSA sparse attention + MTP speculative decode for speed, gated on correctness.

---

## 1. What GLM-5.2 is

A 744B MoE model (`config.json` arch `GlmMoeDsaForCausalLM`). Three familiar subsystems combined:

| Subsystem | Detail | Nearest existing thing |
|-----------|--------|------------------------|
| **MLA attention** | q_lora=2048, kv_lora=512, qk_nope=192, qk_rope=64, v_head=256, 64 heads, decoupled RoPE | DeepSeek-V3 (q_a→q_b, kv_a_with_mqa→kv_b) |
| **MoE** | 256 experts, 8/token, sigmoid + `noaux_tc`, 1 shared expert, moe_intermediate=2048 | `glm4_moe.py` + `BlockSparseMLP(router_type="dots")` |
| **DSA indexer** | 32 index heads, dim 128, topk=2048, shared/full layer pattern, reuses q-latent | `minimax_m3_*` modules (engine reusable; indexer math differs) |
| **MTP** | 1 NextN layer (layer 78: eh_proj, enorm, hnorm, shared_head) | speculative decode; skip for v1 |
| **Other** | 78 layers, hidden 6144, vocab 154880, 1M context, `rope_interleave=true`, chat `[gMASK]<sop>` | all already supported |

### Config numbers (from `/home/remichu/gallama/models/GLM-5.2-Full/config.json`)

```
hidden_size = 6144          num_hidden_layers = 78 (+1 MTP layer 78)
num_attention_heads = 64    num_key_value_heads = 64
qk_nope_head_dim = 192      qk_rope_head_dim = 64    v_head_dim = 256
q_lora_rank = 2048          kv_lora_rank = 512
first_k_dense_replace = 3   (layers 0-2 dense MLP, 3-77 MoE)
n_routed_experts = 256      num_experts_per_tok = 8  n_shared_experts = 1
moe_intermediate_size = 2048  intermediate_size(dense) = 12288
scoring_func = sigmoid      topk_method = noaux_tc    routed_scaling_factor = 2.5
index_head_dim = 128        index_n_heads = 32        index_topk = 2048
rope_interleave = true      rope_theta = 8e6          max_position_embeddings = 1048576
```

### Layer layout (verified from `model.safetensors.index.json`)

- **Dense MLP layers**: 0, 1, 2 (intermediate 12288).
- **MoE layers**: 3 .. 77 (256 experts each + 1 shared expert + router gate).
- **MTP/NextN layer**: 78 (`eh_proj`, `enorm`, `hnorm`, `shared_head`).
- **DSA indexer "full" layers** (own indexer weights `indexer.weights_proj/wk/wq_b/k_norm`):
  0, 1, 2, 6, 10, 14, 18, ... 74, 78 — i.e. every 4th layer is "full", the 3 in between are "shared"
  (reuse a full layer's indexer, carry no indexer weights of their own).
- **Per attention layer tensors** (MLA): `q_a_proj`, `q_a_layernorm`, `q_b_proj`,
  `kv_a_proj_with_mqa`, `kv_a_layernorm`, `kv_b_proj`, `o_proj`.
- **Globals**: `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`.

---

## 2. Hardware

```
GPU0  RTX PRO 6000 Blackwell Workstation  96 GB  SM120  ~1.8 TB/s
GPU1  RTX 3090                              24 GB  SM86   ~0.94 TB/s   (more 3090s to be added)
GPU2  RTX 4090                              24 GB  SM89   ~1.0 TB/s
GPU3  RTX PRO 6000 Blackwell Workstation    96 GB  SM120
GPU4  RTX 5090                              32 GB  SM120  ~1.8 TB/s
```

- **MLA / DSA optimized kernels exist only for SM120** (see b12x below). SM86/SM89 have none.
- **ExLlamaV3's segmented PP/TP is the reason to do this here rather than vLLM/SGLang**:
  those assume homogeneous TP ranks and cannot run a fast MLA kernel on GPU0/3/4 while a
  generic MLA fallback runs on GPU1/2. ExLlamaV3 can route per-layer to the right backend.
- At **3.0 bpw**, weights ≈ 279-290 GB. Current rig ≈ 272 GB → need ~2-3 more 3090s for weights
  + KV/headroom. MLA KV is cheap (~576 dims/token/layer; 128K ctx ≈ 12 GB total).

---

## 3. b12x — the SM120 kernel library (this is the key enabler)

`/mnt/nvme2n1/gallama2/minimaxm3/b12x` is lukealonso's **SM120/SM121-only** CuTe-DSL kernel
library (the same one cited in the rtx6kpro GLM-5 wiki). It already contains the two pieces
that would otherwise be the hard blockers:

| Piece | b12x location | Status |
|-------|---------------|--------|
| **GLM_NSA sparse-MLA decode + extend** | `b12x/attention/mla/` (`api.py: sparse_mla_decode_forward`, `sparse_mla_extend_forward`) | Done; accuracy ≥0.9995 vs dense FP32 oracle; PTX-stable on SM120 (per `docs/mla_sm120_postmortem.md`) |
| **DSA indexer (score + top-k 2048)** | `b12x/attention/indexer/` (`fused_indexer.py`, `persistent_topk.py`) | Done; persistent top-k 2048 matches GLM-5.2 `index_topk` |
| **NVFP4 / W4A16 / W4A8 TP MoE** | `b12x/moe/` (compact + dynamic; SwiGLU-OAI) | Done |
| **PCIe one-shot allreduce** | `b12x/distributed/pcie_oneshot.cu` | Done (for no-NVLink rigs) |

### Critical compatibility check — PASSES (dims)

b12x's GLM_NSA MLA uses the **absorbed-latent** convention (from `tests/nsa_mla_numerical_reference_battery.py`):
```
MLA_NOPE_DIM = kv_lora_rank = 512
MLA_ROPE_DIM = 64
MLA_Q_DIM    = 576  (= 512 + 64)
```
Against GLM-5.2: `kv_lora_rank=512` ✓, `qk_rope_head_dim=64` ✓, q absorbed = 576 ✓.

### ⚠️ Flag for Phase 2 kernel integration: V-head-dim convention

- b12x absorbed contract: `MLA_V_HEAD_DIM = MLA_NOPE_DIM = 512` (V kept in latent/absorbed form).
- GLM-5.2 config: `v_head_dim = 256` (unabsorbed per-head V, after `kv_b` decompression).
- These are the **absorbed vs decompressed views of the same MLA**, reconcilable via V-absorption
  (fold `kv_b`'s V-part into `o_proj`). This is a Phase-2 (SM120 kernel wiring) concern.
- **Phase 1** uses decompressed MLA (no absorption) for correctness on a minimodel, so config's
  256 applies directly and b12x is not involved yet.

### b12x byte-layout verification needed

b12x GLM_NSA stores KV as raw e4m3 with arbitrary-fp32 inline group scales (per `decode_math.py`,
the "ARBITRARY_FP32" path). The exact byte layout (e.g. the 576-per-token packed stride) must be
confirmed against GLM-5.2's HF tensors empirically — dims match, byte packing needs a minimodel run.
This is the single biggest correctness risk for the SM120 fast path and must be validated in Phase 2.

### b12x dependencies (for when we wire it in, Phase 2)

`torch>=2.12`, `nvidia-cutlass-dsl>=4.5.2`, `cuda-python`, `apache-tvm-ffi`. JIT-compiles CuTeDSL
kernels — **will not run on SM86/SM89 at all**. SM120 only.

---

## 4. ExLlamaV3 — what exists vs. what's missing

### Already present and reusable

- `architecture/glm4_moe.py` — GLM-MoE layer wiring, dense/sparse split, chat template, tensor
  keys (`experts.E.gate_proj` etc.). The MoE tensor keys **match GLM-5.2 exactly**.
- `modules/block_sparse_mlp.py` with `router_type="dots"` — sigmoid + noaux_tc routing +
  shared experts. Matches GLM-5.2 gating **1:1**.
- `modules/minimax_m3_indexer.py`, `minimax_m3_sparse_attn.py`, `minimax_m3_indexer_triton.py`
  — DSA block-selection + gathered sparse attention engine. Reusable for DSA (Phase 3).
- `model/model_segmented.py`, `model/model_tp_*.py` — mixed-GPU layer-split + tensor-parallel.
  Hardened for MiniMax-M3 on these exact GPUs. A strength here.
- EXL3 quantization pipeline: `convert.py` → `exllamav3/conversion/convert_model.py`.
  Calibration captures all experts. Quant scripts are bash wrappers (see MiniMax samples).
- `util/rope.py` **GPTJ (interleaved) RoPE** — GLM-5.2's `rope_interleave=true` maps here
  (already used by `glm4.py`, `cohere.py`, `ernie4_5*.py`).

### Missing (the work)

1. **MLA attention module** — the real blocker. New attention path: `q_a_proj → q_a_layernorm →
   q_b_proj`, `kv_a_proj_with_mqa` → split compressed KV (512) + decoupled k-rope (64) →
   `kv_a_layernorm` → `kv_b_proj`, decoupled interleaved RoPE on the rope part, concat nope+rope,
   `o_proj`. Two backends later: SM120 → b12x absorbed; SM86/89 → Triton/torch decompressed.
2. **DSA indexer variant for GLM** — Phase 3. Indexer math differs (q-latent reuse via
   `indexer.wq_b`, shared/full reuse across layers, `weights_proj`, biased `k_norm`). Sparse-gather
   engine reusable; index computation is new. **Skippable for correctness** (dense MLA works).
3. **`architecture/glm5_moe_dsa.py`** — config + model wiring (MLA attn + GLM-MoE MLP + optional
   DSA; skip MTP layer 78 for v1).
4. **MTP head (layer 78)** — skip for v1 (needed only for speculative decode).

---

## 5. Where to find reference implementations

| Topic | File | Notes |
|-------|------|-------|
| MLA tensor load + graph | `llama.cpp/src/models/glm-dsa.cpp` | `load_arch_tensors` shows q_a/q_b/kv_a_mqa/kv_b/o dims and indexer tensors |
| MLA forward (absorption) | `llama.cpp/src/llama-graph.cpp` (~line 2060-2170) | `v_mla` absorption / decompress-back-from-MQA |
| MLA Python (absorbed) | `vllm/vllm/model_executor/models/deepseek_v2.py` | DeepSeek MLA forward; `q_a/kv_a` projections |
| GLM-specific MLA + DSA | `vllm/vllm/model_executor/models/glm4_moe_lite.py` | fused qkv_a_proj, index_topk path |
| DSA dual KV cache | `llama.cpp/src/llama-kv-cache-dsa.*` | MLA cache + lightning indexer cache |
| SM120 MLA kernel | `b12x/b12x/attention/mla/api.py` | `sparse_mla_decode_forward` / `sparse_mla_extend_forward` |
| SM120 DSA indexer | `b12x/b12x/attention/indexer/` + `b12x/attention/indexer/MSA.md` | MSA index tensor contract |
| MoE (GLM-4-MoE) | `exllamav3/exllamav3/architecture/glm4_moe.py` | tensor keys + `BlockSparseMLP` wiring |
| MiniMax DSA engine | `exllamav3/exllamav3/modules/minimax_m3_*.py` | reusable block-sparse gather |
| Mixed-GPU TP/PP | `exllamav3/exllamav3/model/model_segmented.py`, `model_tp_*.py` | layer-split + per-pair NCCL |
| RoPE interleave | `exllamav3/exllamav3/util/rope.py` (GPTJ) | GLM uses GPTJ style |
| Quant pipeline | `exllamav3/convert.py`, `exllamav3/exllamav3/conversion/convert_model.py` | argparser, calibration, sharding |
| Quant script sample | `exllamav3/quantize_minimax_m3_3bpw_mini4_3gpu.sh` | minimodel quant template |
| Community GLM-5/5.1 runs | `rtx6kpro/models/glm5.md`, `rtx6kpro/models/glm5.1/` | confirms "DSA can be bypassed for correctness" |

---

## 6. Key simplification (from rtx6kpro GLM-5 wiki)

> SGLang runs GLM-5 as if it were DeepSeek V3.1 — using MLA kernels that **ignore the sparsity
> mask**. This is backwards compatible: computing full attention is slightly wasteful but **not
> accuracy-degrading**.

**DSA is an optimization, not a correctness requirement.** Phase 1 ignores DSA entirely and runs
dense MLA. DSA is brought back only for long-context speedup (Phase 3), gated on correctness.
