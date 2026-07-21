# MiniMax-M3 Sparse Support Implementation Plan

## Goal

Implement narrow MiniMax-M3 support for this hardware setup with:

- Ampere support
- sparse attention
- paged KV cache
- tensor/expert parallel support
- uneven GPU memory support

Primary target: **ExLlamaV3**.

Secondary/reference targets:

- **vLLM**: reference implementation for MiniMax-M3 sparse/indexer kernels
- **llama.cpp**: dense GGUF baseline only

## Current local findings

### Model

Model path:

```text
/mnt/nvme2n1/gallama2/models/MiniMax-M3-full
```

Relevant config values:

```text
architecture: top-level MiniMaxM3SparseForConditionalGeneration, nested text_config MiniMaxM3SparseForCausalLM
hidden_size: 6144
num_hidden_layers: 60
num_attention_heads: 64
num_key_value_heads: 4
head_dim: 128
rotary_dim: 64
partial_rotary_factor: 0.5
rope_theta: 5000000
num_local_experts: 128
num_experts_per_tok: 4
n_shared_experts: 1
dense_intermediate_size: 12288
routed expert intermediate_size: 3072
shared_intermediate_size: 3072
leading dense layers: 3
sparse block size: 128
sparse top-k blocks: 16
sparse index heads: 4
sparse index dim: 128
sparse local blocks: 1
sparse init blocks: 0
swiglu_alpha: 1.702
swiglu_beta: 1.0 default if absent
swiglu_limit: 7.0
```

Sparse/MoE starts after the first 3 dense layers in this checkpoint, but implementation should read `moe_layer_freq` and `sparse_attention_freq` arrays instead of hard-coding layer ids.

The downloaded checkpoint is VL-wrapped. Initial text-only support should load the top-level `MiniMaxM3SparseForConditionalGeneration` checkpoint, use the nested `text_config`, and ignore vision/projector tensors without assuming they are absent.

Actual safetensor keys are prefixed with `language_model.`. Initial narrow support should use that prefix directly, or auto-detect a `base_prefix` of either `language_model.` or empty for future text-only checkpoints.

### Hardware

Observed GPUs:

```text
0: RTX 5090, 32 GB, SM120
1: RTX 3090, 24 GB, SM86
2: RTX 4090, 24 GB, SM89
3: RTX 3090, 24 GB, SM86
4: RTX PRO 6000 Blackwell, 96 GB, SM120
5: RTX 3090, 24 GB, SM86
```

Ampere must be supported, so avoid Blackwell-only kernels as mandatory path.

## Target choice

### Use ExLlamaV3 as runtime target

Reasons:

- Already supports EXL3 quantization.
- Already has paged KV cache.
- Already has tensor parallel and expert parallel infrastructure.
- Supports uneven device allocation with `use_per_device`.
- Already supports MiniMax-M2, which is structurally close enough to bootstrap MiniMax-M3.
- Implementation is mostly Python + Triton/CUDA extension, less invasive than llama.cpp.

### Use vLLM as reference

Relevant files:

```text
vllm/vllm/models/minimax_m3/nvidia/model.py
vllm/vllm/models/minimax_m3/common/indexer.py
vllm/vllm/models/minimax_m3/common/sparse_attention.py
vllm/vllm/models/minimax_m3/common/ops/index_topk.py
vllm/vllm/models/minimax_m3/common/ops/sparse_attn.py
```

Important: vLLM already has a Triton sparse attention fallback. The SM100 MSA path is optional. The Triton path is the one to port/use for Ampere.

### Do not use llama.cpp as primary target

Reasons:

- Current MiniMax-M3 PR intentionally drops sparse/index tensors during GGUF conversion.
- Current graph uses dense attention fallback.
- Tensor parallel mode rejects MiniMax-M3.
- Adding sparse paged attention and tensor parallel to llama.cpp would require deeper GGML/CUDA changes.

Use llama.cpp only as a dense correctness/performance baseline.

## Current implementation status

Updated: **2026-06-19**

Local ExLlamaV3 fork status:

```text
repo: /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
branch: master, local commits ahead of origin
commits:
  15971e6 Add dense MiniMax-M3 architecture support
  10fd2c0 Add MiniMax-M3 RTX 6000 quantization script
  0a0a722 Add MiniMax-M3 full 3-GPU quantization script
  efdf13a Use 8bpw head for MiniMax-M3 full quantization
```

Implemented so far:

- Dense-only MiniMax-M3 architecture registration in ExLlamaV3.
- `MiniMaxM3SparseForConditionalGeneration` support for the downloaded VL-wrapped checkpoint.
- `MiniMaxM3SparseForCausalLM` alias class for future text-only checkpoints.
- Nested `text_config` reading.
- Tensor prefix autodetect, currently `language_model.` for this checkpoint.
- Gemma-style RMSNorm via `constant_bias = 1.0`.
- Partial RoPE config from `rotary_dim = 64`, `partial_rotary_factor = 0.5`.
- Dense first layers and MoE later layers using `moe_layer_freq`.
- Shared expert path wired under `block_sparse_moe.shared_experts`.
- Routing bias tensor path fixed as `block_sparse_moe.e_score_correction_bias`.
- Torch fallback for `swigluoai` in dense `GatedMLP` and `BlockSparseMLP`.
- Sparse index tensors are registered as submodules so conversion should keep:
  - `index_q_proj`
  - `index_k_proj`
  - `index_q_norm`
  - `index_k_norm`

Important limitation:

- Sparse attention/indexer kernels are **not implemented yet**.
- Runtime dense attention fallback has been verified after conversion; sparse tensors are still not consumed.
- Sparse index tensors are preserved for later Phase 3/4 work but not consumed yet.

Installed env:

```text
conda env: exl_minimax
installed package: exllamav3 0.0.43 from local fork
native extension installed: exllamav3_ext.cpython-312-x86_64-linux-gnu.so
verified config load: MiniMaxM3Config MiniMaxM3SparseForConditionalGeneration language_model. 6144 60
```

Quantization scripts prepared:

```text
exllamav3/quantize_minimax_m3_3bpw_rtx6000.sh
exllamav3/quantize_minimax_m3_3bpw_full_3gpu.sh
```

Current recommended overnight conversion script:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
./quantize_minimax_m3_3bpw_full_3gpu.sh fresh
```

Full 3-GPU script defaults:

```text
CUDA_VISIBLE_DEVICES=4,0,2
logical 0 = physical GPU 4 = RTX PRO 6000 Blackwell, 96 GB
logical 1 = physical GPU 0 = RTX 5090, 32 GB
logical 2 = physical GPU 2 = RTX 4090, 24 GB
DEVICE_RATIOS=5,5,4
BITS=3.0
HEAD_BITS=8
CAL_ROWS=250
CAL_COLS=2048
HQ=1 -> passes --hq
PARALLEL_MODE=1 -> passes --parallel_mode / -pm
POWER_LIMITS=4:450,0:450
OUT_DIR=/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
WORK_DIR=/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Operational notes:

- `fresh` refuses to overwrite non-empty output/work dirs. If rerunning from scratch, remove both dirs manually first.
- `resume` can continue an interrupted run, but do not resume across incompatible settings changes such as changing `HEAD_BITS`.
- Previous OOM during single-GPU quantization was caused by an already-running Gallama/ExLlama service occupying most VRAM, not necessarily by converter behavior.
- A 3.0 bpw output with 8 bpw head and `--hq` is expected roughly around **170-190 GB**, depending on EXL3 overhead and HQ layer choices.

Dense EXL3 verification completed on **2026-06-19**:

```text
smoke-test script: exllamav3/test_minimax_m3_dense_attention.py
model: /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
run command:
  cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
    conda run -n exl_minimax python test_minimax_m3_dense_attention.py
```

Verification results:

```text
config: MiniMaxM3Config MiniMaxM3SparseForConditionalGeneration language_model. 6144 60
sparse index tensors in EXL3 index: 228 self_attn.index_* entries
loaded in ~35.4s
cuda:0 RTX PRO 6000 logical used ~88.27 GiB
cuda:1 RTX 5090 logical used ~28.11 GiB
cuda:2 RTX 4090 logical used ~19.04 GiB
cuda:3 RTX 3090 logical used ~20.06 GiB
cuda:4/cuda:5 logical RTX 3090s effectively unused by layer-split loader
math prompt, 178 tokens -> x = 12
long needle prompt, 2129 tokens -> RAVEN-42
```

Important notes from the dense test:

- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID`; without it Torch logical GPU ordering was surprising.
- Use the MiniMax HF chat template via `tokenizer.hf_render_chat_template(..., thinking_mode="disabled")`; the current `model.default_chat_prompt()` ChatML fallback is wrong for this checkpoint.
- `config.eos_token_id` is initially `None`, but after `Tokenizer.from_config(config)` EOS becomes `200020` / `[e~[` and `config.eos_token_id_list` becomes `[None, 200020]`.
- Use `encode_special_tokens=True` when passing rendered MiniMax template text to `Generator.generate()`.
- A 2048-token cache is too small for the 2129-token long prompt; 3072 worked.

Tensor-parallel dense EXL3 smoke test completed on **2026-06-19**:

```text
run command:
  cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
    conda run -n exl_minimax python test_minimax_m3_dense_attention.py --tensor-p --skip-long --verbose

load mode: tensor_p=True
use_per_device: [88, 28, 21, 21, 21, 21]
tp_dev_limits: attn=4, moe=6, mlp=4, linear=4
tp_options: moe_tensor_split=False
loaded in ~59.9s
cuda:0 RTX PRO 6000 logical used ~68.18 GiB
cuda:1 RTX 5090 logical used ~23.56 GiB
cuda:2 RTX 4090 logical used ~16.75 GiB
cuda:3 RTX 3090 logical used ~16.35 GiB
cuda:4 RTX 3090 logical used ~16.35 GiB
cuda:5 RTX 3090 logical used ~16.47 GiB
math prompt, 178 tokens -> x = 12
```

Remaining verification before sparse work:

1. Keep the dense smoke test passing while sparse work is added.
2. llama.cpp dense baseline comparison is optional/non-blocking because quant/runtime differ.

## Implementation phases

## Phase 0: Baselines and reference outputs

### Objective

Have known-good outputs for debugging.

### Tasks

1. Build/run llama.cpp dense MiniMax-M3 baseline using existing GGUF.
2. Run vLLM MiniMax-M3 if possible on a smaller/limited config, or at least use vLLM kernels as code reference.
3. Save fixed prompts and logits/tokens for comparison.

### Success criteria

- llama.cpp dense path can produce coherent output.
- A small fixed prompt produces reproducible tokens.
- Reference prompt set is saved.

## Phase 1: ExLlamaV3 dense MiniMax-M3 architecture

### Objective

Run MiniMax-M3 in ExLlamaV3 with dense attention first. No sparse attention yet.

### Files likely touched

```text
exllamav3/exllamav3/architecture/architectures.py
exllamav3/exllamav3/architecture/minimax_m3.py
exllamav3/exllamav3/modules/mlp.py
exllamav3/exllamav3/modules/block_sparse_mlp.py
```

### Tasks

1. Add `MiniMaxM3Config`.
   - Primary arch string for the downloaded checkpoint: `MiniMaxM3SparseForConditionalGeneration`.
   - Read model dimensions from nested `text_config`.
   - Optionally support `MiniMaxM3SparseForCausalLM` via alias/secondary config for future text-only checkpoints.
   - Auto-detect tensor key prefix: `language_model.` for this checkpoint, empty for future text-only checkpoints.
   - Ignore vision config initially.

2. Add `MiniMaxM3Model`.
   - Embedding.
   - 60 transformer blocks.
   - Dense MLP layers where `moe_layer_freq[i] == 0`, using `dense_intermediate_size = 12288`.
   - MoE layers where `moe_layer_freq[i] != 0`, using routed `intermediate_size = 3072` plus shared expert `shared_intermediate_size = 3072`.
   - Sparse-attention layers from `sparse_attention_config.sparse_attention_freq`, not hard-coded layer ids.
   - Final norm + lm head.

3. Implement/enable required config behavior.
   - `qk_norm_type = per_head`.
   - `use_gemma_norm = true`.
   - q/k/index norm tensors are shape `(128,)`, shared across heads by head dimension.
   - partial rotary with `rotary_dim = 64`, `head_dim = 128`.
   - `hidden_act = swigluoai`; implement a Torch correctness path first, before fused kernels. Include `swiglu_alpha`, `swiglu_beta` defaulting to `1.0` when absent, and `swiglu_limit`.

4. Add dense attention fallback.
   - Use normal ExLlama paged/dense attention.
   - Ignore sparse index branch for now.

5. Add MoE behavior.
   - Sigmoid routing.
   - Routing bias.
   - `routed_scaling_factor = 2.0`.
   - Shared expert path.
   - Configure MoE bias as `key_e_score_bias = "e_score_correction_bias"` under `block_sparse_moe`, not under `block_sparse_moe.gate`.

### Success criteria

- Model loads in dense mode after EXL3 conversion.
- First token logits roughly match llama.cpp dense baseline.
- Short generation works without sparse attention.

## Phase 2: EXL3 conversion support

### Objective

Convert MiniMax-M3 from HF safetensors to EXL3 without dropping sparse index tensors.

### Files likely touched

```text
exllamav3/convert.py
exllamav3/exllamav3/model/config.py
exllamav3/exllamav3/architecture/minimax_m3.py
```

### Required tensor handling

Keep/load at least:

```text
language_model.model.embed_tokens.weight
language_model.model.layers.*.self_attn.q_proj.weight
language_model.model.layers.*.self_attn.k_proj.weight
language_model.model.layers.*.self_attn.v_proj.weight
language_model.model.layers.*.self_attn.o_proj.weight
language_model.model.layers.*.self_attn.q_norm.weight
language_model.model.layers.*.self_attn.k_norm.weight
language_model.model.layers.*.self_attn.index_q_proj.weight
language_model.model.layers.*.self_attn.index_k_proj.weight
language_model.model.layers.*.self_attn.index_q_norm.weight
language_model.model.layers.*.self_attn.index_k_norm.weight
language_model.model.layers.*.mlp.gate_proj.weight
language_model.model.layers.*.mlp.up_proj.weight
language_model.model.layers.*.mlp.down_proj.weight
language_model.model.layers.*.block_sparse_moe.gate.weight
language_model.model.layers.*.block_sparse_moe.e_score_correction_bias
language_model.model.layers.*.block_sparse_moe.experts.*.w1.weight
language_model.model.layers.*.block_sparse_moe.experts.*.w2.weight
language_model.model.layers.*.block_sparse_moe.experts.*.w3.weight
language_model.model.layers.*.block_sparse_moe.shared_experts.*
language_model.model.norm.weight
language_model.lm_head.weight
```

Exact names must be confirmed from the safetensors index before coding.

### Quantization target

Start with a small/fast test quant:

```text
3.0 - 3.7 bpw
```

Then move higher if VRAM allows.

### Success criteria

- Conversion completes.
- Converted config identifies MiniMax-M3.
- Dense ExLlamaV3 model loads from EXL3.
- No sparse index tensors are silently dropped.

## Phase 3: Sparse indexer

### Objective

Compute MiniMax-M3 lightning-indexer top-k block choices.

### Reference files

```text
vllm/vllm/models/minimax_m3/common/indexer.py
vllm/vllm/models/minimax_m3/common/ops/index_topk.py
```

### New ExLlama components

Added so far:

```text
exllamav3/exllamav3/modules/minimax_m3_indexer.py
tests/test_minimax_m3_indexer.py
```

Still likely add later:

```text
exllamav3/exllamav3/modules/minimax_m3_sparse_attn.py
exllamav3/exllamav3/modules/attention_fn/minimax_m3_sparse.py
```

### Tasks

1. Add index projections to the attention module.
   - `index_q_proj`
   - `index_k_proj`
   - `index_q_norm`
   - `index_k_norm`

2. Add index key side cache.
   - One index-key vector per token.
   - vLLM uses one sparse block per page (`128`).
   - ExLlamaV3 currently uses `PAGE_SIZE = 256`, so the index side cache must map two MiniMax sparse blocks per ExLlama page:

```text
page_offset = sparse_block_id * 128 // PAGE_SIZE
token_offset = (sparse_block_id * 128) % PAGE_SIZE
```

3. Implement block scoring.
   - Query: index query heads.
   - Key: cached index keys.
   - Score type: `max`.
   - Select exactly `sparse_topk_blocks` blocks.
   - Follow vLLM representation: local/init blocks are forced or biased into the same top-k slots, not appended as extra slots.
   - Initial block count is 0, local block count is 1.

4. Port/adapt Triton index kernels.
   - Prefer direct port from vLLM `index_topk.py`.
   - Keep only MiniMax-M3 fixed dimensions initially.

### Current Phase 3 status

Completed on **2026-06-19**:

- Added `minimax_m3_indexer.py` with a PyTorch reference implementation for:
  - block scoring by max dot product over visible tokens
  - top-k block selection with forced init/local priorities
  - prefill/decode helper paths
- Added tests covering:
  - ExLlama `PAGE_SIZE=256` mapping to two MiniMax sparse blocks of `128`
  - forced init/local block priority behavior
  - single-token decode top-k selection
  - side-cache scatter across ExLlama page boundaries
- Wired sparse index projections into `Attention` behind runtime debug flags:
  - `minimax_m3_run_indexer`
  - `minimax_m3_sparse_debug`
  - `minimax_m3_validate_topk`
- Added lazy per-layer index-key side cache and stores top-k results in `params["minimax_m3_topk"][layer_idx]`.
- Added `test_minimax_m3_sparse_indexer_real_model.py` real-model smoke test for direct prefill/decode with indexer enabled.
- Fixed `Attention.run_minimax_m3_indexer()` to pass prefill/decode helper dimensions by keyword, avoiding positional argument drift.

Verification:

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
# 4 passed
```

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python test_minimax_m3_sparse_indexer_real_model.py \
  --cache-size 512 --min-prompt-tokens 180 --decode

loaded in 34.6s
prefill_tokens 198
prefill_with_indexer in 1.82s
topk layers 57 sample_layer 3 shape (4, 198, 16) last_query_head0 [1, 0, -1, ...]
decode_with_indexer in 0.08s
topk layers 57 sample_layer 3 shape (4, 1, 16) last_query_head0 [1, 0, -1, ...]
```

### Success criteria

- For a test sequence, indexer emits stable top-k block indices.
- Output shape matches expected:

```text
[num_index_heads_local_or_kv_heads, total_query_tokens, sparse_topk_blocks]
```

For the global config, `num_index_heads == num_key_value_heads == 4`. Under TP these are local counts, and the indexer head partition must stay aligned with the KV head partition.

- Works on RTX 3090 / SM86.

## Phase 4: Sparse paged attention

### Objective

Use selected sparse blocks for actual attention.

### Reference files

```text
vllm/vllm/models/minimax_m3/common/sparse_attention.py
vllm/vllm/models/minimax_m3/common/ops/sparse_attn.py
```

### Important cache-layout issue

MiniMax sparse block size is 128.

ExLlamaV3 currently has:

```text
PAGE_SIZE = 256
```

Do not change global page size initially. Instead map sparse block to half-page:

```text
page_id = sparse_block_id // 2
offset_in_page = (sparse_block_id % 2) * 128
```

The sparse attention kernel must load only the 128-token half-page selected by the indexer.

### Phase 4 split

Do **not** implement Phase 4 as one large change. Sparse attention bugs are subtle, especially with MiniMax `128`-token sparse blocks mapped onto ExLlama `256`-token pages.

#### Phase 4A — PyTorch reference sparse attention

1. Add a slow/debug-only PyTorch sparse attention path.
2. Consume validated `params["minimax_m3_topk"][layer_idx]` from Phase 3.
3. Gather selected paged K/V sparse blocks with correct `PAGE_SIZE=256` / sparse-block `128` mapping.
4. Apply exact causal masking inside selected blocks.
5. Compare against dense fallback on short contexts where selected blocks cover every valid block.

Completed on **2026-06-19**:

- Added `exllamav3/modules/minimax_m3_sparse_attn.py` with a slow PyTorch sparse paged attention reference path.
- Added `tests/test_minimax_m3_sparse_attn.py` covering sparse-vs-dense equivalence when top-k covers all visible blocks and second-half-page sparse block mapping.
- Wired the reference path behind `params["minimax_m3_sparse_attention_ref"]`; dense attention remains the default.
- Extended `test_minimax_m3_sparse_indexer_real_model.py` with `--sparse-attn-ref`.

Verification:

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py tests/test_minimax_m3_sparse_attn.py
# 6 passed

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python test_minimax_m3_sparse_indexer_real_model.py \
  --cache-size 512 --min-prompt-tokens 16 --decode --sparse-attn-ref

prefill_tokens 198
prefill_with_indexer in 54.88s
topk layers 57 sample_layer 3 shape (4, 198, 16)
decode_with_indexer in 0.37s
topk layers 57 sample_layer 3 shape (4, 1, 16)
```

#### Phase 4B — Triton sparse prefill kernel

1. Port/adapt the vLLM prefill sparse attention kernel.
2. Validate against Phase 4A reference first.
3. Then validate against dense fallback when top-k covers all valid blocks.

Completed on **2026-06-19**:

- Added `minimax_m3_sparse_attention_prefill_triton()` in `exllamav3/modules/minimax_m3_sparse_attn.py`.
- Added an initial portable Triton kernel using one query row per program so each row can consume its own per-query top-k block list.
- Wired the Triton prefill path behind `params["minimax_m3_sparse_attention_triton"]`; one-token decode falls back to the Phase 4A PyTorch reference until Phase 4C.
- Extended `test_minimax_m3_sparse_indexer_real_model.py` with `--sparse-attn-triton`.
- Added unit coverage comparing Triton prefill output against the Phase 4A reference when top-k covers all visible tokens.

Verification:

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py tests/test_minimax_m3_sparse_attn.py
# 7 passed

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python test_minimax_m3_sparse_indexer_real_model.py \
  --cache-size 512 --min-prompt-tokens 16 --decode --sparse-attn-triton

prefill_tokens 198
prefill_with_indexer in 2.97s
topk layers 57 sample_layer 3 shape (4, 198, 16)
decode_with_indexer in 0.39s
topk layers 57 sample_layer 3 shape (4, 1, 16)
```

Current limitation:

- Phase 4C decode is now wired for `--sparse-attn-triton --decode`, but runtime sparse attention still needs Phase 4D benchmarking and cleanup before becoming a default path.

#### Phase 4C — Triton sparse decode kernel

1. Add decode/split-K sparse attention.
2. Validate one-token decode against Phase 4A reference and dense fallback coverage cases.
3. Confirm generation still works on RTX 3090 / SM86.

Completed on **2026-06-19**:

- Added `minimax_m3_sparse_attention_decode_triton()` with split-K over selected sparse top-k blocks and a merge kernel.
- Wired Triton sparse decode into `Attention` for `seqlen == 1`; Triton sparse prefill remains used for `seqlen > 1`.
- Added unit coverage comparing Triton decode against the Phase 4A reference, dense decode coverage with prefix cache, empty split-K chunks, and SM86 execution.

Verification:

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py tests/test_minimax_m3_sparse_attn.py
# 10 passed

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  PYTHONPATH=. conda run -n exl_minimax pytest -q tests/test_minimax_m3_sparse_attn.py
# 6 passed on RTX 3090 / SM86

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python test_minimax_m3_sparse_indexer_real_model.py \
  --cache-size 512 --min-prompt-tokens 16 --decode --sparse-attn-triton

prefill_tokens 198
prefill_with_indexer in 2.30s
decode_with_indexer in 0.78s
```

#### Phase 4D — runtime integration and benchmark

1. Add a clean runtime toggle for sparse attention.
2. Keep dense fallback and indexer debug flags available.
3. Benchmark dense vs sparse at long context.
4. Only optimize for Blackwell after the portable Ampere path works.

Completed on **2026-06-19**:

- Added clean runtime mode `params["minimax_m3_sparse_attention"]` with values `"dense"`, `"ref"`, and `"triton"`.
- Kept compatibility aliases: `minimax_m3_sparse_attention_ref`, `minimax_m3_sparse_attention_triton`, and `minimax_m3_force_triton`.
- Added `minimax_m3_dense_attn` as an explicit dense override; indexer debug flags (`minimax_m3_run_indexer`, `minimax_m3_sparse_debug`, `minimax_m3_validate_topk`) still run independently.
- Added `bench_minimax_m3_sparse_attention.py` for dense/ref/Triton sparse prefill+decode timing.
- Updated `test_minimax_m3_sparse_indexer_real_model.py` with `--sparse-attn {dense,ref,triton}` while preserving old flags.

Verification:

```text
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py
# 16 passed

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python test_minimax_m3_sparse_indexer_real_model.py \
  --cache-size 512 --min-prompt-tokens 16 --decode --sparse-attn triton

prefill_tokens 198
prefill_with_indexer in 2.33s
decode_with_indexer in 0.10s
```

Benchmark snapshot, six-GPU uneven setup, dense vs Triton sparse, prompt 1028 tokens, one warmup excluded:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 2048 --min-prompt-tokens 1024 --warmups 1 --repeats 1 --modes dense,triton

dense: prefill 1.209s (849.7 tok/s), decode 0.033s/token
triton: prefill 14.527s (70.7 tok/s), decode 0.055s/token
```

Longer prompt snapshot, prompt 2050 tokens, single measured run:

```text
dense: prefill 1.984s (1032.9 tok/s), decode 0.070s/token
triton: prefill 45.587s (44.9 tok/s), decode 0.657s/token
```

Conclusion: runtime integration works and remains portable, but sparse Triton is slower than dense in this Phase 4D baseline. Keep dense as the default until Phase 6 profiling/tuning improves sparse prefill/indexer overhead.

### Success criteria

- Sparse attention runs on SM86.
- Decode works with paged cache.
- Prefill works for long prompts.
- Output remains coherent and does not degrade versus dense fallback unexpectedly.

## Phase 5: Tensor/expert parallel on uneven GPUs

### Objective

Run quantized MiniMax-M3 across uneven GPUs.

### ExLlamaV3 mechanisms to use

```python
model.load(
    tensor_p=True,
    use_per_device=[...],
    tp_dev_limits={...},
    tp_options={...},
)
```

Relevant existing ExLlamaV3 behavior:

- `use_per_device` supports uneven memory budgets.
- attention TP splits by heads.
- MoE can use expert parallel.
- `tp_options["moe_tensor_split"]` can force tensor split for MoE if needed.

### Constraints

MiniMax-M3 has:

```text
num_key_value_heads = 4
sparse_num_index_heads = 4
```

So attention/indexer TP is naturally limited to divisors of 4.

Recommended initial strategy:

- Use at most 4-way TP for attention/indexer.
- Use expert parallel for MoE across more GPUs if ExLlama allocator supports it cleanly.
- Put largest share on GPU 4, then GPU 0, then 4090/3090s.

### Suggested initial load shape

Example only; adjust after real free VRAM:

```python
use_per_device = [24, 18, 20, 18, 80, 18]
tp_dev_limits = {
    "attn": 4,
    "moe": 6,
    "mlp": 4,
    "linear": 4,
}
tp_options = {
    "moe_tensor_split": False,
}
```

### Success criteria

- Model loads with uneven memory budgets.
- Attention/indexer output is correctly all-reduced/gathered.
- MoE routing works across devices.
- Decode produces stable tokens.

### Current Phase 5 status

Completed on **2026-06-19**:

- Added MiniMax-M3 sparse index projection/norm export/import in `Attention.tp_export()` / `Attention.tp_import()`.
- Split `index_q_proj` by the same KV/index-head TP range as attention while replicating `index_k_proj` and index norms on participating attention shards.
- Preserved MiniMax-M3 sparse attention runtime metadata across TP worker import.
- Accounted for replicated indexer storage in attention TP allocation.
- Extended `test_minimax_m3_sparse_indexer_real_model.py` with tensor-parallel load options for uneven GPU smoke testing.

Verification:

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py
# 16 passed

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python test_minimax_m3_sparse_indexer_real_model.py \
  --cache-size 512 --min-prompt-tokens 16 --decode --tensor-p --sparse-attn triton

loaded in 59.8s
prefill_tokens 198
prefill_with_indexer in 3.30s
decode_with_indexer in 0.88s
```

Current note:

- Parent-process top-k validation is skipped in TP smoke mode because top-k tensors are worker-local inside TP params. The successful Triton sparse prefill/decode run verifies those worker-local top-k tensors are produced and consumed by sparse attention.

## Phase 6: Performance and memory tuning

### Tasks

1. Benchmark dense vs sparse.
2. Benchmark prefill and decode separately.
3. Tune:
   - EXL3 bpw
   - KV cache dtype
   - max context
   - GPU allocation
   - MoE expert/tensor split mode
4. Confirm Ampere path does not accidentally import/use SM100-only kernels.

### Current Phase 6 status

Started on **2026-06-19**:

- Added an explicit benchmark `index` mode to isolate lightning-indexer overhead from dense attention and Triton sparse attention.
- Added benchmark/load knobs for tensor parallel options and sparse Triton tuning:
  - `--tensor-p`, `--tp-dev-limits`, `--moe-tensor-split`
  - `--sparse-prefill-block-n`, `--sparse-prefill-block-dv`
  - `--sparse-decode-block-n`, `--sparse-decode-block-dv`, `--sparse-decode-topk-chunks`
- Vectorized MiniMax-M3 indexer prefill scoring/top-k. The previous Python per-token/per-block reference path was the largest Phase 6 prefill bottleneck.
- Replaced per-token paged cache scatter for sparse K/V and index-K side cache with per-page chunk copies.
- Kept the sparse path on local PyTorch/Triton code; no SM100-only vLLM MSA import or dependency is used.
- Added runtime `hybrid` sparse-attention mode: Triton sparse prefill for `seqlen > 1`, dense attention for one-token decode with MiniMax indexer skipped.

Verification:

```text
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py
# 17 passed
```

Benchmark snapshot, six-GPU uneven setup, prompt 1027 prefill tokens:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 2048 --min-prompt-tokens 1024 --warmups 0 --repeats 1 --modes dense,index,triton

dense:  prefill 1.432s (717.2 tok/s), decode 0.061s/token
index:  prefill 1.380s (744.3 tok/s), decode 0.073s/token
triton: prefill 2.219s (462.7 tok/s), decode 0.090s/token
```

Longer prompt snapshot before sparse-kernel GQA optimization, prompt 2049 prefill tokens:

```text
dense:  prefill 1.986s (1031.5 tok/s), decode 0.071s/token
index:  prefill 1.995s (1027.1 tok/s), decode 0.097s/token
triton: prefill 4.356s (470.4 tok/s), decode 0.657s/token
```

GQA sparse-kernel snapshot after optimization, prompt 2049 prefill tokens:

```text
dense:  prefill 1.988s (1030.5 tok/s), decode 0.0718s/token (13.9 tok/s)
index:  prefill 2.009s (1019.9 tok/s), decode 0.0978s/token (10.2 tok/s)
triton: prefill 2.181s (939.3 tok/s), decode 0.1109s/token (9.0 tok/s)
```

Hybrid runtime snapshot, prompt 16393 prefill tokens, 64 decode tokens:

```text
dense:  prefill 13.082s (1253.1 tok/s), decode 1.664s (38.5 tok/s)
hybrid: prefill 12.207s (1343.0 tok/s), decode 1.484s (43.1 tok/s)
```

Current conclusion:

- GQA sparse prefill is now close to dense at 2K context (~91% of dense prefill throughput) and faster than dense at 16K.
- Sparse decode is no longer catastrophically slow, but full sparse decode is still behind dense because it must run indexer/top-k plus sparse attention.
- Hybrid sparse-prefill/dense-decode is the best practical long-context mode observed so far.
- Dense remains the safest default; use `minimax_m3_sparse_attention="hybrid"` for long-context prefill experiments.
### Success criteria

- Sparse attention beats dense attention at long context.
- Decode works on RTX 3090 participating GPUs.
- No Blackwell-only dependency is required.
## Future optional Blackwell optimization

After dense text, sparse attention, vision, and MTP support are working, revisit GPU-specific optimization for RTX 5090 / RTX PRO 6000 Blackwell systems.

Initial sparse implementation should stay on the portable Triton path for Ampere compatibility. Later optimization may add or dispatch to Blackwell-tuned kernels for SM120-class consumer/workstation Blackwell GPUs if profiling shows attention/indexer kernels are bottlenecks.

Do not assume vLLM's SM100-only MSA path applies directly to RTX 5090 / RTX PRO 6000; verify architecture support first.
## Debug toggles to add

Added runtime flags:

```text
minimax_m3_sparse_attention=dense/ref/triton/hybrid
minimax_m3_dense_attn=true/false
minimax_m3_sparse_debug=true/false
minimax_m3_force_triton=true/false
minimax_m3_validate_topk=true/false
```

Current behavior:

- Dense remains default after Phase 4D benchmarking showed sparse is still slower.
- `minimax_m3_sparse_attention="triton"` enables the portable Triton sparse path.
- `minimax_m3_sparse_attention="ref"` keeps the Phase 4A correctness path available.
- `minimax_m3_sparse_attention="hybrid"` uses Triton sparse prefill for multi-token chunks and dense attention for one-token decode.
- `minimax_m3_dense_attn=True` forces dense even when sparse mode is present.
- Debug/validation flags can run the indexer without switching attention to sparse.

## Validation prompts

Use a small fixed set:

```text
1. "Write a one paragraph explanation of sparse attention."
2. "Solve: if x + 7 = 19, what is x?"
3. "List three differences between RTX 3090 and RTX 4090."
4. Long-context retrieval prompt with a needle near the beginning.
5. Long-context retrieval prompt with a needle near the middle.
```

For each prompt, save:

- first-token logits if practical
- first 32 generated token ids
- text output
- runtime parameters

## Expected hard parts

1. Correct MiniMax-M3 tensor naming during EXL3 conversion.
2. Gemma-style norm semantics: HF/vLLM uses `1 + weight`; llama.cpp bakes it during conversion.
3. `swigluoai` activation implementation.
4. Shared expert + routed expert exact scaling.
5. Sparse block/page mapping because ExLlama page size is 256 but MiniMax sparse block size is 128.
6. TP for indexer heads because there are only 4 index heads.
7. Keeping Ampere path independent from SM100 MSA kernels.

## Recommended immediate next step

Start Phase 5, while keeping Phase 6 profiling/tuning notes for sparse attention:

1. Test tensor/expert parallel load with uneven GPU budgets.
2. Verify attention/indexer TP constraints around four KV/index heads.
3. Revisit sparse attention performance in Phase 6; dense remains default for now.

Dense MiniMax-M3, dense tensor-parallel smoke tests, Phase 3 indexer validation, Phase 4A reference sparse attention, Phase 4B Triton sparse prefill validation, Phase 4C sparse decode, and Phase 4D runtime toggles/benchmarking already pass.
