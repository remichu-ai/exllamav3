# MiniMax-M3 Tensor Parallel for Hybrid Mode — Handover

## Summary

TP for MiniMax-M3 hybrid sparse attention should already work with zero or minimal code changes. The head-splitting TP infrastructure is in place and the sparse indexer already handles split index heads. What remains: verify on the minimodel, then scale to full model.

## Architecture Constraints

| Property | Value | Implication |
|---|---|---|
| KV heads | 4 | Max 4-way attention TP |
| Q heads | 64 | GQA=16 per KV head |
| Index heads | 4 | 1:1 with KV heads |
| Index dim | 128 | Per-head index dimension |
| Experts (full model) | 128 | Expert parallel viable |
| Sparse block size | 128 | Must divide PAGE_SIZE |
| Top-k blocks | 16 | Per-head sparse blocks |

## How TP Splitting Works

ExLlamaV3 TP splits modules along a "channel" dimension. **Different modules can split along different channels in the same plan.**

### Attention Split (`channel_unit="heads"`)

```
TPAllocation(channel_unit="heads", channels_to_split=num_kv_heads)
```

- Splits Q/K/V/O projections by head range
- Each GPU: subset of KV heads + corresponding Q heads (preserving GQA=16)
- 4-GPU split: 1 KV head + 16 Q heads per GPU
- 2-GPU split: 2 KV heads + 32 Q heads per GPU
- All-reduce on `o_proj` output combines partial results
- Fired by `Attention.make_tp_allocation()` → `attn.py:1726`

### MoE Split — Two Modes

**Expert parallel** (default, `moe_tensor_split=False`):

```
TPAllocation(channel_unit="experts", channels_to_split=num_experts)
```

- Each GPU gets a subset of whole experts (all gate/up/down weights)
- Router runs on output device, broadcasts assignments
- Fired by `BlockSparseMLP.make_tp_allocation()` → `block_sparse_mlp.py:1056`

**Tensor parallel** (`moe_tensor_split=True`):

```
TPAllocation(channel_unit="channels", channels_to_split=intermediate_size//128)
```

- Each GPU gets a column-slice of EVERY expert's weight matrices
- All GPUs compute all experts; higher communication cost
- Better when expert count is small or intermediate_size is large

### How They Coexist

The `TPAllocator` builds a plan with separate entries per module key:

```python
plan["model.layers.0.self_attn"] = (0, 4, "heads")    # attention: 4-way
plan["model.layers.3.mlp"]      = (0, 32, "experts")  # MoE: 4×32 experts
plan["model.layers.3.mlp"]      = (0, 3072, "channels")   # or: tensor-split all experts
```

VRAM is jointly budgeted — larger GPUs get more heads + more experts.

## Key Files

### Attention / Sparse Path
| File | Role |
|---|---|
| `exllamav3/modules/attn.py` | Attention class: forward, TP export/import, indexer dispatch, sparse attention mode selection |
| `exllamav3/modules/minimax_m3_sparse_attn.py` | Sparse prefill/decode Triton kernels, KV cache update |
| `exllamav3/modules/minimax_m3_indexer_triton.py` | Index scoring + topk Triton kernels |
| `exllamav3/modules/minimax_m3_indexer.py` | Torch fallback indexer |

### TP Infrastructure
| File | Role |
|---|---|
| `exllamav3/model/model_tp.py` | TP mixin: create context, dispatch to workers, `_load_tp()` |
| `exllamav3/model/model_tp_fn.py` | Worker functions: `mp_model_forward`, `mp_model_worker` |
| `exllamav3/model/model_tp_alloc.py` | `TPAllocation`, `TPAllocator`: VRAM budgeting, plan compilation |
| `exllamav3/model/model_tp_backend.py` | NCCL/Native backend for all-reduce |
| `exllamav3/model/model_tp_shared.py` | Shared memory producer/consumer |

### Module TP Methods
| File | Methods |
|---|---|
| `exllamav3/modules/attn.py` | `make_tp_allocation` (L1726), `tp_export` (L1780), `tp_import` (L1843) |
| `exllamav3/modules/block_sparse_mlp.py` | `make_tp_allocation` (L1056), `tp_export` (L1093), `tp_import` (L1131) |
| `exllamav3/modules/linear.py` | `tp_import_split` (L522), `tp_import` (L549) |
| `exllamav3/modules/layernorm.py` | `tp_import` (L138), `tp_import_split` (L151) |
| `exllamav3/modules/rmsnorm.py` | Inherits from LayerNorm |
| `exllamav3/modules/transformer.py` | `tp_export` (L298/419), `tp_import` (L328/443) |

### Architecture
| File | Role |
|---|---|
| `exllamav3/architecture/minimax_m3.py` | MiniMax-M3 config + model construction, indexer tensor registration, `supports_tp: True` (L227) |
| `exllamav3/architecture/qwen3_moe.py` | Reference: Qwen3 MoE with TP (similar 4-KV-head + BlockSparseMLP pattern) |
| `exllamav3/architecture/mixtral.py` | Reference: Mixtral MoE with TP |

### Testing
| File | Role |
|---|---|
| `util/compare_minimax_m3_exl3_hf_reference.py` | Compare generation against HF golden fixture |
| `util/profile_minimax_m3_hybrid_kv_outer.py` | Profile sparse layer timing |
| `tests/test_minimax_m3_sparse_attn.py` | Unit tests for sparse attention |
| `tests/test_minimax_m3_runtime_toggles.py` | Runtime toggle tests |
| `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json` | Golden HF reference |

### Models
| Path | Type |
|---|---|
| `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich` | 4-layer sandwich minimodel (3bpw) |
| `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich` | 4-layer sandwich minimodel (8bpw, higher precision) |
| `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full` | Full 80-layer HF weights |
| `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090` | Full 80-layer 3bpw quant |

## Why TP Should Already Work for Hybrid

### Indexer in TP mode

The indexer splits correctly:

```
index_q_proj:  split by head range  → local heads only (e.g., 1/4)
index_k_proj:  replicated per device → full K-index on every GPU
index_q_norm:  weight is (128,) per-head → full import is correct (same dim on all GPUs)
index_k_norm:  weight is (128,) → full import is correct
```

Each device:
1. Runs local `index_q_proj` → shape `(bsz, q_len, 1, 128)` on 4-GPU split
2. Runs full `index_k_proj` → shape `(bsz, q_len, 128)` (identical across all GPUs)
3. Scores local Q-index against full K-index → local topk `(batch, 1, 16)`
4. Stores local topk in `params["minimax_m3_topk"]`

Code paths verified:
- `attn.py:602-603`: Pre-computed index Q/K from `project_qkv` (used when seqlen>1)
- `attn.py:838-839`: `num_index_heads = index_q_proj.out_features // index_dim` → correctly computes local count
- `attn.py:1726-1777`: `make_tp_allocation` for Attention — index_k_proj has `storage_per_device` (replicated)
- `attn.py:1882-1892`: `tp_import` — index_q_proj split, index_k_proj full import
- `minimax_m3_indexer_triton.py:768`: `num_index_heads = index_q.shape[1]` → dynamic from tensor shape ✓

### Sparse attention in TP mode

The sparse prefill kernel receives local tensors:

```
q:  (batch, query_len, local_num_q_heads, head_dim)   [16 heads on 4-GPU]
k:  (batch, query_len, local_num_kv_heads, head_dim)   [1 head]
v:  (batch, query_len, local_num_kv_heads, head_dim)
topk: (batch, local_num_kv_heads, 16)
cache: local KV cache (via has_split_cache → tp_cache_lookup)
```

Kernel computes:
```
group_size = local_num_q_heads // local_num_kv_heads = 16  (GQA preserved ✓)
grid = (query_len, local_num_kv_heads, batch)
```

Code paths verified:
- `attn.py:1338-1339`: `has_split_cache` → `tp_cache_lookup[cache]` before sparse attention dispatch
- `attn.py:375`: `self.tp_cache_lookup = {}` initialized
- `attn.py:1933-1937`: `tp_import` sets `has_split_cache = True`, populates `tp_cache_lookup`
- `minimax_m3_sparse_attn.py:1136-1138`: Kernel uses `num_q_heads`, `num_kv_heads`, `group_size` from input shapes

### All-reduce on o_proj

After attention produces `o`:
```
o → o_proj (split, only processes local heads) → partial hidden output
all_reduce combines partial outputs across GPUs
```

Code paths verified:
- `attn.py:503-504`: `tp_reduce` check for zero-KV-head case
- `attn.py:515-516`: `tp_reduce` → `all_reduce(x)` for normal case
- `attn.py:1941`: `tp_import` sets `module.tp_reduce = True`

### Decode path

Hybrid decode uses dense attention (not sparse), which already works with TP:
- `should_run_minimax_m3_sparse_attention_triton(params, seqlen=1, ...)` returns False for hybrid
- Falls through to `attn_dispatch()` → standard flash attention

## Implementation Plan

### Phase 1: Verify minimodel TP — no code changes expected

1. **Load minimodel with TP on 2 GPUs** (simplest case)
   ```bash
   CUDA_VISIBLE_DEVICES=4,0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /home/remichu/miniconda3/envs/exl_minimax/bin/python \
     util/compare_minimax_m3_exl3_hf_reference.py \
     --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
     --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
     --seq-lens 1025 \
     --modes hybrid \
     --tp --tp-devices 4,0
   ```

   But wait — the compare script may not support `--tp` flag. Check the model loading API.

2. **If the compare script doesn't support TP**, write a minimal TP test:
   ```python
   from exllamav3 import Model, Config
   config = Config.from_directory(model_dir)
   model = Model.from_config(config)
   # Load with TP
   model.load_tp(
       active_devices=[4, 0],
       ...,
       tp_options={"moe_tensor_split": False}  # expert parallel
   )
   # Run one forward pass with hybrid mode
   ```

3. **Verify correctness**: Generated SHA must match HF fixture

### Phase 2: Test at longer contexts

Once correctness verified at 1024:
- Test at 1025, 2048, 2049, 4096, 4097, 8192, 8193
- All with both `hybrid` and `hybrid_kv_outer` modes

### Phase 3: Profile TP speed vs single-GPU

Compare warmed prefill/decode throughput:
- Single GPU (RTX PRO 6000) vs 2-GPU TP
- Measure: prefill tok/s, decode tok/s, per-layer timing

### Phase 4: Full model TP

Scale to full 80-layer model:
- 6 GPUs with uneven VRAM
- `--use-per-device 80,80,80,80,80,80` or similar
- Test at moderate context (1024-4096) first

## Model Loading API

The TP loading entry point is `Model.load_tp()` or the generator `Model.load_tp_gen()`:

```python
model.load_tp_gen(
    active_devices=[4, 0, 2, 1],       # CUDA device indices (output device last)
    max_chunk_size=4096,                # max prefill tokens for VRAM estimation
    max_output_size=1,                  # max decode tokens
    use_per_device=None,                # ignore autosplit, use fixed VRAM %
    reserve_per_device=None,            # or reserve fixed bytes per GPU
    tp_output_device=4,                 # GPU for routing/logits (usually largest)
    tp_backend="nccl",                  # or "native"
    tp_options={
        "moe_tensor_split": False,      # False = expert parallel, True = tensor parallel
    },
    progressbar=True,
    callback_sync=None,
)
```

The compare script at `util/compare_minimax_m3_exl3_hf_reference.py` may need modification to accept TP args.

## Current Run Environment

```
conda env: /home/remichu/miniconda3/envs/exl_minimax
Python:    python3 (exl_minimax)
GPU:       NVIDIA RTX PRO 6000 Blackwell Workstation Edition (CUDA 4)
Env vars:  CUDA_DEVICE_ORDER=PCI_BUS_ID
           PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Potential Issues to Watch

### 1. Index Q/K norms shape
- Both norms have weight `(128,)` (per-head, not concatenated) — verified from checkpoint
- Full import is correct since all GPUs have same last-dim 128

### 2. `_mm3_idx_q_raw` / `_mm3_idx_k_raw` pre-computation
- `project_qkv` (L598-606) pre-computes index Q/K when indexer will run
- In TP, `index_q_proj` is split → pre-computed `_mm3_idx_q_raw` will have local output
- This is correct: `project_minimax_m3_index_qk` checks for these first (L841-845)
- But need to verify the shape/view logic with split heads

### 3. `hybrid_kv_outer` variants
- `fused_state` path: allocates persistent state per device. Should work as-is since local.
- `fused` path: direct-topk fused kernel, similar analysis.

### 4. Cache page management
- `tp_cache_lookup` provides per-device cache slices
- `_update_paged_kv_cache` writes local K/V to local cache
- Page addresses (block_table) are global → same across all GPUs ✓

### 5. The fused decode path
- `fused_qkv_decode_flash_attn` (L1295-1302) only runs when sparse is OFF
- In hybrid decode: sparse is OFF → fused decode runs → needs TP verification
- Fused decode was implemented as Option B (see `HANDOVER_fused_decode_qkv_attention.md`)

## Reference: Qwen3 MoE Implementation

Qwen3 MoE is the closest reference architecture:

```python
# architecture/qwen3_moe.py — per-layer construction
TransformerBlock(
    attn=Attention(
        num_q_heads=config.num_q_heads,
        num_kv_heads=config.num_kv_heads,    # typically 4
        select_hq_bits=2,                     # same as MiniMax-M3
        ...
    ),
    mlp=BlockSparseMLP(
        num_experts=self.config.num_experts,   # typically 128
        num_experts_per_tok=self.config.num_experts_per_tok,
        key_gate_up_split="experts.gate_up_proj",  # merged gate+up for TP
        key_down_split="experts.down_proj",         # merged down for TP
        ...
    ),
)
```

Key differences from MiniMax-M3:
- No sparse indexer (dense attention only)
- No q_norm/k_norm on attention (no QK norm)
- Uses merged gate+up projection for efficiency
- `supports_tp` is implicit (default True for TransformerBlock-based models)

## Experiment Tracking

After each TP test, update `experiment_result.md` with:
- Command + env vars
- Model path + modes tested
- GPU devices + VRAM allocation
- Seq lengths + cache sizes
- Prefill/decode tok/s
- Correctness result (generated SHA vs HF fixture)
- Conclusion + next action
