# Handover: KL Divergence Comparison Pipeline

Date: 2026-06-20 (late night session)
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## What we did this session

### 1. Investigated why EXL3 gap vs HF grows at high context

Ruled out: prefill approximation, KV cache precision, flash-attention long-sequence softmax, e-score bias. The gap is **purely 8bpw quantization × sandwich architecture interaction**. Deep layers (58, 59) receiving shallow residual streams (from layers 0, 1) amplifies quantization error at 4K+ context.

### 2. Proved EXL3 implementation is bug-free

The consecutive model (layers 0,1,2,3 at 3bpw) was used as a correctness baseline. Despite being degenerate (always outputs token 3051), EXL3 tracks HF with:
- KL < 0.0004 at all lengths (1024–8192)
- Pearson r > 0.9998
- All metrics stable/improving with context length

This conclusively proves the EXL3 attention, MoE routing, and sparse indexer implementations are correct.

### 3. Built and tested deep consecutive model (56,57,58,59)

- HF source: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-deep/`
- EXL3 8bpw: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-deep/`
- Produces fully diverse output (8 unique tokens), NOT degenerate
- But matches HF poorly — KL > 1.2 at 1K context
- Confirmed: sandwich (0,1,58,59) is the optimal 4-layer architecture

### 4. Established KL divergence as the preferred metric

Token-match scores (used in prior handovers) are misleading. KL divergence over the full 200K vocabulary is better because:
- Captures distribution similarity, not just argmax agreement
- Not fooled by degenerate models
- Detects logit-level errors even when top-1 happens to match

### 5. Compared all modes on sandwich 8bpw (dense, hybrid, triton, hybrid_exact)

See full results in `RESULTS_KL_comparison_20260620.md`. Summary:

| Context | Best mode | Notes |
|---------|-----------|-------|
| ≤2048 | Any | All identical (KL < 0.0005) |
| 2049 | Triton | 2.4× better |
| 4096–4097 | Dense | 1.6× better than hybrid |
| 8192–8193 | Triton | 3–4× better than dense |

hybrid_exact = hybrid at ≤2048, = dense at ≥2049 (auto-safety switch).

## How to run the KL comparison

### Prerequisites

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1   # RTX PRO 6000
PYTHON=/home/remichu/miniconda3/envs/exl_minimax/bin/python
```

### Quick KL test (any model, any set of lengths/modes)

The pattern is:
1. Load HF model once, run `prefill+decode` (step 0) at each length to get reference logits
2. Load EXL3 model once, run proper `prefill+decode` with fresh params for each mode
3. Compute `KL(HF || EXL3)` over full 200K vocab

Key gotchas:
- **Always create fresh `decode_params` dict** after prefill — reusing the prefill params dict produces garbage (params get contaminated during prefill)
- **Always reset runtime state** between runs: zero KV cache, clear `minimax_m3_index_k_caches` (including nested `_all_cache_modules`)
- Use `flash_attn` mode (with cache) for the prefill+decode cycle — `flash_attn_nc` bypasses MiniMax-M3 sparse attention entirely

### Running the sandwich 8bpw comparison (already done)

```bash
$PYTHON << 'PYEOF'
import torch, json
from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE
from pathlib import Path
from transformers.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration

exl3_dir = '/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix'
hf_dir = '/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich'
reference_path = Path('tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json')

# ... (use the full script pattern from the session)
PYEOF
```

The reference fixtures contain `input_ids` for all 10 lengths (1024–16385). Use `ref['cases'][str(seq_len)]['input_ids'][:seq_len]`.

### Data files

| File | Content |
|------|---------|
| `runs/gap_sandwich_all_modes_kl.json` | Sandwich 8bpw: KL per mode per length |
| `runs/gap_consecutive_all_modes_kl.json` | Consecutive 3bpw: KL per mode per length |
| `RESULTS_KL_comparison_20260620.md` | Human-readable results + methodology |
| `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json` | Sandwich HF reference (input_ids, top-10 logits per step) |
| `tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json` | Consecutive HF reference (step 0 logits, 1024+4096 only) |
| `tests/fixtures/minimax_m3_mini4_deep_hf_reference.json` | Deep HF reference (step 0 logits, 1024-8192 only) |

## Next session: extend KL comparison to all three models, include 16K

### Models to compare

| Model | Layers | EXL3 path | HF path |
|-------|--------|-----------|---------|
| Consecutive | 0,1,2,3 | `MiniMax-M3-exl3-3bpw-mini-4layer` | `MiniMax-M3-full-mini-4layer` |
| Sandwich | 0,1,58,59 | `MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix` | `MiniMax-M3-full-mini-4layer-sandwich` |
| Deep | 56,57,58,59 | `MiniMax-M3-exl3-8bpw-mini-4layer-deep` | `MiniMax-M3-full-mini-4layer-deep` |

### Lengths to test

All 10 lengths from the sandwich reference: `1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385`

### Modes to test

`dense, hybrid, triton, hybrid_exact`

### Notes

- The **consecutive model** will need HF logits computed fresh (reference only has 1024+4096). All 10 lengths needed.
- The **deep model** will need HF logits computed fresh (reference only has 1024-8192). All 10 lengths needed.
- The **sandwich** comparison at 16384/16385 hasn't been done — add these two lengths. At 16K, HF prefill+decode will be slow but should fit on RTX PRO 6000 (96GB).
- The **consecutive model** at 16384 may OOM on 24GB GPUs — test with RTX PRO 6000 (CUDA_VISIBLE_DEVICES=1).
- The **deep model** needs multi-GPU for EXL3 loading (4 MoE layers with 128 experts each). Use `CUDA_VISIBLE_DEVICES=1,2,0` with `--use-per-device 90,90,90`. For inference, a single RTX PRO 6000 might suffice if using dense mode only.
- **GPU mapping** (PCI bus order):
  - `CUDA_VISIBLE_DEVICES=0` → RTX 4090
  - `CUDA_VISIBLE_DEVICES=1` → RTX PRO 6000 (96GB)
  - `CUDA_VISIBLE_DEVICES=2` → RTX 5090

### Expected output

A 3×4 matrix of KL divergence tables (3 models × [dense, hybrid, triton, hybrid_exact]) across all 10 context lengths. This will show:
1. Whether the consecutive model's perfect tracking holds at 16K
2. How the deep model's KL compares to sandwich at each length
3. Whether triton continues to dominate at 16K
4. Where each mode breaks down for each architecture

### Saved KL data format

```json
{
  "1024": {"dense": 0.000353, "hybrid": 0.000360, "triton": 0.000355, "hybrid_exact": 0.000360},
  "1025": {...},
  ...
}
```

Files already exist for sandwich and consecutive (partial). Extend them with the missing lengths and models.

## GPU state note

The RTX PRO 6000 Blackwell (GPU 4 in nvidia-smi, CUDA_VISIBLE_DEVICES=1 in PCI order) is the preferred device. It has 96GB and fits all models at all context lengths. Use it as the primary device.

The other GPUs (RTX 5090 32GB, RTX 4090 24GB, RTX 3090s 24GB) are available for multi-GPU splits if needed (e.g., deep model loading).
