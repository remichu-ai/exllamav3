# MiniMax-M3 TP Handover — Session 2026-06-21

## What Was Done

Added `--tp` support to `util/compare_minimax_m3_exl3_hf_reference.py`. New flags:

```
--tp                          Enable tensor-parallel mode
--tp-devices 0,4              Comma-separated CUDA device indices (PCI_BUS_ID order)
--tp-output-device 4          Which device gathers output logits (default: first in tp-devices)
--tp-backend native|nccl      Communication backend (default: native)
--tp-moe-tensor-split         Use tensor split rather than expert parallel for MoE
```

When `--tp` is used without `--use-per-device`, the script auto-selects TP devices via `reserve_per_device` (marking only `--tp-devices` as active). When `--use-per-device` IS specified, it passes through to `model.load(tensor_p=True, use_per_device=...)` for forced VRAM-limited splits.

## Test Results Summary

### Environment
- Conda env: `/home/remichu/miniconda3/envs/exl_minimax`
- Required env: `CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich` (4-layer sandwich)
- Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`

### GPU identities (PCI_BUS_ID ordering)
```
0: NVIDIA GeForce RTX 5090 (32GB)
1: NVIDIA GeForce RTX 3090 (24GB)
2: NVIDIA GeForce RTX 4090 (24GB)
3: NVIDIA GeForce RTX 3090 (24GB)
4: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (98GB)
5: NVIDIA GeForce RTX 3090 (24GB)
```

**IMPORTANT**: CUDA_DEVICE_ORDER=PCI_BUS_ID MUST be set. Without it, ordering differs completely (0=4090, 1=6000, 2=5090, ...). The AGENTS.md preference is the RTX PRO 6000 (device 4 in PCI order).

### Results (all at seq_len=1025, dense mode, 4 decode tokens)

| Setup | SHA256 | Tokens correct | Notes |
|---|---|---|---|
| **Non-TP single-GPU** (RTX 4090 autosplit) | `52e82c07...` | 1/4 | Known baseline mismatch vs HF sandwich fixture (see experiment_result.md line 872) |
| **1-GPU TP** (device 4 only) | `52e82c07...` | 1/4 | **MATCHES non-TP** — proves TP framework + single-device path correct |
| **2-GPU TP auto-split** (devices 0,4, no force) | `6ba6e4eb...` | 0/4 | The allocator put EVERYTHING on GPU 4 (6.69GB fits 98GB). GPU 0 got zero heads/channels. Effectively 1-GPU TP + an all-reduce with zeros. **INCORRECT** — all-reduce with empty GPU changes output. |
| **2-GPU TP forced split** (`--use-per-device 5,-1,-1,-1,5,-1`) | `f47d682f...` | 0/4 | True head split: 2 KV heads per GPU, 6144 MLP channels each. **INCORRECT** — fundamentally different output. |
| **2-GPU TP forced split + NCCL** | `38214a68...` | 0/4 | NCCL backend also fails. Not backend-specific. |

### What Works
- 1-GPU TP produces **identical** output to non-TP loading
- The TP `load_gen` path, module export/import, weight splitting all load correctly
- The TP forward dispatches to workers and neither crashes nor hangs
- The `load()` API in the compare script properly routes `tensor_p=True` with all TP kwargs

### What Fails
- **2-GPU TP with true head splitting produces wrong results**
- Both `native` and `nccl` backends fail
- Both `dense` and `hybrid` attention modes fail
- The issue is deterministic (same SHA on re-run)

## Forced Split TP Plan (the real test)

With `--use-per-device 5,-1,-1,-1,5,-1` (5GB per GPU):
```
                                      Units     CUDA:0  CUDA:4
model.layers.0.self_attn              heads     2       2
model.layers.0.mlp                    channels  6144    6144
model.layers.1.self_attn              heads     2       2
model.layers.1.mlp                    channels  6144    6144
model.layers.2.self_attn              heads     2       2
model.layers.2.block_sparse_moe       experts   64      64
model.layers.2.block_sparse_moe.shared_channels 1536    1536
model.layers.3.self_attn              heads     2       2
model.layers.3.block_sparse_moe       experts   64      64
model.layers.3.block_sparse_moe.shared_channels 1536    1536
lm_head                                channels  100096  99968
```

## Key Investigation Path for Diagnosis

### 1. The MiniMax-M3 vs Qwen3 Difference
Qwen3 MoE has the same 4-KV-head architecture and is the reference for TP. But Qwen3 has **no q_norm/k_norm**. MiniMax-M3's norms are 1D `(128,)` per-head-dim weights (NOT per-head), applied pre-RoPE as a weighted norm, with post-RoPE as an unweighted RMS normalization. The CUDA kernel in `exllamav3/exllamav3_ext/rope.cu` handles this:
```cpp
load_head();
if (q_norm) apply_norm();       // weighted norm (pre-RoPE)
apply_rope();                   // rotation
if (post_rope_norm) apply_norm_uw(); // unweighted RMS norm (post-RoPE)
store_head();
```

The norm weights are 1D, so `tp_import_split` in `rmsnorm.py` does NOT split them (only splits 2D weights). Both GPUs get the identical `(128,)` norm tensor — this is correct.

### 2. The All-Reduce Discrepancy
When the allocator puts everything on one GPU (auto-split), GPU 0 (empty) calls `all_reduce(x, False)` with `contribution=False`, while GPU 4 (has heads) calls `all_reduce(x)` with default `contribution=True`. The NCCL backend ignores `contribution`, but the native backend passes it to `pg_all_reduce_cpu`. **This empty-GPU path produced wrong results** (SHA `6ba6e4eb...` vs expected `52e82c07...`), suggesting a possible issue with the all-reduce communication when one device has zero contribution.

But even the forced-truly-split case (both GPUs have real heads, both use `contribution=True`) produces wrong results.

### 3. Where to Look Next
- Compare layer-by-layer outputs between 1-GPU TP and 2-GPU TP
- Check if `tp_reduce` on `o_proj` actually accumulates correctly across GPUs
- Verify the attention module's `load_local` in TP sets up `tp_cache_lookup` correctly for all layers
- Check if the shared memory producer/consumer correctly transfers `block_table`, positions, and cache metadata
- Test with a single forward pass (no decode loop, just prefill logits) to isolate prefill from KV cache continuation issues
- Consider adding a simple end-to-end numerical test: allocate two small tensors on two GPUs, all-reduce, verify

### 4. Code Locations
- Attention TP: `exllamav3/modules/attn.py` lines 1726-1949 (make_tp_allocation, tp_export, tp_import)
- RoPE + norms: `exllamav3/util/rope.py` (apply method), `exllamav3/exllamav3_ext/rope.cu` (CUDA kernel)
- Backend: `exllamav3/model/model_tp_backend.py` (NCCL and Native all_reduce)
- Worker forward: `exllamav3/model/model_tp_fn.py` (mp_model_forward)
- TP dispatch: `exllamav3/model/model_tp.py` (Model_TPMixin, forward_tp, prefill_tp)
- Architecture: `exllamav3/architecture/minimax_m3.py` (attention construction with q_norm/k_norm)

## Device Ordering Quick Reference
```bash
# Print device names (PCI order):
CUDA_DEVICE_ORDER=PCI_BUS_ID python -c "import torch; [print(f'{i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"

# RTX PRO 6000 ONLY:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 ...

# RTX PRO 6000 + RTX 5090 (no CUDA_VISIBLE_DEVICES — use --tp-devices directly):
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python util/compare_minimax_m3_exl3_hf_reference.py \
    --tp --tp-devices 0,4 --tp-output-device 4 \
    --use-per-device 5,-1,-1,-1,5,-1 \
    --seq-lens 1025 --modes dense
```

## Files Changed
- `util/compare_minimax_m3_exl3_hf_reference.py`: Added `--tp`, `--tp-devices`, `--tp-output-device`, `--tp-backend`, `--tp-moe-tensor-split` flags. TP path in `main()` uses `model.load(tensor_p=True, ...)` with either auto reserve_per_device or explicit use_per_device.

## Commit Needed
All changes to the compare script need to be committed.

## experiment_result.md Entry Needed
After diagnosing and fixing the 2-GPU TP issue, log results following the required format (date, command, GPU settings, prefill/decode timing, correctness, conclusion).
