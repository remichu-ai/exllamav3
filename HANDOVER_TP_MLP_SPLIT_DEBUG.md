# Handover — MiniMax-M3 TP GatedMLP Split Bug (was misidentified as MoE expert-parallel)

Date: 2026-06-21

## One-sentence summary

The `--tp-dev-limits attn=4,moe=6,mlp=4,linear=4` correctness bug is **NOT in expert-parallel MoE** — it's in **GatedMLP tensor-parallel channel splitting** when the `mlp` limit constrains dense layers to a proper subset of GPUs (3-5 out of 6). The MoE modules show `num_local=128/128` (all experts local, no expert split at all).

## What was actually found

### The bug trigger

| `tp_dev_limits` | Result | Note |
|---|---|---|
| none (default) | ✅ MATCH | All modules on all GPUs |
| `mlp=1` | ✅ MATCH | Dense MLP on 1 GPU |
| `mlp=2` | ✅ MATCH | Dense MLP on 2 GPUs |
| `mlp=3` (NCCL) | ❌ MISMATCH | Split across 3 GPUs |
| `mlp=4` (NCCL) | ❌ MISMATCH | Split across 4 GPUs (bench default) |
| `mlp=5` (NCCL) | ❌ MISMATCH | Split across 5 GPUs |
| `mlp=6` | ✅ MATCH | All 6 GPUs (same as no limit) |
| `mlp=3` (native) | ✅ MATCH | Native backend fixes mlp=3! |
| `mlp=4` (native) | ❌ MISMATCH | But native still fails at mlp=4 |
| `attn=4`, `moe=6`, etc. alone | ✅ MATCH | Only `mlp` limit triggers it |

### Model config details

- `dense_intermediate_size`: 12288 → `channels_to_split = 12288/128 = 96`
- `num_local_experts`: 128 (MoE layers)
- `moe_layer_freq`: `[0, 0, 0, 1, 1, ..., 1]` → first 3 layers are dense (GatedMLP)
- Layers 0-2: dense GatedMLP (limit_key="mlp")
- Layers 3-59: MoE BlockSparseMLP (limit_key="moe")

### MoE module state (verified on main process)

All MoE modules show the same attributes regardless of `tp_dev_limits`:
- `num_local=128/128` (all experts local — no expert split)
- `routing=[None,None)` (no routing range — treated as all-local)
- `tp_reduce=False` (no all-reduce at end of MoE block)
- `bc=None` (bound class not loaded — proxy module on main process)

### GatedMLP TP path (the actual problem area)

```python
# mlp.py, GatedMLP.tp_import(), line 785-796
if num_slices == 1:
    assert unit == "channels"
    gu_split = (True, first, last)      # gate+up fused weight: channel split
    d_split = (False, first, last)       # down projection: channel split
    exported["kwargs"]["intermediate_size"] = last - first
    module = GatedMLP(..., gates=[_import_i_split("gates", 0, gu_split)], ...)
module.tp_reduce = True  # enables all-reduce
```

When `mlp=4`, `top_k_mask_(rem_mem_s, 4)` keeps the 4 GPUs with most remaining memory. The GatedMLP's 96 channel-groups are distributed across those 4 GPUs. The other 2 GPUs get `num_slices=0` GatedMLP modules (zero output, `contribute=False` in all-reduce).

### GatedMLP forward path (relevant bsz=1 path)

```python
# mlp.py, GatedMLP.forward(), line 662
elif self.bc is not None and bsz == 1 and q_len == 1:
    d = torch.empty_like(x, dtype = out_dtype or self.out_dtype)
    x = x.view(1, bsz * q_len, dim)
    self.bc.run_bsz1(x, d.view(x.shape))   # <-- bsz1 fused path
```

The `BC_GatedMLP` bound class is used for bsz=1 decode. This bound class is created from the SPLIT Linear modules (partial intermediate_size). The question is whether `BC_GatedMLP` handles the split correctly.

## Files modified/created

- `debug_tp_expert_parallel_forward.py` — Debug script for TP forward testing with `--tp-dev-limits`, `--list-moe`, `--moe-tensor-split`, `--no-tp`

## Recommended next steps

### 1. Compare hidden states at each layer to confirm first divergence point

Run layer-split baseline vs TP with `mlp=4`, capture hidden states after each TransformerBlock. The first divergence should be at layer 0 (first GatedMLP layer). Scripts to reference:
- `util/tp_layer_debug.py` (designed for mini model, needs adaptation for full model TP)
- `util/compare_minimax_m3_layer_outputs.py` (HF vs EXL3 comparison pattern)

### 2. Test whether the BC_GatedMLP bsz=1 path is the issue

The GatedMLP.forward() uses `self.bc.run_bsz1()` for bsz=1 decode. Try:
- Force the non-fused path (bsz * q_len > 32 threshold) for dense layers
- Or temporarily set `self.bc = None` on GatedMLP modules after TP load to force the generic path

### 3. Compare mlp=3 native (works) vs mlp=3 NCCL (fails)

The native backend fixes `mlp=3` but not `mlp=4`. This suggests an all-reduce issue with the NCCL backend when certain GPUs don't participate. The difference between NCCL and native `all_reduce(contribute=False)` should be investigated.

### 4. Test with the bench script without any mlp limit

Run the bench with `--tp-dev-limits attn=4,moe=6,linear=4` (no `mlp` limit):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --tp-dev-limits "attn=4,moe=6,linear=4" \
  --save-tokens runs/diagnostic_no_mlp_limit
```

### 5. Verify GatedMLP all-reduce contribution flags

In GatedMLP.forward():
- When `num_slices == 0`: `params["backend"].all_reduce(d, False)` — contribute=False
- When `num_slices > 0`: `params["backend"].all_reduce(d)` — contribute=True (default)

Verify that the NCCL backend correctly handles mixed contribute/non-contribute participants.

## Reference: known correct token sequence

```
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

## Quick reproduction command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4"
```

Expected: ❌ MISMATCH (tokens start with 2985 instead of 758)
