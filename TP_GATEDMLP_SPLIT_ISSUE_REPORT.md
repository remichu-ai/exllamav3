# TP GatedMLP Split Issue Report

Date: 2026-06-21

## Summary

A tensor-parallel correctness/reproducibility issue was observed when dense `GatedMLP` layers are split across a proper subset of TP GPUs via `tp_dev_limits`, especially `mlp=3`, `mlp=4`, or `mlp=5` on the 6-GPU MiniMax-M3 full EXL3 setup.

The issue was originally suspected to be MiniMax-M3 MoE expert-parallel related, but current evidence points away from MoE and toward the generic ExLlamaV3 dense `GatedMLP` TP split path.

This means the issue is probably **not MiniMax-specific**. It may affect any EXL3 model using dense GatedMLP/SwiGLU-style MLP layers under tensor parallelism when dense MLP intermediate channels are split unevenly or across only some participating GPUs.

## Practical impact

Observed impact is a greedy-token mismatch, not degenerate generation.

The top candidates remain the same but reorder because their logits are very close. For the current reproduction prompt, the expected first token has a very small margin over the alternatives, so small TP numerical drift is enough to flip greedy output.

Current safe workaround when exact greedy reproducibility matters:

- use no `mlp` limit, so dense MLP layers use all TP GPUs
- or use `mlp=1`
- or use `mlp=2`
- avoid `mlp=3`, `mlp=4`, and `mlp=5` until this is understood better

For production generation where exact token identity is less important, this may or may not matter depending on prompt/logit margins.

## Environment used for reproduction

Repository:

```text
/mnt/nvme2n1/gallama2/minimaxm3/exllamav3
```

Python:

```text
/home/remichu/miniconda3/envs/exl_minimax/bin/python
```

Model:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Required environment:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Visible devices during the runs:

```text
cuda:0 NVIDIA RTX PRO 6000 Blackwell Workstation Edition
cuda:1 NVIDIA GeForce RTX 5090
cuda:2 NVIDIA GeForce RTX 4090
cuda:3 NVIDIA GeForce RTX 3090
cuda:4 NVIDIA GeForce RTX 3090
cuda:5 NVIDIA GeForce RTX 3090
```

Script:

```text
debug_tp_expert_parallel_forward.py
```

The script uses a fixed prompt and compares generated tokens against the known correct layer-split sequence:

```python
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

Default run settings in the script include:

- `use_per_device=88,28,21,21,21,21`
- `cache_size=4096`
- rendered prompt length: `2050` tokens
- cached prefill: `2049` tokens
- `prefill_chunk_size=2048`
- dense attention path for this diagnostic
- greedy decode

## Quick reproduction

### Expected failure: `mlp=4`

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4"
```

Observed result:

```text
Tokens: [2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]
MISMATCH from token 0
```

Expected first token is `758`, but the run produces `2985`.

### Expected success: default split, no `mlp` limit

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py
```

Expected result:

```text
Tokens start with [758, ...]
MATCH
```

### No-cache reproduction

This rules out KV-cache decode as the only cause.

Default no-cache sanity check:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward
```

Observed:

```text
Tokens: [758]
MATCH
```

`mlp=4` no-cache failure:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward
```

Observed:

```text
Tokens: [194648]
MISMATCH
```

This shows the mismatch is already present in a full-context no-cache forward pass.

## Debug flags added to the reproduction script

The reproduction script now supports several useful flags:

```text
--tp-backend nccl|native
--disable-gated-mlp-bc
--no-cache-forward
--print-dense-mlp-splits
--trace-module-norms
--print-topk N
```

Purpose:

- `--tp-backend native`: compare NCCL vs native shared-memory backend
- `--disable-gated-mlp-bc`: skip the bsz=1 `BC_GatedMLP.run_bsz1()` path
- `--no-cache-forward`: run full-context `flash_attn_nc` and report one next-token argmax
- `--print-dense-mlp-splits`: print TP plan ranges for the first dense GatedMLP layers
- `--trace-module-norms`: print output stats after each module on the TP output device
- `--print-topk N`: print top-k logits for the checked next token

## What was ruled out

### 1. Not MoE expert parallelism

MiniMax-M3 has dense GatedMLP layers first, followed by MoE layers.

Config details:

```text
dense_intermediate_size = 12288
channels_to_split = 12288 / 128 = 96
num_local_experts = 128
moe_layer_freq = [0, 0, 0, 1, 1, ..., 1]
```

Layer layout:

```text
layers 0-2: dense GatedMLP, limit_key="mlp"
layers 3-59: MoE BlockSparseMLP, limit_key="moe"
```

Observed MoE state on main process:

```text
num_local=128/128
routing=[None,None)
tp_reduce=False
bc=None
```

So all experts are local; no expert-parallel split was happening in the failing case.

### 2. Not only NCCL backend

`mlp=4` no-cache failed with both NCCL and native backend.

Native command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --tp-backend native
```

Observed cached decode tokens were the same bad sequence as NCCL:

```text
[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]
```

No-cache `mlp=3` was also checked with both NCCL and native; both produced `[2985]` instead of `[758]`.

### 3. Not caused by `BC_GatedMLP.run_bsz1()`

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --disable-gated-mlp-bc
```

Observed:

```text
[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]
```

Same mismatch as without the flag.

### 4. Not caused by the no-cache diagnostic itself

Default no-cache full-context forward matches:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward
```

Observed:

```text
Tokens: [758]
MATCH
```

So `--no-cache-forward` is valid and the no-cache mismatch is specific to partial dense MLP splitting.

## Trigger matrix observed so far

From the handover plus follow-up checks:

| `tp_dev_limits` / mode | Result | Notes |
|---|---:|---|
| no limit/default | match | all modules use default/all available split |
| `mlp=1` | match | dense MLP on 1 GPU |
| `mlp=2` | match | dense MLP on 2 GPUs |
| `mlp=3` cached NCCL | mismatch | from handover |
| `mlp=3` cached native | previously reported match | needs re-check; no-cache native now mismatches |
| `mlp=3` no-cache NCCL | mismatch | produced `[2985]` |
| `mlp=3` no-cache native | mismatch | produced `[2985]` |
| `mlp=4` cached NCCL | mismatch | produced `[2985, 5316, ...]` |
| `mlp=4` cached native | mismatch | same bad cached sequence |
| `mlp=4` no-cache NCCL | mismatch | produced `[194648]` |
| `mlp=5` cached NCCL | mismatch | from handover |
| `mlp=6` | match | equivalent to all 6 GPUs/no limit |
| `attn=4` or `moe=6` alone | match | only dense `mlp` limit triggers issue |

## Relevant code path

Dense GatedMLP TP allocation:

```python
# exllamav3/modules/mlp.py
TPAllocation(
    key = self.key,
    channel_width = 1 if slice else 128,
    channel_unit = "slices" if slice else "channels",
    channels_to_split = self.num_slices if slice else self.intermediate_size // 128,
    limit_key = "mlp"
)
```

Dense GatedMLP TP import path:

```python
# exllamav3/modules/mlp.py, GatedMLP.tp_import()
if num_slices == 1:
    assert unit == "channels"
    gu_split = (True, first, last)
    d_split = (False, first, last)
    exported["kwargs"]["intermediate_size"] = last - first
    module = GatedMLP(
        ...,
        gates = [_import_i_split("gates", 0, gu_split)],
        ups = [_import_i_split("ups", 0, gu_split)],
        downs = [_import_i_split("downs", 0, d_split)],
    )
```

GatedMLP forward all-reduce behavior:

```python
if self.num_slices == 0:
    d = torch.zeros_like(x, dtype = self.out_dtype)
    if self.tp_reduce:
        params["backend"].all_reduce(d, False)
else:
    ...
    if self.tp_reduce:
        params["backend"].all_reduce(d)
```

## Observed dense MLP TP splits for `mlp=4`

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward --print-dense-mlp-splits
```

Active device order:

```text
[1, 2, 3, 4, 5, 0]
```

Layer 0 and 1 dense MLP split:

```text
cuda:0 = 0:6784      6784 channels
cuda:1 = 6784:8960   2176 channels
cuda:2 = 8960:8960   0 channels
cuda:3 = 8960:10624  1664 channels
cuda:4 = 10624:12288 1664 channels
cuda:5 = 12288:12288 0 channels
```

Layer 2 dense MLP split:

```text
cuda:0 = 0:6784      6784 channels
cuda:1 = 6784:8960   2176 channels
cuda:2 = 8960:8960   0 channels
cuda:3 = 8960:10624  1664 channels
cuda:4 = 10624:10624 0 channels
cuda:5 = 10624:12288 1664 channels
```

All nonzero boundaries are multiples of 128, so this is not an obvious alignment failure.

The split is heavily uneven, and the fourth participating GPU changes by layer.

## Layer trace findings

Commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward --trace-module-norms

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward --trace-module-norms
```

The embedding output is identical. First observable divergence occurs after module/layer 0 (`idx=1`).

Default after layer 0:

```text
mean=0.0261104
std=1.93994
absmax=161.708
sample=[-1.10718, 0.034088, 0.042847, 0.421814]
```

`mlp=4` after layer 0:

```text
mean=0.0261102
std=1.93993
absmax=161.677
sample=[-1.10815, 0.033844, 0.042847, 0.422791]
```

This confirms the first divergence is in the first dense GatedMLP/TransformerBlock, but the difference is small. It looks more like floating-point partition/reduction drift than a catastrophic wrong-slice bug.

## Top-k / margin findings

Commands:

```bash
# no-cache default
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward --print-topk 10

# no-cache mlp=4
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward --print-topk 10

# cached default, first decode token
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --print-topk 10 --decode-tokens 1

# cached mlp=4, first decode token
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --print-topk 10 --decode-tokens 1
```

No-cache default:

```text
[(758, 32.875), (2985, 32.6875), (194648, 32.34375)]
```

No-cache `mlp=4`:

```text
[(194648, 32.6875), (758, 32.625), (2985, 32.625)]
```

Cached default:

```text
[(758, 32.78125), (2985, 32.78125), (194648, 32.6875)]
```

Cached `mlp=4`:

```text
[(2985, 32.5625), (758, 32.3125), (194648, 32.15625)]
```

The important observation: the same top candidates remain near the top. The issue flips ordering among close candidates.

## Current interpretation

The current best interpretation is:

1. The bug/behavior is in generic dense GatedMLP TP splitting, not MiniMax-M3 MoE.
2. It is visible when dense MLP intermediate channels are split over a proper subset of TP devices.
3. The output changes are small at the layer level.
4. The reproduction prompt has very low top-logit margin, so small numerical differences flip greedy output.
5. This may be expected non-bit-exactness from changing partition/reduction order, or it may still hide a subtle split/reduction bug. More targeted checks are needed.

## Why this may affect other models

This path is generic ExLlamaV3 code, not MiniMax-specific code.

Likely affected model classes include any EXL3 model with dense GatedMLP/SwiGLU MLP layers, for example:

- Llama-like dense MLP models
- Qwen-like dense MLP models
- Mistral-like dense MLP models
- MiniMax-M3 dense first layers

Conditions that increase risk:

- tensor parallel enabled
- dense MLP split across only some GPUs
- uneven intermediate channel split
- close top logits
- exact greedy reproducibility expected

Conditions that reduce observed impact:

- high-margin logits
- no dense MLP limit / all devices participating
- `mlp=1` or `mlp=2`
- sampling where small logit reorderings are acceptable

## Recommended next steps when revisiting

1. Build a smaller deterministic reproduction on a dense-only model or minimodel.
   - Goal: avoid MiniMax-specific complexity and prove whether generic GatedMLP split drift occurs.

2. Compare full hidden-state tensors quantitatively.
   - Print max absolute delta, mean absolute delta, RMS delta after each layer.
   - Current trace only prints summaries and samples.

3. Test multiple prompts with larger top-1 margins.
   - If only low-margin prompts flip, this is likely numerical reproducibility.
   - If high-margin prompts flip or logits diverge substantially, suspect real split/import bug.

4. Reconstruct and compare a single dense GatedMLP layer.
   - Compare unsplit output vs split-and-summed output for the same input.
   - Test the exact `mlp=4` split: `0:6784`, `6784:8960`, `8960:10624`, `10624:12288`.

5. Check reduction precision/order.
   - NCCL path converts float32 reductions to bfloat16 temporarily in `TPBackendNCCL.all_reduce()`.
   - GatedMLP outputs are generally half/bfloat/quant path outputs, but verify dtype at all-reduce.
   - Test whether accumulating partial dense MLP outputs in float32 changes top-k order.

6. Re-check `mlp=3 native` cached generation.
   - Handover said native `mlp=3` cached matched, but current no-cache native `mlp=3` mismatched.
   - Need reconcile whether this was due to a different path, prompt, or previous script state.

7. Consider documenting exactness expectations.
   - If TP partition changes are inherently non-bit-exact, exact token-match tests should compare logits with tolerances or use high-margin prompts.
   - If exact greedy reproducibility is required, allocator should avoid partial dense MLP splits by default.

## Related files

```text
HANDOVER_TP_MLP_SPLIT_DEBUG.md
debug_tp_expert_parallel_forward.py
experiment_result.md
exllamav3/modules/mlp.py
exllamav3/model/model_tp_fn.py
exllamav3/model/model_tp_backend.py
exllamav3/model/model_tp_alloc.py
```

## Commit containing latest diagnostics

```text
8481bfd Add TP MLP split debug diagnostics
```
