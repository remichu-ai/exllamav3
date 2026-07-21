# Handover: MiniMax-M3 MoE e-score bias quant/export fix

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Goal for next session

Apply the confirmed fix for MiniMax-M3 MoE `e_score_correction_bias` during quant/export, requantize the sandwich minimodel using the 3-GPU workflow, then recompute correctness to verify the EXL3 vs HF layer-math / teacher-forced mismatch is improved. Do **not** start the full 3.0bpw quantization in the next session; the user will decide when to run that because it takes a long time.

The likely code change is:

```python
if architecture is MiniMax-M3 and tensor key ends with "block_sparse_moe.e_score_correction_bias":
    tensor = tensor.bfloat16().half()
```

Important nuance: this is **not higher precision**. HF is loaded with `torch_dtype=torch.bfloat16`, so the runtime bias values are BF16-rounded. EXL3 routing kernels require `float16`, so quant/export should preserve HF BF16-rounded values in an FP16 tensor container.

## Required environment

Use repo instructions and record every run in `experiment_result.md`.

Preferred correctness/debug env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Verify logs show:

```text
NVIDIA RTX PRO 6000 Blackwell Workstation Edition
```

Python:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python
```

For the **8.0bpw mini 4-layer sandwich requant**, use the 3-GPU script/workflow to make it faster, similar to the existing 3.0bpw full quant setup:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=4,0,2
# logical 0 = RTX PRO 6000 Blackwell, logical 1 = RTX 5090, logical 2 = RTX 4090
# default ratios in scripts: DEVICE_RATIOS=5,5,4
```

## Relevant commits already made

```text
beac693 debug: add minimax m3 intralayer moe probe
e7be9c0 debug: confirm minimax m3 e-score bias divergence
```

## Core finding

The prior session confirmed that the primary layer-math divergence is MoE router `e_score_correction_bias`, not attention or expert matrix quantization.

Baseline 8bpw minimodel no-cache dense teacher-forced comparison had:

```text
KL HF→EXL3: step0 0.1567, step1 0.1956, step2 0.3939
step1/step2 greedy top-1 mismatch
```

After copying HF runtime `e_score_correction_bias` into loaded EXL3 in memory with the new diagnostic flag:

```text
KL HF→EXL3: step0 0.000489, step1 0.000403, step2 0.001001
step0/step1/step2 top-1 all match HF
```

This is strong confirmation that quant/export must store the bias values with HF runtime rounding semantics.

## Why this happens

MiniMax-M3 MoE routing roughly does:

```python
router_logits = router(hidden_state)
routing_scores = sigmoid(router_logits)
choice_scores = routing_scores + e_score_correction_bias
selected_experts = topk(choice_scores)
```

The bias values are large, around `12` or `20`, and many expert choice scores are very close. Tiny differences from FP16-vs-BF16 rounding can flip top-k experts. Once experts differ, the MoE output diverges sharply even if router logits are otherwise close.

Example from `runs/minimax_m3_exl3_8bpw_intralayer_1024_steps_0_1_2.json`:

- layer 2 position 7 router logits rel-RMSE only about `0.0029`
- but HF selected experts `[16,34,43,78]`
- EXL3 selected experts `[32,81,103,98]`
- MoE output rel-RMSE about `0.96`

## Files to inspect / likely fix location

Start with these files:

```text
convert.py
exllamav3/modules/block_sparse_mlp.py
exllamav3/architecture/minimax_m3.py
exllamav3/model/config.py
```

Known current runtime loading/export details:

- `exllamav3/modules/block_sparse_mlp.py`
  - `BlockSparseMLP.load()` loads `e_score_correction_bias` with `float2half=True` because the extension requires half.
  - `BlockSparseMLP.get_tensors()` exports `self.e_score_correction_bias.contiguous()` under `f"{self.key}.{self.e_score_correction_bias_key}"`.
- The EXL3 model safetensor currently stores `e_score_correction_bias` as `torch.float16` values that differ from HF runtime BF16-rounded values.
- Direct runtime BF16 is not accepted by `ext.routing_ds3_nogroup`: it failed with `RuntimeError: bias is incorrect datatype, must be kHalf`.

So the fix should likely happen during conversion/export before writing safetensors, not by changing runtime routing dtype.

Candidate approaches:

1. Preferred: in quant/export path, special-case MiniMax-M3 `block_sparse_moe.e_score_correction_bias` tensors and transform them to `tensor.bfloat16().half()` before saving.
2. If easier/localized: when `BlockSparseMLP.get_tensors()` exports the tensor for MiniMax-M3, return `self.e_score_correction_bias.bfloat16().half().contiguous()` for this key. Be careful: if the loaded source was already FP16, this is too late. The fix needs to apply while source/HF tensor still has original precision or HF-runtime values.
3. Best validation: compare the newly written EXL3 safetensor `e_score_correction_bias` against HF runtime values; mean/max abs should be `0` or effectively matching after both are viewed as float.

## Important diagnostic script

New script:

```text
util/compare_minimax_m3_intralayer.py
```

It compares HF vs EXL3 internals inside target layers:

```text
x_input
attn_norm
y_attn
x_after_attn
mlp_norm
router_logits
selected_experts
routing_weights
y_moe
x_after_mlp
```

It also has diagnostic flag:

```bash
--patch-exl3-escore-from-hf
```

This copies HF runtime e-score bias into the loaded EXL3 model and is only for diagnosis. Do not treat it as a final runtime fix.

## Existing diagnostic outputs

Main baseline intra-layer output:

```text
runs/minimax_m3_exl3_8bpw_intralayer_1024_steps_0_1_2.json
```

Patched-in-memory output proving the root cause:

```text
runs/minimax_m3_exl3_8bpw_intralayer_patch_hf_escore_1024_steps_0_1_2.json
```

Temporary failed/worse probes, recorded for completeness:

```text
runs/minimax_m3_exl3_8bpw_intralayer_bf16_escore_1024_steps_0_1_2.json
runs/minimax_m3_exl3_8bpw_intralayer_bf16_roundhalf_escore_1024_step0.json
```

Do not use the temporary probes as target behavior.

## Suggested next-session plan

### 1. Locate exact quant/export tensor write path

Search for where tensors returned by modules are collected and written. Known clue:

```text
util/convert_mtp.py uses module.get_tensors(), but main conversion likely has similar logic.
```

Use code search for `get_tensors()`, safetensor writing, and `e_score_correction_bias`.

### 2. Implement surgical MiniMax-M3 special-case

Success criteria for code change:

- Only MiniMax-M3 `block_sparse_moe.e_score_correction_bias` is affected.
- Tensor remains saved/loaded as FP16 for current routing kernels.
- Numeric values match HF runtime BF16-rounded values, i.e. source tensor transformed by `bfloat16().half()` before saving.
- Do not broadly change all biases or all MoE models.

### 3. Requantize the 8.0bpw mini 4-layer sandwich with 3 GPUs

Regenerate a fresh 8bpw sandwich minimodel using all three GPUs to make it faster. Use new output/work dirs to avoid confusing old and new models.

Example:

```bash
OUT_DIR=/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
WORK_DIR=/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
VISIBLE_DEVICES=4,0,2 \
DEVICE_RATIOS=5,5,4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh fresh
```

If disk/work dirs already exist, move/remove them or choose a new suffix.

Then run:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_intralayer.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --steps 0,1,2 --layers 2,3 --positions 7,33,last --top-worst-positions 8 \
  --output runs/minimax_m3_exl3_8bpw_intralayer_escorefix_1024_steps_0_1_2.json
```

Expected if fixed:

```text
KL around patched result: ~0.0005 / ~0.0004 / ~0.0010
HF top1 == EXL3 top1 for steps 0/1/2
layer 2 router set-match around 0.994 instead of 0.90
layer 3 router set-match around 0.927 instead of 0.03
```

Also rerun teacher-forced logits:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_teacher_forced_logits.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --seq-len 1024 --steps 3 --top-k 5 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_teacher_forced_escorefix_1024.json
```

### 4. Do not run the full 3.0bpw quant yet

After the **8.0bpw mini 4-layer sandwich** verifies, stop and report the result. Do **not** start the full 3.0bpw quantization automatically; the user will decide when to run it because it takes a long time.

If the user later asks for the full quant, use the existing 3-GPU script with new output/work dirs, for example:

```bash
OUT_DIR=/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090-escorefix \
WORK_DIR=/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090-escorefix \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
VISIBLE_DEVICES=4,0,2 \
DEVICE_RATIOS=5,5,4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
./quantize_minimax_m3_3bpw_full_3gpu.sh fresh
```

Record exact `RUN_ID`, output model dir, work dir, GPUs, ratios, and timing in `experiment_result.md` only if/when the user authorizes this full quant run.

### 5. Validate minimodel correctness

For the sandwich minimodel, use the golden fixture commands above. If the user later authorizes a full-model quant, then use existing generation/reference checks appropriate for the full model.

Do not claim success from speed alone. Correctness must mention generation symptoms/top-1/KL.

## Experiment logging requirement

After every run, update `experiment_result.md` with:

- date/time
- code state/commit
- exact command
- model path
- runtime modes
- GPU/device settings including `CUDA_VISIBLE_DEVICES`, `PYTORCH_CUDA_ALLOC_CONF`, layer split/device ratios
- cache size, prompt/prefill/decode tokens, chunk size, sparse knobs if applicable
- measured timings/throughput
- correctness results and generated text/token symptoms
- conclusion and next likely action

## Commit policy

Commit code/test/doc changes after validation. This repo explicitly asks to commit completed code/test/docs changes so progress is not lost.

## Current conclusion to carry forward

The e-score bias patch is the first change that made dense no-cache teacher-forced EXL3 match HF top-1 for steps 0/1/2 on the golden sandwich minimodel. Apply the quant/export fix, regenerate model(s), and rerun the same checks without `--patch-exl3-escore-from-hf`.
