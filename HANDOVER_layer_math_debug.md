# Handover: MiniMax-M3 EXL3 vs HF layer-math divergence

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Goal

Track down the EXL3 vs Hugging Face correctness difference **inside layer math** before doing more sparse/Triton performance work.

Current conclusion: sparse attention / Triton is not the primary thing to optimize yet. Teacher-forced **no-cache dense** already diverges in logits after the first generated token, so anything built on sparse kernels will inherit wrong behavior unless layer math is understood.

## Required run environment

Use the repo skill/instructions and record all test runs in `experiment_result.md`.

Preferred run env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Verify logs show:

```text
NVIDIA RTX PRO 6000 Blackwell Workstation Edition
```

Python env:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python
```

## Golden models / fixtures

HF/source minimodel:

```text
/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich
```

EXL3 8bpw minimodel currently used for layer math comparison:

```text
/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich
```

Golden fixture:

```text
tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json
```

Sandwich layer map used to build the minimodel:

```text
target layer 0 <- source layer 0
target layer 1 <- source layer 1
target layer 2 <- source layer 58
target layer 3 <- source layer 59
```

Config fact from EXL3 minimodel:

```text
moe_layer_freq = [0, 0, 1, 1]
```

So layers 0/1 are dense MLP layers, layers 2/3 are MoE layers.

## Important files added / changed

### `util/compare_minimax_m3_teacher_forced_logits.py`

Existing script used for teacher-forced no-cache dense logit comparison.

It compares:

- HF dense with sparse disabled
- EXL3 dense no-cache via `flash_attn_nc`
- full-vocab KL
- top-k logits and rank details

### `util/compare_minimax_m3_layer_outputs.py`

New script added in commit `ce62c21`.

Purpose: compare HF vs EXL3 stage outputs:

```text
embedding
layer_0
layer_1
layer_2
layer_3
final_norm
logits
```

It registers HF hooks and manually steps EXL3 modules in no-cache dense mode. It reports:

- full-tensor relative RMSE / cosine / RMSE / mean_abs / max_abs
- selected position metrics: default `0,127,128,last`
- worst positions by relative RMSE
- top hidden dimensions by absolute diff
- top-5 logits and KL

## Key experiment results

### 1. Teacher-forced top-5/KL logits

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_teacher_forced_logits.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --seq-len 1024 --steps 3 --top-k 5 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_teacher_forced_top5_kld_1024.json
```

Output:

```text
runs/minimax_m3_exl3_8bpw_teacher_forced_top5_kld_1024.json
```

Summary:

| step | context_len | expected | HF top1 | EXL3 top1 | top1 match | expected EXL3 rank | KL HF→EXL3 | top-5 overlap |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 1024 | 197692 | 197692 | 197692 | yes | 1 | 0.15667298 | 4/5 |
| 1 | 1025 | 81716 | 81716 | 197692 | no | 3 | 0.19562060 | 5/5 |
| 2 | 1026 | 70058 | 70058 | 81716 | no | 3 | 0.39385369 | 4/5 |

Important symptoms:

- Step 1: correct token `81716` is suppressed in EXL3:

```text
HF logit   = 5.28125
EXL3 logit = 3.248047
diff       = -2.033203
```

- Step 2: expected token `70058` has nearly same absolute logit, but previous tokens are over-ranked:

```text
70058 HF=4.375, EXL3=4.390625
81716 diff +0.929688
197692 diff +0.875
```

Interpretation: EXL3 sees similar candidates, but relative ranking is distorted enough to break greedy decoding.

### 2. Layer-output comparison

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_layer_outputs.py \
  --steps 0,1,2 --top-diff-dims 4 --top-worst-positions 8 \
  --output runs/minimax_m3_exl3_8bpw_layer_outputs_1024_steps_0_1_2.json

/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  util/compare_minimax_m3_layer_outputs.py
```

Output:

```text
runs/minimax_m3_exl3_8bpw_layer_outputs_1024_steps_0_1_2.json
```

Last-token relative RMSE by stage:

| step | context_len | KL HF→EXL3 | embedding | layer_0 | layer_1 | layer_2 | layer_3 | final_norm | logits rel-RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 0.15667298 | 0.00000000 | 0.00098181 | 0.00242431 | 0.00843329 | 0.21423446 | 0.22870274 | 0.07906606 |
| 1 | 1025 | 0.19562060 | 0.00000000 | 0.00365056 | 0.00069035 | 0.00855797 | 0.21190345 | 0.24950430 | 0.08738418 |
| 2 | 1026 | 0.39385369 | 0.00000000 | 0.00264549 | 0.00579758 | 0.49492842 | 0.33348778 | 0.39708540 | 0.14123438 |

Full-token relative RMSE:

| step | layer_0 all | layer_1 all | layer_2 all | layer_3 all | final_norm all |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00232441 | 0.00183519 | 0.20939587 | 0.32676086 | 0.29782727 |
| 1 | 0.00232762 | 0.00183703 | 0.20932035 | 0.32698044 | 0.29784888 |
| 2 | 0.00232798 | 0.00184208 | 0.20991118 | 0.32698685 | 0.29794115 |

Interpretation:

- Embedding matches exactly.
- Layers 0/1 are close.
- Large drift starts in layer 2/3, i.e. MoE layers.
- Some early prompt positions are extremely divergent by layer 2/3 and are stable across steps.
- Last token is close through layer 2 at steps 0/1, then diverges at layer 3.
- At step 2, the appended token path diverges sharply already at layer 2.

Worst-position symptoms:

```text
layer_2 worst positions: 7, 2, 30, ... rel-RMSE around 0.98-0.99
layer_3 worst positions: 33, 7, 9, ... rel-RMSE around 0.84-0.97
final_norm worst positions: 33, 12, 13, 11, 7, ...
```

## Current conclusion

The failure is very likely in MoE layer math / MoE quantization / router / expert path, not in sparse attention or Triton.

More specifically:

- tokenization/embedding: good
- dense attention/basic block math for dense layers 0/1: close
- MoE layers 2/3: large drift
- final logits: top candidate set mostly overlaps, but rank ordering is wrong

Do not treat sparse/Triton speedups as correctness work until this MoE/layer-math divergence is understood.

## Recommended next steps

### Step A: Add intra-layer probes for layers 2 and 3

Need compare HF vs EXL3 at boundaries inside a transformer block:

```text
block input x
attention norm output
attention output y_attn
post-attention residual x_after_attn
mlp norm output
router logits / selected experts / routing weights
MoE output y_moe
post-MLP residual x_after_mlp
```

Focus first on:

```text
step 0, context_len 1024, positions 7 and 33 and last=1023
step 1, context_len 1025, last=1024
step 2, context_len 1026, last=1025
```

Reason:

- positions `7` and `33` are worst-position canaries
- last tokens are directly tied to greedy generation failure

### Step B: Compare router decisions

For layer 2 and layer 3, dump/compare:

```text
router logits top-k experts
selected expert IDs
expert routing weights after sigmoid/scaling
shared expert gate if applicable
```

If selected experts differ, root cause may be router quantization/projection or scoring semantics.

If selected experts match but output differs, root cause is expert MLP quantization/kernel/math.

### Step C: Compare attention vs MoE contribution

Layer 2/3 are also sparse-attention-capable layers, but current test uses dense no-cache. Still compare:

```text
x before attn
x after attn residual
x after MoE residual
```

If x after attn is close and x after MoE jumps: MoE is primary.
If x after attn already jumps: investigate attention q/k/v/o, RoPE, q/k norm, or attention output projection for those layers.

### Step D: Maybe test full-precision or higher precision weight path

If possible, compare HF weights converted to EXL3 at very high precision or an unquantized ExLlama path. Current 8bpw still has large MoE drift; maybe expert/router quantization is amplifying error.

## Useful code references

EXL3 model forward:

```text
exllamav3/model/model_ls.py
```

Transformer block boundaries:

```text
exllamav3/modules/transformer.py
```

MiniMax-M3 architecture and layer definitions:

```text
exllamav3/architecture/minimax_m3.py
```

MoE implementation:

```text
exllamav3/modules/block_sparse_mlp.py
```

Attention implementation:

```text
exllamav3/modules/attn.py
```

## Commit state

Relevant commits:

```text
d32a8fe docs: record 8bpw teacher-forced top5 kl run
ce62c21 debug: add minimax m3 layer output comparison
```

A new session should start by reading this handover, then inspect `experiment_result.md` and the JSON run outputs above.
