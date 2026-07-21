# Handover — MiniMax-M3 TP Expert-Parallel MoE Debug

Date: 2026-06-21

## Why this handover exists

The previous session fixed a real TP `OutputGather` offset bug, then tested full MiniMax-M3 TP speed. The follow-up conclusion about `--moe-tensor-split` vs normal/expert-parallel MoE TP should be treated as **provisional**, not final. Start fresh from this handover and re-investigate why full-model TP without `--moe-tensor-split` produced different greedy tokens.

The key question for the next session:

> Why does full MiniMax-M3 TP with default/expert-parallel MoE generate different tokens than non-TP layer split, while dense TP with `--moe-tensor-split` matched in one short test?

Do **not** assume the answer is already known. The current evidence points toward the MoE expert-parallel path, but this still needs layer-level proof.

## Important repo / environment instructions

Working directory:

```text
/mnt/nvme2n1/gallama2/minimaxm3/exllamav3
```

Project rules from `AGENTS.md`:

- After every experiment / benchmark / correctness check, update `experiment_result.md`.
- Always commit completed code/test/docs changes after validation.
- For MiniMax-M3 ExLlamaV3 runs, use:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Preferred full model / quant target:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Preferred visible GPU order used in recent runs:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
```

Visible devices in process order for that env:

```text
cuda:0 = NVIDIA RTX PRO 6000 Blackwell Workstation Edition
cuda:1 = NVIDIA GeForce RTX 5090
cuda:2 = NVIDIA GeForce RTX 4090
cuda:3 = NVIDIA GeForce RTX 3090
cuda:4 = NVIDIA GeForce RTX 3090
cuda:5 = NVIDIA GeForce RTX 3090
```

## Recent commits to know about

- `e3ceb7b Fix TP output gather self-copy offset`
  - Fixed `exllamav3/exllamav3_ext/parallel/gather.cu` self-copy path:
    - old: `out_t = row * stride + col`
    - new: `out_t = row * stride + col + dst_offset`
  - This fixed a proven lm_head gather offset bug on 2-GPU mini-model TP.

- `5516f0c Benchmark full MiniMax M3 TP vs layer split`
  - Added benchmark token outputs and experiment notes for the full-model TP vs non-TP smoke tests.

Check current status before continuing:

```bash
git status --short
```

## What was actually observed

### Mini-model gather bug was fixed

On the 4-layer sandwich mini-model, after the gather fix:

- 1-GPU TP top-1: `197692`
- 2-GPU TP top-1: `197692`
- full gathered logits vs 1-GPU/reference: `max_diff ~= 0.072`, `mean_diff ~= 0.011`

This strongly suggests the original output-gather placement bug is fixed for lm_head shard concatenation.

### Full 3bpw benchmark setup

Script used:

```text
bench_minimax_m3_sparse_attention.py
```

Shared benchmark parameters:

```text
model: /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
cache_size: 4096
prompt target: 2048
actual prompt_tokens: 2050
prefill_tokens: 2049
decode_tokens: 16
max_chunk_size: 2048
prefill_chunk_size: 2048
batch: 1
use_per_device: 88,28,21,21,21,21
```

### 3-GPU layer-split load failed

Command summary:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048
```

Result:

```text
RuntimeError: Insufficient VRAM in split for model and cache at idx=54/63 module=TransformerBlock
```

So the comparison was switched to 6 GPUs.

### 6-GPU layer-split dense baseline

Command summary:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --save-tokens runs/full3bpw_layer6_dense_2048_16tok
```

Result:

```text
load: 27.6s
prefill: 1119.6 tok/s
decode: 43.6 tok/s
tokens: [758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

Saved tokens:

```text
runs/full3bpw_layer6_dense_2048_16tok_2048_dense.tokens
```

### 6-GPU TP dense, default/expert-parallel MoE, no `--moe-tensor-split`

Command summary:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --save-tokens runs/full3bpw_tp6_nccl_dense_2048_16tok
```

Result:

```text
load: 55.2s
prefill: 1264.8 tok/s
decode: 12.2 tok/s
tokens: [2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]
```

Saved tokens:

```text
runs/full3bpw_tp6_nccl_dense_2048_16tok_2048_dense.tokens
```

Important: This run loaded and ran. The issue is **correctness**, not load failure. It diverged from the layer-split dense baseline at decode token 0.

### 6-GPU TP dense with `--moe-tensor-split`

Comparable warmed run command summary:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --save-tokens runs/full3bpw_tp6_nccl_moe_tensor_dense_2048_16tok_warm
```

Result:

```text
load: 328.5s
prefill: 844.7 tok/s
decode: 45.9 tok/s
tokens: [758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

Saved tokens:

```text
runs/full3bpw_tp6_nccl_moe_tensor_dense_2048_16tok_warm_2048_dense.tokens
```

This matched the layer-split dense baseline for these 16 tokens, but load time was extremely slow.

### Hybrid mode note

Layer-split hybrid matched layer-split dense token output in this short run.

TP hybrid with `--moe-tensor-split` produced the same token sequence as the incorrect TP dense/default-MoE run:

```text
[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]
```

This means the hybrid TP path has another issue or a different interaction. Do not mix this into the first investigation unless needed. Start with **dense** mode.

## Relevant code locations

### TP MoE allocation switch

`exllamav3/modules/block_sparse_mlp.py`

`BlockSparseMLP.make_tp_allocation()`:

```python
use_tp_split = options.get("moe_tensor_split", False)
tpa = TPAllocation(
    key = self.key,
    channel_width = 128 if use_tp_split else 1,
    channel_unit = "channels" if use_tp_split else "experts",
    ...
    channels_to_split = self.intermediate_size // 128 if use_tp_split else self.num_experts,
    limit_key = "moe"
)
```

Interpretation:

- no `--moe-tensor-split`: split MoE by expert IDs (`channel_unit="experts"`)
- with `--moe-tensor-split`: split every expert by intermediate channels (`channel_unit="channels"`)

### TP MoE import

`exllamav3/modules/block_sparse_mlp.py`

`BlockSparseMLP.tp_import()`:

- tensor/channel split branch:

```python
if unit == "channels":
    num_local_experts = exported["kwargs"]["num_experts"]
    gu_split = (True, first, last)
    d_split = (False, first, last)
    exported["kwargs"]["intermediate_size"] = last - first
    gates = [_import_i_split("gates", i, gu_split) for i in range(num_local_experts)]
    ups = [_import_i_split("ups", i, gu_split) for i in range(num_local_experts)]
    downs = [_import_i_split("downs", i, d_split) for i in range(num_local_experts)]
    routing_first = 0
    routing_last = num_local_experts
```

- expert-parallel branch:

```python
elif unit == "experts":
    num_local_experts = last - first
    gates = [_import_i("gates", i) for i in range(first, last)]
    ups = [_import_i("ups", i) for i in range(first, last)]
    downs = [_import_i("downs", i) for i in range(first, last)]
    routing_first = first
    routing_last = last
```

### Routing broadcast and local expert remap

`BlockSparseMLP.forward()` around routing:

```python
if self.routing_gate is not None:
    selected_experts, routing_weights = self.routing_fn(bsz, self.routing_cfg, z, params)
else:
    selected_experts = torch.empty(...)
    routing_weights = torch.empty(...)

if self.routing_device is not None:
    params["backend"].broadcast(selected_experts, src_device = self.routing_device)
    params["backend"].broadcast(routing_weights, src_device = self.routing_device)
```

For the larger-token path, expert-parallel remap is explicit:

```python
flat_expert_local = flat_expert_global - self.routing_first
valid = (flat_expert_local >= 0) & (flat_expert_local < E)
flat_expert_local = torch.where(valid, flat_expert_local, torch.full_like(flat_expert_local, E))
```

For bsz=1 / small paths, filtering is delegated to compiled kernels via `min_expert` / `max_expert` in `ExpertsCFG` and calls to `ext.exl3_mgemm()` or `self.bc.run_bsz1(...)`.

### Final all-reduce

At the end of `BlockSparseMLP.forward()`:

```python
if self.tp_reduce:
    params["backend"].all_reduce(
        final_hidden_states,
        (self.intermediate_size > 0 and self.num_local_experts > 0) or bool(self.shared_experts)
    )
```

This is another likely suspect area: contribution flag and zero/non-zero partial outputs for devices with no selected local experts.

## Current hypotheses — not proven

### Hypothesis A: expert-parallel global/local expert ID handling bug

Default expert-parallel TP requires exact handling of global selected expert IDs, local expert ranges, and invalid/non-local expert assignments. A bug in either Python remapping or compiled kernels could cause wrong expert outputs or dropped/incorrect contributions.

Why plausible:

- Dense TP with channel-split MoE matched layer split.
- Dense TP with expert-parallel MoE diverged immediately.
- The main difference is whether selected expert IDs need global-to-local expert ownership filtering.

### Hypothesis B: bsz=1 fused/bound-class expert-parallel path ignores `min_expert/max_expert`

The benchmark decode path is batch/token small. For bsz=1, `BlockSparseMLP.forward()` can use:

```python
self.bc.run_bsz1(y, selected_experts, routing_weights)
```

The local expert interval is stored in `cfg.min_expert` / `cfg.max_expert`, but `run_bsz1()` may not be applying it correctly for MiniMax-M3 expert-parallel TP.

Why plausible:

- For larger-token paths there is explicit Python remap.
- For small paths the correctness depends on C++/CUDA/bound-class implementation.

### Hypothesis C: shared experts contribution/reduction mismatch

MiniMax-M3 may have shared experts / shared gate behavior. Expert-parallel TP imports `shared_experts` with `_import_no_reduce("shared_experts")` and then all-reduces final hidden states. The contribution flag includes `bool(self.shared_experts)`.

A mismatch could cause duplicated or missing shared expert contribution.

Need to inspect model config and actual modules to verify whether shared experts are active for this MiniMax-M3 quant.

### Hypothesis D: routing only on output device is fine, but routing tensors differ after broadcast

The routing gate exists only on `output_device` in TP import:

```python
routing_gate = _import("routing_gate") if device == output_device else None
```

Other devices allocate empty `selected_experts` / `routing_weights` and receive broadcast. Broadcast generally worked for other TP primitives, but it should be verified for these tensors and shapes.

## Recommended next steps

### 1. Reproduce with the smallest useful full-model dense check

Use a shorter prompt/decode to reduce iteration time but still exercise full MiniMax-M3 MoE:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 1024 --min-prompt-tokens 128 --modes dense --decode-tokens 1 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 512 --prefill-chunk-size 512 \
  --save-tokens runs/repro_layer_dense_128_1tok
```

Then TP default/expert-parallel:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 1024 --min-prompt-tokens 128 --modes dense --decode-tokens 1 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 512 --prefill-chunk-size 512 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --save-tokens runs/repro_tp_expert_dense_128_1tok
```

Log results in `experiment_result.md`.

### 2. Build a layer-output comparison for full-model TP default vs layer split

Goal: identify the first layer where hidden states diverge.

Possible starting scripts to inspect/reuse:

```text
util/tp_full_model_check.py
util/tp_layer_debug.py
util/tp_prefill_compare.py
util/compare_minimax_m3_layer_outputs.py
```

The most useful debug is:

- same deterministic prompt
- run layer-split baseline and TP expert-parallel dense
- capture hidden state after each `TransformerBlock`, especially before/after `block_sparse_mlp`
- compare max/mean diff and top changed channels
- stop at first large divergence

If divergence appears exactly after the first MoE block, focus there.

### 3. Force MoE implementation paths to isolate bsz1/fused issue

Try to disable the bound-class / fused bsz1 path for expert-parallel MoE, forcing the explicit Python-ish larger-token path if possible.

Potential approaches:

- Temporarily set `self.bc = None` for `BlockSparseMLP` modules after load (debug only).
- Temporarily raise/lower thresholds so forward uses the path with explicit `flat_expert_local` remapping.
- Add a debug param to force the explicit path.

Then compare default expert-parallel TP tokens/logits again.

If forcing explicit remap fixes correctness, the bug is likely in `bc.run_bsz1()` or `ext.exl3_mgemm` handling of `min_expert/max_expert`.

### 4. Log routing on output device and remote devices

For one MoE layer and one forward step, capture:

- `self.key`
- `device`
- `routing_first`, `routing_last`
- `num_local_experts`, `num_experts`, `num_experts_per_tok`
- `selected_experts` before broadcast on output device
- `selected_experts` after broadcast on each device
- how many selected experts are local to each shard
- whether local contribution is expected to be zero/non-zero

Since TP workers are spawned processes, write logs to per-device files under `runs/` rather than relying only on stdout.

### 5. Check shared expert behavior

Inspect actual MiniMax-M3 model modules:

- Does each `BlockSparseMLP` have `shared_experts`?
- Does `shared_gate` exist?
- In expert-parallel TP, which devices import shared experts?
- Is shared expert output added once or duplicated before all-reduce?

### 6. Compare expert-parallel TP using `native` vs `nccl`

NCCL delegates gather to native fallback, but all-reduce differs. Try default TP MoE with:

```text
--tp-backend native
```

If native vs NCCL differ, focus on all-reduce/reduction. If both are wrong the same way, focus on MoE local routing/expert execution.

### 7. Try smaller TP degree / device limit settings

The benchmark used:

```text
tp_dev_limits {'attn': 4, 'moe': 6, 'mlp': 4, 'linear': 4}
```

Try limiting MoE expert parallelism:

```text
--tp-dev-limits attn=4,moe=2,mlp=4,linear=4
```

or compare 2-GPU vs 6-GPU. If only certain expert shard ranges fail, that gives a clue.

## Important caution for the next session

Do not benchmark speed as success unless correctness is checked. In the previous run, default expert-parallel TP had faster prefill but wrong tokens from the first decode token.

Also do not overgeneralize from Qwen MoE. Qwen working without tensor-split only proves the generic path can work for some MoE architectures; MiniMax-M3 may expose a separate bug due to routing details, expert grouping, correction bias, shared experts, or the bsz1 fused path.

## Existing result logs / artifacts

Experiment log updated in:

```text
experiment_result.md
```

Token artifacts committed:

```text
runs/full3bpw_layer6_dense_2048_16tok_2048_dense.tokens
runs/full3bpw_layer6_hybrid_2048_16tok_2048_hybrid.tokens
runs/full3bpw_tp6_nccl_dense_2048_16tok_2048_dense.tokens
runs/full3bpw_tp6_nccl_moe_tensor_dense_2048_16tok_2048_dense.tokens
runs/full3bpw_tp6_nccl_moe_tensor_dense_2048_16tok_warm_2048_dense.tokens
runs/full3bpw_tp6_nccl_moe_tensor_hybrid_2048_16tok_warm_2048_hybrid.tokens
```

Known token sequences:

Layer-split dense / TP dense with `--moe-tensor-split`:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

TP dense default/expert-parallel MoE:

```text
[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]
```

## One-sentence next-session objective

Prove where full MiniMax-M3 TP default/expert-parallel MoE first diverges from layer-split dense, ideally by layer-output comparison, then isolate whether the cause is routing broadcast, global-to-local expert remapping, bsz1 fused expert kernels, shared expert reduction, or TP all-reduce contribution handling.
