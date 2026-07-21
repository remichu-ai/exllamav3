# CUDA Graph Phase 2 Handover - MiniMax-M3 ExLlamaV3

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Critical runtime requirement

Always run MiniMax-M3 load/bench/debug commands in this repo with:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

This is now documented in `AGENTS.md` and is required for reliable autosplit loading. Without it, PyTorch can reserve large unallocated CUDA memory segments and autosplit can fail with:

```text
RuntimeError: Insufficient VRAM in split for model and cache
```

even when aggregate GPU VRAM is sufficient.

Use this common device setup unless intentionally testing another split:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
```

Visible order under that setting:

1. `cuda:0` - RTX PRO 6000 Blackwell Workstation Edition
2. `cuda:1` - RTX 5090
3. `cuda:2` - RTX 4090
4. `cuda:3` - RTX 3090
5. `cuda:4` - RTX 3090
6. `cuda:5` - RTX 3090

Use:

```bash
--reserve-per-device 0,0,0,0,0,0
```

Note: `reserve_per_device` means VRAM to leave unused, not VRAM to use. Higher reserve gives the loader less usable VRAM.

## Current code state / commits

Important recent commits:

```text
1b09e0b Require expandable CUDA allocator for benches
71675ab Add autosplit verbose diagnostics
bfaadaa Record clean extension rebuild load probes
e06cd73 Record cross-env CUDA graph bench check
38de789 Record previous CUDA graph bench rerun
5281e68 Add CUDA graph layer scope diagnostic
```

Relevant files added/changed:

- `debug_cuda_graph_layer_scope.py`
  - New diagnostic harness for capturing/replaying layer subsections:
    - `attn_norm`
    - `qkv`
    - `attention`
    - `mlp_norm`
    - `mlp`
    - `block`
- `test_cuda_graph_decode.py`
  - Added `--verbose-load` to enable autosplit diagnostics.
- `exllamav3/model/model_ls.py`
  - Added verbose autosplit try/OOM/move diagnostics gated behind `model.load(verbose=True)`.
- `AGENTS.md`
  - Added required allocator env var.
- `experiment_result.md`
  - Updated with all recent tests/results.

There are unrelated untracked token/log/script files in the worktree from earlier runs. Do not assume they are part of the current handover unless needed.

## What was broken and fixed

### Symptom

After a crash, even simple CUDA graph benches failed during model autosplit load:

```text
RuntimeError: Insufficient VRAM in split for model and cache
```

This happened even after:

- reinstalling the current repo into `exl_minimax`
- clean rebuilding the CUDA extension
- trying `--reserve-per-device 0,0,0,0,0,0`

### Diagnosis

Verbose autosplit showed the loader greedily filling GPUs and failing around:

```text
idx=59/63 module=TransformerBlock
```

OOM messages showed large PyTorch reserved-but-unallocated CUDA memory. The PyTorch OOM message recommended `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Fix

Adding:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

restored successful autosplit loading and bench execution.

## Current validated CUDA graph status

### Layer 0 graph on `cuda:0`

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Result:

- load time: 38.3s
- rendered prompt length: 202 tokens
- prefill length: 201 tokens
- prefill: 81.7 tok/s
- baseline decode: 47.7 tok/s
- graph decode: 45.0 tok/s
- correctness: `OK TOKEN MATCH`, all 256 tokens identical

Conclusion: layer 0 full-block graph capture/replay is correct but slower than baseline.

### Layer 40 graph on non-default `cuda:1`

This was the previous blocker. It now works with the allocator setting.

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 40 --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Result:

- target layer: `idx=40 device=cuda:1 hidden_size=6144`
- load time: 38.2s
- rendered prompt length: 202 tokens
- prefill length: 201 tokens
- prefill: 83.7 tok/s
- baseline decode: 47.5 tok/s
- graph decode: 43.8 tok/s
- correctness: `OK TOKEN MATCH`, all 256 tokens identical

Conclusion: layer 40 full-block graph capture/replay on non-default `cuda:1` no longer crashes. This removes the blocker before per-device segment graph work. It is still slower than baseline, so treat this as correctness/blocker removal, not speed success.

## Important interpretation

Single-layer CUDA graph is not a speed win here. That is expected because capture/replay overhead and graph setup around only one block is too small-grained. The next optimization target is larger contiguous segments per GPU.

Do **not** jump to tensor-parallel/NCCL graph capture yet. Tensor parallel adds collectives and stricter capture rules. The correct progression is:

```text
single layer graph on cuda:0
→ single layer graph on cuda:1
→ representative layer graph on each active GPU
→ per-device graph segments
→ explicit cross-device handoff correctness
→ tensor-parallel / NCCL graph capture
→ full decode-step graph
```

We have completed the first two items for correctness.

## Recommended next steps

### 1. Verify representative layers on later devices

Before implementing segment graphs, verify full-block graph replay for layers likely placed on later devices after the allocator-fixed split.

Suggested commands:

Layer 50:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 50 --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Layer 58:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 58 --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Success criteria:

- graph capture succeeds
- graph replay does not crash
- `OK TOKEN MATCH`, all 256 tokens identical
- record throughput and correctness in `experiment_result.md`

### 2. Implement per-device graph segment prototype

Goal: capture all consecutive forward modules/layers that live on the same GPU as one CUDA graph segment.

Initial desired flow:

```text
CPU/token embedding outside graph
→ cuda:0 segment graph
→ explicit hidden-state copy to cuda:1 outside graph
→ cuda:1 segment graph
→ explicit hidden-state copy to cuda:2 outside graph
→ cuda:2 segment graph
→ ...
→ final norm/logits outside graph or as final same-device segment
```

Keep inter-GPU transfers outside graph first. Make device copies explicit and synchronized.

Suggested implementation approach:

- Add a new script rather than modifying generator/runtime internals first, e.g.:
  - `test_cuda_graph_decode_segments.py`
- Reuse logic from `test_cuda_graph_decode.py` for:
  - loading model/cache/tokenizer
  - prefill
  - baseline decode
  - token comparison
- Build a decode plan from `model.fwd_modules` after loading:
  - group consecutive modules by target execution device
  - include CPU/prefer_cpu modules outside graph initially
  - each GPU group gets static input/output tensors and a `torch.cuda.CUDAGraph`
- Warm up each segment before capture.
- Capture with fixed shapes, fixed tensor addresses, fixed params objects/tensors.
- During replay:
  - copy current hidden state into segment static input
  - replay graph on that segment's device
  - carry/copy static output to next segment/device

Important: attention/cache mutation must be stable across replay. The existing single-layer script already makes layer capture work for decode. Segment capture may expose new cache address/order assumptions, so keep the first prototype small and correctness-focused.

### 3. Correctness gate for segment graph

Use 256 decode tokens as the minimum real check:

- no repeated token failure
- no NUL/repeated newline failure
- exact token match vs baseline
- record first 20 tokens
- record prefill/decode throughput
- update `experiment_result.md`

A speed result is not successful unless correctness is documented.

## Useful commands

### Autosplit verbose smoke test

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 --verbose-load
```

Use this if loading fails again; it prints per-module autosplit placement and OOM/move events.

### Layer subsection diagnostic harness

Use this only if a single layer fails again and needs isolation:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cuda_graph_layer_scope.py \
  --cache-size 512 --prompt-tokens 64 --layer-idx 40 --scope attn_norm \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 \
  --warmups 3 --replays 1
```

Available scopes:

```text
attn_norm
qkv
attention
mlp_norm
mlp
block
```

## Experiment tracking requirement

After every run, benchmark, correctness check, or failed experiment, update `experiment_result.md` with:

- date/time if known
- code state/change
- exact command
- model path
- runtime mode
- GPU settings, including `PYTORCH_CUDA_ALLOC_CONF`, `CUDA_VISIBLE_DEVICES`, reserves/split
- cache size, prompt/prefill tokens, decode tokens, prefill chunk size
- measured throughput/timing
- correctness result and token symptoms if bad
- conclusion and next action

Commit completed code/test/docs changes after validation.
