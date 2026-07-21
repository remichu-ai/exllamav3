# Handover — completed-rig b12x prefill crash follow-up

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Context:** Continuation of `GLM/HANDOVER_tensorp_baseline_crash_2026-07-06.md`.

## TL;DR

The 16k F7 tensor_p crash was narrowed further. The b12x SM120 MG prefill kernel itself is not generically broken on the RTX 5090: a standalone same-shape probe passes on `cuda:2`. In the full model, the immediate illegal address comes from invalid DSA top-k indices reaching b12x on the RTX 5090 segment.

A destination-side clamp of b12x prefill indices prevents the illegal-address crash, and an explicit cross-device sync/copy for reused shared-indexer top-k tensors eliminates the observed invalid values in trace logs. However, the 16k generation is still not quality-gated: it collapses/loops. Do **not** promote the current WIP as a baseline restore.

## Current working tree state

Uncommitted WIP:

- `exllamav3/modules/mla.py`
  - added destination-side `idx.clamp_(0, L - 1)` before b12x prefill
  - added diagnostic env `GLM_B12X_EXTEND_TRACE=1` and optional `GLM_B12X_EXTEND_TRACE_SYNC=1`
  - added explicit source-device sync + blocking `.to(self.device)` when reusing `_glm_dsa_topk` across device boundaries
- `GLM/probe_b12x_prefill_mg_shape.py`
  - new standalone b12x MG prefill shape probe
- pre-existing untracked nsys files remain under `GLM/logs/` and were not touched

Syntax gate passed:

```bash
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  exllamav3/modules/mla.py GLM/probe_b12x_prefill_mg_shape.py
```

## Main findings

### 1. MG-off is not a fallback

Command summary: 16k sparse F7 tensor_p with `B12X_MLA_SM120_PREFILL_MG=0`, pipeline off, completed-rig mask `0,6,7,2,1`.

Log: `/home/remichu/logs/glm-16k-mg-off-nopipeline-20260706.log`

Result: fails early with:

```text
ValueError: SM120 sparse MLA prefill: unsupported shape ... B12X_MLA_SM120_PREFILL_MG=0 ... No decode-reuse fallback.
```

So GLM b12x sparse prefill requires the MG path for `heads=64, topk=2048`.

### 2. Standalone b12x MG prefill passes on RTX 5090

Probe script:

```bash
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
CUDA_LAUNCH_BLOCKING=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_b12x_prefill_mg_shape.py \
  --devices cuda:0,cuda:1,cuda:2 \
  --s 2048 --max_tokens 16640 --L 2048 --mode first_chunk --repeat 1
```

Log: `/home/remichu/logs/glm-probe-b12x-mg-cuda012-firstchunk-20260706.log`

Result: passes on both RTX PRO 6000s and the RTX 5090. A steady/random-index control on `cuda:2` also passed:

- `/home/remichu/logs/glm-probe-b12x-mg-cuda2-firstchunk-16640-20260706.log`
- `/home/remichu/logs/glm-probe-b12x-mg-cuda2-steady-4096-20260706.log`

Conclusion: the kernel is not simply broken for RTX 5090 or for the `[2048,64,576]` / `topk=2048` shape.

### 3. Full-model trace showed corrupted top-k indices on cuda:2 before the b12x crash

With `GLM_B12X_EXTEND_TRACE=1 GLM_B12X_EXTEND_TRACE_SYNC=1`, pipeline off, launch blocking, the full model printed invalid `idx` values at the RTX 5090 segment before crashing:

Log: `/home/remichu/logs/glm-16k-b12x-trace-20260706.log`

Examples:

```text
layer=59 dev=cuda:2 cs=0    idx_min=-2147483648 idx_max=32768
layer=60 dev=cuda:2 cs=2048 idx_min=-2147305603 idx_max=1193846483
```

The crash then occurred at `sparse_mla_sm120_prefill_mg` on layer 60 / cuda:2. This explains the illegal address: b12x treats valid-length slots as cache addresses.

### 4. Destination-side index clamp avoids the illegal-address crash but does not restore quality

After adding `idx.clamp_(0, L - 1)` immediately before b12x prefill:

- trace run no longer crashed
- `/home/remichu/logs/glm-16k-destclamp-trace-20260706.log`
- result with `n_meas=1`: prefill **541.2 tok/s** (trace/sync overhead), TTFT **30273 ms**, decode **0.24 tok/s**, one generated token `!`

Fast 16k quality run with the normal stack:

- `/home/remichu/logs/glm-16k-destclamp-quality-20260706.log`
- `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1`
- result: prefill **1420.0 tok/s**, TTFT **11538 ms**, decode **26.27 tok/s**
- quality: **FAIL**, `tokens=51 unique=1 max_run=51`, repeated `!`

So the clamp is a crash stopgap only; it can hide bad selection data and does not fix correctness.

### 5. Explicit cross-device top-k sync/copy removes the invalid trace values, but quality still loops

WIP change in `_glm_dsa_topk`: when reusing `params["_glm_dsa_topk"]` from another device, synchronize the source device, copy with `non_blocking=False`, and update the params tensor.

After this change, trace logs showed valid indices on cuda:2 in the 4k/16k traced chunks. But 16k generation remained bad:

- `/home/remichu/logs/glm-16k-topkcopy-quality-20260706.log`
  - prefill **1410.5 tok/s**, TTFT **11616 ms**, decode **26.18 tok/s**
  - quality: **FAIL**, `tokens=51 unique=5 max_run=43`, looping `Crios/iani/ington...`
- `/home/remichu/logs/glm-16k-topkcopy-graphoff-20260706.log`
  - graph off: prefill **1417.5 tok/s**, TTFT **11559 ms**, decode **26.15 tok/s**
  - quality: **FAIL**, `tokens=51 unique=4 max_run=44`, similar loop

Conclusion: cross-device top-k reuse/copy was at least one source of invalid addresses, but not the whole correctness issue.

### 6. Streaming top-k remains required

A run without `GLM_IDX_PREFILL_KEY_TILE=8192` hit tail-GPU OOM in the indexer prefill scoring path:

- `/home/remichu/logs/glm-16k-tiledidx-quality-20260706.log`
- OOM on logical cuda:3 / RTX 4090 allocating `[s,nH,T]`-style score workspace

Do not drop `GLM_IDX_PREFILL_KEY_TILE` for 16k+.

### 7. Torch sparse prefill control also hit gather OOB

A control with `GLM_MLA_B12X_EXTEND=0`, forced sparse prefill/gather, and pipeline off crashed with PyTorch gather/index assertions:

- `/home/remichu/logs/glm-16k-torchprefill-topkcopy-20260706.log`
- repeated `ScatterGatherKernel.cu:409 ... idx_dim >= 0 && idx_dim < index_size`

This suggests the remaining issue is not solely inside b12x; the DSA top-k / reuse / per-layer selection semantics can still feed bad indices or semantically wrong selections into the torch paths too.

## Current hypothesis

The completed-rig crash is caused by invalid or stale DSA top-k selections crossing into the RTX 5090 segment. There may be two distinct bugs:

1. **Synchronization/address bug**: cross-device reused top-k tensors can be read before their producing stream/device is complete. This produced obvious invalid int32 values and b12x illegal addresses. The WIP blocking copy appears to mitigate this.
2. **Semantic correctness bug**: even when the indices are in range, shared-indexer reuse across layer groups/devices may not be producing the same selections that the previous quality-gated baseline used, or b12x/tail sparse prefill may be consuming selections with the wrong per-layer/cache state. This still causes looped generation.

## Suggested next-session order

1. Keep the current WIP available, but do not promote it.
2. First compare selection semantics, not speed:
   - add a debug mode that logs/checks `_glm_dsa_topk` producer layer/device and consumer layer/device
   - verify whether layers 59-67 are reusing a top-k from the intended full-indexer layer
   - compare full vs shared-layer top-k for one failing chunk/layer on cuda:2
3. Add a correctness-oriented small decode gate with enough tokens (not `n_meas=1`) but lower context if needed.
4. Only after generation is coherent, rerun the 16k fast-iterate benchmark.
5. If keeping the cross-device top-k copy, make it cheaper later (events/streams) after correctness is restored.

## Logs produced this session

```text
/home/remichu/logs/glm-16k-mg-off-nopipeline-20260706.log
/home/remichu/logs/glm-probe-b12x-mg-cuda2-firstchunk-16640-20260706.log
/home/remichu/logs/glm-probe-b12x-mg-cuda2-steady-4096-20260706.log
/home/remichu/logs/glm-probe-b12x-mg-cuda012-firstchunk-20260706.log
/home/remichu/logs/glm-16k-b12x-trace-20260706.log
/home/remichu/logs/glm-16k-destclamp-trace-20260706.log
/home/remichu/logs/glm-16k-destclamp-quality-20260706.log
/home/remichu/logs/glm-16k-tiledidx-quality-20260706.log
/home/remichu/logs/glm-16k-topkcopy-quality-20260706.log
/home/remichu/logs/glm-16k-topkcopy-graphoff-20260706.log
/home/remichu/logs/glm-4k-topkcopy-trace-20260706.log
/home/remichu/logs/glm-16k-torchprefill-topkcopy-20260706.log
```
