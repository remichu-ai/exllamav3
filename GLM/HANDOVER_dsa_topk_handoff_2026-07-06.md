# Handover — DSA top-k handoff narrowed past b12x

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Continuation of:** `GLM/HANDOVER_b12x_prefill_idx_corruption_2026-07-06.md`

## TL;DR

The RTX 5090 b12x illegal-address path has been split into two issues:

1. Direct cuda:1 -> cuda:2 shared DSA top-k transfer corrupts the int32 tensor on the completed rig. `GLM_DSA_TOPK_CPU_BOUNCE=1` fixes the invalid values.
2. Generation still collapses even after valid top-k handoff, serial prefill, and b12x layer 59-61 matching the torch sparse reference exactly.

Do not promote the current WIP as a restored baseline.

## Current WIP changes

- `exllamav3/modules/mla.py`
  - existing WIP destination clamp of b12x prefill indices
  - `GLM_B12X_EXTEND_TRACE` / `GLM_B12X_EXTEND_TRACE_SYNC`
  - `GLM_DSA_TOPK_TRACE=1`: producer/consumer layer/device/range trace
  - `GLM_DSA_TOPK_CPU_BOUNCE=1`: host-bounce cross-device shared top-k tensors
  - `GLM_B12X_EXTEND_DEBUG_LAYERS=59,60,61`: filter b12x-vs-torch debug
- `exllamav3/model/model_segmented.py`
  - graph-prep top-k staging now uses ordered copy and optional CPU bounce
- `GLM/experiment_result.md`
  - added the 2026-07-06 DSA top-k handoff entry

Syntax passed:

```bash
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  exllamav3/modules/mla.py exllamav3/model/model_segmented.py
```

## Key results

### 1. Direct cuda:1 -> cuda:2 top-k transfer corrupts int32 values

Run:

```text
tmux: glm-topk-trace-4k
log: /home/remichu/logs/glm-topk-trace-4k-20260706.log
```

Runtime summary: completed-rig mask `CUDA_VISIBLE_DEVICES=0,6,7,2,1`, exact F7 tensor_p placement, 4k prompt, cache 4352, chunk 2048, `GLM_PREFILL_PIPELINE=1`, `GLM_PREFILL_PIPELINE_GRAPH=0`, `GLM_DSA_TOPK_TRACE=1`.

Finding:

```text
layer 58 cuda:1 produces valid: min=0 max=2047 / 4094
layers 59-61 cuda:2 consume corrupted: min=-2147483648 max=32768
```

Result was degenerate: repeated `!`.

### 2. CPU bounce fixes the invalid handoff values, but not generation

Run:

```text
tmux: glm-topk-cpubounce-4k
log: /home/remichu/logs/glm-topk-cpubounce-4k-20260706.log
```

Add-on: `GLM_DSA_TOPK_CPU_BOUNCE=1`.

Finding:

```text
layers 59-61 consume valid cuda:1 -> cuda:2 top-k
first chunk: min=0 max=2047
second chunk: min=0 max=4094
```

Generation still failed: repeated `!`.

### 3. Serial prefill has the same semantic failure

Run:

```text
tmux: glm-topk-serial-4k
log: /home/remichu/logs/glm-topk-serial-4k-20260706.log
```

Add-on: `GLM_PREFILL_PIPELINE=0 GLM_DSA_TOPK_CPU_BOUNCE=1 GLM_DSA_TOPK_TRACE=1`.

Finding: pipeline is not the remaining issue. In serial mode, layer 58 second chunk selects up to `4094`, but later full-indexer layers select only first-chunk positions:

```text
layer 58 L=4095 min=0 max=4094
layer 62 L=4095 min=0 max=2047
layer 66 L=4095 min=0 max=2047
layer 70 L=4095 min=0 max=2047
layer 74 L=4095 min=0 max=2047
```

Generation still failed: repeated `!`.

### 4. b12x layer 59-61 is not the remaining error

Run:

```text
tmux: glm-b12x-debug-59-61-4k
log: /home/remichu/logs/glm-b12x-debug-59-61-4k-20260706.log
```

Add-on: `GLM_B12X_EXTEND_DEBUG=1 GLM_B12X_EXTEND_DEBUG_LAYERS=59,60,61 GLM_DSA_TOPK_CPU_BOUNCE=1`, serial prefill.

Result:

```text
[B12X EXTEND DEBUG] layer 59 cs=0    ... max|d|=0.0000 rel=0.0000
[B12X EXTEND DEBUG] layer 60 cs=0    ... max|d|=0.0000 rel=0.0000
[B12X EXTEND DEBUG] layer 61 cs=0    ... max|d|=0.0000 rel=0.0000
[B12X EXTEND DEBUG] layer 59 cs=2048 ... max|d|=0.0000 rel=0.0000
[B12X EXTEND DEBUG] layer 60 cs=2048 ... max|d|=0.0000 rel=0.0000
[B12X EXTEND DEBUG] layer 61 cs=2048 ... max|d|=0.0000 rel=0.0000
```

So b12x sparse prefill on cuda:2 matches the torch sparse reference for the same selection/cache. The remaining issue is not b12x arithmetic for these layers.

## Current hypothesis

The first bug is likely a P2P/cross-device ordering or fabric issue specific to the cuda:1 -> cuda:2 top-k tensor copy. Host bounce is a diagnostic workaround.

The second bug is semantic and survives host bounce and serial prefill. The strongest symptom is that later full-indexer layers (`62/66/70/74`) do not select second-chunk positions at 4k, while layer 58 does. Since b12x 59-61 matches torch sparse exactly, either:

- sparse prefill selection/state before layer 62 is already semantically wrong despite matching the sparse reference for those layers, or
- the full-indexer path/cache at later layers is missing or mis-scoring new chunk keys.

## Suggested next steps

1. Add a streaming-topk trace inside `_glm_indexer_prefill_topk_streamed` before its early return, including actual `T`, `positions[0/-1]`, and selected min/max. The current `T` trace only covers the non-streaming top-k path.
2. Compare layer 62 streamed top-k against the materialized tiled/torch top-k at 4k on the same real inputs. 4k should fit without `GLM_IDX_PREFILL_KEY_TILE`; use this as a semantic A/B.
3. If streamed and materialized agree, inspect layer 62 input/indexer K-cache norms for old vs new chunk rows. The issue may be bad hidden states entering layer 62 rather than the indexer implementation.
4. Keep `GLM_DSA_TOPK_CPU_BOUNCE=1` for crash-free diagnostics across the cuda:1 -> cuda:2 boundary until a cheaper ordered/P2P-safe transfer is found.

## Logs from this continuation

```text
/home/remichu/logs/glm-topk-trace-4k-20260706.log
/home/remichu/logs/glm-topk-cpubounce-4k-20260706.log
/home/remichu/logs/glm-topk-serial-4k-20260706.log
/home/remichu/logs/glm-b12x-debug-59-61-4k-20260706.log
```

---

## Follow-up continuation — hidden-state handoff also broken

**Date:** 2026-07-06 +08

The layer-62 symptom is now explained. Streamed prefill top-k and materialized tiled torch top-k agree exactly at 4k. Layer 62 selected only `0..2047` because its hidden input was already zero, making q/wp scores all zero/tied.

Root cause narrowed further:

- Without hidden bounce, layer 58 output on cuda:1 is nonzero, but layer 59 input on cuda:2 is zero.
- This is the same logical cuda:1 -> cuda:2 boundary where direct DSA top-k peer transfer corrupted int32 values.
- Added `GLM_HIDDEN_XFER_CPU_BOUNCE=1` in `model_ls._forward_ls_transfer_hidden` to force the existing pinned host staging path instead of P2P for diagnostics.
- With `GLM_DSA_TOPK_CPU_BOUNCE=1 GLM_HIDDEN_XFER_CPU_BOUNCE=1`, a clean 4k run is non-degenerate:

```text
log: /home/remichu/logs/glm-both-bounce-4k-20260706.log
prefill=523.1 tok/s, TTFT=7831 ms, decode=24.99 tok/s
gen: tokens=4 unique=4 max_run=1 text=' ridge. The quick'
```

Additional logs:

```text
/home/remichu/logs/glm-stream-debug-4k-20260706.log
/home/remichu/logs/glm-stream-stats-4k-20260706.log
/home/remichu/logs/glm-tail-indexer-inputs-2k-20260706.log
/home/remichu/logs/glm-tb-trace-2k-20260706.log
/home/remichu/logs/glm-hidden-bounce-2k-20260706.log
/home/remichu/logs/glm-both-bounce-4k-20260706.log
```

Current WIP code:

- `exllamav3/modules/mla.py`: `GLM_IDX_PREFILL_STREAM_DEBUG=1` compares streamed top-k with materialized tiled torch and prints score/K-cache/input stats.
- `exllamav3/modules/transformer.py`: `GLM_TB_NORM_TRACE=58,59,60,61,62` prints block-stage hidden norms.
- `exllamav3/model/model_ls.py`: `GLM_HIDDEN_XFER_CPU_BOUNCE=1` forces pinned CPU staging for inter-LS hidden transfer even if CUDA reports peer access.

Next action: replace the blunt global hidden CPU bounce with a targeted ordered/bounced transfer for bad peer pairs, at least logical cuda:1 -> cuda:2 on the completed rig, then re-run 16k fast-iterate with quality check before resuming F2b.

---

## Follow-up continuation — targeted bad-peer bounce restores 16k baseline

**Date:** 2026-07-06 +08

Implemented pair-targeted CPU staging for the bad completed-rig peer path:

- Added `exllamav3/util/cuda_xfer.py::should_cpu_bounce_cuda_pair(...)`.
- `model_ls._forward_ls_transfer_hidden` now bounces only configured bad pairs instead of requiring global `GLM_HIDDEN_XFER_CPU_BOUNCE=1`.
- `mla._glm_dsa_topk` and `model_segmented._prefill_graph_prepare_params_for_device` use the same pair decision for DSA top-k staging.
- Old global diagnostic envs still work. Pair envs: `GLM_HIDDEN_XFER_CPU_BOUNCE_PAIRS`, `GLM_DSA_TOPK_CPU_BOUNCE_PAIRS`, or common `GLM_BAD_P2P_CPU_BOUNCE_PAIRS`.
- Default pair is logical `1->2`. In shell commands use `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2` or quote `1->2`; unquoted `>` creates a redirection.

Validation:

```text
syntax: py_compile passed for cuda_xfer.py, model_ls.py, model_segmented.py, mla.py
4k serial smoke: /home/remichu/logs/glm-target-bounce-4k-20260706b.log
16k fast iterate: /home/remichu/logs/glm-target-bounce-16k-20260706.log
```

4k serial smoke, completed-rig mask `CUDA_VISIBLE_DEVICES=0,6,7,2,1`, exact F7 tensor_p placement, `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`, no global bounce envs:

```text
prefill=525.9 tok/s, TTFT=7788 ms, decode=24.17 tok/s
gen: tokens=4 unique=4 max_run=1 text='ridge. The quick'
```

16k fast-iterate validation, same mask/placement, `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1`, `n_warm=4 n_meas=48 max_chunk=2048 reserve=16,16,5,2,2`:

```text
prefill=1394.7 tok/s, TTFT=11747 ms, decode=24.75 tok/s
gen: tokens=51 unique=41 max_run=1 text starts 'above the eastern ridge. The quick brown fox...'
```

Conclusion:

- Completed-rig sparse baseline is restored with targeted logical cuda `1:2` CPU staging.
- Do not promote the 16k row as a new best; it is quality-correct but slower than the previous promoted target (`1408.4 prefill / 27.41 decode`).
- Resume F2b raw-fallback isolation using `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2` in the env.
