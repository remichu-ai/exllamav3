# Handover - GLM MTP draft-cache allocation blocker

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest committed state:** latest commit titled `Trace GLM MTP blocker to indexer GEMV`

## Core message for the next session

The current GLM MTP blocker is **draft-cache allocation timing before target prefix/prefill**.

Do **not** chase later MTP generation symptoms, acceptance-rate issues, verifier mismatches, CUDA argmax, `lm_head`, or MTP forward until this is fixed or conclusively explained.

The narrowed finding is:

```text
Merely constructing/loading MTP does not flip target tokens.
Allocating the MTP/draft cache before the target prefix path can flip target tokens.
Allocating the draft cache only after target token0 is clean.
```

This is now also documented in repo-root `AGENTS.md`.

## Update from 2026-07-07 11:35 +08

New probes narrowed the blocker further:

```text
Graphs/pipeline disabled: still bad (token0=14364 token1=26582).
torch.cuda.empty_cache() immediately after Cache(draft_model, ...) and before target prefix: clean (334 -> 61789), both graph-off and graph-on.
torch.cuda.synchronize() after Cache(draft_model, ...): still bad.
torch.cuda.empty_cache() after draft_model.load() but before Cache(draft_model, ...): still bad (21989 -> 279).
Retained dummy CUDA allocation (88 MiB cuda:0) with no draft cache: clean.
Deferred post-load draft Cache reports tensors=0 bytes=0; target cache after load is 156 tensors / 87.75 MiB across cuda:0..4.
```

Interpretation update: this is not primarily CUDA graph capture and not synchronization alone. It is allocator/free-block-state sensitive around `Cache(draft_model, ...)` before target prefix. Since a generic live allocation did not reproduce it, inspect target prefix/prefill `torch.empty`/static-buffer paths for uninitialized reads or stale-buffer dependence (GLM MLA/indexer/prefill buffers first). Temporary mitigation candidate: either keep draft-cache allocation after target token0 or call `torch.cuda.empty_cache()` after draft-cache construction before target prefix, but do not promote MTP until the stale-buffer sensitivity is explained.

New logs:

```text
GLM/logs/glm_mtp_graph_off_badcase_20260707.log
GLM/logs/glm_mtp_empty_cache_after_dcache_20260707.log
GLM/logs/glm_mtp_empty_cache_after_draft_load_20260707.log
GLM/logs/glm_mtp_dummy88_nodcache_20260707.log
GLM/logs/glm_mtp_sync_after_dcache_20260707.log
GLM/logs/glm_mtp_empty_cache_after_dcache_graphon_20260707.log
```

## Update from 2026-07-07 12:50 +08

The next-step trace narrowed the allocator sensitivity to the GLM DSA indexer packed EXL3 small-row projection path (initially observed at the GEMV allocation site):

```text
Zero CUDA torch.empty/empty_like for all MLA-stack allocations: clean (334 -> 61789).
Zero only _glm_indexer_prefill_topk_streamed: not clean (21989 -> 279).
Zero CUDA empty allocations whose stack includes _glm_indexer_forward: clean (334 -> 61789).
Zero-site report for _glm_indexer_forward:
  63x exllamav3/modules/quant/exl3.py:126:forward:empty
  21x exllamav3/modules/mla.py:2465:_glm_indexer_prefill_topk_streamed:empty
Since top-k alone did not clean, the important allocation is the EXL3 GEMV output inside indexer projections.
```

A diagnostic env was added in `exllamav3/modules/mla.py`:

```bash
GLM_IDX_RECONSTRUCT=wq_b          # clean, graph-off and graph-on
GLM_IDX_RECONSTRUCT=wk            # clean, graph-off
GLM_IDX_RECONSTRUCT=weights_proj  # partial: token0 clean, token1 becomes 3851
GLM_IDX_RECONSTRUCT=all           # clean
```

Conclusion update: the draft-cache allocation is exposing allocator-sensitive behavior in packed EXL3 small-row execution for GLM indexer `wq_b`/`wk` projections inside `_glm_indexer_forward`. Reconstructing either `wq_b` or `wk` is the cleanest current mitigation and is much narrower than `empty_cache()`.

New logs:

```text
GLM/logs/glm_mtp_zero_empty_mla_badcase_20260707.log
GLM/logs/glm_mtp_zero_empty_idxstream_badcase_20260707.log
GLM/logs/glm_mtp_zero_empty_indexer_forward_badcase_20260707.log
GLM/logs/glm_mtp_zero_empty_indexer_forward_sites_20260707.log
GLM/logs/glm_mtp_idx_reconstruct_matrix_20260707.log
GLM/logs/glm_mtp_idx_reconstruct_wqb_graphon_20260707.log
```

Next action: inspect/fix `exllamav3/modules/quant/exl3.py` packed small-row execution for these indexer projections, or gate a targeted fallback using `GLM_IDX_RECONSTRUCT=wq_b` after a performance/quality check.

## Update from 2026-07-07 13:05 +08

Quick check requested by user: disable our custom `ext.exl3_gemv` path and fall back to the non-GEMV packed small-row path (`EXL3_GEMV_BSZ1=0`). Result is still bad:

```text
EXL3_GEMV_BSZ1=0, no GLM_IDX_RECONSTRUCT: token0=14364 token1=26582
log: GLM/logs/glm_mtp_disable_gemv_badcase_20260707.log
```

So this is **not GEMV-only**. The safer wording is: packed EXL3 small-row indexer projections are allocator-sensitive; full reconstruct/HGEMM for indexer `wq_b` or `wk` cleans it.
## Relevant commits

```text
Trace GLM MTP blocker to DSA indexer EXL3 GEMV (latest commit)
Narrow GLM MTP draft cache allocator probe (this handover update)
426a37a Document GLM MTP draft cache blocker
acbed82 Isolate GLM MTP draft cache allocation flip
6e0f009 Add GLM MTP single-prefix branch probe
```

`acbed82` extended `GLM/probe_mtp_cache_mutation.py` with the important split flags:

- `--single_prefix_branch`
- `--target_blind_to_draft`
- `--skip_unused_draft_cache`
- `--defer_draft_cache_alloc`
- `--defer_draft_cache_after_prefix`

## Probe design that matters

Use `GLM/probe_mtp_cache_mutation.py --single_prefix_branch`.

It avoids the old unreliable prefix-replay branch splitter by:

1. running target prefix once through token0,
2. copying target cache page 0 to scratch page 1,
3. running direct target token1,
4. restoring page 0 from scratch page 1,
5. optionally doing an MTP action,
6. running target token1 again from the same copied prefix state.

Important caveat: page 1 is only safe as a scratch snapshot. Running branch B directly from physical page 1 gave wrong logits. Distinct target caches cannot be copied under the current TP-loaded model because `Cache.copy_page` asserts against copying between distinct TP caches.

## Runtime used for all rows

Model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
```

Placement:

```text
GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
--tensor_p
reserve 16,16,5,2,2
```

Prompt/cache:

```text
prompt toks: 29
cache toks : 512
max_chunk  : 512
```

GPU/env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1
GLM_F9_NONSM120_TF32=1
```

These were correctness probes only. Prefill/decode speed is not relevant.

## Key logs and results

### 1. Explicit load/no-load matrix

Log:

```text
GLM/logs/glm_mtp_load_vs_none_20260707.log
```

Command shape:

```bash
for stage in none construct load; do
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
    --setup_stage $stage --single_prefix_branch
done
```

Results:

```text
none      : token0=334 token1=61789
construct : token0=334 token1=3851
load      : token0=334 token1=3851
```

Initial interpretation: something about enabling the MTP object path changed target output, but this still allocated a draft cache whenever `draft_model` existed.

### 2. Target helpers blind to draft model

Log:

```text
GLM/logs/glm_mtp_blind_load_20260707.log
```

Command shape:

```bash
for stage in construct load; do
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
    --setup_stage $stage --target_blind_to_draft --single_prefix_branch
done
```

Results:

```text
construct + target_blind : token0=334 token1=3851
load      + target_blind : token0=334 token1=3851
```

Interpretation: not caused by target helper passing draft verifier params, target hidden export, or draft-model reset plumbing.

### 3. Skip unused draft cache

Log:

```text
GLM/logs/glm_mtp_no_dcache_20260707.log
```

Command shape:

```bash
for stage in construct load; do
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
    --setup_stage $stage --target_blind_to_draft --skip_unused_draft_cache \
    --single_prefix_branch
done
```

Results:

```text
construct + target_blind + no_dcache : token0=334 token1=61789
load      + target_blind + no_dcache : token0=334 token1=61789
```

Interpretation: merely constructing or loading MTP weights is clean. Draft-cache allocation is the differentiator.

### 4. Defer draft-cache allocation until after model load but before prefix

Log:

```text
GLM/logs/glm_mtp_defer_dcache_20260707.log
```

Command shape:

```bash
for stage in construct load; do
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
    --setup_stage $stage --target_blind_to_draft --defer_draft_cache_alloc \
    --single_prefix_branch
done
```

Results:

```text
construct + defer_dcache : token0=334 token1=61789
load      + defer_dcache : token0=14364 token1=26582
```

Interpretation: with loaded MTP, allocating the draft cache after target/draft load but before target prefix can still perturb target prefix output.

### 5. Allocate loaded draft cache only after target token0

Log:

```text
GLM/logs/glm_mtp_prefix_dcache_20260707.log
```

Command:

```bash
GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --setup_stage load --target_blind_to_draft --defer_draft_cache_alloc \
  --defer_draft_cache_after_prefix --single_prefix_branch
```

Result:

```text
token0=334 token1=61789
branch token1 matched
max_logit_diff=0
```

Interpretation: allocating the draft cache after target token0 does not perturb target token1. The bad boundary is before/during target prefix setup.

## What has been ruled out

Do not spend more time on these unless new evidence contradicts the above:

- MTP weight loading by itself.
- MTP object construction by itself.
- MTP block forward immediate side effects.
- Borrowed target `lm_head.prepare_for_device()`.
- Borrowed target `lm_head.forward()`.
- CUDA argmax vs CPU argmax as the first cause.
- Target hidden export / draft verifier params.
- Later generator symptoms before fixing this allocation issue.

Earlier immediate-action logs also passed from copied-prefix state:

```text
GLM/logs/glm_mtp_single_prefix_none3_20260707.log
GLM/logs/glm_mtp_single_prefix_nosample_20260707.log
GLM/logs/glm_mtp_single_prefix_prepare_20260707.log
GLM/logs/glm_mtp_single_prefix_forward_20260707.log
GLM/logs/glm_mtp_single_prefix_argmax_20260707.log
GLM/logs/glm_mtp_single_prefix_full_20260707.log
```

## Recommended next steps

### Step 1: Inspect target prefix/prefill uninitialized-buffer sensitivity

The graph-off probe stayed bad, so do **not** focus first on CUDA graph capture. Focus on GLM target prefix/prefill code that allocates or reuses static tensors, especially `torch.empty` outputs that may be read before fully written. The strongest current hypothesis is stale allocator/free-block contents affecting target prefill.

Likely areas to inspect first:

- `exllamav3/modules/mla.py` GLM MLA/indexer/prefill temporary buffers (`torch.empty`, static score/out buffers, top-k/select buffers).
- Any target prefix path where output tensors are partially filled by custom kernels.
- Static tensor caches/reuse keyed by shape/device where stale data could survive model/draft setup changes.

### Step 2: Probe exact allocator/free-block trigger

Already done: a retained dummy allocation of 88 MiB on `cuda:0` with no draft cache stayed clean, while `Cache(draft_model, ...)` followed by `torch.cuda.empty_cache()` cleaned. If continuing allocator probes, try poisoning/freeing tensors of specific sizes before target prefix rather than only retaining live allocations, because the symptom looks like stale free-block contents rather than capacity pressure.

### Step 3: Treat `empty_cache()` as a diagnostic/temporary mitigation only

`torch.cuda.empty_cache()` after draft-cache construction and before target prefix cleaned both graph-off and graph-on deferred-load cases. `empty_cache()` after draft_model.load() alone did not. This is useful as a diagnostic or temporary mitigation candidate, but it does not explain the stale-buffer dependency and should not be the final correctness story.

### Step 4: Inspect target prefix/prefill buffers

Focus on GLM MLA/indexer/prefill graph code that allocates or reuses static tensors, especially `torch.empty` buffers that may be read before fully written. The current symptoms look like allocator-order-sensitive static buffer or CUDA graph capture state, not MTP math.

## Non-goals

- Do not run 16k/32k benchmarks for this.
- Do not promote MTP speed or acceptance rate.
- Do not remove `mtp_force_reject`.
- Do not chase full generator divergence until the draft-cache allocation perturbation is fixed.
- Do not spend time on layer placement.

## Required logging

After every new probe, update:

```text
GLM/experiment_result.md
```

Record:

- exact env and command,
- model path and placement,
- whether draft cache was allocated and when,
- token0/token1 result,
- whether copied-prefix branch token1/logits matched,
- conclusion and next action.

## Final state

- No long-running MTP tmux sessions were left running in the previous session.
- `AGENTS.md` contains the blocker warning.
- Probe changes and experiment log updates were committed through `426a37a`.
