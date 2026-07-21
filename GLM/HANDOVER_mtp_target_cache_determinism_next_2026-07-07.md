# Handover - investigate GLM target cache/allocation determinism before MTP

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest relevant commit:** `7eab14d Add GLM target verifier identity probe`

## TL;DR

MTP remains disabled/force-rejected. The next session should **not** tune MTP speed or acceptance. Focus on the suspicious target-only behavior where adding/reordering pre-attached target caches can change the very first decoded token, e.g. `334 -> 14364`.

Some later divergences (`73897` vs `10951`) may simply be low-margin deterministic/numeric drift. That is less concerning. The key issue to investigate next is:

> Can target cache allocation/order or repeated cache replay perturb the target model enough to flip a high-confidence or early token, even without MTP loaded?

If yes, fix/explain that before touching active MTP.

## Current state

Production/normal generation still uses:

```bash
GLM_IDX_RECONSTRUCT=wq_b
```

Keep MTP guarded:

```python
mtp_force_reject=True
```

Do not treat MTP `accepted=` counters or acceptance rate as meaningful yet.

## New probe available

A target-only probe was added:

```text
GLM/probe_mtp_target_verifier_identity.py
```

It loads only the target model, pre-attaches caches before target load, then compares:

1. baseline ordinary sequential target greedy decode
2. replay with verifier-style single-token target forwards
3. optional replay without `glm_target_verify`
4. optional extra control cache replay

Useful flags:

```text
--replay_without_target_verify   # second phase uses normal target forward, not glm_target_verify
--control_replay                 # add a third target cache replay phase
--keep_going                     # continue past first mismatch
--explicit_position_ids          # set position_ids explicitly for prefill/decode
```

## Key logs from previous session

```text
GLM/logs/glm_mtp_target_verifier_identity_wqb_prealloc_20260707.log
GLM/logs/glm_mtp_target_verifier_identity_wqb_control_20260707.log
GLM/logs/glm_mtp_target_verifier_identity_wqb_normalreplay_20260707.log
GLM/logs/glm_mtp_target_verifier_identity_wqb_noeinsumfp16_20260707.log
```

## What was observed

### A. Probe cache construction got fixed

Manual cache allocation after target load caused:

```text
TypeError: 'NoneType' object does not support item assignment
exllamav3/modules/mla.py:_latent_write_paged(...)
k_cache[page, tok_off:tok_off + chunk, 0, :] = latent_new[q:q + chunk]
```

The probe now pre-attaches caches before target load, matching normal generator usage.

### B. Baseline clean path exists

With two pre-attached target caches, ordinary baseline can start clean:

```text
334, 61789, 7036, 25, ...
```

This matches the known clean target prefix.

### C. Low-margin later flips may be benign numeric/path drift

In one verifier replay run:

```text
step 4 input=25
expected=73897
got=10951
```

The top candidates were the same pair, swapped. This may just be low-margin argmax sensitivity from different math/cache/graph paths. Do not over-focus on this before quantifying margins.

### D. The suspicious issue: cache allocation/order can flip step 0

A `--control_replay` run added a third pre-attached target cache. Then even normal replay failed immediately:

```text
control_normal_replay step=00 in=198 expected=334 got=14364
```

This happened without loading/running MTP. This is the issue to investigate next.

A no-FP16-einsum run also failed at step 0:

```text
GLM_MLA_DECODE_EINSUM_FP16=0
verifier step=00 expected=334 got=14364
```

So simply disabling `GLM_MLA_DECODE_EINSUM_FP16` did not resolve the target-only instability.

## Hypothesis

There may be two different classes of mismatches:

1. **Low-margin numeric argmax flips**
   - Later token differences like `73897` vs `10951`.
   - Same top candidates; tiny margin likely.
   - Could be acceptable for generation quality but not for strict token identity.

2. **Target cache/allocation/state perturbation**
   - Early/step-0 flips like `334 -> 14364` when adding/reordering caches or changing allocation path.
   - More suspicious.
   - Could indicate cache selection, attached-cache lookup, allocator-address-sensitive packed EXL3 behavior, stale graph/static buffers, or side-cache state contamination.

The next session should distinguish these with logit margins/diffs, not just token IDs.

## Continued session findings (2026-07-07)

`GLM/probe_mtp_target_verifier_identity.py` now logs per-step top-10 logits, top-1/top-2 margins, candidate logits, and baseline-vs-replay `max/mean/RMS` logit diffs. It also has `--one_cache_replay`, `--zero_cache_before_replay`, and `--log_all_diffs`.

Key target-only results (MTP still not loaded):

- Two-cache normal replay with graphs on reproduced a step-0 clean/bad split: baseline `334`, replay `14364`; this is a large logit-path change (`max_abs_diff=11.160`, `mean_abs_diff=1.425`, `rms_abs_diff=1.815`, top10 overlap `3`), not low-margin drift.
- Graphs off (`GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0 GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0`) removed the step-0 token flip in the two-cache normal replay. Remaining mismatch was the known later low-margin `73897`/`10951` class.
- Isolating graph families points most strongly at the segmented prefill pipeline graph:
  - decode/indexer graphs off, `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1`: baseline itself took the bad `14364` path and replay matched it.
  - decode/indexer graphs off, `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0`: baseline and replay stayed on the clean `334` path.

Logs:

```text
GLM/logs/glm_mtp_cache_determinism_onecache_normal_20260707.log
GLM/logs/glm_mtp_cache_determinism_twocache_normal_20260707.log
GLM/logs/glm_mtp_cache_determinism_threecache_control_20260707.log
GLM/logs/glm_mtp_cache_determinism_twocache_normal_graphoff_20260707.log
GLM/logs/glm_mtp_cache_determinism_twocache_prefillgraph_only_20260707.log
GLM/logs/glm_mtp_cache_determinism_twocache_prefillpipe_nograph_20260707.log
```

Updated conclusion: chase segmented prefill graph/static-buffer/cache-address assumptions before MTP. The step-0 issue is not a verifier/MTP acceptance issue.

## MTP retest with prefill pipeline graph off (2026-07-07)

Tested the hoped-for compromise config:

```text
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=0
GLM_B12X_DECODE_GRAPH=0
GLM_IDX_DECODE_GRAPH=0
GLM_IDX_SCORE_GRAPH=0
```

Result: **not sufficient to enable MTP**.

- A single direct target run with MTP loaded/attached and draft cache preallocated before target load was clean once: `334 -> 61789`.
- But repeated target-only prefix checks in the same process remained unstable even when target was blind to draft verifier params:
  - `(334, 61789)`
  - `(14364, 26582)`
  - `(334, 3851)`
- Same instability also appeared with draft verifier params exported.
- Copied-prefix branch with preallocated draft cache showed inserted MTP draft forward did not further mutate an already-bad branch (`token1_match=True`, `max_logit_diff=0`), but that does not clear MTP because the prefix had already landed on `14364`.
- True defer-until-after-token0 attempt (`--defer_draft_cache_alloc --defer_draft_cache_after_prefix`) kept target prefix clean (`334 -> 61789`) but crashed on MTP forward because the deferred draft cache had no materialized tensors (`NoneType` k_cache assignment).

Logs:

```text
GLM/logs/glm_mtp_graph0_precache_direct_20260707.log
GLM/logs/glm_mtp_graph0_attach_prefix_repeats_blind_20260707.log
GLM/logs/glm_mtp_graph0_attach_prefix_repeats_verifierparams_20260707.log
GLM/logs/glm_mtp_graph0_singleprefix_draft_forward_20260707.log
GLM/logs/glm_mtp_graph0_singleprefix_defer_after_prefix_draft_forward_corrected_20260707.log
```

Updated conclusion: prefill pipeline graph-off is a useful target-only control, but the original MTP/draft-cache allocation blocker remains. Do not enable/promote MTP yet.

## Probe improvements completed

`GLM/probe_mtp_target_verifier_identity.py` now emits the requested numerical evidence:

- baseline/replay top-10 IDs and values
- top-1/top-2 margin for each path
- candidate logits for the union of flipped/top-10 IDs
- max/mean/RMS logit diff and top-10 overlap at every mismatch or every step with `--log_all_diffs`

Use the same classification rule going forward: high-overlap tiny-margin flips are numeric drift; broad low-overlap diffs are target cache/path bugs.

## Suggested experiments, in order

Status: one-cache, two-cache, and three-cache controls have been run; their logs are listed above. Future work should continue at experiment 4 unless new evidence requires repeating 1-3.

### 1. One-cache determinism replay

Goal: prove a single cache can be reset/replayed deterministically in one process.

Modify/add mode to use **one target cache** only:

1. prefill prompt
2. decode baseline tokens and store logits/top-k/margins
3. reset model runtime state and either zero/rewind same cache or allocate a fresh cache in the exact same slot
4. replay the same accepted prefix through normal target forward
5. compare logits/margins, not only token IDs

If one-cache replay fails at step 0 with large diff, MTP is irrelevant; target runtime reset/cache reuse is broken.

### 2. Two-cache generator-equivalent replay

Goal: reproduce normal Generator baseline vs second target-only cache without verifier flags.

Use exactly two pre-attached caches, not three. Compare:

- cache A normal baseline
- cache B normal replay, accepted-prefix forced to baseline tokens

Run with `--replay_without_target_verify --keep_going` and add numeric logit diffs.

### 3. Cache count/order sweep, but only minimal cases

Do not run broad sweeps. Test only:

```text
1 cache
2 caches
3 caches
```

Record whether first-token top-1 changes and whether the top-1 margin is tiny.

### 4. Draft-cache allocation timing/materialization (current priority)

The target-only graph issue and the MTP cache-allocation issue are now separated:

- `GLM_PREFILL_PIPELINE_GRAPH=0` improves target-only replay and avoids the segmented-prefill-graph step-0 flip.
- It does **not** make preallocated MTP draft cache safe; repeated target prefix runs still alternate between `334 -> 61789`, `334 -> 3851`, and `14364 -> 26582`.

Next checks should focus on draft-cache allocation/materialization:

- why `Cache(draft_model, ...)` before target prefix perturbs target allocator/runtime state even when target is blind to draft params
- how to allocate/materialize draft cache after target token0 without `k_cache is None`
- whether draft cache needs a different construction path after `draft_model.attach_to(model)`
- whether a draft-cache warmup/materialization step can be delayed until after target prefix without touching target state

Use `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0` as the temporary correctness-control config, but do **not** declare MTP usable until the preallocated draft-cache repeat test is stable.

### 5. Packed EXL3/address sensitivity check

Keep `GLM_IDX_RECONSTRUCT=wq_b`. If large step-0 diffs remain, suspect another packed EXL3 small-row/address-sensitive path or cache address assumption.

Consider testing additional narrow reconstruct flags only if already supported, but do **not** globally force reconstruct or change runtime kernels just to reduce low-margin drift.

## Exact base command

Run in tmux and log output. Example:

```bash
mkdir -p GLM/logs
tmux new-session -d -s glm-mtp-cache-det 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
GLM_IDX_RECONSTRUCT=wq_b GLM_MTP_DEBUG=1 \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_target_verifier_identity.py \
  --tensor_p --max_new_tokens 8 --max_chunk 512 --keep_going \
2>&1 | tee GLM/logs/glm_mtp_cache_determinism_next.log'
```

For normal replay without verifier flag:

```bash
... GLM/probe_mtp_target_verifier_identity.py \
  --tensor_p --max_new_tokens 8 --max_chunk 512 \
  --replay_without_target_verify --keep_going
```

For the suspicious extra-cache case:

```bash
... GLM/probe_mtp_target_verifier_identity.py \
  --tensor_p --max_new_tokens 8 --max_chunk 512 \
  --control_replay --keep_going
```

## Success criteria for this stage

Before going back to draft-only or active MTP:

1. Explain whether `334 -> 14364` is low-margin drift or a real large logit/path change.
2. Prove normal target replay is deterministic enough under generator-equivalent cache setup.
3. Decide whether strict token identity is a valid MTP gate, or whether low-margin flips need a separate tolerance policy.
4. Only then re-run draft-only verifier with `num_draft_tokens=1`.

## Do not do yet

- Do not benchmark MTP speed.
- Do not tune MTP acceptance rate.
- Do not promote active MTP.
- Do not disable `GLM_IDX_RECONSTRUCT=wq_b`.
- Do not chase later `73897`/`10951` low-margin flips until step-0/cache-count behavior is quantified.
