# GLM MTP late draft-cache materialization handover — 2026-07-07

## Short answer

Yes — after the latest probe, the active MTP blocker is now narrowed to one specific boundary:

> Late draft-cache tensor materialization immediately after target token0 can perturb the **first target decode with MTP verifier hidden export active**, flipping the clean target path from `334 -> 61789` to `334 -> 3851`.

The previous broader blocker (`Cache(draft_model, ...)` created late has `k_cache is None` and crashes MTP forward) is understood and has a probe-level fix: explicitly materialize the late cache layers on the already-loaded draft module devices.

2026-07-07 continuation update: a probe-level mitigation now looks promising. If the verifier-exported target hidden is copied into a **preallocated draft-device buffer** (`--target_hidden_capture prealloc_draft`) instead of creating/retaining a fresh post-token0 GPU clone, immediate draft-cache materialization stayed clean in two repeated runs: `334 -> 61789`, `changed_entries=0`, `max_logit_diff=0`. Treat this as a candidate direction only; it still needs generator-level implementation plus repeated target-only vs force-reject generation checks before promotion.

Generator follow-up: the strategy was wired into `Generator.capture_mtp_target_hidden()` behind env gates (`GLM_MTP_FORCE_REJECT_TARGET_HIDDEN=1`, `GLM_MTP_PREALLOC_TARGET_HIDDEN=1`) and `probe_mtp_spec_decode.py` can now run `--target_only` / force-reject MTP without allocating a draft cache. Result: not promotable. One MTP-only smoke was clean, but repeated fresh target-only vs force-reject pairs showed target-only nondeterminism too, so generator-level MTP comparisons are not a reliable pass signal yet. See the 2026-07-07 15:55 entry in `GLM/experiment_result.md`.

Do **not** promote MTP yet. Keep:

```text
mtp_force_reject=True
```

## Current code state

Latest commit from the current session:

```text
7a778d1 Add GLM MTP late draft cache materialization probe
```

Files changed:

- `GLM/probe_mtp_cache_mutation.py`
  - Added `materialize_loaded_cache(cache, label)`.
  - Added flags:
    - `--materialize_late_draft_cache`
    - `--materialize_late_draft_cache_after_direct`
- `GLM/experiment_result.md`
  - Added the 2026-07-07 late-materialization experiment entry.

## Guardrail runtime

Keep using this correctness-control runtime while debugging this boundary:

```bash
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=0
GLM_B12X_DECODE_GRAPH=0
GLM_IDX_DECODE_GRAPH=0
GLM_IDX_SCORE_GRAPH=0
GLM_IDX_RECONSTRUCT=wq_b
```

Reason: graph-off controls remove known segmented-prefill/decode graph confounders; remaining failures are more likely draft-cache allocation/materialization + target verifier export state interactions.

## Key result summary

All runs used:

- Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
- Placement: `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`
- `--tensor_p`
- Reserve: `16,16,5,2,2`
- Prompt tokens: `29`
- Cache tokens: `512`
- `--max_chunk 512`
- GPUs: `CUDA_VISIBLE_DEVICES=0,6,7,2,1`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### 1. Late draft cache starts empty

With:

```text
--defer_draft_cache_alloc --defer_draft_cache_after_prefix
```

The late cache object is created, but tensors are not materialized:

```text
[draft cache after target token0] tensors=0 bytes=0 mib=0.00 devices=[]
```

This explains the earlier crash:

```text
TypeError: 'NoneType' object does not support item assignment
```

at `_latent_write_paged(...)`, because `k_cache` was `None`.

### 2. Explicit materialization fixes the crash

With:

```text
--materialize_late_draft_cache
```

The helper allocates the already-attached draft cache layer on the loaded draft MLA device:

```text
[draft cache after target-token0 materialize] materialized_layers=1 missing_devices=[]
[draft cache after target-token0 materialize] tensors=2 bytes=1179648 mib=1.12 devices=['cuda:0']
```

MTP draft forward no longer crashes.

### 3. Immediate materialization can still perturb target token1

Command shape:

```bash
... GLM/probe_mtp_cache_mutation.py \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix \
  --materialize_late_draft_cache
```

Result:

```text
[branch] base token0=334; copied 29 cache rows page0->scratch page1
[branch direct] token0=334 token1=3851
[state] changed_entries=0
[branch mtp] token0=334 mtp_draft=None sample_stage=draft_forward token1_after_branch=3851
[compare] token1_match=True
[compare] max_logit_diff=0
```

Interpretation:

- MTP forward itself did not further mutate target state.
- The target was already on the bad token1 path after immediate draft-cache materialization.
- This is now the narrowed blocker.

Log:

```text
/home/remichu/logs/glm_mtp_defer_cache_materialize_20260707.log
```

### 4. If target is blind to verifier params, immediate materialization is clean

Command shape:

```bash
... GLM/probe_mtp_cache_mutation.py \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix \
  --target_blind_to_draft --materialize_late_draft_cache
```

Result:

```text
[branch direct] token0=334 token1=61789
[branch mtp] no MTP action; copied-cache target-only control
[compare] token1_match=True
[compare] max_logit_diff=0
```

Interpretation:

- The bad `3851` path appears coupled to the target verifier hidden-export path, not just draft-cache tensor allocation alone.

Log:

```text
/home/remichu/logs/glm_mtp_defer_cache_materialize_immediate_blind_20260707.log
```

### 5. Materializing after a clean direct token1 branch is safe in this probe

Command shape:

```bash
... GLM/probe_mtp_cache_mutation.py \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix \
  --materialize_late_draft_cache \
  --materialize_late_draft_cache_after_direct
```

Result:

```text
[branch direct] token0=334 token1=61789
[draft cache after direct-token1 materialize] materialized_layers=1 missing_devices=[]
[draft cache after direct-token1 materialize] tensors=2 bytes=1179648 mib=1.12 devices=['cuda:0']
[state] changed_entries=0
[branch mtp] token0=334 mtp_draft=None sample_stage=draft_forward token1_after_branch=61789
[compare] token1_match=True
[compare] max_logit_diff=0
```

Interpretation:

- Draft-cache materialization after the first clean target decode does not mutate target state in this probe.
- MTP forward after this also does not mutate target state.
- This is not directly usable as a generator solution unless the generator has a safe equivalent point that does not require throwing away a real token.

Log:

```text
/home/remichu/logs/glm_mtp_defer_cache_materialize_after_direct_mtp_20260707.log
```

## Exact env block used

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=0 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1 GLM_IDX_RECONSTRUCT=wq_b
```

Base command:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_cache_mutation.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
```

## Suggested next experiments

Focus only on the immediate post-token0 materialization + verifier-export boundary.

### A. Determine whether verifier export must be primed before materialization

Try adding a probe mode that performs a target forward with verifier export enabled before materialization, but without committing it to the branch under test. Possible variants:

1. Run target token0 with verifier export enabled, then materialize, then replay token1.
2. Run a dummy one-token target verifier-export forward on scratch cache/page, materialize, restore target cache/page, then run real token1.
3. Explicitly clear/drop `params["target_hidden"]` or any exported hidden state after token0 and before materialization.

Success criterion:

```text
token0=334
direct token1=61789
MTP branch token1_after_branch=61789
changed_entries=0
max_logit_diff=0 or tiny bounded drift
```

### B. Check whether materialization perturbs global tensor cache / static buffers

Around `materialize_loaded_cache(...)`, try controlled calls such as:

- `g_tensor_cache.drop_all()` if already imported/available in the probe.
- CUDA synchronize before/after materialization.
- Re-run with `--drop_gtc` if the existing probe flag covers the relevant point.

Goal: determine whether the `3851` flip is allocator/static-buffer/tensor-cache related.

### C. Check whether allocation device matters

Current late draft cache materializes one MLA cache layer on `cuda:0`.

Try forcing/simulating materialization on a different point only if the code supports it cleanly. Do not refactor broad cache placement yet.

Goal: determine whether `cuda:0` allocation itself perturbs the target verifier path or whether any CUDA allocation at that boundary does.

### D. Repeat stability after any proposed fix

Once a candidate fix keeps the immediate materialization path clean, run repeated single-process checks. The target prefix must not alternate among:

```text
334 -> 61789
334 -> 3851
14364 -> 26582
```

## Stop conditions

Stop and report before MTP promotion if any persist:

- immediate late draft-cache materialization still flips token1 to `3851`
- target prefix flips to `14364`
- MTP draft forward mutates target cache/module state
- deferred/materialized force-reject generation differs from target-only generation

## Reporting requirements

After each probe, update `GLM/experiment_result.md` with:

- exact command/env
- model path
- GPU/device settings
- cache size/prompt tokens/max chunk
- correctness result (`token0`, `token1`, MTP draft token/stage if any)
- whether draft cache tensors were materialized
- conclusion/next action

No prefill/decode throughput is required for these correctness-only probes, but explicitly state that no speed was measured.
