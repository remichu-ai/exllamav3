# Handover - GLM MTP replay/cache debugging

**Date:** 2026-07-06 +08  
**Repo:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit before this handover:** `3102311 Add GLM MTP replay oracle diagnostics`  
**Status:** GLM MTP remains unsafe / not promotable. Keep
`exllamav3/architecture/glm5_moe_dsa_mtp.py` `caps["mtp_force_reject"] = True`.

## Current short version

The current blocker is **target-only replay instability**, not MTP draft forward
yet.

The replay probe can produce different target outputs before any MTP draft call.
The old hard-coded oracle is not a trustworthy baseline anymore because the
same prompt can follow several close-logit branches (`14364...`, `334...`,
`15680...`) depending on cache/model state. Even a same-process current oracle
can diverge from replay unless target cache contents and model-side state are
controlled.

Most likely there are two layered issues:

1. **Replay harness/cache lifecycle issue**
   - Same loaded model + multiple cache objects + model-level graph/static
     buffers can make oracle and replay disagree.
   - Zeroing target cache helps and produced one clean pass, so stale/unset
     cache rows or stale graph/static assumptions are involved.
2. **Real target-verify numerical/path mismatch**
   - With serial prefill and zeroed target cache, target-only replay got to the
     known close rank point and then normal decode vs `glm_target_verify=True`
     disagreed: normal oracle expected `11696`, target-verify returned `90184`.

Until target-only replay is repeatable, do **not** interpret MTP setup or
sampling attribution.

## Code added in the last pass

Commit:

```text
3102311 Add GLM MTP replay oracle diagnostics
```

Changed `GLM/probe_mtp_target_verify_replay.py`:

- `--oracle_mode {fixed,current}`
  - `fixed`: old hard-coded `BASELINE_CPUARGMAX_DEBUG40` behavior.
  - `current`: derive a same-process normal-greedy oracle before replay.
- `--zero_target_cache`
  - Zero target cache before oracle prefill and before replay prefill.
- `--skip_runtime_reset`
  - Skip the probe's post-setup `reset_glm_runtime_state()` for isolation.

Updated `GLM/experiment_result.md` with the diagnostic run matrix and results.

Static checks passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_target_verify_replay.py
git diff --check
```

## Important logs from the latest pass

### Fixed oracle is stale / invalid as a universal control

Log:

```text
GLM/logs/glm_mtp_target_verify_replay_targetonly_rerun_20260706.log
```

Command shape:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none
```

Result:

```text
step=00 expected=14364 got=334
```

Env variants still failed against the fixed oracle:

```text
GLM/logs/glm_mtp_target_replay_env_variants_20260706.log
```

Tested variants included:

- no `GLM_F9_NONSM120_TF32`
- `GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0`
- decode/indexer graphs off
- dense/non-sparse control

All still failed at step 0 against the fixed oracle.

### Same-process current oracle still drifts without cache control

Log:

```text
GLM/logs/glm_mtp_target_verify_replay_current_oracle_20260706.log
```

Command shape:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none --oracle_mode current
```

Result:

```text
[oracle] mode=current ids=[14364, 26582, 7036, ...]
step=00 expected=14364 got=334
```

No-reset variant:

```text
GLM/logs/glm_mtp_target_verify_replay_current_oracle_noreset_20260706.log
```

Result:

```text
[oracle] mode=current ids=[15680, 271, 565, ...]
step=00 expected=15680 got=14364
```

This means the loaded model can produce different oracle/replay outputs in the
same process even before MTP.

### Zeroing target cache can make target-only replay pass once

Log:

```text
GLM/logs/glm_mtp_target_verify_replay_current_oracle_zero_20260706.log
```

Command shape:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none --oracle_mode current --zero_target_cache
```

Result: passed through step 13.

Oracle:

```text
[334, 61789, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 55798]
```

Conclusion: stale/uninitialized cache contents or stale graph/static state are
real suspects.

### Setup matrix is still not interpretable

Log:

```text
GLM/logs/glm_mtp_setup_current_oracle_zero_20260706.log
```

Command shape:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup <none|construct|load|attach|verifier_params> \
  --oracle_mode current --zero_target_cache
```

Results:

- `draft_setup=construct` passed through step 13.
- `draft_setup=none` failed at step 1:

```text
expected=3851 got=61789
```

Because the no-draft control failed in the same matrix, failures in `load`,
`attach`, and `verifier_params` are not attributable yet.

### Serial prefill gives a cleaner target-verify mismatch

Log:

```text
GLM/logs/glm_mtp_target_verify_replay_current_oracle_zero_serialpf_20260706.log
```

Command shape:

```bash
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none --oracle_mode current --zero_target_cache
```

Result: passed through step 10, then failed at the known close rank point:

```text
step=11 mode=V in=9310 expected=11696 got=90184
top=[90184, 11696, 758, 3714, 7292]
```

This is probably a real normal-decode vs `glm_target_verify=True` path/math
difference once the earlier cache noise is reduced.

No-einsum-fp16 follow-up:

```text
GLM/logs/glm_mtp_target_verify_replay_serialpf_no_einsumfp16_20260706.log
```

It failed earlier at step 1, so it did not isolate whether
`GLM_MLA_DECODE_EINSUM_FP16` causes the step-11 swap.

## Current hypothesis

### Why cache reuse can break replay

The GLM model is not purely stateless between forwards. Optimized paths keep
state on model/modules, not only inside the explicit `Cache` object:

- CUDA graphs
- graph static input/output tensors
- b12x/indexer buffers
- latent/cache-position device scalars
- DSA top-k/indexer cached buffers
- EXL3 scratch from `g_tensor_cache`

The probe currently does roughly:

1. Load one target model.
2. Run prefill/decode to derive current oracle using one cache.
3. Reset some model state.
4. Run replay prefill/decode using another cache.

If a graph or static buffer captured pointers/assumptions from the oracle cache,
the replay can write/read stale memory even though Python params point at a new
cache. Also, if unused/future cache rows are not zero, any accidental read of
those rows can flip close logits.

The top logits in this probe are very close, so tiny differences flip top-1:

```text
14364 <-> 334
3851  <-> 61789
11696 <-> 90184
```

### Suspect ranking now

1. **Probe/model cache lifecycle**
   - Same loaded model + multiple cache objects is unsafe for this optimized
     stack until proven otherwise.
2. **F7 prefill graph/static cache identity**
   - Per-segment prefill graph attrs are keyed by segment/cs/shape and may
     capture cache pointers or cache-derived side state.
   - Disabling only `GLM_PREFILL_PIPELINE_GRAPH` did not fully fix replay, but
     graph/static state still needs auditing.
3. **Uninitialized/stale cache row reads**
   - `--zero_target_cache` changed behavior and produced one clean pass.
4. **Target-verify math/path difference**
   - Serial prefill got to the close `11696`/`90184` swap.
   - This should be isolated only after target replay is repeatable.
5. **MTP load/attach/lm_head side effects**
   - Still possible, but attribution is blocked until target-only control is
     stable.

## Recommended next session: no-cache / recompute isolation

Goal: prove whether the model is stable when not using KV-cache lifecycle or
model-side graph/static reuse.

Use tmux and logs for all runs.

### Test A - fresh process, full recompute per token

Implement or add a small probe that for each next token recomputes the full
prompt + accepted generated prefix from scratch and reads only the last-token
logits. No KV cache reuse across generated tokens.

Repeat 5-10 fresh processes.

Expected interpretation:

- Stable full-recompute output: weights/basic math are fine; cache or static
  replay lifecycle is implicated.
- Flipping full-recompute output: lower-level nondeterminism or ultra-close
  logits independent of KV cache.

Suggested script name:

```text
GLM/probe_mtp_target_recompute_oracle.py
```

Suggested output:

```text
[recompute] run=0 ids=[...]
[recompute] run=1 ids=[...]
[summary] unique_sequences=N
```

Use the same prompt as `GLM/probe_mtp_target_verify_replay.py`.

### Test B - fresh process, normal cached generation

Load a fresh model, create one cache, prefill once, generate normally. Repeat
5-10 fresh processes.

Interpretation:

```text
full recompute stable + fresh cached stable + same-model two-cache replay unstable
```

This strongly implicates same-model retained graph/static state across cache
objects.

### Test C - same process, one cache object only

Instead of oracle cache + replay cache, generate oracle and replay on the same
cache lifecycle if possible, or rebuild the target model between oracle and
replay. The current two-cache same-model design is likely part of the bug.

### Test D - then isolate target-verify math

Once target-only normal replay is repeatable, compare normal single-token decode
vs `glm_target_verify=True` at the same cache position around the known close
point:

```text
in=9310
normal top: expected branch around 11696/90184
verify top: expected branch around 90184/11696
```

Dump logit values for both IDs, not just top-k token IDs.

## Standard env for these probes

Base:

```bash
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
GLM_F9_NONSM120_TF32=1
```

For conservative target-only controls, also test:

```bash
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0
```

Model / placement:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -u <probe>.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_chunk 512 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
```

## Do not do yet

- Do not remove `mtp_force_reject=True`.
- Do not promote MTP speed numbers.
- Do not interpret `draft_setup=load/attach/verifier_params` until
  `draft_setup=none` passes repeatedly under the same probe mode.
- Do not chase MTP sampling/lm_head again until target-only replay is stable.
- Do not run broad performance sweeps; this is correctness isolation.

## Commit/log status at handover

Committed code/log-entry change:

```text
3102311 Add GLM MTP replay oracle diagnostics
```

This handover should be committed after creation. The many
`GLM/logs/glm_mtp_*_20260706.log` files are currently untracked diagnostic logs;
they were intentionally not committed in the previous pass.
