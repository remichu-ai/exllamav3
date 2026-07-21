# Handover - GLM MTP next debugging plan

**Date:** 2026-07-06 +08  
**Repo:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit:** `48a11fb Add GLM MTP setup isolation diagnostics`
**Status:** GLM MTP remains unsafe / not promotable. Keep
`exllamav3/architecture/glm5_moe_dsa_mtp.py` `caps["mtp_force_reject"] = True`.

## Current conclusion

The bug is **not explained by GLM's 576-wide latent cache shape**.

GLM latent MLA intentionally stores `[c_kv 512 | k_rope 64]` as a single
576-wide cache row. Direct target KV mutation is unlikely. The current blocker
is more basic: target-only replay is not stable in the latest setup, so MTP
setup/sampling attribution is not trustworthy until the target-only baseline is
recovered.

Most recent diagnostic result: simple target/draft aliasing of captured
`BC_LinearEXL3.xh` scratch pointers was **not** observed after draft load
(`target_draft_overlaps=0`). That weakens the direct shared-`xh` pointer theory,
but does not eliminate borrowed `lm_head`, CUDA/static state, or target replay
drift.

## Key commits from this debug pass

- `f83d2f9 Add GLM MTP replay stage split`
  - Added `--inject_mtp_no_sample` and
    `--sample_stage {full,prepare,forward,argmax,cpu_argmax}` to
    `GLM/probe_mtp_target_verify_replay.py`.
- `d0e3533 Add GLM MTP lm-head isolation flags`
  - Added `GLM_MTP_LMHEAD_RECONSTRUCT=1`,
    `GLM_MTP_LMHEAD_SYNC=1`, and `GLM_MTP_LMHEAD_DROP_GTC=1` around the
    borrowed target `lm_head` call in
    `exllamav3/architecture/glm5_moe_dsa_mtp.py`.
- `077ff2f Log GLM MTP GEMM fallback result`
  - Logged that disabling bsz1 GEMV does not fix the perturbation.
- `48a11fb Add GLM MTP setup isolation diagnostics`
  - Added `--draft_setup {none,construct,load,attach,verifier_params}`,
    `--setup_only`, `--drop_gtc_after_draft_setup`,
    `--sync_after_draft_setup`, effective env logging, and
    `--log_exl3_xh_ptrs` to `GLM/probe_mtp_target_verify_replay.py`.
  - Added debug binding `BC_LinearEXL3.xh_data_ptr()` in the extension and
    rebuilt the local `.so`.
  - Logged that target-only setup replay currently fails at step 0, invalidating
    the setup matrix until target-only replay is stable again.

## Evidence so far

### 1. Target-only replay can pass the known flip point

Known passing log:

```text
GLM/logs/glm_mtp_target_verify_replay2_20260706.log
```

It passes through step 11:

```text
step=11 mode=V in=9310 expected=90184 got=90184
```

This shows repeated single-token `glm_target_verify=True` calls are not
inherently wrong.

### 2. Full injected MTP replay previously reproduced the flip

Known failing log:

```text
GLM/logs/glm_mtp_target_verify_replay_inject_20260706.log
```

Failure:

```text
step=11 mode=V in=9310 expected=90184 got=11696
top=[11696, 90184, 7292, 4270, ...]
```

This means MTP-related work can perturb later target logits enough to swap close
top-1 ranks.

### 3. Raw MTP draft forward alone passed once

Log:

```text
GLM/logs/glm_mtp_target_verify_replay_nosample_20260706.log
```

Command shape:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --inject_mtp --inject_mtp_no_sample
```

Result: passed through step 11 and step 13:

```text
step=11 expected=90184 got=90184
step=13 expected=334 got=334
```

This made direct draft KV writes / raw `draft_model.forward()` less likely.

### 4. Fresh no-sample reruns later failed at step 0

Logs:

```text
GLM/logs/glm_mtp_target_verify_replay_nosample_20260706_stage_split.log
GLM/logs/glm_mtp_target_verify_replay_nosample2_20260706_stage_split.log
```

Failures happen **before any** `[replay_mtp]` line:

```text
step=00 expected=14364 got=334
```

This is important: setup alone can perturb target behavior once `--inject_mtp`
loads/attaches the draft model, before any MTP draft call. The next debug pass
should isolate load/attach/global-state effects before chasing later sampling
stages.

### 5. `GLM_MTP_LMHEAD_RECONSTRUCT=1` helped in the narrow cache-mutation probe

Log:

```text
GLM/logs/glm_mtp_lmhead_reconstruct_runtime_20260706.log
```

Command shape:

```bash
GLM_MTP_LMHEAD_RECONSTRUCT=1 \
GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 --mode draft
```

Result:

```text
[state] changed_entries=0
[draft] token0=14364 mtp_draft=220 sample_stage=sample_from_state token1_after_draft=26582
```

This supports a borrowed-`lm_head` EXL3 path / scratch-state suspect in the
narrow two-token case.

The replay version with reconstruct was non-diagnostic because it failed at
step 0 before MTP sampling:

```text
GLM/logs/glm_mtp_lmhead_reconstruct_probe_20260706.log
expected=14364 got=21989
```

### 6. Disabling bsz1 GEMV did not fix it

Log:

```text
GLM/logs/glm_mtp_lmhead_gemm_cache_mutation_20260706.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=0 \
GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 --mode draft
```

Result:

```text
[draft] token0=334 mtp_draft=3851 sample_stage=sample_from_state token1_after_draft=61789
```

This weakens the "GEMV kernel specifically" theory. It does **not** eliminate
EXL3 shared scratch/static state, because the GEMM fallback still uses
`BC_LinearEXL3` and its `xh` scratch from `g_tensor_cache`.

### 7. Latest setup-isolation attempt was invalidated by target-only drift

New log:

```text
GLM/logs/glm_mtp_setup_isolation_20260706.log
```

First case was target-only:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none
```

It failed immediately:

```text
step=00 mode=N in=198 expected=14364 got=334
top=[334, 10056, 14364, 565, 9109]
```

This means the setup matrix cannot yet answer whether `construct`, `load`,
`attach`, or `verifier_params` perturb the target, because the no-draft control
is already wrong.

A serial-prefill retry with `GLM_PREFILL_PIPELINE=0
GLM_PREFILL_PIPELINE_GRAPH=0` was started in:

```text
GLM/logs/glm_mtp_target_verify_replay_serial_baseline_20260706.log
```

It was stopped after not advancing past target load/topology output in a useful
time window. No replay conclusion from that run.

### 8. Captured EXL3 `xh` pointer overlap was not observed after draft load

The extension was rebuilt successfully:

```text
GLM/logs/glm_ext_rebuild_xhptr_20260706.log
```

Import check after rebuild:

```text
hasattr(ext.BC_LinearEXL3, "xh_data_ptr") == True
```

Setup-only pointer probe:

```text
GLM/logs/glm_mtp_xhptr_load_20260706.log
```

Command shape:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup load --setup_only --log_exl3_xh_ptrs
```

Result:

```text
[target load] 48.4s; devices=[4]
[draft load] 1.1s; devices=[]
[xh_ptrs] target_draft_overlaps=0
```

Conclusion: the simplest theory that target and draft `BC_LinearEXL3` objects
capture the exact same `xh` tensor pointer after draft load is not supported.
Keep the pointer tooling, but do not spend the next session on namespacing
scratch until target-only replay is stable again.

## Current suspect ranking

1. **Target-only replay instability**
   - Latest `--draft_setup none` failed at step 0.
   - Must recover a stable target-only replay before interpreting any MTP setup
     or sampling result.

2. **MTP load/attach setup side effects**
   - Fresh `--inject_mtp --inject_mtp_no_sample` can fail at step 0 before draft
     forward, but the latest target-only failure means attribution is currently
     blocked.
   - After target-only replay is stable, isolate model construction, draft load,
     attach, and verifier-param export with the new `--draft_setup` modes.

3. **EXL3 shared scratch/static state**
   - `LinearEXL3` allocates bsz1 scratch through `g_tensor_cache`.
   - `BC_LinearEXL3` captures an `xh` tensor at construction.
   - `g_tensor_cache` key is only device/shape/dtype/string, not module owner.
   - GEMV-off does not fix it, but both GEMV and GEMM paths still use shared
     scratch.
   - Direct target/draft captured-`xh` pointer overlap after draft load was not
     observed (`target_draft_overlaps=0`), so simple pointer aliasing is less
     likely.

4. **Borrowed target `lm_head` object**
   - GLM MTP samples by directly calling the target model's `lm_head`.
   - A shallow clone is not enough; a real isolation needs a fresh `LinearEXL3`
     inner / private scratch.

5. **CUDA stream/device/global state**
   - Python-level target cache fingerprints showed no mutation.
   - Async scratch reuse or current-device/stream state could still perturb
     low-level execution.

6. **Generator bookkeeping**
   - Runtime MTP still has accept/reject/cache-position risks, but the current
     step-0 replay failures happen before those paths. Debug setup first.

## Recommended next test: recover target-only replay

Do **not** start with MTP setup modes. First recover target-only replay:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none
```

Success criteria before doing any MTP attribution:

- Step 0 must be stable: `expected=14364 got=14364`.
- Step 11 must match the known flip point: `expected=90184 got=90184`.
- Record the effective `env        : ...` line from the probe log.

If step 0 still fails, isolate target replay drift only. Suggested one-change
tests:

1. Remove `GLM_F9_NONSM120_TF32=1`.
2. Set `GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0`.
3. Disable decode/indexer graphs for replay if needed:
   `GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0
   GLM_IDX_SCORE_GRAPH=0`.
4. If still unstable, try a dense/non-sparse prefill control only to establish
   whether the oracle sequence is still valid under the current code/env.

Only when target-only replay is stable should the setup matrix be rerun.

## Setup isolation probe now available

The following flags already exist in
`GLM/probe_mtp_target_verify_replay.py`:

```text
--draft_setup none              # target only
--draft_setup construct         # Model.from_config(component="mtp"), no load
--draft_setup load              # draft_model.load(...), no attach
--draft_setup attach            # load + attach_to(target), but do not pass verifier params
--draft_setup verifier_params   # load + attach + pass draft_verifier_params to target calls
--drop_gtc_after_draft_setup    # g_tensor_cache.drop_all() before target prefill
--sync_after_draft_setup        # torch.cuda.synchronize() all devices before target prefill
--setup_only                    # stop after setup; no prefill/replay
--log_exl3_xh_ptrs              # log BC_LinearEXL3.xh pointer summaries/overlaps
```

Important: keep `draft_model.forward()` disabled in this probe. We want to find
why step 0 changes before the first MTP injection, but only after the target-only
control passes.

Success criteria:

- Step 0 must be stable (`expected=14364 got=14364`) before interpreting later
  steps.
- If `construct` passes but `load` fails, draft load / EXL3 scratch construction
  is suspect.
- If `load` passes but `attach` fails, borrowed embedding/lm_head refs or attach
  side effects are suspect.
- If `attach` passes but `verifier_params` fails, hidden export params or target
  final RMSNorm export path is suspect.
- If `--drop_gtc_after_draft_setup` restores step 0, `g_tensor_cache` ownership
  is strongly implicated.

## Follow-up tests after setup is stable

Only after step 0 is stable again:

1. Rerun replay stage split:

```bash
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --inject_mtp --sample_stage prepare
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --inject_mtp --sample_stage forward
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --inject_mtp --sample_stage cpu_argmax
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --inject_mtp --sample_stage argmax
```

2. Test private scratch / namespaced `g_tensor_cache` for MTP modules.

3. Test a real private `lm_head` clone with fresh `LinearEXL3` inner and private
   scratch. Do not use a shallow clone sharing `inner`.

## Standard env for these probes

Use tmux and tee logs. Base env:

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

For GEMM fallback tests only, change `EXL3_GEMV_BSZ1=0` before model load.

## Do not do yet

- Do not remove `mtp_force_reject=True`.
- Do not promote any MTP speed number.
- Do not start multi-token MTP verifier work.
- Do not rerun broad speed sweeps. This is correctness isolation.
- Do not assume `EXL3_GEMV_BSZ1=0` eliminates shared EXL3 scratch. It does not.
