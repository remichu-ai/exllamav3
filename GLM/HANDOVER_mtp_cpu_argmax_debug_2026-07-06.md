# Handover - GLM-5.2 MTP CPU-argmax / reset debug

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Status:** MTP runtime is still **not correct / not promotable**.

Keep:

```text
exllamav3/architecture/glm5_moe_dsa_mtp.py
caps["mtp_force_reject"] = True
```

`GLM_MTP_DRAFT_ONLY_VERIFY=1` and `GLM_MTP_CPU_ARGMAX=1` are debugging flags
only. Do not enable GLM MTP for serving yet.

## What Changed In This Session

Code/debug changes:

- `GLM/probe_mtp_cache_mutation.py`
  - reset now drops `g_tensor_cache`
  - added `--sample_stage {prepare,forward,argmax,cpu_argmax,full}`
  - can split MTP draft block, target `lm_head.prepare_for_device`,
    `lm_head.forward`, CUDA argmax, CPU argmax, and existing full sampling.
- `GLM/probe_mtp_spec_decode.py`
  - reset now drops `g_tensor_cache`.
- `exllamav3/architecture/glm5_moe_dsa_mtp.py`
  - added env-gated `GLM_MTP_CPU_ARGMAX=1`, which copies one-row draft logits to
    CPU and runs argmax there.
- `exllamav3/generator/job.py`
  - prompt prefill no longer applies draft verifier params when MTP is
    force-rejected. For GLM draft-only debugging, target hidden export is only
    needed on the target decode step, not prompt prefill.

Static checks passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_cache_mutation.py \
  GLM/probe_mtp_spec_decode.py \
  exllamav3/architecture/glm5_moe_dsa_mtp.py \
  exllamav3/generator/job.py
git diff --check
```

## Important Results

All runs used model
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`,
placement `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`, `--tensor_p`,
reserve `16,16,5,2,2`, cache `512`, prompt length `29`, completed-rig mask
`CUDA_VISIBLE_DEVICES=0,6,7,2,1`, and the current fast-stack GLM env.

### 1. `lm_head.prepare` and `lm_head.forward` are clean in isolation

Log: `GLM/logs/glm_mtp_lmhead_split_20260706.log`

- `--sample_stage prepare`: target token stayed `26582`.
- `--sample_stage forward`: target token stayed `26582`.
- `--sample_stage argmax`: target token flipped to the bad branch.
- `--sample_stage full`: also bad.
- `EXL3_GEMV_BSZ1=0` did not fix full sampling.

Conclusion: the ordinary target `lm_head` device transfer and forward math are
not enough to poison the next target step. The CUDA argmax/sampling path is the
first isolated bad operation.

### 2. Same-process probe reset needed `g_tensor_cache.drop_all()`

Log: `GLM/logs/glm_mtp_lmhead_both_20260706.log`

Before dropping `g_tensor_cache`, even `--mode both --no_sample` failed:

```text
direct token0=14364 token1=26582
draft token0=21989 token1_after_draft=279
```

After adding `g_tensor_cache.drop_all()` to the reset:

Log: `GLM/logs/glm_mtp_lmhead_both_resetgtc_20260706.log`

```text
direct token0=334 token1=61789
draft  token0=334 token1_after_draft=61789
token0_match=True token1_match=True
max_logit_diff=2.84375
```

Conclusion: same-process probes were partly contaminated by global tensor-cache
state. The stronger reset makes token comparisons stable, but not logit-identical.

### 3. CPU argmax avoids the isolated next-target-token flip

Log: `GLM/logs/glm_mtp_lmhead_both_cpuargmax_20260706.log`

```text
direct token0=334 token1=61789
draft  token0=334 mtp_draft=42 sample_stage=cpu_argmax token1_after_draft=61789
token0_match=True token1_match=True
max_logit_diff=2.82031
```

Conclusion: avoiding the CUDA argmax kernel preserves target top-1 in the
isolated branch probe. This is a useful clue and maybe a temporary workaround,
but it is not sufficient for runtime MTP correctness.

### 4. Runtime generator still fails with CPU argmax

Log before prompt-prefill gate:
`GLM/logs/glm_mtp_draftonly_cpuargmax40_resetgtc_20260706.log`

Result: diverged at token 0.

Then prompt prefill was gated so force-rejected MTP no longer injects verifier
params during prompt prefill.

Log after prompt-prefill gate:
`GLM/logs/glm_mtp_draftonly_cpuargmax40_prefillgate_20260706.log`

```text
baseline: tokens=38 prefill=1.101s decode=26.32 tok/s
mtp     : tokens=38 prefill=0.213s decode=26.69 tok/s accepted=14 rejected=8 acc_rate=0.636
[compare] diverged_at=4
baseline prefix=[334, 61789, 7036, 25, 1019, 8326, 22105, 46826, ...]
mtp prefix     =[334, 61789, 7036, 25, 73897, 2090, 315, 10951, ...]
```

Correctness: **FAIL**. First four tokens now match, but the runtime path still
diverges at token 4. The MTP speed numbers are diagnostic only and must not be
promoted.

## Current Best Understanding

The bug is not one single issue:

1. Same-process comparison reset was incomplete until `g_tensor_cache` was
   cleared.
2. CUDA argmax on MTP logits can perturb the next target decode in the isolation
   probe.
3. CPU argmax avoids that isolated perturbation.
4. Runtime MTP still diverges after a few tokens, so there is likely another
   generator/cache/bookkeeping issue after first accepted/rejected draft cycles.

The runtime divergence after prompt-prefill gate starts at token 4, not token 0.
That means the first target step and early draft-only loop are closer, but not
correct.

## Best Next Steps

1. Run `GLM_MTP_DEBUG=1 GLM_MTP_CPU_ARGMAX=1` on the final prefill-gated 40-token
   probe and inspect accept/reject sequence around generated token 4.
2. Add a targeted generator trace for:
   - `seq.kv_position`
   - first page `kv_position`
   - `job.mtp_last_hidden` shape/data pointer
   - `draft_cache` `cache_seqlens`
   - accepted/rejected counters
   before and after `iterate_draftmodel_mtp_gen`, `iterate_gen`, and
   `iterate_mtp_draft_only_verify_gen`.
3. Specifically verify rejection path semantics in draft-only mode. The current
   runtime shape runs:
   - draft from previous target hidden
   - target current token
   - compare draft to current
   - if accepted, verify only the draft token
   A mismatch around token 4 may mean a rejected draft still leaves draft cache,
   target hidden, or page position one step off.
4. Keep CPU argmax as a diagnostic workaround while debugging generator
   bookkeeping. Do not assume it is final; it produces different draft IDs than
   CUDA argmax in probes.

## Commands

Final failing runtime command shape:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MTP_DRAFT_ONLY_VERIFY=1 GLM_MTP_CPU_ARGMAX=1 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_spec_decode.py --tensor_p --max_chunk 512 \
  --max_new_tokens 40 --num_draft_tokens 1
```

Useful isolation command:

```bash
GLM_MTP_DRAFT_ONLY_VERIFY=1 GLM_MTP_CPU_ARGMAX=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --mode both --sample_stage cpu_argmax
```

