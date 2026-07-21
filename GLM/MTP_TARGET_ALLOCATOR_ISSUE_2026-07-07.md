# GLM-5.2 MTP target allocator/cache perturbation issue

Date: 2026-07-07  
Repo/worktree: `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
Branch: `glm5.2-phase1`  
Relevant latest commits:

- `cb5b270 Gate GLM MTP force-reject hidden capture`
- `1a32cec Probe GLM MTP preallocated hidden capture`
- `b9d7cb5 Add GLM MTP late cache materialization handover`
- `7a778d1 Add GLM MTP late draft cache materialization probe`

This document is for the next coding agent. It summarizes the current GLM-5.2 MTP correctness blocker, what we have ruled out, what remains suspicious, and how to reproduce the issue in the current repo.

---

## Short version

GLM-5.2 MTP bring-up is blocked by a target-side correctness instability that appears when MTP-related CUDA allocations / target-hidden export / draft-cache materialization are present.

The clean expected first target tokens for the standard short prompt are:

```text
334 -> 61789
```

Bad/shifted paths observed include:

```text
334 -> 3851
14364 -> 26582
```

The strongest current conclusion is:

> This is not proven to be an MTP math bug. It is most likely an allocator/cache/static-buffer perturbation around MTP draft-cache allocation and/or verifier-exported target-hidden capture.

A narrow probe-level mitigation helped:

> Copying the verifier-exported target hidden into a preallocated draft-device buffer (`--target_hidden_capture prealloc_draft`) survived repeated immediate late draft-cache materialization probes.

But generator-level validation is **not** clean yet. It is env-gated and diagnostic-only.

---

## Important distinction: pure no-MTP vs target-only probe shape

Do **not** conflate these two cases:

### Pure no-MTP

Earlier narrow probes showed clean target behavior when MTP is not involved, or when MTP is constructed/loaded but no draft cache is allocated. The clean path is:

```text
334 -> 61789
```

So we have **not** established that pure no-MTP production generation is generally nondeterministic.

### `probe_mtp_spec_decode.py --target_only`

The current `--target_only` mode in `GLM/probe_mtp_spec_decode.py` is useful, but it is not a perfectly pure no-MTP executable shape. The script still constructs the draft model object before the early target-only return. It does not load/attach/use the MTP model in `--target_only`, but the process/script shape is not identical to a clean target-only generator that never instantiates a draft model.

A next agent should add a truly pure target-only repeat script that never constructs `draft_model` at all, then compare it against the MTP-shaped probes.

---

## Relevant source files

### Main probe

```text
GLM/probe_mtp_cache_mutation.py
```

Useful flags added recently:

- `--single_prefix_branch`
- `--defer_draft_cache_alloc`
- `--defer_draft_cache_after_prefix`
- `--materialize_late_draft_cache`
- `--target_hidden_capture {clone,cpu,none,prealloc_out,prealloc_draft}`
- `--skip_mtp_action`
- `--zero_cuda_empty_prefix`
- `--zero_cuda_empty_filter <substring>`

### Generator-level probe

```text
GLM/probe_mtp_spec_decode.py
```

Useful flags added recently:

- `--target_only`
- `--skip_baseline`
- `--defer_draft_cache_alloc`
- `--draft_only_verify`
- `--active_mtp`

The script now prints full generated token IDs for target/baseline/MTP runs.

### Generator changes currently env-gated

```text
exllamav3/generator/generator.py
exllamav3/generator/job.py
```

Relevant env gates:

```bash
GLM_MTP_FORCE_REJECT_TARGET_HIDDEN=1
GLM_MTP_PREALLOC_TARGET_HIDDEN=1
```

Without `GLM_MTP_FORCE_REJECT_TARGET_HIDDEN=1`, production force-rejected GLM MTP target-hidden export remains disabled/drop-draft behavior. This is intentional because generator-level validation has not passed.

---

## Reproduction environment

Use this base env for all commands below:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent \
GLM_MLA_B12X_LATENT=1 \
GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 \
GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=0 \
GLM_IDX_DECODE_GRAPH=0 \
GLM_IDX_SCORE_KERNEL=1 \
GLM_IDX_SCORE_GRAPH=0 \
GLM_DSA_GATHER=1 \
GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 \
GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1 \
GLM_IDX_RECONSTRUCT=wq_b
```

Model and placement:

```text
Model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
Placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
Reserve: 16,16,5,2,2
Tensor parallel: --tensor_p
Prompt tokens: 29
Cache tokens in these probes: 512
max_chunk: 512
```

Run long jobs in tmux and log to `/home/remichu/logs/`.

---

## Key reproduction commands

### 1. Narrow probe: clean if MTP action skipped and target-hidden retention disabled

This keeps the MTP-shaped setup but skips MTP action and does not retain the exported hidden clone.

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
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1 GLM_IDX_RECONSTRUCT=wq_b \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_cache_mutation.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix \
  --materialize_late_draft_cache \
  --skip_mtp_action --target_hidden_capture none
```

Observed log:

```text
/home/remichu/logs/glm_mtp_materialize_hidden_none_skip2_20260707.log
```

Expected/observed clean result:

```text
token0=334
direct token1=61789
MTP branch token1_after_branch=61789
max_logit_diff=0
```

---

### 2. Narrow probe: default fresh GPU clone remains allocation-sensitive

```bash
# same env as above
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_cache_mutation.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix \
  --materialize_late_draft_cache \
  --target_hidden_capture clone
```

Observed log:

```text
/home/remichu/logs/glm_mtp_materialize_hidden_clone_legacy_20260707.log
```

Observed bad/shifted path in one run:

```text
token0=14364
token1=26582
```

Nearby clone variants could land on clean `334 -> 61789`. Treat this as allocator-sensitive / Heisenbug-like, not deterministic proof of a fixed root cause.

---

### 3. Narrow probe: preallocated draft-device hidden buffer survived repeated immediate materialization

```bash
# same env as above
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_cache_mutation.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix \
  --materialize_late_draft_cache \
  --target_hidden_capture prealloc_draft
```

Observed logs:

```text
/home/remichu/logs/glm_mtp_materialize_hidden_prealloc_draft_20260707.log
/home/remichu/logs/glm_mtp_materialize_hidden_prealloc_draft_r2_20260707.log
```

Observed clean repeated result:

```text
[target hidden] preallocated capture buffer shape=(1, 1, 6144) device=cuda:0
[draft cache after target-token0 materialize] tensors=2 bytes=1179648 mib=1.12 devices=['cuda:0']
token0=334
direct token1=61789
MTP branch token1_after_branch=61789
changed_entries=0
max_logit_diff=0
```

This was the best narrow mitigation so far.

---

### 4. RMSNorm zero-empty control is too broad/invasive

Command suffix:

```bash
--zero_cuda_empty_prefix --zero_cuda_empty_filter rmsnorm
```

Observed log:

```text
/home/remichu/logs/glm_mtp_materialize_zeroempty_rmsnorm_20260707.log
```

Observed:

```text
zero empty site count=1257 site=exllamav3/modules/rmsnorm.py:101:forward:empty_like
token path shifted to 14364 -> 26582
```

Interpretation:

- This does **not** prove RMSNorm math is wrong.
- The monkeypatch zero-filled many RMSNorm allocations and inserted many extra CUDA operations, which is enough to perturb an allocator/timing-sensitive bug.
- A narrow RMSNorm kernel test is still needed if someone wants to rule it out: same input/weights, output buffer prefilled with different patterns, synchronize, compare outputs exactly.

---

### 5. Generator-level force-reject target-hidden export, no draft cache, env-gated smoke

This tests the generator path while skipping draft-cache allocation for force-reject target-only MTP.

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
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1 GLM_IDX_RECONSTRUCT=wq_b \
GLM_MTP_PREALLOC_TARGET_HIDDEN=1 \
GLM_MTP_FORCE_REJECT_TARGET_HIDDEN=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_spec_decode.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_new_tokens 16 --num_draft_tokens 1 \
  --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --defer_draft_cache_alloc --skip_baseline
```

Observed log:

```text
/home/remichu/logs/glm_mtp_force_reject_prealloc_envgate_smoke_20260707.log
```

Observed one clean smoke:

```text
[draft cache] skipped for force-reject target-only MTP
mtp_full=[334, 61789, 7036, 25, 73897, 2090, 315, 10951, 22105, 3714, 3700, 1212, 13523, 9310]
```

But this is **not enough** to promote.

---

### 6. Repeated fresh target-only vs force-reject pairs did not validate

Logged command output:

```text
/home/remichu/logs/glm_mtp_force_reject_prealloc_fresh_pairs_20260707.log
```

Representative observed outputs:

```text
Target run 1:
[334, 61789, 7036, 25, 73897, 2090, 315, 10951, 22105, 3714, 3700, 1212, 13523, 9310]

Force-reject run 1:
[14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 271]

Target run 2:
[14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 271]

Force-reject run 2:
[334, 61789, 7036, 25, 73897, 2090, 315, 10951, 22105, 3714, 3700, 1212, 13523, 9310]

Target run 3:
[334, 61789, 7036, 25, 1019, 8326, 22105, 46826, 74309, 55604, 2550, 1576, 279, 2169]

Force-reject run 3:
[334, 61789, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 55798]
```

This means the generator-level test is not currently a reliable correctness gate. The target-only probe shape itself is unstable across fresh runs, so force-reject comparisons cannot be trusted yet.

---

## CUDA atomics / nondeterminism hypothesis

The user correctly pointed out CUDA atomics can cause nondeterminism. This is plausible in GLM because the runtime uses sparse/indexer/MoE/attention kernels that may include reductions or atomics.

However, the observed first-token flips are large:

```text
334 vs 14364
61789 vs 26582
```

That magnitude is more suspicious of one of:

- stale/uninitialized output buffer
- CUDA allocator reuse changing buffer contents/layout
- static tensor cache reuse issue
- draft cache allocation perturbing target cache/static buffers
- CUDA graph/static workspace issue
- shape-dependent EXL3 packed-kernel drift amplified by cache state

Normal atomic floating-point nondeterminism usually creates small logit differences unless the top candidates are extremely close. So atomics are worth checking, but do not assume they are the root cause.

---

## What is likely **not** proven

### Not proven: RMSNorm is implemented incorrectly

The zero-empty RMSNorm test was too broad and perturbed many allocations. It is not a clean RMSNorm correctness test.

### Not proven: MTP draft forward math is wrong

The blocker can appear before meaningful active MTP acceptance. Force-reject/no-sample paths are enough to perturb target output.

### Not proven: pure no-MTP generation is unstable

The latest generator `--target_only` still runs inside an MTP probe script shape. A pure target-only no-draft-model repeat test is still needed.

---

## Best next actions

1. **Write a truly pure target-only repeat script**
   - Never construct `draft_model`.
   - Never import/build MTP architecture beyond normal target model load.
   - Run 10 fresh processes with identical env.
   - Record first 16 greedy token IDs.
   - This establishes whether the target runtime itself is stable.

2. **Compare against MTP-shaped target-only**
   - Same script but construct `draft_model` only, no attach/load/cache.
   - Then attach only.
   - Then load only.
   - Then export target-hidden only.
   - Then allocate draft cache.
   - One change per run family.

3. **Narrow RMSNorm test if desired**
   - Fixed input tensor and weight.
   - Prefill output buffer with zero vs random/nonzero patterns.
   - Call RMSNorm extension.
   - Synchronize and compare exact output.
   - This tests whether RMSNorm fully overwrites output.

4. **Allocator instrumentation**
   - Count/log CUDA allocations around:
     - target final norm export
     - target-hidden clone/copy
     - draft cache construction
     - first target decode after prefix
   - Test preallocating dummy buffers of identical size before/after target load.

5. **Keep MTP force-reject target-hidden export gated**
   - Do not promote active MTP or force-reject target-hidden export until repeated target-only determinism is understood.

---

## Experiment log entries to read

Read these in `GLM/experiment_result.md`:

- `2026-07-07 15:55 +08 — Generator-level GLM MTP force-reject target-hidden preallocation remains diagnostic; repeated checks did not validate`
- `2026-07-07 15:10 +08 — MTP late cache materialization: preallocated target-hidden buffer survives immediate materialization`
- Previous 2026-07-07 MTP cache allocation/deferred-cache entries above and below them.

Also read:

```text
GLM/HANDOVER_mtp_late_cache_materialization_next_2026-07-07.md
GLM/HANDOVER_mtp_draft_cache_allocation_blocker_2026-07-07.md
GLM/HANDOVER_mtp_target_replay_instability_2026-07-07.md
```

---

## Safety note

Current production/default behavior should remain conservative:

- GLM MTP has `mtp_force_reject=True`.
- Generator-level force-reject target-hidden export is disabled unless:

```bash
GLM_MTP_FORCE_REJECT_TARGET_HIDDEN=1
```

- Preallocated target-hidden capture is diagnostic and only relevant when the force-reject target-hidden path is enabled.

Do not promote MTP runtime or remove the env gate until repeated fresh-process pure target-only and MTP-shaped target-only tests are stable and documented.

---

## RESOLUTION (2026-07-07, branch `glm5.2-mtp-allocator-fix` off `glm5.2-phase1`)

**The premise of this issue is overturned.** The best-next-action #1 (write a
truly pure target-only repeat script) was completed and the result reframes the
entire blocker.

### Headline finding

The GLM-5.2 **target prefill is itself nondeterministic**, with NO MTP
involvement whatsoever. The `334 -> 61789` vs `334 -> 3851` vs `14364 -> 26582`
flips are the target's own prefill nondeterminism, NOT an MTP draft-cache
allocation bug.

### Evidence (full details in `GLM/experiment_result.md`, 2026-07-07 entry)

1. **Pure target-only, 8 fresh processes** (`GLM/probe_pure_target_repeat.py`,
   never constructs `draft_model`): token0 = {334 x7, 14364 x1}; token1 =
   {61789, 3851}. UNSTABLE. This alone answers the issue's central question.

2. **Bisection, 5 runs/family** (`GLM/run_target_determinism_bisect.sh`):
   - dense (`GLM_DSA_SPARSE=0`, no indexer): UNSTABLE (14364,334,334,14364,14364)
   - sparse (full guardrail stack): UNSTABLE (334,14364,334,14364,334)
   - recon (`GLM_IDX_RECONSTRUCT=wq_b`): UNSTABLE (334,334,14364,14364,334)

   => Nondeterminism is NOT in the DSA/indexer path. `GLM_IDX_RECONSTRUCT=wq_b`
   does NOT fix it; the handovers' "clean mitigation" was a lucky-sample artifact.

3. **Prefill vs decode localization** (`GLM/probe_prefill_vs_decode_determinism.py`):
   - Two token1 decodes from identical prefill state: `max|logitA-logitB| = 0`.
     DECODE is deterministic.
   - 8 prefill repeats (reset+zero+prefill, same process): token0 flips 334<->14364;
     `logit[334]` spread = **5.74 logits**, `logit[14364]` spread = **3.83 logits**.
     PREFILL is nondeterministic within a single process.

### Root cause (mechanism)

The prefill MoE path (`bsz >= f_threshold`) uses the fused `ext.exl3_moe` kernel
whose down-projection scatters each routed expert's output into the token hidden
state via `atomicAdd` on fp32 (`had_hf_r_128_d_inner`,
`exllamav3/exllamav3_ext/quant/hadamard_inner.cuh:404`, lines 455-458). With
`num_experts_per_tok=8`, up to 8 experts atomicAdd into the same fp32 output per
layer, in nondeterministic order, across 78 layers. The output buffer IS zeroed
(`torch.zeros_like`), so this is genuine atomic FP-order nondeterminism amplified
by depth — not an uninitialized-buffer bug. The bsz=1 decode path uses a
deterministic fixed-order reduce, which is why decode is exact.

### What this means for the MTP work

- The draft-cache-allocation perturbation is a **confounder**, not the cause.
  Allocating the draft cache before the prefix perturbs allocator state enough
  to sometimes draw a different atomic-order result from prefill; it does not
  itself corrupt the target.
- `GLM_IDX_RECONSTRUCT=wq_b` and the force-reject/prealloc-hidden workarounds are
  NOT meaningful correctness gates — single-shot "clean" results are lucky
  samples over a nondeterministic baseline.
- Do NOT promote active MTP until the prefill determinism story is settled, but
  the blocker has moved from "MTP draft-cache allocation" to "target prefill
  MoE atomic nondeterminism".

### Next actions (revised)

1. Decide whether the prefill MoE drift is acceptable for production. Both
   token0 paths (334 and 14364) produce coherent, non-degenerate continuations
   that share many tokens; the drift looks like benign (if large) FP
   nondeterminism rather than corruption. Check flip rate on longer/real prompts
   before deciding a fix is warranted.
2. If determinism is required, add a deterministic prefill MoE path (per-expert
   Python loop with `index_add_`, or a deterministic two-pass fp32 reduce) and
   gate it behind an env. The bsz=1 decode reduce is the model to follow.
3. Once a deterministic prefill exists (or the drift is accepted), re-run the
   MTP single-prefix probes — only then can force-reject vs target-only
   comparisons be trusted.
