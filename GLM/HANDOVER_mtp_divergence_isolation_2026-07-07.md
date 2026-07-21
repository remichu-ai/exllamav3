# Handover - GLM-5.2 MTP divergence isolation

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit at handover:** `dc8cfeb Wire GLM MTP multi-token verifier path`

## Goal

Find the exact action in the GLM MTP path that first makes target-only greedy
decode diverge from target decode with MTP present.

The user question to answer precisely:

```text
If MTP is present but does not produce a draft token, does it affect target
activations? If divergence only appears later, which MTP action causes it?
```

Do not treat this as a speed task. Do not run a 16k benchmark. The only success
criterion is isolating the first divergent action with a short deterministic
probe.

## Current state

GLM MTP remains guarded:

```text
exllamav3/architecture/glm5_moe_dsa_mtp.py
caps["mtp_force_reject"] = True
```

Active MTP only runs under:

```text
GLM_MTP_DRAFT_ONLY_VERIFY=1
```

Commit `dc8cfeb` wires a multi-token sequential verifier path, but it is not
production-safe yet. Short full-model runtime probes with `num_draft_tokens=2`
still failed token identity:

- `GLM/logs/glm_mtp_multidraft2_runtime_20260707.log`
  - baseline target-only: `[334, 61789, 7036, 25, 10951, ...]`
  - target+MTP: `[334, 61789, 7036, 25, 73897, ...]`
  - diverged at generated token index 4
- `GLM/logs/glm_mtp_multidraft2_gtc_20260707.log`
  - tested an extra `g_tensor_cache.drop_all()` handoff workaround
  - made divergence worse, at generated token index 1
  - workaround was reverted before commit

This proves full generator integration diverges, but it does **not** prove the
MTP layer forward alone mutates target activations.

## Existing evidence

The most relevant probe is:

```text
GLM/probe_mtp_cache_mutation.py
```

It compares:

```text
A. target prefill -> target token0 -> target token1
B. target prefill -> target token0 -> MTP action -> target token1
```

Existing logs indicate:

### MTP layer forward only was clean

Log:

```text
GLM/logs/glm_mtp_cache_mutation_draft_nosample_20260706.log
```

Observed:

```text
[state] changed_entries=0
[draft] token0=334 mtp_draft=None token1_after_draft=3851
```

Interpretation: in that isolated run, MTP layer forward without sampling a draft
token did not change target-visible state.

### `lm_head.prepare` and `lm_head.forward` alone were clean in one split run

Log:

```text
GLM/logs/glm_mtp_lmhead_split_20260706.log
```

Observed:

```text
sample_stage=lm_head_prepare token1_after_draft=26582
sample_stage=lm_head_forward token1_after_draft=26582
```

Interpretation: target `lm_head` device move and forward did not by themselves
flip the next target token in that split run.

### CUDA argmax / full sampling was the first isolated bad stage

Same split log:

```text
sample_stage=argmax token1_after_draft=61789
sample_stage=sample_from_state token1_after_draft=61789
```

Interpretation: in that probe, producing a draft id via the CUDA argmax path was
the first stage that changed the next target token. CPU argmax avoided one
isolated flip in earlier logs, but full generator runtime still later diverged,
so this is not the whole story.

## Exact next test matrix

Run one focused staged matrix. Use the same prompt/model/placement for every row.
Each row should start from a fresh process if possible, or at minimum call the
probe's strong reset before each branch. Record the direct target-only token0
and token1 for each process.

Stages to test, in this order:

| stage | What runs between target token0 and target token1 | Expected if clean |
|---|---|---|
| `direct` | nothing | baseline token1 |
| `construct` | MTP model constructed, not loaded | same token1 |
| `load` | MTP model loaded, no attach/forward | same token1 |
| `attach` | MTP attached to target, no MTP forward | same token1 |
| `input` | MTP input fusion only if easy to expose | same token1 |
| `forward_no_sample` | full MTP layer forward, no lm_head/sample | same token1 |
| `lm_head_prepare` | MTP forward + target lm_head prepare only | same token1 |
| `lm_head_forward` | MTP forward + target lm_head forward, no argmax | same token1 |
| `cuda_argmax` | MTP forward + target lm_head forward + CUDA argmax | likely first bad |
| `cpu_argmax` | same logits, CPU argmax | should tell if CUDA argmax is special |
| `draft_cache_update` | write accepted/replaced MTP draft-cache row | same token1 |
| `target_verify_1` | one sequential target verify after accepted draft | same target oracle |
| `generator_depth1` | full generator with `num_draft_tokens=1` | must match target-only |
| `generator_depth2` | full generator with `num_draft_tokens=2` | must match target-only |

The priority is not to run every row blindly. Stop when a row first diverges,
then split that row further.

## Commands

Base env for all full-model MTP probes:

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

Run in tmux and log output:

```bash
mkdir -p GLM/logs /home/remichu/logs
tmux new-session -d -s glm-mtp-stage-matrix-20260707 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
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
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --mode both --sample_stage forward \
2>&1 | tee GLM/logs/glm_mtp_stage_matrix_20260707.log'
```

Then repeat only the key stage variable:

```bash
# MTP block only, no sampled draft id
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --mode draft --no_sample

# lm_head forward but no argmax
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --mode draft --sample_stage forward

# CUDA argmax
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --mode draft --sample_stage argmax

# CPU argmax
GLM_MTP_CPU_ARGMAX=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --mode draft --sample_stage cpu_argmax
```

If the split probe still says only CUDA argmax is bad, then run the full
generator with CPU argmax and debug tracing:

```bash
GLM_MTP_DRAFT_ONLY_VERIFY=1 GLM_MTP_CPU_ARGMAX=1 GLM_MTP_DEBUG=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_spec_decode.py --tensor_p --max_chunk 512 \
  --max_new_tokens 40 --num_draft_tokens 1
```

Then repeat with `--num_draft_tokens 2` only after depth 1 matches target-only.

## What to record

For every row, log:

- exact command and env deltas
- model path and placement
- `CUDA_VISIBLE_DEVICES`
- prompt length, cache size, max chunk, draft depth
- direct baseline token0/token1
- branch token0/token1
- whether `state changed_entries` is zero
- if divergent: first divergent token and top-5 if available
- whether divergence occurs before or after draft id production

Update `GLM/experiment_result.md` after each probe. Do not report MTP speed as
successful unless target token identity passes.

## Interpretation rules

- If `load` or `attach` diverges: MTP setup/export-state plumbing is mutating the
  target path.
- If `forward_no_sample` diverges: MTP layer forward itself has a side effect.
- If `lm_head_forward` diverges: borrowed target `lm_head` forward or its params
  are contaminating target runtime state.
- If only `cuda_argmax` diverges: avoid CUDA argmax in the MTP proposal path and
  inspect CUDA graph/static buffers/current stream/current device side effects.
- If isolated stages pass but generator fails: bug is in generator bookkeeping:
  draft-cache prompt initialization, draft-cache row replacement, target
  verify page/cache positions, accepted/rejected counters, or MTP hidden carry.

## Non-goals

- Do not remove `mtp_force_reject`.
- Do not route GLM through generic `[current, draft...]` verifier.
- Do not run placement experiments.
- Do not run 16k/32k benchmarks.
- Do not promote acceptance rate or speed while target token identity fails.

## Success criteria

Minimum useful outcome:

```text
First divergent MTP action is identified and logged.
```

Production promotion still requires:

```text
target-only greedy tokens == target+MTP tokens
```

for tiny generation first, then longer stress, then one 16k fast-iterate
benchmark with coherent generation.
