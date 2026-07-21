# Handover - GLM MTP target recompute/cache isolation

**Date:** 2026-07-06 +08  
**Repo:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit before this handover:** `e22efef Add GLM target recompute oracle probe`  
**Status:** GLM MTP remains unsafe / not promotable. Keep
`exllamav3/architecture/glm5_moe_dsa_mtp.py` `caps["mtp_force_reject"] = True`.

## Current short version

MTP is still blocked by target-only instability. The important new finding is
that instability is not limited to explicit KV-cache replay:

- same-process full recompute can produce different greedy branches
- same-process cached generation is noisy with `EXL3_GEMV_BSZ1=1`
- cached generation improves for a short 4-token control with `EXL3_GEMV_BSZ1=0`
- two-cache target replay still fails even with `EXL3_GEMV_BSZ1=0`

This means there are likely two layers:

1. Same-process retained state or low-margin nondeterminism in target math.
2. Extra replay/cache lifecycle fragility when oracle and replay use different
   target `Cache` objects in one loaded model.

Do not interpret draft setup, MTP sampling, MTP lm_head, or verifier params until
target-only replay is repeatable.

## Code added in the last pass

Commit:

```text
e22efef Add GLM target recompute oracle probe
```

New file:

```text
GLM/probe_mtp_target_recompute_oracle.py
```

Modes:

- `--mode recompute`: for every generated token, recomputes full prompt plus
  accepted generated prefix with `attn_mode=flash_attn_nc`, then reads the
  last-token logits. No KV cache is reused across generated tokens.
- `--mode cached`: prefill once, then decode normally using one attached target
  cache object per repeat.

Important implementation notes:

- Cached-mode caches are created before `model.load()` because cache tensors are
  allocated by module `load_local()`.
- Token and top-k reporting now uses one CPU copy of last-token logits, so
  `got` and `top` come from the same vector.

Static checks passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_target_recompute_oracle.py
git diff --check
```

Experiment log updated:

```text
GLM/experiment_result.md
```

## Important logs from the latest pass

### Full recompute is unstable in one process

Log:

```text
GLM/logs/glm_mtp_target_recompute_oracle_serialpf_20260706.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=1 \
GLM/probe_mtp_target_recompute_oracle.py --tensor_p --max_chunk 512 \
  --mode recompute --num_tokens 14 --repeats 3
```

Result:

```text
[summary] unique_sequences=3
```

Branches included:

```text
[334, 3851, 66475, 10951, ...]
[334, 3851, 66475, 10951, ...] then diverged later
[334, 61789, 7036, 25, ...]
```

Interpretation: target instability is not only ordinary KV-cache reuse. Either
the no-cache path retains model-side state between repeats, or close-logit
nondeterminism exists below the explicit cache lifecycle.

### Cached generation is unstable with `EXL3_GEMV_BSZ1=1`

Log:

```text
GLM/logs/glm_mtp_target_cached_oracle_serialpf_zero_r2_20260706.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=1 \
GLM/probe_mtp_target_recompute_oracle.py --tensor_p --max_chunk 512 \
  --mode cached --num_tokens 14 --repeats 3 --zero_target_cache
```

Result:

```text
[summary] unique_sequences=2
```

Branches:

```text
[334, 61789, 7036, 25, ...]
[14364, 26582, 7036, 25, ...]
```

### Disabling `EXL3_GEMV_BSZ1` does not fix recompute

Log:

```text
GLM/logs/glm_mtp_target_recompute_oracle_nogemv_serialpf_20260706.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=0 \
GLM/probe_mtp_target_recompute_oracle.py --tensor_p --max_chunk 512 \
  --mode recompute --num_tokens 4 --repeats 3
```

Result:

```text
[summary] unique_sequences=2
[334, 61789, 7036, 25]
[334, 3851, 66475, 10951]
```

Interpretation: the custom bsz1 GEMV path is not the sole cause.

### Disabling `EXL3_GEMV_BSZ1` helps short cached control

Log:

```text
GLM/logs/glm_mtp_target_cached_oracle_nogemv_serialpf_zero_20260706.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=0 \
GLM/probe_mtp_target_recompute_oracle.py --tensor_p --max_chunk 512 \
  --mode cached --num_tokens 4 --repeats 3 --zero_target_cache
```

Result:

```text
[summary] unique_sequences=1
[334, 61789, 7036, 25]
```

Interpretation: `EXL3_GEMV_BSZ1=0` reduces cached-path noise, at least for the
short control. It is not enough to make two-cache replay safe.

### Target replay still fails with `EXL3_GEMV_BSZ1=0`

Log:

```text
GLM/logs/glm_mtp_target_verify_replay_current_oracle_zero_serialpf_nogemv_20260706.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=0 \
GLM/probe_mtp_target_verify_replay.py --tensor_p --max_chunk 512 \
  --draft_setup none --oracle_mode current --zero_target_cache
```

Result:

```text
[oracle] mode=current ids=[334, 3851, 66475, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 271, 334]
[replay] step=08 mode=N in=323 expected=13523 got=279 ok=False top=[279, 13523, 73897, 90184, 52531]
```

This is a target-only failure before any MTP draft call.

## Fresh-process sparse/dense matrix result

Log:

```text
GLM/logs/glm_mtp_target_fresh_process_matrix_20260706.log
```

Runner:

```text
GLM/run_mtp_fresh_process_matrix.sh
```

Command shape:

```bash
tmux new-session -d -s glm-mtp-fresh-matrix \
  'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
   ./GLM/run_mtp_fresh_process_matrix.sh 2>&1 | \
   tee -a /home/remichu/logs/glm-mtp-fresh-matrix.tmux.log'
```

All cases used one Python process per sequence (`--repeats 1`), 14 generated
tokens, `EXL3_GEMV_BSZ1=0`, serial prefill
(`GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0`), F7 tensor-p placement,
and the completed-rig mask `CUDA_VISIBLE_DEVICES=0,6,7,2,1`.

### Sparse recompute is unstable across fresh processes

`GLM_DSA_SPARSE=1`, b12x sparse extend/gather on, no KV cache reuse:

```text
run0 [334, 61789, 7036, 25, 73897, 2090, 315, 10951, ...]
run1 [14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, ...]
run2 [334, 61789, 7036, 25, 73897, 2090, 315, 10951, ...]
```

Interpretation: the sparse target drift is not only same-process retained state
or explicit KV-cache lifecycle. It can happen across fresh Python processes in
the no-cache full-recompute path.

### Sparse cached is even less stable

`GLM_DSA_SPARSE=1`, b12x sparse extend/gather on, cached prefill/decode with
zeroed cache:

```text
run0 [334, 61789, 7036, 25, 10951, 22105, 3714, 3700, ...]
run1 [334, 61789, 7036, 25, 1019, 8326, 22105, 46826, ...]
run2 [15680, 271, 565, 26582, 7036, 25, 90184, 315, ...]
```

Interpretation: sparse cached has both the early branch instability and extra
cache-path instability.

### Dense recompute mostly stabilizes the early branch

Dense control disabled DSA and b12x sparse paths:

```bash
GLM_MLA_B12X_LATENT=0
GLM_MLA_B12X_EXTEND=0
GLM_DSA_SPARSE=0
GLM_DSA_GATHER=0
GLM_DSA_PREFILL_GATHER=0
```

Fresh-process dense recompute:

```text
run0 [14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 271]
run1 [14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 90184, 271, 8326]
run2 [14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 271]
```

Interpretation: turning sparse off removes the early large branch flip in
full-recompute mode. Dense still flips at the known later `11696`/`90184`
branch. One dense recompute line reported `got=11696` while top-k listed
`90184` first, which is consistent with an exact or near tie and should be
confirmed with a logit-value dump.

### Dense cached can still branch early

Fresh-process dense cached:

```text
run0 [14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 90184, 271, 8326]
run1 [14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 90184, 271, 8326]
run2 [334, 61789, 7036, 25, 1019, 8326, 22105, 46826, 74309, 55604, 2550, 1576, 279, 2169]
```

Interpretation: cached inference has an additional instability independent of
DSA sparsity. Dense no-cache is much more stable than sparse no-cache, but dense
cached is not repeatable enough for MTP target replay.

## Current interpretation

MTP is still blocked by target-only instability. The issue is layered:

1. Sparse/DSA/b12x-extend inference contributes to early branch instability,
   including in no-cache full recompute and across fresh Python processes.
2. Dense no-cache inference mostly removes early branch flips but still has a
   later low-margin/tie branch around `11696` vs `90184`.
3. Cached inference has additional instability, because dense cached can still
   branch early with DSA and b12x sparse paths disabled.

Do not interpret draft setup, MTP sampling, MTP lm_head, or verifier params until
target-only dense cached and sparse recompute/cached behavior are understood.

## What has not been tested yet

These are the main remaining controls. Do not start with MTP draft setup.

1. Logit margin dump
   - dump actual logit values for branch pairs:
     - first token: `334` vs `14364` vs `15680`
     - second token after `334`: `61789` vs `3851`
     - cached replay: `279` vs `13523`
     - dense late branch: `90184` vs `11696`
   - current top-k lists show rank flips, and one dense recompute line shows
     `argmax`/`topk` ordering disagreement, but not margin size

2. Dense cached graph controls
   - rerun dense cached with decode/indexer graph envs disabled, despite DSA
     being off:
     - `GLM_B12X_DECODE_GRAPH=0`
     - `GLM_IDX_DECODE_GRAPH=0`
     - `GLM_IDX_SCORE_GRAPH=0`
   - if dense cached stabilizes, audit stale static graph/runtime state in the
     cache path

3. Broader fused-MoE/MLP controls
   - `EXL_BSM_DISABLE_BC=1`
   - maybe add a probe flag to pass `disable_gated_mlp_bc=True`
   - `EXL3_GEMV_BSZ1=0` only disables one piece; C++ bsz1 graph/fused paths can
     still be active

4. Fresh model between oracle and replay
   - derive oracle in one process
   - replay in a separate process
   - or rebuild target model between oracle and replay inside the harness
   - this directly tests same-loaded-model retained state

5. Single-GPU or reduced model control
   - if instability disappears on one GPU, suspect cross-device reductions,
     hidden transfers, or multi-GPU routing/broadcast
   - if instability remains, suspect kernels/state independent of placement

## Recommended next session

Do the logit-value/margin dump first. Then run dense cached with graph controls
disabled. Use tmux and logs.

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
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=0 \
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1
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
- Do not run draft setup matrix until target-only replay is repeatable.
- Do not chase MTP sampling/lm_head again yet.
- Do not run broad performance sweeps. This is correctness isolation.

## Commit/log status at handover

Previously committed before the fresh-process matrix:

```text
e22efef Add GLM target recompute oracle probe
```

This handover, `GLM/experiment_result.md`, and
`GLM/run_mtp_fresh_process_matrix.sh` should be committed after this update.
Diagnostic logs under `GLM/logs/glm_mtp_*_20260706.log` are untracked and
intentionally not committed.
