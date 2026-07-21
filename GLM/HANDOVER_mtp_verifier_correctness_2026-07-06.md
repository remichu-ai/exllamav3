# Handover — GLM-5.2 MTP target verifier correctness

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit at handover:** `cc974c2 Add GLM MTP target verifier probe`  
**Depends on:** `GLM/HANDOVER_mtp_runtime_2026-07-06.md`

## TL;DR

Do **not** re-enable active GLM MTP yet.

The MTP draft head can load, and the runtime currently guards it off, but the
target-only verifier invariant is broken under the current GLM sparse/latent
stack:

```text
target sequential decode != target verifier-window decode
```

The new probe `GLM/probe_mtp_target_verifier.py` reproduces the issue without
loading the MTP draft model. This means the immediate blocker is the target
verifier path itself, not MTP draft quality or acceptance rate.

## Current committed state

Commit `cc974c2` adds:

- `GLM/probe_mtp_target_verifier.py`
  - loads only the GLM target model
  - prefills `prompt[:-1]`
  - compares:
    - sequential target decode: `forward(prompt[-1])`, then `forward(accepted_token)`
    - verifier-window decode: `forward([prompt[-1], accepted_token])`
  - checks greedy IDs, top-k, and max absolute logit differences
  - contains a simulated reject + `MLA.rewind_speculative(1)` side-state check,
    but this section only runs if the verifier logits pass
- `GLM/experiment_result.md`
  - logs the failing verifier run and the blocked dense-prefill variant attempt

Untracked artifacts present after the run:

```text
GLM/logs/glm_mtp_probe_20260706.log
GLM/logs/glm_mtp_target_verifier_20260706.log
GLM/logs/glm_mtp_target_verifier_densepf_20260706.log
GLM/logs/nsys_f8_32k_gather_current.nsys-rep
GLM/logs/nsys_f8_32k_gather_current.sqlite
```

Leave unrelated profiler artifacts alone unless needed.

## What was verified

Static checks passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_target_verifier.py

git diff --check
```

The target-only verifier probe was run in tmux:

```text
session: glm-mtp-verifier-20260706
log: GLM/logs/glm_mtp_target_verifier_20260706.log
```

Representative command:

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
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512
```

Runtime/model:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
reserve: 16,16,5,2,2
cache: 512 tokens
prompt: 28 tokens
GPU mask: CUDA_VISIBLE_DEVICES=0,6,7,2,1
logical cuda: 0=RTX PRO 6000, 1=RTX PRO 6000, 2=RTX 5090, 3=RTX 4090, 4=RTX 3090
```

Observed result:

```text
sequential target:
  token0 = 565
  token1 = 26582
  top0 = [565, 14364, 13865, 334, 15680]
  top1 = [26582, 10864, 86748, 7036, 9604]

two-token verifier window:
  token0 = 14364
  token1 = 26582
  top0 = [14364, 565, 15680, 334, 13865]
  top1 = [26582, 10864, 86748, 18040, 9604]

max abs logit diff:
  diff0 = 2.97461
  diff1 = 1.4375

verdict:
  FAIL — verifier greedy mismatch: seq=(565, 26582), verifier=(14364, 26582)
```

Important nuance: token 1 matches greedily in this reproduction, but token 0
does not. Speculative verification is unsafe if any position in the target
verifier window can differ from sequential target decode.

## Why this blocks MTP

Speculative decode is only correctness-safe when the target verifier exactly
preserves greedy target behavior. MTP can propose any draft token, but the target
must be the source of truth. If the target's own verifier-window forward changes
the current token versus sequential decode, the verifier can falsely accept or
reject and silently diverge.

This failure occurs without loading the MTP draft component. Therefore:

- do not tune MTP acceptance rate
- do not report MTP speed
- do not remove `mtp_force_reject`
- do not enable active GLM MTP behind normal generator settings

## Most likely cause areas

Start with `GLM_DSA_PREFILL_GATHER=1`.

The verifier call is a `seqlen=2` target forward. In GLM latent MLA, `seqlen>1`
enters prefill-style logic, not the single-token decode path. With the current
fast stack, `GLM_DSA_PREFILL_GATHER=1` can make that tiny verifier window use the
sparse prefill-gather path. That path may not be semantically identical to two
single-token decode steps for current-token verification.

If gather-off still fails, inspect:

- `last_tokens_only` behavior around verifier windows
- RoPE `positions` / `position_ids` for `seqlen=2`
- `cache_seqlens` passed to the two-token target window
- DSA indexer K-cache append length and absolute positions
- whether `_glm_idx_kcache_len` advances by two in exactly the same logical rows
  as two sequential single-token forwards
- b12x extend/decode state mutation for short verifier windows
- side-cache reuse: `_glm_idx_cached_topk`, `_glm_gather_cached_topk`,
  `_glm_gather_cached_latent`

## Next session plan

### Follow-up result from 2026-07-06 10:21 +08

The proposed `GLM_DSA_PREFILL_GATHER=0` rerun was completed:

```text
session: glm-mtp-verifier-densepf-20260706b
log: GLM/logs/glm_mtp_target_verifier_densepf_20260706b.log
result: seq=(565, 26582), verifier=(565, 26582), diff0=2.54102, diff1=1.84375
```

So dense prefill-gather-off removed the greedy mismatch in that run, but the
two-token verifier window was still not logit-identical to two sequential
single-token target forwards.

`GLM/probe_mtp_target_verifier.py` now has `--diagnostic_variants`, which runs a
same-load matrix for the narrow verifier toggles. Diagnostic log:

```text
session: glm-mtp-verifier-diag2-20260706
log: GLM/logs/glm_mtp_target_verifier_diag2_20260706.log
```

Summary:

```text
env: greedy OK, diff0=5.7522, diff1=1.94141
explicit_pos: greedy FAIL, seq=(14364,10864), verifier=(565,8428)
densepf: greedy OK, diff0=3.19043, diff1=2.27344
densepf_explicit_pos: greedy FAIL, seq=(14364,10864), verifier=(565,8428)
densepf_no_decode_fp16: greedy FAIL at token 1, seq=(14364,10864), verifier=(14364,8428)
densepf_fp32_tail: greedy FAIL, seq=(14364,10864), verifier=(565,9604)
```

Default-path rerun after the probe edit:

```text
session: glm-mtp-verifier-default2-20260706
log: GLM/logs/glm_mtp_target_verifier_default2_20260706.log
result: seq=(14364, 5949), verifier=(14364, 5949), diff0=1.97168, diff1=1.53711
```

Conclusion update: `GLM_DSA_PREFILL_GATHER=0` is not enough. Explicit
`position_ids` is not a workaround for this path. The target-only verifier
invariant remains broken at the logit level in all tested two-token verifier
window cases, and greedy can still flip under nearby precision/position toggles.
Keep active GLM MTP disabled. The next practical implementation direction is a
GLM-specific verifier fallback that checks draft tokens through sequential
single-token target forwards, or an equivalent path that forces verifier
computation through the same `seqlen==1` target logic.

1. Treat the target verifier issue as broader than sparse prefill-gather.
   The `GLM_DSA_PREFILL_GATHER=0` rerun greedily matched in one run, but still
   failed logit identity. Diagnostic variants also produced greedy failures
   under nearby position/precision toggles.

2. Add the next narrow debug instrumentation to the probe, not the generator
   first.

   Useful additions:

   - print per-MLA `_glm_idx_kcache_len` after prefix, after sequential token 0,
     after sequential token 1, and after verifier window
   - optionally trace only a small layer subset first, such as layer 0, 27, 58,
     59, 68, 76, 77
   - compare hidden/logit deltas at the first layer boundary where sequential
     and verifier diverge
   - dump `params["positions"]`, `cache_seqlens`, and whether `dsa_topk` is
     populated for `seqlen=2`

3. Only after target-only verifier passes:

   - re-enable active GLM MTP behind a separate env/cap gate
   - start with `num_draft_tokens=1`
   - run tiny prompt, 8 generated tokens
   - then run one 16k quality-gated fast-iterate benchmark

## Suggested first command for the new session

Read context and verify repo state:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
sed -n '1,260p' GLM/HANDOVER_mtp_verifier_correctness_2026-07-06.md
sed -n '1,220p' GLM/HANDOVER_mtp_runtime_2026-07-06.md
git show --stat --oneline cc974c2
git status --short
```

Then run the diagnostic probe only if you need to reproduce the current failure
surface before adding deeper instrumentation:

```bash
mkdir -p GLM/logs
tmux new-session -d -s glm-mtp-verifier-diag-next 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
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
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 --diagnostic_variants \
2>&1 | tee GLM/logs/glm_mtp_target_verifier_diag_next.log'
```

Check progress:

```bash
tail -f GLM/logs/glm_mtp_target_verifier_densepf_20260706b.log
```

## Non-goals

- No MTP speed benchmarking.
- No acceptance-rate reporting.
- No broad context sweep.
- No placement changes.
- No active MTP unless the target-only verifier is token-identical first.
