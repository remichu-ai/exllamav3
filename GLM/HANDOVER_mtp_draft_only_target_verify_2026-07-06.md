# Handover - GLM-5.2 MTP draft-only runtime verifier

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest committed code at handover:** `7ae0169 Add GLM MTP draft-only runtime verifier`

## Goal

Continue GLM-5.2 MTP speculative decode bring-up safely.

Do **not** remove the GLM MTP architecture guard yet. The GLM MTP draft model
still has:

```text
exllamav3/architecture/glm5_moe_dsa_mtp.py
caps["mtp_force_reject"] = True
```

The runtime verifier is now reachable only with:

```text
GLM_MTP_DRAFT_ONLY_VERIFY=1
```

That env flag is intentionally explicit. Without it, GLM MTP stays disabled by
the force-reject guard.

## Current Status

Three relevant commits are now in the history:

- `428a1ab Add GLM explicit target verifier probe`
  - Added explicit `glm_target_verify` params and sequential depth-1 verifier
    oracle.
  - Passed exactly: `diff_current=0`, `diff_next=0`.
- `8657ecb Probe GLM draft-only target verify`
  - Added shape probes.
  - Proved old target-plus-draft shape remains unsafe.
  - Proved draft-only verifier shape is target-identical at depth 1.
- `7ae0169 Add GLM MTP draft-only runtime verifier`
  - Adds the first env-gated runtime GLM MTP verifier path in
    `exllamav3/generator/generator.py`.
  - Updates `GLM/probe_mtp_spec_decode.py` so same-process baseline/MTP
    comparisons reset GLM MLA graph/runtime side state and compare the same
    effective generation budget.
  - Logs the runtime result in `GLM/experiment_result.md`.

Worktree after this handover commit should have no tracked code changes. It may
still have untracked log artifacts under `GLM/logs/` plus old nsys files.

## Critical Finding

The old ExLlama speculative verifier shape is wrong for GLM:

```text
[current, draft]  # target-plus-draft seqlen=2 window
```

Even with explicit `glm_target_verify=True` and sparse prefill-gather disabled,
this shape is not target-identical. It produced logit diffs such as:

```text
diff_current=0.921875
diff_next=1.88672
first_bad_layer=58
```

Do **not** route GLM MTP through the generic:

```text
iterate_gen(draft_tokens)
job.get_input_ids_list(draft_tokens, ..., add_to_cache=True)
```

That constructs the unsafe `[current, draft...]` verifier window.

The safe shape is:

```text
1. Run/commit current target token into the target cache.
2. Run GLM MTP to draft the next token.
3. Verify only the drafted token from the post-current target-cache state.
```

This mirrors the important SGLang semantic point: target verify is a distinct
mode, and the current accepted token is not bundled with drafts as a generic
prefill chunk.

## Runtime Code Now Present

### `exllamav3/generator/generator.py`

New depth-1 env-gated path:

```text
GLM_MTP_DRAFT_ONLY_VERIFY=1
```

Behavior:

- Allows a GLM MTP draft model with `mtp_force_reject=True` to stay attached
  only when the env flag is set.
- Requires `num_draft_tokens == 1`.
- Runs normal target generation for the current token first.
- Compares the MTP draft token against that just-generated target token.
- If the draft matches, appends the draft token to page bookkeeping and verifies
  only that token with target params:

```python
params["glm_target_verify"] = True
params["glm_target_verify_num_tokens"] = 1
```

- Updates draft cache and `job.mtp_last_hidden` from target-exported hidden
  state.
- Does not make the unsafe target-plus-draft window reachable.

### `GLM/probe_mtp_spec_decode.py`

Important probe changes:

- `reset_glm_runtime_state(model)` clears GLM MLA graph/runtime side state
  between same-process baseline and MTP runs. Without this, the probe can
  falsely diverge at token 0 because module-side GLM state survives across
  different cache objects.
- Baseline generation uses the same effective token budget as speculative mode.
  Without this, baseline can emit one extra token and falsely fail the compare
  at the end.

## Passing Runtime Validation

Static checks:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  exllamav3/generator/generator.py GLM/probe_mtp_spec_decode.py
git diff --check
```

Both passed.

Passing runtime run:

```text
tmux: glm-mtp-draftonly-runtime3-20260706
log : GLM/logs/glm_mtp_draftonly_runtime3_20260706.log
```

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MTP_DRAFT_ONLY_VERIFY=1 \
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
  GLM/probe_mtp_spec_decode.py --tensor_p --max_chunk 512 \
  --max_new_tokens 16 --num_draft_tokens 1
```

Runtime/mode:

- Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
- Placement: `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`
- `--tensor_p`
- Reserve: `16,16,5,2,2`
- Cache: `512`
- Prompt tokens: `29`
- Effective generated tokens compared: `14`
- Visible logical devices:
  - cuda:0 = RTX PRO 6000 Blackwell
  - cuda:1 = RTX PRO 6000 Blackwell
  - cuda:2 = RTX 5090
  - cuda:3 = RTX 4090
  - cuda:4 = RTX 3090

Result:

```text
baseline: tokens=14 prefill=1.075s decode=22.53 tok/s
mtp     : tokens=14 prefill=0.212s decode=27.12 tok/s accepted=5 rejected=3 acc_rate=0.625
[compare] token-identical
```

Correctness conclusion:

```text
PASS: depth-1 GLM MTP draft-only runtime verifier matched target-only greedy
for this short full-model probe.
```

Do not promote the speed number. This was a correctness smoke run, not a
benchmark.

## Why MTP Is Not Fast Yet

The current path is a correctness fallback, not the final speed path.

Depth 1 has little opportunity to win. For accepted drafts the current runtime
effectively does:

```text
1. MTP draft forward
2. normal target forward for current token
3. target verifier forward for the draft token
4. draft-cache update work
```

So it avoids the unsafe verifier shape, but it does not yet provide the usual
speculative decoding advantage of verifying several drafted tokens in one target
window. With depth 1 and only `5/8 = 62.5%` accepted drafts in the probe, the
draft overhead can easily erase speed gains. Short 14-token runs also include
graph capture and scheduling noise.

Speed should not be optimized until correctness is stressed.

## Next Steps

## Update - 2026-07-06 15:20 +08

Longer stress found the short runtime pass was not robust.

New diagnostic commit/work in this continuation:

- `GLM_MTP_DEBUG=1` now prints draft-only accept/reject/verifier tokens and
  page positions from the env-gated runtime path.
- `GLM/probe_mtp_spec_decode.py` prints full token lists on divergence.
- The probe reset now clears model-level segmented CUDA graph attrs
  (`_prefill_graph_seg_*`, `_ls_graph_*`) and graph-active flags between
  same-process baseline and MTP runs. Module-level resets alone were not enough
  because model-level graphs can be captured against a different cache object.

New runs:

- `glm-mtp-draftonly-stress128-20260706`, log
  `GLM/logs/glm_mtp_draftonly_stress128_20260706.log`: 126-token effective
  run failed at token 23 (`accepted=46`, `rejected=32`, `acc_rate=0.590`).
- `glm-mtp-draftonly-debug40-reset-20260706`, log
  `GLM/logs/glm_mtp_draftonly_debug40_reset_20260706.log`: with debug prints
  and stronger reset, first token matched but divergence occurred at token 1,
  immediately after the first MTP draft call and before any accepted verifier
  step.
- `glm-mtp-draftonly-reset40-20260706`, log
  `GLM/logs/glm_mtp_draftonly_reset40_20260706.log`: same run without debug
  prints still failed, diverging at token 0 in that process. Full token lists
  are in the log.

Conclusion: the runtime path must remain experimental and guarded. The failure
is earlier than draft-only verifier bookkeeping: running
`iterate_draftmodel_mtp_gen()` between target decode steps can perturb the next
target-greedy token. Next debug should isolate shared target embedding/lm_head
use from the MTP draft, CUDA graph/static state, current-device/stream state,
and target-side cache/runtime state immediately after `draft_model.forward()`.

### 1. Stress depth-1 correctness first

Run longer correctness probes with `GLM_MTP_DRAFT_ONLY_VERIFY=1`:

- 64-128 generated tokens
- prompts likely to cause rejections
- prompts crossing EOS / max-token boundaries
- confirm `target-only greedy == MTP draft-only verifier` every time

If divergence appears, inspect:

- page bookkeeping after accepted draft-only verifier steps
- `seq.kv_position` and `page.kv_position`
- `job.mtp_last_hidden`
- GLM MLA side state after verify and after rejected drafts
- whether draft cache and target cache remain aligned

### 2. Add better counters/debug prints if needed

Useful temporary probe fields:

- accepted/rejected per step
- current target token
- MTP draft token
- verifier next token
- `seq.kv_position` before/after normal target step and verifier step
- `cache_seqlens` passed to verifier

Keep debug prints probe-gated, not always-on generator noise.

### 3. Only after depth-1 is robust, consider multi-token draft-only verify

The eventual speed path is not `[current, draft1, draft2]`.

It should be:

```text
1. current target token already committed
2. verifier input = [draft1, draft2, ...]
3. cache_seqlens starts from the post-current position
4. verifier mode stays explicit: glm_target_verify=True
```

This may still need additional MLA target-verify guarding because previous
probes only proved depth-1 draft-only identity.

### 4. Measure acceptance quality before serious optimization

If acceptance stays low with 4bpw MTP, speed will not improve much. Consider a
6bpw MTP quant only after the depth-1 runtime path is robust enough to make an
acceptance-rate comparison meaningful.

## Files To Read First In New Session

```text
GLM/HANDOVER_mtp_draft_only_target_verify_2026-07-06.md
GLM/experiment_result.md
GLM/probe_mtp_spec_decode.py
exllamav3/generator/generator.py
exllamav3/modules/mla.py
exllamav3/architecture/glm5_moe_dsa_mtp.py
```

## Do Not Do

- Do not remove `mtp_force_reject=True` yet.
- Do not use generic `iterate_gen(draft_tokens)` for GLM MTP.
- Do not treat the short probe speed as a promoted benchmark.
- Do not benchmark many configs. Follow the fast-iterate rule when performance
  work resumes.
