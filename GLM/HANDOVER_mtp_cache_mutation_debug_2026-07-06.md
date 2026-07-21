# Handover - GLM-5.2 MTP cache/runtime mutation debug

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest relevant commit:** `e84b407 Diagnose GLM MTP draft-only stress failures`

## Current State

GLM MTP runtime is a **failure / not promotable** right now.

Keep this guard:

```text
exllamav3/architecture/glm5_moe_dsa_mtp.py
caps["mtp_force_reject"] = True
```

The env-gated runtime path still exists:

```text
GLM_MTP_DRAFT_ONLY_VERIFY=1
```

but it is only for debugging. Do not enable it for normal serving or claim it is
correct.

## Why This Handover Exists

The earlier short full-model smoke run passed:

```text
baseline: tokens=14 prefill=1.075s decode=22.53 tok/s
mtp     : tokens=14 prefill=0.212s decode=27.12 tok/s accepted=5 rejected=3 acc_rate=0.625
[compare] token-identical
```

Longer stress showed that pass was misleading.

Failures recorded after commit `e84b407`:

- `GLM/logs/glm_mtp_draftonly_stress128_20260706.log`
  - effective generated tokens compared: 126
  - MTP: accepted `46`, rejected `32`, acceptance `0.590`
  - failed at token 23
- `GLM/logs/glm_mtp_draftonly_debug40_reset_20260706.log`
  - stronger same-process reset + `GLM_MTP_DEBUG=1`
  - first token matched, failed at token 1
  - failure happened immediately after the first MTP draft call and **before any
    accepted draft-only verifier step**
- `GLM/logs/glm_mtp_draftonly_reset40_20260706.log`
  - same 40-token run without debug prints
  - failed at token 0 in that process
  - full token lists are in the log

Conclusion: this is not just accepted-draft page bookkeeping. The target greedy
path can change simply because `iterate_draftmodel_mtp_gen()` ran between two
target decode steps.

## Main Hypothesis

This could very plausibly be another cache/runtime-state contamination bug.

Suspects, in priority order:

1. Target-side cache or GLM MLA side state is being mutated while the MTP draft
   model runs.
2. Model-level CUDA graph/static state is being reused with the wrong cache
   object or stale addresses.
3. The draft model's use of borrowed target embedding/lm_head changes params,
   device state, stream ordering, or graph/static buffers used by the target.
4. Current CUDA device / stream context after `draft_model.forward()` affects
   the next target decode.
5. `params["export_states"]`, `draft_verifier_params`, or shared module params
   leak from draft path into target path.

## Existing Diagnostic Code

`e84b407` added:

- `GLM_MTP_DEBUG=1` in `exllamav3/generator/generator.py`
  - prints accept/reject/verifier token IDs
  - prints `new_tokens`, `seq.kv_position`, and page positions
- full baseline/MTP token lists on divergence in
  `GLM/probe_mtp_spec_decode.py`
- stronger `reset_glm_runtime_state(model)` for same-process baseline/MTP probe:
  - clears module-level GLM MLA/indexer/b12x graph/cache fields
  - clears model-level `_prefill_graph_seg_*` attrs
  - clears model-level `_ls_graph_*` attrs
  - clears `_segment_graph_active` / `_prefill_graph_active`

The stronger reset reduced one class of false same-process contamination, but it
did **not** make runtime MTP correct.

## Best Next Probe

Do not start by optimizing or adding multi-token verification.

Build a narrow state-isolation probe that proves whether `draft_model.forward()`
mutates target behavior.

Suggested shape:

```text
1. Load target model + MTP draft model exactly as current probe does.
2. Prefill prompt into target cache A.
3. Run target decode token 0 from cache A.
4. Snapshot all target-visible state after token 0:
   - target cache tensors/pages
   - seq/page positions
   - GLM MLA side state:
     _glm_idx_kcache, _glm_idx_kcache_len
     _glm_idx_cached_topk, _glm_gather_cached_*
     _b12x_cache, _b12x_idx
     _latent_contig_cache
     _decode_graph_T, _latent_graph_idx
   - model-level graph attrs:
     _ls_graph_*
     _prefill_graph_seg_*
   - torch current device and streams if practical
5. Branch A: run target token 1 directly.
6. Restore the snapshot.
7. Branch B: run only MTP draft forward from the same post-token-0 state,
   without accepting/verifying anything, then run target token 1.
8. Compare token/logits and diff target-visible state before/after the draft
   forward.
```

Expected useful result:

- If Branch A and Branch B differ, `draft_model.forward()` is contaminating
  target state. Then diff the snapshot to locate which field changed.
- If Branch A and Branch B match in the isolated probe, the bug is likely in
  generator sequencing/page/cache bookkeeping rather than raw MTP forward.

## What To Diff First

Focus on state that is not owned by the explicit `draft_cache`:

- target `CacheLayer_fp16.k/v` tensors for the target cache
- `seq.kv_position` and each page's `kv_position`
- target MLA append-only indexer cache:
  - `_glm_idx_kcache`
  - `_glm_idx_kcache_len`
- target b12x side cache:
  - `_b12x_cache`
  - `_b12x_idx`
- target latent/cache graph state:
  - `_latent_contig_cache`
  - `_decode_graph_T`
  - `_latent_graph_idx`
  - `_segment_graph_active`
- model-level graph attrs:
  - `_ls_graph_*`
  - `_prefill_graph_seg_*`
- `params` dictionaries passed through borrowed target modules, especially
  `export_states`, `export_state_norm_keys`, `cache`, `cache_seqlens`,
  `block_table`, and `target_hidden`

## Commands To Reproduce

Use tmux and logs.

Base env:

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
GLM_F9_NONSM120_TF32=1
```

Known failing probe:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_spec_decode.py --tensor_p --max_chunk 512 \
  --max_new_tokens 40 --num_draft_tokens 1
```

Debug version:

```bash
GLM_MTP_DEBUG=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_spec_decode.py --tensor_p --max_chunk 512 \
  --max_new_tokens 40 --num_draft_tokens 1
```

## Do Not Do

- Do not remove `mtp_force_reject=True`.
- Do not route GLM through generic `[current, draft]` verifier.
- Do not treat any MTP speed number as valid until token identity passes longer
  stress.
- Do not start multi-token draft-only verification until single-draft runtime is
  target-identical.
- Do not benchmark many configs. This is correctness debugging, not performance
  tuning.

## Files To Read First

```text
GLM/HANDOVER_mtp_cache_mutation_debug_2026-07-06.md
GLM/HANDOVER_mtp_draft_only_target_verify_2026-07-06.md
GLM/experiment_result.md
GLM/probe_mtp_spec_decode.py
exllamav3/generator/generator.py
exllamav3/modules/mla.py
exllamav3/architecture/glm5_moe_dsa_mtp.py
exllamav3/modules/arch_specific/glm5_moe_dsa_mtp.py
exllamav3/model/model_ls.py
exllamav3/model/model_segmented.py
```

## Update - 2026-07-06 16:00 +08

Added `GLM/probe_mtp_cache_mutation.py` and ran the narrow split probes.

Important result: the raw MTP block forward is not the thing that flips the
next target token. Borrowed target `lm_head` sampling is.

Probe command shape:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 --mode <mode>
```

Same base env/model/placement as above: full
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`,
`GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`, `--tensor_p`, reserve
`16,16,5,2,2`, cache `512`, prompt length `29`, completed-rig mask
`CUDA_VISIBLE_DEVICES=0,6,7,2,1`.

Key logs/results:

- `GLM/logs/glm_mtp_cache_mutation_draft_nosample_20260706.log`
  - `--mode draft --no_sample`
  - state diff before/after MTP block forward: `changed_entries=0`
  - `token0=334`, no MTP sampled token, `token1_after_draft=3851`
  - This matches the target-only baseline prefix in
    `GLM/logs/glm_mtp_draftonly_debug40_reset_20260706.log`
    (`baseline_full=[334, 3851, ...]`).
- `GLM/logs/glm_mtp_cache_mutation_draft_20260706.log`
  - `--mode draft`
  - state diff before/after sampled draft: `changed_entries=0`
  - `token0=334`, `mtp_draft=10056`, `token1_after_draft=61789`
  - This matches the bad MTP branch in
    `GLM/logs/glm_mtp_draftonly_debug40_reset_20260706.log`
    (`mtp_full=[334, 61789, ...]`).
- `--clean_sample_params`, `--drop_tensor_cache_after_sample`,
  `--sample_reconstruct`, and `--reset_target_after_sample` did **not** restore
  target token1. All sampled-lm-head variants still produced
  `token1_after_draft=61789` for the `token0=334` prefix.

Interpretation:

- Not explained by target KV cache mutation detected at page 0.
- Not explained by the tracked GLM MLA/b12x/indexer side-state attrs.
- Not fixed by clearing known target graph attrs after sampling.
- Not fixed by removing draft params from the sampled lm_head call.
- Not fixed by dropping `g_tensor_cache`.
- Not fixed by forcing EXL3 reconstruct for the sampled lm_head.

Current best hypothesis: running the borrowed target `lm_head` as a standalone
MTP sampler touches target-visible lower-level GPU/static state not covered by
the current Python-level fingerprints. The next target decode can then produce
the same bad second token seen in the generator-level MTP failure even though
the target cache fingerprint is unchanged.

Next probes:

1. Fingerprint target/lm_head weights and lower-level EXL3/extension static
   buffers before/after borrowed `lm_head` sampling.
2. Test a private/cloned lm_head path for MTP sampling so MTP never calls the
   target `lm_head` module between target decode steps.
3. Keep `mtp_force_reject=True`; do not promote GLM MTP runtime.
