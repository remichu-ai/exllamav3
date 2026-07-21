# Handover - GLM MTP target replay instability

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest committed state:** `808bf34 Log GLM MTP replay instability probe`

## Why this handover exists

The previous handover asked:

```text
If MTP is present but does not produce a draft token, does it affect target
activations? If divergence only appears later, which MTP action causes it?
```

The short answer after this session:

```text
The current probe cannot answer the argmax/later-action boundary yet because
its target-only replay control is already unstable before any MTP setup or MTP
action.
```

Do **not** conclude that simply loading MTP causes the divergence. The strongest
new evidence points earlier: repeated target-only prefix replay/reset can change
the target token pair even with `--setup_stage none`.

## Code changes already committed

Commit `808bf34` changed only:

- `GLM/probe_mtp_cache_mutation.py`
- `GLM/experiment_result.md`

Probe additions:

- stronger branch reset in `run_prefix_to_token0()`:
  - sync before reset
  - reset target model
  - reset draft model when present
  - zero target cache
- `--prefix_repeats N`
  - repeatedly runs target prefix -> token0 -> token1 after reset
  - exits with code `4` if repeated token pairs are not identical
- `--setup_stage none|construct|load|attach`
  - `none`: no MTP object, no MTP load, no attach/export-state
  - `construct`: construct MTP model object only
  - `load`: construct and load MTP weights, no attach
  - `attach`: old behavior, load and attach MTP/export target hidden

`py_compile` passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile GLM/probe_mtp_cache_mutation.py
```

## Key logs from this session

New logs:

```text
GLM/logs/glm_mtp_stage_matrix_20260707.log
GLM/logs/glm_mtp_argmax_reset_20260707.log
GLM/logs/glm_mtp_prefix_repeat_20260707.log
GLM/logs/glm_mtp_setup_repeat_20260707.log
GLM/logs/glm_mtp_prefix_repeat_graphs_off_20260707.log
```

The experiment summary is also appended to:

```text
GLM/experiment_result.md
```

## Runtime used

Model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
```

Placement:

```text
GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
--tensor_p
```

GPU/env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1
GLM_F9_NONSM120_TF32=1
```

Probe settings:

```text
prompt toks: 29
cache toks : 512
max_chunk  : 512
reserve    : 16,16,5,2,2
```

This was not a benchmark. Prefill/decode tok/s are not relevant and were not
claimed.

## What passed

Fresh-process staged rows before draft-id production were clean within each
same-process A/B check:

```text
forward_no_sample:
  direct token0=334 token1=61789
  draft  token0=334 token1_after_draft=61789
  changed_entries=0

lm_head_prepare:
  direct token0=14364 token1=26582
  draft  token0=14364 token1_after_draft=26582
  changed_entries=0

lm_head_forward:
  direct token0=334 token1=61789
  draft  token0=334 token1_after_draft=61789
  changed_entries=0
```

Interpretation:

- MTP block forward alone did not mutate target-visible state in the isolated
  same-process check.
- Borrowed target `lm_head.prepare_for_device()` did not mutate target-visible
  state in the isolated same-process check.
- Borrowed target `lm_head.forward()` did not mutate target-visible state in
  the isolated same-process check.

## What failed

The CUDA/CPU argmax rows were invalid as MTP-action isolation rows because the
branch B prefix changed **before** the argmax action could be isolated.

After stronger reset:

```text
cuda_argmax:
  branch A token0=334 token1=61789
  branch B token0=14364 mtp_draft=3078 token1_after_draft=26582
  token0_match=False

cpu_argmax:
  branch A token0=334 token1=61789
  branch B token0=14364 mtp_draft=220 token1_after_draft=26582
  token0_match=False
```

This means branch B was already on a different target prefix state before the
MTP argmax operation. Do not attribute this to CUDA argmax or CPU argmax.

## Critical new finding

Target-only replay is unstable even without MTP setup.

Command shape:

```bash
... GLM/probe_mtp_cache_mutation.py \
  --tensor_p --max_chunk 512 \
  --setup_stage none \
  --prefix_repeats 6
```

Result from `GLM/logs/glm_mtp_setup_repeat_20260707.log`:

```text
--- target replay repeat check ---
[repeat 0] token0=334 token1=61789
[repeat 1] token0=14364 token1=26582
[repeat 2] token0=14364 token1=26582
[repeat 3] token0=334 token1=61789
[repeat 4] token0=334 token1=61789
[repeat 5] token0=334 token1=61789
[repeat] unique_pairs=[(334, 61789), (14364, 26582)]
```

`--setup_stage none` means:

- no MTP model object
- no MTP weights loaded
- no MTP attach
- no target hidden export-state params from MTP

Therefore, the observed flip is caused by target replay/reset behavior in the
probe/runtime configuration, not by loading MTP.

Graph-off did not stabilize it:

```bash
GLM_B12X_DECODE_GRAPH=0
GLM_IDX_DECODE_GRAPH=0
GLM_IDX_SCORE_GRAPH=0
GLM_PREFILL_PIPELINE=0
GLM_PREFILL_PIPELINE_GRAPH=0
```

Result from `GLM/logs/glm_mtp_prefix_repeat_graphs_off_20260707.log`:

```text
[repeat] unique_pairs=[(334, 3851), (334, 61789), (14364, 26582)]
```

## Current answer to Meo's question

Question:

```text
seems like the issue is not related to forward code but just by load the MTP itself right?
```

Answer:

```text
No. The current evidence does not show that loading MTP causes it. The target
path can already change predictions with --setup_stage none, before any MTP
object/load/attach/action exists.
```

Question:

```text
then by doing what, then the prediction is back to no mtp since u alrd test --setup_stage none
```

Answer:

```text
The prediction changes after the probe does target-only reset + cache zero +
prefix replay. That replay itself is unstable. It is not an MTP action.
```

## Important interpretation rules for the next session

- Do not claim CUDA argmax is the first divergent MTP action from the current
  logs. Earlier 2026-07-06 logs suggested that, but the new control invalidates
  that conclusion.
- Do not claim CPU argmax fixes or worsens anything from these rows; CPU argmax
  also started from a different branch-B prefix state.
- Do not claim MTP load/attach is the cause; `--setup_stage none` already fails.
- The clean forward/prepare/lm_head rows are still useful, but only as
  same-process A/B observations where the prefix happened to match.

## Recommended next step

Stop using "replay prefix twice" as the branch splitter.

Build a single-prefix branch probe:

1. Load target once.
2. Run target prefix once through token0.
3. Snapshot/copy the exact post-token0 target cache/state into two independent
   target caches.
4. Branch A: run direct target token1 from copied cache A.
5. Branch B: run the MTP action from the same prefix state, then run target
   token1 from copied cache B.
6. Compare token1/logits.

This makes the first divergent action meaningful because both branches start
from identical target prefix state.

Implementation hints:

- The existing `Cache.copy_page(target, from_page, to_page, num_tokens)` can
  copy page data for non-TP/segmented caches. For this run `model.loaded_tp` is
  false even with segmented placement, so copying between two target caches
  should be possible.
- Create two target caches before load or before branch execution:
  `cache_a`, `cache_b`.
- After the single prefix run into `cache_base`, copy all pages needed into
  `cache_a` and `cache_b`.
- Keep `cache_seqlens=prompt_len` for both branch token1 forwards.
- Also copy or recompute the `target_hidden` produced at token0 for MTP branch
  B. It should come from the single prefix run, not from branch replay.
- Synchronize before and after cache copy.

Suggested new probe option:

```text
--single_prefix_branch
```

Possible flow:

```text
base prefix -> token0 + target_hidden
copy base cache -> direct cache
copy base cache -> mtp cache
direct token1 on direct cache
MTP action on draft cache using target_hidden
target token1 on mtp cache
compare
```

## Commands to rerun the key controls

Target-only repeat, no MTP setup:

```bash
tmux new-session -d -s glm-mtp-setup-none-repeat \
  'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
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
     GLM/probe_mtp_cache_mutation.py \
       --tensor_p --max_chunk 512 --setup_stage none --prefix_repeats 6 \
   2>&1 | tee GLM/logs/glm_mtp_setup_none_repeat_rerun.log'
```

Clean forward-only row:

```bash
tmux new-session -d -s glm-mtp-forward-nosample \
  'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
   <same env as above> \
   /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
     GLM/probe_mtp_cache_mutation.py \
       --tensor_p --max_chunk 512 --mode both --no_sample \
   2>&1 | tee GLM/logs/glm_mtp_forward_nosample_rerun.log'
```

## Non-goals

- Do not run the 16k fast-iterate benchmark for this. This is not a speed task.
- Do not remove `mtp_force_reject`.
- Do not promote MTP generation speed or acceptance rate while target token
  identity is failing.
- Do not spend time on placement changes.

## Final state

- No MTP tmux sessions were left running at wrap-up.
- `GLM/probe_mtp_cache_mutation.py` and `GLM/experiment_result.md` are committed
  in `808bf34`.
- Many old `GLM/logs/*` files remain untracked; they were left untouched.
