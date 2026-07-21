# Handover - GLM MTP prefill pipeline fix DONE; next = promote + decode measurement

**Date:** 2026-07-09 +08
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-mtp-allocator-fix`
**Latest commits:**
- `693ba26 GLM MTP: route target prefill through F7 wavefront pipeline (GLM_MTP_PREFILL_PIPELINE=1)`
- `b86d308 Add GLM_MTP_PREFILL_PROFILE prefill wall breakdown`
**Supersedes:** `HANDOVER_mtp_next_after_tvgraph_2026-07-09.md` Steps 2-3.

## TL;DR

The MTP prefill TTFT regression is **fixed**. The previous handover thought the
draft-head prompt prefill was the problem ("serialized after target prefill,
halves throughput"). Profiling proved that wrong and found the real cause.

**Measured 16k D2 natural-text:**

| metric | MTP before (sequential) | MTP after (pipeline) | baseline (no MTP) |
|---|---:|---:|---:|
| prefill tok/s | 625.8 | **1501.2** | 1374.0 |
| TTFT | 26.18s | **10.91s** | 11.92s |
| decode tok/s | 26.18 | 30.00 | 23.54 (same-run) |
| acceptance | 0.532 | 0.628 | - |
| generation | coherent | coherent | coherent |

MTP prefill **+140% (2.4x)**, TTFT **-58%**, now faster than the non-MTP baseline.
The fix is opt-in (`GLM_MTP_PREFILL_PIPELINE=1`, default off).

## What was actually wrong (the diagnosis)

Profiled with `GLM_MTP_PREFILL_PROFILE=1` (commit `b86d308`):

- MTP prefill wall @16k = 26.18s. Split: **target forward 99.2%**, **draft-head
  prefill 0.8% (203ms)**, other 0.0%.
- The draft head is one MoE layer (~1/78 of the target). It is NOT the problem.
  Do not pursue "overlap/defer the draft head" (the old handover Step 3) — it is
  capped at 0.8%.
- The target forward is slow because `_try_prefill_pipeline` returned `False`
  when `generator.mtp_draft`, so MTP never used the F7 wavefront chunk-overlap.
  Baseline-sequential (`GLM_PREFILL_PIPELINE=0`) = 27.66s vs baseline-pipeline =
  12.14s -> the wavefront overlap is worth ~2.3x. `model.forward(last_tokens_only=1)`
  is NOT slower than `model.prefill()` per chunk (MTP 26.18s <= baseline-seq 27.66s).

## The fix (`GLM_MTP_PREFILL_PIPELINE=1`, commit `693ba26`)

Let MTP use the F7 wavefront pipeline, with the final LS segment running the full
epilog so the final RMSNorm captures the carry hidden:

- `exllamav3/generator/job.py _try_prefill_pipeline`: new `mtp_capture` gate
  (`GLM_MTP_PREFILL_PIPELINE=1 and mtp_draft and not mtp_force_reject`). When on,
  chunk params get `export_state_norm_keys` (from `draft_model.draft_verifier_params`)
  + `last_tokens_only=1`; after the pipeline, sync the final segment and run the
  cheap draft-head prefill per chunk with carry chaining (mirrors the sequential
  MTP path).
- `exllamav3/model/model_segmented.py`: `prefill_segmented_pipeline` /
  `_pipeline_run_ls_segment` take `mtp_capture`. When set, the final segment runs
  `forward_ls` (full epilog) instead of `prefill_ls` (early-stop), and the final
  segment is forced eager (CUDA graph can't capture the `export_states`
  list-append). Non-final segments keep their graphs.
- `exllamav3/model/model.py prefill_pipeline`: pass-through `mtp_capture`.

Baseline path is unchanged when the flag is off (the `seg.is_last and not
mtp_capture` branch still calls `prefill_ls`). `params["prefill"]` is ONLY used
for the MLP-skip optimization in `transformer.py`; it is not consumed by MLA/indexer
cache finalization, so switching the final segment to `forward_ls` does not change
cache writes.

See `GLM/MTP_PREFILL_PIPELINE_DESIGN_2026-07-09.md` and the 2026-07-09 entries in
`GLM/experiment_result.md`.

## Recommended next session

### 1. Re-gate at 32k/64k, then promote `GLM_MTP_PREFILL_PIPELINE=1`

The 16k gate passed. 32k/64k use lower reserve (`8,8,4,1.5,2`) and
`GLM_PREFILL_PIPELINE_GRAPH=0`; the final-segment eager run added here is
compatible, but those configs must be re-gated for coherence + prefill before the
flag is promoted into the fast-iterate env / AGENTS.md. Command template: the 16k
command below with `--lengths 32768` (and the 32k reserve + `GLM_PREFILL_PIPELINE_GRAPH=0`
+ `GLM_IDX_AMORTIZE=2` from the AGENTS.md 32k row), then 65536.

Success gate per length: prefill >= the corresponding non-MTP baseline row,
TTFT <= ~1.05x baseline, decode coherent, no OOB/repeats/NULs.

### 2. Dedicated decode + acceptance measurement

This fix only changes prompt-prefill scheduling; the decode/verify code path is
unchanged. Decode numbers are run-to-run variable (GLM target prefill
nondeterminism). Before claiming an MTP decode speedup, measure decode + per-position
acceptance (`a1`/`a2`) vs the production draft-only-verify baseline with enough
runs to separate signal from nondeterminism. The old handover Step 4 (per-position
acceptance) still applies once decode is the focus.

### 3. Only then consider promoting the TV-graph verify path

`GLM_MTP_TV_GRAPH=1` (the verify-path graph) is still NOT promoted on its own
merits (marginal decode gain, per the prior handover). The prefill fix is
independent of it and is the priority.

## Exact command template (16k gate, add `GLM_MTP_PREFILL_PIPELINE=1`)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MTP_PREFILL_PIPELINE=1 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1 GLM_MTP_TV_GRAPH=1 \
GLM_MTP_TV_GRAPH_KEY_CS=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text
```

## Logs

- Profile (MTP sequential, the diagnosis): `/home/remichu/logs/glm-mtp-prefill-profile-16k.log`
- Baseline-sequential isolation: `/home/remichu/logs/glm-baseline-seq-profile-16k.log`
- 2k smoke (pipeline fix, coherent): `/home/remichu/logs/glm-mtp-pipe-2k.log`
- 16k gate (pipeline fix, PASSED): `/home/remichu/logs/glm-mtp-pipe-16k.log`

## Worktree note

Unrelated dirty work exists from another session (3.0bpw topology study):
`exllamav3/conversion/allocation.py`, a pre-existing 3.0bpw topology entry near
the top of `GLM/experiment_result.md`, and many untracked GLM logs/docs. Do not
revert those. My MTP experiment entries are appended at the END of
`GLM/experiment_result.md` and are currently uncommitted (working tree) to avoid
bundling them with the parallel topology entry; commit them separately when
convenient.
