# Handover — GLM MTP Phase C: sparse target-verify graphing

**Date:** 2026-07-09 +08
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-mtp-allocator-fix`
**Start from commit:** `8e44b9c` (`GLM MTP: update sparse TV graph handover`);
main code lever is still `8d55676` (`GLM MTP: add grouped verify MoE batching`)
**Read first:** `GLM/PLAN_MTP_SPARSE_SPEED_WIN_2026-07-09.md`, especially §3 L1,
§4 Phase C, §6 validation commands, and §9 guardrails.

## TL;DR

Phase A measured the sparse generic MTP verifier. Phase B added a small guarded
host trim (`GLM_MTP_FAST_ACCEPT=1`) and rejected the naive L3 slot-flatten MoE
prototype.

**Update from Phase C attempt:** sparse TV graph capture selected and sped up
the isolated forced-sparse 4k verifier window (`58.5 ms`), but it failed the
generation quality gate. The graph-on 4k e2e run produced repetitive `750` /
`@-@` text, while the same graph-off forced-sparse control was coherent at
similar acceptance. Do not rerun the same outer sparse TV graph as a promotion
candidate. Sparse graph capture now requires the additional explicit diagnostic
override `GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1`;
`GLM_MTP_TV_GRAPH_SPARSE=1` alone is blocked and reports
`blocked_sparse_topk` in debug counters.

**Split-topk checkpoint:** testing the already-available split path
(`GLM_IDX_PREFILL_SCORE_KERNEL=1`, outer `GLM_MTP_TV_GRAPH=0`) kept top-k eager
and restored coherent generation, but did not recover graph speed: forced-sparse
4k D2 isolated window was `80.6 ms` and e2e MTP was `24.51 tok/s` vs baseline
`24.83 tok/s`. A later local custom graph-capturable top-k kernel
(`GLM_IDX_TOPK_KERNEL=1`) passed random set-parity and CUDA graph replay tests;
with the outer TV graph disabled it remained coherent (`17.16 tok/s`, acc
0.357), but with sparse TV graph enabled it was fast (`33.46 tok/s`, acc 0.789)
and still repetitive/incoherent. So the direct sparse outer graph failure is
not solved by replacing `torch.topk`; there is another captured replay-state
hazard. Next viable work is a real two-phase verifier split (eager boundary
between index selection and captured attention/MLP) or a targeted state-diff
probe of sparse graph replay vs eager. Swapping in SGLang's Apache-2.0 top-k
kernel is not the next lever unless profiling later shows the local selector is
too slow; quality already fails after replacing top-k.

**Top-k republish diagnostic rejected:** a later uncommitted diagnostic tried to
republish graph-produced DSA top-k tensors from the segment graph back into
`params["_glm_dsa_topk"]` after replay, in case shared-indexer layers in later
segments were seeing stale Python-side params. The forced-sparse 4k graph-on
gate still failed quality (`19.15 tok/s`, acc `0.357`, repetitive `750` /
punctuation text, `unique=17`) while the same-run baseline was coherent
(`27.06 tok/s`, `unique=42`). The patch was removed. Do not retry top-k
republish as the direct graph fix; the sparse outer graph hazard is elsewhere.

**Update from grouped-MoE continuation:** an opt-in grouped small-S MoE prototype
was added behind `GLM_MTP_VERIFY_MOE_BATCH=1` and validated. It is not the
rejected slot-flatten/Torch-reduce shape; it batches the existing GEMV-MGEMM
expert slots in CUDA and reduces per token. Results: 4k forced-sparse e2e
coherent (`23.43 -> 39.46 tok/s`, acc `1.000`), 4k isolated D2 window
`67.428 ms`, 32k isolated D2 short `71.978 ms`, and one 32k same-process e2e
win (`19.86 -> 23.40 tok/s`, acc `0.643`, a1 `0.773`, a2 `0.455`). This is a
real but modest lever: it removes about `7 ms/window` versus the prior
`~78.96 ms` eager D2 window, not the hoped-for full `10-14+ ms`. Do not promote
MTP speed yet: the e2e baseline in that run was unusually low versus the
established 32k sparse baseline class, and promotion still needs a healthy
3-run median. Next best step is to profile `GLM_MTP_VERIFY_MOE_BATCH=1` at 32k
to see where the remaining MoE/window time goes, then combine with the smaller
L2 host/sample trim or a two-phase verifier split.

**3-run median follow-up:** the stricter 32k same-process promotion run completed
after the grouped-MoE update. Baseline median: `1463.8` prefill tok/s /
`22.49` decode tok/s. MTP grouped-MoE D2 median:
`1510.4` prefill tok/s / `24.29` decode tok/s, acc `0.643`, a1 `0.773`,
a2 `0.455`, non-degenerate generation. This is now the experimental grouped-MoE
MTP candidate baseline, but it is **not production-promoted** because it still
does not beat the documented healthy 32k non-MTP sparse baseline (`25.49`
decode tok/s with graph-off). Do not rerun the same median gate unless a new
lever changes the verifier/window cost.

## Recommendation for next session

Do **not** start by swapping in SGLang's top-k, by retrying top-k republish, by
rerunning the direct sparse outer TV graph, or by rerunning the 32k median gate
without a new verifier/window-cost change. Those paths have already been
rejected or are no longer informative.

The next big win is still a correctness-safe **two-phase sparse target-verify
graph**, but the first step should be measurement, not graph surgery. The current
experimental baseline is grouped-MoE MTP:

- 32k grouped-MoE D2 median: `1510.4` prefill tok/s / `24.29` decode tok/s,
  acc `0.643`, a1 `0.773`, a2 `0.455`, coherent.
- Healthy non-MTP sparse baseline to beat before production promotion:
  `25.49` decode tok/s.
- Grouped-MoE isolated D2 window baseline: about `71.98 ms/window`.

Concrete next-session order:

1. **Profile grouped-MoE MTP at 32k first** with
   `GLM_MTP_VERIFY_MOE_BATCH=1`, `GLM_MTP_TV_GRAPH=0`, and D2 generic verify.
   Determine where the remaining `~72 ms/window` goes now: b12x attention,
   dense projections, grouped MoE kernels, DSA score/top-k, small launch debris,
   or generator host/sample overhead.
2. **Pick the implementation target from the profile.** If small-kernel launch
   overhead still dominates, build a real split graph. If MoE or indexer is the
   remaining bucket, optimize that bucket first. If host/sample is still several
   ms/window, extend the fast-accept trim before touching CUDA graphs.
3. **Only then implement `GLM_MTP_TV_GRAPH_SPLIT=1`** or equivalent:
   keep sparse DSA selection/top-k outside captured replay, write selection into
   stable caller-owned/static buffers, and graph only the post-selection stable
   verifier work that the profile says matters. Do not reuse
   `GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1` as a candidate gate.
4. Validate any new lever at 4k forced-sparse first
   (`GLM_DSA_GATHER_MIN_CTX=2048`, `--lengths 4096`, natural text). Generation
   must be coherent before any 32k timing gate.
5. Re-run isolated 32k D2 window only if 4k quality passes. Continue to e2e only
   if the window improves meaningfully over `~71.98 ms/window` or the profile
   clearly improved a dominant bucket.
6. Re-run same-process 32k baseline + MTP e2e only after a real window/host-cost
   change. Promotion should beat the healthy non-MTP 32k sparse baseline
   (`25.49` decode tok/s), not merely the weaker grouped-MoE same-run baseline.
7. Record both prefill and decode plus acceptance and generation quality in
   `GLM/experiment_result.md`.

Rationale:

- `GLM_MTP_FAST_ACCEPT=1` is safe and should stay enabled, but it only trims a
  few ms/window.
- `GLM_MTP_VERIFY_MOE_BATCH=1` is the best current MTP lever, but only reduced
  the isolated D2 window from `~78.96 ms` to `~71.98 ms`; the remaining cost
  must be measured before writing another graph path.
- Direct sparse outer graphing did reduce launch overhead at 4k, but failed
  coherence. Replacing `torch.topk` with `GLM_IDX_TOPK_KERNEL=1` and later
  republishing graph-produced top-k did not fix quality. The unsafe direct
  graph remains diagnostic-only.
- A split graph is plausible because the grouped-MoE median is close to the
  healthy non-MTP baseline (`24.29` vs `25.49` decode tok/s), so a modest,
  correctness-safe launch or host reduction could cross the promotion bar.

## Current Phase B status

Committed in `2d04f7a`:

- `GLM_MTP_FAST_ACCEPT=1`: guarded fast accept path in
  `exllamav3/generator/generator.py`.
- It only activates for generic GLM MTP verify, one job/sequence, greedy
  `ArgmaxSampler`, no filters, no masks, no return logits/probs/top-k, and no
  sampler past-ID dependency.
- 32k D2 profiled run: baseline `25.18 tok/s`, MTP `28.03 tok/s`, acc `0.774`,
  `a1=0.856`, `a2=0.683`, coherent; `verify_sample_accept=8.6 ms`.
- 32k D2 profile-off run: baseline `23.24 tok/s`, MTP `24.61 tok/s`, acc
  `0.677`, `a1=0.794`, `a2=0.560`, coherent.

Rejected and removed:

- Naive `EXL_BSM_BATCHED_LOWBSZ=1` slot-flatten MoE prototype. It passed 4k but
  regressed the 32k D2 verifier window to `108.45 ms` vs the Phase A `78.96 ms`
  baseline. Do not retry that shape.

Logs:

- `/home/remichu/logs/glm-fastaccept-32k-20260709.log`
- `/home/remichu/logs/glm-fastaccept-32k-noprofile-20260709.log`
- `/home/remichu/logs/glm-batch-lowbsz-window32k-20260709.log`

## What Phase C is

Phase C is **graph-safe sparse target-verify**, not another host-accept tweak.

Existing dense target-verify graphing is gated by `GLM_MTP_TV_GRAPH=1`, but
`model_ls.py` currently blocks graph capture when the verify context reaches the
sparse gather/extend path:

- Code anchor: `exllamav3/model/model_ls.py`, `forward_ls`, around the
  `tv_graph_dense_only` check.
- Current behavior: if `GLM_MTP_TV_GRAPH=1` and target verify is seqlen>1, it
  only graphs when `(cs + seqlen) < GLM_DSA_GATHER_MIN_CTX`.
- Comment says sparse graph was unsafe because `forward_cache_latent_b12x_extend`
  used fresh index buffers and tail `_latent_read_paged` captured live
  `block_table` pointers.

Important: the old gather-OOB root cause was fixed later by the DSA select-limit
clamp. Sparse eager generic verify now works at 32k. Do not treat the old OOB as
current proof that sparse graphing is impossible.

## Proposed gate

The original proposed env gate was:

```bash
GLM_MTP_TV_GRAPH=1
GLM_MTP_TV_GRAPH_SPARSE=1
```

After the failed validation, `GLM_MTP_TV_GRAPH_SPARSE=1` no longer lifts the
gate by itself. The known-bad direct sparse capture can only be reproduced with:

```bash
GLM_MTP_TV_GRAPH=1
GLM_MTP_TV_GRAPH_SPARSE=1
GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1
```

Do not use the unsafe override for promotion or speed claims; it is diagnostic
only.

Do **not** silently make `GLM_MTP_TV_GRAPH=1` capture sparse windows by default.
Keep dense TV behavior unchanged when sparse graph flags are unset.

## Code anchors

Primary graph gate:

- `exllamav3/model/model_ls.py`
- `forward_ls`: dense-only sparse graph blocker around `tv_graph_dense_only`.
- `_forward_ls_tv_graphed`: existing target-verify graph capture/replay path.
- `_tv_graph_prepare_block_table`: already copies live block tables into static
  graph-safe storage and writes `_prefill_graph_block_table_long`.

Sparse attention/indexer path:

- `exllamav3/modules/mla.py`
- `forward_cache_latent_target_verify`: target-verify dispatch.
- `forward_cache_latent_b12x_extend`: SM120 sparse extend path used at 32k.
- `_latent_read_paged`: tail-layer paged latent reads.
- `_prefill_graph_active`, `_prefill_graph_cs`, `_prefill_graph_set_cs`: fixed
  device-scalar protocol that Phase C must reuse.
- `GLM_DSA_GATHER_BOUNDS_CHECK=1`: debug guard for selection bounds.

Benchmark/profiling:

- `GLM/bench_mtp_verify_window.py`: fastest verifier-window harness.
- `GLM/bench_step3_decode_vs_ctx.py`: full same-process baseline + MTP e2e gate.

## First implementation steps

1. Do not continue with the direct outer sparse TV graph unless intentionally
   reproducing the failure with `GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1`.
2. The existing `GLM_IDX_PREFILL_SCORE_KERNEL=1` split has already been tested:
   coherent but too slow (`80.6 ms` @4k D2). Do not treat that flag alone as the
   Phase C solution.
3. `GLM_MTP_VERIFY_MOE_BATCH=1` is already implemented. The next step is to
   profile it, not to rerun the old grouped-MoE gate.
4. If profiling shows launch overhead/small-kernel debris is still the best
   remaining bucket, implement a **real** split graph with a new gate such as
   `GLM_MTP_TV_GRAPH_SPLIT=1`. Keep selection/top-k eager and graph only stable
   post-selection work.
5. If profiling instead shows grouped MoE, DSA indexer, or generator host/sample
   overhead dominates, optimize that bucket first.
6. Re-run the forced-sparse 4k smoke after any new lever. For graph work, run it
   only after adding a real eager boundary or fixing a specific replay-state bug.
7. Only after the 4k smoke is coherent, run the 32k verifier-window benchmark,
   then e2e.

## 32k grouped-MoE profile first

Use this first in the next session. It profiles the current best MTP candidate
without the known-bad direct sparse TV graph. The output should answer where the
remaining `~72 ms/window` goes before any split-graph work starts.

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
mkdir -p /home/remichu/logs
tmux new-session -d -s glm-mtp-moe-batch-profile32k \
'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_MTP_FAST_ACCEPT=1 GLM_MTP_VERIFY_MOE_BATCH=1 \
GLM_IDX_RECONSTRUCT=wq_b GLM_IDX_AMORTIZE=2 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_DRAFT_ONLY_VERIFY=0 GLM_MTP_TV_EXTEND=1 \
GLM_MTP_TV_GRAPH=0 GLM_MTP_VERIFY_PROFILE=1 GLM_MTP_VERIFY_PROFILE_SYNC=1 \
GLM_DSA_GATHER_BOUNDS_CHECK=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 32768 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 8,8,4,1.5,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text \
2>&1 | tee /home/remichu/logs/glm-mtp-moe-batch-profile32k-20260709.log'
```

Use the printed `verify_profile:` line plus, if needed, an nsys rerun around the
same command to classify remaining time. Do not promote from this profile run;
use it to choose the next implementation.

## Fast 4k forced-sparse smoke

Use this after any new lever. It avoids the 32k prefill cost while forcing the
sparse verify path with `GLM_DSA_GATHER_MIN_CTX=2048`. Keep the direct sparse TV
graph **off** unless the new code is a real split graph with its own gate.

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
mkdir -p /home/remichu/logs
tmux new-session -d -s glm-mtp-split-smoke4k \
'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=2048 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_MTP_FAST_ACCEPT=1 GLM_MTP_VERIFY_MOE_BATCH=1 GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_PREFILL_PIPELINE=1 GLM_MTP_GENERIC_VERIFY=1 \
GLM_MTP_DRAFT_ONLY_VERIFY=0 GLM_MTP_TV_EXTEND=1 GLM_MTP_TV_GRAPH=0 \
GLM_DSA_GATHER_BOUNDS_CHECK=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 4096 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text \
2>&1 | tee /home/remichu/logs/glm-mtp-split-smoke4k-20260709.log'
```

Pass criteria:

- no CUDA assert / gather bounds error
- `acc_pos` prints sane a1/a2
- generated text coherent, no NULs/repeats
- if testing a new split graph, its debug counters must show split-graph
  selection/replay; do not use the old direct `GLM_MTP_TV_GRAPH_SPARSE` counters
  as proof of safety

## 32k verifier-window gate

After 4k forced-sparse passes, measure isolated D2 window. Keep
`GLM_MTP_TV_GRAPH=0` for grouped-MoE-only work; enable only the new split-graph
gate if that is what changed.

```bash
tmux new-session -d -s glm-mtp-split-window32k \
'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_MTP_FAST_ACCEPT=1 GLM_MTP_VERIFY_MOE_BATCH=1 \
GLM_IDX_RECONSTRUCT=wq_b GLM_IDX_AMORTIZE=2 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_DRAFT_ONLY_VERIFY=0 GLM_MTP_TV_EXTEND=1 \
GLM_MTP_TV_GRAPH=0 \
GLM_DSA_GATHER_BOUNDS_CHECK=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_mtp_verify_window.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --length 32768 --depths 2 --backend extend --n_warm 3 --n_meas 12 \
  --max_chunk 2048 --reserve 8,8,4,1.5,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --natural_text \
2>&1 | tee /home/remichu/logs/glm-mtp-split-window32k-20260709.log'
```

Gate:

- hard: coherent generation, no CUDA assert
- useful: mean window < grouped-MoE baseline (`~71.98 ms`)
- strong: mean window <= 65 ms
- target: mean window <= 55 ms

## Full 32k e2e gate

Only after the window gate passes, run same-process baseline + MTP:

- same env as above
- use `GLM/bench_step3_decode_vs_ctx.py`
- `--lengths 32768 --n_warm 4 --n_meas 512 --max_chunk 2048`
- `--reserve 8,8,4,1.5,2`
- `--tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text`

Record both prefill and decode, `acc_pos`, generated text quality, and any new
split-graph/profile counters. Update
`GLM/experiment_result.md` after every run.

## Guardrails

- Do not gate on exact token identity; GLM prefill nondeterminism is accepted.
- Do not treat a single acc run as promotion; final promotion still needs >=3
  same-process 32k runs and median speed/quality.
- Do not enable sparse TV graphing by default. The direct sparse outer graph
  remains unsafe and diagnostic-only; any candidate must use a new split-graph
  gate such as `GLM_MTP_TV_GRAPH_SPLIT=1` until validated.
- Do not chase D3 first. D3 (`S=4`) historically segfaulted; D2 is the Phase C
  target.
- If a run exits with teardown segfault after printing results, capture the
  printed rows and note the exit artifact.
- Always run long tests in tmux and tee logs to `/home/remichu/logs`.
