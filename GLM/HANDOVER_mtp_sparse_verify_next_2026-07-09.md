# Handover — GLM MTP: make the seqlen>1 verify path work in SPARSE attention (the only path that can actually speed up long-context decode)

**Date:** 2026-07-09 +08
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-mtp-allocator-fix`
**Latest commits:**
- `2887e49` GLM MTP: promote `GLM_MTP_PREFILL_PIPELINE=1` (validated 16k + 32k, GRAPH=1 + draft-only-verify)
- `ac143cf` GLM MTP: prefill-pipeline-fix handover + design doc
- `693ba26` GLM MTP: route target prefill through F7 wavefront pipeline (`GLM_MTP_PREFILL_PIPELINE=1`)
**Supersedes (for next work):** `HANDOVER_mtp_prefill_pipeline_done_2026-07-09.md` (that task — prefill — is DONE + promoted).

## TL;DR — what is and isn't done

| | status | evidence |
|---|---|---|
| MTP **prefill** (sparse F7 wavefront pipeline) | ✅ DONE + PROMOTED (16k 1501, 32k 1503 tok/s) | commit `693ba26` + `2887e49`; AGENTS.md MTP section |
| MTP **decode/verify, draft-only-verify** | ⚠️ runs in sparse, but is a NET SLOWDOWN (not a real speedup) | 16k: 12.93 vs 23.21 (−44%); 32k: 24.01 vs 25.75 (−6.8%) |
| MTP **decode/verify, generic/TV seqlen>1** — DENSE regime (L < 32768) | ✅ works, +10.6% decode @16k | `MTP_TV_EXTEND_PHASE0_FINDINGS_2026-07-08.md` (resolved addendum) |
| MTP **decode/verify, generic/TV seqlen>1** — SPARSE regime (L ≥ 32768) | ❌ **THIS IS THE OPEN TASK** — device-side assert | this session, see below |

**One sentence:** the only MTP path that can actually accelerate decoding is the seqlen>1 target-verify (`GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1`); it works in dense attention but asserts in the b12x sparse extend at cache length ≥ `GLM_DSA_GATHER_MIN_CTX` (=32768). Fixing that is the gate to a real long-context MTP speedup.

## The precise failure

Reproduced at 32k (32k prompt → decode cache length ≥ 32768 = MIN_CTX). The 16k TV-extend gate "passed" only because at 16k the verify cache length (16384 + a few) is **below** MIN_CTX, so the verify silently ran the **dense** path. It was never a sparse-verify success.

**Error (async, surfaced at the wrong frame):**
```
torch.AcceleratorError: CUDA error: device-side assert triggered
... surfaced at generator.py:653  self.draft_ids_pinned[:batch_size, idx:idx+1].copy_(new_ids)
```
CUDA errors are asynchronous; line 653 is a red herring. Re-run with **`CUDA_LAUNCH_BLOCKING=1`** to get the real frame (expected: inside `forward_cache_latent_b12x_extend`, `exllamav3/modules/mla.py:1336`).

**Where the path is selected — `exllamav3/modules/mla.py`:**
```python
3031:  target_verify_window = target_verify and seqlen > 1
3083:  tv_extend = target_verify_window and _env_flag("GLM_MTP_TV_EXTEND")
3094:  if ( seqlen > 1 and (not target_verify or (tv_extend and L >= gather_min_ctx))
3095:        and self._b12x_extend_wanted and L >= self.glm_indexer_topk
3096:        and not self._b12x_extend_skip_device() ):
3099:      return self.forward_cache_latent_b12x_extend(Q, x, q_resid, cs, seqlen, L, params)  # <-- asserts @ L>=MIN_CTX
```
- At **L < gather_min_ctx** the `(tv_extend and L >= gather_min_ctx)` term is False → falls through to the dense latent path. That is why 16k works.
- At **L ≥ gather_min_ctx** it routes into `forward_cache_latent_b12x_extend` for the verify window → device-side assert.

**Important:** the b12x extend kernel itself is NOT broken at 32k — PREFILL uses the exact same `forward_cache_latent_b12x_extend` at 32k and succeeds (1503 tok/s). So the assert is specific to how the **target-verify window** drives the extend: the `[current, draft, draft...]` seqlen (1+num_draft_tokens=3 at depth-2), its `cache_seqlens`/positions, and/or the indexer top-k selection for those query rows. Look for an index-OOB in the gather (top-k indices vs the verify window's valid key range) or a position/cs mismatch passed to the extend.

## How to reproduce (32k TV-extend crash)

Same env as the promoted 32k sparse stack, WITH the verify flags. Expect a fast crash during the MTP decode block (prefill + the non-MTP sparse baseline line print first, then the assert in `[MTP_D2]`).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
CUDA_LAUNCH_BLOCKING=1 \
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
GLM_IDX_AMORTIZE=2 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1 GLM_MTP_TV_GRAPH=1 \
GLM_MTP_TV_GRAPH_KEY_CS=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 32768 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 8,8,4,1.5,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text
```

Isolation checks already done this session (don't redo):
- **GRAPH=0** + MTP-capture **segfaults at prefill start** (MoE `.tolist()` in a segment worker thread). Use **GRAPH=1** for any MTP run. (Proven: clean non-MTP 32k works at both GRAPH=0 and GRAPH=1; only the MTP-capture + GRAPH=0 combo segfaults.)
- **draft-only-verify** (drop the 4 `GLM_MTP_*` verify flags) runs cleanly at 32k (1503 prefill, 24.01 decode, acc 0.643, coherent) — that is the safe production path, just not a speedup.

## Suggested approach for the new session

1. **Read first:** `GLM/MTP_TV_EXTEND_PHASE0_FINDINGS_2026-07-08.md` (the resolved addendum — dense TV-extend @16k, 60.8 ms/window, +10.6%), and `GLM/MTP_PROPOSAL_VERIFY_LIKE_DECODE_2026-07-08.md`. The sparse-extend crash is the next wall after those.
2. **Get the real assert frame:** run the repro above with `CUDA_LAUNCH_BLOCKING=1` (it is already in the command) and read the exact kernel/op. Likely an index gather OOB or a `cache_seqlens`/position arg that the extend kernel validates against the verify window.
3. **Compare verify-window args vs prefill args** into `forward_cache_latent_b12x_extend` (mla.py:1336). Prefill (seqlen>1, not target_verify) works at 32k; the verify window (seqlen>1, target_verify) asserts. Diff the `params`/`cs`/`seqlen`/`L` the two callers pass. The divergence is the bug.
4. **Check the indexer selection** for the verify query rows: at L ≥ MIN_CTX the verify uses the DSA top-k gather; if the top-k indices reference keys outside the verify window's valid range, that is an OOB. See `_glm_dsa_topk` (mla.py ~3162) and how `target_verify_window` changes its inputs.

## Success criteria

- 32k (and ideally 64k once a base pipeline exists) TV-extend run completes with **no device-side assert**, coherent generation (no repeats/NULs, `max_run=1`, reasonable `unique=`).
- MTP decode tok/s **beats the non-MTP sparse baseline** at 32k (currently 25.75–26.05 tok/s). draft-only-verify does not (24.01); a working seqlen>1 verify amortizing one target forward over multiple drafts should.
- Acceptance rate sane (16k dense TV-extend got acc ~0.43–0.65). Re-gate at 16k to confirm no dense regression, then 32k.

## Notes / guardrails

- **Do not** chase decode speedups via draft-only-verify — it is structurally capped at ≤1× (one full target forward per accepted token). The handover's prior "depth>1 may amortize" hope is about the seqlen>1 window, not draft-only-verify.
- **Do not** drop `GLM_PREFILL_PIPELINE_GRAPH=1` for MTP runs (GRAPH=0 + MTP-capture segfaults; see above).
- Decode numbers are run-to-run variable (GLM target prefill atomic-MoE nondeterminism — see AGENTS.md). Use multiple runs / top-k overlap for any decode-speed claim, not a single shot.
- The `GLM_MTP_PREFILL_PIPELINE=1` prefill fix is independent of this work and already promoted; leave it on.

## Logs (this session)

- `GLM_PREFILL_PIPELINE_GRAPH=1` + TV verify, 32k — verify assert: `/home/remichu/logs/glm-mtp-pipe-32k-g1.log`
- `GLM_PREFILL_PIPELINE_GRAPH=1` + draft-only-verify, 32k — SUCCESS: `/home/remichu/logs/glm-mtp-pipe-32k-dov.log`
- GRAPH=0 + MTP, 32k — prefill segfault: `/home/remichu/logs/glm-mtp-pipe-32k.log`
- GRAPH=0 plain (no MTP), 32k — SUCCESS (isolation): `/home/remichu/logs/glm-plain-32k-g0.log`

Full 4-run write-up + conclusions: the 2026-07-09 "RE-GATED at 32k" entry at the END of `GLM/experiment_result.md`.

## Worktree note

Unrelated dirty work from another session remains in the tree (3.0bpw topology study): a topology entry near the top of `GLM/experiment_result.md`, `exllamav3/conversion/allocation.py`, and untracked `GLM/logs/*` / `GLM/*_3bpw_*` docs. **Do not revert or commit those** — they belong to the parallel topology session. My MTP entries are committed separately (`2887e49`).
