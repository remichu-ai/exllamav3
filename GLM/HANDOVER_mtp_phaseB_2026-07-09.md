# Handover — GLM MTP sparse-verify speed plan: Phase B (superseded)

**Date:** 2026-07-09 +08
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-mtp-allocator-fix`  **Head:** `700174b`
**Superseded for next session:** start Phase C from
`GLM/HANDOVER_mtp_phaseC_sparse_tv_graph_2026-07-09.md`.
**Plan:** `GLM/PLAN_MTP_SPARSE_SPEED_WIN_2026-07-09.md` (esp. §3 L1, §4 Phase C,
§6 validation commands, §9 guardrails, §10 Phase A results+refinements).

## TL;DR

Phase A is **done and committed**: instrumentation (`6c48f60`) + results
(`700174b`). Both Phase A gate criteria are met. Phase B = the actual speed
levers. **Start with L3 (MoE per-token-loop batching), not L2** — Phase A showed
host overhead is smaller than the plan estimated, so the GPU forward is now the
dominant lever (86% of the window).

| lever | what | target | notes |
|---|---|---|---|
| **L3 (do first)** | batch the per-token MoE GEMV loop in the sparse verify forward | remove ~22 ms of the 78 ms forward | **bigger lever now**; see §1 of the plan + anchors below |
| L2 (second) | collapse per-position `.item()` syncs in the verify accept loop | `verify_sample_accept` 9.0 → ~3 ms | ceiling is only −5..−7 ms (host is 10.5 ms, not 17) |
| L1 (Phase C) | graph the sparse verify window | — | reuse the fixed-address device-scalar protocol (§9); not this phase |

After L2 is in, run the **same-process 32k D1/D2/D3 A/B** (plan §4 Phase B gate);
promote if MTP ≥ baseline+5% at 32k.

## Phase B progress after this handover (2026-07-09 +08)

Two Phase B attempts were run after this handover:

1. **L3 naive batched-slot MoE was rejected and removed.** A temporary
   `EXL_BSM_BATCHED_LOWBSZ=1` path flattened `S * top_k` expert slots and reused
   `exl3_gemv_mgemm_gr`; it passed a 4k smoke after scratch-plumbing fix but
   regressed the 32k D2 verifier window to **108.45 ms** vs the Phase A
   **78.96 ms** baseline. Root cause: extra per-layer `index_select`, zeroing,
   and Torch slot reduce/multiply swamped the launch-count savings. Do not retry
   this shape. A real L3 needs grouped-token support in the MoE/GEMV reduce
   kernel, not slot flattening through the bsz1 helper.
2. **L2 guarded fast accept is implemented in `generator.py`.** Enable with
   `GLM_MTP_FAST_ACCEPT=1`. It only activates for the safe benchmark shape:
   generic GLM MTP verify, one job/sequence, greedy `ArgmaxSampler`, no filters,
   no logit mask, no return logits/probs/top-k, and no sampler past-ID dependency.
   It samples the verifier window once and copies sampled/draft tokens to CPU
   once, then reuses existing `receive_sample` bookkeeping.

Measured L2 results:

| run | baseline decode | MTP D2 decode | acc / a1 / a2 | profile |
|---|---:|---:|---|---|
| 32k profiled | 25.18 tok/s | **28.03 tok/s** (+11.3%) | 0.774 / 0.856 / 0.683 | `verify_sample_accept=8.6 ms`, `verify_forward=76.8 ms` |
| 32k profile-off | 23.24 tok/s | **24.61 tok/s** (+5.9%) | 0.677 / 0.794 / 0.560 | n/a |

Logs: `/home/remichu/logs/glm-fastaccept-32k-20260709.log`,
`/home/remichu/logs/glm-fastaccept-32k-noprofile-20260709.log`,
`/home/remichu/logs/glm-batch-lowbsz-window32k-20260709.log`.

Conclusion: L2 is worth keeping as an opt-in guarded path, but it is a small
host trim (~9.0 -> 8.6 ms/window), not the main speed lever. Do **not** promote
MTP speed from these single runs. Next best continuation is either:

- run the required >=3 same-process 32k D1/D2 A/B with `GLM_MTP_FAST_ACCEPT=1`
  and report medians/a1/a2; D3 remains historically crashy, so only include it
  if first revalidated, or
- design the real grouped-token MoE kernel/reduce for L3. Avoid the rejected
  slot-flatten prototype.

## Phase A results (authoritative, 32k generic verify D2, 201 windows)

- **Acceptance:** `a1=0.876  a2=0.677`; aggregate acc 0.778; coherent (unique=78, max_run=1).
- **Host-overhead split per window (ms):** forward **78.1** · sample_accept **9.0** · draft_hidden_update 1.4 · build/post/cleanup ~0.1 · **total host ≈ 10.5**.
- **Speed:** MTP D2 decode 27.64 tok/s vs sparse baseline 25.19 = **+9.7%** (profiled).
- **Two plan corrections (now in §10):** (1) host is ~10.5 ms not ~17 ms → L2 ceiling −5..−7 ms;
  (2) forward is 86% of the window and matches the eager-isolated window → L3 is the bigger lever.
- Log: `/home/remichu/logs/glm-phaseA-32k-20260709.log`.

## Critical "do not redo" notes

1. **The generic-verify (seqlen>1) path WORKS at 32k now.** The earlier eager-crash
   handover (`HANDOVER_mtp_sparse_verify_eager_2026-07-09.md`) is **superseded** — its
   "eager still crashes after many windows" was fixed by `b4ac224` (DSA select_limit
   clamp). Don't re-diagnose the gather-OOB; it's fixed. The 32k run completes, coherent.
2. **AGENTS.md's "generic/TV verify path hits a device-side assert at ctx ≥
   GLM_DSA_GATHER_MIN_CTX" refers to the DENSE TV path, NOT the sparse b12x-extend
   path this plan targets.** The sparse generic verify runs fine at 32k (proven above).
3. **Prefill nondeterminism is accepted.** Don't gate on first-token equality / single-run
   acc. Acc swings 0.53–0.78 run-to-run; always do ≥3 runs, median, report a1/a2 (§9).
4. **Teardown-time segfault on process exit is a pre-existing artifact** (unclean-exit GC).
   It happens AFTER results print. Capture results from the log; don't trust the exit code.

## How to use the Phase A instrumentation (already committed)

- `GLM_MTP_VERIFY_PROFILE=1` → synchronized-region profile of the verify window, printed
  by `bench_step3_decode_vs_ctx.py` as a `verify_profile:` line and by
  `bench_mtp_component_costs.py` as `print_verify_profile`. Regions:
  `verify_batch_build / verify_forward / verify_post_forward / verify_sample_accept /
  verify_draft_hidden_update / verify_completion_cleanup`.
- Per-position acceptance is **always** tracked; the bench prints
  `acc_pos: a1=.. a2=.. (windows=N)`. Gated on the generic-verify path
  (`GLM_MTP_GENERIC_VERIFY=1`).
- Profile adds sync overhead (slows the run) but does NOT change acceptance math — safe to
  leave on for the composition measurement, off for the final speed number.

## Exact env + command to start a Phase B A/B (32k, generic verify D2)

Baseline (no L2/L3) — A/B your changes against this **in the same process**
(plan §4): the GLM target prefill is nondeterministic, so a cross-process
comparison is confounded. Keep one `bench_step3` run = baseline block +
`[MTP_D2]` block, diff the block within the same run.

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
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
GLM_IDX_RECONSTRUCT=wq_b \
GLM_IDX_AMORTIZE=2 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1 \
GLM_MTP_VERIFY_PROFILE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 32768 --n_warm 4 --n_meas 512 --max_chunk 2048 \
  --reserve 8,8,4,1.5,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text
```

Notes:
- `n_meas 512` → ~201 generic-verify windows at D2 acc~0.78 (plan §L4.1 wants ≥300 windows;
  bump `n_meas` to ~760 for ≥300 windows; current precision ±0.03 already meets the ±0.05 gate).
- **16k** (faster iterate, ~2 min): same env but `--lengths 16384 --reserve 16,16,5,2,2`,
  `GLM_PREFILL_PIPELINE_GRAPH=1`, drop `GLM_IDX_AMORTIZE`, `GLM_DSA_GATHER_MIN_CTX=32768`.
- Run long jobs in **tmux** with `tee` to a log (AGENTS.md). GPUs were all free this session.

## Phase B code anchors (current line numbers)

**L2 — host trim (verify accept loop):** `exllamav3/generator/generator.py`
- `iterate_gen` at **1023** (the generic seqlen>1 verify path).
- `verify_sample_accept` region **1180–1278** (the per-position sampling/accept/rewind loop).
- The per-position device sync (the hot point): **1225** `if draft_tokens[j, i].item() !=
  sampled_token.item() or ...`. Goal: do the accept compare GPU-side over all draft
  positions, single end-of-window sync, batched sampling. (D2 → up to 2 `.item()` syncs/window.)
- Accept counter (sanity-check you're still on the right path): **1256–1257**.

**L3 — MoE per-token-loop batching (the bigger lever):** inside `self.model.forward`
(`generator.py:1141`, the `verify_forward` region = 78.1 ms).
- Attention via `exllamav3/modules/mla.py:1337 forward_cache_latent_b12x_extend`.
- MoE expert dispatch via `exllamav3/modules/block_sparse_mlp.py` + `ex3_moe` /
  `ex3_gemv` kernels. The plan estimates ~22 ms of the forward is a removable per-token
  MoE GEMV loop for the seqlen 2–3 verify window. **First step: profile the forward's
  internal MoE breakdown** (`GLM/bench_mtp_component_costs.py --run_generic` already
  reports `target_verify_generic_window`; add a per-sublayer timer or reuse the
  `nsys_mtp_sparse_verify_32k_20260709.nsys-rep` capture in `GLM/logs/`).

## Gate & guardrails (unchanged from plan §4/§9)

- Phase B gate: same-process 32k A/B of D1/D2/D3 **with L2 applied**; promote if MTP ≥
  baseline +5% at 32k, coherent (max_run=1, no repeats/NULs), acc sane.
- ≥3 runs, median, always report a1/a2. Never gate on a single run.
- D1 is a live A/B after L2 (a1=0.876 → D1 T=1.876 vs D2 T=2.469). At *current* costs D2
  beats D1 (27.64 tok/s); the D1-vs-D2 question only becomes interesting with a cheaper
  draft head or lower verify cost — i.e. after L2/L3.
- Update `GLM/experiment_result.md` after every run (prefill AND decode, env, GPUs, gate).
