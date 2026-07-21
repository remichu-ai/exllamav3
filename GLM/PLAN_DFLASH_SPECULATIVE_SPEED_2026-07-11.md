# PLAN — Quantized DFlash speculative decoding for GLM-5.2

**Date:** 2026-07-11  
**Status:** STOPPED after correcting a DFlash target-state export off-by-one; production 32k D3 improved to T=1.778 but still decoded 48.7% slower than baseline
**Target:** production GLM-5.2 3.0bpw MUL1, sparse decode at 32k first and 64k after the 32k gate  
**Checkpoint:** `UCloud-org/GLM-5.2-FP8-DFlash`  
**Primary objective:** determine whether a quantized, one-shot DFlash block drafter can beat the same-session non-speculative sparse baseline while preserving target-model generation quality and acceptable TTFT.

## 0. Handover snapshot — 2026-07-11 13:59 +08

**Branch:** `glm5.2-mtp-allocator-fix`
**Completed commits:** `989e5ba` (artifact audit + quant launcher), `9741c94`
(conversion/load result), `0826b8e` (GLM DFlash verifier routing + CPU tests)
**Runtime status:** the Generator routes GLM+DFlash windows through the explicit
target-verifier contract, CPU bookkeeping tests pass, and all contract-level
checks passed on the production S=16 runs. The former STOP decision is
retracted: its exact parity arm compared BF16 gather + bsz1 GEMV/INT8-GEMV
decode against FP8 b12x extend + multi-row kernels, so it measured cross-stack
numeric drift rather than verifier-contract correctness. The 202.543 ms S=16
cost miss was corrected with cropped-window scaling and S4 profiling. A later
source audit found that ExLlamaV3 had incorrectly applied Hugging Face's
hidden-state tuple `+1` offset to its own post-block export IDs. The corrected
same-process 32k natural D3 gate is coherent but remains nonviable: baseline
21.56 tok/s versus DFlash 11.07, acceptance 0.259 and emitted T=1.778. This
still satisfies the predeclared `T<3` stop condition.

### Completed

- Audited the flat local checkpoint at
  `/home/remichu/gallama/models/GLM-5.2-FP8-DFlash`. The exact local artifact
  pin is safetensors SHA-256
  `4801e62be0c6a4a0f82093c7b1158b8d7dd78d28c0892b48361a6965b6cef2a2`.
- Confirmed its tokenizer SHA-256
  `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`
  exactly matches the production GLM target tokenizer.
- Confirmed the source has 3,727,762,048 parameters. The duplicate target
  `embed_tokens.weight` and `lm_head.weight` account for 1,903,165,440; the
  ExLlamaV3 DFlash module tree/compiler naturally excludes them and retains
  1,824,596,608 independent drafter parameters.
- Confirmed architecture/config compatibility without remote code:
  `DFlashDraftModel`, hidden size 6144, five layers, block size 16/default 15
  draft tokens, and checkpoint layer IDs `[1,20,38,56,75]`. Hugging Face reads
  tuple entries `[2,21,39,57,76]` because the tuple includes embeddings;
  ExLlamaV3 captures post-block states directly and must retain the raw IDs.
- Quantized exactly one candidate, serial EXL3 4.0bpw MUL1, at
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-DFlash-exl3-4.0bpw-mul1`.
  The compiled safetensors is 913,462,882 bytes, SHA-256
  `edfe72b3beb7515d5ef6c2063cfd5b58cadcc83422280a8dee494151f56b66ac`.
- Standalone tensor completeness/load passed on one RTX PRO 6000: 166 compiled
  tensors, no duplicate target tensor, 913,665,024 Torch-allocated bytes and
  1,054,867,456-byte free-VRAM delta. This is a load-only result, not a finite
  DFlash forward or quality gate.
- Added `Generator._glm_speculative_verify_active()` and generalized only the
  shared GLM target-verify parameter setup, tracing/counters, and greedy
  fast-accept eligibility from generic MTP to generic MTP or DFlash. Production
  MTP draft-only/force-reject and MTP-specific rewind/cache behavior are
  unchanged.
- Added `tests/test_glm_dflash_verify.py`: 7 CPU tests cover block sizes 2/16,
  full accept, first/middle/tail rejection, explicit locations/positions across
  page 255->256, target/draft logical cache lengths, five exported snapshots,
  second-request freshness, and generic-MTP versus draft-only predicate routing.
  The focused regression set passes 33 tests.
- Added `GLM/bench_dflash_verify_window.py`, a target-only verifier harness that
  derives a sequential greedy oracle from one exact prefix state, rewinds GLM
  side caches, measures an explicit synthetic S=16 window, checks five state
  exports, and proves request page/indexer lengths return to the prefix.
- The 4k single-GPU minimodel passed 16/16 top-1 and 16/16 top-16 membership for
  every row, clean rewind, and 8.998 ms/window.
- The pinned production 3.0bpw MUL1 32k comparison reported: at exact length 32768 the
  window crossed the dense/sparse boundary and reached only 11/16 top-1 with
  197.792 ms/window. A corrected page-aligned 33024-token steady-sparse run
  still reached only 11/16 top-1, top-16 overlap mean 12.31/min 5, max logit
  delta 16.063, and 202.543 ms/window. These parity metrics compare materially
  different numeric stacks and are not a contract failure. Explicit positions,
  indexer growth and rewind, logical pages, and all five exported states passed.
- `GLM/REVIEW_DFLASH_VERIFIER_GATE_2026-07-11.md` identified the invalid exact
  parity premise and the missing S=2/4/8/16 scaling/profile attribution. Resume
  with matched-stack parity first, then production numeric-envelope reporting.

Artifacts and logs:

- audit: `GLM/DFLASH_ARTIFACT_AUDIT_2026-07-11.md`
- source metadata: `GLM/dflash_source_artifact_2026-07-11.json`
- reproducible launcher: `GLM/quantize_glm5_2_dflash_4.0bpw_mul1.sh`
- conversion log: `/home/remichu/logs/glm52-dflash-4bpw-20260711.log`
- load log: `/home/remichu/logs/glm52-dflash-4bpw-loadcheck-20260711.log`
- minimodel S=16 log: `/home/remichu/logs/glm-dflash-s16-mini-20260711.log`
- exact-32k S=16 log: `/home/remichu/logs/glm-dflash-s16-32k-20260711.log`
- steady-sparse 33k S=16 log: `/home/remichu/logs/glm-dflash-s16-33k-20260711.log`
- full result: the 2026-07-11 13:15-13:19 entry in
  `GLM/experiment_result.md`

### Current blocker and exact code entry points

The matched BF16-oriented S=16 rerun still reached only 13/16 top-1 agreement,
and the matched S=2/4/8/16 sweep found layer-1 row-0 top-2048 overlap 0/2048 at
every size. The S2 boundary probe found layer-1 input hidden already differs
(max 0.111) and `q_resid` differs (max 0.561), so the discrete indexer amplifies
upstream layer-0 multi-row numeric drift; verifier metadata is not implicated.
Matched costs were 72.2/127.9/148.1/189.6 ms. Production costs were
83.4/144.2/165.3/209.9 ms, leaving S2 viable and S4 close enough to profile.
The focused S4 repeat measured 131.5 ms clean; exports were noise-level, and
the profile ranked MLP/MoE above b12x attention and indexer. Fixed-state draft
comparison initially showed 93.3% BF16/4bpw top-1 agreement but T=1 for both
formats on one 4k natural prefix. That probe and the first 32k gate used target
states exported one block too late and are superseded for acceptance. After
fixing the export IDs, the fixed-state probe reached 100% BF16/4bpw top-1
agreement but remained T=1 on that single prefix. The decisive corrected 32k
D3 gate improved from T=1.455/9.11 tok/s to T=1.778/11.07 tok/s, still 48.7%
behind its 21.56 tok/s baseline. No verifier kernel change or new quant is
justified. The
production cross-stack comparison remains useful only as an uncalibrated
numeric envelope. The F7 wavefront pipeline still intentionally rejects
DFlash until decode viability is established.

### Resume order

1. **COMPLETE:** focused parameter/cache tests in
   `tests/test_glm_dflash_verify.py`.
2. **COMPLETE:** generalized only the shared GLM verifier-routing predicate in
   `generator.py`; the existing MTP draft-only production default is intact.
3. **COMPLETE:** numeric drift localizes before the first full indexer and is
   amplified by selection; all verifier contract checks pass.
4. **COMPLETE:** production S=2/4/8/16 scaling and S4 profiling/export A/B.
   S4 repeated at 131.5 ms; exports added no measurable cost. MLP/MoE dominate.
5. **COMPLETE:** fixed the target-state export convention and reran identical-
   state BF16/4bpw fidelity (15/15 top-1; top-16 mean 15.07); both still had
   T=1 on that fixed 4k prefix.
6. **COMPLETE / STOP:** corrected same-process 32k A/B: baseline 1474.7
   prefill tok/s / 21.56 decode tok/s versus DFlash 347.7 / 11.07, coherent,
   T=1.778 (`a1/a2/a3=0.593/0.148/0.037`).

Do not start another quant, 3bpw sweep, outer verifier graph work, DFlash
prefill-pipeline work, or 64k gate during the resume sequence above.

## 1. Why this is the next credible speculative path

The current full-MoE MTP head does not provide a repeatable speed win. The latest production-shaped 64k D2 gate emitted only

```text
T = 1 + a1 + a1*a2 = 1.755 tokens/window
```

and measured 16.00 tok/s versus the same-session 20.94 tok/s baseline. At a baseline cost of 47.8 ms/token, that MTP window had only an 83.8 ms break-even budget.

DFlash changes the economics:

- It predicts a block in one draft forward instead of autoregressively invoking the GLM full-MoE MTP head for each proposed token.
- The checkpoint has `block_size=16`; ExLlamaV3 therefore defaults to 15 draft tokens and verifies a 16-row `[current, draft...]` target window.
- The model card reports mean accepted lengths from about 3 to 8 depending on workload. These numbers are SGLang/FP8 results, not predictions for our EXL3 target, but they justify a bounded local gate.
- ExLlamaV3 already has `DFlashDraftModel`, target-state export, target embedding/lm-head reuse, block drafting, and accepted-state draft-cache updates.

At the current 64k baseline cost, the total draft-plus-verify break-even budgets are:

| Effective emitted tokens/window `T` | Break-even iteration cost |
|---:|---:|
| 3.0 | 143 ms |
| 3.56 | 170 ms |
| 4.5 | 215 ms |
| 6.0 | 287 ms |
| 8.0 | 382 ms |

Unlike MTP D2, DFlash may therefore win with the existing eager verifier; a quality-safe outer verifier graph is not a prerequisite.

## 2. Drafter footprint and quantization strategy

The Hugging Face file is about 7.45 GB BF16 and describes 3.7B total parameters, but it includes standalone target embedding and lm-head copies. ExLlamaV3's DFlash path reuses the attached target's embedding and lm-head, so those duplicate tensors must not be included in the loaded/converted production component.

Expected independently loaded drafter weights are roughly 1.8B–2.0B parameters:

| Drafter format | Rough loaded-weight budget |
|---|---:|
| BF16 | 3.6–4.0 GB |
| EXL3 4.0bpw | 1.0–1.2 GB |
| EXL3 3.0bpw | 0.8–1.0 GB |

These are planning estimates, not measured allocations. Record actual loaded bytes and per-device free VRAM.

The full-attention draft KV cache is separate and can dominate at high context. With five draft layers, 64 KV heads, head dimension 64, and FP16 K/V, the 64k cache is approximately 5 GiB. Quantizing weights does not shrink this cache. Start with a 4.0bpw drafter to protect acceptance, then consider a separately configurable quantized **draft** cache only after the FP16-cache path wins. Do not force the target cache format to change merely to quantize the draft cache.

Do not run a 3bpw/4bpw sweep. The first and only fast-iterate candidate is 4.0bpw. Try 3.0bpw later only if 4.0bpw is already a production-quality win and memory still matters.

## 3. Current verifier status

### What exists and is usable

The GLM generic multi-token target verifier exists and has completed coherent sparse D2 runs. Its production-relevant eager form uses:

```bash
GLM_MTP_GENERIC_VERIFY=1
GLM_MTP_TV_EXTEND=1
GLM_MTP_TV_GRAPH=0
```

The grouped small-S MoE implementation reduced the isolated 32k D2 window from about 79 ms to about 72 ms. The eager verifier did not win reliably with MTP because acceptance was too low, not because eager multi-token verification was inherently incoherent.

### What remains unsafe

The outer CUDA-graphed sparse verifier is not production-qualified. Stale cache length, OOB, IndexCache boundary publication, unordered top-k replay, and request-lifetime bugs were found and partly or fully repaired. Nevertheless, post-fix 3.0bpw 64k outer-graph gates with captured `torch.topk` still generated malformed/repetitive text at 27.6–27.7 tok/s.

Therefore:

- Start DFlash on the quality-safe eager target verifier.
- Do not use `GLM_MTP_TV_GRAPH=1` for the first DFlash speed or correctness decision.
- Revisit graphing only if eager DFlash is coherent and close to, but below, the promotion bar.

### Missing DFlash-to-GLM routing

The generic Generator accepts DFlash drafts, but GLM's explicit decode-like verifier contract is currently entered only under `self.mtp_draft`. Without a change, DFlash falls through to an ordinary `seqlen > 1` GLM forward, which is prefill-like and is not the qualified verifier path.

Generalize the concept from "MTP verify" to "GLM speculative verify" for any supported drafter. The DFlash window must receive:

```text
glm_forward_mode = target_verify
glm_verify_num_tokens = draft_len + 1
glm_verify_cache_locs = explicit [current, future...] cache locations
glm_verify_positions = explicit [current, future...] positions
glm_verify_allow_mask = explicit verifier causality metadata, if required
```

The same generalized condition must cover fast acceptance, profiling counters, grouped verifier MoE, rewind, and cache/state publication. Keep MTP's production draft-only behavior unchanged.

## 4. Assumptions to break deliberately

Before claiming a speed result, test these assumptions:

1. **Architecture compatibility:** the checkpoint's five target snapshots `[1, 20, 38, 56, 75]` map to the intended post-layer GLM states in ExLlamaV3. The DFlash config loader currently offsets architecture module indices by one; validate the actual exported tensors rather than trusting names.
2. **Target quant mismatch:** the drafter was trained against GLM-5.2 FP8, while production uses EXL3 3.0bpw MUL1. This cannot corrupt target correctness when verification is correct, but it may lower acceptance substantially.
3. **Drafter quantization:** 4.0bpw may change draft tokens and acceptance. Compare draft logits/tokens against BF16 on a small fixed fixture before the full benchmark; this is a correctness/acceptance probe, not a second performance configuration.
4. **S=16 verifier shape:** the existing GLM path was exercised mainly at S=2–3. Verify cache positions, causal masking, indexer K-cache append, target cache rewind, and accepted-prefix commit at S=16.
5. **Verifier MoE dispatch:** the grouped small-S path or normal EXL3 dispatcher must choose an efficient and correct batched path at S=16. Do not assume the D2 kernel decision remains optimal.
6. **Target-state export:** five state snapshots must remain valid across layer-split devices and request reuse. Test fresh request, second request in the same process, full acceptance, early rejection, and zero accepted draft tokens.
7. **Draft KV cache:** after partial acceptance, the DFlash cache must exactly represent the accepted prefix and no rejected future rows.
8. **Prompt pipeline:** current F7 wavefront prefill rejects DFlash jobs. Initial DFlash TTFT will therefore be sequential unless Phase 6 is implemented.
9. **Workload dependence:** the checkpoint is English/code/math-heavy and non-thinking. Measure natural text representative of actual usage; do not promote from padded text or code-only acceptance.

## 5. Phase 0 — artifact and tensor audit

**Handover status: COMPLETE.** See Section 0 and
`GLM/DFLASH_ARTIFACT_AUDIT_2026-07-11.md` for the exact hashes, tensor inventory,
parameter counts, target-state mapping, tokenizer match, and compiler exclusion
of the duplicate target embedding/lm-head.

No GPU benchmark yet.

1. Pin the exact Hugging Face revision.
2. Inventory safetensor keys and shapes.
3. Confirm which embedding/lm-head tensors are ignored because the target supplies them.
4. Confirm the five target layer IDs and exported state convention.
5. Calculate actual independent parameter count and projected EXL3 bytes.
6. Check tokenizer/vocabulary identity with the production GLM target.

**Gate:** architecture/config loads without remote-code dependence, vocabulary and hidden size match, target-state mapping is unambiguous, and the conversion tensor inventory contains every DFlash module ExLlamaV3 instantiates.

## 6. Phase 1 — generalize the GLM verifier contract

Make the smallest runtime change needed to route DFlash through GLM target verification.

### Required changes

1. Add one internal predicate for an active GLM multi-token speculative window instead of repeating `self.mtp_draft` checks.
2. Use it to install explicit target-verify positions and cache locations for DFlash.
3. Allow the existing greedy fast-accept path and per-position acceptance counters for DFlash.
4. Ensure `p_export_states` retains all five DFlash target snapshots.
5. Keep DFlash `update_kv_from_target()` aligned to accepted lengths.
6. Preserve the existing GLM MTP draft-only default and all its escape hatches.

### Tests

- Parameter construction for DFlash block sizes 2 and 16.
- Full accept, reject at position 1, reject in the middle, and reject at the tail.
- Correct target and draft cache lengths after every case.
- Correct explicit position/cache-location tensors across a page boundary.
- Second request in the same process does not reuse stale exported state or graph buffers.
- Existing MTP draft-only and generic-verifier tests remain unchanged and pass.

**Gate:** focused tests pass, an S=16 minimodel verifier matches sequential target verification on accepted tokens/top-k within the documented EXL3 drift policy, and no cache row survives beyond the accepted prefix.

## 7. Phase 2 — quality-safe S=16 verifier cost gate

**Result: REOPENED; prior conclusion invalid.** The minimodel passed exactly.
The production 33,024-token run measured 202.543 ms at S=16, but its parity arm
compared different numeric stacks and its cost was neither profiled nor measured
at smaller window sizes. Keep the 202.543 ms point as a real S=16 observation,
not a verifier-correctness verdict or a DFlash stop decision.

Before paying the draft-model load/quantization cost, adapt the verifier-window harness to exercise a synthetic 15-token draft through the real production GLM target.

Use the single 32k sparse/high-context configuration, exact production placement, eager outer verifier, and natural prompt. The diagnostic must report prompt prefill and TTFT alongside verifier-window timing; it must not be advertised as end-to-end decode throughput.

Measure:

- total S=16 target verifier wall time
- per-device stage time
- MoE, MLA/gather, indexer/top-k, projection, and host/acceptance components
- kernel count and dispatch gaps if the window exceeds the preliminary budget
- sequential-verification token/top-k comparison
- cache lengths before verify, after speculative write, and after rewind

**Preliminary go/no-go:** continue if the quality-safe eager S=16 target window is no more than about 140 ms, or if profiling shows a simple already-validated dispatch choice can bring it under 140 ms. This leaves roughly 30 ms for drafting/bookkeeping at `T=3.56`. A slower window may still win at high acceptance, but do not speculate; require measured DFlash acceptance before more verifier optimization.

## 8. Phase 3 — quantize one DFlash candidate

**Handover status: conversion and standalone load COMPLETE; attached-target
quality/acceptance fixture COMPLETE.** The completed candidate is
`/mnt/nvme2n1/gallama2/models/GLM-5.2-DFlash-exl3-4.0bpw-mul1`. Do not create a
second bitrate/codebook candidate before the pending BF16-versus-EXL3 acceptance
gate. The standalone load verifies tensor completeness and duplicate exclusion,
but does not satisfy the finite attached-target forward or acceptance portions
of the Phase-3 gate.

Quantization/conversion is long-running and must run in tmux with a persistent log under `/home/remichu/logs`.

1. Convert only the independently used DFlash modules; do not duplicate target embedding/lm-head tensors.
2. Quantize the first candidate at 4.0bpw.
3. Preserve the checkpoint config and pinned source revision in the output metadata.
4. Run the existing compile/load tensor-completeness checks.
5. On a small fixed fixture, compare BF16 versus EXL3 draft top-1 tokens, top-k overlap, and block acceptance against the same target states.

**Gate:** the quant loads through `DFlashDraftModel`, produces finite outputs, uses the attached target embedding/lm-head, and does not show a catastrophic block-acceptance loss on the fixed fixture. Do not require exact BF16 draft logits.

**Result:** PASS for quant fidelity, poor checkpoint acceptance on one fixture.
BF16 versus 4bpw agreed on 14/15 draft tokens with top-16 overlap 14.93/16 mean,
minimum 13. Both formats accepted zero drafts on the fixed 4k natural prefix,
so quantization did not cause the acceptance loss. Proceed to exactly one 32k
production D3 gate to decide the representative `T>=3` viability rule.

## 9. Phase 4 — first end-to-end 32k sparse gate

**Result: FAILED VIABILITY / STOP CHECKPOINT.** Production D3 emitted
`T=48/33=1.455`, far below 3.0. It decoded at 9.11 tok/s versus the same-process
21.50 baseline (-57.6%). Both arms were coherent. DFlash sequential prompt
ingestion also regressed TTFT from 22.18s to 94.37s. Do not profile, graph,
change bitrate, increase depth, run 64k, or add DFlash pipeline work for this
checkpoint.

Run one same-process A/B:

1. Production non-speculative target baseline.
2. Quantized DFlash with 15 draft tokens and the eager S=16 target verifier.

Use exact placement and the production sparse/high-context stack. Keep the outer decode/target-verifier graph off. Use natural text, not padded input. The first fast-iterate run is one configuration only: 4.0bpw drafter, FP16 draft cache, block size 16.

Record in `GLM/experiment_result.md`:

- exact target and draft model paths/revisions
- exact command, commit, GPU map, placement, reserve, and allocator setting
- target and draft per-device memory
- cache size, prompt length, chunk, warm/measured tokens, and sparse knobs
- prefill tok/s and TTFT for both arms
- decode tok/s for both arms
- DFlash forward time, target verifier time, acceptance/bookkeeping time, and total iteration time
- accepted draft-token histogram by position 1–15
- accepted/rejected totals
- `T = emitted target tokens / speculative windows`
- coherent generated text and diversity symptoms

### 32k decision gates

Correctness gates are mandatory:

- coherent, non-degenerate generation
- no OOB, illegal memory access, stale cache, or request-reuse failure
- target-verified output semantics; draft disagreement may reduce speed but must not alter correctness

Speed gates:

- `T >= 3.0` for viability
- DFlash decode must beat the healthy same-session baseline; target at least +10% before promotion work
- prefill/TTFT must be reported even though the current no-pipeline DFlash path is expected to regress

If `T < 3.0`, stop. The FP8-trained draft does not match the EXL3 target/workload well enough, and verifier scheduling is not the limiting factor.

If `T >= 3.0` but decode loses, profile one iteration and rank only measured costs. Do not immediately start graph work.

## 10. Phase 5 — promotion-quality repeat

Only after the first 32k run beats baseline:

1. Repeat the same-process A/B for three runs without changing configuration.
2. Use the median decode throughput and median `T`.
3. Include at least one representative chat/instruction prompt in addition to the natural-text fixture.
4. Verify a second request in the same process.

**Promotion gate:** median DFlash decode is at least 10% above the healthy same-session baseline, every run is coherent, no run has `T < 3.0`, and the result is not explained by an abnormally slow baseline.

## 11. Phase 6 — restore high-context prefill performance

DFlash cannot be a production 64k win if it destroys TTFT. The current wavefront prefill excludes draft models because DFlash needs five intermediate target states and must populate its draft KV cache.

Design a bounded-memory DFlash pipeline path only after decode wins at 32k:

1. Export the configured target snapshots for each prompt chunk.
2. Retain each snapshot until its cross-device transfer and DFlash input projection complete.
3. Avoid retaining all five full-prompt states; keep only a bounded number of in-flight chunks.
4. Update DFlash K/V in prompt order after all five snapshots for a chunk are available.
5. Preserve wavefront overlap among target segments where dependency-safe.
6. Reuse the corrected boundary-source lifetime and per-segment completion protocol from the promoted 64k target pipeline.
7. Invalidate all DFlash/export temporary state at `_glm_begin_sequence()` or the appropriate generic request boundary.

Gate with the existing pipeline policy: fresh eager comparison, teacher/top-k metrics within the accepted EXL3 drift envelope, coherent generation on multiple fixtures, second-request reuse, and both prefill and decode throughput.

## 12. Phase 7 — 64k production gate

After pipeline-compatible DFlash prefill passes:

- production 3.0bpw MUL1 target
- exact 64k 8-GPU placement
- quantized 4.0bpw DFlash
- sparse gather prefill/decode
- block size 16 / 15 drafts
- eager outer target verifier
- same-session baseline and DFlash arms

Promotion requires coherent generation, bounded target-relative quality, no reuse failure, a real decode win, and no material TTFT regression from the promoted non-DFlash pipeline baseline.

## 13. Graphing is last, not first

Consider a DFlash target-verifier graph only when all of the following are true:

1. Eager DFlash is coherent.
2. `T >= 3.0` is stable.
3. Eager DFlash is within 10% of the non-speculative baseline or already wins and profiling shows graph dispatch as the dominant remaining cost.
4. A specific post-fix graph/eager divergence has been localized.

Do not reuse the old direct sparse outer graph merely because its D2 timing was attractive. Any graph candidate must pass sequential/eager parity probes, two-request lifetime checks, teacher metrics, and free generation before its speed is counted.

## 14. Stop conditions

Stop DFlash work for the current checkpoint if any of these holds after the bounded gates:

- EXL3 target acceptance yields `T < 3.0` on representative natural/chat text.
- Quality-safe S=16 eager verification plus draft cost cannot fit the measured break-even budget.
- 4.0bpw draft quantization catastrophically lowers acceptance versus BF16.
- Draft KV memory cannot fit without changing the qualified target placement.
- Pipeline-compatible prompt ingestion cannot recover acceptable 64k TTFT.

Do not compensate for a low-acceptance checkpoint with deeper blocks, stale target selections, relaxed verification, or workload-specific padded prompts.

## 15. Commit and experiment discipline

- Every conversion, correctness probe, verifier microbenchmark, and end-to-end run is logged in tmux and recorded in `GLM/experiment_result.md`.
- Performance entries always include both prefill/TTFT and decode, plus generation quality.
- Reference numbers use exact placement YAML.
- Each completed implementation/test/docs unit is committed separately.
- Do not mix DFlash results into the root MiniMax `experiment_result.md`.

## 16. Immediate next action

The corrected bounded plan is complete. Stop DFlash work for this checkpoint
because representative 32k natural D3 acceptance yields T=1.455. Preserve the
4bpw artifact and verifier/benchmark infrastructure for a future better-aligned
checkpoint, but do not quantize another draft, increase depth, start graph or
pipeline work, extend grouped-MoE scratch, or run 64k.

## 17. References

- Checkpoint and reported acceptance/speed: <https://huggingface.co/UCloud-org/GLM-5.2-FP8-DFlash>
- DFlash method/runtime project: <https://github.com/z-lab/dflash>
- DFlash paper: <https://arxiv.org/abs/2602.06036>
- Local MTP verifier measurements: `GLM/PLAN_MTP_SPARSE_SPEED_WIN_2026-07-09.md`
- Local verifier redesign proposal: `GLM/PROPOSAL_MTP_BEAT_BASELINE_2026-07-09.md`
- Full local experiment history: `GLM/experiment_result.md`
