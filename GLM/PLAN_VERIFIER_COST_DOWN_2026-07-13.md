# PLAN — Getting verifier cost down after the Lever A–D fan-out (2026-07-13)

**Author context:** post-fan-out review of `PLAN_MTP_WINNING_2026-07-13.md` §10–13 and the
2026-07-13 experiment record, cross-checked against `/mnt/nvme2n1/gallama2/minimaxm3/{sglang,vllm}`,
the DS4 DSpark consolidation study (`minimaxm3/rtx6kpro/optimization/dspark-upstream-consolidation.md`),
and `~/blackwell-llm-docker` (the lab's own SM120 serving stack).

## 0. TL;DR

1. **The S=4 generic-MTP window is done.** Post Lever A+B it sits at 92–93 ms against an
   ~80 ms honest floor, and no remaining in-window item clears the plan's own ≥2 ms bar
   (MoE 34.9 honest, dense 15.8 and b12x attn 11.9 at floor, Levers C/D measured at
   0.2–1.0 ms and killed). Stop attacking it directly.
2. **The S=8 window — the one DSpark needs — was never modernized.** The 165.3 ms figure
   (2026-07-11) predates Lever A/B, and every fast verifier surface added since is
   hard-gated to S≤4/5: the fused scorer kernel rejects rows>5
   (`glm_idx.cuh` launcher, `glm_idx.cu:479`), its dispatch requires `2 <= s <= 5`
   (`mla.py:3798`), the score-kernel default is `2 <= s <= 5` (`mla.py:278-283`), the
   full-score gate is `1 < s <= 4` (`mla.py:3881`), and the **grouped verify MoE caps at
   `TEMP_ROWS_GRAPH = 32` slots** (`block_sparse_mlp.py:24`, checked at `:1360-1368`) —
   with top_k=8 that is exactly S=4. S=5 (40 slots) and S=8 (64 slots) silently fall back
   to the per-slot expert loop. The grouped kernel itself has **no** slot cap
   (`exl3_gemv.cu:648-700` only checks buffer sizes).
3. **Two cheap changes should take S=8 from ~165 ms to ~130–140 ms:** widen the grouped-MoE
   workspace to 128 slots (~5 MiB/device), and dispatch the existing fused scorer at
   S=6..10 by splitting rows into two ≤5-row launches (zero new CUDA; K is read twice,
   cost ≈ 2× the proven 40/42/126 µs calls vs ~1.0/1.5/3.9 ms legacy per call).
4. **The rest of the verifier economics is rows, not milliseconds.** Verifier cost per
   emitted token is `window(S)/T`. The reference stacks manage S, they don't just shrink
   windows: vLLM's DS4 DSpark production config verifies **5 of the 7 trained proposals**
   (crop-after-draft, which preserves acceptance, vs upstream truncation which loses it),
   and sglang ships an adaptive controller
   (`target_steps = clamp(round(ema_accept_len) + 1, min, max)`, EMA α=0.2, hysteresis —
   `speculative/adaptive_spec_params.py:146,158,187`; same feature as the blackwell repo's
   "adaptive speculative decoding" bullet). Our 64k loss is exactly the missing
   controller: D2 window 87.4 ms is fine; T=1.778 is not.
5. **Projection:** V1+V2 put fixed S=8 at ~130–140 ms (break-even needs T≈3.6–3.8 — thin);
   adding DSpark confidence cropping at S̄≈4–5 gives ~105–115 ms (break-even T≈2.9–3.3
   including a 15–20 ms draft). The existing "continue only if local T ≥ 3.5" DSpark gate
   remains the right decision point, and V1+V2 are what make passing it worth anything.
6. **Final DSpark result: NO-GO for both available checkpoints.** The original
   block-8 checkpoint's exact 32k gate produced T=1.017 and
   `20.72 -> 7.90 tok/s` (-61.9%); an 8k control produced T=1.034 and `23.88 -> 8.26`
   (-65.4%). Full raw-backbone parity against pinned native Speculators BF16
   matched 7/7 proposals at both 256 and 8192, so this is not a port-semantics
   failure. A streamed native-BF16 target audit later got the same sampled p1
   count (3/5) as EXL3, showing that checkpoint quality and target
   representation can both contribute; the stronger single-cause diagnosis is
   not proven. The user-suggested siro1 epoch-6/NVFP4 block-16 checkpoint also
   passed native 15/15 port parity and raw/quant parity, but its 256-token
   full-dense gate accepted **0/765** drafts: T=1.000 and `27.95 -> 6.78 tok/s`
   (-75.7%). A matched local-Python completion diagnostic improved alignment to
   p1=0.263 and T=1.368, but still measured only `28.13 -> 8.65 tok/s`
   (-69.3%). V3 is not funded for either source, no confidence policy artifact
   should be created, and the siro1 32k gate is decision-irrelevant.

### Day-0 outcome (2026-07-13 12:24–12:34 +08): V1 + V2 PASS

Both Day-0 levers passed and are retained for eager generic target verification:

- **V1:** verifier MoE workspace defaults to 128 slots. Roll back allocation to the former
  32 slots with `GLM_MTP_VERIFY_MOE_TEMP_ROWS=32` before process start.
- **V2:** S=6..10 uses two balanced launches of the existing fused scorer; S=2..5 retains
  the exact prior single-launch call. The parent score/full-score defaults now cover S<=10.
- **S=8 decisive same-process result:** `168.301 ms` ungrouped+legacy -> `152.373 ms`
  grouped+legacy (**V1 -15.928 ms, PASS**) -> `122.777 ms` grouped+chunked-fused
  (**V2 -29.596 ms, PASS**). Grouped versus ungrouped full-model logits were bit-exact.
- **Component parity/latency:** S=8 top-2048 sets were exact on SM120/SM89/SM86; combined
  two-launch times were `79.4/82.9/248.8 us`, inside the `300/800 us` gates. S=4 remained
  on the promoted single launch at `40.6/46.1/123.9 us`.
- **S=4 no-regression:** combined window `86.259 ms`, below the prior 92–93 ms range.
  **S=16:** V1 helps the deliberately per-slot arm (`290.224 -> 259.009 ms`), while V2 is
  correctly out of scope; against the actual threshold-4 fused-batch path the combined
  difference is only `2.083 ms`, so do not claim an S=16 promotion.

One premise needed correction during the gate: the runtime default
`EXL_BSM_F_THRESHOLD=4` sends S=8 to the fused-batch MoE arm, rather than the per-slot
fallback assumed above. The harness therefore measured both the plan's threshold-17
per-slot/grouped arms and honest threshold-4 controls in the same loaded process. The
combined S=8 path still beat threshold-4+legacy by `66.065 ms`; after applying V2 to both,
grouped MoE beat threshold-4 fused-batch by `37.761 ms`.

The required end-to-end 32k D7/S=8 sparse integration gate was coherent and cache-safe:
baseline `1600.8 prefill / 20.40 decode tok/s`; combined MTP D7 `1679.7 / 14.07`, derived
window `131.0 ms`, T=1.844, `unique=44`, `max_run=1`. This validates the S=8 verifier
integration but **does not promote D7 MTP**: the full-MoE draft's low acceptance made it
31.0% slower. It is not a DSpark acceptance result. Proceed to V4/DSpark sequencing as
planned; do not reopen S=4 work.

### Day-1 outcome (2026-07-13 12:54-12:57 +08): V4 NO-GO

The adaptive generic-MTP controller failed its first and permanent 64k gate and was
removed. In the exact draft-Q8 D2 shape, the same-session target-only control measured
`1620.2 prefill / 27.10 decode tok/s`; the adaptive arm measured `1628.6 / 9.27`,
**65.8% slower**, with coherent generation. The policy did reach its intended floor:
depth counts were off/D1/D2 `44/4/11`, with D2 -> D1 -> off and one periodic D1
re-probe. The blocker was state reconstruction, not controller arithmetic: safely
backfilling the 32 target-only rows through the stateful MTP head before re-entry cost
**3494.7 ms**. Advancing the full-MoE draft continuously would instead tax every
target-only token, defeating the fallback.

This exceeds the predeclared >2% kill threshold, so the conditional 32k code gate was
correctly skipped. No adaptive runtime flag, controller, or cache-backfill branch remains.
Do not retry generic depth-zero/re-probe control unless there is a materially cheaper
cache-only draft-state update. Continue the DSpark track; its confidence cropping occurs
before target verification and does not depend on abandoning/reconstructing draft state.
That was the next action at 12:57; the later Phase-5 result below closes DSpark
NO-GO for the production target.

### DSpark prerequisite outcome (2026-07-13 13:59 +08): Phases 1-3 PASS

V3 has cleared its output-head/reference prerequisite. The raw checkpoint BF16 lm head,
rank-256 Markov recurrence, and confidence head now load through an explicit
`DSparkOutputHead`. On a deterministic eight-row real-weight fixture, ExL matched pinned
official Speculators exactly for all seven proposal IDs, base/Markov-biased logits,
confidence logits, and sigmoid probabilities; the sibling vLLM Markov algebra was also
bit-exact. The proposals were `[9850,38746,93870,20,98244,127011,80364]`, and focused
tests passed 20/20. This is a component correctness gate, not an acceptance or speed
result. Phase 2 now also reuses the DFlash backbone/cache and the existing GLM S=2..8
target verifier without adding a second speculative loop. Its 96/96 CPU gate covered
full S=8 acceptance, first/middle/tail rejection, K=1/4/7 suffix windows, shifted target
exports, request isolation, and unchanged DFlash/MTP verifier tests. Dynamic mode is
locked behind a provenance-bearing frozen policy artifact; fixed/shadow still verify all
seven proposals. This is still not an acceptance or speed result. V3 remains conditional
on the BF16 backbone/tap smoke and fixed-depth 32k shadow calibration before confidence
may crop a verifier window.

The Phase-3 raw-BF16 GPU gate has now passed beside the production MUL1 target. All five
shifted exports, projected target state, eight-row draft state, draft K/V, confidence,
target verification, rewind, and two-request reuse were finite and cache-safe. The
shifted map matched an independent vLLM projection reference at `0.001953` max absolute
error; the deliberately wrong unshifted map missed by `1.8003`. Official
Speculators/vLLM output-head parity remained exact, and both generated streams were
coherent with partial acceptance. This remains a 256/192-token correctness smoke, not a
32k acceptance or speed result. Phase 4 is now the single 8-bit MUL1 conversion; V3
still wires in only after the Phase-5 fixed-depth 32k shadow calibration produces a
frozen cost artifact.

### DSpark quant prerequisite outcome (2026-07-13 14:50 +08): Phase 4 PASS

The sole 8-bit MUL1 candidate is complete and frozen: 4.6 GiB, 175 tensors, exactly 37
MUL1 linears, with embedding/Markov/confidence/norm tensors retained in BF16. Repeated
identical-state raw-versus-quant gates matched 7/7 proposal IDs and every base/biased
top-1, kept top-32 overlap at least 0.96875, confidence max drift at most 0.00153, and
diagnostic depth agreement 4/4. The artifact plus its 33,024-token FP16 cache fits beside
the exact production target placement with 11.83 GiB free on cuda:0. Two-request real
generation is finite at the semantic boundaries, coherent, cache-continuous, and exercises
partial acceptance. This is still not a 32k speed/acceptance result. Phase 5 is now the
immediate next gate: one same-process natural-text target-only versus fixed-D7 shadow
calibration with the eager S=8 verifier, followed by V3 only if its held-out cost replay
predicts a win. This paragraph records the 14:50 state; the completed Phase-5
outcome follows.

### DSpark Phase-5 outcome (2026-07-13 15:27 +08): NO-GO; V3 skipped

The exact post-lifetime-fix 32k run measured target-only `368.2 prefill / 20.72
decode tok/s` versus fixed-D7 DSpark `370.5 / 7.90` (-61.9%), with coherent
generation on both arms. Across 59 windows p1..p7 was `0.017/0/0/0/0/0/0`, T
was 1.017, and total window time was 128.7 ms. The single 8k in-distribution
control reproduced the failure: `23.88 -> 8.26` (-65.4%), p1 0.034, p2..p7
zero, T 1.034, coherent.

One final independent audit used the raw checkpoint and pinned native
Speculators BF16 model definitions rather than the sibling vLLM backbone. ExL
matched every proposal at 256 and 8192 tokens (14/14 total), with final-state
cosine `0.999978/0.999944` and confidence max delta `0.00151/0.00222`. The port
semantics are therefore not the acceptance blocker.

At 32k, even oracle K=1 has only `1.017 * (1000/20.72) = 49.08 ms` total
break-even budget, while the unchanged quality-safe eager S=2 verifier alone
costs 83.4 ms before drafting. Larger K cannot increase observed T because
p2..p7 are zero and verifier cost is nondecreasing. V3 confidence cropping,
the remaining cost-curve calibration, Phase 6, and all depth/format sweeps are
therefore decision-irrelevant and skipped. Retain V1/V2 and the reusable DSpark
implementation, but reopen this checkpoint track only with a draft trained
against the production target or a materially closer representation.

### Post-close target audit and siro1 epoch-6 outcome (2026-07-13 17:16 +08): also NO-GO

The diagnosis was tightened after review. Full dense Phase-5 controls showed
the old checkpoint already at T=1.200 / `28.13 -> 11.74 tok/s` at 256 and
T=1.071 / `28.21 -> 10.26` at 2k, so sparse attention and long context are not
required for failure. A streamed native-BF16 GLM target then compared the old
checkpoint at five real WikiText anchors: native BF16 and production EXL3 both
accepted p1 on 3/5 anchors. Deep EXL3 taps did drift from native (layer-69
cosine 0.95695), but sampled p1 count did not improve under native. The bounded
conclusion is port-correct, poor production pairing; checkpoint quality versus
target-representation shift is not separable from these samples.

The user-suggested `siro1/glm-5.2-dspark-preview` epoch-6 checkpoint was a
materially different candidate: trained against NVIDIA GLM-5.2 NVFP4, block
size 16 / 15 proposals, same five target taps. Runtime block-size support,
source audit, pinned native Speculators output-head and full-backbone parity,
and an 8-bit MUL1 conversion all passed. On an identical captured target state,
raw versus quant matched 15/15 proposals, every base/biased top-1, minimum
comparable top-32 overlap 0.90625, and confidence max delta 0.00169.

The decisive same-process 256-token fully dense gate was nevertheless worse:
target-only `135.7 prefill / 27.95 decode tok/s` versus fixed D15/S16
`225.5 / 6.78`, with coherent generation on both arms. Across 52 verifier windows,
p1..p15 were all zero, accepted/rejected was `0/765`, T=1.000, and derived
window cost was 147.5 ms. That is a **75.7% decode loss** before sparse or long
context enters. With zero accepted drafts, no confidence crop or 32k sparse run
can change the decision, so this candidate is also closed.

A deliberately short matched code-completion diagnostic then tested the user's
lower-entropy-workload hypothesis without escalating to 32k. On the same target,
placement, D15/S16 draft, and 256-token full-dense shape, p1 rose to 0.263 and
T to 1.368 (14 accepted drafts over 38 windows). This is real workload-dependent
alignment, but decode was still `28.13 -> 8.65 tok/s`, a **69.3% loss**. Both
arms produced the same coherent local-Python continuation in the displayed
sample. Code structure helps acceptance, but nowhere near enough to amortize the
158.3 ms verifier window; the no-go and skipped 32k escalation remain unchanged.

## 1. Where the window actually is today

| shape | window | source | state |
|---|---:|---|---|
| S=4 generic MTP, 32k | **92–93 ms** | Lever A/B gates 2026-07-13 | at ~80 ms floor; +26.5% vs graph bar when T=3.18 (code) |
| S=3 (D2), 64k draft-Q8 | 87.4 ms | 11:22 entry | window fine; loses on T=1.778 |
| S=8 (DFlash/DSpark shape), 32k | **165.3 ms** | 2026-07-11 | pre-Lever-A/B, ungrouped MoE, legacy scorer |
| S=16 (DFlash), 32k | 209.9 ms | 2026-07-11 | same |

Post-A/B S=4 device composition (from the 99.3 ms nsys decomposition minus measured
savings): MoE 34.9, dense 15.8, attn 11.9, glue ~8.5, misc ~7, draft 4–6, score ~2.5,
host ~7. Every one of these was probed this week; the largest unexplored delta in the
whole program is the S≥5 modernization gap above.

## 2. Ranked levers

### V1 — Grouped verify MoE for S=5..16: widen `TEMP_ROWS_GRAPH` 32 → 128 (top priority)

**What:** `block_sparse_mlp.py:24`. Workspace cost at 128 rows ≈ 5 MiB/device
(temp_hidden 256×5120 fp16 + temp_interm 256×I fp16 + temp_activa/out) — allocate via the
existing `g_tensor_cache` path; keep an env to restore 32 if cuda:0's 64k headroom
complains. The `use_grouped` condition already sizes off the buffers, so nothing else
changes; `exl3_gemv_mgemm_gr_grouped` scales its grid with `num_slots` and has no cap.
Note it also refuses graph capture — irrelevant, the verifier is permanently eager.

**Why credible:** this is item #1 of `RECOMMENDATION_DFLASH_SPEED_2026-07-11.md` §3.3
("32 → 128 expert slots, S=4–16, target S8 ≤ ~120 ms"), never implemented. Lever D's
microbench showed grouped S=4/S=1 at 1.98–3.0× (vs ~4× ungrouped honest scaling), and
route collisions grow with S (28.4% duplicate slots already at S=4), so grouped
amortization improves at S=8. Also silently fixes D4/S=5 (40 slots), which today drops
out of the grouped path — a prerequisite the old D4 note ("only meaningful after S≤4
surfaces are widened") already anticipated.

**Gate:** `bench_dflash_verify_window.py` S∈{4,8,16} same-session, exact output parity
grouped vs ungrouped, S=8 window −15 ms or better. **Kill:** <5 ms. **Effort:** ~½ day.

### V2 — Fused S-row scorer at S=6..10 by row-chunked dispatch (no new CUDA)

**What:** in the `fused_score_rows` dispatch (`mla.py:3796-3801` and
`_glm_indexer_prefill_score_kernel`), for `6 <= s <= 10` call the existing
`glm_idx_fused_score_rows` twice on row slices (4+4 for S=8) with sliced
`q/positions/out`. K-cache is read twice per layer (~8.4 MB extra at 32k — µs-scale).
Register pressure is why ROWS>5 can't be one launch (acc[ROWS][32] floats/thread); the
two-launch split needs zero kernel changes. Widen the three S-gates
(`_glm_mtp_tv_indexer_score_kernel_enabled`, the `2 <= s <= 5` condition, the
`1 < s <= 4` full-score gate) to ≤10 behind the same env family, keeping S=2..5 dispatch
byte-identical to the promoted Lever A path.

**Why credible:** the legacy per-call cost is linear in S (grid.y = s, K re-read per
query): measured 493/738/1926 µs at S=4 → ~1.0/1.5/3.9 ms at S=8 per call. Lever A
removed 14.0 ms/window at S=4 on this exact surface; at S=8 the surface roughly doubles.
Expected S=8 saving: **~15–30 ms/window**, on top of V1.

**Gate:** the Lever A ladder rerun at S=8 — fixture-exact top-2048 sets on all three
arches, component ≤300 µs SM120 / ≤800 µs SM86 per (split) call, then S=8 window A/B
−10 ms. **Kill:** <5 ms. **Effort:** ~½–1 day.

### V3 — DSpark confidence-cropped verify depth (NO-GO: not funded)

**What:** wire the already-tested `DSparkDepthPolicy` (Phase 1, 18/18) so each window
verifies only the contiguous proposal prefix whose expected emitted tokens per measured
window cost clears the marginal gate — draft the full trained block of 7 (cheap parallel
backbone), verify K≤7.

**Why credible:** direct production precedent — the lab's own DS4 DSpark config serves
`num_speculative_tokens: 5` against a block of 7+, and the consolidation study documents
that crop-after-full-block-draft preserves acceptance while upstream's truncated draft
loses it. With measured per-position acceptance decaying ~0.74/0.49/0.30/0.18/0.10
(DS4), positions 6–7 buy ~0.1 expected tokens for ~11 ms/row — cropping them is free
speed. Effect at S̄≈4–5: window ~105–115 ms instead of ~130–140 fixed-S8.

**Gate:** unchanged from the DSpark plan — fixed-depth acceptance first, cropping A/B
second, T-loss ≤0.15 for ≥20 ms window saving. **Effort:** already budgeted in the DSpark
plan; V1+V2 are its prerequisites to make the arithmetic winnable at all.

**Outcome:** The prerequisite fixed-depth gate failed with T=1.017 at 32k and
T=1.034 at 8k. Since even oracle K=1 exceeds its break-even budget before
draft cost, confidence cropping cannot win and was not run.
The later siro1 block-16 source did not reopen V3: its matched 256-token dense
natural-text gate had p1..p15 all zero and T=1.000. A matched code-completion
diagnostic raised T to 1.368 but still lost 69.3% decode, so it also does not
fund confidence cropping.

### V4 — Adaptive depth controller for generic MTP (**NO-GO 2026-07-13**)

**What:** port sglang's controller semantics to `iterate_draftmodel_mtp_gen`: EMA of
accepted length (α=0.2), `target_depth = clamp(round(ema)+1, 0, 3)`, down-hysteresis so
one bad window doesn't thrash, re-probe upward every N windows. Depth 0 = fall back to
the graphed non-MTP step (the +38% dividend path).

**Why credible:** every 64k loss this week is T-bound with a healthy window (87.4–97.6 ms);
32k code is +9.5–26.5%. sglang ships exactly this (`adaptive_spec_params.py`), and the
blackwell repo carries it as a headline feature. This converts Lever A's banked win into
a promotable serving default with a never-worse floor, without touching the verifier.

**Gate:** 64k natural same-session: controller arm ≥ non-MTP control −1% (never-worse),
and 32k code arm retains ≥ +8%. **Kill:** controller arm loses >2% at 64k. **Effort:** ~1 day.

**Outcome:** Killed at the 64k gate (`27.10 -> 9.27 tok/s`, -65.8%). The controller
correctly fell to depth zero, but its required 32-row draft-cache catch-up before an
upward probe cost 3.495 seconds. The experimental implementation was removed and the
32k code gate was not run.

### V5 — Cross-layer indexer top-k reuse (optional, backlog)

sglang's `dsa_layer_skips_topk` (`configs/model_config.py:183-191`) lets "S" layers reuse
the previous layer's top-k indices; `deepseek_v2.py` threads `topk_indices`
layer-to-layer and across PP stages. The lab's GLM-5 NVFP4 profile enables it for
**38 of 78 layers** via `index_topk_pattern`. For our verify window post-V2 this is only
~2–4 ms (score+topk+wp glue on shared layers); the larger prize is baseline-decode
indexer prolog — which raises the non-MTP bar too, so it cuts both ways for MTP
economics. It is an approximation: GLM-5.2 ships no pattern, so it needs an offline
per-layer index-overlap fixture and an NLL/coherence gate before any runtime use. Note
this is *cross-layer* sharing — different mechanism from the killed *cross-row*
`GLM_MTP_VERIFY_SHARED_TOPK`; the kill does not cover it, but do not fund it ahead of
V1–V4.

### V6 — Block verification for temp>0 serving (banked until sampling matters)

vLLM #46781 (+ #47383 int64 fix) `rejection_sample_method="block"`: joint block
acceptance with residual-mass reweighting. The DS4 study calls the lack of it "the
single biggest acceptance feature gap on our side." All local gates are greedy so it
changes nothing there, but at real serving temperatures it raises T — i.e., cuts
verify-ms per emitted token with zero window work. Port when gallama serving runs temp>0
with MTP/DSpark.

### Small DSpark-path trims (bundle with the DSpark port, from the DFlash rec §3.3.3)

lm_head on proposal rows only (skip row 0 before the GEMM instead of cropping after);
sglang's fused ctx-KV materialization (one batched KV GEMM vs the per-layer
`update_kv_from_target` loop); IndexShare on the draft chain if the draft-step profile
shows the draft indexer. Each ~1–3 ms; below the program bar individually, fine as a
bundle while the file is open.

## 3. Economics after the levers (control 27.3 tok/s → 36.6 ms/tok budget per T)

| verifier shape | window | break-even T (window only) | with ~15–20 ms draft |
|---|---:|---:|---:|
| S=8 today | 165 ms | 4.51 | impossible (>block) |
| S=8 + V1 + V2 | ~130–140 ms | 3.6–3.8 | ~4.1–4.4 — thin |
| cropped S̄≈5 (V3) + V1 + V2 | ~105–115 ms | 2.9–3.1 | **3.3–3.5** |
| S=4 generic MTP (done) | 92–93 ms | 2.5 | 2.7 (draft ~5 ms) |

So the DSpark decision stays where the DSpark plan put it — local T ≥ 3.5 at the 32k
acceptance gate — but without V1+V2 even T=3.97 (the model-card ceiling) cannot win, and
with V1+V2+V3 a realistic T≈3.4–3.6 does. Generic MTP remains a workload/profile-specific
option: V4 failed because target-only intervals cannot cheaply reconstruct the stateful
full-MoE draft cache for re-entry.

## 4. What NOT to reopen (unchanged, mechanisms on record)

- Verifier CUDA graphs in any form (window ~93% device-busy; Gate D; `exl3_gemv_mgemm_gr_grouped`
  not supporting capture is irrelevant for the same reason).
- Lever C GPU draft chain (0.2–0.6 ms for 1.77 GiB), Lever D collision sorting/fixed-S4
  MoE kernels (0.98 ms ceiling), cross-row shared top-k, per-window MoE amortization
  beyond what V1's existing grouped path gives.
- Cross-session or cross-power-state comparisons; all gates same-session daytime.

## 5. Sequencing

1. **Day 0:** V1 + V2 (independent, both testable in one same-session
   `bench_dflash_verify_window.py` S∈{4,8,16} run — S=4 arm doubles as a no-regression
   check on the promoted Lever A path).
2. **Day 1 (complete, NO-GO):** V4 failed the 64k D2 draft-Q8 kill gate; implementation
   removed and no serving-default promotion.
3. **DSpark track (complete, NO-GO):** Phases 0-4 passed for the original
   block-8 source, but Phase 5 measured T=1.017 and a 61.9% 32k decode loss.
   The independently ported siro1 epoch-6 block-16 source also passed native
   and quant parity, then measured T=1.000 and a 75.7% decode loss at the
   256-token full-dense natural-text kill gate. Its extra matched code-completion
   diagnostic improved T to 1.368 but still lost 69.3% decode. V3/Phase 6 and
   its 32k escalation are skipped. Reopen only for a checkpoint demonstrated
   against this exact production target or after a materially new draft/target
   alignment lever.
4. **Later, conditional:** V6 when temp>0 serving matters; V5 only behind its own quality
   fixture and only if a baseline-decode push wants it too.

## 6. Reference index (mined this session)

- Grouped MoE slot cap: `exllamav3/modules/block_sparse_mlp.py:24` (`TEMP_ROWS_GRAPH=32`),
  `:891-894` (buffers), `:1360-1368` (`use_grouped` slot checks);
  kernel `exllamav3/exllamav3_ext/quant/exl3_gemv.cu:648-700` (no slot cap, no capture).
- Fused scorer S-gates: `exllamav3/exllamav3_ext/glm_idx.cu:479` (`rows in [2,5]`),
  `exllamav3/modules/mla.py:278-283`, `:3796-3801`, `:3881`.
- sglang adaptive spec: `sglang/srt/speculative/adaptive_spec_params.py` (formula at
  `:146`, EMA `:158,187`); worker hooks `base_spec_worker.py:336-344`.
- sglang cross-layer top-k: `sglang/srt/configs/model_config.py:183-191`,
  `models/deepseek_v2.py:1672-1673,2525-2530,2634-2642`; GLM-5 pattern (38S/40F) in
  `~/blackwell-llm-docker/profiles/glm5-nvfp4.sh`.
- DS4 DSpark production evidence: `minimaxm3/rtx6kpro/optimization/dspark-upstream-consolidation.md`
  (verify-5-of-7 config §1, block verification gap §2, crop-vs-truncate §2, port plan §4).
- Prior estimates this plan cashes: `GLM/RECOMMENDATION_DFLASH_SPEED_2026-07-11.md` §1
  (S-cost table), §3.3 (grouped 32→128, draft trims);
  `GLM/RECOMMENDATION_DSPARK_VS_DFLASH_2026-07-13.md` (S=8 economics, T=3.967 ceiling).
