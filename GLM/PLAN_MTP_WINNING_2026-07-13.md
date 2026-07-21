# PLAN — MTP winning plan after the graph kill: attack the device time, not the dispatch (2026-07-13)

**Author context:** post-mortem synthesis + fresh profiling session (2026-07-13 morning).
Inputs: (1) the full 2026-07-12/13 record (depth sweeps, Gate A–D full-segment graph,
native-b12x preflight, fixed-S4 MoE Gate 0), (2) a **new nsys decomposition of the
production eager D3/S=4 32k window** (this session, artifacts below), (3) code-level study
of sglang and vLLM speculative decoding in `~/minimaxm3/sglang`, `~/minimaxm3/vllm`, and
`~/minimaxm3/b12x`.

**Role of this doc:** the analysis and the plan. The original profiling phase changed no
runtime code; §10 records the subsequent Lever-A implementation and final gates.

---

## 0. TL;DR

1. **The premise behind all three killed routes was wrong in one specific way, and the new
   nsys trace settles it: the eager S=4 verify window is ~93% GPU-busy.** Production
   window ≈ 106.5 ms; kernel-level device time ≈ 99.3 ms; host ≈ 7 ms. There is no big
   dispatch tax to remove — which is exactly why the bit-exact full-segment graph (Gate D)
   could not beat eager. The graph kill is validated and stays. The §9.2
   "host/dispatch-bound" diagnosis in `RECOMMENDATION_MTP_D2_SPEED_WIN_2026-07-11.md` is
   formally superseded.
2. **One kernel is carrying an outsized, fixable cost: the S-row indexer score.**
   `glm_idx_prefill_score_kernel` costs **535 µs/call on SM120 and ~1,970 µs/call on the
   3090s — 17.3 ms of every window** — versus 24–48 µs for the proven S=1 fused decode
   score kernel and a computed byte/FLOP floor of ~30–100 µs/call at S=4. **Lever A:
   an S-row variant of the S=1 fused score design saves ~13–15 ms/window.** This is the
   single highest-EV item left in the whole MTP program.
3. **The rest of the window is mostly honest weight traffic** (routed-expert GEMV
   34.9 ms, dense S=4 projections 15.8 ms, b12x attention 11.9 ms — the last already
   probed at its floor on 2026-07-13). Secondary levers: batch the per-row non-SM120
   attention loop (~3 ms), put the 3-step draft chain fully on GPU (~3 ms + 6 syncs),
   and a *measurement-gated* look at multi-row amortization in the grouped MoE GEMV
   (~0–4 ms).
4. **Projected outcome: window 106.5 → ~83–87 ms at unchanged T. At the measured
   T = 2.87 (natural) / 2.95 (code) that is 33–36 tok/s vs the 26.74 same-session graphed
   bar → +25% to +35%.** With the dynamic-depth guard this is also never-worse-than-
   baseline on weak branches.
5. **A vLLM-style ~2× is not reachable on this rig, and the reason is now quantified**
   (§4): their verify window costs ~1.1–1.3× a decode step because marginal verify rows
   ride on parallel HBM3e/EP bandwidth and fused varlen kernels; ours costs ~2.7× a
   graphed decode step because every marginal row adds ~11 ms of *serial* PCIe-pipeline
   weight traffic (~8.6 ms of it routed experts). That marginal cost is a
   topology/model-format property, not an orchestration bug. The honest ceiling at
   T≈3 is ~37–39 tok/s (≈ +40%).
6. **Zero-code wins available today:** (a) for code-like workloads eager MTP D3/f5 is
   *already* ≈ +10% over the graphed bar (29.28 tok/s measured 2026-07-12) — turn it on
   in serving for code sessions; (b) the 64k D3/f5 gate has never been run (only D2) —
   one cheap run.

---

## 1. Where things stand (all same-session, daytime power state unless noted)

| quantity | value | source |
|---|---:|---|
| non-MTP graphed bar, 32k same-session | **26.74 tok/s** (37.4 ms/tok) | Gate D control, 2026-07-13 00:09 |
| non-MTP graphed bar, 64k night | 28.42–28.69 | `PROFILE_DECODE_64K_3BPW` |
| eager MTP D3/f5, 32k natural | 25.53–26.91 tok/s, T=2.54–2.87, window 99.5–106.5 ms | depth sweep 16:50 + Gate D |
| eager MTP D3/f5, 32k code | **29.28 tok/s, T=2.953, window 100.9 ms** | depth sweep 16:50 |
| eager MTP D2, 64k | window 91.6 ms vs 84.6 parity budget | Lever-1 addendum 2026-07-12 |
| S=4 full-segment graph | bit-exact PASS; 4k −7.3% window; **32k +4.1% window → permanent NO-GO** | Gates B/C/D |
| native b12x MLA/indexer swap | NO-GO (MLA −0.0025 ms/call; indexer −0.08 ms/call *slower*) | 2026-07-13 01:05 |
| fixed-S4 EXL3 MoE kernel | NO-GO at its Gate-0 premise (see §5-D caveat) | 2026-07-13 01:30 |
| acceptance | solved: a1≈0.8, conditional a2/a3 ≈ 0.7–0.8 on both workloads | Phase B + sweeps |

Key structural fact: **eager MTP D3 already beats the *eager* baseline by +40–52%.** The
entire remaining deficit vs production is the +38% segment-graph dividend that S=1 decode
enjoys and the verify window cannot (proven: Gates B–D + §2 below).

---

## 2. New evidence: nsys decomposition of the production eager D3/S=4 window (2026-07-13)

Setup: exact production eager config (Gate-D eager arm: f_threshold 5, S-row full-score +
fused width-stable score kernel, TV-extend, grouped verify MoE, fast accept, rewind cache),
32k WikiText, 25 measured windows. Artifacts:

- probe: `GLM/probe_mtp_nsys_profile.py` (new, profiling-only; NVTX `decode`/`decode_tok`
  compatible with `GLM/analyze_nsys_sqlite.py`)
- runner: `GLM/run_mtp_nsys_d3_32k.sh`
- trace: `GLM/logs/nsys_mtp_d3_32k_20260713_075857.nsys-rep` (+ `.sqlite`), log
  `/home/remichu/logs/glm-mtp-nsys-d3-32k-20260713.log`

Window wall under nsys = 125.1 ms (tracer adds ~3–4 µs × ~5,850 launches ≈ 20 ms; the
production window is 106.5 ms — consistent). **Device kernel time per window = 99.3 ms →
production window is ~93% GPU-busy; host residual ≈ 7 ms.**

Per-window device time by bucket (mean over 25 windows; includes target forward + 3 draft
steps + accept):

| bucket | ms/window | calls/window | reading |
|---|---:|---:|---|
| `exl3_gemv_mgemm` (grouped MoE expert GEMV) | **34.9** | 780 | mostly honest routed-expert weight traffic; marginal ≈ 8.6 ms/row (matches the long-standing ~9 ms/row pricing). §5-D probes the amortizable slice. |
| `glm_idx_prefill_score_kernel` (S-row indexer score) | **17.3** | 21 | **535 µs/call SM120, ~1,970 µs/call SM86** — 10–20× above fair cost. Lever A. |
| `exl3_gemm` (S=4 dense projections) | 15.8 | 611 | ≈1.3× the S=1 dense cost for 4× rows — good amortization, near floor. |
| b12x unified-prefill attention (56 SM120 layers) | 11.9 | 56 | 212 µs/call — matches the 2026-07-13 native probe (216 µs); at its floor. |
| torch elementwise/glue | 9.7 | **4,013** | per-row attention loop on the 22 non-SM120 layers + masking/rope/staging. Lever B. |
| draft-visible (`exl3_gemv` bsz1 + share of above) | ~4–6 | ~35+ | 3 draft steps, CPU embedding, pinned round trips. Lever C. |
| rms_norm / rope / topk(cub) / cublas / misc | ~7 | ~900 | topk is only **0.77 ms** — selection is NOT a problem at S=4. |
| memcpy (device time) | 0.4 | 381 | copies are small; their cost is host API latency, not bytes. |
| **total** | **99.3** | ~6,970 | |

Cross-checks worth recording:

- **The Gate-D anomaly is explained.** Graph replay ≈ eager because there was never more
  than ~7–10 ms of removable dispatch in this window (the 4k Gate-C win was −7 ms —
  exactly that). No need to re-litigate the kill; the 4k-win/32k-loss shape is the fixed
  staging overhead vs the small launch tax, not a mystery.
- **The 2026-07-13 Gate-0 figure "entire tb_mlp = 18.6 ms/window" conflicts with the
  kernel-level 34.9 ms of mgemm.** nsys is ground truth at the kernel level; the region
  instrumentation demonstrably under-covers the MoE work (side-stream or region-placement
  gap). The Gate-0 *decision* (don't build the fixed-S4 direct-route kernel) still stands
  on different grounds (§5-D), but do not quote 18.6 ms as the MLP cost of a window again.
- Per-draft-step host round trip confirmed in code: `generator.py:670-686` — GPU argmax →
  CPU `draft_ids_pinned` copy (blocking D2H), CPU-resident embedding lookup
  (`embedding.py:37 prefer_cpu`), H2D per step. ×3 per window.

---

## 3. What the reference stacks actually do (mined this session, with file refs)

**sglang** (`~/minimaxm3/sglang/python/sglang/srt/`):

- Verify is *flattened into pseudo-decode rows*: `dsa_backend.py:781-799` — target_verify
  builds `cu_seqlens_q = arange(bs*S+1)`, per-row expanded seqlens, repeat-interleaved page
  table → **the exact decode kernels (paged MQA logits indexer, FlashMLA sparse, fast_topk)
  run on B×S rows**, captured in the decode CUDA graph (`speculative/eagle_worker_v2.py:1598`,
  target-verify graphs keyed by `draft_token_num`).
- Accept is fully on-GPU (`eagle_worker_v2.py:1553-1719`): `eagle_sample` (tree/chain
  rejection kernel), `fill_bonus_tokens_func`, `new_seq_lens = seq_lens + accept_lens` —
  no `.item()`/CPU sync in the loop; metadata prep runs on a separate **plan stream**
  overlapped with the previous forward (`:1563`).
- Draft chain: own CUDA graphs (`eagle_draft_cuda_graph_runner.py`), and for GLM-5.2 MTP
  specifically **IndexShare** (`eagle_worker_v2.py:265-280`): reuse the first draft step's
  DSA indexer top-k across the remaining chain steps (topk=1 chains only; enabled via
  hf_config `index_share_for_mtp_iteration`) — a draft-side cost trim we do not have.
- DeepGEMM-native `q=[B,next_n,H,D]` indexer scheduling for verify on SM100+
  (`dsa_backend.py:610-621`) — i.e. even their indexer scoring treats S rows as one batched
  kernel problem.

**vLLM** (`~/minimaxm3/vllm/vllm/v1/`):

- Spec tokens are classified as decode via `supports_spec_as_decode=True`
  (`attention/backends/mla/flashmla_sparse.py:249-252`); queries reshaped
  `(B*S,H,D) → (B,S,H,D)` and fed to the *same* FlashMLA sparse kernel
  (`:675-695`) — verify attention ≈ decode attention with a seq_len axis.
- Rejection sampling on GPU (`v1/sample/rejection_sampler.py`), drafter has its own
  cudagraph dispatcher and padded drafter batches
  (`spec_decode/llm_base_proposer.py:106-164`); the whole step is a handful of graph
  launches with no per-token host sync.

**Us, after 2026-07-12/13:** we already have the moral equivalents of the *structure*
(generic S-row verify, grouped verify MoE, on-GPU-ish fast accept at 0.6 ms, rewind cache,
MTP prefill pipeline, bit-exact graph capture ability). What we do NOT have — and what the
reference stacks quietly get from their kernel libraries — is **S-row kernels whose cost is
S=1-like**: their indexer scores S rows in one pass; ours pays 10–20× fair cost; their
attention/GEMMs amortize; our draft chain round-trips through the CPU.

---

## 4. Why vLLM sees ~2× and this rig cannot (quantified)

MTP speedup = T / (window/decode-step). The two stacks differ in *both* terms' denominators:

| component of the S=4 window | vLLM/sglang on 8×H200-class | this rig (measured) |
|---|---|---|
| attention + indexer marginal rows | ~free (one fused varlen kernel; FP8; TB/s-scale) | b12x at floor (11.9 ms); indexer score currently 17.3 ms → ~2.5 ms after Lever A |
| routed-expert marginal row | rides on 8-GPU *parallel* EP bandwidth | **~8.6 ms/row, serial** across a PCIe pipeline where one device works at a time |
| dispatch | one full CUDA graph | irrelevant — window is 93% device-busy |
| baseline decode | no extra graph dividend to forfeit | baseline enjoys +38% segment graph that verify cannot inherit (proven Gates B–D) |

With T ≈ 2.9–3.0 and a floor window of ~75–80 ms (34.9 MoE + 15.8 dense + 11.9 attn +
~2.5 fair score + ~5 glue + ~4 draft + ~7 host), the ceiling here is ≈ **T/0.078 ≈ 37–39
tok/s ≈ +40%** over the 26.74 bar. A 2× would need the marginal verify row at ≤3 ms — a
property of homogeneous high-bandwidth topology (or a different weight format/placement),
not of any remaining orchestration choice. Set expectations accordingly.

---

## 5. The plan — ranked levers, each with a gate and a kill

Discipline carried over unchanged: same-session A/Bs only (daytime power caps), pooled
≥200-window acceptance for any T claim, coherence gates (`unique`/`max_run`), and for any
numeric-path change an acceptance-neutrality check vs the same-process old path.

### Lever A — S-row fused indexer score kernel (top priority; ~13–15 ms/window)

**What:** replace `glm_idx_prefill_score_kernel` for the TV window (S∈{2..5}) with an
S-row variant of the *proven* S=1 fused decode score design (one pass over the indexer
K-cache, S accumulator rows, fused ReLU + head-weight reduce, `[S,W]` fp32 out,
width-stable so it stays drop-in for the existing full-score surface at `mla.py:3838`).
All three arches (SM120/SM89/SM86) — **the worst offenders are the four 3090s at ~2.0 ms
per call for one layer each.**

**Why it's credible:** the S=1 fused kernel measured 24–48 µs on all three SM120 parts
(2026-07-11, fixture-exact vs fp64); arithmetic floor at S=4/32k is ~537 MFLOP + ~8.4 MB
K-read per layer → ~30–100 µs/call even on SM86. Current: 535–1,970 µs. Top-k after the
score is already cheap (0.77 ms/window) — no selector work needed, which was the blocker
that killed the S=1 fused-score promotion (`glm-fused-score-kernel-proven` memory). At
S=4 that blocker does not exist.

**Gates:** (1) per-call parity vs the current path on captured fixtures (set-overlap on
resulting top-k = 1.0 at k=2048, score max-abs within bf16 tolerance); (2) component
bench: ≤150 µs SM120 / ≤400 µs SM86 per call at 32k; (3) same-process 32k window A/B:
window −10 ms or more, acceptance neutral (±0.05 pooled over ≥200 windows); (4) 4k/64k
coherence smoke. **Kill:** <6 ms/window measured saving.
**Effort:** ~2–3 days (kernel exists as a design; S-row is an indexing generalization).

### Lever B — batch the non-SM120 verify attention rows (~3 ms + launch hygiene)

**What:** retire the `qsub = 1` per-row forcing for target-verify (`mla.py:4731`) in favor
of the already-implemented batched S-row gather+BMM (`GLM_MTP_TV_BMM_ATTN` branch,
`mla.py:4626-4664`, extended to the paged path), collapsing the ~4,013 elementwise/glue
launches per window (9.7 ms device + host API) on the 22 non-SM120 layers.

**Why now and not before:** the "S-row MLA-tail port gained zero" result (2026-07-12
addendum) was measured while the 17 ms score kernel and 15 ms of other costs dominated the
same devices; a ≤3 ms effect was invisible. Re-test *after* Lever A with a window metric,
not a tok/s one-shot. **Gate:** −2 ms window, acceptance neutral. **Kill:** <1.5 ms.
**Effort:** ~1 day (code exists behind env flags).

### Lever C — draft chain fully on-GPU (~3 ms + removes 6 syncs/window)

**What:** in `iterate_draftmodel_mtp_gen` (`generator.py:670-686`): keep the sampled draft
token on-device (feed `new_ids` GPU→GPU into the next step), gather next-step embeddings
from a GPU-resident embedding replica for the draft path (full-vocab row gather; the table
is 5120-wide — an FP16 replica is ~1.6 GB on cuda:1, or int8 at ~0.8 GB), and defer the
CPU copy of all D draft ids to one async D2H at chain end. sglang precedent: the entire
chain runs in draft CUDA graphs; vLLM: padded drafter batch + no per-step host hop. Also
port sglang's GLM IndexShare (reuse draft-step-0 indexer top-k for steps 1..D−1 in the
*draft* layer — `eagle_worker_v2.py:269-280`) if the draft layer's indexer shows in the
draft-step profile. **Gate:** window −2 ms same-process, identical draft tokens on a fixed
prefix (greedy chain is deterministic). **Kill:** <1.5 ms. **Effort:** 1–2 days
(memory placement is the only real risk; cuda:0 is tight — use cuda:1).

### Lever D — grouped-MoE multi-row amortization *microbench first* (0–4 ms, gated)

**What:** the per-call mgemm scaling S=1→S=4 is ~3.2× on the Pros (28–30→92–98 µs) and
~3.7× on the 3090s (78–85→294 µs). For *routed* experts that is close to honest (distinct
expert matrices per row), but the **same-matrix cases — shared expert, dense MLPs, and
rows that route to the same expert — should be ~1.2×, not ~3–4×.** Before any kernel
work: a 1-hour standalone microbench (clone `GLM/bench_b12x_decode.py` harness style) of
the grouped GEMV at bsz 1 vs 4 on (a) one shared-expert matrix, (b) 8-distinct-expert
group, per arch. **Gate to proceed:** same-matrix bsz4 ≥ 2× bsz1 cost (i.e., ≥ ~2–4 ms
of recoverable window). **Kill:** scaling ≤1.5× — then this is at line rate and the
2026-07-13 MoE-kernel NO-GO extends to this variant too. Do NOT rebuild the fixed-S4
direct-route kernel; this is a load-amortization fix inside the existing grouped path at
most. **Effort:** microbench ½ day; fix (if funded) 2–3 days.

### Lever E — depth & policy (zero to low code)

1. **Run the never-run gates:** 64k D3/f5 (natural + code, same-session graphed control),
   and D4 (S=5) at `EXL_BSM_F_THRESHOLD=6` on code — note S=5 currently falls off the
   `1 < s <= 4` full-score gate (`mla.py:3840`) and other S≤4 surfaces, so D4 is only
   meaningful *after* those are widened; measured conditional a4 ≈ 0.7 puts its marginal
   at ~breakeven (0.33 tokens per ~11 ms ≈ 30 tok/s) — fund only if A lands (marginal
   improves to ~0.33/9.5 ≈ 35).
2. **Dynamic depth guard** (Phase-E design, unchanged): rolling-T̂; drop D3→D2→off with
   hysteresis. This is what makes MTP promotable as a *default*: natural-text weak
   branches (T≈1.7–1.9 was drawn twice this week) currently lose to the bar.
3. **Serving today:** for code-heavy sessions, eager D3/f5 already measured +9.5% over the
   graphed-bar equivalent; the gallama `glm-5.2-mtp-32k` profile is ready.

### Lever F — banked, keep regardless

Rewind-callback cache (0.6 ms accept), matched FP16-fusion draft overlay, MTP prefill
pipeline (TTFT is *better* with MTP: 20.0 s vs 21.2 s at 32k), `EXL_BSM_F_THRESHOLD=5`
for S=4, TV-only fused width-stable score (until Lever A replaces it), full-score S≤4.

---

## 6. Projected outcome (32k, daytime bar 26.74 tok/s / 37.4 ms)

| state | window (ms) | tok/s @ T=2.87 (natural) | tok/s @ T=2.95 (code) | vs bar |
|---|---:|---:|---:|---|
| today (eager D3/f5) | 106.5 | 26.9 | 29.3* | +0.6% / +9.5% |
| + Lever A (score) | ~92 | 31.2 | 32.1 | **+17–20%** |
| + Levers B+C | ~86 | 33.4 | 34.3 | **+25–28%** |
| + Lever D (if funded) | ~82 | 35.0 | 36.0 | **+31–35%** |
| ceiling (floor window ~78 + D4 @ T≈3.2) | ~87 | — | ~36.8 | ~+38% |

\* code number measured 2026-07-12 (29.28).

64k: windows are nearly context-flat (+5–6 ms), so the same absolute savings apply; the
night bar (28.42) is higher, so percentages compress by ~6 points. Always gate at 64k
same-session against the true promoted control shape (overlay on cuda:1, prefill pipeline
on — §9.5 of the D2 recommendation still applies).

## 7. What NOT to do (unchanged kills, now with the mechanism on record)

- **No verifier CUDA-graph work of any kind** — the window is 93% device-busy; there is
  ≤7–10 ms there and the staging overhead eats it at 32k+ (Gate D). This kill is now
  *explained*, not just declared.
- No native b12x MLA/indexer swaps (2026-07-13 preflight: no margin / slower).
- No fixed-S4 direct-route MoE kernel resurrection except through Lever D's microbench
  gate, and then only as a load-amortization fix in the grouped path.
- No draft-head retraining, no acceptance work (solved), no shared-top-k verify variants,
  no D1 fallback, no eager region-porting beyond Levers A/B (the MLA-tail zero-gain result
  stands for everything not named here).
- No cross-session or cross-power-state comparisons (Finding A discipline).

## 8. Suggested sequencing

1. **Day 0 (no code):** 64k D3/f5 gate; code-workload serving enable; Lever D microbench.
2. **Days 1–3:** Lever A kernel + its ladder (fixture parity → component bench → 32k
   window A/B → 4k/64k smoke). This alone decides whether MTP gets promoted.
3. **Days 4–5:** Levers B + C behind flags, window-metric A/Bs.
4. **Day 6:** depth re-sweep (D2/D3, and D4 only if S=5 surfaces widened), dynamic-depth
   guard, 3-run 64k promotion ladder vs the true control shape.

## 9. Artifacts from this session

- `GLM/probe_mtp_nsys_profile.py` — MTP decode-loop nsys probe (cudaProfilerApi window +
  `decode`/`decode_tok` NVTX; analyzer-compatible). Profiling-only.
- `GLM/run_mtp_nsys_d3_32k.sh` — exact production eager D3/32k env for the probe.
- `GLM/logs/nsys_mtp_d3_32k_20260713_075857.nsys-rep`, `.../nsys_mtp_d3_32k_20260713.sqlite`
- Log: `/home/remichu/logs/glm-mtp-nsys-d3-32k-20260713.log` (25 windows, T=1.76 weak
  natural branch — window cost is acceptance-independent, so the decomposition stands).
- Bucketed attribution script (scratchpad, reproducible from the analyzer + sqlite).

**Decision heuristic going forward:** every proposed MTP change must name which of the
99.3 ms it removes, and by what mechanism. If it doesn't move ≥2 ms of *device* time or
≥2 of the ~7 host ms, it is below the noise floor of this program and should not be run.

---

## 10. Implementation status / handover — Lever A clears the 32k gate (2026-07-13 08:50 +08)

### Outcome so far

Lever A is implemented behind the default-off
`GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS=1` gate and has cleared every completed
component/correctness gate and won decisively at 32k. It is **not a serving
default** because the completed 64k gate is a speed NO-GO even after resolving
the draft-overlay prefill OOM with a smaller chunk.

The new `glm_idx_fused_score_rows` kernel is the planned lane-per-cache-row
generalization of the proven S=1 scorer. It supports `S=2..5`, stages all query
rows/head weights once per CTA, reads each FP32 K row once, and keeps the
row/head accumulators in registers. Runtime eligibility is deliberately narrow:
GLM target-verify only, `S=2..5`, existing TV score-kernel path enabled, and
eager only (no prefill/full-segment graph capture). Normal decode, prompt
prefill, draft-only verify, and flag-off behavior are unchanged.

Component S=4/32k results (20 warm + 100 measured calls, exact top-2048 sets):

| device | legacy | fused | speedup | gate |
|---|---:|---:|---:|---|
| RTX PRO 6000 / SM120 | 493.2 us | **40.4 us** | 12.22x | PASS <=150 us |
| RTX 4090 / SM89 | 738.3 us | **42.0 us** | 17.59x | PASS <=400 us |
| RTX 3090 / SM86 | 1926.1 us | **126.0 us** | 15.29x | PASS <=400 us |

All S=2/3/4/5 cases passed exact causal masks and exact row-wise selected sets
on all three architectures. The deterministic random gate's maximum score
delta was below `4e-9`.

The decisive same-process 32k natural-text gate used the production 3.0bpw MUL1
target, matched FP16-fusion draft overlay, exact `26/24/6/5/4/4/4/5` placement,
D3/f5, and 640 requested measured tokens:

| arm | prefill / TTFT | decode | T | window | quality |
|---|---|---:|---:|---:|---|
| non-MTP graph control | 1604.3 tok/s / 20.425 s | 27.02 tok/s | — | — | coherent, unique=53, max_run=1 |
| legacy S-row score | 1681.9 / 19.483 s | 24.38 | 2.608 | 107.0 ms | coherent, unique=124, max_run=1 |
| fused S-row score | 1671.6 / 19.603 s | **34.19** | 3.179 | **93.0 ms** | coherent, unique=51, max_run=1 |

The normalized verifier window improved **14.0 ms (-13.1%)**, clearing the
predeclared ≥10 ms gate and matching this plan's nsys projection. The fused arm
beat the same-session graph control by **26.5%**. Do not interpret the two
independent MTP arms' T difference as a candidate acceptance gain: GLM prefill
is nondeterministic. A separate fixed-input proof compared candidate and legacy
inside the same four real verifier windows at T=32772..32775: **84/84**
layer-window comparisons had exact causal masks and exact row-wise top-2048
membership, with max score delta `7.629e-05`. Acceptance is therefore neutral
at the selector contract; the A/B T difference is a prefill branch draw.

### Files changed for Lever A

- `exllamav3/exllamav3_ext/glm_idx.{cu,cuh}` — portable S=2..5 kernel + launcher.
- `exllamav3/exllamav3_ext/bindings.cpp` — extension binding.
- `exllamav3/modules/mla.py` — default-off eager target-verify dispatch and
  fixed-real-tensor dual-score diagnostic.
- `GLM/bench_mtp_srow_indexer_score.py` — isolated multi-arch parity/latency gate.
- `GLM/bench_step3_decode_vs_ctx.py` and `GLM/run_3bpw_64k_mtp_d2.sh` — reusable
  same-process legacy/fused A/B option and selectable MTP overlay device.
- `GLM/run_mtp_srow_score_{ab_32k,real_parity_32k,smoke_4k64k}.sh` — exact runners.
- `GLM/experiment_result.md` — full commands, hardware/config, results, quality,
  and failed-launch chronology.

Build log: `/home/remichu/logs/glm-mtp-srow-score-build-20260713.log`.
Component logs/JSON:
`/home/remichu/logs/glm-mtp-srow-{sm120,sm89,sm86}-20260713.{log,json}`.
Clean 32k A/B: `/home/remichu/logs/glm-mtp-srow-score-ab32k-20260713.log`.
Real parity: `/home/remichu/logs/glm-mtp-srow-real-parity32k-20260713.log`.

### Final boundary outcome

Tmux `glm-mtp-srow-smoke-4k64k` completed; log:
`/home/remichu/logs/glm-mtp-srow-smoke-4k64k-20260713.log`. Runner:
`GLM/run_mtp_srow_score_smoke_4k64k.sh`. It loaded once with exact production
8-GPU placement, 4 warm + 64 measured, natural WikiText, sparse forced from 2k,
MTP prefill pipeline/graph on, and verifier graphs off.

| arm | L | prefill / TTFT | decode | T/window | quality |
|---|---:|---|---:|---|---|
| non-MTP control | 4k | 573.6 tok/s / 7.141 s | 28.09 tok/s | — | coherent, unique=52, max_run=1 |
| fused MTP D3 | 4k | 715.2 / 5.727 s | 22.05 | T=2.032 / **92.2 ms** | coherent, unique=49, max_run=1 |
| non-MTP control, cuda:0 overlay / chunk 2048 | 64k | 1659.0 / 39.503 s | 27.34 | — | coherent, unique=42, max_run=1 |
| fused MTP D3, cuda:0 / chunk 2048 | 64k | **N/A** | **N/A** | **N/A** | OOM during first MTP prefill chunk |

The 4k boundary passes quality and independently reproduces the ~93 ms fused
window. It loses throughput only because this branch had weak D3 acceptance
(p1/p2/p3 `0.710/0.323/0.000`, T=2.032), reinforcing the dynamic-depth need.
The 64k MTP arm never reached timing: cuda:0 had 51.25 MiB free and the first
graphed MTP prefill segment requested 64 MiB (then eager fallback requested
48 MiB). This is the §9.5 memory-shape blocker, not a scorer failure: the full
65,792 target+draft caches and 5.1 GiB draft overlay are all resident while the
overlay is still placed on cuda:0.

Commit `f887c5a` made the draft device selectable. The borrowed embedding,
target-hidden, and lm-head paths already transfer to their consumer device, and
the full run confirmed that the overlay/cache load correctly on logical
cuda:1. The focused test gate passed (`34 passed`, plus `py_compile`, runner
`bash -n`, and `git diff --check`). However, cuda:1 with chunk 2048 still had
only 40.62 MiB free and moved the same first-prefill workspace OOM from segment
0 to segment 1.

One final bounded run kept the exact target placement and cuda:1 overlay but
used chunk 512, reducing the failing transient enough to complete both arms:

| arm | L/chunk | prefill / TTFT | decode | T/window | quality |
|---|---|---|---:|---|---|
| same-process non-MTP control | 64k/512 | 1313.0 tok/s / 49.913 s | **27.36 tok/s** | — | coherent, unique=52, max_run=1 |
| fused MTP D3 | 64k/512 | 1237.0 / 52.978 s | **9.22** | T=1.800 / **195.3 ms** | coherent, unique=47, max_run=1 |

The 64k result is a decisive speed **NO-GO** (`-66.3%` decode). Weak acceptance
hurts this sample (`p1/p2/p3=0.600/0.171/0.029`), but cannot explain away the
decision: even perfect D3 acceptance caps this 195.3 ms path at
`4 / 0.1953 = 20.48 tok/s`, still below the 27.36 control. The cross-device
memory shape therefore removes the 64k OOM only at the cost of an uncompetitive
window. Do not enable the fused-row flag in a serving profile from this work.
Keep the kernel and benchmark support banked for 32k experimentation; any
future default needs dynamic depth and a materially cheaper/collocated 64k
draft/verify memory shape.

Do not reopen verifier CUDA-graph work. Lever A removed the predicted device
time directly and validates this plan's central diagnosis, but it does not make
generic MTP a universal production win.

---

## 11. Implementation status — Lever B retained as a small default win (updated 2026-07-13 +08)

The premise at line 213 was partly stale: TV-extend already stopped forcing
`qsub=1` in commit `3856d67` and batches all S verifier rows in one gather+BMM
tile. The remaining testable change on the 22 non-SM120 fallback layers was to
avoid first reconstructing the full paged `[L,576]` latent prefix. A default-off
candidate let `GLM_MTP_TV_BMM_ATTN=1` gather only the selected
`[S,2048,576]` rows directly from the paged cache while retaining the existing
TF32/BF16 policy. SM120 b12x, prompt prefill, normal decode, and flag-off paths
were unchanged.

The exact same-process 32k D3/f5 natural-text A/B used the production 3.0bpw
MUL1 target, matched FP16-fusion draft, fused Lever-A scorer, committed
`26/24/6/5/4/4/4/5` eight-GPU placement, 4 warm + 640 requested measured
tokens, and verifier graphs off:

| arm | prefill / TTFT | decode | T | window | quality |
|---|---|---:|---:|---:|---|
| non-MTP graph control | 1605.5 tok/s / 20.410 s | 27.22 tok/s | — | — | coherent, unique=40, max_run=1 |
| legacy TV-extend attention | 1680.6 / 19.498 s | 33.19 | 3.102 | **93.5 ms** | coherent, unique=45, max_run=1 |
| direct-paged batched attention | 1673.8 / 19.577 s | 31.77 | 2.931 | **92.3 ms** | coherent, unique=59, max_run=1 |

The normalized window saving was only **1.2 ms**, below the predeclared
`<1.5 ms` kill and short of the old `>=2 ms` pass gate. The independently refilled
MTP arms drew different accepted branches, so their T/raw decode difference is
not a numerical-path verdict; it does not affect the latency comparison. Both streams
were coherent. No 4k/64k follow-up was run. Log:
`/home/remichu/logs/glm-mtp-tv-bmm-attn-ab32k-20260713.log`.

**User decision superseding the old kill threshold:** retain measured savings
when there is no observed downside. The exact measured direct-paged path is now
the TV-extend default. It preserves the fallback GPU's configured TF32/BF16
math, reduces temporary latent-read memory, and does not affect SM120 b12x,
prompt prefill, normal decode, or draft-only verify. Roll back with
`GLM_MTP_TV_BMM_ATTN=0`; the legacy non-extend BMM remains opt-in. Focus new
optimization effort on Lever C or D, but keep this 1.2 ms saving banked.

---

## 12. Lever C final decision — rejected and removed (2026-07-13 +08)

The fully GPU-resident draft-chain candidate was implemented and tested before
removal. It used a 1.77 GiB BF16 embedding replica on cuda:1, kept intermediate
D3 ids on device, bypassed TP shared-CPU lm-head staging, and copied ids to the
host once at chain end. A fixed-branch 4k smoke was token/acceptance exact and
saved 0.6 ms/window (`81.9 -> 81.3`). The 32k D3/f5 gate was coherent but saved
only 0.2 ms/window (`92.4 -> 92.2`); its raw `29.94 -> 35.01 tok/s` difference
was caused mainly by a stronger independent acceptance draw (`T=2.766 ->
3.227`), not the candidate.

**User decision:** reject the 1.77 GiB VRAM cost for the 0.2-0.6 ms observed
saving. Commit `fa343bf` is superseded; all Lever-C runtime, test, and A/B-only
code was removed. Preserve these measurements so the idea is not repeated.
Proceed to Lever D's microbenchmark gate.

---

## 13. Lever D final decision — microbench funded, production candidates NO-GO (2026-07-13 +08)

The required real-weight microbench was implemented as
`GLM/bench_mtp_lever_d_grouped_gemv.py`. It used production 3.0bpw MUL1 layer-3
weights, 50 warmups, 500 timed iterations x 9 repeats, and covered SM120/SM89/SM86.
The original same-matrix gate was genuinely positive: S=4/S=1 was
`1.98-2.04x` on the RTX PRO 6000, `2.10-2.42x` on the 4090, and
`2.77-3.01x` on the 3090. The routed-eight shape remained approximately 4x.
Every comparable row-parity check was exact. This correctly funded a bounded
production-path test; it did not itself prove an end-to-end opportunity.

An env-gated route-reuse extension to the existing `GLM_MOE_PROFILE` profiler
then measured 68 real 32k D3 windows across all 75 MoE layers. Of 163,200 route
slots, 46,379 were duplicates within the same S=4 layer forward: **28.42%**,
with 6.19 repeated-expert groups per layer-window. The profiled stream was
coherent (`unique=44`, `max_run=1`) and reported 1596.5 prefill tok/s / 20.524 s
TTFT and 7.481 decode tok/s; decode is intentionally profiler-inflated and is
not a production speed number. Artifact:
`/home/remichu/logs/glm-mtp-lever-d-collisions-20260713.json`.

The first bounded runtime candidate routed verifier-only shared/dense K=5
GatedMLPs through the existing grouped helper. Two early A/Bs were correctly
discarded when an explicit profiler marker proved the branch was inactive.
After adding a verifier-only pointer bundle, the marker confirmed the intended
S=4 eager path was active, but the result was a clear loss:

| 4k profiled arm | prefill / TTFT | decode | verifier window | shared region | quality |
|---|---|---:|---:|---:|---|
| regular production path | 561.0 tok/s / 7.302 s | 10.078 tok/s | **95.66 ms** | **3.82 ms/window** | coherent, unique=89, max_run=3 |
| active grouped K=5 candidate | 556.0 / 7.367 s | 9.659 | **106.71 ms** | **5.42 ms/window** | coherent, unique=53, max_run=1 |

The apparent synthetic `mgemm` opportunity was not the actual production
dispatch: HQ K=5 shared experts sit below the regular MultiLinear K=6 threshold
and already use the faster per-linear INT8/GEMV policy. The rejected runtime,
debug marker, and temporary A/B CLI were removed completely.

One final locality-only gate tested whether the measured routed collisions
could fund an SM86-only reorder. The maximally favorable eight-experts-repeated
four-times pattern did help the 3090 by about 21%, but it represents 75%
duplicate slots. `GLM/bench_mtp_lever_d_route_locality.py` repeated the test at
the real aggregate shape: 23 unique experts + 9 duplicates across 32 slots,
with identical route/input pairs and exact output parity. Expert-major ordering
saved only `19.28 / 13.09 / 25.03 us` for gate/up/down, or **57.40 us per MoE
layer**. Across the 17 transformer layers on all four 3090s, the impossible
zero-overhead ceiling is only **0.98 ms/window**; sorting, input permutation,
routing-weight permutation, and token reduction would reduce or reverse it.

**Final decision: Lever D NO-GO.** It misses the proposal's 2-4 ms funding bar
before implementation overhead. Do not build a collision sorter or resurrect
the fixed-S4 direct-route kernel. Keep only the standalone probes and the
env-gated collision counters; production runtime behavior is unchanged.
