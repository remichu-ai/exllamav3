# RECOMMENDATION — Path for MTP D2 to become a speed win at 64k/3.0bpw (evaluation + phased plan)

**Date:** 2026-07-11 +08 (evening session)
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch `glm5.2-mtp-allocator-fix`
**Target model:** `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`, 8-GPU `26/24/6/5/4/4/4/5`,
promoted 64k stack (`GLM/run_3bpw_64k_baseline.sh`, R1 outer segment graph + R2 cuda:0 epilog)
**Status:** **Final NO-GO (2026-07-12) for the program as executed — see §9 (2026-07-12
review addendum): the win arithmetic still closes, via two quantified levers the program
never tried (the S-row decode-path port, and Route 1 gated on bit-exactness instead of
acceptance).** Phases A/B passed, but both the repaired
direct TV graph and per-full-layer split fallback failed Phase C. The best
front-only split preserved 4k acceptance but at 32k lost T (`2.244 -> 2.020`)
and slowed its window (`109.1 -> 116.1 ms`). Phase D found and fixed a real host
cost: caching speculative-rewind callbacks cut accept from `12.8` to `0.6
ms/window`, but the final 64k MTP result was only `23.10 tok/s` versus a
same-session graphed control `25.84` and the promoted `28.42` bar. Do not run
Phase E promotion. An acceptance-accounting error in the original recommendation
was also corrected: logged position rates are cumulative/unconditional per window.
**Supersedes (for next MTP work):** the "Shelve MTP speed work" conclusion of the 2026-07-11 06:26
experiment entry (`f53a433`) — that shelving is *conditionally reopened* by the two evidence gaps
in §2, not overturned. The predeclared kill line (median T < 1.9) stands; it just hasn't been
applied to a valid measurement yet.
**Related docs:** `GLM/PROPOSAL_MTP_BEAT_BASELINE_2026-07-09.md` (32k-era arithmetic + SF post-mortem),
`GLM/PROFILE_DECODE_64K_3BPW_2026-07-11.md` (the current bar + R1 machinery),
`GLM/PLAN_MTP_SPARSE_SPEED_WIN_2026-07-09.md` (measurement reference).

---

## 0. TL;DR

**Final outcome:** matched-head acceptance was indeed recovered, and the host
rewind cache was worth implementing, but the verifier-window graph could not be
made both acceptance-faithful and faster. The final 64k optimized eager MTP D2
gate measured `331.8` prefill tok/s / `23.10` decode tok/s at T=`2.402`, with
coherent generation, versus `1567.7` / `25.84` for its same-session graphed
control (without the optional contiguous duplicate cache). The exact
production-contiguous MTP shape OOMed; the promoted production decode bar is
still `28.42-28.69`. Generic MTP D2 therefore remains **not promoted for
speed**. Reopen only for a materially new verifier-forward lever or cheaper
draft head.

Matched-head eager MTP D2 at 64k now reaches median **23.03 tok/s on WikiText** and
**24.64 tok/s on code**, still below the promoted **28.69 tok/s** graphed baseline.
The remaining loss is the verify-window graph gap:

1. **Window cost:** the verify window runs eager (~118 ms e2e, ~7k host-paced launches) while
   the baseline is graphed (35.2 ms/tok). A graphed window is realistically **57–66 ms** — this
   gap is closable, and the blocker that killed three prior sparse TV-graph attempts is now
   **stale** (§3): the root cause was fixed in the decode path (`capture_torch_topk`) and never
   propagated to the TV path.
2. **Acceptance is recovered:** three WikiText runs gave T=2.604/2.527/2.631
   (pooled 2.587 over 595 windows); three code runs gave 2.658/2.658/2.700
   (pooled 2.672 over 576 windows). All were coherent.

**Decision math (§4):** at the 28.42 bar, breakeven T for a graphed window is ≈ 1.8; a real
+10% win needs T ≥ 2.0. Phase B cleared that gate by a wide margin, so Phase C's
repaired sparse verify-window graph is now the gating variable.

The matched head also resolves the D1/D2 decision: pooled p2 is 0.726 on WikiText
and 0.771 on code, well above the 0.33–0.35 D2 breakeven (§4.3). Keep D2 for Phase C.

---

## 1. Where things stand (all facts verified this session)

### 1.1 The bar moved; MTP didn't

| quantity | value | source |
|---|---:|---|
| promoted non-MTP 64k decode (R1 graph + R2 epilog) | **28.42–28.69 tok/s** (≈ 35.2 ms/tok) | `PROFILE_DECODE_64K_3BPW_2026-07-11.md` §1 |
| same at night/uncapped ambient (R0) | ~31 tok/s projected | same, §4 R0 |
| MTP D2 64k (eager generic verify, borrowed head) | **16.00 tok/s** (−23.6% vs same-session graph-off 20.94; −44% vs promoted bar) | `f53a433` entry, log `/home/remichu/logs/glm-3bpw-64k-mtp-d2-mixdraft-20260711.log` |
| implied MTP window e2e | T/rate = 1.885/16.00 = **117.8 ms** | derived |
| 64k acceptance (26 windows, natural text) | p1 = 0.577, p2 = 0.308 → **T = 1.885** | same entry; p1/p2 are cumulative per-window rates |
| 32k matched-quant acceptance classes (2.25bpw era) | p1 0.692–0.876, p2 0.192–0.677, T 1.884–2.553 | corrected from `PROPOSAL_MTP_BEAT_BASELINE` §1 |
| 32k unsafe-graphed window floor (2.25bpw, 5-GPU) | D1 57.4 / D2 65.0 ms | same, §2 |
| marginal MoE per verify row | ~7.1 ms at 2.25bpw → **~9.4 ms at 3.0bpw** (×3.0/2.25) | nsys decomposition + scaling |
| verify accept host cost (fast-accept on) | ~8.6 ms (batched trim to ~3 ms scoped, never built) | Phase B logs / plan §L2 |
| **matched-head Phase B, WikiText (3-run median)** | **1572.8 / 19.56 baseline; 341.3 / 23.03 MTP; T=2.604** | `/home/remichu/logs/glm-mtp-phase-b-64k-20260711.log` |
| **matched-head Phase B, code (3-run median)** | **1528.1 / 19.93 baseline; 331.9 / 24.64 MTP; T=2.658** | same log |

In generic-verify MTP mode **every** emitted token comes from a verify window — there are no
plain decode steps — so the promoted R1 decode graph contributes nothing to MTP throughput
until the window itself is graphed.

### 1.2 What the implementation already does right

The structure matches the reference stacks (sglang/vLLM MTP/EAGLE-style verify):
generic target-verify window of S = D+1 rows, grouped small-S MoE
(`GLM_MTP_VERIFY_MOE_BATCH=1`), fast-accept path, dense TV graph promoted at 16k (+10.6%),
MTP prefill pipeline promoted (`2887e49`), sparse verify correctness fixed at 32k (`b4ac224`
DSA selection-bounds fix), request-safe decode graphs for MTP (`e62d356`, 2026-07-11).
The two places it diverges from the reference stacks are exactly the two gaps:
sglang/vLLM run verify **through the same decode CUDA graph** (num-token buckets) and do
accept/sample **on-GPU with a single sync**.

---

## 2. Why the 2026-07-11 shelving verdict is not kill-grade evidence

### 2.1 The draft head came from the wrong quant

The first gate attempt (`cda2c39` entry, 06:20) failed to load because the production mul1
quant **omits the layer-78 MTP fusion tensors** — verified this session by diffing the
safetensors weight maps of the two model dirs:

- `GLM-5.2-exl3-3.0bpw-idx6.0-mul1`: has layer 78 (3,125 tensors, all experts, `shared_head.norm`)
  but **no** `hnorm.weight`, `enorm.weight`, `eh_proj.*`.
- `GLM-5.2-exl3-3.0bpw-idx6.0` (old, non-mul1): has all of layer 78 including the fusion tensors.

The successful gate (`f53a433`, 06:26) therefore ran with `--mtp_model_dir` borrowing the
**entire draft component from the non-mul1 quant** against the mul1 target. The MTP layer
consumes the target's hidden state; a head quantized against a *different* main-path quant sees
systematically shifted inputs. This is the prime suspect for a1 dropping to 0.577 when every
matched-quant 32k measurement landed 0.69–0.88.

### 2.2 The sample is far too small for a kill decision

26 windows → 95% CI on p1 ≈ ±0.19 (i.e. p1 ∈ [0.38, 0.77]). Your own 32k logs document
same-config acceptance swinging **0.48–0.72 run-to-run**. A single 26-window point cannot
support a permanent shelving, in either direction.

### 2.3 Honest counter-evidence

DFlash — an independent draft mechanism — also landed T = 1.778 at 64k
(`GLM/RECOMMENDATION_DFLASH_SPEED_2026-07-11.md`). There is real probability that the
64k/WikiText-continuation regime is genuinely weak-acceptance. That is exactly what Phase A
(§5) measures for ~zero engineering cost, on both natural text and a code workload, before any
graph work is funded. (Note the DFlash comparison itself had numeric-stack-mismatch caveats —
`GLM/REVIEW_DFLASH_VERIFIER_GATE_2026-07-11.md` — so it corroborates weakly, not decisively.)

---

## 3. The stale blocker: the sparse TV graph was never retried with the R1 selection repair

The "three strikes — no more direct sparse TV graph retries" rule
(`PROPOSAL_MTP_BEAT_BASELINE` §9) predates the R1 root-cause discovery. Verified in code this
session:

1. **The root cause of the corruption class is known and fixed — but only for the decode
   graph.** `PROFILE_DECODE_64K_3BPW_2026-07-11.md` §4-R1: the custom
   `glm_idx_topk_fill_kernel` emits unordered / occasionally-garbage indices under
   multi-segment replay; the promoted repair is fixed-shape `torch.topk` over the stable
   −inf-masked bucket (`GLM_IDX_TOPK_CAPTURE_TORCH`), which is the literal sglang production
   design (`dsa_topk_backend.py::_topk_unfused`, `dsa_graph_safe=True`).
2. **The repair does not reach the TV window path.** `capture_torch_topk`
   (`exllamav3/modules/mla.py:3922`) requires `self._segment_graph_active`. The TV graph
   (`_forward_ls_tv_graphed`) instead sets `_prefill_graph_active`, so selection under TV
   capture falls into `graph_requires_custom_topk` (`mla.py:3926`) and uses **the exact kernel
   proven to corrupt under replay**. Consistently, the sparse TV graph gate still demands the
   diagnostic `GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK` override (`exllamav3/model/model_ls.py:357-364`),
   and its debug counter still checks the old `GLM_IDX_TOPK_KERNEL` (`model_ls.py:390`).
3. **The other capture ingredients now exist too:** the fixed-capacity contiguous-cache graph
   bucket (fixed the growing-`[:L]` gather OOB), captured torch.topk gated through full
   quality/corruption gates, and `e62d356` fixing the baseline→MTP graph-reuse illegal access.
4. Every prior sparse-TV failure was traced to the **selection cluster inside capture**
   (T-dependent `kc[:_glm_idx_kcache_len]` views, custom top-k, top-k republish). The dense TV
   graph — the one variant with no selection inside — works and was promoted at 16k. Removing
   the broken selection mechanism from capture is therefore attacking the confirmed failure
   cluster, not a fourth blind retry.

Conclusion: the graph lever is *re-opened*, but only behind the acceptance gate (§4 says why).

---

## 4. Decision math at the current bar

Win condition: `window_e2e_ms < T × 35.2` (bar = 28.42 tok/s). MTP tok/s = `T / window_e2e`.
For the current counters, `p1` and `p2` are cumulative accepted-position counts divided by
verify windows, so **`T = 1 + p1 + p2`**. Equivalently, with conditional acceptance
`a1 = p1` and `a2 = p2 / p1`, `T = 1 + a1 + a1·a2`. The original version incorrectly
multiplied the already-unconditional logged `p2` by `p1` a second time.

### 4.1 Realistic graphed D2 window at 64k/3.0bpw

| component | ms | basis |
|---|---:|---|
| decode-equivalent forward (graphed) | ~35 | promoted R1 measurement |
| 2 × marginal MoE row | ~18.8 | 7.1 ms @2.25bpw × 3.0/2.25 ≈ 9.4/row |
| debris / capture glue | ~3–5 | 32k floor showed floor ≈ ideal + debris |
| 2 × draft step (full-MoE layer 78) | ~3–4 | 1.1 ms @2.25bpw, scaled |
| accept (today 8.6 → trimmed ~3) | 3–8.6 | Phase-2 trim scoped, unbuilt |
| hidden update + glue | ~1.4 | Phase B logs |
| **window e2e** | **~57–66** | trimmed vs today's accept |

### 4.2 Outcome vs acceptance

| T | budget (ms) | graphed D2 outcome vs 28.42 bar |
|---|---:|---|
| 1.885 (measured, borrowed head, n=26) | 66.4 | **parity to +16%; still too small a sample** |
| 1.9 (kill line) | 66.9 | +1–17% — marginal |
| 2.0 | 70.4 | +10–19% |
| 2.228 (corrected 32k matched-head median) | 78.4 | **+19–37% (~34–39 tok/s)** |
| 2.553 (corrected 32k strong) | 89.9 | +36–58% (~39–45 tok/s) |

Reading: **the graph is necessary but not sufficient.** At T = 1.885 the pessimistic 66 ms
window is approximately parity. A robust projection above ~+10% still requires acceptance back in the matched-head range. This
is why acceptance work is Phase A and graph work is Phase C, not the other way round.

### 4.3 D1 vs D2 at weak a2

Marginal value of the second draft token = `p2 = a1·a2_cond` extra tokens for ~11 ms extra
window (1 MoE row 9.4 + 1 draft step ~1.6). At the measured acceptance, p2 = **0.308 tokens
per 11 ms = 28 tok/s marginal — approximately the 28.4 bar**, so D1 only slightly dominates
D2. Breakeven: D2 > D1 requires `p2 / 11 > T_D1 / window_D1`; with a graphed D1 window
≈ 50–53 ms and T_D1 = 1.577 this needs **p2 ≳ 0.33–0.35**, or conditional
`a2 ≳ 0.57–0.60` at a1 = 0.577. The corrected 32k median p1/p2 = 0.773/0.455 is safely above
that boundary.

Practical consequence: build the graphed window for **S ∈ {2,3}** and choose depth from the
measured (p1, p2) — or dynamically (Phase D guard). If p2 stays below ~0.33, prefer D1.

### 4.4 Ceiling restated

With a matched head at 32k-median-class acceptance and the R0 power state, graphed D2 projects
to **~34 tok/s at today's ambient, ~37–40 with R0**; strong-acceptance runs reach the
documented ~40–44 MTP band. If Phase B returns median T < 1.9 on both workloads with a matched
head, the honest ceiling stays the non-MTP ~29–31 and MTP stays shelved — permanently this
time, with defensible evidence.

---

## 5. Phased plan with go/no-go gates

Ordering principle: **spend zero graph-engineering effort until acceptance is proven
recoverable.** Phases A and B are cheap and decisive.

### Phase A — matched draft head (≈ half a day of quant time, no runtime code)

1. Produce a mul1-matched MTP component. Options in preference order:
   a. Re-run the MTP-component quantization against the mul1 target so layer-78 fusion tensors
      (`hnorm`, `enorm`, `eh_proj`) and the head are calibrated on mul1 hidden states
      (`GLM/quantize_mtp_parallel.py`, recipe in `GLM/MTP_Quant.md`).
   b. Since the head is a single layer, consider a **high-bpw head** (6–8 bpw, or fp16
      `eh_proj`) — draft-side cost is ~1.6 ms/step; accuracy matters far more than bytes here.
2. Keep `--mtp_model_dir` support (`cda2c39`) — it is the right mechanism; only the *source*
   of the component changes.
- **Gate:** head loads against the mul1 target; 4k forced-sparse smoke
  (`GLM_DSA_GATHER_MIN_CTX=2048 --lengths 4096`) coherent.

**Completed 2026-07-11 22:54 +08:** reused the production quant's dedicated 3.0bpw MUL1
layer-78 shard and added only the omitted input fusion (`eh_proj` FP16, `enorm`/`hnorm`
BF16) in a draft-only overlay. The 4k forced-sparse D2 smoke passed: 417.1 prefill tok/s,
20.35 decode tok/s, p1/p2 = 0.729/0.375 over 48 windows, T = 2.104, coherent generation
(`unique=74`, `max_run=1`).

### Phase B — acceptance-only re-measurement (½ day, decisive fork)

1. Same runner (`GLM/run_3bpw_64k_mtp_d2.sh`) with the matched head, but sized for statistics:
   `--n_meas 512` (≥ 200 windows), 3 runs, report cumulative p1/p2, conditional a1/a2,
   and `T = 1 + accepted/windows` per run and pooled.
2. Run **two workloads**: the WikiText natural-text prompt AND a code-continuation prompt
   (aligns with the DFlash resume gate — code text accepts higher and is the realistic serving
   load for this rig).
3. Same-session non-MTP control every time (daytime power caps make cross-session numbers
   invalid — Finding A of the 64k profile).
- **Go:** median T ≥ 2.0 on at least one workload → fund Phase C.
- **Marginal:** 1.9 ≤ T < 2.0 → fund Phase C only together with Phase D's accept trim
  (the arithmetic needs both).
- **Kill:** median T < 1.9 on both workloads with the matched head → MTP at 64k/3bpw is dead;
  update `AGENTS.md`/roadmap and stop. (Also record a1 alone: if a1 ≥ 0.70 while a2 collapses,
  the D1 variant re-enters via §4.3 — D1 breakeven is only T_D1 ≥ ~1.5, i.e. a1 ≥ ~0.5.)

**Completed 2026-07-11 23:35 +08 — GO:** WikiText per-run T was
2.604/2.527/2.631 (median 2.604; pooled 2.587 over 595 windows, p1/p2
0.861/0.726). Code was 2.658/2.658/2.700 (median 2.658; pooled 2.672 over
576 windows, p1/p2 0.901/0.771). All six controls and six MTP streams were
coherent with max_run=1. Phase C is funded; D2 is the selected depth.

### Phase C — graph the verify window with the repaired selection (2–3 days)

Two implementation routes; pick ONE after a half-day spike:

- **Route 1 (preferred): verify-through-segment-graph.** Generalize the promoted outer decode
  segment graph to S ∈ {2,3} token buckets, the sglang/vLLM shape. The verify window then
  inherits *everything* R1 already validated: `capture_torch_topk` engages naturally (it keys
  off `_segment_graph_active`), the fixed-capacity contig gather source, the request-safe reset
  from `e62d356`, and the corruption gates. New surface: S-row static buckets for the score
  buffer (`[S, W]` −inf-masked), per-row `topk_length`, S-row idx buffer — all existing
  protocols widened from S=1.
- **Route 2: repair the existing TV graph.** Extend `capture_torch_topk` (`mla.py:3922`) to
  also engage under TV capture (`_prefill_graph_active` + a TV-specific env, e.g.
  `GLM_MTP_TV_TOPK_CAPTURE_TORCH=1`), give the extend path the fixed-width `[S, W]` score
  bucket (today it scores over the T-dependent `kc[:_glm_idx_kcache_len]` view — one of the
  original failure suspects), and route its gather through the fixed-capacity contig bucket.
  Retire the `UNSAFE_TOPK` diagnostic gate.

Route 1 is preferred because it deletes the parallel TV-graph machinery instead of patching
it, and the depth choice (D1/D2) becomes a bucket choice.

- **Validation order (unchanged discipline):** 4k forced-sparse coherence over ≥ 48 windows →
  `GLM_DSA_GATHER_BOUNDS_CHECK=1` run + `(sel >= T).any()` tripwire → 32k window bench →
  16k dense-TV no-regression → 5× fresh-process corruption gate (the `!!!!` class is
  timing-sensitive).
- **Gate:** coherent everywhere; D2 window ≤ 66 ms (≤ 60 stretch); acceptance within ±0.05 of
  the eager same-process arm; 16k dense numbers unchanged.
- **Failure meaning:** with selection repaired, a corrupting sparse window graph would be the
  decisive bisection result (few captured-op classes remain); fall back to per-full-layer split
  capture (21 eager boundaries) — projected window ~66–68 ms, still Phase-B-arithmetic-positive
  at T ≥ 2.0 only with the Phase D trim.

**Completed 2026-07-12 — FAIL:** the direct repaired graph stayed bounds-safe but
collapsed 4k generation/acceptance. The per-full-layer split restored coherent
4k generation; device bisection found cuda:0-3 acceptance-exact at 4k. That
front-only candidate then failed the decisive 32k same-process gate: eager
T=`2.244`, `20.58 tok/s`, `109.1 ms/window`; graph T=`2.020`, `17.40 tok/s`,
`116.1 ms/window`. This misses both acceptance parity and the <=66 ms window
gate. Do not continue graph-coverage tuning.

### Phase D — accept host trim, 8.6 → ~3 ms (½–1 day, independent, do regardless of C)

Batched window sampling + GPU-side accept compare + single end-of-window sync (scoped in
`PLAN_MTP_SPARSE_SPEED_WIN` §L2; insertion point is the existing `GLM_MTP_FAST_ACCEPT` path,
`generator.py` ~1289–1435). At §4's margins this is ~2 tok/s — **mandatory, not optional**,
whenever T lands in the 1.9–2.1 band.
- **Gate:** accept ≤ 4 ms profiled; zero acceptance change.

**Completed 2026-07-12 — host gate PASS, speed promotion FAIL:** fine-grained
profiling showed sampling/transfer and `receive_sample` were only ~0.1 ms each;
the actual 12.6 ms cost was repeatedly walking the entire nested model trees to
find speculative rewind callbacks. Caching those bound callbacks cut the
profiled accept region from `12.8` to `0.6 ms/window` and the 4k MTP arm from
`21.14` to `24.35 tok/s`, coherent. At 32k the window fell `109.1 -> 98.0 ms`
but MTP was only `21.94` versus `21.22` graph-off. Final 64k: T=`2.402`, window
`104.0 ms`, MTP `23.10` versus graphed control `25.84`; no Phase E.

### Phase E — dynamic depth guard + promotion (after a C win)

1. Rolling-T̂ estimate; if `T̂ × 35.2 < window_e2e`, drop D2 → D1 → plain decode with
   hysteresis. Makes MTP never-worse-than-baseline and resolves §4.3 automatically.
2. Promotion: 3× same-process 64k runs (`--n_meas 512`), median ≥ 28.42 × 1.10 at matched
   ambient, coherent (`unique`/`max_run` gates), a1/a2 reported, TTFT reported with the
   promoted MTP prefill-pipeline config, 16k dense TV + prefill pipeline unregressed, 5×
   fresh-process corruption gate. Only then update the roadmap verdicts.

---

## 6. Risks

| risk | mitigation |
|---|---|
| matched head does not recover acceptance (64k regime genuinely weak — DFlash corroborates at T=1.778) | Phase B is the cheap decisive fork; kill line predeclared; code workload gives the second chance the serving load actually needs |
| acceptance nonstationarity masks the A/B | ≥200 windows, 3-run medians, same-process controls only, always report p1/p2, conditional a1/a2, and direct T |
| sparse window graph corrupts even with torch.topk selection | validation ladder catches it at 4k in minutes; split-capture fallback priced in §5-C; failure is itself the final bisection answer |
| daytime power caps invalidate comparisons | same-session A/B only (Finding A); promotion runs at matched/R0 ambient |
| D3/S=4 verify segfault (open bug) | out of scope; D2/D1 only until separately triaged |
| MTP prefill TTFT regression hollows out the e2e win | promotion must re-enable `GLM_MTP_PREFILL_PIPELINE=1` and report TTFT (the 06:26 gate's 314.8 tok/s prefill ran pipeline-off by necessity) |

## 7. What NOT to do (carried forward, still binding)

- No shared-top-k / selection-free window retries — dead (hit rate 30–38%, rewind clears the
  cache; three variants measured, all rejected).
- No direct retention of `_glm_idx_cached_topk` across `rewind_speculative` — measured loopy.
- No top-k republish retry, no slot-flatten MoE, no `EXL_BSM_F_THRESHOLD=3` fused arm.
- No D3 work before D2 wins and the S=4 segfault is triaged.
- No draft-head *retraining* (quant-matching in Phase A is calibration, not training).
- No re-running the 3-run promotion median without a real window/host-cost change.
- Do not reuse `GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK` for anything but diagnostics; Phase C
  retires it.

## 8. Key evidence index

| fact | where |
|---|---|
| 64k D2 gate: 16.00 tok/s, p1=0.577 p2=0.308, corrected T=1.885, 26 windows | commit `f53a433`; log `/home/remichu/logs/glm-3bpw-64k-mtp-d2-mixdraft-20260711.log` |
| mul1 quant missing layer-78 fusion tensors → borrowed head | commit `cda2c39` entry; weight-map diff (this session) |
| promoted bar 28.42/28.69 tok/s; R1/R2 details; power-cap Finding A | `GLM/PROFILE_DECODE_64K_3BPW_2026-07-11.md` |
| custom top-k corrupts under replay; torch.topk repair + sglang precedent | same, §3.1/§4-R1 |
| `capture_torch_topk` requires `_segment_graph_active` | `exllamav3/modules/mla.py:3922-3933` |
| TV sparse graph still gated on UNSAFE_TOPK, checks old kernel env | `exllamav3/model/model_ls.py:341-392` |
| request-safe decode graphs for MTP | commit `e62d356` |
| 32k floors, acceptance classes, accept 8.6 ms, marginal MoE 7.1 ms/row | `GLM/PROPOSAL_MTP_BEAT_BASELINE_2026-07-09.md` §1–2 |
| SF/shared-topk lever dead (hit-rate post-mortem) | same, §10–13 |
| DFlash T=1.778 at 64k (corroborating weak-acceptance risk) | `GLM/RECOMMENDATION_DFLASH_SPEED_2026-07-11.md` |

---

## 9. 2026-07-12 review addendum — the win still closes; two levers were never tried

**Author context:** post-NO-GO review of the full Phase A–D record (experiment log entries
2026-07-11 22:49 through 2026-07-12 00:42) plus a code audit of the verify path. The NO-GO
above is correct **for the program as executed**: acceptance sampling is exhausted and
graph-*coverage* tuning is dead. But the final entry's reopening condition — "a materially
new verifier-forward lever" — is already satisfiable from evidence in this repo. Two levers
remain, both quantified below, and the first needs no graph work at all.

### 9.1 The NO-GO arithmetic is a near-miss, not a structural loss

Acceptance is no longer the problem — it is now the *strongest* input:

| gate | T | window (T / emitted tok/s) | eager decode step (same-session control) |
|---|---:|---:|---:|
| 4k post-Phase-D (00:23 entry) | 2.061 | **84.6 ms** | 45.0 ms (22.21 tok/s) |
| 32k post-Phase-D (00:29 entry) | 2.149 | **98.0 ms** | 47.1 ms (21.22 tok/s) |
| 64k final gate (00:36 entry) | 2.402 | **104.0 ms** | 51.1 ms (Phase-B eager control) |

Win budgets at these T values (`window < T × 35.2` for the 28.42 bar):

- parity: **84.6 ms** at T=2.402; **91.1 ms** at Phase-B pooled T=2.587
- +10% promotion bar (31.26 tok/s): **76.8 ms** at T=2.402; **82.8 ms** at T=2.587

Read the first table against the budgets: **the post-Phase-D 4k window (84.6 ms) already
meets the 64k parity budget.** The entire remaining loss is (a) the window's context growth
4k→64k of +19.4 ms while the eager decode step grows only +6.1 ms over the same span, plus
(b) a context-independent residual. Decomposed at 64k: window − decode-step = 52.9 ms,
whereas the true marginal content of a D2 window is only ~26–30 ms (2 × 9.4 ms MoE rows §4.1,
~3–4 ms draft steps, 0.6 ms cached accept, 1.4 ms hidden update, ~2–4 ms marginal
indexer/attention). **≈ 23–27 ms of the 64k window is recoverable overhead**, and removing it
lands the window at **~77–81 ms** — a win against the promoted bar with the *measured* T, no
graphs involved.

### 9.2 Where the recoverable ~25 ms lives (verified in code, 2026-07-12)

The verify forward runs through a dedicated path
(`forward_cache_latent_target_verify`, `exllamav3/modules/mla.py:4126`) that is excluded
from every promoted 64k decode lever, each hard-gated on `seqlen == 1`:

| promoted decode lever (+% when promoted) | gate excluding the S=2/3 verify rows |
|---|---|
| contiguous-cache gathered decode attention (+10.2%) | `gather_decode = (seqlen == 1 and ...)` — `mla.py:4197`; S>1 takes the sparse-prefill-style route with per-query masking over the full-L cache |
| seqlen=1 explicit BMM latent contractions (+1.7% + einsum-planning host overhead) | `decode_bmm = seqlen == 1 and ...` — `mla.py:2388`, `mla.py:4736`; the promoting entry (01:34) states outright "multi-token target verify ... unchanged" |
| fixed-shape −inf-masked score bucket + stable top-k | TV path still scores over the T-dependent `kc[:_glm_idx_kcache_len]` view (§5 Route 2) |
| decode/segment graph fast paths | `mla.py:4427-4433`, all `seqlen == 1` |

Independent corroboration that this path is ~2× too expensive: the 2026-07-08 probe measured
a plain seqlen=3 extend forward at **64–75 ms at 16k versus ~33 ms decode** — a 2× cost for
~20% more real compute. The window being nearly flat across 4k→64k (84.6/98.0/104.0 ms)
against §1's "~7k host-paced launches" confirms the overhead is host/dispatch-dominated and
fallback-path-shaped, not 64k math.

### 9.3 Lever 1 (do first): S-row decode-path port — eager, no graphs, ~1–2 days

Make the verify window *actually* decode-like: widen the promoted seqlen=1 decode path to
S ∈ {2,3} (a per-row loop over the gathered-attention/indexer stage is acceptable; keep
grouped verify MoE, fast accept, and the Phase-D rewind cache, all already promoted or
landed):

1. **Step 0 gate (half-day, before any port):** synchronized `tv_*` region profile of the
   *current optimized* eager 64k window (`tv_lat_proj`, `tv_idx`, `tv_attn`, MoE, glue)
   side-by-side with the same regions of a promoted eager decode step. Predeclared GO:
   ≥ 15 ms sits in regions where the seqlen==1 path has a promoted cheaper equivalent.
2. Port, in expected-value order: per-row contiguous-gather attention; fixed-shape
   `[S, W]` −inf-masked score bucket + `torch.topk` (replacing the `kc[:len]` view — this is
   also exactly the surface Route 1 captures later, so nothing is thrown away); BMM latent
   for S rows; einsum→BMM glue.
3. **Gates:** 4k forced-sparse coherence ≥ 48 windows → same-process old-verify vs new-verify
   eager A/B with acceptance neutrality over ≥ 200 pooled windows (numerics change, so this
   must be measured, per the §6 nonstationarity discipline) → 32k window measurement → 64k
   same-session vs graphed control and vs the true promoted-bar shape.
4. **Success:** 64k window ≤ 81 ms (≈ 29.7–31.2 tok/s at T=2.402; 32.0–33.6 at T=2.587) →
   fund Phase E promotion directly from eager. 81–88 ms → fund only together with Lever 2.
5. **Kill:** Step-0 profile shows < 15 ms recoverable, or the ported window measures > 88 ms
   at 64k. Then and only then is the §0 "no win" verdict confirmed for the eager route.

### 9.4 Lever 2: Route 1, gated on bit-exactness — the variant Phase C never built

Phase C executed **Route 2** (patch the parallel TV graph) and its split-capture fallback;
**Route 1 (verify-through-segment-graph) was only spiked and abandoned for effort** (23:42
entry: "chose the smaller existing TV-graph repair surface"). The recommendation's own §5
preference was Route 1. It remains unfalsified — and Phase C's failures were as much
methodology as mechanism:

- **The ±0.05-T same-process gate cannot debug a graph.** At ~50 windows, the observed T
  deltas (−0.24…−0.73) are a handful of accept flips; the gate detects drift but cannot
  localize it, which is what produced the device-allowlist bisection spiral that the final
  entry correctly banned.
- **Coherent-but-lower-T is the signature of numeric divergence, not state corruption.**
  Emitted tokens always come from the target, so small captured-kernel numeric differences
  keep output coherent while flipping near-tie argmaxes that the (eager-aligned) draft then
  misses — a2 collapsing first, individually-clean device groups failing to compose, and
  raw-BC making parity *worse* are all kernel-numerics effects, inexplicable as a single
  state bug.
- **Bit-exactness is achievable on this stack and there is a proven harness.** The promoted
  decode segment graph passed a strict teacher-forced gate — max |Δlogit| = 0, argmax
  agreement 1.0000, all 5,376 top-k records exact — once the RoPE position-source fix and
  raw-BC capture were combined (entry 2026-07-11 08:49, `run_r3_allgraph_posfix_rawbc.sh`).

**Plan:** (1) build the S-row analog of the R3 harness first — same prefix/state, eager
window vs graphed window, require exact logits on **all S rows** and exact top-k records;
(2) implement Route 1 as capture of the Lever-1 S-row decode path in the existing segment
graph with S ∈ {2,3} buckets, inheriting `capture_torch_topk` (keys off
`_segment_graph_active`), the fixed-capacity contig source, position-source staging, and the
`e62d356` request-safe reset; (3) **no acceptance or speed run is permitted for a candidate
that has not passed the bit-exact gate** — if bit-exact, acceptance parity is guaranteed by
construction and the entire Phase-C failure mode is unreachable. Projection: §4.1's 57–66 ms
window → **36–42 tok/s at T=2.4, +27–48% over the bar**. Kill: the bit-exact gate is
unreachable with the full known recipe applied → close graph work permanently, keep Lever 1.

### 9.5 Supporting fixes required for an honest final gate

- **Memory shape:** the final gate's control ran *without* the production contiguous cache
  (the combined shape OOMed on cuda:0, 00:33 entry) and measured 25.84, not the 28.42 bar.
  The draft overlay duplicates the 5.1 GB layer-78 MUL1 shard onto cuda:0; place the overlay
  on cuda:1 (24 layers vs cuda:0's 26, same 4 GiB reserve) or another device with headroom so
  the true promoted control shape fits. Promotion comparisons must be against that shape,
  same-session.
- **TTFT:** promotion runs re-enable `GLM_MTP_PREFILL_PIPELINE=1` (the 4.73× MTP prefill
  slowdown in the final gate was a runner constraint, already flagged in §6).
- Phase E depth guard and same-session-A/B discipline unchanged.

### 9.6 Revised outcome table (measured T, no acceptance assumptions)

| state | 64k window (ms) | tok/s @ T=2.402 | tok/s @ T=2.587 | vs 28.42 bar |
|---|---:|---:|---:|---|
| today (post-Phase-D eager) | 104.0 | 23.1 | 24.9 | −19% / −12% |
| Lever 1 target (S-row decode port) | 77–81 | 29.7–31.2 | 32.0–33.6 | **+4% to +18%** |
| Lever 1 + Lever 2 (Route 1, bit-exact) | 57–66 | 36.4–42.1 | 39.2–45.4 | **+28% to +60%** |

**Recommended order:** Lever 1 (1–2 days, independently promotable, and its S-row buckets
are the exact capture surface Route 1 needs) → if ≥ parity, either promote eager or fund
Lever 2 for the +30–60% band. This sequencing spends nothing on graphs until the eager
arithmetic is banked, mirroring the Phase-A/B-before-C discipline that worked.
