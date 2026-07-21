# ADVICE — MTP D2 did not pan out: what actually blocked it and how to address it (2026-07-12)

**Scope:** post-mortem of the 2026-07-11 22:49 → 2026-07-12 01:29 MTP D2 program
(Phases A–D plus the §9 Lever-1 addendum trial, `GLM/experiment_result.md` entries in that
range) and a concrete plan for the one route that remains open. Companion to
`GLM/RECOMMENDATION_MTP_D2_SPEED_WIN_2026-07-11.md` (esp. §9).

---

## 1. TL;DR

- **Acceptance is solved and is no longer the problem.** The matched MUL1/FP16-fusion draft
  head (Phase A/B) delivers pooled **T = 2.59–2.67** at 64k on both WikiText and code —
  decisively above every breakeven.
- **The blocker is the target-verify window, and it is host/dispatch-bound, not math-bound.**
  After every landed optimization the 64k window is **91.6 ms** vs a parity budget of
  **~84.6 ms** (28.42 tok/s bar, T=2.402) and a +10%-promotion budget of **~76.8 ms**.
  The window is nearly flat 4k→64k (86.4 / 90.9 / 91.6 ms), which is launch overhead, not
  context math.
- **Eager micro-porting has plateaued.** The indexer full-score port recovered 12.4 ms; the
  next port (S-row MLA tail gather/BMM) recovered **zero** and was reverted. Chasing the
  remaining ~10–15 ms region-by-region in eager mode is dead — the overhead is spread across
  ~7k per-window kernel launches.
- **The graph route failed for methodology reasons, not mechanism.** Phase C ran Route 2
  (patch the TV graph) gated on ±0.05 T acceptance — a gate that can detect drift but cannot
  localize it — and never combined the full recipe (RoPE position-source staging **plus**
  raw-BC capture) that made the promoted decode segment graph **bit-exact** on 2026-07-11.
- **Recommendation: fund Lever 2 / Route 1 exactly as §9.4 specifies** — capture the S-row
  decode-like verify path in the promoted segment graph, gated on a *bit-exact* S-row
  harness, with acceptance/speed runs forbidden until bit-exactness passes. Projection:
  57–66 ms window → **36–42 tok/s at T=2.4 (+28–48% over the bar)**. If bit-exactness is
  unreachable with the full known recipe, close MTP-for-speed permanently and keep the
  landed side-wins.

---

## 2. What happened last night (condensed, all numbers from `experiment_result.md`)

| stage | result | verdict |
|---|---|---|
| Phase A (22:49) — matched MUL1 draft overlay | builds, loads, coherent; 4k T=2.104 | PASS |
| Phase B (22:58) — 6× 64k acceptance runs | pooled T=2.587 (WikiText) / 2.672 (code), all coherent | **GO**, decisive |
| Phase C attempt 1–2 (23:42, 23:45) — TV-graph direct capture | fast (+39.5%) but degenerate output (`unique=11`) | FAIL quality |
| Phase C split capture (23:49–00:16) — full-indexer layers eager, shared runs graphed | coherent, but graph arm loses T (−0.24…−0.36); drift localized to cuda:4–5 (3090s, layers 61–68); passing device groups **do not compose**; front-only fails 32k gate (T −0.224, window +7 ms) | **REJECT** |
| Phase D (00:19–00:34) — accept-host trim | rewind-callback cache: 12.6 → 0.6 ms/window (−11.1 ms at 32k) | PASS, landed |
| Final 64k gate (00:36) | MTP 23.10 vs same-session graphed control 25.84 (−10.6%); window 104.0 ms | **NO-GO** |
| Addendum Lever 1 (01:02–01:29) — S-row indexer full-score port | −12.4 ms → **91.6 ms** window at 64k; MTP 25.06 vs control 26.20 (−4.3%); MLA-tail follow-up port gained nothing, reverted | improvement kept (default-off), promotion still missed |

Two facts frame everything below:

1. **The gap is small.** 91.6 ms vs an 84.6 ms parity budget is ~7 ms; vs the same-session
   control MTP is only −4.3%. This is a near-miss, not a structural loss.
2. **The gap is host-shaped.** Window grows only +5.2 ms from 4k→64k while true context math
   should grow far more; the eager decode step grows +6 ms over the same span. Per §9.1 the
   decomposed 64k window carries ~10–14 ms of pure dispatch overhead beyond its ~27–30 ms of
   real marginal compute.

## 3. Root-cause reading of the Phase-C graph failure

The Phase-C record is fully consistent with **captured-kernel numeric divergence** and
inconsistent with a state/corruption bug:

- Output stayed **coherent** while T dropped — emitted tokens always come from the target,
  so small numeric deltas flip near-tie argmaxes that the eager-aligned draft then misses.
  a2 collapsed first (e.g. p2 .327→.104 in the same process), exactly the
  most-tie-sensitive position.
- Individually parity-clean device groups (0–3 alone, 6–7 alone) **failed when composed**
  (00:08 entry) — accumulated path drift, not a discrete bug.
- Raw-BC capture made parity **worse** (23:55) — a kernel-choice numeric effect.

Two methodology gaps mean Route 1 was never actually falsified:

- **Wrong gate.** ±0.05 T over ~50 windows is a handful of accept flips; it detects drift
  but cannot localize or attribute it. That gate produced the device-bisection spiral.
  The promoted decode segment graph was validated with a **bit-exact teacher-forced
  harness** (max |Δlogit| = 0, argmax agreement 1.0000, all 5,376 top-k records exact —
  entry 2026-07-11 08:49, `GLM/run_r3_allgraph_posfix_rawbc.sh`). No MTP graph candidate
  was ever held to that standard.
- **Incomplete recipe.** Decode-graph bit-exactness required the RoPE **position-source fix
  combined with raw-BC capture**. Phase C tried raw-BC *alone*, on the split-capture
  variant, judged in T-space — the known-good combination was never tested on the verify
  path.

## 4. Recommended plan (ordered, with gates)

### Step 1 — S-row bit-exact harness first (~½ day, no new runtime code)

Build the S∈{2,3} analog of the R3 harness before writing any graph code: same
prefix/state, run one eager verify window and one graphed verify window, require
**exact logits on all S rows and exact top-k records**. Start from
`GLM/run_r3_allgraph_posfix_rawbc.sh` + `GLM/profile_mtp_target_verify.py --mtp_model_dir`
(already supports the matched overlay). This harness is the kill-switch for the whole
route: every graph candidate below runs through it *before* any acceptance or speed run.

### Step 2 — Route 1: capture the S-row decode path in the promoted segment graph (~2–3 days)

Not the parallel TV graph (Route 2 — twice rejected, closed). Capture the Lever-1 S-row
decode-like verify forward in the **existing promoted segment graph** with S∈{2,3} buckets,
inheriting the full known-good recipe in one shot:

- captured `torch.topk` keyed off `_segment_graph_active`;
- fixed-capacity −inf-masked score bucket (replaces the T-dependent `kc[:len]` view —
  the same surface `GLM_MTP_TV_INDEXER_FULL_SCORE` already builds, `mla.py:3793`);
- fixed-capacity contiguous latent source;
- RoPE position-source staging **and** raw-BC capture together (the R3-proven pair);
- the `e62d356` request-safe reset.

The `seqlen == 1` gates to widen are `gather_decode` (`mla.py:4197`), `decode_bmm`
(`mla.py:2388`, `mla.py:4736`), and the graph fast-path checks (`mla.py:4427-4433`).
A per-row loop over the gathered-attention stage is acceptable; keep grouped verify MoE,
fast accept, and the rewind cache.

**Hard rule (predeclare it in the runner): no acceptance or speed measurement for any
candidate that has not passed Step 1 bit-exact.** If it is bit-exact, acceptance parity is
guaranteed by construction and the entire Phase-C failure mode is unreachable — the ±0.05-T
gate and device allowlists are banned tools for this route.

### Step 3 — measurement ladder (only after bit-exact passes)

1. 4k forced-sparse coherence (≥48 windows) — smoke only.
2. 32k window measurement, same-process eager-vs-graph.
3. 64k same-session vs the **true promoted control shape**. Two supporting fixes are
   mandatory for honesty (§9.5):
   - **Place the draft overlay on cuda:1, not cuda:0.** The final gate's control ran
     without the production contiguous cache because the 5.1 GB overlay OOMed cuda:0
     (00:33 entry) and measured 25.84 instead of the 28.42 bar. cuda:1 carries 24 layers
     vs cuda:0's 26 with the same 4 GiB reserve.
   - **Re-enable `GLM_MTP_PREFILL_PIPELINE=1`** for promotion runs; the 4.73× MTP prefill
     slowdown was a runner constraint, not a property of the design.
   - Same-session A/Bs only (GPUs are power-capped in daytime; the 28.42 bar is
     night-state).

**Success:** 64k window ≤ 81 ms → fund Phase-E promotion (dynamic depth guard + 3-run
ladder). §4.1 projects 57–66 ms → 36–42 tok/s at T=2.4.
**Kill:** bit-exactness unreachable with the full recipe applied → close graph work and
MTP-for-speed permanently at this quant/topology. Do not fall back to acceptance-gated
graph tuning under any circumstances.

## 5. What NOT to reopen (already falsified, keep it that way)

- **Route 2 / TV-graph repair and split capture** — three variants failed; direct capture
  breaks quality, split capture breaks acceptance, device groups don't compose.
- **Eager region-by-region porting beyond what landed** — the MLA-tail port measured zero
  gain; the remaining overhead is distributed dispatch, only a graph removes it.
- **D1 fallback** — at p1=0.88, T_D1≈1.88 gives a parity budget of only ~66 ms while the
  D1 window saves at most ~12 ms from ~92 ms. Strictly worse than D2; §4.3 stands.
- **Acceptance sampling / draft-head work** — draft cost is ~3–4 ms of a ~92 ms window and
  T is already 2.4–2.6; nothing material lives there.
- **±0.05-T same-process gates as a graph-debugging tool** — detection without
  localization; replaced by the bit-exact harness.

## 6. Keep regardless of outcome (already banked)

- **Phase-D rewind-callback cache** — 12.6 → 0.6 ms/window host accept, unit-tested
  (`tests/test_speculative_rewind_cache.py`), low-risk, independent of MTP promotion.
- **`GLM_MTP_TV_INDEXER_FULL_SCORE=1`** (default-off) — −12.4 ms/window at 64k, coherent
  at 4k/32k/64k.
- **Matched draft overlay artifact**
  (`/mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.0bpw-mul1-fp16-fusion`) and its builder
  `GLM/build_mtp_mul1_overlay.py` — Phase B proved it fully recovers acceptance; it is the
  head any future MTP work starts from.
- The corrected direct-T accounting (`T = 1 + accepted/windows`) in the D2 runner.

## 7. Effort/expected-value summary

| option | effort | 64k window | outcome vs 28.42 bar |
|---|---|---:|---|
| do nothing (current eager, Lever 1 kept) | 0 | 91.6 ms | −4% vs same-session control; no promotion |
| Route 1, bit-exact-gated (recommended) | ~3–4 days | 57–66 ms | **+28% to +60%** (36–42 tok/s at T=2.4–2.6) |
| any acceptance-gated graph variant | — | — | banned; already failed 3× |

The single most important discipline change: **bit-exactness is the gate, not acceptance.**
It is proven achievable on this exact stack, it is binary, it localizes failures to the
layer/record that diverges, and it converts the one failure mode that killed Phase C into
something that cannot happen by construction.
