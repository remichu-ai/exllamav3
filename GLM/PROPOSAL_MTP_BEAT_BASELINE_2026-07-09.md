# PROPOSAL — Selection-free sparse verify window: the path for MTP D2 to beat non-MTP decode at 32k

**Date:** 2026-07-09 +08 (evening session)
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch `glm5.2-mtp-allocator-fix`, head `d50f5b1`
**Model:** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`, 5-GPU F7 tensor-p, `CUDA_VISIBLE_DEVICES=0,6,7,2,1`
**Supersedes for next work:** the "Recommendation for next session" section of
`GLM/HANDOVER_mtp_phaseC_sparse_tv_graph_2026-07-09.md` (this proposal is the
concrete design that section asked for). `GLM/PLAN_MTP_SPARSE_SPEED_WIN_2026-07-09.md`
remains the measurement reference.
**Status:** proposal only — no production code written this session. One new
diagnostic measurement was run (§2).

> **2026-07-10 correction:** the proposal's normal target-decode premise and
> `25.49` comparison bar are superseded. `index_topk_freq=4` is the GLM-5.2
> full/shared layer cadence, not permission to reuse one target selection for
> four autoregressive tokens. ExLlama's `GLM_IDX_AMORTIZE` path was removed to
> mirror SGLang/vLLM. MTP-specific sharing may still be studied only under the
> checkpoint's `index_share_for_mtp_iteration` semantics and needs a fresh
> native-schedule A/B; do not use this document to reintroduce cross-token reuse
> in ordinary target decode. The Phase-1 prototype later failed its 32k speed
> gate (see `GLM/experiment_result.md`).

---

## 0. TL;DR

MTP D2 currently loses to healthy non-MTP sparse decode (24.29 vs 25.49 tok/s
median at 32k) because the verify window costs ~87 ms e2e while it only earns
~2.1 tokens. This session measured the two missing numbers:

1. **The graphed sparse D2 window floor at 32k is 65.0 ms** (57.4 ms for D1),
   measured with the known-incoherent diagnostic graph
   (`GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1`). So a *correct* graph is worth
   ~15–20 ms/window — the single biggest remaining lever, exactly as the launch
   profile predicted.
2. **The only thing standing between us and that graph is the DSA
   selection/top-k**, and the model config says we don't need it inside the
   window at all: `index_topk_freq=4`, `index_skip_topk_offset=3`,
   `index_share_for_mtp_iteration=True`. GLM-5.2 is *trained* to run with top-k
   selection up to 3 positions stale and shared with the MTP iteration. A D2
   verify window spans exactly 3 positions.

**The proposal: make the verify window selection-free.** Reuse the decode-step
top-k selection (already cached per full-indexer layer by the
`GLM_IDX_AMORTIZE` machinery) for all rows of the verify window, injecting the
window's own new positions into the fixed-width index buffer. The window then
contains **no scoring GEMM, no top-k, no sort, nothing T-dependent** — it
becomes the same op class as the *dense* TV window, which already graphs
correctly (+10.6% promoted at 16k). Graph capture stops being a research
problem and becomes plumbing.

Projected D2 e2e at median acceptance: **~31 tok/s vs the 25.49 bar (+23%)**,
with parity-or-better even at the weakest acceptance ever measured (§5).

---

## 1. Where we are (all numbers 32k sparse, this repo)

| quantity | value | source |
|---|---:|---|
| healthy non-MTP sparse decode (the bar) | **25.49 tok/s** (39.2 ms/tok) | documented healthy baseline, graph-off |
| baseline decode same-run class | 22.4–25.2 tok/s (40.35 ms/tok typical) | component-costs log |
| MTP D2 grouped-MoE 3-run median | **24.29 tok/s** (−4.7% vs bar) | promo log 2026-07-09 16:03 |
| isolated D2 window, eager grouped-MoE | ~72.0 ms | window bench |
| D2 window kernel-time floor (nsys) | 62.9 ms (7,145 launches) | `nsys_mtp_moe_batch_32k_d2_20260709` |
| verify host cost (fast-accept on) | sample_accept ~8.6 ms + hidden_update 1.4 ms | Phase B logs |
| draft head | ~1.1 ms/step | component costs |
| **NEW: unsafe-graphed D2 window** | **65.02 ms** (64.6–65.5, n=12) | §2 this session |
| **NEW: unsafe-graphed D1 window** | **57.43 ms** (56.7–58.1, n=12) | §2 this session |

Acceptance across same-config 32k runs (the dominant noise source):

| run class | a1 | a2 | T = 1 + a1 + a1·a2 (D2) |
|---|---:|---:|---:|
| strong | 0.876 | 0.677 | 2.469 |
| median | 0.773 | 0.455 | 2.125 |
| weak | 0.692 | 0.192 | 1.825 |

Win condition: `window_e2e_ms < T × 39.2`. Budgets: strong 96.8 ms, median
83.3 ms, weak 71.5 ms. Today's D2 window_e2e ≈ 87.5 ms (= 2.125/24.29) — wins
only on strong runs. That is the entire problem statement.

## 2. New measurement this session — the graphed floor at 32k

Ran `GLM/bench_mtp_verify_window.py --length 32768 --depths 1,2 --backend
extend` with the full production sparse env, `GLM_MTP_VERIFY_MOE_BATCH=1`, and
the **diagnostic-only** direct sparse capture
(`GLM_MTP_TV_GRAPH=1 GLM_MTP_TV_GRAPH_SPARSE=1
GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1`).
Log: `/home/remichu/logs/glm-mtp-unsafegraph-window32k-20260709.log`.

- **D1 57.43 ms, D2 65.02 ms**, tight (±0.5 ms). D2−D1 = 7.6 ms ≈ exactly the
  marginal MoE cost of one more verify token (75 MoE layers × 8 routed experts,
  weight-bandwidth-bound) — confirms the rest of the window is seqlen-flat.
- Generation was repetitive/incoherent and acceptance collapsed (D2 acc 0.380)
  — expected; this capture corrupts selection state on replay. **Timing is the
  only thing this run is for**: kernels executed are the same set a correct
  graph would execute, so 65 ms is the honest floor for a graphed D2 window
  (kernel sum 62.9 ms + ~2 ms replay/glue).

Deeper nsys mining (same `nsys_mtp_moe_batch_32k_d2_20260709.sqlite`) of the
eager grouped-MoE window, to show where a correct graph wins:

| where the 100 ms profiled window goes | ms |
|---|---:|
| kernel busy (all 5 GPUs, sequential pipeline) | 62.9 |
| within-span idle, gaps < 20 µs (~6,600 dispatch-paced launches) | ~17.7 |
| within-span idle, 322 gaps 20–100 µs + 71 gaps > 100 µs | ~19.7 |
| host API alone: 6,171 × `cudaLaunchKernel` = 15.0 ms + memcpy/sync ≈ 21 ms | (inside the gaps) |

Kernel-time composition (grouped MoE **is** engaged — 225 grouped GEMV
launches ≈ 3/MoE-layer, not a per-token loop):

| bucket | launches | ms | scaling with S |
|---|---:|---:|---|
| MoE expert GEMVs (grouped) + reduce | ~830 | 21.3 | **linear** (~7.1 ms/token) |
| b12x sparse attention (68 SM120 layers) | 68 | 14.4 | flat |
| dense quant GEMM (q/kv/o/indexer projections) | ~560 | 10.8 | flat (weight-bound) |
| DSA indexer score/top-k/sort | 285 | 4.3 | flat-ish |
| copy/cat/elementwise debris + other | ~5,400 | ~10.2 | mostly flat |

Two structural conclusions:

1. Everything except MoE is seqlen-flat → each extra verify token costs ~7 ms
   of unavoidable weight reads. The **ideal** D2 window is
   `decode_floor(≈38) + 2×7.1 + debris ≈ 55–58 ms`. The measured 65 ms graphed
   floor is already close; the gap is debris + selection.
2. The 25–37 ms of dispatch idle is only recoverable by capture (host is pacing
   ~9 µs/launch over ~7k launches). Eager micro-optimizations cannot get there;
   this is why every eager lever so far (grouped MoE −7, fast-accept −0.4)
   moved the needle less than hoped.

## 3. Why the direct sparse graph keeps failing, and how to stop fighting it

Evidence from Phase C: replacing `torch.topk` with a graph-safe kernel didn't
fix coherence; republishing graph-produced top-k didn't either. The remaining
suspects are all in the same functional cluster — the **selection subsystem
captured over a growing indexer K-cache**: T-dependent score-view lengths baked
at capture (`kc[:_glm_idx_kcache_len]` is a host-int view), bucketed-length
masking interactions, and the full→shared top-k republish across
segment/device boundaries (`params["_glm_dsa_topk"]` movement with explicit
syncs and CPU bounce for the bad P2P pair — Python that simply does not run
during replay). The cache *appends* are already graph-safe
(`_b12x_pack_new` / `_glm_indexer_cache_update` both use the
`_prefill_graph_cs` device-scalar `index_copy_` protocol).

We could keep bisecting that cluster. **Or we can remove the cluster from the
window entirely** — which is also worth ~4.3 ms of kernel time and ~300
launches on its own, and which the model explicitly supports:

- `index_topk_freq = 4`: the reference implementation recomputes top-k only
  every 4th position; in between, selection is reused (this is what
  `GLM_IDX_AMORTIZE` already exploits for decode — promoted and coherent).
- `index_skip_topk_offset = 3`, `index_share_for_mtp_iteration = true`: the
  MTP iteration is *meant* to share the main model's selection.
- A D2 window spans 3 positions — strictly inside the staleness envelope the
  model was trained with.

## 4. The design — selection-free verify window ("SF window")

New env gate, e.g. `GLM_MTP_VERIFY_SHARED_TOPK=1`. Behavior unchanged when off.

**Eager semantics (Phase 1, no graphs):** in
`forward_cache_latent_b12x_extend`, when the call is a target-verify window
(seqlen ∈ {2,3}) and a cached selection exists for the layer
(`_glm_idx_cached_topk` from the preceding decode step / previous window):

1. Skip `_glm_dsa_topk` scoring entirely; still run the cheap
   `cache_only=True` indexer K-cache append (graph-safe already) so future
   recomputes see all keys.
2. Build the fixed-width `[s, 2048]` idx buffer from the cached `[1, 2048]`
   selection broadcast to all s rows, then **inject the window's own
   positions**: row i additionally needs slots `{p₀ … p₀+i}` (the window's new
   tokens, which the stale selection cannot contain). Overwrite the tail of
   row i's 2048 slots with those positions (drop the lowest-scored 1–3 of
   2048 — negligible) and set `topk_length` per row as today. All rows share
   one weight-read pattern; the b12x kernel signature is unchanged.
3. Full-indexer layers refresh `_glm_idx_cached_topk` on the accepted-token
   decode path exactly as today (amortize cadence unchanged); the window never
   produces selection, only consumes it.

**Windows that follow rejected drafts:** after a partial accept, the next
window's base position moved by 1–3; the cached selection is still within the
freq=4 envelope. `rewind_speculative` already clears/keeps the right state —
audit, don't redesign.

**Graph capture (Phase 3):** with selection gone, the captured window is:
dense projections → RoPE (positions device-tensor, already static) → b12x
prefill kernel over `(static idx buffer, static topk_length, cs device
scalar)` → grouped MoE → norms. Every op in that list is either already
captured correctly in the dense TV graph (promoted at 16k) or already captured
correctly in the sparse *decode* graph (`GLM_B12X_DECODE_GRAPH=1` graphs the
same b12x kernel against the same fixed-width static idx buffer). The pre-replay
eager step writes: idx buffer rows (a broadcast + 3 scatter writes per full-layer
group), cs scalar, positions, and input hidden — all through the existing
static-buffer protocol. New gate `GLM_MTP_TV_GRAPH_SF=1`; do **not** reuse the
UNSAFE_TOPK gate.

### Why this should finally be correct where three attempts failed

Every failed sparse capture had the selection pipeline inside the replay. The
dense TV graph — the one sparse variant that *works* — is precisely the one
with no selection inside. SF makes the sparse window structurally identical to
the dense window plus one extra kernel (b12x prefill) that is independently
proven under graph replay in the decode path. The remaining novel surface is
small and enumerable: static idx rows, per-row topk_length, cs scalar — all
with existing precedents.

## 5. Projections (D2, window_e2e = forward + 2×draft 2.2 + accept + hidden 1.4 + glue)

Bar = 25.49 tok/s. tok/s = T / window_e2e.

| stage | forward | accept | window_e2e | weak T=1.825 | median T=2.125 | strong T=2.469 |
|---|---:|---:|---:|---:|---:|---:|
| today (eager grouped MoE) | 72.0 | 8.6 | ~87.5 | 20.9 | 24.3 | 28.2 |
| P1: SF window, eager | ~67.5 | 8.6 | ~81 | 22.5 | 26.2 | 30.5 |
| P2: + host trim (accept→3) | ~67.5 | 3.0 | ~75 | 24.3 | **28.3** | **32.9** |
| P3: + SF graph | ~60.5 | 3.0 | ~68 | **26.8** | **31.3** | **36.3** |
| P4 stretch: + MoE dedup | ~57 | 3.0 | ~64.5 | **28.3** | **33.0** | **38.3** |

- P3 forward ≈ 65.0 (measured graphed floor) − 4.3 (selection kernels removed)
  ≈ 60.5 ms.
- **P3 beats the bar at every acceptance class ever measured**, including the
  weak tail — this is the property no previous plan had.
- D1 variant at P3: window ≈ 53+1.1+3+1.4 ≈ 58.5 ms → 30.3 tok/s at a1=0.773.
  D2 dominates at median/strong; D1 is the fallback if a2 collapses.

## 6. Phased plan with go/no-go gates

**Phase 0 — cheap measurements (½ day, throwaway instrumentation only)**
1. Acceptance-impact preview of selection staleness: run the existing decode
   path A/B `GLM_IDX_AMORTIZE=2` vs `4` at 32k (env-only). If amortize=4 decode
   is coherent with flat perplexity/speed, the SF staleness envelope is safe.
2. Optional: log router expert IDs for adjacent tokens over ~200 steps; compute
   S=3 expert-union overlap → sizes the P4 dedup lever (skip if <15% overlap).
- Gate: amortize=4 coherent at 32k. (If not, SF must restrict reuse to freq
  boundaries — design still works, envelope shrinks.)

**Phase 1 — SF window, eager (1–2 days)**
`GLM_MTP_VERIFY_SHARED_TOPK=1` per §4. Validate: 4k forced-sparse smoke
(coherence + acc within noise of non-SF same-process), then 32k window bench
(expect ~67–68 ms), then one 32k e2e A/B.
- Gate: coherent; a1/a2 within ±0.05 of non-SF same-run; window ≤ 69 ms.
- **This phase alone should reach ~parity with the bar** — early signal.

**Phase 2 — finish the L2 host trim (½–1 day, independent)**
Batched window sampling + GPU-side accept compare + single end-of-window sync
(`verify_sample_accept` 8.6 → ~3 ms). Already scoped in plan §L2; the fast-accept
path is the insertion point.
- Gate: accept ≤ 4 ms profiled, no acceptance change.

**Phase 3 — graph the SF window (2–3 days)**
`GLM_MTP_TV_GRAPH_SF=1`: capture per-device-segment SF windows with the
existing bucketed/cs-scalar protocol; pre-replay writes for idx rows +
topk_length + positions. Validate in strict order: 4k forced-sparse coherence
(48+ windows) → `GLM_DSA_GATHER_BOUNDS_CHECK=1` run → 32k window bench →
16k dense-TV no-regression.
- Gate: coherent everywhere, window ≤ 63 ms, 16k dense numbers unchanged.

**Phase 4 — robustness + stretch (optional, after a P3 win)**
1. Dynamic MTP guard: rolling-T estimate; if `T̂ × 39.2 < window_e2e`, drop to
   D1 or plain decode with hysteresis → MTP becomes never-worse-than-baseline.
2. Draft-confidence-gated d2 (submit the 2nd draft only above a top-1
   threshold) — protects the weak-a2 tail.
3. MoE expert-union dedup across the 3 rows if Phase 0.2 said ≥15% overlap.

**Phase 5 — promotion gate**
3× same-process 32k runs (`--n_meas 512`), median MTP ≥ 25.49 × 1.10, coherent,
a1/a2 reported; 40k spot-check; 16k dense TV + prefill-pipeline unregressed.
Only then rewrite the `44d5f61` AGENTS.md verdict.

## 7. Risks

| risk | mitigation |
|---|---|
| stale selection hurts acceptance more than freq=4 implies (verify tokens are *drafts*, distribution differs from decode) | Phase 1 measures exactly this before any graph work; abort criterion is explicit (±0.05) |
| the incoherence root cause is NOT in the selection cluster → SF graph fails too | Phase 3 failure would itself be the decisive bisection result (only ~5 captured-op classes remain); fall back to per-full-layer split capture (21 eager boundaries), projected window ~66–68 ms — still a P2-level win |
| acceptance nonstationarity masks the result | same-process A/B only; 3-run medians; report a1/a2 always |
| 16k dense TV / prefill-pipeline regression | SF and SF-graph are opt-in envs; dense path byte-identical when off; explicit no-regression gate |
| MTP prefill TTFT (584 vs 1479 tok/s in profile runs) makes e2e wins hollow in serving | those runs had `GLM_PREFILL_PIPELINE_GRAPH=0` + profile sync on; promotion runs must re-enable the promoted `GLM_MTP_PREFILL_PIPELINE=1` config and report TTFT |

## 8. Commands

- Fast validation loop: 4k forced-sparse smoke and 32k window/e2e commands are
  verbatim in `GLM/HANDOVER_mtp_phaseC_sparse_tv_graph_2026-07-09.md` §"Fast 4k
  forced-sparse smoke" / §"32k verifier-window gate" — add
  `GLM_MTP_VERIFY_SHARED_TOPK=1` (P1) or `GLM_MTP_TV_GRAPH_SF=1` (P3).
- This session's graphed-floor diagnostic:
  `/home/remichu/logs/glm-mtp-unsafegraph-window32k-20260709.log`
  (window bench `--depths 1,2`, unsafe gate — do not reuse for promotion).
- nsys mining used: gap/bucket SQL over
  `GLM/logs/nsys_mtp_moe_batch_32k_d2_20260709.sqlite`
  (`CUPTI_ACTIVITY_KIND_KERNEL` LAG-gaps, `CUPTI_ACTIVITY_KIND_RUNTIME`).

## 9. What NOT to do (carried forward + new)

- No direct sparse outer TV graph retries (three strikes; diagnostic gate only).
- No SGLang top-k swap, no top-k republish retry, no slot-flatten MoE.
- No D3 until D2 wins and the S=4 segfault is separately triaged.
- No re-running the 3-run median without a real window/host-cost change.
- Do not chase draft-head retraining in this effort.

---

## 10. Phase 1 outcome — eager SF window is correct but not a 32k speed win

**Status update (2026-07-09 +08):** Phase 1 was implemented behind
`GLM_MTP_VERIFY_SHARED_TOPK=1` in `exllamav3/modules/mla.py`. The eager
selection-free window is correctness-safe in the gates run so far, but the 32k
window did **not** beat the grouped-MoE baseline.

| gate | result |
|---|---:|
| 4k isolated D2 window | 65.045 ms mean, coherent, acc 0.818 |
| 32k isolated D2 window | 75.894 ms mean, coherent, acc 0.457 |
| grouped-MoE 32k reference to beat | 71.978 ms mean |

Conclusion: do **not** proceed to SF graphing or 32k e2e promotion from this
Phase-1 result. The next useful work is instrumentation/profiling to separate
shared-top-k hits from fallbacks and to price the `cache_only=True` indexer
append plus fixed-width idx rebuild at 32k. Full command/env details and logs
are recorded in `GLM/experiment_result.md` under the matching entry.

---

## 11. New-session handover

**Starting point:** commit `0defc53` (`Prototype GLM MTP shared-topk verifier`).
There are unrelated dirty/untracked GLM logs in the worktree, and
`GLM/experiment_result.md` has a pre-existing uncommitted top-of-file diagnostic
entry that was not part of the Phase-1 commit. Do not clean or revert those.

**What was implemented:** `exllamav3/modules/mla.py` has an opt-in helper,
`_glm_dsa_shared_topk_window`, behind `GLM_MTP_VERIFY_SHARED_TOPK=1`. For b12x
target-verify extend windows it:

- reuses a cached row-0 DSA selection when available and not too stale;
- appends the verifier window's indexer K rows with `cache_only=True`;
- broadcasts the cached selection to all verifier rows;
- injects the verifier window's own positions into the fixed-width b12x index
  buffer so the fresh rows are addressable.

**Validated result:** correctness is okay, speed is not.

| gate | result | conclusion |
|---|---:|---|
| 4k isolated D2 window | 65.045 ms, coherent, acc 0.818 | small 4k improvement versus grouped-MoE 67.428 ms |
| 32k isolated D2 window | 75.894 ms, coherent, acc 0.457 | misses grouped-MoE 32k baseline 71.978 ms |

**Do not do next:** do not proceed to `GLM_MTP_TV_GRAPH_SF=1`, do not run a
32k e2e promotion, and do not rerun the same 32k window benchmark without a new
measurement hook or code change.

**Recommended next task:** add low-noise instrumentation, then run one 32k
window gate.

1. Add counters summarized once per process/request:
   - shared-topk hits;
   - fallback scored-topk windows;
   - stale-cache misses;
   - missing-cache misses;
   - per full-indexer layer counts.
2. Add timing around the SF-specific work:
   - `_glm_indexer_forward(..., cache_only=True)` append;
   - fixed-width idx allocation/fill/injection;
   - b12x prefill kernel unchanged timing for comparison.
3. Run the same 32k verifier-window command as the Phase-1 gate, but without
   verbose per-layer trace. Use delayed bounded checks instead of live polling:
   `sleep 120; tail -n 160 /home/remichu/logs/<log>.log`.

**Decision rule after instrumentation:**

- Low hit rate: fix generic-MTP cache/bootstrap state first.
- High hit rate but expensive cache-only append or idx rebuild: optimize that
  cost or abandon eager SF.
- Window <= 69 ms and coherent: then revisit SF graphing.
- Window still >= 72 ms: stop this lever and move to host/sample trim or a
  different verifier graph boundary.

---

## 12. Instrumentation outcome — low hit rate, retention probe rejected

**Status update (2026-07-09 +08):** Added opt-in summary instrumentation behind
`GLM_MTP_VERIFY_SHARED_TOPK_STATS=1` in `exllamav3/modules/mla.py`. It reports
process-exit counters for shared-top-k hits, scored fallbacks, stale/missing
misses, per full-indexer layer counts, and deferred CUDA-event timings for the
SF `cache_only=True` append, SF idx rebuild, generic forward idx rebuild, and
b12x prefill kernel. Default behavior is unchanged when the stats env is off.

One 32k D2 stats gate, matching the Phase-1 command, completed coherently:

| metric | result |
|---|---:|
| D2 window mean | 71.530 ms |
| acc / quality | 0.585, coherent, unique=32 |
| full-indexer hit rate | 152 / 399 = 38.1% |
| miss mix | missing 228, stale 19 |
| SF cache append | 13.396 ms total / 152 hits = 0.088 ms avg |
| SF idx rebuild | 4.952 ms total / 152 hits = 0.033 ms avg |
| generic forward idx build | 28.240 ms total / 1428 calls = 0.020 ms avg |
| b12x prefill kernel | 457.414 ms total / 1428 calls = 0.320 ms avg |

Conclusion: the SF-specific append/rebuild work is cheap; the blocker is hit
rate and fallback scoring, not the SF bookkeeping.

I also tried retaining `_glm_idx_cached_topk` across speculative rewind when
the cached row stayed within the rewound indexer K-cache. That was rejected:
D2 regressed to 76.182 ms, generation became loopy, and stale misses rose
(hits 209 / 361, stale 133). Do not repeat that direct retention approach.

**Next useful action:** cache/bootstrap work must preserve the semantic row used
for the next verifier window without reusing stale selections after rejection.
The cheap-timing result means the lever is still worth considering only if a
correct high-hit-rate bootstrap can be found. If not, stop SF and move to
host/sample trim or a different verifier graph boundary.

---

## 13. Window trace outcome — stop the SF lever

**Status update (2026-07-09 +08):** Added generator-level window tracing behind
`GLM_MTP_VERIFY_SHARED_TOPK_WINDOW_TRACE=1`. The trace prints one line each for
pre-forward, post-forward, and post-accept state, including `cs`, accepted and
rejected draft counts, rejection reason, and cached top-k state across full
indexer layers.

Corrected 32k D2 trace result:

- Full accepts preserve the cached selection and allow the next window to use
  SF.
- Any draft rejection calls `rewind_speculative()` and clears all full-indexer
  cached top-k state (`valid=0/21`), which directly explains the missing-cache
  misses and low hit rate.
- The observed hit pattern was therefore mostly "hit only after a fully
  accepted prior window", not a robust per-window reuse path.

I also tested a narrower, uncommitted retention patch that kept only very fresh
cached rows after rewind (`new_kcache_len - cached_pos in {1,2}`). It did not
move the needle: D2 mean was 74.094 ms, hit rate only 76/152, and only two
rewind rows were retained in the short trace. The patch was removed.

**Decision:** stop the SF/cache-bootstrap lever. It is technically explainable,
but it does not produce enough reliable hits after normal D2 rejection behavior.
The next useful work is host/sample trim or a different verifier graph boundary,
not more shared-top-k cache retention variants.
