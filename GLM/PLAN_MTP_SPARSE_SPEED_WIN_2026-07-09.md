# PLAN — Make sparse MTP D2 beat non-MTP sparse decode at 32k

**Date:** 2026-07-09 +08 (afternoon session)
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch `glm5.2-mtp-allocator-fix`
**Model:** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`, 5-GPU F7 tensor-p placement (`GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`), `CUDA_VISIBLE_DEVICES=0,6,7,2,1`
**Status:** Phase A COMPLETE; Phase B partial COMPLETE in `2d04f7a` (guarded
`GLM_MTP_FAST_ACCEPT=1`, naive slot-flatten L3 rejected). **Phase C direct
outer sparse TV graph attempted and rejected for correctness**: forced-sparse 4k
isolated window hit `58.5 ms`, but graph-on e2e produced repetitive/degraded
text while graph-off control was coherent. Sparse TV graph selection is blocked
unless diagnostic `GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK=1` is also set. A later
custom graph-capturable DSA top-k kernel (`GLM_IDX_TOPK_KERNEL=1`) passed random
set-parity and CUDA graph replay tests, and graph-off e2e remained coherent, but
it **did not fix** the sparse outer TV graph: graph-on was fast (`33.46 tok/s`
MTP at forced 4k) and still repetitive (`750` / `@-@`). Therefore the blocker is
not just `torch.topk`; the direct sparse outer graph has another replay-state
hazard. See `GLM/HANDOVER_mtp_phaseC_sparse_tv_graph_2026-07-09.md` and the
latest `GLM/experiment_result.md` entry. **Split-topk checkpoint:** the existing
`GLM_IDX_PREFILL_SCORE_KERNEL=1` path keeps top-k eager and is coherent, but is
too slow (`80.6 ms` forced-sparse 4k D2 window; MTP `24.51` vs baseline `24.83`
tok/s). **Recommended next session:** pursue guarded small-S target-verify MoE
batching first (`GLM_MTP_VERIFY_MOE_BATCH=1` or similar), because nsys showed
about `22 ms/window` in removable per-token MoE GEMV/reduce work and this avoids
the sparse outer graph replay-state hazard. Keep `GLM_MTP_FAST_ACCEPT=1`; do not
spend the next session swapping in SGLang top-k unless profiling later shows the
local selector is the bottleneck. Graph work should be secondary: either a real
two-phase verifier split with an eager boundary before captured attention/MLP,
or a focused state-diff probe of outer graph replay vs eager. The original
profiling analysis (sections 1-9) is still useful, but Phase B/C expectations
should be read with the later handover updates.

## 0. What this plan challenges

Commit `44d5f61` recorded the final 32k gate: sparse baseline **24.36 tok/s** vs MTP D2
generic verify **20.66 tok/s** (−15.2%, acc 0.532) and concluded "not promoted, treat MTP
speed work as concluded unless there is a materially new lever."

This session found the material new levers. The verify window is **host-dispatch-bound at
8,726 kernel launches per window**, ~22 ms of its kernel time is a redundant per-token MoE
GEMV loop, and ~15–19 ms per window is generator host overhead outside the forward
entirely. None of these is inherent. The projection table in §5 shows a realistic path to
**+15–30% over baseline at the pessimistic acc=0.53**, more at typical acceptance.

## 1. New measurements (this session, 32k sparse, all logs 2026-07-09)

| quantity | value | source log |
|---|---|---|
| baseline graphed sparse decode | 40.35 ms/tok e2e (24.79 tok/s); raw forward median ~38 ms | `glm_mtp_component_costs_32k_20260709.log` |
| eager sparse verify forward, S=2 (D1) | **76.08 ms** (74.9–77.8) | `glm_mtp_verify_window_32k_depths_20260709.log` |
| eager sparse verify forward, S=3 (D2) | **78.96 ms** (75.6–81.5) | same |
| eager sparse verify forward, S=4 (D3) | **SEGFAULT** (see §7 bug list) | same |
| marginal cost per verify token | **~+2.9 ms/token** (window is seqlen-flat) | S=2 vs S=3 above |
| draft head forward | ~1.0–1.2 ms/step steady state (mean inflated by first-call outliers) | `glm_mtp_component_costs_32k_20260709.log` |
| draft argmax | 0.05 ms | same |
| generic D2 e2e window (implied) | ~98 ms (`tokens/window ÷ decode tok/s`) | same |
| → generator host overhead per window | **~15–19 ms** (98 − 79 verify − 2.2 draft) | by subtraction |
| kernel launches per verify window | **8,726** | `nsys_mtp_sparse_verify_32k_20260709.nsys-rep` |
| GPU kernel time per verify window (sum over the 5 sequential pipeline stages) | **66.6 ms** | same |
| per-device utilization inside window (under profiler) | 39–61% idle within each stage's span | same (sqlite) |
| acc_rate variance at 32k D2 natural text | 0.476 / 0.532 / 0.630 / 0.700 / 0.720 across runs | this session + gate log |
| acc first-draft-position (D1 run) | **0.846** (11/13, short sample) | depths log |

Same-session A/B sanity: in `glm_mtp_component_costs_32k_20260709.log` the generic D2 run
hit acc 0.720 and **24.25 tok/s — already parity with the 24.79 baseline** with the eager
window. The gate-run loss is the low-acceptance + eager-window combination.

### Kernel-time composition of one S=3 verify window (66.6 ms total, from nsys)

| component | ms | launches | note |
|---|---:|---:|---|
| MoE expert GEMVs (`exl3_gemv_mgemm_*` + had/reduce) | ~22 | ~675+900 tiny | per-token loop: S=3 dispatches 3× single-token GEMV sets per layer (`f_threshold=4`) |
| b12x sparse attention (`run_unified_prefill`) | 14.5 | 68 | 212 µs/layer, seqlen-flat, reads 2048×576 FP8/layer |
| dense projections (`exl3_gemm`, q/kv/o/indexer, S=3 rows) | ~13 | ~450 | already batched over S |
| DSA indexer score GEMMs + topk + sort | ~8 | ~350 | eager here; decode has this graphed (`GLM_IDX_SCORE_GRAPH`) |
| copies / casts / clamps / norms / rope / idx-build debris | ~9 | ~6,000+ | 1–5 µs kernels; the launch-count bulk |

### The two-constraint picture

- **Host:** 8,726 launches ÷ 79 ms ≈ 9 µs/launch — the CPU is pacing the window at its
  dispatch throughput. This is why the window is seqlen-flat (S=2→S=3 adds ~7 ms of GEMV
  kernel time but only +2.9 ms wall: the extra kernels partially hide in existing gaps).
- **GPU:** even if launches were free, 66.6 ms of kernel time is the current floor — and
  ~22 ms of it (MoE per-token loop) plus a few ms of debris is removable work, not
  fundamental work.

Both constraints must fall. Graphing alone → ~67 ms floor. Kernel cuts alone → still
host-paced at ~8,700 launches. Together → ~52–58 ms window is realistic.

## 2. Break-even arithmetic

`tokens/window T = 1 + E[accepted]`, win condition: `window_total_ms < T × 40.35`.

| acc_rate (aggregate) | E[acc] (D2) | T | break-even window budget |
|---:|---:|---:|---:|
| 0.35 (40k worst seen) | ~0.53 | 1.53 | 61.7 ms |
| 0.53 (gate run) | 0.57 | 1.57 | 63.3 ms |
| 0.63 | 0.86 | 1.86 | 75.1 ms |
| 0.70 | 1.40 | 2.40 | 96.8 ms |

Current window_total ≈ 79 (verify) + 2.2 (draft×2) + ~17 (host) ≈ **98 ms**. That only wins
above acc ≈ 0.70 — exactly what the run-to-run flip between "parity" and "−15%" shows.
Target window_total ≈ **60 ms** wins at every acceptance ever measured at 32k except the
0.353 outlier, and ties even there.

## 3. Levers, ranked by (expected ms saved) ÷ risk

### L1 — Graph the sparse verify window (expected −15 to −25 ms wall; medium risk)

The dense-only TV-graph gate (`model_ls.py:340-373`) blocks sparse capture based on
**stale evidence**: the gather-OOB that condemned the sparse capture reproduced in EAGER
mode too, and its root cause was the indexer k-cache scoring past the latent valid length —
**fixed in `b4ac224`** (select_limit clamp). The "sparse graph is unsafe" verdict predates
the fix and was never re-tested. The remaining known-real capture hazards are enumerable:

1. `forward_cache_latent_b12x_extend` per-call `torch.zeros` idx buffer + `arange` —
   actually graph-legal (captured ops recompute on replay; shapes static: s=3, width=2048,
   k_sel=2048 at L≥32k), but wasteful; move to preallocated static buffers anyway.
2. `topk_length` depends on `cs` — already solved: the function reads the fixed-address
   `_prefill_graph_cs` device scalar when `_prefill_graph_active` (mla.py:1399-1404).
3. Tail-layer (SM89/SM86) `_latent_read_paged` captures a live `block_table` pointer —
   use the static block-table plumbing that commit `22e3175` already added for dense TV.
4. Scoring length T grows with L across windows — reuse the existing bucketed-capture
   protocol (`bucket_W` in `_forward_ls_tv_graph_core`, pow2 buckets + cs-scalar masking,
   same as `GLM_IDX_SCORE_GRAPH` decode buckets).

Plan: add `GLM_MTP_TV_GRAPH_SPARSE=1` (default 0) that lifts the dense-only gate; fix
(1)/(3) as static buffers; validate with the fast repro (§6) + `GLM_DSA_GATHER_BOUNDS_CHECK=1`.
Expected: launches → a handful of graph replays; wall → max(kernel floor, ~) ≈ kernel
floor + few ms. Combined with L3 the floor itself drops.

Caution from history: the 16k **dense** TV graph was speed-neutral (61.3 vs 60.8 ms) — the
dense window has far fewer launches and was already host-lean after the qsub fix. The
sparse window at 8,726 launches is a categorically different case; the nsys launch count is
the evidence that graphing pays here even though it didn't for dense.

### L2 — Cut generator host overhead ~17 → ~5 ms (expected −10 to −14 ms; low risk)

`iterate_gen`'s verify sampling (`generator.py:1146-1240`) is job-by-job, position-by-position
with `.item()` device syncs per draft position, plus `capture_mtp_target_hidden`, draft
cache update, rewinds. Fixes: compare sampled-vs-draft tokens on-GPU and sync once per
window; batch the 3 positions' sampling; skip filter/logit-mask paths when unused; make
rewinds sync-free. Profile first with the existing `prof_start/prof_end` harness extended to
the generic path (it currently only instruments draft-only-verify).

### L3 — Batch the S=3 MoE per-token GEMV loop (expected −10 to −14 ms kernel floor; low-medium risk)

`block_sparse_mlp.py:1077`: bsz < `f_threshold`(=4) → per-token mgemm loop, so the S=3
window pays 3× single-token expert-GEMV kernel sets (~22 ms vs ~7 ms for one). The mgemm
kernels are weight-bandwidth-bound at these batch sizes: 3 rows through one dispatch
should cost ≈ 1 row. Options, in order:

1. ~~Zero-code A/B: `EXL_BSM_F_THRESHOLD=3` (fused Arm 1 at S=3)~~ — **RAN THIS SESSION,
   REJECTED: 132.6 ms window vs 79.0 ms** (fused arm's reconstruct/dequant cost swamps the
   loop savings at bsz=3; coherent, acc 0.700, so it's slow but not broken). Do not retry.
2. **The route: batch the rows inside the mgemm loop** — pass all S rows to one
   `exl3_mgemm` call per expert-set instead of looping per token; the weight read
   (the dominant cost at bsz≤4) is then paid once instead of S times.
3. Graph-compatibility bonus: a single batched MoE dispatch is far easier to capture (L1).

### L4 — Stabilize/raise acceptance (turns a marginal win into a big one; measurement first)

32k aggregate acc swings 0.48–0.72 across same-config runs; first-position acc measured
0.846 vs aggregate ~0.53–0.70 → the second draft position is the weak one and is also the
volatile one. Actions:

1. **Long-run per-position acceptance study** (≥300 windows at 32k natural text, report
   a1, a2 separately) — extend `bench_step3_decode_vs_ctx.py` or the window bench to count
   per-position. Zero model changes; decides everything below.
2. If a2 is durably weak (<0.4): default to **D1**. D1 economics with the improved window:
   S=2 verify ≈ same fixed cost, only 1 draft step, and T = 1 + a1 ≈ 1.85 at a1=0.846.
   D1 needs window_total < 74.5 ms to win — it may win with L2+L3 alone, without graphing.
3. Optional: dynamic depth — draft 2, submit the 2nd only when the draft head's top-1
   probability clears a threshold (cheap, host-side, no model change).
4. Do NOT chase draft-head quality (retraining/distill) in this plan; out of scope.

### L5 — Not worth it / blocked (recorded so nobody re-litigates)

- **D3+:** S=4 segfaults today (§7); even fixed, a2 volatility makes it unattractive until
  L4 data says otherwise.
- **b12x attention kernel (14.5 ms):** seqlen-flat, bandwidth-bound, one launch/layer —
  fine as is.
- **Dense projections (~13 ms):** already batched over S; quant GEMM is near
  weight-bandwidth floor at 3 rows.
- **Re-running the old TV-special scalar/BMM verifier:** superseded; do not benchmark
  against it.

## 4. Phased execution plan (each phase has a go/no-go gate)

### Phase A — instrument + cheap A/Bs (½ day, zero/near-zero code)
1. ~~`EXL_BSM_F_THRESHOLD=3` window A/B at 32k~~ — done this session, rejected (§8).
2. Extend the `prof_*` region harness to the generic-verify path in `iterate_gen`;
   get exact host-overhead split (sampling / hidden-capture / rewind / scheduler).
3. Long-run per-position acceptance study (L4.1): one 32k run, `--n_meas 300`,
   log a1/a2 per window to the bench summary.
- **Gate:** know host-overhead composition to ±2 ms and a1/a2 to ±0.05.

### Phase B — host + MoE-batching (1–2 days, low risk, no graphs touched)
1. L2 host trim (GPU-side accept compare, single sync, batched sampling).
2. L3 MoE batching (threshold A/B verdict decides route 1 vs 2).
3. Re-run the same-process 32k A/B (`bench_step3_decode_vs_ctx.py --mtp`).
- **Gate:** window_total ≤ ~75 ms and e2e MTP ≥ baseline at acc ≥ 0.6 runs.
  If acceptance study says a1≈0.85/a2 weak, also A/B `--num_draft_tokens 1` here —
  D1 may already win at this gate and de-risk the whole plan.

### Phase C — graph-safe sparse verify (2–4 days, the big lever, medium risk)
1. Static idx/topk_length buffers + static tail block_table in
   `forward_cache_latent_b12x_extend` / `_latent_read_paged` (no behavior change eager).
2. `GLM_MTP_TV_GRAPH_SPARSE=1` gate lift; capture with bucketed scoring length.
3. Validate: fast repro (§6) 48+ windows eager-parity + coherence, then
   `GLM_DSA_GATHER_BOUNDS_CHECK=1` run, then real 32k, then 16k dense no-regression.
- **Gate:** verify forward ≤ 55 ms at 32k, coherent 48-window runs at 4k-fast-repro AND
  32k, no `vectorized_gather_kernel` asserts, 16k dense TV numbers unchanged.

### Phase D — decision gate & promote (½ day)
1. Final same-process 32k A/B, `--n_warm 4 --n_meas 48`, 3 seeds/offsets; also 40k.
2. Promote via AGENTS.md + `experiment_result.md` update; supersede the `44d5f61` verdict.
- **Promotion bar:** MTP D2 (or D1 if L4 says so) beats same-run sparse baseline by ≥ +10%
  median over 3 runs at 32k, coherent, acc reported per position; no 16k regression.

## 5. Projection matrix (window_total incl. draft + host vs acceptance)

tok/s = `T / window_total`; baseline 24.79 tok/s (40.35 ms). Bold = beats baseline.

| window_total | acc 0.53 (T=1.57) | acc 0.63 (T=1.86) | acc 0.70 (T=2.40) |
|---:|---:|---:|---:|
| 98 ms (today) | 16.0 | 19.0 | 24.5 |
| 85 ms (Phase B: host −13) | 18.5 | 21.9 | **28.2** |
| 72 ms (Phase B full: +MoE batch) | 21.8 | **25.8** | **33.3** |
| 60 ms (Phase C graphed) | **26.2** | **31.0** | **40.0** |
| 55 ms (stretch) | **28.5** | **33.8** | **43.6** |

(T here uses the empirical E[acc] mapping from §2; the 0.70 column matches the observed
parity run: 98 ms ↔ 24.5 predicted vs 24.25 measured ✓, which validates the model.)

D1 variant at a1=0.846: T=1.85; wins at ≤74 ms (Phase B), 30.8 tok/s at 60 ms.

## 6. Fast repro & validation commands

- **Fast sparse-verify repro (seconds, not 22 s prefill):** production sparse env +
  `GLM_DSA_GATHER_MIN_CTX=2048 --lengths 4096 --n_warm 4 --n_meas 48` (see
  `HANDOVER_mtp_sparse_verify_eager_2026-07-09.md` for the full command). Use for all
  Phase C capture debugging; only the final gates run real 32k.
- **Window isolation:** `GLM/bench_mtp_verify_window.py --backend extend --length 32768
  --depths 2` (+ `--profile_window_start N --profile_window_count K` for nsys brackets).
- **Component split:** `GLM/bench_mtp_component_costs.py --length 32768 --run_generic`.
- **nsys pattern:** `nsys profile -t cuda,nvtx -s none --cpuctxsw=none -c cudaProfilerApi
  --capture-range-end=stop --cuda-graph-trace=node -o <out> <python …>`; then
  `sqlite3 <out>.sqlite` on `CUPTI_ACTIVITY_KIND_KERNEL` for busy/span/launch counts.
- **E2E gate:** `GLM/bench_step3_decode_vs_ctx.py … --tensor_p --sparse_only --mtp
  --num_draft_tokens 2 --natural_text` (the exact `44d5f61` command).
- Debug belts: `GLM_DSA_GATHER_BOUNDS_CHECK=1`, `GLM_B12X_EXTEND_TRACE=1`,
  `CUDA_LAUNCH_BLOCKING=1` for eager frame localization.

## 7. Bugs found this session (file/fix regardless of this plan)

1. **D3 (S=4) verify segfaults** at 32k sparse (`glm_mtp_verify_window_32k_depths_20260709.log`,
   exit 139 right after `=== backend=extend depth=3 ===`). The fused-MoE-arm theory is
   weakened: `EXL_BSM_F_THRESHOLD=3` ran the fused arm at S=3 coherently (§8). Next
   suspects: b12x `run_unified_prefill` at s=4, or the 3-step draft chain / cache sizing.
   Triage with the 4k fast repro + `CUDA_LAUNCH_BLOCKING=1` when D3 becomes relevant.
2. Known teardown-time segfault artifact on unclean exit (pre-existing; don't confuse with 1).

## 8. This session's A/B results appendix

- `EXL_BSM_F_THRESHOLD=3` S=3 window A/B at 32k
  (`GLM/logs/glm_mtp_verify_window_32k_fthresh3_20260709.log`): **132.63 ms**
  (112.0–159.5) vs 78.96 ms eager mgemm-loop baseline → fused Arm 1 REJECTED at bsz=3.
  Coherent (unique=30, max_run=1), acc 0.700 — slow, not broken.

## 9. Risks / guardrails

- **Graph replay state drift** burned two prior sessions (stale `cs`, draft segment-graph
  OOB). Phase C must reuse the fixed-address device-scalar protocol exclusively; every new
  captured input gets a static buffer + explicit pre-replay write; validate with the
  many-window fast repro before any 32k run.
- **Acceptance nonstationarity**: never gate promotion on a single run; 3 runs, median,
  report a1/a2. MoE prefill nondeterminism makes single-run decode tok/s ±0.5 noisy.
- **Do not regress**: 16k dense TV (+10.6% e2e) and `GLM_MTP_PREFILL_PIPELINE=1` are
  promoted; every Phase C change must keep the dense path byte-identical when the sparse
  flag is off.
- The `44d5f61` AGENTS.md "concluded" note should only be rewritten at Phase D promotion,
  not before.

---

## 10. Phase A results (2026-07-09, committed `6c48f60`)

Instrumentation added to `generator.iterate_gen`: `GLM_MTP_VERIFY_PROFILE=1`
synchronized-region profile (6 regions) + per-draft-position acceptance
counters surfaced as `acc_pos: a1=.. a2=.. (windows=N)` in the bench. Validated
on a 4k fast repro smoke (exit 0) then run at the 32k production target.

### 32k gate run — generic verify D2, profile on, natural text

`CUDA_VISIBLE_DEVICES=0,6,7,2,1`, F7 tensor-p placement, reserve `8,8,4,1.5,2`,
`--lengths 32768 --n_warm 4 --n_meas 512`. Log `glm-phaseA-32k-20260709.log`.

**Acceptance (item-3 gate, MET):** `a1=0.876  a2=0.677  (windows=201)`; aggregate
acc 0.778; coherent (unique=78, max_run=1). a2 is the weaker position (as
hypothesized) but not broken; D2 still emits T=2.469 tok/window.

**Host-overhead composition (item-2 gate, MET):**

| region | mean ms |
|---|---:|
| verify_forward (GPU sparse forward) | 78.1 |
| verify_sample_accept (`.item()` sync loop = L2 target) | 9.0 |
| verify_draft_hidden_update | 1.4 |
| verify_batch_build / post_forward / completion_cleanup | ~0.1 |
| **total host (ex-forward)** | **~10.5** |

**Speed:** MTP D2 decode **27.64 tok/s** vs sparse baseline 25.19 tok/s =
**+9.7%** (profiled). Baseline prefill 1478.9 tok/s; MTP prefill 584 tok/s
(profiled-slow + draft head + first-window JIT; decode row is the comparison).

### Refinements to the plan (authoritative)

1. **Host overhead is ~10.5 ms, not the \u00a71 estimate of ~15-19 ms.** The
   subtraction attributed ~17 ms to host; the gap was draft-step cost (~2 ms
   steady-state), not pure host. **\u00a7L2 ceiling is now -5 to -7 ms**
   (9.0 ms sample_accept -> ~2-4 ms), not -10 to -14 ms. Still worth doing but
   smaller than originally projected.
2. **The forward (78.1 ms) is 86% of the window and matches the eager-isolated
   window (76.08 D1 / 78.96 D2), so the harness is not inflating the window.**
   This makes **\u00a7L3 (batch the ~22 ms per-token MoE GEMV loop) the bigger
   lever** than host trim now. L3 should move up in priority.
3. **D1 is a live Phase B A/B** given a1=0.876: D1 T=1.876 with a cheaper
   single-draft verify (S=2) vs D2 T=2.469. Run same-process 32k
   `--num_draft_tokens 1` (plan \u00a74 Phase B gate).
4. **Speed signal is positive but noisy.** +9.7% here vs -15.2% in the original
   gate run on the same path; the acc swing (0.778 vs 0.532) dominates. Honor
   \u00a79: 3 runs, median, report a1/a2.

### Phase A next actions (now unblocked)

- [ ] \u00a7L2 host trim: GPU-side accept-compare + single end-of-window sync +
      batched sampling (target 9.0 -> ~3 ms).
- [ ] **Next-session priority:** \u00a7L3 MoE per-token-loop batching in the sparse
      verify forward (target the ~22 ms removable kernel time; bigger lever than
      L2; guard behind `GLM_MTP_VERIFY_MOE_BATCH=1` or similar).
- [ ] same-process 32k `--num_draft_tokens 1` A/B for D1.
- [ ] Phase C graph work is diagnostic/secondary until the sparse replay-state
      drift is isolated or an eager boundary is introduced.

---

## 11. Phase B L3 continuation result (2026-07-09, grouped small-S MoE prototype)

Implemented the recommended guarded MoE-batching route as an opt-in prototype:
`GLM_MTP_VERIFY_MOE_BATCH=1`. The implementation is not the rejected
slot-flatten/Torch-reduce shape. It adds a grouped `exl3_gemv_mgemm_gr` variant
that launches gate/up/down over all `S * top_k` verifier slots and reduces down
slots per token in CUDA. Default behavior is unchanged when the env flag is not
set.

Validation summary:

- Build/syntax passed: `py_compile`, `setup.py build_ext --inplace`, import
  symbol check.
- 4k forced-sparse e2e smoke: coherent; baseline `783.3` prefill / `23.43`
  decode, MTP D2 `1024.4` prefill / `39.46` decode, acc `1.000`.
- 4k isolated D2 window: `67.428 ms` mean, coherent. This beats the coherent
  split-topk/eager checkpoint (`80.6 ms`) but remains slower than the unsafe
  direct sparse graph (`58.5 ms`).
- 32k isolated D2 window short: `71.978 ms` mean, coherent, acc `0.875`; prior
  eager D2 baseline was `~78.96 ms`, so the grouped MoE path removes about
  `7 ms/window`, not the hoped-for `10-14+ ms`.
- 32k same-process e2e (`n_warm=4 n_meas=48`): baseline `1494.6` prefill /
  `19.86` decode; MTP D2 `1511.8` prefill / `23.40` decode, acc `0.643`,
  a1 `0.773`, a2 `0.455`, non-repetitive generation with punctuation artifacts.

Interpretation:

- The grouped MoE path is a real but modest speed lever. Keep it experimental;
  do not promote MTP speed based on this single e2e win.
- Follow-up 3-run promotion median (same env, 32k, D2) completed after this
  section: baseline median `1463.8` prefill / `22.49` decode; MTP grouped-MoE
  median `1510.4` prefill / `24.29` decode, acc `0.643`, a1 `0.773`, a2 `0.455`.
  This is a same-env win (`+8.0%` by median decode) and is the new experimental
  MTP candidate baseline, but it is **not** a production promotion because it
  still does not beat the documented healthy 32k non-MTP sparse baseline
  (`25.49` decode tok/s, graph-off).
- Phase B should continue with either a profile of this grouped path (why only
  ~7 ms was removed from the window) or the smaller L2 host/sample trim. Phase C
  graph work remains secondary until it has a real eager boundary or a concrete
  replay-state fix. Do not rerun the same 3-run median without a new lever.
