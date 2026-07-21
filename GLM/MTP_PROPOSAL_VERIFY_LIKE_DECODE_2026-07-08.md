# MTP Proposal — "Verify Like Decode": route the D2 verify window through the normal extend path, then graph it

**Date:** 2026-07-08 +08 (evening session)
**Branch:** `glm5.2-mtp-allocator-fix`
**Status:** Phase 0 IMPLEMENTED and committed; 16k window gate **PASSED at 60.8 ms** (≤65 ms), and Phase 0 eager end-to-end was a decode win. Phase 1 graphing is **correctness-fixed but not promotable** as of §0.6: normal reusable TV graph replay now matches eager at 2k, and 16k D2 e2e no longer OOBs after disabling the MTP draft-head decode segment graph, but the same-run decode gain is only **+1.1%** (`28.09` vs `27.77 tok/s`) and TTFT remains ~2x worse.
**Supersedes:** `GLM/MTP_PROPOSAL.md` (BMM-attention step) and the stop-decision in
`GLM/MTP_CONCLUSION_2026-07-08.md`. Both were written under the assumption that a
seqlen=3 target forward inherently costs ~290 ms. New probe data shows it costs
**64-75 ms today** through code paths that already exist. That changes the economics
from "hopeless" to "likely +20-50% decode".
**Related:** `GLM/HANDOVER_mtp_sglang_graphed_verify_2026-07-08.md`,
`GLM/PLAN_sglang_style_mtp_target_verify_2026-07-07.md`,
`GLM/experiment_result.md` entry "MTP probe: a plain seqlen=3 extend forward costs 64-75 ms".

---

## 0. TL;DR for the implementing agent

The current generic target-verify path costs ~290 ms per D2 window at 16k because it
runs a special TV attention/indexer stack (scalar fused kernel + forced per-window DSA
gather scoring) that is ~4x slower than what the engine can already do. A **plain
seqlen=3 forward through the normal extend machinery costs 63.7 ms (dense fallback) /
~75 ms (sparse b12x extend), measured, coherent, today, with zero new kernels**
(`GLM/bench_verify_as_extend_probe.py`).

Plan:

1. **Phase 0 (1 gate change + plumbing):** let the generic verify window
   (`GLM_MTP_GENERIC_VERIFY=1`) take the *normal extend* attention path instead of the
   TV-special path, behind a new flag `GLM_MTP_TV_EXTEND=1`. Below
   `GLM_DSA_GATHER_MIN_CTX` use the **dense causal fallback** (mirror of production
   dense decode: cache_only indexer, no DSA scoring); at/above it use the **b12x sparse
   extend**. Expected: D2 window ~64 ms → end-to-end roughly break-even to **+23%**
   depending on acceptance, vs the current **-62%**.
2. **Phase 1 (graph it):** capture the window with the existing TV-graph machinery
   (`_forward_ls_tv_graphed`, keyed `(device, seqlen)`), reusing the decode segment
   graph's length-bucketing for the dense read. Expected window ~50-55 ms →
   **+15-50% end-to-end** over the 24.3 tok/s baseline depending on acceptance.
3. **Phase 2 (acceptance + TTFT):** measure/raise acceptance (biggest remaining lever:
   at fixed 60 ms window, acc 0.5→0.7 moves end-to-end from ~+15% to ~+45%), and fix
   the MTP prefill/TTFT regression (prefill halves from 1339 to 618 tok/s because the
   draft-head prompt prefill is serialized after target prefill).

Hard gates (16k natural text, D2): whole verify window ≤ 65 ms (Phase 0) / ≤ 55 ms
(Phase 1); end-to-end `bench_step3_decode_vs_ctx.py --mtp` decode **> 24.3 tok/s with
coherent generation**, both prefill and decode reported. No promotion otherwise.

Keep **D ≤ 2 (window S ≤ 3)**: at S=4 the MoE flips to the fused batched path
(`f_threshold = 4`) and `tb_mlp` explodes 19 → 53 ms (measured).

---

## 0.1 ADDENDUM (2026-07-08 late session) — Phase 0 debugged: gate now PASSES at 60.8 ms

The first Phase 0 validation (logged in `GLM/MTP_TV_EXTEND_PHASE0_FINDINGS_2026-07-08.md`)
reported ~80.4 ms/window at 16k and an "unexplained 15-17 ms overhead" vs the 63.7 ms
probe. That analysis was wrong on both counts, for two independent reasons found and
fixed this session:

### Defect 1 — the bench never enabled the backend it claimed to measure (harness bug)

`GLM/bench_mtp_verify_window.py` defined `configure_backend()` (which sets
`GLM_MTP_TV_EXTEND` / `GLM_TARGET_VERIFY_FUSED` / `GLM_MTP_TV_BMM_ATTN` from
`--backend`) but **never called it**. All "2k scalar", "2k extend" and "16k extend"
runs in the findings doc ran with every TV flag unset — i.e. the legacy
**TV-forced-gather fallback** path (`prefill_gather=True`, full per-window DSA
scoring + per-row gather attention). That is why "scalar" (81.9 ms) and "extend"
(78.1 ms) measured the same at 2k, and why 16k "extend" showed 80.4 ms.
**Fix:** `configure_backend(args.backend)` is now called before model load, and the
bench prints the resolved TV flags in its header so a log can never again hide which
path actually ran.

### Defect 2 — the real TV-extend window was 132 ms because of `qsub = 1` per-row attention

With the flag actually on, the 16k D2 window measured **132.4 ms** — slower than the
fallback. Region profiling showed a uniform ~2-3x per-layer inflation across ALL
regions (`tv_idx` 38.5 ms despite cache_only, `tb_mlp` 50.5 vs 19.4 ms, `tv_attn`
43.4 ms), i.e. not one hot region but a serialization signature. Root cause:
`mla.py` forced `qsub = 1 if target_verify` in the dense causal attention loop (a
leftover from the 2026-07-06 draft-only-verify probe, commit `8657ecb`). The S=3
window therefore ran **three sequential single-query passes** over the full 16k-row
latent per layer — 3x the score/PV latent traffic and 3x the kernel launches across
78 layers, starving the CPU dispatch pipeline (which is what inflated the unrelated
`tv_idx`/`tb_mlp` regions: launch gaps, not real work).
**Fix:** tv_extend windows now use the normal extend tiling
(`qsub = 1 if (target_verify and not tv_extend) else GLM_MLA_LATENT_QSUB`). The
batched causal loop is algebraically identical (softmax is per query row; the causal
mask is per-row via `iq = arange + cs + qs`).

### Corrected measurements (16k, D2/S=3, natural text, F7 5-GPU tensor-p)

| run | window ms | notes |
|---|---:|---|
| decode seqlen=1 baseline | 34.2-35.9 | production graphs |
| plain extend probe, dense fallback (no TV params) | 63.7 | prior session, `glm_extend_dense_16k_*.log` |
| findings-doc "extend" (actually fallback, defect 1) | 80.4 | `glm_mtp_tv_extend_16k_20260708.log` — INVALID label |
| true TV-extend, qsub=1 (defect 2) | 132.4 | `glm_mtp_tv_extend_fixed_16k_20260708.log` |
| probe dense + real TV params + qsub fix (tight loop) | **60.6** | `glm_extend_dense_tvparams_16k_20260708.log`, new `--tv_params` |
| **real generator TV-extend window, both fixes** | **60.8** | `glm_mtp_tv_extend_qsubfix_16k_20260708.log`, coherent, acc 0.650 |

Two implications worth keeping:

- **The TV plumbing itself is free.** With batched attention, attaching the full
  generic-verify contract (verify cache locs/positions, `glm_capture_hidden`,
  all-row logits) costs ~0 ms over a plain extend forward (60.6 vs 63.7 on a
  slightly-faster machine state), and the generator context (draft chain, sampling,
  rewind around the window) adds only ~0.2 ms to the window itself. The §1.2
  "verifier must do exactly what decode/extend does" principle is fully confirmed.
- **Region-profiler numbers under launch starvation are misleading.** The 38.5 ms
  `tv_idx` / 50.5 ms `tb_mlp` readings were launch-gap artifacts of the qsub=1
  serialization, not indexer/MoE work. Before chasing any per-region number, check
  whether ALL regions inflated together (global dispatch problem), and remember
  `GLM_PROFILE_REGIONS=1` itself inflates the window ~1.7x.

### 16k end-to-end result (§3.4 step 4): MTP now BEATS baseline, +10.6%

`bench_step3_decode_vs_ctx.py --lengths 16384 --mtp --num_draft_tokens 2
--natural_text --sparse_only --tensor_p` + F7 placement, production sparse env +
`GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1`
(log `GLM/logs/glm_mtp_tv_extend_e2e_16k_20260708.log`):

| metric | baseline (same run) | MTP D2 TV-extend |
|---|---:|---:|
| decode | 21.96 tok/s | **24.28 tok/s (+10.6%)** |
| prefill | 1318.5 tok/s (TTFT 12.4 s) | 623.3 tok/s (TTFT 26.3 s) |
| acc_rate | — | 0.432 (19/44, depth 2) |
| gen quality | coherent | coherent (`unique=35 max_run=1`) |

This is the first end-to-end MTP decode WIN on GLM (the old TV path was -62%,
draft-only-verify ~-44% at D1). At acc 0.432 the §1.4 model predicts ~+9-12%
with a 60.8 ms window — measurement is on model. Note the same-run baseline was
21.96 tok/s, not the historical 24.3 (machine state varies day to day); gates
should always use the same-run baseline. The known prefill/TTFT regression
(draft-head prompt prefill serialized after target prefill) is unchanged and is
the §5.2 Phase 2 item.

### Updated recommendation

1. **Phase 0: DONE and WORTH PROMOTING for decode-bound serving once TTFT is
   addressed.** Commit the two fixes (bench `configure_backend` call + `qsub`
   tv_extend exception). Window gate passed (60.8 ≤ 65 ms); end-to-end +10.6%
   coherent.
2. **Proceed to Phase 1 (graph the window)** — unchanged plan (§4), now from a
   60.8 ms eager baseline; target ≤55 ms → predicted ~+18-25% at acc≈0.43-0.5,
   more if acceptance improves. The graphed capture must include the BATCHED
   qsub loop (do not let TV graph capture regress to per-row tiles).
3. **Acceptance is now the biggest lever** (§5.1): long-run acc_rate measured
   0.432 (vs 0.65 on the 6-window microbench sample and 0.762 on a later
   short graph-check sample). Do not bank on the high short-sample number.
   Measure trustworthy long-run per-position acceptance (a₁, a₂) at 16k; near-zero
   a₂ would suggest a fixable wiring bug, while moderate a₁/a₂ likely means
   acceptance is intrinsic.
4. **≥33k sparse-branch check** (§3.4 step 5) was completed in §0.2: coherent
   at 40k only with `GLM_DECODE_SEGMENT_GRAPH=0` (84.5 ms, acc 0.353). The
   production decode-segment-graph path has a separate 40k OOB bug to triage.
5. **Fix the prefill/TTFT regression before interactive-serving promotion**
   (§5.2): MTP prefill 623 vs 1319 tok/s baseline (TTFT 26.3 s vs 12.4 s at 16k).

---

## 0.2 ADDENDUM (2026-07-09 +08) — handoff for next session: sparse TV checked; Phase 1 graph started but neutral

**Current commits to know:**

- `d5c88d2` — Phase 0 fixes: bench calls `configure_backend()`, TV-extend qsub batching fix.
- `b0291a1` — default-off experimental prefill union gather (`GLM_DSA_PREFILL_GATHER_UNION`); unrelated to MTP TV graph work.
- `20a4d57` — logged 2k scalar-vs-extend smoke.
- `22e3175` — **Phase 1 graph start**: TV graph dispatch recognizes `glm_forward_mode=target_verify`; dense TV-extend graph key is `(seqlen, bucket_W)`; static block-table plumbing; dense TV latent read is deferred until bucket width is known; bench header now prints `GLM_MTP_TV_GRAPH`.

**Validation logs / exact outcomes:**

| check | log | result |
|---|---|---|
| 2k scalar vs extend smoke | `/home/remichu/logs/glm-mtp-2k-smoke.log` | extend printed `GLM_MTP_TV_EXTEND=1`; generated text exactly matched scalar (`" likely in Chang 'an ,"`); extend 55.90 ms vs scalar 241.84 ms |
| 40k sparse TV, production decode graph ON | `/home/remichu/logs/glm-mtp-40k-sparse-tv.log` | **failed before TV timing** during draft-model generation with CUDA vectorized gather index OOB/device assert in decode segment graph path; do not count as sparse TV failure |
| 40k sparse TV, `GLM_DECODE_SEGMENT_GRAPH=0` | `/home/remichu/logs/glm-mtp-40k-sparse-tv2.log` | **PASS/coherent**, window mean **84.527 ms** (81.184–89.814), acc_rate **0.353**, text unique=15/max_run=1. This validates ≥33k sparse TV branch under eager decode segment path; it is below the 100 ms hard gate but above 60 ms target |
| 2k TV graph smoke | `/home/remichu/logs/glm-mtp-tvgraph-2k-smoke2.log` | coherent, same text as earlier, mean 81.656 ms but high outlier (58.482/104.829) over only 2 measured windows |
| 16k TV graph check | `/home/remichu/logs/glm-mtp-tvgraph-16k.log` | **PASS/coherent**, mean **61.349 ms** (60.179–62.381), acc_rate **0.762**, unique=23/max_run=1. This is neutral vs Phase 0 eager 60.8 ms and misses Phase 1 target ≤55 ms |

**Important interpretation:** Phase 1 graph plumbing is functional enough to run coherent TV-extend windows, but it is **not yet saving time**. Do not promote `GLM_MTP_TV_GRAPH=1` as a speed feature yet. The neutral result may be the honest ceiling: the Phase 0 qsub fix already removed the 3x per-query launch starvation that graphing was meant to attack, so the current ~61 ms S=3 dense TV-extend path may now be memory-bandwidth-bound (similar to the prior decode-fusion falsification) rather than launch-bound.

**Likely next debug steps / priority order:**

1. **Before deep graph debugging, run a launch-vs-memory diagnostic.** Count CUDA kernel launches for one 16k eager TV-extend window vs one graphed window (nsys or lightweight launch counter). If eager already has few large memory-bound kernels, graphing has little upside and we should pivot. If eager still has many tiny uncaptured launches, then graph replay debugging is worth it.
2. If launch count says graphing should help, confirm `_forward_ls_tv_graphed` is actually selected and replaying graphs for target verify (`GLM_MTP_TV_GRAPH=1`). Add temporary per-segment capture/replay counters or prints guarded by a debug env. The bench now prints `GLM_MTP_TV_GRAPH`, but older logs before `22e3175` do not show it.
3. Compare 16k TV graph vs eager with identical `n_warm/n_meas` and same machine state. Use D2/S=3, natural text, `GLM_DSA_PREFILL_GATHER_UNION=0`.
4. If graph is replaying but neutral, profile remaining per-window cost: check whether dense attention still does a padded bucket read/mask path that offsets launch savings, and whether graph recapture/outliers correlate with bucket changes.
5. Keep the batched qsub loop intact (`GLM_MLA_LATENT_QSUB=16`; do **not** regress to per-row target verify qsub=1).
6. **Acceptance is probably the bigger lever now.** Resolve the 0.432 long-run vs 0.762 short-sample discrepancy with a longer 16k natural-text per-position acceptance run (`a1`, `a2`). At the current ~61 ms window, improving real acceptance is likely worth more than shaving a few graph milliseconds.
7. Treat the 40k `GLM_DECODE_SEGMENT_GRAPH=1` OOB as a separate production-relevant long-context draft/decode-graph bug. For sparse TV verification use `GLM_DECODE_SEGMENT_GRAPH=0` until that is understood.
8. MTP TTFT/prefill regression remains independent and parallelizable: draft-head prompt prefill is serialized after target prefill; overlap draft-head chunk prefill with next target chunk.

**Recommended first command for the next session:** run a bounded 16k D2 launch-count/profile diagnostic (one or a few measured TV windows) comparing eager `GLM_MTP_TV_GRAPH=0` vs graph `GLM_MTP_TV_GRAPH=1` under the same env as `/home/remichu/logs/glm-mtp-tvgraph-16k.log`. If launch count shows eager is already launch-lean/memory-bound, pivot next to long-run per-position acceptance. Record results in `GLM/experiment_result.md`.

---

## 0.3 ADDENDUM (2026-07-09 +08) — handoff for tomorrow: graph replay is fast but corrupts e2e state

**Current latest commit:** `a391f9f` — `Diagnose GLM MTP TV graph dispatch`.

**Do not start tomorrow by re-running broad benchmarks.** The next task is a focused
correctness/state-corruption debug for `GLM_MTP_TV_GRAPH=1`. There are no active
MTP/tvgraph tmux sessions as of this handoff.

### What changed today

1. `GLM/bench_mtp_verify_window.py`
   - Added `--profile_window_start` / `--profile_window_count` to bracket selected
     target-verify windows with `cudaProfilerStart/Stop` for nsys.
   - Fixed the harness token budget. Previously `max_new_tokens = total_windows *
     (depth + 1)` caused the generator to stop one verify window early under full
     acceptance, so `n_warm=3 n_meas=1` produced `windows=3 measured=0`. It now
     budgets one extra window.
   - Added optional `[tv_graph_debug]` counter output when
     `GLM_MTP_TV_GRAPH_DEBUG=1`.
2. `exllamav3/model/model_ls.py`
   - Found the real reason prior graph measurements were neutral: segmented F7
     tensor-p calls `forward_ls(..., fwd_modules=seg.fwd_modules)`, but the TV graph
     dispatch required `id(fwd_modules) == id(self.fwd_modules)`. Result: graphing was
     requested but skipped for every segment.
   - Relaxed the TV graph path to accept the provided segment `fwd_modules`. Debug
     counters now report request/select/capture/replay counts.
3. `exllamav3/modules/mla.py` and `model_ls.py`
   - Fixed dense TV graph paged latent over-read. The decode graph bucket can be
     larger than the current block table page count; `_latent_read_paged()` then tried
     to reshape more pages than `block_table` exposed. The fix caps `attn_L` /
     `bucket_W` to the available block-table pages and k-cache capacity.

### Key evidence and logs

**Harness smoke after token-budget fix:** `/home/remichu/logs/glm-mtp-window-smoke.log`

- 2k D2 TV-extend, `GLM_MTP_TV_GRAPH=0`
- `windows=6 measured=1`, mean **55.712 ms**
- accepted/rejected **6/4**, coherent text:
  `" likely in Chang 'an , and failed it , probably because"`

**Initial nsys A/B before dispatch fix:** `/home/remichu/logs/glm-mtp-tv-launchdiag.log`

- Traces:
  - `GLM/logs/nsys_mtp_tv_eager_16k_d2_win3_20260709.{nsys-rep,sqlite}`
  - `GLM/logs/nsys_mtp_tv_graph_16k_d2_win3_20260709.{nsys-rep,sqlite}`
- Eager: **7729 kernels / 15412 runtime events**, window **80.902 ms** under nsys.
- Graph: **7741 kernels / 15412 runtime events**, window **87.862 ms** under nsys.
- No CUDA graph runtime APIs appeared. This proved graph mode was not replaying.
- Debug smoke then showed: `{'requested': 30, 'skip_fwd_modules_id': 30}`.

**After segmented dispatch fix and block-table cap:** `/home/remichu/logs/glm-mtp-tvgraph-debug.log`

- 2k graph debug:
  - `windows=8 measured=1`, mean **15.364 ms**
  - counters: one capture per device, seven replays per device
  - text non-degenerate but suspicious/repetitive:
    `" but he failed . He failed . He was unsuccessful . He"`

**16k post-fix window A/B:** `/home/remichu/logs/glm-mtp-tvgraph-16k-ab.log`

| mode | mean window | min/max | acceptance | text quality |
|---|---:|---:|---:|---|
| eager TV-extend | **68.596 ms** | 60.714 / 83.909 | 17/7, acc 0.708 | coherent, unique=24 |
| TV graph | **20.595 ms** | 20.392 / 20.743 | 12/23, acc 0.343 | non-degenerate but suspicious/repetitive |

Graph counters: `requested=90`, `selected=90`, `capture_dev0..4=1`,
`replay_dev0..4=17`. The graph is finally real and very fast at the window level.

**16k end-to-end gate:** `/home/remichu/logs/glm-mtp-tvgraph-e2e-16k.log`

- Baseline completed:
  - prefill **1305.5 tok/s**, TTFT **12550 ms**
  - decode **23.55 tok/s**
  - coherent generation: `tokens=51 unique=39 max_run=1`
- MTP graph path failed before MTP timing:
  - CUDA device-side assert / `vectorized_gather_kernel index out of bounds`
  - reported later at `draft_ids_pinned.copy_`, but CUDA async reporting means the
    actual bad gather likely happened earlier during/after graph verify replay.

### Current interpretation

`GLM_MTP_TV_GRAPH=1` is **fast but corrupts state**. It must remain diagnostic-only.
Do **not** promote it, and do not update production defaults or fast-iterate targets
from graph-window speed alone.

Likely failure class: graph replay is baking or reusing a per-token/per-segment piece
of state that eager updates correctly. Candidate state to audit:

- `cache_seqlens`, `positions`, `glm_verify_cache_locs`, `glm_verify_positions`
- `block_table` vs `_prefill_graph_block_table_long`
- `_prefill_graph_cs`, `_decode_graph_T`, and bucket width under replay
- latent cache write rows around accepted/rejected drafts
- `_glm_idx_kcache_len`, DSA top-k/indexer cache rewind, and `rewind_speculative`
- target hidden capture and draft hidden carry after partial acceptance/rejection

The acceptance/text shift in the microbench is an important clue: even before the
end-to-end OOB, graph replay is not semantically equivalent to eager.

### Recommended first action tomorrow

Start with a small deterministic compare, not another full benchmark:

1. Use 2k or 16k D2 natural text with `GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1`.
2. Run eager vs graph for exactly one accepted/rejected verify window with debug
   instrumentation.
3. Compare immediately after the first replay:
   - generated token IDs and acceptance decisions
   - target cache positions / sequence positions
   - indexer k-cache length and any selected top-k max/min
   - latent/indexer cache write locations for the verify window
4. Once eager and graph are state-equivalent on the microbench, rerun the 16k
   end-to-end gate. Promotion requires coherent generation and no OOB, with both
   prefill and decode reported.

Useful exact env/command template is in the `glm-mtp-tvgraph-16k-ab` and
`glm-mtp-tvgraph-e2e-16k` tmux logs. Keep using bounded `timeout` / delayed checks;
do not stream logs live.

---

## 0.4 ADDENDUM (2026-07-09 +08) — failed follow-up: indexer k-cache length hypothesis

Tried one narrow fix after §0.3: make TV graph replay set `_glm_idx_kcache_len` from
`cs + seqlen` instead of letting warmup/capture increment it repeatedly. The idea was
that graph warmup/capture writes real indexer-cache rows under `_prefill_graph_active`
and may poison the Python-side valid length before the real replay.

**Result:** not the fix. The code tweak was reverted before handoff.

Log: `/home/remichu/logs/glm-mtp-tvgraph-debug-fix.log`

- 2k D2 graph debug, same env as §0.3
- `windows=9 measured=1`, mean **15.240 ms** (still fast)
- accepted/rejected **3/14**, acc_rate **0.176** (worse)
- text still suspicious: `" but failed , unusually for the first time2 @-@"`
- graph counters: one capture per device, eight replays per device

Next session should **not** retry this cache-length tweak first. Continue with the
state-equivalence plan from §0.3: compare eager vs graph immediately after the first
verify replay, especially generated IDs, acceptance decisions, positions/cache locs,
latent write rows, and indexer/top-k state.

## 0.5 ADDENDUM (2026-07-09 +08) — state-equivalence narrowed: normal replay is stale, per-`cs` recapture is correct

Follow-up state-equivalence work added `--debug_windows` to
`GLM/bench_mtp_verify_window.py` and compared 2k D2 natural-text eager vs graph
window-by-window. Logs:

- eager reference: `/home/remichu/logs/glm-mtp-tvgraph-debug-eager.log`
- final normal replay after fixes: `/home/remichu/logs/glm-mtp-tvgraph-debug-graph7.log`
- per-`cs` recapture diagnostic: `/home/remichu/logs/glm-mtp-tvgraph-debug-keycs.log`

### What was found

Two real graph-state bugs were confirmed:

1. **Segment graph positions were corrupt/stale.** Normal graph debug initially printed
   scalar `positions=[5047]` / `[3182]` while `cache=[2047]` and
   `glm_verify_positions=[2047,2048,2049]`. Fix: preserve the original scalar
   position source for all segments, add graph-safe fixed-address `position_ids`
   from `glm_verify_positions`, and restore public `positions`/`position_ids` after
   the TV graph forward.
2. **Warmup/capture advanced Python GLM side-cache lengths.** Before restoration,
   window 0 ended with `_glm_idx_kcache_len=2062` where eager had `2050`. Fix:
   snapshot/restore GLM side-cache metadata around warmup/capture, then explicitly
   commit `_glm_idx_kcache_len = cs + seqlen` after the real replay.

After both fixes, normal graph replay has correct metadata and window 0 matches eager:

- eager window 0 argmax: `[4363, 304, 614]`
- graph7 window 0 argmax: `[4363, 304, 614]`
- indexer lengths both `2050`

But normal reusable replay still diverges on window 1:

- eager window 1 argmax: `[43123, 364, 1154]`
- graph7 window 1 argmax: `[678, 364, 320]`

### Key diagnostic result

Added diagnostic-only `GLM_MTP_TV_GRAPH_KEY_CS=1` to include `cs` in the graph key,
forcing recapture for every verifier window. This **restores eager semantics**:

- first windows match the eager argmax sequence;
- accepted/rejected **6/4**, acc_rate **0.600** (same as eager);
- final text matches eager: `" likely in Chang 'an , and failed it , probably because"`;
- graph counters show capture only (`capture_dev0..4=6`, no replays);
- window timing is intentionally terrible (**431 ms**) because every window recaptures.

Interpretation: the captured TV graph body is semantically correct when recaptured at
each `cs`, but reusable replay still has a stale per-window value. The remaining bug is
not generic MTP acceptance or the draft head; it is a replay-varying tensor that is not
actually varying inside the reusable graph. Highest-probability suspects:

- `position_ids` / RoPE graph behavior,
- `_decode_graph_T`,
- `_prefill_graph_cs`,
- a dense latent-attention bucket tensor/value captured by shape/address in a way that
  only recapture refreshes.

**Next action:** compare normal replay vs `GLM_MTP_TV_GRAPH_KEY_CS=1` inside the same
first replay where `cs` changes. Add focused debug/counters around the tensors above,
or selectively key only one suspect by `cs` to isolate which stale value fixes window 1.
Do not promote `GLM_MTP_TV_GRAPH=1`; `KEY_CS=1` is diagnostic-only and not a speed path.

## 0.6 ADDENDUM (2026-07-09 +08) — stale `cs` fixed; e2e OOB fixed by disabling draft-head segment graph

Continued from §0.5. The replay-varying stale value was the causal-mask context
length in `MLA._forward_cache_latent_impl`: the TV graph active dense/gather
attention branches still used the Python integer `cs` when building `pos_q` / `iq`.
That value was baked at graph capture time; `GLM_MTP_TV_GRAPH_KEY_CS=1` worked only
because it recaptured at each `cs`.

**Fix:** when `_prefill_graph_active` is true, both causal mask sites now read the
fixed-address device scalar `_prefill_graph_cs` instead of the Python `cs` constant.

**2k semantic validation:** `/home/remichu/logs/glm-mtp-tvgraph-csfix-2k.log`

- normal reusable graph replay, `GLM_MTP_TV_GRAPH_KEY_CS=0`
- first windows now match eager argmax sequence: `[4363,304,614]`,
  `[43123,364,1154]`, `[276,1154,323]`
- accepted/rejected **6/4**, acc_rate **0.600**
- coherent final text matches eager:
  `" likely in Chang 'an , and failed it , probably because"`

The remaining 16k e2e OOB was separate. After the stale-`cs` fix, the full 16k e2e
run still crashed. `CUDA_LAUNCH_BLOCKING=1` localized it to:

```text
draft_model.forward -> _forward_ls_graphed -> _forward_ls_graph_core -> graph.replay()
```

So the device assert was in the **MTP draft head's normal decode segment graph**,
not in the target verifier graph. The previous async stack reported
`draft_ids_pinned.copy_`, but that was just delayed error reporting.

**Fix:** add a per-forward `disable_decode_segment_graph` param and set it only on
GLM MTP draft-head forward/prefill calls. Target model decode segment graphs and TV
graphs remain enabled.

**16k full e2e validation:** `/home/remichu/logs/glm-mtp-tvgraph-draftguard-e2e-16k.log`

| metric | baseline sparse | MTP D2 TV graph |
|---|---:|---:|
| prefill | **1354.2 tok/s** | **625.2 tok/s** |
| TTFT | **12.098 s** | **26.205 s** |
| decode | **27.77 tok/s** | **28.09 tok/s** |
| acceptance | — | **26/18**, acc_rate **0.591** |
| generation | coherent, unique=32 | coherent, unique=40 |
| status | pass | pass, no OOB |

**Interpretation:** correctness blocker is resolved for the tested 16k D2 config, but
the graph speedup is now marginal (**+1.1% same-run decode**) after the draft-head
segment graph is disabled. `GLM_MTP_TV_GRAPH=1` remains experimental/diagnostic, not a
production default. Next useful work is either:

1. isolate whether the MTP draft-head decode segment graph can be made safe again, or
2. pivot to bigger levers: MTP TTFT regression (draft-head full-prompt pass still halves
   prefill) and acceptance/per-position analysis.

Do not update production fast-iterate targets from this marginal graph result.

---

## 1. What was measured this session (new data)

Probe: `GLM/bench_verify_as_extend_probe.py` (new, committed with this proposal).
It prefills 16384 WikiText-2 tokens through the real chunked prefill, then times with
CUDA events (a) production-config single-token decode forwards and (b) plain seqlen=S
forwards through the normal extend path — no target-verify params, no MTP flags. The
S-token windows are exactly the compute a "verify = tiny extend" backend would run.
Setup: 2.25bpw quant, F7 5-GPU tensor-p placement (27/32/9/8/2+epilog over
PRO6000/PRO6000/5090/4090/3090), full production sparse env, `GLM_DECODE_SEGMENT_GRAPH=1`.

### 1.1 Headline numbers (steady-state, 16k)

| forward | ms | x decode | log |
|---|---:|---:|---|
| decode seqlen=1 (prod graphs) | 35.9-38.9 | 1.00 | `glm_extend_dense_16k_*.log`, `glm_extend_clean_16k_*.log` |
| extend S=2, sparse b12x | ~72 | 2.0 | `glm_extend_clean_16k_*.log` |
| extend S=3, sparse b12x | ~75 | 2.0 | `glm_extend_clean_16k_*.log` |
| extend S=2, **dense fallback** | **53.5** | 1.49 | `glm_extend_dense_16k_*.log` |
| extend S=3, **dense fallback** | **63.7** | 1.80 | `glm_extend_dense_16k_*.log` |
| extend S=4, sparse | ~138 | 3.5 | `glm_verify_as_extend_probe_16k_20260708_220902.log` |
| current TV verify S=3 (scalar fused + TV graph) | ~230-290 | ~6.5-8 | prior session profile |

Sanity generation after all windows is coherent WikiText prose in every run.

### 1.2 Where the current TV path wastes its ~230 ms (vs 64 ms dense extend)

From the prior session's 16k D2 profile and this session's region-profiled extend run:

| cost | current TV path | dense extend path | why |
|---|---:|---:|---|
| attention | `tv_attn` 72.6 ms | ~6 ms (in-window share of dense causal bmm) | TV uses the scalar fused kernel (24 blocks, GPU idle) or per-query gather; dense extend batches 3 queries over one shared latent read — the read the decode path pays anyway |
| DSA indexer | `tv_idx` 37.2 ms | ~4 ms (cache_only) | TV forces `prefill_gather` → full per-window top-k scoring. Production decode at 16k does **no scoring at all** (dense below `GLM_DSA_GATHER_MIN_CTX=32768`, indexer runs cache_only). The verifier should mirror decode's policy |
| launch/dispatch overhead | high (ungraphed scalar kernel path + per-window replay overheads) | 27 ms of cute-DSL dispatch in the sparse variant; much less in dense | graphable |
| MoE | `tb_mlp` 52 ms | 19.4 ms | S=3 stays on the deterministic per-token GEMV loop (`f_threshold=4`); TV number was inflated by profiler + the slower surrounding path |

**Principle: the verifier must do exactly what decode does at that context length,
just for S=3 rows.** Dense below 32k, gather/sparse above. Every deviation from
decode's choices (forced gather scoring, special scalar kernel) is where the 230 ms went.

### 1.3 Cost-model validation

Window model: `T_window = C_draft + C_verify + C_host`, emitted/window
`E(a) = 1 + a + a²` for D2 with per-draft acceptance `a`.
Measured inputs: `C_draft ≈ 2.1 ms` (draft head forward is 1.0 ms/step + argmax,
from `glm_mtp_component_costs_20260707.log`), `C_host ≈ 5-9 ms` (generator loop,
sampling 3 rows, rewind — inferred from baseline 36 ms raw forward vs 41.2 ms
end-to-end/token).

Cross-checks against measured end-to-end runs:
- Current TV path: (230 + 2 + 7) / 2.19 → predicted 9.2 tok/s; measured **9.28** ✓
- Draft-only D2: per token 41.2 + amortized draft 2.1/1.75 → predicted 23.6; measured **23.92** ✓

The model is trustworthy to ~3%, so:

### 1.4 Projected end-to-end decode (16k, D2, baseline 24.3 tok/s)

| verify impl | window C_verify | acc 0.5 (E=1.75) | acc 0.6 (E=1.96) | acc 0.7 (E=2.19) |
|---|---:|---:|---:|---:|
| current TV scalar (measured) | ~230 | 7.3 | 8.2 | **9.3 (measured 9.28)** |
| Phase 0: dense extend, ungraphed | 63.7 | 24.0 (par) | 26.9 (+11%) | 30.0 (+23%) |
| Phase 1: graphed, est. | ~52 | 28.6 (+18%) | 32.1 (+32%) | 35.8 (+47%) |

Measured acceptance so far: 0.500 (draft-only 16k), 0.565 (generic 2k), 0.700
(generic 16k), all greedy natural text. Even at the pessimistic 0.5, Phase 1 wins;
at the measured-16k 0.7, it's ~+45%.

---

## 2. Why this contradicts `MTP_CONCLUSION_2026-07-08.md` (and AGENTS.md)

The conclusion document's economics were correct **given** a ~290 ms verifier; its
error was treating 290 ms as the floor for a GLM seqlen=3 forward. The probe shows the
floor today is 63.7 ms through an already-shipping code path, and that number still
contains graphable launch overhead.

AGENTS.md says "**Never** use the generic `[current, draft...]` seqlen>1 verifier
window for GLM: MLA conflates seqlen>1 with prefill". That hardening was written when
seqlen>1 dispatch meant the expensive prefill-shaped path (full indexer scoring, OOM
risk, no rewind). All three objections are now individually addressed:
- expensive prefill shape → this proposal routes to dense-decode-mirror / b12x extend
  (64-75 ms measured);
- OOM-prone `[s,nH,T]` scoring → dense mode runs the indexer in `cache_only` (no
  scoring); sparse mode's scoring at s=3 is the same shape the b12x extend prefill
  already runs every 2048-token chunk;
- depth>1 rewind gap → `MLA.rewind_speculative` (mla.py:1703) + the generic-verify
  rewind calls in `iterate_gen` (generator.py:1210-1214) exist and were validated
  coherent in the 16k TV runs on 2026-07-08.

The AGENTS.md paragraph should be updated when Phase 0 lands (keep the "draft-only is
the safe default" part; scope the "never" to the *legacy dense-prefill-shaped* window).

---

## 3. Phase 0 — extend-path verify (`GLM_MTP_TV_EXTEND=1`)

### 3.1 The two gates to change, `exllamav3/modules/mla.py`

All in `_forward_cache_latent_impl`:

**(a) b12x sparse extend gate, mla.py:3089-3095** — currently:

```python
if (
    seqlen > 1 and not target_verify and
    self._b12x_extend_wanted and L >= self.glm_indexer_topk and
    not self._b12x_extend_skip_device()
):
    return self.forward_cache_latent_b12x_extend(...)
```

Allow it for target-verify windows when the new flag is set **and** the context is at
or above the gather threshold (mirror decode policy):

```python
tv_extend = target_verify and _env_flag("GLM_MTP_TV_EXTEND")
if (
    seqlen > 1 and (not target_verify or (tv_extend and L >= _gather_min_ctx())) and
    self._b12x_extend_wanted and L >= self.glm_indexer_topk and
    not self._b12x_extend_skip_device()
):
```

(`_gather_min_ctx()` = the parsed `GLM_DSA_GATHER_MIN_CTX`, same parse as line
3073-3076; factor it out.)

**(b) TV-forced gather, mla.py:3131-3137** — currently `prefill_gather = target_verify_window or (...)`.
For a TV window with `GLM_MTP_TV_EXTEND=1` **below** the gather threshold, do NOT
force gather; let `prefill_cache_only` become True so the indexer skips scoring, and
let the window fall through to the **existing dense causal fallback attention** (the
same code that served the probe's `--dense_windows` runs). i.e.

```python
prefill_gather = (
    (target_verify_window and not (tv_extend and L < _gather_min_ctx())) or
    (seqlen > 1 and not target_verify and env(GLM_DSA_PREFILL_GATHER))
)
```

Everything downstream already works: latent writes happen before the branch (same for
all paths), the dense causal loop applies the in-window causal mask, `pf_vdec`/
`pf_oproj` tails are shared, and the fp16 decode-einsum handling for TV already exists
(`decode_style_verify`, mla.py:1913, 3448).

With `GLM_MTP_TV_EXTEND` unset, nothing changes: the scalar/BMM TV branches remain the
A/B baselines, draft-only-verify remains the production default.

### 3.2 What already exists and is reused unchanged

- Generic verify orchestration: `Generator.iterate_gen` with `glm_forward_mode=
  "target_verify"`, `glm_verify_cache_locs/positions`, multi-row logits, accept/reject
  + `rewind_speculative` (generator.py:1088-1214). Validated coherent at 16k.
- Draft chain: `iterate_draftmodel_mtp_gen` — 1.0 ms/step, fine.
- Dense causal extend attention (the fallback path) — exercised by the probe at S=3,
  63.7 ms, coherent.
- b12x sparse extend incl. graph-safe `_prefill_graph_active` cs handling
  (mla.py:1391-1396) — exercised at S=3, ~75 ms, coherent.
- Cache/rewind semantics: latent cache, b12x FP8 cache, indexer K-cache are all
  position-indexed; rejected rows are overwritten by the next write at that position.

### 3.3 Correctness notes for the implementer

- **Numerics = decode numerics.** Dense TV window below 32k computes exactly what
  dense decode computes for each token (same dense attention over the BF16 latent
  cache, same MoE per-token GEMV loop since S=3 < f_threshold=4 → deterministic).
  Accepted tokens therefore land in the cache with decode-equivalent hidden states.
  Above 32k the sparse extend mirrors sparse gather decode (FP8 b12x kernel — same
  accepted numerics class as sparse prefill; per AGENTS.md drift policy, gate on
  coherent generation, not exact logits).
- **In-window causality** is handled by the dense causal mask (dense) / the indexer's
  causal-first selection + per-token `topk_length` (sparse). Both are the shipping
  mechanisms.
- **Indexer K-cache**: dense mode appends the window's indexer keys via `cache_only`
  (needed so later decode selection sees them); on rejection
  `rewind_speculative` rolls `_glm_idx_kcache_len` back. Verify this at both 16k
  (dense) and ≥33k (sparse) with the A/B in §3.4.
- **`glm_capture_hidden`** (MTP chaining) is model-level, independent of which MLA
  branch runs.

### 3.4 Phase 0 validation

1. `python -m py_compile exllamav3/modules/mla.py`.
2. **A/B correctness, 2k smoke:** `GLM/bench_mtp_verify_window.py --length 2048
   --depths 2 --natural_text` with a new `--backend extend` (sets
   `GLM_MTP_TV_EXTEND=1`, leaves scalar/BMM flags off) vs `--backend scalar`.
   Same acceptance counts expected (greedy, same drafts); coherent text; window ms
   should drop from ~70-80 to ~45-55 at 2k.
3. **16k window gate:** same bench at `--length 16384`. Gate: **≤ 65 ms/window**.
4. **16k end-to-end:** `bench_step3_decode_vs_ctx.py --lengths 16384 --mtp
   --num_draft_tokens 2 --natural_text --sparse_only --tensor_p` + F7 placement, env =
   production sparse set + `GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1`
   (NO `GLM_TARGET_VERIFY_FUSED`, NO `GLM_MTP_TV_GRAPH` yet). Gate: decode > 24.3
   tok/s, coherent `gen:` line, acc_rate and prefill recorded.
5. **≥33k sparse-branch check** (e.g. `--lengths 40960`): confirms the L-threshold
   dispatch and the sparse extend TV window (needs `GLM_DSA_GATHER_MIN_CTX=32768`
   so decode is gather too).
6. Log everything in `GLM/experiment_result.md`.

Note the probe's numbers are raw forwards; the end-to-end run adds draft + host. If
step 4 lands between 22-25 tok/s at acc≈0.5, that is *on model* — do not stop; Phase 1
is where the win is. Stop only if the window itself misses the ≤65 ms gate or
generation degrades.

---

## 4. Phase 1 — graph the window

Reuse `_forward_ls_tv_graphed` / `_forward_ls_tv_graph_core` (model_ls.py:516-674),
which already: captures per-(device, seqlen) TransformerBlock groups in TV mode, sets
`_prefill_graph_active` + device-scalar `cs` (`_tv_graph_set_per_token`), disables BC
under capture, and replays with `fill_`'d cs. Two additions:

1. **Dense variant needs an L-bucket.** The dense attention reads `latent[:L]` and L
   grows every window. The decode segment graph already solves exactly this with
   length bucketing + bucket-W masking (`_forward_ls_graphed`, model_ls.py:382+).
   Port that bucketing into the TV graph key: `(device, seqlen, bucket_W)`, mask
   columns ≥ L (device scalar). Recapture only on bucket crossing (e.g. every 1024
   tokens — irrelevant frequency at 3 tokens/window).
2. **Sparse variant capture check.** `run_unified_prefill` (cute-DSL) has not been
   captured before. The decode twin needed a wrapper (`_b12x_decode_graphed`) that
   captures the raw grid+merge launches — same recipe applies, and the extend path
   already reads cs from `_prefill_graph_cs` under `_prefill_graph_active`. If capture
   fails, ship Phase 1 dense-only (16k-class contexts) and leave ≥32k sparse windows
   eager — still a win at the primary 16k target.
   The indexer scoring in sparse mode is T-dependent; reuse the decode score-graph
   trick (`GLM_IDX_SCORE_GRAPH`: fixed max-width buffers + device-scalar valid length),
   batched to S rows — or leave `tv_idx` eager initially (it's ~10-15 ms, not the
   long pole once dense mode is default at 16k... sparse only matters ≥32k).

Expected saving, evidence-based: decode gained ~20 ms from graphs
(56.4 profiled-ungraphed → 36 graphed); the dense S=3 window has the same per-layer
launch structure plus 3x a few eager ops → estimate **63.7 → ~50-55 ms**. The sparse
window additionally holds ~25 ms of cute-DSL dispatch (measured `b12x_kernel` region
26.8 ms at S=2 vs ~2-4 ms of actual math) → **~75 → ~50 ms**.

Gate: window ≤ 55 ms; end-to-end ≥ 26 tok/s at 16k natural text with coherent output.

---

## 5. Phase 2 — acceptance and TTFT (after the verifier is under gate)

1. **Measure real acceptance carefully.** Current data: 0.5 (draft-only) vs 0.7
   (generic window) vs 0.565 (2k) — all greedy. Report per-position acceptance
   (a₁, a₂) and emitted/window E directly from `bench_step3` runs; the end-to-end
   number is 3x more sensitive to E than to 5 ms of window time.
   Cheap levers if a₂ is weak: keep D=2 but chain the draft from the verified hidden
   (already done), check the draft head is fed the *accepted* token's hidden after
   partial acceptance, and consider sampler-aware acceptance (temperature) later.
2. **TTFT regression (-2x).** MTP runs prefill at 618 tok/s vs 1339 baseline because
   the MTP-head prompt prefill is a second serialized full-prompt pass. The draft head
   lives on cuda:0 while target chunks pipeline across 5 GPUs — overlap draft-head
   chunk prefill with the next target chunk (it only needs each chunk's captured
   hidden). Target: restore prefill to ≥ 1200 tok/s. This is independent of the
   verifier work and can be a parallel task.
3. **Do NOT raise D past 2 yet:** S=4 trips the MoE fused-batch path
   (`f_threshold=4`, `tb_mlp` 19→53 ms measured). If D3 is ever wanted:
   `EXL_BSM_F_THRESHOLD=5` (env exists) keeps the GEMV loop at S=4; the window grows
   ~+12 ms (attention/proj) which only pays off if a₁a₂a₃ is high.

---

## 6. Explicit non-goals / guardrails

- No layer-placement changes (placement work is paused).
- No new CUDA kernels in Phases 0-1. Everything is dispatch/gating/graph reuse.
- Production default stays draft-only-verify until the 16k end-to-end gate passes
  with coherent generation; the new path stays behind
  `GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1` (+ `GLM_MTP_TV_GRAPH=1` in Phase 1).
- Do not chase exact-logit equality (AGENTS.md drift policy). Gate: coherent,
  non-degenerate generation + acceptance behaving (acc collapse to ~0 = bug).
- Always report prefill AND decode; a decode win that doubles TTFT needs the Phase 2
  TTFT fix before promotion for interactive serving.
- Keep the 605 ms / 80-110 ms outlier windows in mind (seen ~1-2 per 24 in the probe,
  likely allocator/recapture hiccups); report medians and p95, and check outliers
  don't correlate with bucket recapture in Phase 1.

## 7. File/anchor index for the implementing session

| what | where |
|---|---|
| extend gate to relax | `exllamav3/modules/mla.py:3089-3095` |
| TV-forced gather to relax | `exllamav3/modules/mla.py:3131-3137` |
| gather-min-ctx parse to factor out | `exllamav3/modules/mla.py:3073-3077` |
| dense causal fallback (the 63.7 ms path) | `exllamav3/modules/mla.py` dense branch below the gather paths (~3230+) |
| b12x sparse extend (the 75 ms path) | `exllamav3/modules/mla.py:1329` `forward_cache_latent_b12x_extend` |
| decode dense/gather policy being mirrored | `exllamav3/modules/mla.py:3065-3095` |
| MoE small-batch threshold | `exllamav3/modules/block_sparse_mlp.py:766` `_compute_f_threshold` |
| TV graph machinery | `exllamav3/model/model_ls.py:516-674` (`_forward_ls_tv_graphed`) |
| decode graph bucketing to port | `exllamav3/model/model_ls.py:382+` (`_forward_ls_graphed`) |
| generic verify orchestration + rewind | `exllamav3/generator/generator.py:1088-1214` |
| MLA rewind | `exllamav3/modules/mla.py:1703` `rewind_speculative` |
| whole-window microbench (add `--backend extend`) | `GLM/bench_mtp_verify_window.py` |
| cost probe (this session's evidence) | `GLM/bench_verify_as_extend_probe.py` |
| end-to-end gate bench | `GLM/bench_step3_decode_vs_ctx.py` |
| probe logs | `GLM/logs/glm_extend_dense_16k_*.log`, `GLM/logs/glm_extend_clean_16k_*.log`, `GLM/logs/glm_verify_as_extend_probe_16k_20260708_220902.log` |
| SGLang precedent (verify routed through decode impl) | `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/layers/attention/dsa_backend.py:683-760` (`is_target_verify` → `dsa_decode_impl`, expanded per-token seqlens, CUDA-graphable) |

## 8. Decision tree

| observation | action |
|---|---|
| Phase 0 window ≤ 65 ms, coherent, end-to-end ≥ ~23 tok/s at acc ~0.5 | proceed to Phase 1 (the model says graphing crosses the win line) |
| Phase 0 window ≤ 65 ms but acceptance < 0.4 on natural text | verifier is fine; pivot to acceptance debugging before graph work |
| Phase 0 window > 80 ms | the TV plumbing added overhead vs the probe — diff a probe window vs a TV window with `GLM_PROFILE_REGIONS=1`; the probe proves ≤ 64/75 ms is reachable |
| dense TV outputs degenerate while probe sanity was fine | in-window causal mask or verify_positions bug in the TV wiring — compare per-position logits vs draft-only verify at 2k |
| Phase 1 sparse capture fails | ship dense-only graphs (16k target), sparse eager; file the cute-DSL capture issue separately |
| end-to-end beats baseline ≥ +10% with coherent gen at 16k AND TTFT fix landed | promote behind default-on for bsz=1 greedy serving; update AGENTS.md MTP section |
