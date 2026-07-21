# GLM-5.2 ExLlamaV3 Bring-Up

This folder tracks all GLM-5.2 (`GlmMoeDsaForCausalLM`, 744B MoE + MLA + DSA) work in this
repo. MiniMax-M3 work stays in the repo root; do not mix the two.

## What is here

| File | Purpose |
|------|---------|
| `FINDINGS.md` | Objectives + key technical findings (architecture breakdown, hardware, b12x, compatibility check, tensor map, where to find reference code). Start here. |
| `PLAN.md` | Master implementation plan — phases overview + pointers to every piece of code/reference you will need. |
| `phase_1_minimodel_quant.md` | Phase 1 detail: enable quanting by building a 4-layer MLA minimodel and quantizing it. |
| `quantize_glm5_2_minimodel_3bpw.sh` | Quant script skeleton for the minimodel (modeled on the MiniMax mini4 script). Not runnable until the GLM architecture + MLA module exist. |
| `experiment_result.md` | GLM experiment log (active; 2026-07-03 onward — the post-positions-fix baseline era feeding `Fable_handover.md`). Update after every run. |
| `experiment_result_archive.md` | Older entries (2026-06-23 → 2026-07-01) moved out of the active log. Pre-positions-fix + pre-reconfig-hardware — speed numbers are superseded; conclusions are already distilled into `Fable_handover.md`. |
| `NATIVE_TP2X4_VS_VLLM_ANALYSIS_2026-07-21.md` | Closed NO-GO analysis explaining why sharing EXL3 weight kernels does not make four serial native-TP2 segments as fast as vLLM PP4/TP2. Includes exact measurements, root causes, approaches not worth retrying, and strict reopening criteria. |
| `UPSTREAM_DEV_ANALYSIS_2026-07-09.md` | Which upstream `origin/dev` changes (tip `aa0f766`) are worth adopting for GLM and which to skip. Read before any upstream sync/merge — do not redo this analysis. |
| `HANDOVER_DECODE_NO_MTP_N1_2026-07-10.md` | Current no-MTP decode handover: completed segmented-graph work, latest no-5090 numbers, and the measured decision that killed N1 whole-token multi-GPU megagraph work. |
| `HETEROGENEOUS_INDEXER_TOPK_BACKENDS_2026-07-10.md` | Design for per-SM/per-length-bucket DSA top-k dispatch: b12x on SM120, portable fallback candidates on SM89/SM86, graph/scratch rules, and promotion gates. |
| `HANDOVER_HETEROGENEOUS_INDEXER_TOPK_2026-07-10.md` | Next-session implementation checklist for the heterogeneous top-k work. Start here, then read the full design. |
| `INDEXER_TOPK_ORACLE_2026-07-10.md` | R1 per-token full-indexer selection oracle: graph-replay capture contract, strict offline verifier, and usage. |
| `QUALITY_GATE_R2_2026-07-10.md` | R2 objective 256-token generation + teacher-forced NLL gate and predeclared promotion thresholds. |
| `SAME_PREFIX_SEGMENT_GRAPH_R3_2026-07-10.md` | R3 identical-prefix teacher-forced eager-vs-segment-graph localization probe and thresholds. |
| `PLAN_MTP_NATIVE_B12X_DSA_MLA_VERIFY_2026-07-13.md` | Closed NO-GO MTP experiment: native b12x S=4 MLA was correct but saved too little, while the native paged FP8 indexer was slower than the current path. |
| `PLAN_MTP_S4_EXL3_DIRECT_ROUTE_MOE_2026-07-13.md` | Closed NO-GO at Gate 0: the exact S=4 profile found only 18.57 ms/window in the entire MLP stack and at most 10.85 ms/window in routed experts plus dense MLPs, below the required 25 ms saving. |
| `PROPOSAL_TP2_VERIFIER_MEDIUM_MODEL_2026-07-13.md` | Active TP2 verifier study: repaired stale routing pointers in channel-split batch-1 MoE and optimized TP2 to 3005.64 prefill tok/s, 55.91 S1 tok/s, and a 31.397-ms S4 window. A fair grouped-MoE LS rebaseline reaches 24.437 ms S4, focusing continued TP work on attention/orchestration. |
| `PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13.md` | New TP performance phase: fair medium26 LS/TP references, S8 crossover probe, persistent fixed-S4 worker dispatch, b12x half-head attention work, and medium/full-model promotion gates. |
| `HANDOVER_SM86_EXL3_GEMV_2026-07-13.md` | Next-session plan for profiling and optimizing the low-throughput batch-1 routed-expert EXL3 GEMV on RTX 3090, with `ncu`, correctness, component-speed, and 64k sparse promotion gates. |
| `PLAN_INTER_REQUEST_PIPELINE_DECODE_2026-07-15.md` | Proposed B4-first inter-request decode wavefront: stable request/indexer slots, eight-stage workers, cuda:0 epilog return, two-prompt speed/quality gates, memory stop rules, and batch-aware 48-GiB RAM-L2 compatibility. |
| `run_3bpw_production.sh` | Production benchmark entry point for the 3.1-bpw HQ8 MUL1 model. Accepts `--length` through 256,000, uses the Q8 production cache, sanitizes inherited GLM/EXL3 flags, and selects the validated fast profile. |
| `UNIFIED_PRODUCTION_PRESET_PLAN_2026-07-12.md` | Unified 3.0-bpw preset design, validation matrix, failures, and final handoff. |

## Current status

- **2026-07-21 full-model native TP2x4: CORRECT / NO-GO.** The latest native
  backend and exact `47/11/10/10` four-pair placement produced **373.5 prefill
  / 15.64 decode tok/s** at 16k, versus the same-model layer-split reference of
  **1,399.5 / 27.29 tok/s**. ExLlamaV3 executes four TP groups serially, cannot
  use its outer decode graph or wavefront prefill, and performs 156
  CPU-assisted all-reduces per token. Do not retry placement or environment
  sweeps; see `NATIVE_TP2X4_VS_VLLM_ANALYSIS_2026-07-21.md` for the evidence
  and structural reopening criteria.

- **2026-07-14 3.1bpw Q8 256k performance profile:** the main Gallama
  `glm-5.2` entry now serves up to 256,000 tokens with a 256,256-slot Q8 cache
  while retaining b12x latent/extend, sparse gather, captured Torch top-k,
  raw-BC outer segment graphs, coalesced graph state, asynchronous boundary
  staging, BMM/FP16 decode contractions, the F7 prefill pipeline, and
  `EXL3_INT8_GEMV=1`. The exact placement is `25/23/7/5/5/5/5/3` with the
  epilog on cuda:0. A real 256,000-token gate completed at **966.8 prefill
  tok/s / 264.79s TTFT / 23.39 decode tok/s**, with coherent `unique=41`,
  `max_run=1` generation. This is 0.61 tok/s below the hoped-for 24 tok/s at
  the maximum context, but keeps the full speed stack and is materially faster
  than the separate `glm-5.2-688k` capacity-first profile. The earlier 65,536-
  token FP16 profile remains documented in the experiment log as the 25.67
  tok/s short-capacity reference.

- **2026-07-14 SM120 attention owner + SM86 MoE sidecars: NO-GO.** Real
  layer-30 MUL1 probes kept attention/routing/shared work on an RTX PRO 6000
  and overlapped routed experts on RTX 3090 sidecars. CUDA peer access is
  unavailable for these pairs. One and four sidecars lost outright. An ideal
  fixed 6+1+1 S4 split across two 3090s projected `23.068 ms`, but the
  realistic static expert-ID partition measured only `-33.769 us/layer` and
  projected **23.660 ms** versus the `23.2 ms` medium-26 gate. It remained
  finite with cosine `0.99999976`; this is a performance/placement rejection,
  not correctness. Full-model memory would require more expert shards, while
  four-way fan-out already costs about `390 us/layer`. Do not integrate the
  sidecar runtime. See `RESULT_SM120_SM86_MOE_SIDECAR_2026-07-14.md`.

- **2026-07-13 TP2 replicated-attention plan: P0 PASS, P1 NO-GO.** The corrected
  64/0 zero-head FP32 wire path passed the 32k parity/generation gate and is
  retained in commit `78f3b73`. The P1 candidate then removed all 26 attention
  reductions while preserving 32/32 sharded prefill (2985.46 tok/s), but full
  replicated q_b/QxWK/VxWV/o_proj work regressed S1 `17.887 -> 19.357 ms` and
  S4 `31.397 -> 33.148 ms`. It missed the prerequisite gate despite finite,
  parity-passing coherent output and was removed. P2-P5 were skipped because
  they depend on a surviving P1 topology. See
  `PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13.md` and the experiment log.

- **2026-07-13 TP2 medium26 verifier:** the original 32k sparse NaN was not an
  MLA/gather failure. A channel-split MoE receive rank replayed stale routing
  pointers from its batch-1 internal CUDA graph; persistent `RoutingCFG` receive
  buffers fix NCCL and native. The retained two-Pro candidate adds packed/native
  routing broadcast, b12x one-shot <=64 KiB with NCCL above, grouped S4 MoE,
  and an exact-semantics fused FP32-partial/BF16-wire kernel only for multi-row
  collectives: **3005.64 prefill tok/s**, **55.91 S1 tok/s**, **31.397 ms S4**,
  finite parity-passing generation. The routing and collective changes are TP-
  only, but grouped small-row MoE is general. With the same grouped settings,
  single-card LS reaches **67.71 S1 tok/s / 24.437 ms S4**. TP2 is currently
  28.5% higher latency at S4, so the active target is TP attention/orchestration;
  the b12x fused wire itself remains a measured 3.6% TP2 S4 improvement.

- **2026-07-13 full 3.0bpw TP2+LS 32k smoke:** the repaired stack now loads and
  generates coherently across the complete 78-layer checkpoint. Pipeline-off
  results are **319.00 prefill tok/s / 102.721 s TTFT**, **17.54 S1 tok/s**, and
  **100.890 ms S4** (`unique=17`, max run 1). All 96 b12x reductions consume
  only `2-4 ms/rank`; full-model decode is limited by TP attention/orchestration
  and the sequential LS tail. The wavefront prefill scheduler is currently LS-
  only; TP-stage support must be implemented before a real pipeline A/B.

- **2026-07-12 historical 3.0-bpw unified production preset:**
  `bash GLM/run_3bpw_production.sh --length <tokens>`. It supports 1..131,072,
  fails closed above 128k, and internally selects the fastest validated short,
  32k sparse, exact-64k graph, or paged-cache long graph profile. Current
  coherent anchors are 16k `1358.8/22.65`, 32k `1625.0/21.18`, 64k
  `1662.2/28.80`, and 128k `1264.6/26.18` prefill/decode tok/s. Only these
  fastest production profiles matter; do not spend runs on slower fallback or
  diagnostic combinations unless repairing a production failure. See
  `AGENTS.md` and `UNIFIED_PRODUCTION_PRESET_PLAN_2026-07-12.md`.
- **Phase**: long-context scaling (64k → 128k). The latent MLA path + DSA
  sparse attention are the production stack: b12x sparse extend prefill on
  SM120 layers, torch per-query-gather sparse prefill on the non-SM120 tail
  (`GLM_DSA_PREFILL_GATHER=1`), BF16 gather decode (`GLM_DSA_GATHER=1`) with a
  length-aware dense/gather switch (`GLM_DSA_GATHER_MIN_CTX`). The prefill
  indexer streams its top-k with bounded memory (`GLM_IDX_PREFILL_KEY_TILE`),
  which is what makes 64k+ fit on the 24-32 GB cards. See `AGENTS.md`
  fast-iterate section for the current best numbers + exact env/commands.
- **2026-07-03**: found+fixed the indexer scalar-positions bug that silently
  corrupted ALL chunked sparse prefill (worse at larger chunks) — see the
  experiment log entry; chunk>512 numbers logged before the fix are
  quality-tainted.
- **2026-07-11**: promoted the corrected F7 prefill pipeline through 64k. The
  boundary-source and per-sequence indexer-graph lifetime bugs are fixed;
  production uses `GLM_PREFILL_PIPELINE=1`, pipeline graphs off at 64k, and
  per-segment completion sync on (now the enabled-pipeline default). The 64k
  reference is 1311.4 prefill / 22.88 decode tok/s with teacher parity and
  coherent identical-loop A/B generation. The older 3.0-bpw unified preset had
  a separate 128k validation, but that does not promote the current production
  quant. Keep 128k and multi-TP unpromoted.
- **2026-07-11–13 3.0bpw MUL1 64k optimization pass**: the pinned 8-GPU sparse
  baseline improved from 1639.1 prefill / 19.67 decode through the R1 graph result
  (1660.3 / 28.42) to the promoted R2 placement result **1651.6 prefill / 28.69
  decode tok/s**, then to a confirmed **1696.8 prefill / 29.50 decode tok/s**
  with coalesced graph-state updates and asynchronous boundary staging. The
  latter used the same R2 placement and coherent generation; the experimental
  `pro27_24` placement was explicitly not promoted. The promoted stack adds the
  corrected outer segment graph, captured Torch top-k, raw BC capture, and a
  fixed-capacity contiguous gather source to the mirror/packed-indexer/BMM
  stack, moves final norm + lm_head from the tail 3090 to cuda:0 RTX PRO 6000,
  coalesces per-layer graph-state fills, and removes blocking boundary-copy syncs.
  R1 beat the same-session eager control by **38.3%** in decode; R2 then saved another
  ~0.41 ms/token versus a same-session tail-epilog control. The stack passed
  a 259-token natural-text gate (`unique=123`, `max_run=1`), and completed five
  fresh processes without corruption. The 2026-07-13 confirmation retained the
  same stream (`unique=41`, `max_run=1`). Run `GLM/run_3bpw_64k_baseline.sh`;
  it now defaults `GLM_DECODE_SEGMENT_STATE_COALESCED=1` and
  `GLM_SEG_ASYNC_STAGE=1`, each rollbackable with `=0`. The historical unified
  launcher remains available, while this baseline script is the context-specific
  reproducer.
  `GLM/run_3bpw_64k_eager.sh` disables outer graphs, while
  `GLM_64K_PLACEMENT_YAML=GLM/glm5_2_placement_8gpu_3bpw_64k_epilog_cuda7.yaml`
  rolls back only R2 placement. 64k D2 MTP remains unpromoted. The
  matched-MUL1/FP16-fusion draft overlay passed acceptance (WikiText median
  T=2.604; code 2.658), but Phase C's direct and split verifier graphs failed
  quality/acceptance-speed gates. Phase D cached speculative-rewind callbacks,
  cutting host accept `12.8 -> 0.6 ms/window`; the final 64k candidate was still
  only **331.8 prefill / 23.10 decode tok/s**, T=2.402, coherent, versus a
  same-session graphed control **1567.7 / 25.84** and the promoted 28.42+ bar.
  No Phase-E promotion; reopen only for a materially new verifier-forward lever
  or cheaper draft head. R3 compressed absorption weights are closed:
  FP8 fails on SM86 and an INT8 follow-up projects only ~0.20 ms/token for the
  best hybrid, below its 0.6 ms gate. See `experiment_result.md` and
  `PROFILE_DECODE_64K_3BPW_2026-07-11.md`.
- **2026-07-12 32k MTP depth sweep**: eager generic verify with the FP16-fusion
  overlay produced coherent wins on natural text and local Python code. With
  default dispatch D2 led D1 and reached 19.53 natural / **28.09 code tok/s**;
  default D3 was slow because S=4 crossed into fused-batch MoE. Setting the
  existing `EXL_BSM_F_THRESHOLD=5` kept S=4 on grouped GEMV and made D3 the
  best observed point: **25.53 vs 18.22** natural (`+40.2%`) and **29.28 vs
  19.29** code (`+51.8%`), at ~100 ms/window. These are 128-token candidate
  runs, not a 64k or production promotion; acceptance remains branch-sensitive.
  Gallama now has one `glm-5.2-mtp-32k` experiment profile: change
  `num_draft_tokens` between 2/3, or comment its two marked MTP toggle lines
  for the matched non-MTP baseline.
  An exact partial verifier graph was proven but lost to eager and was removed.
- **2026-07-13 full-segment S=4 verifier graph: exact but NO-GO.** The complete
  one-range-per-device graph included all full/shared indexers, fixed-width
  score/top-k, sparse attention, cache writes, and grouped MoE. The 4k hard gate
  passed exactly for capture and pure replay (2,056 tensors + 3,144 values), and
  the 4k window improved `96.0 -> 89.0 ms`. The decisive 32k natural-text gate
  failed: eager D3 `1659.7 prefill / 26.91 decode`, T=2.865,
  `106.5 ms/window`; graph D3 `1656.0 / 21.68`, T=2.406,
  `110.9 ms/window`, coherent. This meets the plan's permanent kill condition:
  exact, debug-off, one-range-per-device graph slower than eager. No 64k Gate E;
  retain eager MTP at 32k and reopen only for a cheaper verifier/draft head or
  different homogeneous topology. See
  `PLAN_MTP_FULL_SEGMENT_VERIFY_GRAPH_2026-07-12.md` and the experiment log.
- **2026-07-13 native b12x MTP verifier: NO-GO in component preflight.** The
  multirow decode MLA API was numerically excellent but only projected about
  `0.14 ms/window` saving, versus the plan's `4 ms` component gate. The fused
  paged FP8 DSA indexer was slower than the current S-row score+top-k even before
  mirror-write overhead (`0.1743` vs `0.0928 ms/call`) and missed the initial
  selector-overlap bar. The combined projection is a slowdown, so runtime
  integration and full-model gates were correctly skipped and no experimental
  flags/cache branches remain. Reusable probes are
  `probe_mtp_b12x_native_{mla,indexer}_s4.py`; see the plan outcome and
  experiment log. Retain eager MTP D3 at 32k; reopen only for a materially new
  verifier-forward lever or cheaper draft head.
- **2026-07-13 fixed-S=4 EXL3 MoE verifier: NO-GO at Gate 0.** The exact 32k
  D3 profile measured the entire transformer MLP stack at only `18.569
  ms/window`, including `2.664` routing, `3.925` shared experts, and `1.135`
  MLP norms. Routed experts plus the three dense MLPs are therefore bounded by
  `10.845 ms/window`; even eliminating every MLP operation cannot meet the
  required `25 ms/window` saving. No CUDA kernel/capture work was attempted.
  Native FP4 was excluded. Retain the grouped-GEMV eager D3 path and close this
  lever; see `PLAN_MTP_S4_EXL3_DIRECT_ROUTE_MOE_2026-07-13.md` and
  `run_mtp_s4_moe_profile_32k.sh`.
- **2026-07-13 Lever-D grouped-MoE locality: NO-GO after the prescribed
  microbench.** Real MUL1 same-matrix scaling funded a bounded test, and a 32k
  D3 trace found 28.42% within-window duplicate routes. However, routing the
  real K=5 shared/dense path through grouped GEMV slowed the 4k profiled window
  (`95.66 -> 106.71 ms`), because production already uses a faster per-linear
  path. On the only architecture helped by expert-major locality (SM86), the
  realistic 23-unique/9-duplicate route shape had a zero-overhead ceiling of
  only 0.98 ms/window across all 17 3090 layers, below the 2-4 ms funding bar
  before sort/permutation/reduction overhead. All runtime candidates were
  removed; retain only the probes and route-collision profiler. See
  `PLAN_MTP_WINNING_2026-07-13.md` §13.
- **2026-07-13 SM86 routed-GEMV first session: profiled, no promotion.** NCU on
  the production layer-30 top-8 gate measured 43.46% DRAM versus 78.3% SM
  compute, 91.7% occupancy, and dominant integer/dequant work, rejecting the
  simple DRAM-saturation diagnosis. An SM86-only conditional-wrap candidate was
  2.6% slower and removed; the existing residual-int8 multi-matrix path was
  2.29x slower because it serializes experts through a cooperative grid. The
  generic SM86 routed correctness probe was repaired and passes; baseline
  runtime was restored. No candidate met the 5% component bar, so the 64k gate
  was skipped and 1696.8 prefill / 29.50 decode remains promoted. See
  `HANDOVER_SM86_EXL3_GEMV_2026-07-13.md` section 0.
- **2026-07-13 S=8 verifier modernization: V1/V2 PASS.** The eager generic
  verifier now defaults to 128 grouped-MoE slots (rollback
  `GLM_MTP_VERIFY_MOE_TEMP_ROWS=32`) and splits S=6..10 fused indexer scoring
  into two <=5-row launches. The decisive same-process 32k S8 gate measured
  `168.301 -> 152.373 -> 122.777 ms` for ungrouped+legacy,
  grouped+legacy, and grouped+fused respectively: V1 saved 15.928 ms and V2
  29.596 ms, with exact grouped/ungrouped logits and exact component top-2048
  sets on SM120/89/86. A coherent D7 integration measured 1679.7 prefill /
  14.07 decode tok/s, 131.0 ms/window, T=1.844; it validates S8 but does not
  promote D7 MTP (31% below its control). The code default threshold-4 path
  was measured separately because the original plan incorrectly assumed S8
  fell to per-slot MoE. See `PLAN_VERIFIER_COST_DOWN_2026-07-13.md`.
- **2026-07-13 adaptive generic-MTP depth: NO-GO.** The 64k draft-Q8 D2 gate
  measured a coherent target-only control at 1620.2 prefill / 27.10 decode
  tok/s, but the adaptive arm reached only 1628.6 / 9.27 (-65.8%). It did fall
  D2 -> D1 -> off as intended; the blocker was the safe upward re-probe, whose
  32-row MTP draft-cache backfill cost 3.495 seconds. The candidate exceeded
  its >2% kill threshold, the conditional 32k code gate was skipped, and all
  adaptive runtime code was removed. Reopen only for a materially cheaper
  cache-only draft-state update. Continue the DSpark implementation track.
- **2026-07-13 DSpark Phase 1 output head: PASS.** The raw checkpoint-owned
  BF16 lm head, Markov matrices, and confidence head now have an explicit ExL
  loader/sampler and a compact real-weight fixture. All seven proposal IDs and
  base/biased/confidence outputs matched pinned official Speculators exactly;
  the vLLM-style Markov algebra was bit-exact and focused tests passed 20/20.
  This is not an acceptance or performance result.
- **2026-07-13 DSpark Phase 2 runtime integration: PASS.** `DSparkModel` now
  reuses the DFlash five-layer backbone, target-state projection, paged cache,
  GLM S=2..8 target verifier, rewind, and accepted-prefix path. Its owned
  embedding creates the bonus-anchor plus seven-mask block; the owned output
  head returns explicit tokens/confidence/lengths. Fixed/shadow verify all
  seven, single-request dynamic mode may crop only the suffix, and dynamic is
  locked behind a provenance-bearing policy artifact. Focused DFlash/DSpark,
  rewind, MTP, and verifier tests passed 96/96. This result itself is CPU/static;
  the subsequent BF16 backbone/tap gate is recorded below.
- **2026-07-13 DSpark Phase 3 BF16 runtime smoke: PASS.** The raw BF16 draft
  loaded beside the exact eight-GPU production 3.0bpw MUL1 target. The shifted
  export map `[7,22,38,54,69]` matched a direct vLLM projection reference at
  `0.001953` max absolute error versus `1.8003` for the deliberately wrong map;
  official Speculators output-head and vLLM Markov parity remained exact. Two
  sequential real generator requests were finite, coherent, cache-continuous,
  and exercised partial acceptance. This was a short correctness smoke with no
  throughput claim. Phase 4 is the single 8-bit MUL1 conversion; 32k fixed-depth
  shadow calibration follows only after that artifact passes validation.
- **2026-07-13 DSpark Phase 4 quantized runtime: PASS.** The frozen 4.6-GiB
  artifact has 175 tensors and exactly 37 8-bit MUL1 linears while retaining
  embedding, Markov, confidence, and norm tensors in BF16. Identical-state
  raw/quant checks matched 7/7 proposals and all base/biased top-1 choices;
  top-32 overlap stayed >=0.96875 and confidence max drift <=0.00153. The
  quantized draft plus its 33,024-token FP16 cache fits beside the exact
  production target with 11.83 GiB free on cuda:0. Two real requests were
  coherent, finite at semantic boundaries, cache-continuous, and exercised
  partial acceptance.
- **2026-07-13 DSpark Phase 5: NO-GO; dynamic phase skipped.** The exact
  post-export-lifetime-fix 32k gate measured target-only `368.2 prefill /
  20.72 decode tok/s` versus fixed-D7 DSpark `370.5 / 7.90` (-61.9%), with
  coherent generation, p1 `0.017`, p2..p7 zero, and T `1.017`. The single 8k
  control also collapsed (`23.88 -> 8.26`, -65.4%, T `1.034`). A full raw
  ExL-versus-native-Speculators BF16 backbone audit matched all seven proposal
  IDs at both 256 and 8192 tokens, with final-state cosine at least 0.999944 and
  confidence drift at most 0.00222. This rules out vLLM/ExL port semantics and
  32k context alone; the FP8-trained checkpoint is incompatible with the
  production 3.0bpw target distribution. Even oracle K=1 cannot fit the 32k
  break-even budget, so no confidence policy/cost artifact or Phase-6 dynamic
  A/B was run. Reopen only for a checkpoint trained against the production
  target or a materially closer representation.
- Work is on branch `glm5.2-phase1` in worktree `work/exllamav3-glm5.2`.
  Historical phase records: `HANDOVER_phase_2.2_latent.md`,
  `HANDOVER_phase_2.1_step5.md`, `phase_2.1.md`, `phase_1_minimodel_quant.md`.

## Key model paths

- Full BF16 model: `/home/remichu/gallama/models/GLM-5.2-Full`
- Full 2.25bpw EXL3 quant (validated): `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw`
- Production 3.1bpw HQ8 MUL1 EXL3 quant: `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8`
- Minimodel (Phase 1): `/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer`
- Minimodel EXL3 3bpw (Phase 1): `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer`

## References (read-only)

- vLLM: `/mnt/nvme2n1/gallama2/minimaxm3/vllm` (MLA in `deepseek_v2.py`, `glm4_moe_lite.py`)
- llama.cpp: `/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp` (`src/models/glm-dsa.cpp`, `src/llama-kv-cache-dsa.*`, MLA in `src/llama-graph.cpp`)
- b12x kernels (SM120): `/mnt/nvme2n1/gallama2/minimaxm3/b12x` (MLA `b12x/attention/mla/`, DSA indexer `b12x/attention/indexer/`)
- RTX 6000 Pro community wiki: `/mnt/nvme2n1/gallama2/minimaxm3/rtx6kpro` (`models/glm5.md`, `models/glm5.1/`)
