# Project Agent Instructions

This repository is an iterative MiniMax-M3 ExLlamaV3 optimization project. Track experiments carefully so future work does not repeat failed attempts or misinterpret speed-only results.

## GLM-5.2 work is tracked separately in the `GLM/` folder

This repo now also hosts GLM-5.2 (GlmMoeDsa, 744B MoE + MLA + DSA) bring-up work alongside the MiniMax-M3 work. Keep the two efforts cleanly separated:

- **GLM-5.2 work**: all planning, findings, implementation plans, experiment tracking, and GLM-specific scripts live under **`GLM/`**. Read `GLM/README.md` first for orientation. Update `GLM/experiment_result.md` for GLM runs.
- **MiniMax-M3 work**: continues to use the repo-root files (`experiment_result.md`, `exllamav3/architecture/minimax_m3.py`, root-level scripts and HANDOVERs). Do not mix GLM results into the root `experiment_result.md`.
- Shared infrastructure (the `exllamav3/` package, conversion pipeline, modules, TP/PP layer-split code) is common to both projects. New GLM architecture code goes in `exllamav3/architecture/glm5_moe_dsa.py` (new), reusing existing modules rather than forking them.

## GLM-5.2 production quant default: 3.1bpw HQ8 MUL1

As of 2026-07-14, the **GLM-5.2 3.1bpw HQ8 MUL1 quant is the production 3bpw variant**. Use `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8`; the preceding `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1` repository was deleted after standalone materialization and an exact 688-Ki Q8 cache load/warm gate. The 3.1 quant keeps 3.0bpw routed experts/indexers/head but raises target attention, shared experts, and dense layers 0-2 to the 4.09bpw quant's forced 8-bit tensors. At +7.372 GiB it improved BF16 top-1 agreement from `88.19%` to `90.19%` and KLD from `0.14699/0.17958` to `0.10749/0.12126`. The main Gallama `glm-5.2` profile is performance-first: exact cache-balanced 64k placement `26/23/6/5/4/5/4/5`, FP16 paged plus contiguous latent cache, b12x/outer graphs/captured top-k/coalesced-state/async-stage/F7 pipeline, `65536` maximum sequence length, and `86016` cache slots. Its fresh 64k gate measured `1613.2` prefill tok/s, `40.62s` TTFT, and `25.67` decode tok/s with coherent generation; `90112` slots OOMed on cuda:0 during real b12x prefill. The prior plain-3.0 `29.50` decode tok/s is historical and does not transfer to the larger HQ8 quant. The separate maximum-capacity profile remains `704512` Q8 slots with selective EP; use `688128` slots when startup headroom is preferred. Keep `EXL3_INT8_GEMV=1` enabled unless explicitly doing an A/B.

## Unified GLM production entry point: fastest validated profiles only

Use one public benchmark command for the performance-first production 3.1-bpw HQ8 MUL1 model:

```bash
bash GLM/run_3bpw_production.sh --length <tokens>
```

The supported production-benchmark range is **1 through 65,536 tokens**.
Requests above 65,536 fail closed; use the separate Gallama Q8 capacity profile
for larger caches. Use `--print-config` to audit routing without loading the
model. Do not manually set GLM performance flags for a production run; the
launcher clears inherited `GLM_*`/`EXL3_*` state and prints the resolved model,
GPU map, exact YAML, cache, graph policy, pipeline policy, tiles, and flags.

**Only the fastest correctness-validated production profiles matter.** Do not
spend runtime benchmarking slower fallback, eager, diagnostic, dense-control,
or broad flag combinations that Meo will not use. Such runs are allowed only
when needed to isolate or repair a failure in the fastest production path.
Once the fastest candidate passes capacity, both throughput columns, and
coherent generation, stop the sweep and promote it through the unified
launcher. Diagnostic overrides must use `--diagnostic-override NAME=VALUE` and
are explicitly not production results.

The launcher owns these internal routes; users select only `--length`:

| requested length | profile | exact placement | key policy |
|---|---|---|---|
| `< 32768` | `short_fast` | `glm5_2_placement_8gpu_3p1_64k_cache_balanced.yaml` | corrected pipeline on; outer graph off; dense/cache-only decode until the live 32k switch |
| `32768..65535` | `sparse_32k_fast` | same cache-balanced YAML | corrected pipeline on; fresh-indexer sparse gather; outer graph off |
| `65536` | `sparse_graph_exact_64k` | same cache-balanced YAML | validated contiguous-cache + captured Torch top-k + BC outer graph contract |

Validated completed-rig anchors for this launcher (production 3.0-bpw MUL1,
both throughput columns and coherent generation):

| context | prefill tok/s | TTFT | decode tok/s | timed decode wall | quality |
|---|---:|---:|---:|---:|---|
| 16k | 1358.8 | 12.058 s | 22.65 | 2.075 s / 47 tokens | unique=41/51, max_run=1 |
| 32k | 1625.0 | 20.164 s | 21.18 | 2.219 s / 47 tokens | unique=41/51, max_run=1 |
| 64k | 1662.2 | 39.426 s | 28.80 | 1.632 s / 47 tokens | unique=41/51, max_run=1; three fresh graph processes + 259-token natural gate passed |
| 128k | 1264.6 | 103.650 s | 26.18 | 1.795 s / 47 tokens | unique=41/51, max_run=1; 259-token natural gate passed |

The 128k prefill pipeline is mandatory: the coherent pipeline-off fallback was
only 252.8 prefill tok/s (518.4 s TTFT). The exact 128k production placement is
`26/24/6/5/4/4/5/4 + epilog cuda:0`; broader rebalances either OOMed under
wavefront buffering or produced repeated `!` output. The long outer graph uses
the same graph-safe captured Torch top-k and raw BC contract validated at 64k;
the 256-token WikiText gate passed at 25.20 decode tok/s, `unique=114/259`, and
`max_run=1`. See
`GLM/UNIFIED_PRODUCTION_PRESET_PLAN_2026-07-12.md` and the final entries in
`GLM/experiment_result.md`.

Production implementation commits are `2cac477` (resolver), `eb7fad3`
(validated profiles/adoption), and `892b5c5` (128k graph promotion). To remove
the unified preset entirely, revert them newest first:

```bash
git revert 892b5c5
git revert eb7fad3
git revert 2cac477
```

That is a source rollback, not an alternate production configuration; after
rollback the unified launcher is no longer the supported entry point.

## GLM optimization priority: sparse/high-context first

Meo's primary GLM usage is high-context inference, where the sparse stack is the
real production target. For GLM optimization and evaluation, **focus on sparse
prefill/decode first**:

- Default new performance work, correctness gates, profiling, and fast-iterate
  benchmarks to the production sparse/high-context stack (`--sparse_only`,
  `GLM_DSA_SPARSE=1`, `GLM_DSA_PREFILL_GATHER=1`, `GLM_DSA_GATHER=1`) unless the
  user explicitly asks for dense.
- Do not spend time optimizing dense-only decode or dense prefill as the main
  path just because it wins at short context. Dense is only a diagnostic/control,
  a short-context fallback below `GLM_DSA_GATHER_MIN_CTX`, or an explicit A/B.
- When a tradeoff exists, prefer changes that improve 32k+ sparse behavior
  (prefill fit/TTFT, sparse decode throughput, MTP sparse verify, cache memory,
  and coherent long-context generation) over changes that only improve dense
  8k/16k results.
- A speed result is not useful unless it is measured on the sparse target and
  includes coherent generation quality. Dense-only wins do not supersede sparse
  baselines for this project unless the user explicitly changes the objective.

## GLM MTP status: PROMOTED to production via draft-only-verify (2026-07-07)

The earlier "draft-cache allocation blocker" documented below was a
**misdiagnosis** (see the "GLM target prefill MoE nondeterminism is ACCEPTED
for production" section and `GLM/MTP_TARGET_ALLOCATOR_ISSUE_2026-07-07.md`
RESOLUTION). As of 2026-07-07, GLM MTP is **promoted to the production default**
via the **draft-only-verify** path (`iterate_mtp_draft_only_verify_gen`):

- `mtp_force_reject` cap is now `False`; `default_draft_size=1`. The generator
  runs draft-only-verify by default for any GLM MTP draft model — no env flag
  needed. Escape hatches: `GLM_MTP_DRAFT_ONLY_VERIFY=0` (disable → force-reject)
  and `GLM_MTP_FORCE_REJECT=1` (explicit diagnostic force-reject).
- The legacy generic `[current, draft...]` seqlen>1 verifier window for GLM is
  unsafe unless it is explicitly routed through the decode-like extend path.
  Keep draft-only-verify as the production default. Experimental generic verify
  is allowed only with `GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1`, which
  mirrors decode policy: dense/cache-only below `GLM_DSA_GATHER_MIN_CTX`, b12x
  sparse extend at/above it. Do not use the old TV-special scalar/BMM path as a
  correctness or speed baseline except for A/B diagnostics.
- **MTP speed conclusion (2026-07-09): not promoted.** The final clean 32k
  sparse generic-verify D2 gate completed coherently but lost to same-session
  non-MTP sparse decode: baseline `1503.1` prefill tok/s / `24.36` decode tok/s
  vs MTP D2 `1513.5` prefill tok/s / `20.66` decode tok/s, acc_rate `0.532`
  (`-15.2%` decode). Later same-day grouped small-S MoE batching
  (`GLM_MTP_VERIFY_MOE_BATCH=1`, commit `8d55676`) improved the experimental MTP
  candidate baseline: 3-run 32k median `1510.4` prefill tok/s / `24.29` decode
  tok/s, acc_rate `0.643`, versus same-env non-MTP median `1463.8` / `22.49`.
  This is an MTP-specific baseline, **not a production promotion**. The former
  `25.49` comparison bar is now superseded because it used removed cross-token
  indexer AM2; any future MTP speed decision needs a fresh native-schedule A/B.
  Do not spend more time trying to promote MTP for speed
  unless there is a materially new lever: a cheaper draft head, a safe faster
  multi-token verifier graph, or an acceptance-improving change. MTP remains
  production-safe through draft-only-verify, but it is not a production speed win
  on the current full-MoE draft head.
  **Update 2026-07-11 23:35 +08:** the materially new acceptance lever arrived.
  A draft-only overlay now combines the production 3.0bpw MUL1 layer-78 block
  with FP16 `eh_proj` and BF16 fusion norms. Three fresh 64k WikiText runs gave
  median **T=2.604** (pooled 2.587/595 windows); three local-Python code runs
  gave median **T=2.658** (pooled 2.672/576 windows). All six MTP streams were
  coherent and beat their same-process eager controls by 17.8–26.7% decode,
  but remain below the promoted 29.50 tok/s graphed production bar. This passes
  the predeclared Phase-B acceptance gate and funds Phase C's repaired sparse
  verify-window graph. It does **not** promote generic MTP to production yet.
  See `GLM/RECOMMENDATION_MTP_D2_SPEED_WIN_2026-07-11.md` and the experiment log.
  **Final update 2026-07-12 00:42 +08: Phase C/D completed, NO-GO.** The repaired
  direct graph corrupted 4k quality; the per-full-layer split fallback restored
  coherence but its best front-only candidate lost acceptance and speed at 32k
  (eager T `2.244`, `109.1 ms/window` vs graph T `2.020`, `116.1 ms/window`).
  Phase D found a valid host optimization: caching speculative-rewind callbacks
  cut accept bookkeeping from `12.8` to `0.6 ms/window`. Even so, the final 64k
  optimized eager D2 gate was **331.8 prefill tok/s / 23.10 decode tok/s**, T
  `2.402`, coherent, versus a same-session graphed control **1567.7 / 25.84**
  without the optional contiguous duplicate cache and the promoted **28.42**
  bar. The exact production-contiguous + matched-MTP memory shape OOMed. Do not
  run Phase-E promotion or continue graph-coverage tuning. Reopen only for a
  materially new verifier-forward lever or cheaper draft head.
  **Update 2026-07-13 12:57 +08: adaptive generic-MTP depth is also NO-GO.**
  The exact 64k draft-Q8 D2 gate measured a coherent target-only control at
  `1620.2` prefill / `27.10` decode tok/s versus adaptive at `1628.6` / `9.27`
  (`-65.8%` decode). The controller reached depth zero (off/D1/D2 counts
  `44/4/11`), but the safe D1 re-probe needed a 32-row draft-cache backfill that
  cost `3494.7 ms`. This exceeded the predeclared `>2%` kill threshold, so the
  32k code gate was skipped and the experimental runtime was removed. Do not
  retry depth-zero/re-entry without a materially cheaper cache-only draft-state
  update; continue with the DSpark track.
- Depth (`num_draft_tokens`) is the caller's choice; the path is
  depth-agnostic. `GLM/bench_step3_decode_vs_ctx.py --mtp [--num_draft_tokens N]`
  benchmarks it (prefill+decode+acceptance+quality in one run).
- **Prefill: use `GLM_MTP_PREFILL_PIPELINE=1` (PROMOTED 2026-07-09).** Without it,
  GLM MTP prompt prefill is blocked from the F7 wavefront pipeline and runs the
  slow sequential per-chunk loop (~625 tok/s @16k vs ~1500 with the pipeline).
  The flag lets MTP route its target prompt prefill through the wavefront
  pipeline (the dominant TTFT cost is the target forward, not the draft head).
  Validated 16k (1501 tok/s) and 32k (1503 tok/s), both coherent, both beating
  the non-MTP baseline. **Requirements:** it is an allowance gate that still
  needs the master `GLM_PREFILL_PIPELINE=1`, AND it **requires
  `GLM_PREFILL_PIPELINE_GRAPH=1`** — combining it with `GLM_PREFILL_PIPELINE_GRAPH=0`
  segfaults at prefill start (MoE `.tolist()` in a segment worker thread); a clean
  non-MTP run works at either graph setting, so the segfault is specific to the
  MTP-capture eager-final-segment path. Use the production **draft-only-verify**
  decode path (the generic/TV verify path hits a device-side assert at ctx >=
  `GLM_DSA_GATHER_MIN_CTX`). 64k/128k MTP remain N/A: the newly promoted 64k
  base pipeline uses `GLM_PREFILL_PIPELINE_GRAPH=0`, while MTP capture still
  requires the graph-on path. See the 2026-07-09
  `GLM/experiment_result.md` entry and `GLM/MTP_PREFILL_PIPELINE_DESIGN_2026-07-09.md`.

**Speed reality (2026-07-07 16k benchmark):** at depth-1 on the full-MoE draft
head, MTP is a **net SLOWDOWN, not a speedup**: 12.93 tok/s vs 23.21 baseline
(-44%), acc_rate 1.000 on padded text (0.615 on natural text), coherent
generation. Two inherent reasons: (1) draft-only-verify does a full target
forward per accepted draft token (no multi-draft-per-forward amortization, since
the generic window is unsafe); (2) the GLM draft head is a full MoE block,
nearly as expensive as a target layer. See the 2026-07-07 experiment entry.
Depth>1 may amortize better; measure before claiming a speedup. A real speedup
needs either a safe seqlen>1 GLM decode verifier or a much cheaper draft head.

The historical probe results below are retained for reference but the
"keep `mtp_force_reject=True`" conclusion is superseded.

Known probe results from `GLM/probe_mtp_cache_mutation.py` (historical; these
flips are the accepted target prefill MoE nondeterminism, NOT an MTP bug):

- Clean: no MTP -> target `334 -> 61789`.
- Clean: MTP constructed, no draft cache -> target `334 -> 61789`.
- Clean: MTP loaded, no draft cache -> target `334 -> 61789`.
- Clean: MTP loaded, draft cache allocated only after target token0 -> target `334 -> 61789`.
- Bad: MTP constructed/loaded with draft cache allocated before target prefix/load -> target can flip to `334 -> 3851`.
- Bad: MTP loaded with draft cache allocated after target model load but before prefix -> target can shift to `14364 -> 26582`.

## GLM cached-vs-recompute EXL3 drift policy

Do **not** spend more time chasing exact final-logit equality between GLM EXL3
full-prefix no-cache recompute and prefill+single-token cached decode unless
there is a new generated-token/top-k failure. The 2026-07-06 investigation
bounded this drift:

- RoPE position/sin/cos plumbing is correct.
- Paged latent cache write/read is exact.
- `kv_a_proj_with_mqa` has real packed EXL3 shape-dependent drift, and targeted
  reconstruct/HGEMM fixes that local boundary, but final logits still differ.
- Q-side projections are bounded: `q_a_proj`, q-norm, `q_b_proj`,
  `q_nope_pre_abs`, and `q_rope` match exactly after `kv_a` reconstruct.
- `o_proj` is not the main culprit; forcing `o_proj` reconstruct does not fix
  final logits.
- `GLM_MLA_DECODE_EINSUM_FP16=1` adds small local precision drift; disabling it
  reduces local deltas but does not solve final-logit drift.
- Remaining differences are small mixed-precision/path-order effects around
  layer-0 attention output, then RMSNorm/MLP/later-layer amplification.

Validation policy for GLM cached-vs-recompute EXL3 paths:

- Do not require exact final-logit equality as a correctness gate.
- Gate on same argmax/generated token, top-k overlap or candidate margins,
  bounded logit metrics, and non-degenerate coherent generation.
- Keep exact equality expectations only for narrow internal probes where exact
  equality is meaningful: RoPE metadata/sin/cos, cache write/read, isolated
  projection parity, and explicitly reconstructed local subgraphs.
- Do not globally force `reconstruct=True`, disable `GLM_MLA_DECODE_EINSUM_FP16`,
  or change runtime kernels solely to reduce this bounded final-logit drift.

## GLM target prefill MoE nondeterminism is ACCEPTED for production

**Decision (2026-07-07): the GLM-5.2 target prefill nondeterminism is accepted
for production. Do not gate correctness, MTP, or any other work on it.** This is
a deliberate, documented decision — not an open bug.

The GLM-5.2 **target prefill is nondeterministic across runs on identical
input**. This is inherent to the atomic MoE expert scatter, NOT an MTP bug and
NOT a DSA/indexer bug:

- The fused `ext.exl3_moe` prefill kernel scatters each routed expert's
  down-projection into the token hidden state via `atomicAdd` on fp32
  (`exllamav3/exllamav3_ext/quant/hadamard_inner.cuh`, `had_hf_r_128_d_inner`,
  lines 455-458). With `num_experts_per_tok=8` across 78 layers, the
  nondeterministic atomic add-order amplifies to a measured **~5.7-logit
  final-logit spread** on a short (29-token) prompt.
- The output buffer IS correctly zeroed (`torch.zeros_like`), so this is genuine
  atomic FP-order nondeterminism amplified by depth — not an uninitialized-buffer
  or stale-data bug.
- The bsz=1 **decode** path uses a deterministic fixed-order reduce
  (`exl3_gemv_mgemm_reduce_kernel`), so decode is bit-exact given a fixed prefill
  state (`max|logitA - logitB| = 0`). Only prefill varies.

Consequences and rules:

- **Do not** treat `334 -> 61789` vs `334 -> 3851` vs `14364 -> 26582` first-token
  flips as correctness failures. They are the target prefill's own nondeterminism
  drawing a different atomic-order result; both branches produce coherent,
  non-degenerate continuations.
- **Do not** use single-shot first-token agreement as a correctness gate. A single
  "clean" run is a lucky sample over a nondeterministic baseline. Any correctness
  comparison that flips on rerun is seeing this drift, not a regression.
- `GLM_IDX_RECONSTRUCT=wq_b` is **not** a fix for this — it is unstable in
  repeated runs. Do not rely on it as a determinism or correctness gate.
- The earlier "MTP draft-cache allocation blocker" was a **misdiagnosis**: draft-
  cache allocation only perturbs allocator state into a different atomic-order
  draw from prefill. It is a confounder, not the cause. See the RESOLUTION
  appended to `GLM/MTP_TARGET_ALLOCATOR_ISSUE_2026-07-07.md` and the 2026-07-07
  entry in `GLM/experiment_result.md`.
- Gate GLM correctness on coherent, non-degenerate generation, bounded logit
  metrics, and top-k overlap — not on exact/repeatable first-token identity.
- If exact prefill determinism is ever required for a specific use case, the fix
  is a deterministic prefill MoE path (per-expert Python loop with `index_add_`,
  or a deterministic two-pass fp32 reduce mirroring the bsz=1 decode reduce),
  gated behind an env. Do not add it speculatively — it is not needed for
  production correctness.

## Experiment tracking is mandatory

After every experiment, benchmark, correctness check, or test run, update `experiment_result.md` in this repo.

Each entry must include:

- date/time if known
- code state or relevant change being tested
- exact command or script summary
- model path and runtime mode(s)
- GPU/device settings, especially `CUDA_VISIBLE_DEVICES` and layer split / tensor-parallel settings
- cache size, prompt/prefill tokens, decode tokens, prefill chunk size, and key sparse-attention knobs
- measured **prefill AND decode** throughput and timing (see rule below)
- correctness result, including generated text symptoms if generation is bad
- conclusion: what worked, what did not, and the next likely action

Do not report a speed result as successful unless generation/correctness is also noted. For MiniMax-M3 sparse work, real greedy generation matters; repeated token output, NULs, or repeated newlines are failures even if prefill is faster.

## ALWAYS measure BOTH prefill and decode (mandatory)

Every performance/benchmark number reported in this repo must capture **both prefill and decode** throughput — never decode-only. A decode-only number hides the prefill cost, which dominates long-context usability and which changes when layer placement moves between GPUs (pipeline-parallel prefill latency = sum over all layers, so a slow tail GPU wrecks prefill far more than decode).

For each measured point record:
- **prefill tok/s** = prompt_tokens / TTFT (time to first token). Report TTFT in ms too.
- **decode tok/s** = timed decode tokens / timed decode wall (exclude warmup tokens, and exclude the b12x/CuTeDSL first-decode JIT for sparse runs).
- the prompt length, max_chunk (prefill chunk size), n_warm, n_meas, and cache size.

The decode bench (`GLM/bench_step3_decode_vs_ctx.py`) already reports both columns; do not strip the prefill column when logging. If a script only times decode, fix it before reporting.

## Golden MiniMax-M3 minimodel reference

Use the sandwich 4-layer MiniMax-M3 minimodel reference as the golden correctness source for MiniMax-M3 backend comparisons unless a newer documented fixture supersedes it.

Golden fixture:

- `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`

Associated models:

- HF/source weights: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- EXL3 weights: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`

Layer map used to build the sandwich minimodel:

```text
target layer 0 <- source layer 0
target layer 1 <- source layer 1
target layer 2 <- source layer 58
target layer 3 <- source layer 59
```

The golden fixture contains fixed input token IDs and Hugging Face dense/reference outputs for both 128-block-aligned and odd/non-divisible sequence lengths: `1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385`. It includes generated token IDs, SHA256 hashes, top-k logits, and logit stats.

For correctness work, prefer comparing against the saved exact `input_ids` and reference token/logit data rather than regenerating prompts. The generated text is nonsensical because the model is intentionally truncated, but it is non-degenerate enough to expose block-boundary/context bugs and is the current golden target.

The older first-4-layer fixture/model exists only as a smoke baseline and produced repeated token `3051`; do not treat it as the main correctness target.

## Required CUDA allocator setting

For MiniMax-M3 ExLlamaV3 load/benchmark/debug runs in this repo, use:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

This is required for reliable autosplit loading after the 2026-06-20 crash/debug session. Without it, PyTorch can reserve large unallocated CUDA segments and autosplit may fail with `RuntimeError: Insufficient VRAM in split for model and cache` even when aggregate GPU memory is sufficient. Record this env var in `experiment_result.md` entries under GPU/device settings.

## Pin exact layer placement for any reference/snapshot benchmark

Autosplit (reserve-based) placement is NOT reproducible: the layer→GPU boundary shifts with reserve, free-VRAM jitter, and which GPUs are visible. Any number that is meant to be a **reference point** (a baseline you will compare future runs against) must be loaded with an **exact-placement YAML** (`segment_topology_yaml`, pure `ls` segments pinning layer ranges to specific CUDA ordinals), not bare `reserve_per_device`. Commit the YAML next to the reference number and record the exact layer→device map in the `experiment_result.md` entry. This is mandatory so a speed delta is attributable to the code change, not to layers silently migrating onto a slower/faster GPU.

### Placement reserve/headroom tip

`--reserve` / `reserve_per_device` is **headroom to keep unused**, not memory assigned to the model. Lower reserve means the same placement is allowed to use more VRAM for weights/cache; higher reserve keeps more spare VRAM but can make a valid placement fail with `Insufficient VRAM in split for model and cache`. When a pinned YAML fails at a larger context, first check whether reserve is too conservative before moving layers. Example from GLM-5.2 2.25bpw F7 tensor_p: 32k failed with the same `27/32/9/8/2` YAML at reserve `16,16,5,2,2`, but worked quality-gated at reserve `8,8,4,1.5,2` with `GLM_PREFILL_PIPELINE_GRAPH=0`.

## Preferred GPU

Use the NVIDIA RTX PRO 6000 Blackwell Workstation Edition as the preferred GPU for MiniMax-M3 ExLlamaV3 experiments because it has the most VRAM and is expected to be the fastest available device. Verify the actual visible device name in run logs; do not rely on `CUDA_VISIBLE_DEVICES` ordinal alone.

## Commit policy

This repo is in active working mode. Always commit completed code/test/docs changes after validation so progress is trackable and not lost. It is acceptable to have many incremental commits during exploration; history can be cleaned up later when finalizing.

## Fast-iterate benchmarking rule (mandatory)

To iterate quickly, **do NOT run all configurations**. Only benchmark the single best/fastest option and compare it against the previous best result. Do not rerun dense, multiple sparse modes, different chunk sizes, etc. — one run, one comparison.

- Every code change gets one benchmark: the **fast-iterate setting** (see below),
  using the sparse/high-context target by default.
- Compare the result against the **fast-iterate target** (the previous best at that setting).
- If you beat it, update the target. If you don't, discard the change or iterate.
- Full-sweep benchmarks (all context lengths, all modes) are ONLY for reference snapshots before/after major milestones — not during iterative development.
- Do not switch the fast-iterate target to dense-only unless the user explicitly
  asks for dense work. Dense may be used as a control or short-context fallback,
  but sparse is the primary optimization objective.

### Fast-iterate setting (current target to beat)

**Target context:** 16k prefill + decode (practical target context; completes in <2 min). Use 8k for quicker smoke checks.

**GPU config:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1` maps cuda:0/1/2/3/4 to RTX PRO 6000, RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090 under the completed-rig PCI order.

**IMPORTANT (2026-07-03): the indexer scalar-positions bug (fixed in 9068239)
corrupted ALL chunked sparse prefill before the fix — any chunk>512 prefill
number logged before it (incl. the old '518 tok/s @16k chunk 2048') was
measured on corrupted prefill states and is superseded by the table below.**

**Best combined config (the long-context stack; 16k retains the 2026-07-08 completed-rig row, 32k is the 2026-07-10 native eager gate, and 64k is the 2026-07-11 corrected prefill-pipeline promotion):**

Env (base all lengths): `GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_IDX_TOPK_KERNEL=1
GLM_DECODE_SEGMENT_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`

16k promoted add-on: `GLM_F9_NONSM120_TF32=1 GLM_IDX_RECONSTRUCT=wq_b` (`wq_b` reconstruct mitigates the GLM MTP/indexer packed EXL3 small-row allocator issue and is now honored by the eager and decode-graph indexer paths).

2026-07-08 baseline sanity: `GLM_DECODE_SEGMENT_GRAPH=1` is now promoted into the production/fast-iterate env. It recovered most of the post-MTP decode drop (`24.58 -> 26.26 tok/s` at 16k, coherent generation) and likely explains why the prior promoted row was faster when an inherited shell env had this graph enabled. Keep it on for placement/speed comparisons unless explicitly doing an eager-vs-graph A/B.

2026-07-10 segmented sparse promotion: the previously skipped per-segment graph dispatch is
now production-default under the master graph flag (rollback:
`GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=0`). Full 2.25bpw no-5090 gates passed at 16k
(eager `23.49` -> graph `26.90`, coherent) and actual 32k sparse gather with fair custom
top-k (`18.32` -> `20.38`, `+11.2%`, coherent, no OOB). Outer graphs automatically use the
graph-safe custom top-k. As of 2026-07-10, target decode always computes a fresh
selection per token at every full-indexer layer; following shared-indexer layers reuse
that selection only within the same forward, matching SGLang/vLLM IndexCache. The old
cross-token `GLM_IDX_AMORTIZE` shortcut was removed. These no-5090 numbers validate behavior but do not replace the
faster completed-rig best-result rows below.

2026-07-11 64k prefill-pipeline promotion: the boundary-source lifetime bug and
the request-reuse `_idx_graph` lifetime bug are fixed. Production 64k now uses
`GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0
GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1`; segment sync is the code default when the
pipeline is enabled, and workers on different GPUs still overlap. A fresh eager
comparison gave teacher mean-NLL delta `+0.0206`, median absolute delta `0.1548`,
p95 `1.3221`, and only `0.391%` of tokens above 2-nat regression. An identical
manual decode-loop A/B across three fixtures kept every pipeline sample coherent
(distinct-4 `0.921/0.894/0.873`, max run 1) and reproduced the earlier collapse
on the sequential arm, identifying it as shared decode nondeterminism. Roll back
with `GLM_PREFILL_PIPELINE=0`; use `GLM_PREFILL_PIPELINE_SYNC_SEGMENT=0` only for
diagnostic A/Bs. 128k and multi-TP remain unvalidated.

| L | prefill tok/s | TTFT | decode tok/s | chunk | gen quality | notes |
|---|---:|---:|---:|---|---|---|
| 16384 | **1399.5** | **11.707s** | **27.29** (dense<MIN_CTX) | 2048 | unique=41 coherent | completed-rig mask `0,6,7,2,1`; reserve 16,16,5,2,2; `--tensor_p` + `GLM_PREFILL_PIPELINE=1`; `GLM_DECODE_SEGMENT_GRAPH=1` promoted (2026-07-08 sanity rerun: 1409.1 prefill / 26.26 decode, coherent); `GLM_F9_NONSM120_TF32=1`; `GLM_IDX_RECONSTRUCT=wq_b`; targeted bad-peer CPU staging `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2` |
| 32768 | **1526.1** | **21.472s** | **20.57** (gather, native per-token indexer) | 2048 | unique=40 max_run=1 coherent | completed-rig mask; exact F7 tensor_p YAML; reserve **8,8,4,1.5,2**; **`GLM_PREFILL_PIPELINE_GRAPH=0`**, `GLM_DECODE_SEGMENT_GRAPH=0`; legacy `GLM_IDX_AMORTIZE=4` deliberately set but ignored (2026-07-10 parity gate) |
| 65536 | **1311.4** | **49.974s** | **22.88** (gather, native per-token indexer) | 2048 | pipeline A/B coherent on 3/3 fixtures; max_run=1 | completed-rig mask; exact F7 tensor_p YAML; reserve `8,8,4,1.5,2`; promoted corrected pipeline with graph off + segment sync; `GLM_DECODE_SEGMENT_GRAPH=0` (2026-07-11) |
| 131072 | **363.2** | **360.8s** | **13.29** (gather) | 1024 | unique=29 coherent | reserve **8,8,4,1.5,2**, tiles **256/4096**, qsub **8** (see 128k entry) |

*32k quality note: the current faithful eager reference uses F7 tensor_p placement with lower reserve (`8,8,4,1.5,2`) and `GLM_PREFILL_PIPELINE_GRAPH=0`. It computes fresh top-k every token at each full-indexer layer and passed at `unique=40`, `max_run=1`. All AM2/AM4 rows are superseded even when their single-run text looked coherent: they reused stale selections across generated tokens, unlike SGLang/vLLM and the checkpoint's native layer schedule. Revalidate the completed-rig outer segment graph separately before replacing the eager decode number.

Key flags (what makes long context work):
- `GLM_IDX_PREFILL_KEY_TILE` — streaming indexer top-k, bounded memory (O(q_tile x 32 x k_tile) regardless of L). REQUIRED >=64k. OOM-retries with halved tiles.
- `GLM_DSA_PREFILL_GATHER=1` — non-SM120 tail layers do per-query gather sparse prefill (replaces the O(L^2) dense tail that OOMs and dominates TTFT at 64k+).
- `GLM_PREFILL_PIPELINE=1` — production LS wavefront prefill through 64k. Keep
  `GLM_PREFILL_PIPELINE_GRAPH=0` at 64k; per-segment completion sync defaults on
  after the 2026-07-11 correctness promotion. Roll back with the master flag.
- `GLM_DSA_GATHER_MIN_CTX=32768` — decode dense below 32k (faster), gather above (flat); safe to cross mid-generation.
- `GLM_DECODE_SEGMENT_GRAPH=1` — retained 16k production decode graph. **For 32k+ sparse gather, use `GLM_DECODE_SEGMENT_GRAPH=0` pending correctness repair:** the 2026-07-10 32k/256-token objective gate found deterministic hidden-state drift and bad generation when cuda:0/1 were graphed. The IndexCache boundary fix removes the OOB but does not make the full sparse graph quality-safe. Outer sparse graphs force graph-safe custom top-k; eager and graphed target decode both use fresh per-token selections.
- Segmented decode graphs use the validated per-layer `T/cs/active` staging by default. Shared staging is opt-in with `GLM_DECODE_SEGMENT_STATE_SHARED=1`; it was rolled back from production after flaky silent corruption with `EXL3_GEMV_BSZ1=1`.
- 128k additionally needs reserve 8,8,4,1.5,2 (pull ~2 boundary layers onto the 6000 Pros — the 24 GB cards cannot hold their pinned sets + 128k caches; runtime map differs from the pinned yaml, pin a 128k reference yaml before using 128k numbers as baselines).

**Dense-only decode reference (historical isolated measurement):** 29.74 @8k, 27.37 @16k, 21.58 @32k (`GLM_MLA_DECODE_EINSUM_FP16=1 --single_seq_contig_latent_cache`, dense prefill). The explicit single-sequence contiguous cache can now coexist with b12x sparse prefill, but remains opt-in.

**Command (fast-iterate benchmark, one run gives prefill+decode+quality):**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_IDX_TOPK_KERNEL=1 \
GLM_DECODE_SEGMENT_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only
```
ALWAYS check the `gen:` line — a speed number without coherent generation does not count (the positions bug hid behind exactly this).

**When to upgrade the target:** after any change that materially improves either number, update this section with the new best, and the full best-results table below.

## GLM-5.2 Best Results / Baselines

Current-hardware best results use the 2026-07-08 16k completed-rig F9+F7 result, the 2026-07-10 native-indexer 32k eager gate, and the 2026-07-11 corrected 64k prefill-pipeline promotion, with `CUDA_VISIBLE_DEVICES=0,6,7,2,1`. The historical 2026-06-26 tables (pre-reconfig) are preserved below for reference but are NOT comparable to current-hardware numbers.

**Summary — native target-decode numbers at a glance (`GLM_IDX_AMORTIZE` rows excluded):**

| metric | 16k | 32k | 64k | 128k |
|---|---|---|---|---|
| **prefill tok/s** (full sparse stack) | **1399.5** | **1526.1** | **1311.4** | **363** |
| **prefill TTFT** | 11.707s | 21.472s | 49.974s | 361s |
| **decode tok/s** | **27.29** | **20.57** native eager | **22.88** native eager | 13.29 |
| generation | coherent | coherent, unique=40 max_run=1 | pipeline A/B coherent 3/3, max_run=1 | coherent |

(8k historical: 691 prefill / 29.74 dense-only decode — pre-fix, chunk 512, not re-validated.)

**Decode path selection:** dense BF16 is the speed leader at ≤16k (29.7/27.4 tok/s). Native eager gather measured 20.57 at 32k, close to the 21.58 dense reference; revalidate the production segment graph before declaring the exact crossover. Keep sparse gather at high context for bounded attention work and memory. The b12x FP8 decode path (~14–17 tok/s) is superseded by gather and should only be used for multi-user serving where KV-cache memory footprint matters.

**Model:** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
**Placement:** 16k/32k/64k use `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml` with `--tensor_p` (5 LS segments over 6000Pro×2 + 5090 + 4090 + 3090). 32k/64k require lower reserve `8,8,4,1.5,2` and `GLM_PREFILL_PIPELINE_GRAPH=0`; the corrected 64k pipeline additionally keeps per-segment completion sync enabled (the default). 128k still uses the older row until re-tested.
**Env:** `exl_glm` (CUDA 13.2 / torch 2.12.1), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### Best prefill (b12x extend — the fast path)

| L | TTFT | tok/s | chunk | notes |
|---|------|-------|-------|-------|
| 4096 | **5.3s** | **773** | 512 | historical (2026-06-26) |
| 8192 | **11.9s** | **691** | 512 | historical (2026-06-26) |
| 16384 | **11.707s** | **1399.5** | 2048 | completed rig, 2026-07-07/08, mask `0,6,7,2,1`, `--tensor_p` + guarded segmented prefill pipeline (`GLM_PREFILL_PIPELINE=1`, graph guards skip unsafe segments) + production decode segment graph (`GLM_DECODE_SEGMENT_GRAPH=1`) + `GLM_F9_NONSM120_TF32=1` + `GLM_IDX_RECONSTRUCT=wq_b` + `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`; quality-gated (`unique=41`) |
| 32768 | **23.0s** | **1424** | 2048 | current hardware, 2026-07-05, F7 tensor_p segmented prefill pipeline with reserve `8,8,4,1.5,2` and `GLM_PREFILL_PIPELINE_GRAPH=0`; quality-gated (`unique=40`) |
| 65536 | **49.974s** | **1311.4** | 2048 | completed-rig corrected F7 pipeline, exact tensor_p placement, reserve `8,8,4,1.5,2`, pipeline/segment-sync on and pipeline graph/outer decode graph off; teacher parity passed and identical-loop A/B was coherent on 3/3 fixtures |

The 16k completed-rig row is the current fast-iterate reference with F7 tensor_p placement plus F2 Track B Phase 3 routed-MoE GEMV (`EXL3_GEMV_BSZ1=1`). It additionally uses F9 TF32 fallback for non-SM120 fp32 matmuls (`GLM_F9_NONSM120_TF32=1`), `GLM_IDX_RECONSTRUCT=wq_b` for the GLM MTP/indexer packed EXL3 small-row mitigation, and targeted bad-peer CPU staging (`GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`) for the logical cuda:1→cuda:2 handoff. The 32k and 64k rows are completed-rig native-indexer references; all three use segmented prefill pipeline. The 64k row uses the corrected graph-off, segment-synchronized path promoted on 2026-07-11. 128k remains the 2026-07-03 post-positions-fix reference until re-validated with the same stack.

16k env adds `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 GLM_F9_NONSM120_TF32=1 GLM_IDX_RECONSTRUCT=wq_b GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2` and reserve `16,16,5,2,2`; 32k env uses `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_DECODE_SEGMENT_GRAPH=0` and reserve `8,8,4,1.5,2`; 64k uses `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1 GLM_DECODE_SEGMENT_GRAPH=0` and reserve `8,8,4,1.5,2`; all use `--tensor_p --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`. Do not set `GLM_IDX_AMORTIZE`: it is a removed cross-token approximation, not GLM-5.2 IndexCache behavior. Keep `GLM_DECODE_SEGMENT_GRAPH=1` enabled for current production/fast-iterate 16k decode only; use eager outer dispatch at 32k+ until the sparse graph correctness issue is resolved.

### Best decode (dense BF16 — the decode speed leader at ≤16k)

| L | decode tok/s | TTFT (ms) | config |
|---|---|---|---|
| 8192 | **29.74** | 26422 | fp16 einsum + contig cache + host-cs read |
| 16384 | **27.37** | 83389 | fp16 einsum + contig cache + host-cs read |
| 32768 | **21.58** | 326970 | fp16 einsum + contig cache + host-cs read |

Env flags: `GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1` (no b12x, no sparse — pure dense BF16 latent SDPA).

Command: `GLM_MLA_DECODE_EINSUM_FP16=1 GLM/bench_step3_decode_vs_ctx.py -m <model> --lengths <L> --n_warm 4 --n_meas 64 --max_chunk 512 --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml --dense_only --single_seq_contig_latent_cache`

### Best decode (sparse BF16-gather — GLM_DSA_GATHER=1, the sparse default; wins ≥32k)

| L | decode tok/s (gather) | vs b12x FP8 | vs dense BF16 |
|---|---|---|---|
| 8192 | **22.87** | +33.8% (17.09) | 0.77x (29.74 dense wins) |
| 16384 | **22.19** | +59% (~14) | 0.81x (27.37 dense wins) |
| 32768 | **20.57** native eager | +71% (12.0) | 0.95x (21.58 dense) |
| 65536 | **22.88** native eager | **49974** | 2026-07-11 corrected F7 pipeline promotion; teacher parity passed, identical-loop pipeline A/B coherent 3/3 |

Gather replaces the slow b12x FP8 decode kernel with a BF16 gather: the DSA
indexer selects top-2048 keys, then attention gathers only those rows from the
existing BF16 latent cache (no FP8 quant tax, no b12x dequant kernel). Gated
`GLM_DSA_GATHER=1`; works with b12x ON (b12x handles prefill extend, gather
handles decode). Algebraically identical to the mask path (bit-identical at 8k;
FP-order divergence at 16k+ is expected, same class as cross-GPU FP diffs).

Gather is **fairly flat through 32k** (~20–23 tok/s with native per-token
selection); dense declines (29.7→27.4→21.6). The old 25.49 @32k and 18.92 @64k
rows used removed cross-token AM2 and are not valid native references. The
crossover must be re-established with the production segment graph; keep the
hybrid threshold at 32k pending that gate because sparse remains the memory-safe
long-context path.

Env flags: `GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 GLM_DSA_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512`

32k faithful F7 eager reference: `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_DECODE_SEGMENT_GRAPH=0 --tensor_p --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml --reserve 8,8,4,1.5,2` (20.57 decode tok/s, `unique=40 max_run=1`, coherent). The promoted 64k stack adds `GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1` (now the code default) and measures 1311.4 prefill / 22.88 decode tok/s; the rollback eager reference remains 521.8 / 20.16. The old 18.92 row used removed cross-token AM2.

Command: `GLM_DSA_GATHER=1 GLM/bench_step3_decode_vs_ctx.py -m <model> --lengths <L> --n_warm 4 --n_meas 48 --max_chunk 2048 --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml --sparse_only`

### Historical decode table (2026-06-26, pre-reconfig hardware — NOT comparable to current)

| L | decode tok/s | config |
|---|---|---|
| 4096 | **24.29** | pre-reconfig dense, no contig/fp16 optimizations |
| 8192 | **24.10** | pre-reconfig dense |
| 16384 | **22.41** | pre-reconfig dense |

These were measured before the current hardware/CUDA-visible-device reconfiguration and the sync-elimination + contig-cache + fp16-einsum + gather optimizations. Do not compare current-hardware runs against these numbers directly. The current-hardware dense decode at 8k is 29.74 tok/s (vs historical 24.10), and gather at 8k is 22.87 tok/s.

### Known bottleneck (32k): tail GPUs + MoE scaling

**Placement changes are PAUSED.** More 3090s are arriving soon; using 3090s is unavoidable in the final rig. Do not propose layer-placement changes until the hardware stabilizes and the user explicitly asks for placement work.

The 3090s (SM86) are ~30× slower per MoE layer than the 6000 Pros. The path to making them useful is expert parallelism (EP), not layer placement.

## Full-size MiniMax-M3 development quant

Use the completed full MiniMax-M3 EXL3 quant as the default full-size quant target for future MiniMax-M3 support development:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

This quant was checked on 2026-06-21 with `eval/model_diff.py` against `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full` using the default 100 WikiText-2 rows on `CUDA_VISIBLE_DEVICES=4` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Result: reference PPL `5.96843328`, quant PPL `6.28068323`, `D_KL(A || B)=0.21441993`, `D_KL(B || A)=0.20903003`, top-1 agreement `0.8561`.

Follow-up comparison on 2026-06-21 found that the older pre-bias-correction quant at `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090` has slightly lower KLD on the same 100-row WikiText-2 streamed eval (`D_KL(A || B)=0.20483034`, `D_KL(B || A)=0.19772714`) than the newer quant, while the newer quant has slightly better PPL (`6.28068323` vs old `6.31101598`). Do not claim the newer quant improved KLD; treat the two as broadly similar unless newer experiments supersede this comparison.

Treat this as the working quant/development target, not as proof that a particular inference mode is correct. Generation and long-context sparse-attention correctness still need explicit validation and must be logged in `experiment_result.md`.

## Full 3.0bpw runtime validation requirement

When validating MiniMax-M3 runtime/backend optimizations, also run the full 3.0bpw EXL3 model, not only the mini4 sandwich fixture. Use the working full quant at:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Record the command, GPUs/layer split, prompt length, cache size, decode tokens, generated token IDs, and speed in `experiment_result.md`. This is required because a backend can match the mini4 fixture while still changing full-model greedy output.

## Current stable recommendation

Keep dense or `minimax_m3_sparse_attention="hybrid"` as the stable baseline unless a newer `experiment_result.md` entry proves another mode is both faster and correct.

`hybrid_kv_outer` is experimental and must remain gated by correctness checks at long context.
