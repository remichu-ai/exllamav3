# Plan: GLM-5.2 concurrent serving for batches up to four

**Date:** 2026-07-15 +08 (Phase 0 executed and folded in the same day)

**Status:** EXECUTED through the three-wave P2 admission/drain/cancel gate on
2026-07-15. The repaired B2/B4 capture passed at `71.14/112.93 ms`, and the
mixed-length plus 4k/8k ownership/bucket gate is coherent after making graph
reuse request-owner-specific. The three-wave gate then found and repaired an
unsafe B2 -> B1 graph return, but the safe rerun did not retain the fixed-B4
speed class and grew graph memory on every wave. **P2 remains opt-in; do not
run the cold API promotion gate or add a concurrency profile.**

**Numerics decision update (2026-07-15):** the owner selected the vLLM-style
throughput contract for concurrent decode. The batched projection/attention
path may differ from B1 arithmetic as long as a same-state diagnostic keeps
argmax agreement >=99%, mean top-32 overlap >=90%, mean symmetric KL <=0.05,
and real generated streams remain coherent and non-degenerate. Exact
B1 identity is no longer the promotion gate. The fast path now defaults on
only inside the opt-in concurrent-graph profile; set
`GLM_CONCURRENT_BATCHED_MLA=0` to restore the exact per-row path. The existing
memory-growth gate remains unchanged.

The post-decision gate passed the throughput/quality policy but again failed
memory stability. A 426-row same-state row/batched diagnostic had 100% argmax
agreement, 0.9211 mean top-32 overlap and 0.02140 mean symmetric KL; an exact
row/row negative control was noisier in argmax (1/426 flip) and mean KL
(0.03003), so single-row maxima are telemetry rather than a gate. The fresh
three-wave default-on run measured B4 **27.91/28.50 tok/s** in the two long B4
waves and B1 **24.95-25.00 tok/s**, with coherent distinct streams, clean
cancellation and zero recaptures after wave 1. Allocated memory still grew
**128 MiB/wave on cuda:0-2** and **32.5 MiB/wave on cuda:3-7**. Do not add the
Gallama serving profile until that retention is attributed and removed.

**Final measured outcome (2026-07-15):**

- P1 batched latent projections + compact batched attention:
  `151.82 ms/step`, `26.35 tok/s` aggregate B4, versus `212.18 ms` /
  `18.85 tok/s` Phase 0. This clears the speed target but remains opt-in because
  same-cache old/new replay found 3 top-1 mismatches in 426 row-steps.
- Batched indexer projections were discarded: `151.86 ms` B4 and `87.50 ms`
  B2, no wall win.
- P2 memory-neutral indexer slabs: `148.93 ms`, `26.86 tok/s` B4 and
  `84.61 ms`, `23.64 tok/s` B2; B1 drain `25.17 tok/s`; all B4 rows exactly
  identical for 71 tokens. Slabs remain as the safe implementation result.
- The repaired vector-state outer graph now owns per-request cs/T, staged
  block-table rows, workspace slabs and cross-segment top-k. Its first exact
  sparse gate measured B1 `39.72 ms` / `25.18 tok/s`, B2 `71.14 ms` / `28.11`
  aggregate tok/s, and B4 `112.93 ms` / `35.42` aggregate tok/s. All four B4
  streams were identical and coherent for 71 tokens with no OOB. This clears
  the Phase-2 speed gate but not the remaining serving stability gates.
- The promotion follow-up passed mixed 33,024/4,094 row lengths and aligned
  4,096/8,192 boundary transitions. A graph is reusable only for the same
  ordered compact request IDs: reusing `(8192,8192)` for new owners produced
  49 token-zero outputs, while the matched eager control was coherent. The
  owner guard recaptured once after admission and restored identical coherent
  rows (`unique=32`, `max_run=1`) with no OOB or recapture loop.
- The first three-wave admission/drain/cancel run exposed a device-side bounds
  assert when the surviving request returned from B2 to its pre-batch B1
  graph. A generator transition epoch now forces a safe B1 recapture after any
  intervening compact-batch change; the focused suite passed **103 tests**.
- The exact rerun completed all three waves, including cancellation, with
  distinct coherent private streams (`max_run=1`) and no CUDA/OOB. Median
  drained B1 was **24.92 tok/s** and median B2/B3/B4 aggregate throughput was
  **27.27/31.44/27.72 tok/s**. The B1 gate passes, but real distinct-tail B4
  was **21.7% below** the fixed-identical-row `35.42 tok/s` anchor. Safe owner
  transitions recaptured twice on cuda:0 and five times on cuda:1-7 per wave;
  wave-1 -> wave-3 allocated memory rose **89-352 MiB/device** and reserved
  memory rose **200-580 MiB/device**. This fails the no-growth stability gate.

Detailed commands and all failed/passing gates are in the 2026-07-15 entries
of `GLM/experiment_result.md` and `/home/remichu/logs/glm-b4-*`.

**Primary objective:** Maximize useful serving throughput for two to four
independent requests, with batch four as the main optimization point, while
keeping single-request (drained-batch) decode within 90% of the B1 reference.

## 1. Decision and scope

ExLlamaV3 already supplies continuous/dynamic batching. Gallama creates one
shared `AsyncGenerator`; pending jobs are admitted into the active batch as
cache and `max_batch_size` allow. This project does **not** need a new request
scheduler.

The work is to make the GLM-5.2 `B=2..4` model path fast enough that true
concurrent decode beats the current optimized batch-one server. **Phase-0
profiling (section 3) settles the lead hypothesis:** the dominant term is the
per-row Python row loop in the batch>1 latent MLA path, not MoE and not
topology. The EP island is demoted to an optional last phase; conventional TP
stays dead.

This is a separate serving profile from the current `glm-5.2` RAM-L2 profile:

- keep current production unchanged at `max_batch_size=1` and 48-GiB RAM L2;
- develop a separate concurrency profile with `max_batch_size=4`,
  `max_concurrent_requests=4`, and RAM L2 disabled initially;
- promote it only if it beats batch-one serialization on aggregate decode,
  TTFT, correctness, and operational stability.

### Assumptions

- Model: production GLM-5.2 3.1-bpw HQ8 MUL1 quant
  (`/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8`).
- Hardware: the completed heterogeneous eight-GPU rig; production placement
  `GLM/glm5_2_placement_8gpu_3p1_q8_256k_l2.yaml` (`25/23/6/5/5/5/5/4`,
  epilog cuda:0). 54 of 78 layers sit on SM120 devices (b12x-capable).
- Workload: independent chat/agent requests, not speculative-verifier rows.
- Maximum active batch: four sequences.
- Primary context: 32k sparse inference (DSA gather decode active at
  `L >= 32768`).
- No MTP/draft model in the first serving profile.

### Non-goals

- Do not optimize dense-only short-context inference as the main result.
- Do not retry broad TP, device-placement, chunk-size, or flag sweeps.
- Do not use S4/S8 verifier-window measurements as concurrent-serving results.
- Do not involve RTX 3090 expert sidecars (no direct P2P).
- Do not restore the per-layer Python EP island dispatcher (proven host-bound
  NO-GO 2026-07-14).
- Do not modify or weaken the current RAM-L2 production profile during
  development.

## 2. Serving anchors (measured)

| serving shape | aggregate decode | source |
|---|---:|---|
| production admission 4, backend batch 1, RAM-L2 on | **21.85 tok/s** client aggregate (zero decode overlap) | 2026-07-15 four-job gate |
| true B4, RAM-L2 off, API level, 35.9k ctx | 17.74 tok/s backend | 2026-07-15 four-job gate |
| true B4, in-process probe, 33k ctx | **18.85 tok/s** (212.18 ms/step) | Phase-0 probe (below) |
| true B2, in-process probe, 33k ctx | 18.97 tok/s (105.42 ms/step) | Phase-0 probe |
| B1 same generator/config (drain reference) | **25.33 tok/s** (39.48 ms/step) | Phase-0 probe |

The host page store requires generator batch one, so the concurrency profile
runs `host_kv_cache_size_gb: 0` until batch-aware host L2 is a funded,
separate project.

## 3. Phase-0 attribution (COMPLETE, 2026-07-15)

Probe: `GLM/profile_concurrent_b4_decode.py` via
`GLM/run_profile_concurrent_b4.sh` — exact production quant, placement,
UUID device order, env flag set, Q8 cache with paged indexer sidecar,
33,024-token shared wiki prompt (identical-prefix decode fixture,
`common_prefix_pages=128`), phases B1 → B4 → B2, each with a clean wall
window (24 synchronized full-batch steps, instrumentation off) followed by a
separate instrumented window (`GLM_PROFILE_REGIONS=1`). Event instrumentation
inflates the B4 step by ~38%, so shares from the instrumented window are
rescaled onto the clean wall. Log/JSON:
`/home/remichu/logs/glm-b4-attrib-probe-r2-20260715.{log,json}`; full entry in
`GLM/experiment_result.md` (2026-07-15 01:20).

**Step cost is linear in rows** (B2 = 2 x 52.7 ms, B4 = 4 x 53.0 ms): each
concurrent row costs 1.34x a full solo B1 step, and B2 through B4 all deliver
~19 tok/s aggregate.

Attribution of the 212.18-ms clean B4 step:

| term | ms/step | share | scaling |
|---|---:|---:|---|
| `lat_proj` (q_a/q_a_norm/q_b/q_abs/kv_a/kv_norm/rope), row-looped eager | ~64 | 30% | linear in rows; ~285 us per layer-row call, dispatch-dominated (nested kernels are ~55% of it) |
| indexer selection (`pf_idx` + nested idx.*), row-looped | ~25 | 12% | linear; already amortized by `glm_indexer_topk_freq=4` (top-k every 4th step per layer-row) |
| latent paged cache R/W (`lat_cache`), row-looped | ~18 | 8% | linear |
| gather attention + v_decompress + o_proj, row-looped | ~31 | 15% | linear |
| MoE (`tb_mlp`), **already batched once per step** | ~36 | 17% | sublinear: 2x cost for 4x rows vs B1's ~17-20 ms |
| norms, inter-layer host gaps, epilog/sampling | ~38 | 18% | mixed |

**Code-path facts behind the numbers:**

- `forward_cache_latent` (mla.py:4305) row-loops bsz>1 in Python per layer and
  slices per-row **before** the weight-shared projections, so q_a/q_b/kv_a/
  rope/q_abs/o_proj run B times sequentially for zero benefit.
- Each row sets `disable_decode_segment_graph` (generator.py:1431 disables the
  outer graph whenever batch>1) and `_glm_concurrent_row`, which forces
  `hydrate_from_paged`: `_glm_indexer_cache_update` (mla.py:2893) re-copies
  that row's full `[L,128]` indexer K from pages into the single shared
  module-global workspace `_glm_idx_kcache` (rows cannot share it, hence the
  rehydrate). b12x FP8 decode and `lat_pack` are skipped for concurrent rows.
- MoE (`block_sparse_mlp.py` `routing_std` small-batch buffers) already
  batches bsz<=4: routing and experts run once per step.
- B1 inside the same `max_batch_size=4` generator (paged indexer sidecar on)
  still runs the full production segment graph and reaches 25.33 tok/s — the
  drain gate is achievable by construction.

**Phase-0 gate: PASSED.** The single largest lever (batching row-invariant
MLA work) is worth ~60-80 ms/step, far above the 10-ms funding bar. The EP
island could at best halve the 36-ms MoE term (~14-18 ms), confirming it is a
last-phase option, not the lead.

## 4. Target architecture

### 4.1 Scheduler and cache ownership (unchanged)

Retain the ExLlamaV3 continuous-batching scheduler, paged block tables, shared
prefix-page reference counting, and private request tails:

```yaml
max_concurrent_requests: 4
backend_extra_args:
  max_batch_size: 4
host_kv_cache_size_gb: 0
```

Keep full prompt-page caching enabled. Partial-page prompt reuse remains off.

### 4.2 P1 — batched-row eager fast path (pure PyTorch restructure)

Restructure the bsz>1 branch of `forward_cache_latent` so only the state that
is genuinely per-row stays in a loop:

1. **Batched projections + RoPE:** run `_project_latent` and `_latent_rope`
   once on the `[B,1,h]` batch (weights are shared; GEMV→small-GEMM batches
   trivially and positions are per-row tensors already sliced by the
   generator). Do the same for the indexer q/k projections inside
   `_glm_indexer_forward`. Recovers most of the ~64-ms `lat_proj` term and
   part of idx.proj.
2. **Per-row (kept):** paged latent cache row write (`update_mla_rows`),
   indexer score/top-k over the row's hydrated workspace at the existing
   `topk_freq=4` cadence, and the per-row top-k latent gather. These consume
   per-row block tables/lengths and are comparatively small.
3. **Batched attention epilog:** the gather path produces a fixed
   `k_sel=2048` rows per request, so stack gathered latents into
   `[B, 2048, 576]` and run one batched score+softmax+AV (`GLM_MLA_DECODE_BMM`
   math), one batched v_decompress, one batched `o_proj`. Recovers most of the
   ~31-ms attention epilog.
4. MoE and norms: unchanged (already batched).

Numerics gate: compare against the current row loop at the same live cache
position over >=64 steps on the 33k fixture for B2 and B4. Require >=99%
argmax agreement, >=90% mean top-32 overlap, mean symmetric KL <=0.05, and
coherent non-degenerate generation. Batched GEMM versus sequential GEMV is
allowed to differ in low-order bits. The exact row path remains the rollback.

**P1 target:** 212 → ~130-150 ms/step, i.e. **~27-31 tok/s aggregate** — this
alone clears the 21.85 serialized anchor and the 22.95 promotion bar.

### 4.3 P2 — batch-bucketed decode segment graphs

Extend the proven segmented outer decode graph (B1: eager 20.55 → graph 28.42
tok/s, +38%) to fixed buckets `B=2,3,4` over the P1-restructured path:

- one capture per (bucket, segment, length-bucket) with stable input/state
  buffers; per-row `cache_seqlens`/block-table addressing device-side, exactly
  as the B1 graph already handles growing L within a bucket;
- **hydrate elimination** (required for capture): replace the per-step
  rehydrate with **per-row persistent indexer workspaces**. This is
  memory-neutral: today's module-global `_glm_idx_kcache` is sized
  `[cache_slots, 128]`; four per-row slabs of `[cache_slots/4, 128]` occupy
  the same bytes and give each row an address-stable score workspace that is
  appended once per step instead of recopied. The fixed four-way indexer slabs
  impose a hard per-request ceiling of `cache_tokens / max_batch_size`; size
  the serving cache to at least `max_batch_size * (max_prompt + max_gen +
  margin)`. The first gate's 133,120 slots provided only 33,280 rows/request,
  so it is a bounded benchmark shape, not a production serving allocation.
- keep the B1 bucket on the existing production single-sequence graph path so
  the drain gate stays trivially satisfied;
- graph-unsafe branches (host L2, MTP, verify) remain excluded by
  construction in this profile.

**P2 target:** ~95-115 ms/step, i.e. **~35-42 tok/s aggregate**.

### 4.4 P3 — optional kernel/topology upgrades (fund only if P2 misses, or as stretch)

1. **b12x paged indexer** (`b12x.attention.indexer.index_topk_fp8`,
   `INDEXER_SOURCE_LAYOUT_PAGED`, page size 64 = one exl 256-page split in 4):
   natively multi-row with per-row page tables and a fused score+top-k route;
   removes workspace hydration entirely on the 54 SM120 layers and batches
   selection into one launch. Requires an FP8-packed paged indexer sidecar
   (pack at write time next to the existing FP32/Q8 write).
   **32k bsz1 feasibility result (2026-07-15): NO-GO.** The fused route ran
   on all 16 eligible full-indexer layers but regressed decode
   `19.85 -> 18.37 tok/s`; the live query was exactly zero and top-k set
   overlap with the current scorer was zero because of different all-tie
   selection. The experimental runtime seam was removed. Do not fund the
   multi-row extension from this result.
2. **b12x paged MLA decode** (`b12x.attention.paged.forward_paged` with
   `create_paged_plan`/`graph_replay`): batched paged FP8 sparse decode on
   SM120 layers, replacing the BF16 gather epilog there. Non-SM120 layers keep
   the P1 batched gather.
3. **Graph-embedded two-PRO EP island for MoE:** component win is 1.65x at 4
   rows (421 → 255 us/layer ordered), worth ~14-18 ms/step on the ~36-ms MoE
   term — but only via segment-wide graph/C++ submission. The per-layer Python
   dispatcher is permanently disallowed (NO-GO 2026-07-14: ~100-160 us/layer
   host cost drains LS run-ahead and re-exposes launch latency everywhere).

**P3 ceiling:** ~80-90 ms/step, i.e. **~44-50 tok/s aggregate**.

## 5. Benchmark contract

### 5.1 Fast-iterate workload

`GLM/profile_concurrent_b4_decode.py` **is** the fast-iterate harness: exact
production quant/placement/env, identical-prefix 33k fixture, clean +
instrumented windows, B1/B4/B2 phases, JSON output. One run per code change;
compare clean-window ms/step against the retained Phase-0 numbers (B1 39.48,
B2 105.42, B4 212.18). It reports region attribution for free when a change
underperforms.

A candidate cannot promote until it also passes four independent cold 32k
prompts through the Gallama API (`GLM/probe_concurrent_api.py --concurrency 4`
workflow, per the 2026-07-15 four-job gate methodology).

### 5.2 Required measurements

Every promotion-gate run must record both prefill and decode:

- per-request prompt tokens, cached tokens, TTFT, effective prefill tok/s;
- aggregate cold prefill tok/s (total prompt tokens / wall until all first
  tokens);
- per-request backend generation wall and decode tok/s; aggregate backend
  decode tok/s over the longest shared generation window;
- end-to-end output tok/s and total makespan; queue times;
- active-batch occupancy histogram B1-B4 and all-four overlap duration;
- GPU memory high-water marks and cache/page counts;
- generated-text quality for all four streams (probe cross-checks that rows
  produce identical greedy continuations of the shared fixture).

Backend token accounting is the primary throughput number; client-visible
post-first-text rate is secondary.

### 5.3 Continuous-arrival gate

After a synchronized B4 candidate wins, run one staggered workload with jobs
arriving mid-decode. Verify admission B1→B2→B3→B4 and drain back to B1;
report occupancy, per-request TTFT, p95 inter-token latency, fairness. This
complements, never replaces, the synchronized gate.

## 6. Promotion gates

### Performance

- Initial viability: aggregate backend B4 decode > **21.85 tok/s**.
- Promotion target: >= **22.95 tok/s** (5% over serialization). P1's projected
  27-31 should clear this; treat 24 tok/s as the first milestone, not the end.
- No request below 90% of the four-request mean decode rate (synchronized
  balanced workload).
- Matched cold aggregate prefill within 5% of the true-B4 baseline unless the
  decode gain produces a clear makespan win.
- B1 drain >= 90% of the 25.33 tok/s in-config B1 reference (the B1 bucket
  keeps the production graph path, so this should hold by construction —
  verify, don't assume).

### Correctness and stability

- All four streams coherent and non-degenerate; no NULs, repeated-token
  collapse, or repeated-newline failure. Same-state row-loop versus batched
  diagnostics must satisfy the bounded numerics contract in section 4.2;
  exact greedy-token identity is not required.
- No cross-request cache/indexer contamination; shared prefixes may share
  physical pages, private tails must stay private. (P2's per-row indexer
  slabs remove today's shared-workspace rehydrate, which is also the main
  contamination risk surface — gate it explicitly.)
- No CUDA/OOB error, deadlock, stale graph state, or memory growth over three
  consecutive request waves; completion/cancel of one job must not stall or
  corrupt the rest.

### Operational

- Exact config, placement, env, model path, cache/chunk sizes, prompt hashes,
  warmup/measured counts recorded in `GLM/experiment_result.md`.
- Long runs in tmux with persistent logs and JSON output.
- Production `glm-5.2` RAM-L2 profile remains available and unchanged until
  the concurrency profile is explicitly promoted.

## 7. Phased execution

### Phase 0 — baseline and attribution: **COMPLETE (2026-07-15)**

Results in section 3. Gate passed; P1 funded.

### Phase 1 — batched-row eager fast path

Implement section 4.2 in `forward_cache_latent` / `_glm_indexer_forward`.
Suggested order (each step independently benchable with the probe):

1. batched projections+RoPE with per-row remainder loop kept for
   cache/indexer/attention (expected ~-45 to -55 ms);
2. batched attention epilog over gathered latents (expected ~-15 to -20 ms);
3. batched indexer projections (expected ~-5 to -10 ms).

**Gate:** >= 8% aggregate decode improvement (expect >30%), identical greedy
tokens on the fixture, no prefill regression above 5%. If the full P1 lands
near 130-140 ms/step, the profile already beats serialization — consider an
early API-level validation run before starting P2.

### Phase 2 — batch-bucketed decode segment graphs

Implement section 4.3: per-row indexer slabs first (this both unblocks capture
and removes the rehydrate + its contamination risk), then bucket capture for
B=2,3,4. Rebench; investigate with the instrumented window if the win is
below ~20%.

**Gate:** >= 5% additional aggregate decode improvement (expect ~25-35%),
B1 drain >= 90%, three-wave stability, clean drain/cancel behavior. Before
promotion, also cross at least two length buckets in a real-model B2 decode and
run B2 with deliberately different row lengths; require identical-prompt row
parity, coherent matched eager control, and no recapture loop. **PASS
2026-07-15:** mixed `33024/4094` completed two captures plus 46 replays/device;
aligned 4k→8k crossed `(4096,4096)`, `(8192,8192)`, and `(12288,12288)` with
coherent identical rows after adding the compact-owner invalidation guard.

**FAIL final operational gate 2026-07-15:** the transition-epoch repair made
three admission/drain/cancel waves coherent and CUDA-safe, but median distinct-
tail B4 was `27.72 tok/s` instead of the fixed-row `35.42` class, and allocated
plus reserved graph memory increased monotonically across the three waves.
This is a correctness-safe experimental mechanism, not a serving profile.

### Phase 3 — scheduler/latency tuning

Only after model compute beats serialization: tune one variable at a time
(prompt chunk size, admission timing, max active batch) against the Phase-2
winner. Run the synchronized B4 gate plus one staggered-arrival gate; validate
B2 and B3 once each.

### Phase 4 — production decision

Add a separate Gallama profile (e.g. `glm-5.2-concurrent-4`) with the winning
stack. Keep the RAM-L2 batch-one profile as the long-session/cached option
until host L2 supports multiple active jobs and passes its own gates.

### Phase 5 (optional/stretch) — P3 kernel/topology upgrades

Only with Phases 1-2 banked and if their measured result leaves >= 15 ms/step
in a term P3 addresses (indexer selection + attention epilog on SM120, or
MoE). Order by measured share, not by novelty: b12x paged indexer, then b12x
paged decode, then graph-embedded EP island.

**Stop rule:** if after P1+P2 true B4 still cannot exceed 21.85 tok/s
(contrary to all projections), stop and keep batch-one serialization; do not
fall back to TP/placement sweeps.

## 8. Immediate next action

Stop the P2 promotion ladder: do not spend a cold Gallama API run on a candidate
that already missed the distinct-tail speed class and no-growth gate. Keep
`GLM_CONCURRENT_DECODE_SEGMENT_GRAPH=1` experimental, preserve the transition-
epoch safety fix, and leave the existing RAM-L2 production profile unchanged.
Pi's independent follow-up agrees with opt-in/no-production. Its smallest
churn repair is to keep B1 scalar state mode-private, use fixed-max-B staged
block tables, and explicitly release replaced graph pools. That is worth a
bounded safety/memory experiment only; it cannot by itself explain or recover
the `27.72 -> 35.42 tok/s` steady B4 gap because the reported occupancy timing
already excluded the eager-transition and capture samples.
The ranked P3 **b12x paged indexer FP8 top-k** path has now completed its
smallest exact 32k bsz1 feasibility gate and is a NO-GO (`19.85 -> 18.37`
decode tok/s, zero selection-set overlap on all 16 eligible full-indexer
layers). Do not extend it to concurrent rows. There is no funded next speed
implementation in this plan: the non-invariant batched path now clears the
serialization and promotion throughput bars. The next concurrency lever is
the repeated-wave allocation retention, not another compute kernel. Production
remains the RAM-L2 B1 profile, and the native two-PRO EP dispatcher remains
deferred.

## 9. Evidence references

- `GLM/experiment_result.md`, 2026-07-15 01:20 Phase-0 B4 attribution probe.
- `/home/remichu/logs/glm-b4-attrib-probe-r2-20260715.{log,json}`.
- `GLM/experiment_result.md`, 2026-07-15 00:35 four-job production gate.
- `GLM/experiment_result.md`, 2026-07-11 concurrent paged-indexer/API gate.
- `GLM/PROFILE_DECODE_64K_3BPW_2026-07-11.md` (B1 eager-vs-graph +38%).
- `GLM/PLAN_ISLAND_BEAT_LS_V3_2026-07-14.md` and its P5/P6 results (EP island
  component win, runtime NO-GO).
- `/mnt/nvme2n1/gallama2/minimaxm3/b12x` — paged indexer/attention kernels
  (`b12x.attention.indexer.paged`, `b12x.attention.paged`).
