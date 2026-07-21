# Unified GLM-5.2 Production Preset Plan

**Date:** 2026-07-12
**Status:** COMPLETE — unified production preset validated
**Initial target:** production GLM-5.2 3.0-bpw MUL1 quant on the completed
eight-GPU rig

## Decision

Stop all upstream selective-port work until GLM has one user-facing production
entry point that works across every supported context length. The public
setting must be one command/preset. Internally it may select context-specific
placements, cache sizes, tiles, and graph policies because the fastest safe
kernel path changes with context length.

Do not call a context-specific benchmark script or flag bundle “production” by
itself. A profile becomes production only when it is selected by the unified
entry point and has passed the matrix in this document.

The upstream integration branch is frozen at `8b565bf`. No upstream candidate
has been cherry-picked. Resume upstream work only after the completion gate at
the end of this plan passes and the unified preset is committed on a clean GLM
production branch.

## Problem statement

The current tree has several individually promoted configurations, not one
production configuration:

- 16k normally uses dense/cache-only decode below
  `GLM_DSA_GATHER_MIN_CTX=32768` and has historically used different graph and
  prefill-pipeline settings.
- 32k+ uses sparse BF16 gather decode; outer segment graphs have known
  context/placement-dependent quality failures.
- The corrected 3.0-bpw outer graph, contiguous latent cache, captured Torch
  top-k, and cuda:0 epilog placement were promoted for the exact 64k stack.
  Its promotion record explicitly says not to infer safety at other contexts.
- 128k needs different memory headroom and smaller prefill/indexer tiles and is
  not validated with the latest 3.0-bpw stack.

The first pre-upstream 16k gate copied the exact 64k runner environment while
changing only the requested length. Runtime code was identical to production
HEAD `0371f11`, but generation collapsed to 51 repeated `!` tokens. The run
measured 1342.2 prefill tok/s, 12.207 s TTFT, and 26.84 decode tok/s; the speed
is invalid because quality failed. Evidence is committed in `8b565bf` and
logged at `/home/remichu/logs/glm-updev-base-16k-20260712.log`.

Therefore the immediate problem is not upstream integration. It is that the
64k-specialized preset was treated as universal without a cross-context gate.

## Production contract

The final interface should look like:

```bash
bash GLM/run_3bpw_production.sh --length <tokens>
```

The exact CLI may change during implementation, but the contract is fixed:

1. The user supplies the requested context/cache requirement, not a collection
   of GLM kernel flags.
2. The launcher selects a committed, named context profile and exact placement
   YAML.
3. The launcher explicitly sets or clears every performance/correctness flag
   that can alter the selected path. Inherited shell state must not silently
   change production behavior.
4. Startup prints the resolved profile name, model, GPU mask and logical map,
   placement, reserve, cache capacity, attention/decode mode, graph policy,
   prefill pipeline policy, tiles, and all non-default production flags.
5. Unsupported lengths fail closed with a clear message. They must not silently
   fall into an unvalidated profile.
6. Diagnostic overrides remain possible through a separate, visibly
   non-production path. An override run is not a production result.

“One production setting” means one stable public contract with internal
context routing. It does not require forcing one kernel path on every length
when that would be slower, unsafe, or unable to fit.

## Scope and assumptions

- Primary model:
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`.
- Hardware order:
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5`, mapping
  to RTX PRO 6000 x2 + RTX 5090 + RTX 4090 + RTX 3090 x4.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and
  `EXL3_INT8_GEMV=1` remain mandatory.
- Initial supported anchors are 16k, 32k, 64k, and 128k. The final launcher
  must also gate routing boundaries, especially around 32k.
- Production correctness is coherent, non-degenerate generation with bounded
  numerical behavior where applicable. Exact first-token or final-logit
  repeatability is not required because GLM prefill MoE nondeterminism is
  accepted.
- A repeated-token collapse, phrase loop, NUL/control output, OOB, illegal
  access, segfault, or missing `gen:` line is a hard failure regardless of
  speed.

## Success criteria

This work is complete only when all of the following are true:

- One committed launcher accepts context length and resolves the full runtime
  profile without users setting GLM environment flags manually.
- 16k, 32k, 64k, and 128k complete with exact pinned placements and report both
  prefill and decode throughput, TTFT, decode wall, and coherent generation.
- Boundary probes prove that the dense/gather and any graph-policy transitions
  route as intended without stale graph/cache state.
- Every graph-enabled production profile passes fresh-process corruption
  repetition, not merely one lucky run.
- No anchor regresses either throughput column by more than 3% from its latest
  same-hardware coherent reference unless Meo explicitly accepts a measured
  cross-context reliability tradeoff. If a safe universal fallback loses more,
  retain context-aware routing rather than declaring the slower path “best.”
- The launcher is immune to inherited values of known dangerous/obsolete flags,
  including removed cross-token indexer amortization and experimental MTP/TV,
  shared decode-state, fused-indexer, and graph-debug switches.
- `AGENTS.md`, `GLM/README.md`, and `GLM/experiment_result.md` identify this
  launcher—not a context-specific script—as the production entry point.
- The final code, profiles/YAMLs, tests, experiment records, and handoff are
  committed, and the worktree is clean.

## Initial routing hypotheses — not yet promoted

These are conservative starting points for measurement, not final production
claims:

| Requested context | Starting decode policy | Starting outer graph policy | Placement/memory action |
|---|---|---|---|
| up to 16k | dense/cache-only below 32k threshold | off until the failed 16k gate is resolved | use an exact 8-GPU placement that also supports longer contexts |
| above 16k and below 32k | dense/cache-only | off | same pinned family; compute cache from request |
| 32k through below 64k | sparse BF16 gather with fresh per-token indexer selection | off, matching the known safe 32k policy | exact pinned placement and bounded prefill tiles |
| 64k validated bucket | sparse BF16 gather | corrected graph may be enabled only with its validated contiguous cache/top-k/BC contract | current 64k placement and reserve |
| above 64k through 128k | sparse BF16 gather | off until independently gated | smaller tiles and a new/existing exact placement proven to fit 3.0-bpw |

Do not enable the 64k graph merely because a request is “long.” Its graph
bucket, cache capacity, fixed gather source, placement, and replay lifetime are
one validated contract and must be selected together.

## Phase 0 — freeze upstream work and preserve evidence

1. Keep `integration/glm5.2-upstream-dev-20260712` frozen after failed-baseline
   record `8b565bf`.
2. Do not cherry-pick `e0bcd47`, `62598fc`, `386c467`, or any other upstream
   commit during this plan.
3. Preserve the failed 16k log and experiment entry as the reproducer.
4. Do not edit the dirty original production worktree until its unrelated work
   has been committed on its own branch.
5. Start implementation from a clean branch at the current committed GLM
   production HEAD. If production advances, record the new base SHA before the
   first run.

**Verify:** integration branch contains analysis/docs and the failed baseline
record only; no upstream runtime diff exists.

## Phase 1 — establish a safe 16k spine

The first actionable experiment is one unchanged 16k rerun with only outer
segment dispatch disabled. Keep the model, exact 64k placement, GPU mask,
reserve, cache, chunk, contiguous cache, pipeline, decode threshold, and all
other flags identical to the failed run.

1. Launch in tmux and log under `/home/remichu/logs/`.
2. Set `GLM_DECODE_SEGMENT_GRAPH=0`; do not change another variable.
3. Run 16,384 prompt tokens, cache 16,640, chunk 2,048, 4 warm + 48 measured.
4. Record both throughput columns, TTFT, decode wall, and the full `gen:`
   quality summary.
5. If coherent, treat outer graph selection as the leading cause and implement
   a context/profile guard rather than globally disabling the 64k win.
6. If it still fails, stop and bisect only one known context-specific component
   per run, starting with prefill-pipeline graph policy and then the contiguous
   mirror. Do not run a broad flag sweep.

No performance optimization begins until 16k has a reproducible coherent
baseline on the exact production model/hardware.

**Verify:** two fresh processes with the selected 16k safe profile are coherent
before it becomes the development fast gate. Because a corruption signature
has already appeared, one passing rerun is evidence but not promotion.

## Phase 2 — implement the single profile resolver

Add the minimum code needed for one source of truth:

1. Create `GLM/run_3bpw_production.sh` as the public entry point.
2. Parse and validate `--length`; derive cache capacity consistently from the
   requested workload or an explicit documented cache argument.
3. Resolve a named context profile. Keep the routing table in one place rather
   than duplicating large environment blocks across scripts.
4. Explicitly set the common production environment and explicitly unset all
   experimental/obsolete variables that must not leak from the caller.
5. Bind each profile to an exact committed placement YAML and reserve vector.
6. Add `--print-config` (no model load) so profile selection and all resolved
   values can be audited cheaply.
7. Keep current context-specific runners as historical/reproduction tools.
   After parity is proven, they may delegate to the unified launcher with a
   fixed length, but do not silently rewrite old experiment commands first.

Prefer a small shell resolver over a new abstraction framework. Move resolution
into Python only if shell cannot express the required validation without
duplicating logic.

**Static verification:** `bash -n`, `git diff --check`, and focused resolver
tests covering every profile and an unsupported length. Tests must also prove
that hostile inherited experimental flags are cleared or rejected.

## Phase 3 — correctness-first context gates

Iterate with one benchmark at a time. Every run goes in tmux, logs to
`/home/remichu/logs/`, and is recorded immediately in
`GLM/experiment_result.md` before the next runtime change.

Order:

1. **16k:** establish the safe short-context profile from Phase 1.
2. **32k:** validate actual sparse gather at the threshold with fresh per-token
   indexer selection and outer graph off.
3. **64k:** reproduce the corrected graph/contiguous/top-k/BC contract through
   the new launcher. Compare against the last coherent 64k production record.
4. **128k:** first prove the 3.0-bpw placement and caches fit, then run the
   smaller-tile sparse profile. If it cannot fit safely, mark 128k unsupported
   rather than silently falling back or changing placement through autosplit.

For each anchor use the existing benchmark with prompt length equal to the
anchor, chunk 2,048 unless the validated 128k profile requires 1,024, 4 warm
tokens, and at least 48 requested measured tokens. Record cache size, top-k,
tiles, qsub, placement, reserve, GPU names, load time, TTFT, prefill tok/s,
decode tok/s/wall, and generation text symptoms.

After the anchors pass, run minimal transition probes at 32,767, 32,768, and
32,769 tokens. These are a major-milestone routing sweep, allowed only after
the individual profiles are stable. They verify path selection and cache/graph
lifetime at the dense-to-gather boundary; they are not optimization candidates.

**Verify:** every anchor and transition emits the expected resolved profile in
the log and completes with coherent output. Exact generated tokens may differ;
collapse or repetitive corruption may not.

## Phase 4 — performance and corruption promotion gates

Once correctness passes:

1. Compare each profile only against the previous best coherent result at the
   same model, hardware, placement family, context, cache, chunk, and token
   budget.
2. During iteration, use only the single most promising setting at 16k or the
   context currently being repaired. Do not run multi-flag sweeps.
3. For any graph-enabled profile, run at least three fresh processes after the
   final code state. The 64k profile should retain the existing longer natural-
   text quality gate (at least 256 requested measured tokens and unique ratio
   at least 0.25) in addition to short performance runs.
4. If a context needs a faster specialized profile to stay within the 3%
   regression limit, add a resolver branch with its own exact gate. Do not make
   users remember the extra flag.
5. If two profiles are statistically indistinguishable, choose the simpler or
   more conservative one and document the measured range.

This phase is the permitted full reference snapshot after the fast-iterate
work. It must report both prefill and decode for every point.

## Phase 5 — production adoption

1. Make the unified launcher the documented production entry point.
2. Update `AGENTS.md` with the supported range, routing table, exact command,
   current anchor results, rollback instructions, and unsupported lengths.
3. Update `GLM/README.md` with a short pointer to the launcher and this plan's
   final handoff.
4. Update `GLM/experiment_result.md` with the complete final matrix and quality
   verdicts.
5. Add a handoff section here containing the production commit SHA, profile
   names, exact YAMLs, tmux sessions/log paths, and rollback command.
6. Commit all validated code/tests/docs. Confirm a clean worktree.

Do not delete the exact 64k reproduction runner; it remains useful for tracing
the promoted 64k graph stack independently of resolver behavior.

## Phase 6 — unblock selective upstream ports

Only after Phase 5 passes:

1. Create a fresh integration branch from the clean production commit if the
   production base moved from `0371f11`.
2. Reconfirm the frozen upstream tip or review only the newly advanced range.
3. Port in the original order:
   `RMSNorm guard -> async cancellation -> MUL1 default`.
4. Use the unified launcher at 16k as the per-change fast gate. Do not copy an
   environment block from a context-specific runner.
5. After all selected ports pass individually, run the unified final context
   matrix once before landing them on production.

## Experiment and commit discipline

- Every correctness probe, failure, benchmark, and test is recorded in
  `GLM/experiment_result.md` with exact command/config and conclusion.
- Every code change gets one fast-iterate benchmark with both prefill and
  decode plus generation quality.
- Complete and commit one phase before starting the next.
- Stop immediately on CUDA/OOB/segfault/corruption or a material unexplained
  regression. Preserve evidence; do not mask it by changing several settings.
- Never use autosplit for a production reference.
- Do not update best-result tables from a failed or degenerate generation run.

## Completion checklist

- [x] Upstream work remains frozen with no selective ports applied.
- [x] Safe 16k profile passes two fresh processes.
- [x] Unified launcher and auditable resolver are implemented and tested.
- [x] 16k, 32k, 64k, and 128k support status is explicit and quality-gated.
- [x] 32k transition boundary routing is validated.
- [x] Graph-enabled profiles pass fresh-process and long-generation gates.
- [x] Final throughput/TTFT/quality matrix is recorded for commit.
- [x] `AGENTS.md` and `GLM/README.md` point to one production command.
- [x] Rollback is documented; final clean-worktree check follows the adoption commit.
- [x] Selective upstream work may resume only from the final clean production commit.

## Final handoff — 2026-07-12

Public entry point:

```bash
bash GLM/run_3bpw_production.sh --length <tokens>
```

Supported range is 1..131,072. The resolver clears inherited GLM/EXL3 flags;
`--print-config` audits without loading, and `--diagnostic-override` visibly
marks a non-production run. Only the fastest correctness-validated profiles
matter; Meo explicitly stopped the unused 65,535 eager boundary run and waived
further slower combination sweeps after all production anchors passed.

| profile | range | YAML | validated anchor (prefill/decode tok/s) |
|---|---|---|---:|
| `short_fast` | `<32768` | `GLM/glm5_2_placement_8gpu_3bpw_64k.yaml` | 16k: 1358.8 / 22.65 |
| `sparse_32k_fast` | `32768..65535` | same | 32k: 1625.0 / 21.18 |
| `sparse_graph_exact_64k` | `65536` | same | 64k: 1662.2 / 28.80 |
| `long_sparse_graph_paged` | `65537..131072` | `GLM/glm5_2_placement_8gpu_3bpw_128k.yaml` | 128k: 1264.6 / 26.18 |

The 64k graph profile passed three fresh short processes and a 259-token
natural-text gate (`unique=124`, ratio 0.479, max_run 1). The 128k winner uses
mandatory corrected pipeline, captured Torch top-k + BC outer graph, paged
cache, 256/4096 tiles, qsub 8, chunk 1024, and exact
`26/24/6/5/4/4/5/4 + epilog cuda:0` placement. Its 259-token natural gate passed
at 25.20 decode tok/s (`unique=114`, ratio 0.440, max_run 1).

Key logs:

- 16k: `/home/remichu/logs/glm-prod-launcher-16k-20260712.log`
- 32k: `/home/remichu/logs/glm-prod-launcher-32k-20260712.log`
- 64k anchor/fresh/natural: `/home/remichu/logs/glm-prod-launcher-64k-a-20260712.log`, `/home/remichu/logs/glm-prod-64k-fresh-{b,c}-20260712.log`, `/home/remichu/logs/glm-prod-64k-natural256-20260712.log`
- 128k eager anchor / graph winner / natural gate:
  `/home/remichu/logs/glm-prod-launcher-128k-pipeline-r4-20260712.log`,
  `/home/remichu/logs/glm-prod-128k-graph-final-20260712.log`,
  `/home/remichu/logs/glm-prod-128k-outergraph-natural256-20260712.log`

Production commits are `2cac477` (resolver), **`eb7fad3`** (validated profiles,
128k YAML, experiment matrix, and adoption docs), and **`892b5c5`** (128k graph
promotion). To remove the unified preset, revert `892b5c5`, then `eb7fad3`, then
`2cac477`.
The retained `GLM/run_3bpw_64k_baseline.sh` is only a 64k reproducer, not a
universal rollback. Do not restore the universal 64k flag bundle; it corrupts
16k generation.
