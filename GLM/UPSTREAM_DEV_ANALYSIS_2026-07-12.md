# Upstream `origin/dev` Review for GLM-5.2

**Date:** 2026-07-12 09:33 +08
**Upstream tip fetched:** `1d44bd6279b5e48f114ae77d6a140af1a035009e`
**Previously reviewed tip:** `b737db93227250026abf14d23df33633ca287cc0`
**Original safe integration branch:** `integration/glm5.2-upstream-dev-20260712-r2`

**Current unsafe integration branch:** `integration/glm5.2-upstream-dev-unsafe-20260712`

**Landed production branch:** `production/glm5.2-unified-preset-20260712`

**First-pass anchor:** `790cb56`

**Non-GLM continuation validation anchor:** `0f970c7`

## 64k integration regression fixed (2026-07-12 15:08 +08)

The initial exact-64k production runs at `456b3a4` retained raw speed but
collapsed generation to repeated `!` tokens in two fresh processes. Isolation
showed that eager decode was coherent, each cuda:2/cuda:3 graph was coherent
alone, and their composition failed. Disabling the inner BC wrapper did not
help, ruling out the new bias graph-parameter patching.

The GPT-OSS shared-runtime port had changed the down-projection Hadamard scratch
for every BlockSparseMLP from the established in-place activation buffer to the
gate buffer. That separate scratch is required for biased/padded/OAI experts,
but it needlessly changed GLM's unbiased aligned captured arithmetic contract.
The fix preserves separate scratch for the GPT-specific cases and restores the
legacy alias only for unbiased aligned SiLU/GELU experts, in both the C++ BC and
raw Python quantized paths.

After a full SM86/89/120 extension rebuild, focused GPT/shared-runtime tests
passed 6/6. Two fresh exact-64k all-graph production runs passed coherently at
`1644.2 / 28.37` and `1638.4 / 28.35` prefill/decode tok/s. The temporary
cuda:3-eager mitigation (`1655.4 / 27.46`, coherent) is not needed. The 64k
promotion blocker is resolved; see the final investigation entry in
`GLM/experiment_result.md` and logs under
`/home/remichu/logs/glm-updev-64k-*20260712.log`.

## Unsafe integration checkpoint (CURRENT — COMPLETE)

The explicitly reopened unsafe/shared-runtime range is complete. Start here
only to inspect a later upstream advance; do not replay the completed ports,
return to the older production continuation instructions below, or touch the
dirty original worktree.

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2-upstream-dev-20260712
git switch integration/glm5.2-upstream-dev-unsafe-20260712
git status --short --branch
git log --oneline -15
git rev-parse origin/dev
```

The branch contains learned-attention-sink implementation checkpoint `bc620aa`,
which is now CUDA-validated as documented below. Upstream was still exactly
`1d44bd6279b5e48f114ae77d6a140af1a035009e` after the final 14:03 +08 fetch;
`1d44bd6..origin/dev` was empty.
Completed unsafe units, which must not be replayed, are:

- YaRN truncate support: `4c6a08b`, validated by `9da13da`;
- GatedRMSNorm/TP import repairs: `e87e09e` and `da78610`, validated by
  `0dd4260`;
- native TP BF16 conversion: `945fdec`, corrected to ties-to-even by
  `d48411b` and verified against PyTorch on both RTX PRO 6000 ranks;
- stable TP MoE bsz1 broadcast buffers: `9b43bff`, validated by `8f2088e`;
- shared Linear MXFP4 and non-128 padding: `da5b060`, hardened and validated by
  `d0e6f50`.
- learned attention sinks: implementation `bc620aa`, CUDA validation
  `f4bf86a`.

### Learned attention sinks — CUDA validated

Upstream `4b74996` cannot be cherry-picked mechanically. Its base has a much
newer 2,073-line quantized-cache Triton attention stack plus optional C++/BC
attention files that do not exist locally. The mechanical probe was aborted.
The checkpoint instead ports only the prerequisite sink contract onto the
local stack:

- `AttnArgs` and the dispatcher accept per-query-head `sinks`;
- unsupported FlashAttention, torch, xFormers, and scalar backends decline sink
  requests rather than silently ignoring them;
- both existing local paged-Triton kernels include the learned sink in the
  softmax denominator;
- the wrapper validates sink shape/device and normalizes dtype/contiguity;
- `tests/test_attention_sinks.py` compares both short and long-query CUDA paths
  with a direct PyTorch reference.

The next session completed the missing CUDA validation. The isolated short and
long-query comparisons passed **2/2**, then the accumulated regression suite
passed **31/31**. Logs:

- `/home/remichu/logs/glm-updev-attn-sinks-20260712.log`
- `/home/remichu/logs/glm-updev-attn-focused-20260712.log`

The production GLM model uses MLA rather than generic Attention, so no GLM
benchmark was needed for this isolated prerequisite. The exact completed tmux
command was:

```bash
mkdir -p /home/remichu/logs
tmux new-session -d -s glm-updev-attn-sinks-20260712 \
  "bash -lc 'set -o pipefail; cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2-upstream-dev-20260712; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=\$PWD /home/remichu/miniconda3/envs/exl_glm/bin/python -m pytest -q tests/test_attention_sinks.py 2>&1 | tee /home/remichu/logs/glm-updev-attn-sinks-20260712.log'"
tmux capture-pane -pt glm-updev-attn-sinks-20260712 -S -80
```

This worktree has a locally rebuilt ignored
`exllamav3_ext.cpython-312-x86_64-linux-gnu.so` (SM86/89/120); keep
`PYTHONPATH=$PWD` and confirm any extension-backed test imports this worktree,
not the original tree. The accumulated focused suite was:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m pytest -q \
  tests/test_attention_sinks.py tests/test_linear_mxfp4_padding.py \
  tests/test_block_sparse_mlp_tp_buffers.py tests/test_tp_import_regressions.py \
  tests/test_gated_rmsnorm_tp_import.py tests/test_rope_yarn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

### GPT-OSS shared-runtime stack — source port and focused CUDA gate complete

The conflict-resolved source stack is committed:

- `c045706` ports parent `4857d9b` while preserving local GLM/MiniMax GEMV,
  profiling, TP routing, and generic-attention behavior. It deliberately does
  not resurrect the absent C++/BC attention or newer quantized-cache stack.
- `39e4fce` ports bsz1 bias graph patching from `47c2d47`, adapted to both the
  local GEMV and mgemm graph layouts.
- `5d2028b` ports final packed-row expert indexing from `635bae6` and includes
  the expert-range prerequisite required for expert-parallel bias tables.
- `03d92da` carries the remaining hidden prerequisite from `f1a467b`: learned
  sink TP slicing and preservation of unsplit unpadded Linear dimensions.

The full 72-unit SM86/89/120 extension rebuild passed. Python confirmed it
loaded this worktree's newly rebuilt 252,852,944-byte `.so` and exposed the new
OAI SwiGLU and BlockSparse bindings. Focused validation passed **38/38**, adding
direct CUDA OAI activation and biased-router reference tests plus TP padding
invariants. Logs:

- `/home/remichu/logs/glm-updev-gptoss-build-20260712.log`
- `/home/remichu/logs/glm-updev-gptoss-focused-20260712.log`

Per Meo, GPT-OSS model execution is not an objective; focused shared-runtime
coverage is sufficient for that architecture-specific path. The final
production GLM gate passed coherently at **1350.4 prefill tok/s** (TTFT
**12.133 s**) and **22.57 decode tok/s**, `unique=41`, `max_run=1`. This is
-0.54% prefill and -1.91% decode versus the clean 1357.8/23.01 control, inside
the established 3% no-regression gate. Final log:
`/home/remichu/logs/glm-updev-gptoss-glm16k-20260712.log`.

The reviewed `origin/dev` range is therefore caught up through `1d44bd6` by
selective, validated ports. This is not a blanket merge: unrelated newer
quantized-cache/BC-attention infrastructure remains deliberately absent.

## Next-session continuation checkpoint

Start here; do not replay the completed phases below.

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2-upstream-dev-20260712
git switch production/glm5.2-unified-preset-20260712
git status --short --branch
git fetch origin dev
git rev-parse origin/dev
git log --oneline 1d44bd6..origin/dev
```

The clean local production branch must contain continuation validation commit
`0f970c7`. The last reviewed upstream tip is `1d44bd6`. If upstream advanced,
review only `1d44bd6..origin/dev`; do not redo the `b737db9..1d44bd6`
analysis. Create the next integration branch from the current clean production
HEAD, not from an older frozen branch:

```bash
git switch -c integration/glm5.2-upstream-dev-next2
```

Meo's priority for the continuation is **fast adoption of upstream changes that
do not affect GLM inference**. Route candidates by actual reachability:

1. Frontend/chat, architecture-specific non-GLM, conversion-only, docs, and
   other code not imported or executed by the GLM runtime: inspect the diff,
   cherry-pick cleanly, run focused/static tests, and commit. **Do not run a GLM
   model benchmark for these changes.**
2. Serving/shared-generator changes that can affect Gallama request handling
   but not model math: run focused async/serving tests. Benchmark only if the
   patch changes model execution or scheduling measured by the benchmark.
3. Shared modules/kernels actually reached by GLM inference: use the single
   production sparse/high-context gate appropriate to that path, with both
   prefill/decode and coherent `gen:` output. Do not run a full context matrix
   unless the change is context-dependent.
4. TP-only changes remain deferred until TP work is explicitly reopened; do
   not spend production LS benchmark time on code the active topology cannot
   exercise.

Preserve these local invariants during future cherry-picks:

- no blanket merge/rebase of `origin/dev`; the old merge base and locally
  rewritten CUDA paths still make that unsafe;
- new conversion jobs default to MUL1, but resume without an explicit
  `--codebook` preserves the recorded codebook; keep
  `tests/test_convert_codebook_policy.py` passing;
- AsyncGenerator cancellation wakes blocked consumers and cannot let one
  undrained queue wedge other jobs; keep `tests/test_async_generator.py`
  passing;
- RMSNorm fused residual-in requires both inputs contiguous; keep the focused
  non-contiguous routing/parity coverage;
- never touch or merge through the dirty original worktree at
  `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.

Already completed; do not cherry-pick again: upstream `e0bcd47`, `62598fc`,
`386c467`, `cb26d95`, `f3c8b75`, `f394db2`, `978b15b`, `6af1873`, `d8cd7fe`,
`74b3cec`, and `afb59b8`. The definitive same-session 32k A/B for the first
runtime integration proved no slowdown:
`eb70368` = 1627.7 prefill / 20.19 decode; integrated `750986d` = 1613.8 /
20.25, both coherent. Do not rerun that A/B unless later runtime code changes.

Key validation logs:

- RMSNorm candidate:
  `/home/remichu/logs/glm-updev-rmsguard-16k-20260712.log`
- Async candidate:
  `/home/remichu/logs/glm-updev-asyncfix-16k-20260712.log`
- Combined/MUL1 candidate:
  `/home/remichu/logs/glm-updev-mul1default-16k-r2-20260712.log`
- Definitive 32k old/new A/B:
  `/home/remichu/logs/glm-updev-ab-old-eb70368-32k-20260712.log` and
  `/home/remichu/logs/glm-updev-ab-new-750986d-32k-20260712.log`
- Non-GLM continuation focused gate:
  `/home/remichu/logs/glm-updev-next-focused-r2-20260712.log`

## Unsafe continuation reopened — YaRN port validated (2026-07-12 13:00-13:07 +08)

Meo explicitly reopened the deferred unsafe/shared-runtime work on branch
`integration/glm5.2-upstream-dev-unsafe-20260712`. Continue incrementally; this
does not authorize a blanket merge of `origin/dev`.

- `4c6a08b` ports upstream `a73786c`, adding the YaRN `truncate=false`
  fractional correction range while preserving truncation as the default.
- `tests/test_rope_yarn.py` directly verifies default compatibility and both
  formulas on CPU; 2/2 focused tests pass.
- The production GLM config uses `rope_type: default`, so this branch is not
  executed by GLM. A 16k candidate run nevertheless collapsed to 51 repeated
  `!` tokens at 1392.1/22.74. An immediate parent control passed coherently at
  1357.8/23.01, and a fresh candidate retry passed coherently at 1326.7/22.67,
  within -2.29%/-1.48% of the control. All samples remain documented in
  `GLM/experiment_result.md`.
- Logs:
  `/home/remichu/logs/glm-updev-yarn-16k-20260712.log`,
  `/home/remichu/logs/glm-updev-yarn-parent-16k-20260712.log`,
  `/home/remichu/logs/glm-updev-yarn-retry-16k-20260712.log`, and
  `/home/remichu/logs/glm-updev-yarn-focused-20260712.log`.

Next, audit the TP/module-import fixes (`010fa7f`, `8436248`) as a coherent
focused-test stack before touching the much larger GPT-OSS/shared-MoE CUDA
parent. The MoE graph/index fixes `47c2d47` and `635bae6` depend on that parent
and must not be spliced into the locally rewritten kernels standalone.

### TP/module-import stack validated (2026-07-12 13:07-13:13 +08)

- `e87e09e` ports `010fa7f`: imported GatedRMSNorm weights now rebuild the BC
  object needed by graphed TP consumers.
- `da78610` ports `8436248` with conflicts resolved around local Attention and
  EXL3 code. It keeps local sparse/indexer/fused logic, performs generic split
  cache lookup before decode routing, adopts the complete local Linear inner
  shape, and makes NullConfig fallback explicit/lazy.
- New focused TP-import tests plus existing invariants pass **25/25**. The
  first fixture-only run was 24/25 because synthetic Attention params lacked
  required cache metadata; the corrected fixture passed unchanged code.
- The shared-Module 16k gate passed coherently at **1351.7 prefill / 22.71
  decode tok/s**, `unique=41`, `max_run=1`, within -0.45%/-1.30% of the clean
  parent control. Logs:
  `/home/remichu/logs/glm-updev-tp-import-focused-20260712.log` and
  `/home/remichu/logs/glm-updev-tp-import-16k-20260712.log`.

Next candidate is native all-reduce rounding `2aa9b16`. Verify its claimed
rounding rule against BF16 tie cases before adopting it: the raw upstream
`+0x8000` implementation is round-half-up, not IEEE round-to-nearest-even.
Do not benchmark LS production as proof of that native-TP-only path.

### Native TP rounding port corrected and validated (2026-07-12 13:14-13:24 +08)

- `945fdec` ports upstream `2aa9b16`, but the raw patch failed midpoint audit:
  `+0x8000` rounded even BF16 ties upward by one ULP.
- The retained follow-up uses `0x7fff + retained_lsb` in CUDA, AVX2, and
  AVX-512, matching PyTorch/IEEE round-to-nearest-even.
- The first two-GPU probe accidentally loaded the original worktree's
  precompiled `.so` and reproduced the half-up failure on 32/64 lanes. A clean
  72-unit local build for SM86/89/120 then ran the same native TP probe against
  this worktree's `.so`; both RTX PRO 6000 ranks and FP32/FP16/BF16 inputs
  matched PyTorch exactly across positive and negative tie-even/tie-odd cases.
- Logs:
  `/home/remichu/logs/glm-updev-native-rne-20260712.log`,
  `/home/remichu/logs/glm-updev-native-rne-build-20260712.log`, and
  `/home/remichu/logs/glm-updev-native-rne-local-20260712.log`.

Next candidate is TP MoE stable broadcast storage `b80d461`. Validate pointer
stability and repeated graph-visible updates with a focused constructed module;
do not claim production benefit because the active production topology is LS.
The GPT-OSS parent and its shared CUDA follow-ups remain a separate high-risk
dependency stack.

### TP MoE stable broadcast buffers validated (2026-07-12 13:24-13:27 +08)

- `9b43bff` ports `b80d461`, adapted so only ranks that do **not** take the
  local routing branch reuse persistent bsz1 broadcast targets.
- Focused coverage proves both tensor addresses remain stable across successive
  broadcasts while the second call refreshes indices and FP16 weights.
- Combined TP-import/MoE/YaRN/MiniMax focused suite passed **25/25**; log:
  `/home/remichu/logs/glm-updev-moe-bcast-focused-20260712.log`.
- No GLM model run: production LS routes locally and cannot execute this branch.

The next unresolved unit is no longer a small standalone port. Upstream
`4857d9b` introduces GPT-OSS through 22 files and rewrites shared activation,
attention, routing, graph, and BlockSparseMLP ABIs; `47c2d47` and `635bae6`
then repair its bsz1 graph patching and expert-parallel bias indexing. Review
and validate those three as one stack. Do not apply the two follow-ups without
their parent.

### Shared Linear MXFP4/padding dependency validated (2026-07-12 13:27-13:34 +08)

- `da5b060` ports `721b164`, enabling GPT-OSS MXFP4 dequant-on-load and
  non-128-aligned Linear dimensions.
- Local hardening precomputes whether input padding is needed, keeping aligned
  GLM and already-padded MoE forwards off the runtime width/pad path.
- Focused MXFP4/padding plus accumulated invariants pass **29/29**.
- The raw candidate's first coherent run was 1365.8/21.42 and missed the decode
  gate. Hardened R2 passed coherently at **1383.3 prefill / 23.59 decode tok/s**,
  +1.88%/+2.52% versus the clean 1357.8/23.01 parent control. Preserve both
  samples; do not claim the R2 variance as a speed optimization.
- Logs:
  `/home/remichu/logs/glm-updev-mxfp4-linear-focused-r2-20260712.log`,
  `/home/remichu/logs/glm-updev-mxfp4-linear-16k-20260712.log`, and
  `/home/remichu/logs/glm-updev-mxfp4-linear-16k-r2-20260712.log`.

The GPT-OSS parent dependency is now present. Before cherry-picking `4857d9b`,
make an explicit conflict inventory against local activation, add/graph,
routing, BlockSparseMLP, Attention, and MultiLinear rewrites. Preserve the GLM
no-bias path exactly and require a rebuilt extension plus the production sparse
gate after the parent and its two correctness follow-ups are combined.

## Continuation pass — non-GLM ports validated (2026-07-12 12:42-12:45 +08)

`origin/dev` was fetched again and remained exactly at the reviewed tip
`1d44bd6`; there was no new `1d44bd6..origin/dev` range. Per Meo's priority,
the continuation instead ported the remaining independent changes from the
already-reviewed range that are unreachable from GLM model math:

- `3938879` ports `cb26d95`, using `reshape()` for non-contiguous output in the
  generic `Attention` module. GLM instantiates `MLA`, not this class.
- `50468f1` ports `f3c8b75`, keeping an incompatible optional Formatron install
  from breaking package import.
- `a95773b` ports `f394db2`, rewinding recurrent state after extended atomic-MM
  prefill. GLM jobs have no recurrent state, so the added branch is inactive.
- `2b4cbff` ports `978b15b`, recognizing safetensors `U8` metadata. Production
  GLM checkpoint tensors do not use this dtype.
- `6bddc74` ports `6af1873`, adding MXFP4 dequantization and explicit HF-device
  selection to `eval/ppl.py`. Its one conflict preserved the local, more robust
  `next(_model.parameters()).device` selection.
- `a29c808` ports `d8cd7fe`, restoring the Pydantic aliases needed by Formatron.
- `dfcd9d0` ports `74b3cec`, removing the obsolete Pydantic cap and aligning
  optional package metadata.
- `9e967e8` ports `afb59b8`, raising only the example chat CLI's default cache
  and response sizes.

Focused validation passed **25/25** tests, including new U8 and Formatron-error
coverage plus the existing AsyncGenerator, conversion-resume, variant-loader,
and generic-attention toggle suites. Python compilation, `eval/ppl.py --help`,
`examples/chat.py --help`, and `git diff --check` also passed. The final log is
`/home/remichu/logs/glm-updev-next-focused-r2-20260712.log`. An initial version
of the new Formatron test intercepted the local relative module import and
failed 1/25; narrowing the simulated failure to absolute third-party imports
fixed the test harness, after which the unchanged code passed.

No GLM benchmark was run: the two runtime-looking hunks are statically outside
the GLM path (`Attention` versus `MLA`, and non-null recurrent state), while the
rest are optional-filter, loader-dtype, evaluator, packaging, or example-only
changes. This follows the continuation routing policy above and avoids spending
GPU time on code the production model cannot execute.

Still deferred: TP-only `2aa9b16`, `b80d461`, and `8436248`; shared YaRN
`a73786c`; Gemma4's multi-file `449ea5b`; GPT-OSS/Harmony and `/python` frontend
commits that depend on the unported GPT-OSS stack; and the shared kernel/paged-KV
series. Do not cherry-pick the eight commits listed above again.

## Final status — COMPLETE (selective ports only)

The unified production preset was completed at `eb70368`, after which the
selective integration resumed on a fresh branch. The full upstream branch was
not merged or rebased. Three low-risk commits were ported in the planned order:

- `020381a` ports `e0bcd47`, the RMSNorm contiguous-input safety guard;
- `075a7d2` ports `62598fc`, AsyncGenerator cancellation/error fan-out; and
- `bf7f094` ports `386c467`, the MUL1 new-conversion default.

Validation and local hardening commits are `3bf63bb`, `9bfdafa`, `49cd779`, and
`4a3bd80`. The conversion tests exposed that upstream's raw argparse default
would silently replace a recorded MCG codebook on resume; `49cd779` keeps MUL1
as the resolved new-job default while preserving existing resume state unless
the user explicitly overrides it.

Focused final audit passed 19/19 pytest cases, all RMSNorm CUDA parity cases,
shell syntax, Python compilation, and `git diff --check`. The combined 16k
production gate passed at 1325.9 prefill tok/s / 22.79 decode tok/s with
coherent generation (`unique=41`, `max_run=1`), within the predeclared 3% gate
versus 1358.8 / 22.65. A final same-session 32k A/B measured old `eb70368` at
1627.7/20.19 and new `750986d` at 1613.8/20.25: -0.85% prefill and +0.30%
decode, proving no integration slowdown. Meo stopped the remaining 64k/128k
matrix because AsyncGenerator and conversion policy do not execute in GLM
inference and the RMSNorm runtime hunk was already directly gated. Exact
commands and logs are in `GLM/experiment_result.md`.

The TP-only candidates `2aa9b16`, `b80d461`, and `8436248` remain deliberately
deferred, and all architecture-specific/paged-KV changes remain skipped. This
is the completed intended result, not unfinished blanket-merge work.

## Historical status — paused before all upstream ports

The required pre-port 16k baseline ran on runtime code identical to production
HEAD `0371f11` and failed generation quality with 51 repeated `!` tokens. The
failure is recorded in `GLM/experiment_result.md` and commit `8b565bf`. No
upstream candidate has been cherry-picked.

Meo clarified that “production” must mean one user-facing setting that works
regardless of context length. The current tree has context-specific promoted
presets, and the exact 64k runner is not a universal 16k/32k/64k/128k preset.
Therefore this entire selective-port plan is paused. Complete
[`UNIFIED_PRODUCTION_PRESET_PLAN_2026-07-12.md`](UNIFIED_PRODUCTION_PRESET_PLAN_2026-07-12.md)
first. Resume here only after the unified production launcher and context matrix
are committed and quality-gated.

## Decision

Do not merge or rebase the full upstream `dev` branch into the GLM production
branch. The branches still share the old `c5d9c65` merge base and a merge-tree
probe reports 43 conflicts, including the locally rewritten GEMV, MUL1 int8
GEMV, MoE, attention, RMSNorm, and transformer paths.

Use the integration branch for selective ports. Keep the production
`glm5.2-mtp-allocator-fix` worktree untouched until each candidate passes the
16k sparse fast-iterate gate with both prefill/decode throughput and coherent
generation.

## New range

`b737db9..1d44bd6` contains 39 commits. Most add GPT-OSS, Gemma4 TP, recurrent
SWA, learned attention sinks, or generic quantized paged-cache support. These do
not run in GLM's production latent-MLA + DSA sparse path.

## Reviewed candidate disposition for the completed first pass

1. **`e0bcd47` — RMSNorm contiguous-input guard: LANDED.**
   GLM already ported the parent fused residual-in optimization and measured a
   decode win. This follow-up prevents the fused kernel from being selected for
   non-contiguous tensors. It is a correctness hardening change with no expected
   cost on the normal contiguous path.

2. **`2aa9b16` — round-to-nearest BF16 native/CPU all-reduce: evaluate for TP.**
   The current local CPU reduce path truncates FP32/FP16 contributions to BF16,
   which introduces systematic bias at every TP reduction. The upstream change
   should improve numerical fidelity for pure/hybrid TP and may reduce deep-model
   accumulation drift. It does not benefit the current LS-only production
   placement and is not expected to improve speed.

3. **`b80d461` — stable bsz-1 MoE broadcast buffers: evaluate with TP graphs.**
   This keeps selected-expert and routing-weight addresses stable on TP ranks
   without the router. It is relevant to channel-split/pure-TP GLM decode graphs,
   where captured BC nodes can otherwise retain stale pointers. It does not help
   the present LS-only placement, and the local expert-split bsz-1 path often
   routes independently instead of broadcasting.

4. **`62598fc` — AsyncGenerator cancellation fix: LANDED.**
   This wakes cancelled consumers and prevents one disconnected/stalled client
   from blocking the shared async generator. It offers no model throughput gain,
   but can prevent stuck Gallama/HTTP generation jobs and improve multi-request
   reliability.

5. **`386c467` — make MUL1 the conversion default: LANDED + resume-hardened.**
   This aligns upstream defaults with GLM's production 3.0-bpw MUL1 policy and
   reduces the chance of accidentally producing a new MCG quant. Existing GLM
   quant launchers already request MUL1 explicitly, so existing models and speed
   are unchanged.

6. **`8436248` — TP NullConfig regression fix: take only with related upstream TP
   plumbing.** It includes useful import/dimension hardening, but the regression
   belongs to upstream's newer TP/module state. It is not a standalone GLM speed
   optimization. GLM hidden dimensions are already 128-aligned.

## Skip for the production GLM path

- `47c2d47` and `635bae6`: graph patching and indexing fixes for per-expert
  projection biases. GLM uses an e-score routing correction bias, not GPT-OSS
  per-expert gate/up/down biases, so these kernels are not exercised.
- `e9d2c75`, `95d3bde`, and `5abaac7`: generic quantized paged-KV/DFlash cache
  paths. Production GLM uses latent MLA and DSA caches. The local DFlash verifier
  is already a documented no-go and these changes are not a new verifier-forward
  lever.
- GPT-OSS, Gemma4, recurrent SWA, learned attention-sink, MXFP4, and chat-console
  commits: architecture or frontend specific; no GLM MLA/DSA benefit.

## Completed first selective merge plan (historical; do not rerun)

### Objective and success criteria

Integrate only the low-risk upstream changes that benefit the current GLM tree.
Do not create a merge commit with `origin/dev`, do not rebase onto it, and do not
resolve the 43-conflict blanket merge. A candidate is complete only when:

- its focused correctness tests pass;
- the single production sparse benchmark reports **both prefill and decode**;
- the `gen:` output is coherent and non-degenerate;
- the exact command, GPUs, placement, cache/context/chunk settings, throughput,
  TTFT, and quality are recorded in `GLM/experiment_result.md`; and
- the candidate and its validation record are committed before starting the
  next candidate.

### Phase 0 — enter the isolated worktree and freeze the source range

Use the already-created worktree and branch:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2-upstream-dev-20260712
git status --short --branch
git fetch origin dev
git rev-parse origin/dev
```

Expected starting branch is `integration/glm5.2-upstream-dev-20260712`; the
review commit is `fa1788d` and this merge plan is committed immediately after
it. Confirm both with `git log -2 --oneline`. The analyzed upstream tip is
`1d44bd6279b5e48f114ae77d6a140af1a035009e`. If `origin/dev` has advanced, stop
and review only `1d44bd6..origin/dev` before porting anything new. Do not silently
expand the source range.

Read `AGENTS.md`, `GLM/README.md`, and this file before editing. Confirm the
original `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2` worktree is still left
alone; it contained unrelated uncommitted work when this integration branch was
created.

### Phase 1 — establish one same-session 16k production baseline

Before changing code, run one 16k sparse/high-context benchmark with the
production 3.0-bpw MUL1 model and an exact placement YAML. Use the current
production environment from `GLM/run_3bpw_64k_baseline.sh`, but invoke
`GLM/bench_step3_decode_vs_ctx.py` with `--lengths 16384`, `--n_warm 4`,
`--n_meas 48`, and `--max_chunk 2048`. Keep `EXL3_INT8_GEMV=1`. Do not use
autosplit for this reference. Use
`GLM/glm5_2_placement_8gpu_3bpw_64k.yaml` with the runner's pinned reserve and
GPU mask.

Do **not** execute `GLM/run_3bpw_64k_baseline.sh` unchanged: it hardcodes both
64k and the original worktree in `PYTHONPATH`. Copy its environment into the
tmux command, change the length to 16k, and set
`PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2-upstream-dev-20260712`
so the benchmark actually imports the integration branch.

This is a long GPU task, so launch it in tmux and log it under
`/home/remichu/logs/`, for example session/log prefix
`glm-updev-base-16k-20260712`. Check it with bounded `tmux capture-pane` or
`tail`; do not remain attached. Record the result in `GLM/experiment_result.md`
and commit that baseline record before the first port.

The baseline is a no-regression reference for this merge session, not a new
production record unless it beats the existing target and passes quality.

### Phase 2 — port `e0bcd47` first (required RMSNorm safety follow-up)

Use a source-attributed cherry-pick:

```bash
git cherry-pick -x e0bcd47
```

The expected code change is one condition in
`RMSNorm.can_fuse_residual`: require both tensors to be contiguous. Inspect the
diff and reject unrelated changes. Extend `GLM/test_rmsnorm_residual_fusion.py`
so a non-contiguous input is proven to take the safe unfused path while the
existing contiguous parity cases still pass.

Validation:

1. Run the focused RMSNorm test.
2. Run exactly one 16k production sparse benchmark in tmux with the Phase-1
   settings.
3. Require coherent generation and no meaningful prefill/decode regression
   versus the same-session baseline. Since normal production tensors are
   contiguous, no speed improvement is expected.
4. Update `GLM/experiment_result.md`, run `git diff --check`, and commit the test
   plus validation record.

If the cherry-pick conflicts, abort it and manually apply only the one-line
guard. If validation fails, keep the evidence, revert the candidate with
`git revert`, document the rejection, and stop before the next port.

### Phase 3 — port `62598fc` (serving cancellation robustness)

Cherry-pick `62598fc` separately with `-x`. Do not mix it with model or kernel
changes. Add focused async tests covering at least:

- cancellation while a consumer is blocked in `queue.get()` wakes and exits;
- a stalled/disconnected consumer does not block delivery to another job; and
- a generator exception reaches current jobs and jobs enqueued after the shared
  iteration task has failed.

Run the async tests, then run the same single 16k sparse benchmark in tmux as a
repository no-regression gate. Record both the focused test and the prefill,
decode, TTFT, and generation result in `GLM/experiment_result.md`. Commit the
tests and validation record separately from the upstream cherry-pick.

This phase is promoted for operational reliability only; do not claim a model
throughput improvement.

### Phase 4 — port `386c467` (MUL1 conversion policy)

Cherry-pick `386c467` separately with `-x`. Verify the diff changes only the
conversion CLI and resume/default preparation from `mcg` to `mul1`. Add or run a
small parser/config test proving:

- an unspecified codebook resolves to `mul1`;
- an explicit `--codebook mcg` remains supported; and
- resume/override behavior does not silently replace an explicitly recorded
  codebook.

No requantization is needed. Still run the one required 16k sparse no-regression
benchmark because this repository gates every code change with one fast-iterate
run. Record and commit the result. The benefit is preventing future accidental
MCG quants, not changing existing model speed.

### Phase 5 — explicitly defer the TP-only candidates

Do **not** port `2aa9b16`, `b80d461`, or `8436248` in the first merge session.

- `2aa9b16` changes the native/CPU-staged all-reduce path. Every current pinned
  GLM TP topology requires `tp_backend: nccl` (or the experimental
  `b12x_oneshot`), so the change would not be exercised by a valid production
  or hybrid TP benchmark. Reopen only with a viable native-backend topology and
  compare bounded quality plus prefill/decode on that exact placement.
- `b80d461` matters only for ranks that receive broadcast routing tensors inside
  bsz-1 TP graphs. Current production is layer-split, while the measured TP2
  hybrid is a documented 64k no-go. Reopen only with renewed TP graph work; then
  verify stable `data_ptr()` values and repeated graph replay quality before a
  speed gate.
- Local GLM already contains the NullConfig fixes needed by the July 8 TP probes.
  `8436248` also carries broader upstream attention/linear import changes, so
  taking it wholesale risks overwriting local TP dimension/cache behavior.
  Port a minimal hunk only if a focused reproducer demonstrates a remaining bug.

These deferrals are part of the merge result, not unfinished Phase-1 work.

### Phase 6 — final audit and handoff to the production branch

After Phases 2–4 pass:

1. Review `git diff 0371f11...HEAD` and confirm only the analysis/baseline docs,
   the three selected upstream ports, focused tests, and experiment records are
   present.
2. Run the relevant focused test set once more and `git diff --check`.
3. List the validated commit SHAs and tmux log paths in this file.
4. Do not merge into the original production worktree while it is dirty. First
   commit its unrelated work on its own branch.
5. If the production branch advanced from `0371f11`, create a fresh final
   integration branch from its new clean HEAD and cherry-pick only the validated
   commits in order. Do not rebase or merge all of `origin/dev`.
6. Run one final 16k sparse production benchmark after those validated commits
   land together. Log both throughput columns, TTFT, and generation quality,
   update `GLM/experiment_result.md`, and commit the final integration record.

Promotion order should remain:

```text
RMSNorm guard -> async cancellation -> MUL1 default
```

Stop immediately on CUDA errors, OOB indices, segfaults, repeated/degenerate
text, missing `gen:` output, or a material unexplained regression in either
prefill or decode. Do not compensate by changing placement, context, chunk size,
or sparse flags mid-comparison.

No performance experiment was run during this review or plan update, so no
speed claim or `experiment_result.md` entry is made here.
