# Handover — heterogeneous DSA indexer top-k backends

**Date:** 2026-07-10 +08
**Repo:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Design:** `GLM/HETEROGENEOUS_INDEXER_TOPK_BACKENDS_2026-07-10.md`
**Profile:** `GLM/DECODE_SPEED_NATIVE_IDX_PROFILE_2026-07-10.md`
**State:** portable selector implemented and evaluated; no backend promoted.
Production/default and `auto` both remain `exl`.

## Recommended path forward — 2026-07-10 18:29 +08 review (READ FIRST)

This section supersedes the "Next viable action" paragraph in the 18:14 update
wherever they conflict. It is based on a review of `GLM/experiment_result.md`
entries 13:02 through 18:18.

### Reframe: the selector is not the primary blocker

Three separate problems got entangled, and the framing "start over with a new
exact selector" addresses only the least urgent one:

1. **The known selector bug is already routed around.** The shared b12x/vLLM
   medium histogram path is provably wrong on the captured real layer-1
   W=32768 row, but the hybrid table avoids it — and at cache 33024, timed 32k
   decode runs entirely at W=33024, where the vLLM long-row path passed exact
   per-token selected multisets at **all 21 full-indexer layers** in the 14:50
   gated run. The known bug does not stand between us and 30 tok/s at 32k.
2. **The quality gate cannot attribute failures — this is the real blocker.**
   - The 13:10 entry proved the phrase loop pre-existed any selector change
     (identical token text in a legacy control recorded before `481592c`).
   - The documented background corruption rate is ~1/4 in the production
     config. The hybrid's record of 1 coherent / 1 degraded has ~44%
     probability under that base rate alone (P of >=1 failure in 2 runs at
     25%); the 18:11 failure is statistically indistinguishable from
     background and is **not** evidence against the hybrid selector.
   - The in-house ordered radix selector (13:16) passed exact set parity,
     deterministic ordering, tie validity, and changing-input graph replay,
     and was rejected purely on the same gate. Eager candidate B "passed" at
     unique=27 while radix "failed" at unique=30, over 51 tokens of a
     repetitive prompt. That pass/fail line is noise, not signal.
3. **Host instability blocks the repeat campaigns any promotion needs.** The
   `update_curr` scheduler Oops is kernel-memory corruption; it fired during
   sparse prefill before any new selector launched. Prime suspect is the
   NVIDIA open driver (recurring `kern_bus.c` teardown assertions), second is
   hardware (RAM). Userspace selector code cannot legitimately cause it.

The vicious cycle: the flake makes every gate need many repeats; host
instability makes many repeats unsafe; so every fast selector (radix, b12x,
vLLM, hybrid) burns on the same noisy gate and nothing promotes. Fix the
measurement and the host, not (first) the kernel.

### Execution order

**Step R1 — per-token selection oracle (build this before any further
full-model promotion run).** Instrument decode so every token dumps, per
full-indexer layer, the selected indices and values (plus periodic full score
rows) to disk; an offline verifier recomputes `torch.topk` and reports exact
set, value-multiset, and threshold-boundary checks per token. This extends the
existing `GLM_IDX_TOPK_ATTENTION_GATE` warmup-only diagnostic to every timed
token. It must work under captured segment graphs: D2H-copy the graph-owned
selection buffers after each replay. Oracle-instrumented runs are for
correctness only — run timing separately without it. This converts "was
selection correct?" from a 51-token vibes check into a deterministic per-token
proof, and it works on baseline `exl` runs too.

**Step R2 — objective quality gate.** Replace the 51-token unique-count check:
generate >=256 tokens from a realistic (non-repetitive) prompt, and add a
teacher-forced NLL comparison against the faithful eager reference over a
fixed text slice. Predeclare numeric pass thresholds before running gates.

**Step R3 — background-flake root cause on pure `exl`.** Run N>=6
oracle-instrumented baseline runs (production config, default backend). If
corruption appears while every per-token selection is provably exact — which
13:10 already suggests — the flake lives elsewhere (segment-graph replay
state, gather path, allocator), and every rejected fast selector becomes a
candidate again. Use the oracle dumps plus the NLL divergence point to
localize which token/layer first goes wrong. This is the top open item in the
repo memory and it now gates everything else.

**Step R4 — host stabilization, in parallel.** Upgrade the NVIDIA driver
branch and kernel (6.8.0-134 is old for Blackwell open-kmod work); run an
overnight memtest to rule out RAM; minimize model load/teardown cycles per
measurement (the bus assertions fire at teardown — one persistent process
serving several gates beats fresh-process-per-run where the protocol allows).
No unattended multi-run loops until one campaign completes cleanly.

**Step R5 — reconstruct and re-qualify the in-house ordered radix selector as
the primary candidate.** Important: the 13:02-13:19 multi-block radix-256 +
bitonic-ordering kernel was reverted before commit and is **not in git
history**; reconstruct it from the design/gate records in
`GLM/experiment_result.md` entries 13:02-13:19. Gate it first against the
captured fixture `/home/remichu/logs/glm-vllm-layer1-scores.pt` — a true radix
select on sortable keys is exact by construction (no histogram threshold
approximation) and must match `torch.topk` exactly there. If it passes, it is
a strictly better production candidate than the vLLM hybrid: in-house (no
Apache vendoring), no cooperative spin-wait launch, valid at all widths (16k
benefits too), ~86 us at 32k versus exl 484-600 us, and a plausible multi-row
path for MTP later. The validated hybrid (`exl` <=32768 / vLLM >32768) remains
the fallback candidate.

**Step R6 — single promotion campaign.** Winner candidate versus baseline,
N>=4 fresh runs each, every token oracle-verified (R1), objective quality
metric (R2), and the flake either fixed or its rate characterized well enough
(R3) that candidate-vs-baseline corruption rates are comparable. Promote as an
opt-in env first, not a default flip. Required outputs per the Success
definition below.

### Do not (review additions)

- Do not write a brand-new selector from scratch before the R5 fixture gate on
  the reconstructed radix design.
- Do not run any further full-model promotion gates judged by the 51-token
  unique-count metric.
- Do not treat a single degraded generation as disproof of a selector while
  the background flake is unexplained; equally, do not promote on a single
  coherent run.
- Keep default and `auto` on `exl` until R6 passes.

## Final implementation update — 2026-07-10 18:14 +08

The portable phase is complete as an **explicit diagnostic**, but failed
promotion:

- Vendored the rows<=32 vLLM persistent selector from commit `4e5ca89cfe98`
  with Apache-2.0 attribution, a caller-owned 1 MiB workspace, unconditional
  graph-captured workspace reset, and CUDA properties cached per device.
- `GLM_IDX_TOPK_BACKEND=vllm` is restricted to rows=1 active segment graphs.
  The default is `exl`; `auto` also resolves unconditionally to `exl` after the
  failed gates. Explicit `b12x_row` and `vllm` are diagnostics only.
- Rows=1 isolated gates passed SM120/SM89/SM86 at W=16k/32k/33024/64k/128k,
  including 500 changing-input/live-length graph replays per point. At W=33024,
  vLLM measured 16-23 us versus exl 484-600 us.
- Multi-row changing replay failed on both exl and vLLM; do not use the port for
  MTP/multi-row selection.
- The real layer-1 W=32768 GLM score row exposed a shared b12x/vLLM medium-path
  bug missed by random/tied gates: correct threshold 158.117889, but both chose
  880 values below it (overlap only 1168/2048). Exl was exact. Captured fixture:
  `/home/remichu/logs/glm-vllm-layer1-scores.pt`.
- A hybrid `exl` through W=32768 then vLLM at W=33024 passed all 21 real
  attention boundaries and reached 30.13 decode tok/s versus the fair exl
  segment-graph baseline 22.75 (+32.4%), with comparable prefill and coherent
  generation in one process. A post-reboot repeat reached 30.05 but generated
  repeated prompt fragments (unique=19), so speed is not valid for promotion.
- An intervening repeat triggered a host kernel Oops during sparse prefill,
  before any selector launch: Linux `update_curr` page fault in the benchmark
  Python process. The host froze until reboot. Causality is not proven, but no
  more full-model repeats are justified with this candidate/session.

All commands, attention metrics, crash evidence, and throughput/quality results
are in `GLM/experiment_result.md` entries from 14:32 through 18:14.

**Next viable action:** *superseded by the "Recommended path forward" review
section at the top of this document.* The oracle and host-stability points
below remain valid, but do not start by writing a new selector from scratch —
follow the R1-R6 order above (measurement and flake attribution first, then
re-qualify the reconstructed in-house radix selector against the fixture).
Original text retained for context: start from an exact selector that passes
the captured high-offset real-score fixture and avoids cooperative spin-wait
scheduling; before any full model retry, add a per-token real-score replay
oracle so corruption after graph capture is directly attributable; separately
resolve or bound the multi-GPU NVIDIA-driver/kernel teardown instability. Do
not change serving defaults or AGENTS.md.

## Implementation update — 2026-07-10 14:24 +08

The first SM120 phase is implemented but **not promoted**:

- `GLM/bench_idx_topk_backends.py` now provides static/tied/value-set,
  changing-input CUDA graph replay, rows 1/2/4, and latency gates.
- `GLM_IDX_TOPK_BACKEND=auto` is experimental. Default/rollback remains `exl`.
- `auto` uses b12x row only for active segment graphs on actual SM120 tensors,
  rows=1, and score width `<=32768`; everything else falls back to
  `ext.glm_idx_topk`. Forced `b12x_row` errors on unqualified calls.
- Both PRO 6000s passed rows 1/2/4 at W=16k/32k. The RTX 5090 passed rows=1
  stress (1000 changing replays) but failed rows=4, so runtime dispatch is
  conservatively rows=1 everywhere.
- b12x row failed exact tied-score selection at W=65536 and at the **actual
  cache-clamped 32k decode width W=33024**. At W=33024 it returned selected
  score counts `512/512/512/512` for values `60/61/62/63`, versus the correct
  `500/516/516/516`. This is a selected/rejected boundary failure, not merely
  unspecified tie indices.
- The full-model probe confirmed that a 32768 prompt with cache 33024 captures
  W=32768 for the first token, then W=33024 for timed decode. Consequently the
  experimental b12x table falls back for nearly the entire 32k measurement and
  provides no production speed win under current cache sizing.

Do not add `GLM_IDX_TOPK_BACKEND=auto` to AGENTS.md or serving defaults. The
portable vLLM persistent selector is now justified by the design's long-row
failure condition, but it is a separate phase: its kernel/launcher is roughly
1600 lines plus dependent headers and needs Apache-2.0 attribution, per-device
property caching, extension rebuilds, and the full gate. Exact commands and all
results are recorded in `GLM/experiment_result.md` entries at 14:02-14:24.

## Objective for the next session

**Superseded by the 18:14 final update above.** Do not execute the original
b12x/vLLM promotion sequence below unchanged; it is retained as historical
design context.

Recover the speed lost by faithful native IndexCache scheduling without any
cross-token approximation. Use the fastest validated top-k implementation for
each actual GPU architecture and length bucket:

```text
eager any SM       -> torch.topk
graph SM120        -> first candidate: b12x run_row_topk
graph SM89/SM86    -> current ext fallback, then vLLM/SGL winner
long SM120 rows    -> fastest validated b12x-row / corrected persistent / vLLM
```

Do not restore `GLM_IDX_AMORTIZE` or any stale cross-token selection.

## Why this is high leverage on the current placement

Pinned F7 map: `27/32/9/8/2` layers across PRO6000/PRO6000/5090/4090/3090.

```text
SM120 full indexers: layers 0,1,2,6,10,14,18,22,26,
                            30,34,38,42,46,50,54,58,62,66  = 19
SM89 full indexers:  layers 70,74                              = 2
SM86 full indexers:  none                                     = 0
```

Nineteen of 21 top-k calls per generated token can therefore use an SM120-only
kernel without changing placement.

Current profile anchor:

```text
32k faithful eager baseline: 20.57 tok/s, coherent
idx.topk: 4.90 ms/token, 232 us/call under region profiling
old extension microbench on 3090 at 32k: 611 us
rejected custom radix microbench at 32k: 39 us
```

The 39 us result proves headroom but its full-model generation failed. Do not
restore that prototype.

## Exact local sources

Primary SM120 candidate:

```text
/mnt/nvme2n1/gallama2/minimaxm3/b12x/
  b12x/attention/indexer/tiled_topk.py::run_row_topk
```

Portable long-row candidate:

```text
/mnt/nvme2n1/gallama2/minimaxm3/vllm/
  csrc/libtorch_stable/persistent_topk.cuh
  csrc/libtorch_stable/topk.cu
  tests/kernels/test_top_k_per_row.py
```

Alternative portable source:

```text
/mnt/nvme2n1/gallama2/minimaxm3/sglang/
  sgl-kernel/csrc/elementwise/topk.cu
  sgl-kernel/python/sgl_kernel/top_k.py
```

Do not start with FlashInfer. Its graph-safe path needs 128 KiB shared memory;
the current GPUs expose about 100 KiB, and installed FlashInfer 0.5.3 has no
`top_k` API.

## Important traps already identified

1. **Use b12x row top-k at 32k.** `run_persistent_topk2048` intentionally falls
   back to `torch.topk` when score width is `<=32768`.
2. **The graph is width-bucketed.** At T=32768 it uses W=32768; at T=32769 it
   captures W=65536. Backend selection may differ between these graph buckets.
3. **Pass live device length.** Use `_idx_score_tdev` / bound segment T state;
   score width W includes `-inf` padding beyond live T.
4. **Preallocate everything.** b12x needs caller-owned float values and int32
   indices. Never allocate or JIT compile inside outer graph capture.
5. **Warm every SM120 device.** A kernel compiled on cuda:0 is not sufficient
   evidence that capture works on cuda:1/cuda:2.
6. **Do not use b12x persistent unchanged.** Its current local inter-CTA path
   resets global state from CTA 0 inside the kernel without an unambiguous
   cross-CTA happens-before edge. vLLM fixed the same class of issue with an
   unconditional pre-launch `cudaMemsetAsync` captured in the graph.
7. **Fix vLLM device properties if ported.** Its source uses process-wide static
   `num_sms`/shared-memory values. Cache them by CUDA device in our heterogeneous
   process.
8. **Ordering can affect floating-point reduction.** Set equality is necessary
   but not the full gate. Compare the real gather-attention boundary and coherent
   generation.
9. **Do not hardcode layer numbers.** Dispatch from the tensor's real CUDA
   capability so alternate placements remain safe.
10. **Preserve Apache-2.0 attribution** for any vendored b12x/vLLM/SGLang code.

## Recommended implementation sequence

### Step 1 — isolated b12x microbench/correctness probe

Create `GLM/bench_idx_topk_backends.py` with:

- rows=1, k=2048, float32 scores, int32 lengths;
- caller-owned output values/indices;
- backends `torch`, current `exl`, and `b12x_row`;
- width buckets 16384, 32768, 65536, 131072;
- actual devices: one PRO6000, the 5090, 4090, and 3090 as applicable;
- eager and captured replay timing;
- exact set/value checks, no duplicates/OOB;
- changing-input and changing-live-length replay for hundreds of iterations.

Run in tmux and tee logs under `/home/remichu/logs` or `GLM/logs`. Update
`GLM/experiment_result.md` immediately after the run.

Success for this step: b12x is materially faster than the current extension on
SM120 and passes repeated changing-input graph replay.

### Step 2 — narrow SM120 integration

Modify only the graph-required top-k helper in `exllamav3/modules/mla.py`:

- add lazy b12x import;
- add capability-driven backend resolver;
- add `_idx_topk_values` and reuse `_idx_topk_out`;
- pass live int32 length tensor;
- warm b12x before segment capture;
- keep eager `torch.topk` unchanged;
- keep non-SM120 on `ext.glm_idx_topk`;
- add an explicit experimental backend env and rollback.

Suggested policy flag:

```text
GLM_IDX_TOPK_BACKEND=exl|b12x_row|auto
```

Do not make `auto` the production default until full-model promotion.

### Step 3 — attention-boundary gate

At representative full layers on cuda:0/cuda:1/cuda:2:

- compare b12x selected score multiset to `torch.topk`;
- compare actual sparse gather-attention output;
- measure ordering-only drift separately from selected-set drift;
- check finiteness and downstream layer/logit metrics.

This must precede interpreting a full-model generation branch.

### Step 4 — one 32k full sparse gate

Use the pinned F7 placement, reserve `8,8,4,1.5,2`, production sparse stack,
and outer segment graph. Do not run a full backend sweep. Compare the single
best SM120 candidate against the current faithful baseline.

Required output:

- prefill tok/s and TTFT;
- decode tok/s;
- exact model path, mask, placement, reserve, chunk, warm/measured counts;
- backend chosen per device/bucket;
- coherent generation line (`unique`, `max_run`, symptoms);
- experiment log entry.

### Step 5 — portable fallback

Only after SM120 passes:

- port the isolated vLLM persistent selector into the ExLlama extension;
- preserve pre-launch workspace reset;
- make device properties per-device;
- benchmark it against SGLang's selector on the 4090 and 3090;
- keep the measured winner per SM family/width;
- rerun one full 32k gate.

### Step 6 — long-row SM120 choice

At 64k/128k, compare only the strongest plausible SM120 candidates in the
isolated probe:

- b12x `run_row_topk`;
- vLLM persistent;
- corrected b12x persistent only if its state race is resolved.

Promote the fastest one that passes replay and attention gates. Then perform one
full sparse long-context validation, always reporting prefill and decode.

## Full-model command basis

Start from the production command in repository `AGENTS.md`, changing the 32k
requirements:

```text
--lengths 32768
--reserve 8,8,4,1.5,2
GLM_PREFILL_PIPELINE_GRAPH=0   # current faithful 32k placement requirement
GLM_DECODE_SEGMENT_GRAPH=1
GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
```

Confirm the current completed-rig graph baseline before replacing any result
row; the documented 20.57 native number is eager, while the completed-rig 32k
outer graph still needs a clean reference.

All long-running work must run in tmux with output logged.

## Success definition

The work is complete only when:

1. fresh per-token selection still runs at all 21 full-indexer layers;
2. every architecture has an explicit safe backend/rollback;
3. repeated CUDA graph replay is clean;
4. real attention-boundary metrics are bounded;
5. 32k full sparse generation is coherent;
6. decode beats the same-placement faithful baseline;
7. prefill and TTFT are recorded and not materially regressed;
8. docs, `GLM/experiment_result.md`, production env/baselines, and commits are
   updated.

## Do not do

- Do not reintroduce `GLM_IDX_AMORTIZE`.
- Do not claim quality from random top-k set parity alone.
- Do not install/build all candidate frameworks before testing the already
  available b12x row kernel.
- Do not use FlashInfer graph-safe top-k unchanged on this 100 KiB-SMEM rig.
- Do not edit unrelated dirty files or logs.
- Do not promote an isolated microbenchmark without a coherent full-model run.
