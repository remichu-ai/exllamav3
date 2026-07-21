# Plan — Fixed-S=4 EXL3 direct-route MoE verifier for GLM-5.2 MTP

**Date:** 2026-07-13 +08

**Status:** closed NO-GO at Gate 0; no CUDA implementation attempted

**Production target:** GLM-5.2 3.0bpw MUL1, sparse 32k, single-user MTP D3/S=4

**Primary objective:** reduce the current eager target-verifier window from
`106.5 ms` to `<= 82 ms` while preserving acceptance and coherent generation.
This corresponds to approximately 35 tok/s at the measured `T=2.865`.

**Minimum useful result:** save at least `25 ms/window`. Do not promote a small
5-10 ms improvement as completion; that cannot reproduce the material advantage
of vLLM's fixed-shape MTP executor over an optimized S=1 baseline.

**Outcome (2026-07-13 01:30-01:33 +08):** the exact 32k D3/S=4 profile measured
the entire transformer MLP stack at only `18.569 ms/window`. This already
includes routed experts, routing, shared experts, norms, and the three non-MoE
MLPs. Subtracting measured route (`2.664`), shared (`3.925`), and norm (`1.135`)
leaves only a `10.845 ms/window` upper bound for routed experts plus the three
dense MLPs. Therefore routed MoE is far below the required `40 ms/window` Gate
0 ownership and even deleting every MLP operation could not save the required
`25 ms/window`. The plan is permanently closed on the current grouped-GEMV
stack. Reproducible runner:
`GLM/run_mtp_s4_moe_profile_32k.sh`; log:
`/home/remichu/logs/glm-mtp-s4-moe-profile32k-20260713.log`.

---

## 0. Executive decision

Investigate one materially new verifier-forward lever: a fixed-S=4 EXL3 MoE
executor that processes all `4 tokens x 8 routes = 32` routed expert slots in a
two-phase direct-route schedule.

This is not another attention, indexer, host-bookkeeping, or verifier-graph
experiment. Those paths have been measured and cannot supply the required
25-35 ms saving. The remaining credible kernel-sized cost is the routed MoE.

Proceed in this order:

1. profile the exact current 32k D3 production candidate and prove that routed
   MoE owns enough time to fund the objective;
2. capture real S=4 MoE inputs from SM120, SM89, and SM86 layers;
3. build a one-layer EXL3 direct-route microkernel prototype;
4. integrate it only if the captured-layer projection saves `>=25 ms/window`;
5. run 4k correctness and one decisive 32k end-to-end gate.

Do not begin with CUDA graphs. The eager kernel must first establish a material
win. Do not modify prompt prefill or S=1 decode.

---

## 1. Weight-format decision

### Short answer

The implementation uses the production EXL3 3.0bpw MUL1 weights. Native
Blackwell FP4 is out of scope for this plan because the current rig does not
have enough VRAM for a second/replacement model-format experiment alongside
the target, draft overlay, caches, and verifier workspaces.

The production checkpoint is EXL3 3.0bpw MUL1. Blackwell's native FP4 tensor-core
path expects weights stored in a compatible FP4/NVFP4 representation with its
scale/layout contract. An EXL3 3-bit trellis/MUL1 weight cannot enter that path
merely by choosing a different instruction.

The proposed production kernel should retain the existing EXL3 weights and port
the useful execution ideas from B12X:

- fixed M=4 specialization;
- direct routing without an expert histogram/sort;
- all 32 route tasks published together;
- gate and up computed in one FC1 phase;
- activation fused at the FC1/FC2 boundary;
- routing weights and per-token route reduction fused into FC2;
- fixed caller-owned scratch and graph-safe pointer topology.

### Why native FP4 is excluded

Converting the target MoE weights to native FP4 would be a separate model-format
project, not a kernel-only optimization:

- 4-bit weights require materially more storage than the 3.0bpw production
  quant. A rough full-model 1-bit delta at 744B parameters is about 93 GB before
  metadata; experts dominate the checkpoint, so even an experts-only conversion
  is likely tens of GB larger.
- The current completed rig has little spare memory under the exact 8-GPU model,
  target/draft FP16 caches, prefill workspaces, and MTP overlay. Duplicating EXL3
  and FP4 expert weights is not viable.
- Only logical cuda:0/1/2 are SM120. The 22 transformer layers on SM89/SM86
  still need an EXL3 implementation, so an SM120-only FP4 path cannot remove the
  full verifier bottleneck.
- Replacing rather than duplicating expert weights creates a new quant and
  correctness baseline and may prevent the 3.0bpw model from fitting/behaving as
  before.

Do not reconstruct, convert, benchmark, or retain NVFP4 expert weights during
this work. B12X remains an algorithmic scheduling reference only.

---

## 2. Why the current grouped path is not a true S=4 executor

Current code:

- `exllamav3/modules/block_sparse_mlp.py::_run_expert_mgemm_grouped`
- `exllamav3/exllamav3_ext/quant/exl3_gemv.cu::exl3_gemv_mgemm_gr_grouped`
- `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh`

The current helper correctly batches S rows and performs a per-token route
reduction, but compute remains three separate projection calls:

1. gate: input Hadamard -> expert GEMV -> output Hadamard;
2. up: another input Hadamard -> expert GEMV -> output Hadamard;
3. separate activation;
4. down: input Hadamard -> expert GEMV -> output Hadamard -> route reduction.

For S=4/top-k=8 this creates 32 route slots, multiple full grids, repeated input
transforms, global intermediate traffic, and many launch boundaries per MoE
layer. It batches bookkeeping but does not fuse the complete tiny-M MoE.

Do not optimize by sorting/grouping routes by expert first. With only 32 draws
over 256 routed experts, most selected experts occur once, so histogramming and
prefix scheduling add overhead without producing useful expert-local M. B12X's
tiny-decode design uses direct routing for this reason.

---

## 3. Candidate kernel architecture

### Inputs

- hidden rows `x`: `[4, hidden=6144]`, FP16;
- selected experts: `[4, 8]`, int64/int32;
- routing weights: `[4, 8]`, FP16/FP32;
- existing EXL3 gate/up/down trellis pointers and `suh/svh` metadata;
- production MUL1 metadata where present;
- optional local expert range for TP/EP slices.

### Fixed shape

- verifier rows: exactly 4;
- routes per token: exactly 8;
- total route tasks: exactly 32;
- activation: SiLU-gated;
- hidden/intermediate dimensions: GLM-5.2 production shapes;
- output: `[4, hidden]`, preferably FP32 accumulation before final cast/add.

Other shapes keep the existing path. Do not generalize the first kernel to
arbitrary batch, top-k, activation, or model architectures.

### Phase 1 — fused gate/up

One launch spans all 32 direct-route tasks and output tiles:

1. map route slot -> source token and selected expert;
2. apply the expert's required EXL3 input transform/scales;
3. stream gate and up weights together where the packed contracts permit;
4. accumulate gate and up in FP32;
5. apply `silu(gate) * up` before writing one route intermediate.

Gate/up input-transform reuse is allowed only when their real `suh`/qmap
contracts match. Capture and assert this instead of assuming it. If they differ,
retain two transforms inside the same launch and still remove Python/launch and
intermediate overhead.

### Phase 2 — fused down and route reduction

One launch spans all 32 route intermediates and hidden output tiles:

1. run the selected expert's down projection;
2. apply the route weight inside the kernel;
3. reduce the eight routes belonging to each of four tokens;
4. write four FP32/FP16 output rows.

Prefer a deterministic fixed-order eight-route reduction. Atomic FP32 scatter is
an optional diagnostic if needed for a speed ceiling, but it must not become the
correctness reference without repeated generation and bounded-delta gates.

### Shared expert

Keep the shared expert unchanged in the first prototype. Measure it separately.
Only fuse routed and shared paths if the routed-only kernel passes but the shared
expert prevents the end-to-end `>=25 ms/window` saving.

### GPU architecture coverage

The final candidate must cover:

- SM120: RTX PRO 6000 and RTX 5090;
- SM89: RTX 4090;
- SM86: RTX 3090.

Use the existing portable EXL3 CUDA inner operations first, with compile-time
architecture tuning where useful. An SM120-only implementation is a diagnostic,
not a promotion candidate, because 22/78 transformer layers remain on the tail.

---

## 4. Runtime boundary

Use one default-off experiment flag during development:

```text
GLM_MTP_S4_DIRECT_MOE=1
```

The flag may activate only when all are true:

- GLM target generic verify;
- `seqlen == 4` / D3;
- `num_experts_per_tok == 8` and the expected GLM dimensions;
- quantized EXL3 expert weights are loaded;
- fixed scratch capacity is available;
- verifier graphs are off during initial qualification.

It must not affect:

- non-MTP decode;
- production draft-only-verify;
- S=1 target decode;
- D1/S=2 or D2/S=3;
- prompt prefill;
- quantization/conversion;
- other architectures or MoE shapes.

Likely code surface:

- `exllamav3/modules/block_sparse_mlp.py` — narrow dispatch and fixed buffers;
- `exllamav3/exllamav3_ext/quant/exl3_gemv.cu` — host validation/launch;
- `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh` — fused FC1/FC2 kernels;
- `exllamav3/exllamav3_ext/bindings.cpp` — one extension entry point;
- `GLM/` — capture, microbenchmark, correctness, and full-model runners.

Do not patch B12X for the EXL3 production path. B12X is an algorithmic
scheduling reference only.

---

## 5. Phase 0 — current-stack cost proof

### Work

Profile the exact current 32k natural-text D3/S=4 eager verifier:

- production 3.0bpw MUL1 target and FP16-fusion draft overlay;
- exact 8-GPU placement `26/24/6/5/4/4/4/5`;
- physical mask `0,6,7,2,1,3,4,5`;
- FP16 cache >=33,280;
- sparse threshold 32,768;
- `EXL_BSM_F_THRESHOLD=5`;
- grouped small-S MoE, fast accept, verifier graphs off;
- one synchronized profiling arm only, not a speed claim.

Record per window and per device class:

- routing and route publication;
- gate input transform/GEMV/output transform;
- up input transform/GEMV/output transform;
- activation;
- down input transform/GEMV/output transform;
- route reduction;
- shared expert;
- total `tb_mlp` and target forward;
- kernel-launch count and GPU idle gaps.

### Gate 0

Continue only if both are credible:

- routed MoE owns at least `40 ms/window`; and
- a two-launch kernel can plausibly reduce it to `<=20 ms/window`, with other
  measured removable launch/transfer costs making the total projection
  `>=25 ms/window`.

If routed MoE is already below 30 ms/window, stop. MoE alone cannot fund the
objective, and this plan must not grow into another whole-verifier graph project.

---

## 6. Phase 1 — real-layer capture and oracle

Capture one full routed-MoE call from each class:

- representative SM120 early/middle layer;
- representative SM89 layer;
- representative SM86 tail layer.

Each artifact must include:

- input hidden rows;
- selected experts and routing weights;
- local expert range/device metadata;
- gate/up/down packed-weight metadata identifiers;
- current gate/up/activation/down route intermediates;
- current four-row output;
- current component timings after warmup.

Use references to loaded weights rather than serializing the full experts. Save
small tensors plus enough model/layer metadata to load exactly one production
layer.

Correctness replay must reproduce the current path before kernel work starts.

---

## 7. Phase 2 — one-layer CUDA prototype

Implement only the two direct-route launches and fixed scratch needed by the
captured layer. Start on SM120, then port the same contract to SM89/SM86 using
the existing EXL3 primitives.

### Correctness gate A

For each device class and at least three real routing fixtures:

- all outputs finite;
- selected experts/routing weights unchanged;
- no invalid expert-pointer access;
- per-row cosine `>=0.9995`;
- maximum absolute output delta `<=0.03` before the residual add, unless a
  captured current EXL3 shape-order baseline justifies a documented bound;
- stable results after poisoning every unused scratch row;
- identical output across repeated calls when using fixed-order reduction;
- local-expert/empty-slice behavior matches the existing implementation.

### Speed gate B

Measure the complete current and candidate routed-MoE call, including transforms,
activation, reduction, and required scratch initialization.

Continue only if:

- each device-class candidate is at least 1.8x faster than its current S=4 path;
- SM120 is at least 2x faster; and
- placement-weighted projection is `>=25 ms/window`.

Do not compensate for a weak eager kernel with CUDA graph work.

---

## 8. Phase 3 — full-model 4k safety gate

Integrate behind `GLM_MTP_S4_DIRECT_MOE=1`, eager only.

Using one prefixed cache snapshot, compare current versus candidate through mixed
advances `4,1,3,2,4,2,1,3`:

- four verifier logits and exported hidden rows;
- all 78 transformer boundaries;
- all routed-MoE outputs;
- cache/rewind state;
- poisoned rejected rows;
- coherent short greedy continuation.

The candidate must not alter indexer selection or attention inputs before its
first MoE boundary. Stop on repeatable degeneration, OOB, cache corruption,
wrong local-expert dispatch, or unbounded residual growth.

This is a correctness diagnostic. Prefill/decode throughput is N/A unless a
separate normal benchmark arm is run.

---

## 9. Phase 4 — decisive 32k gate

Run in tmux with persistent logs. Same-process comparison:

1. production graphed non-MTP S=1 control;
2. current eager MTP D3 control;
3. direct-route-MoE eager MTP D3 candidate.

Configuration:

- natural WikiText prompt 32,768;
- max chunk 2,048;
- 4 warm + 256 measured requested tokens;
- exact target/draft/model/placement/mask above;
- FP16 caches >=33,280;
- sparse gather threshold 32,768;
- `EXL3_INT8_GEMV=1`, `EXL_BSM_F_THRESHOLD=5`;
- verifier and debug graphs off for both MTP arms;
- no profiling hooks.

Record every arm's prefill tok/s, TTFT, decode tok/s, `T`, p1/p2/p3,
conditional acceptance, derived verifier ms/window, peak VRAM, GPU names,
unique-token count, max run, and generated text.

### Gate C

Promotion continuation requires all:

- coherent, non-degenerate generation;
- candidate window `<=82 ms`;
- candidate window at least 20% below same-session eager MTP;
- candidate decode at least 15% above same-session eager MTP;
- candidate beats the production graphed non-MTP control by at least 10%;
- `T` and per-position acceptance show no material regression;
- prefill throughput no worse than 3%;
- no new OOM/cache-capacity regression.

Permanent NO-GO for this kernel route if the clean candidate remains
`>=95 ms/window` or projects below 10% end-to-end improvement after one rerun.

---

## 10. Confirmation and graph policy

Only after Gate C passes:

1. three fresh-process natural-text comparisons;
2. three fresh-process local-Python comparisons;
3. two consecutive requests to catch scratch/pointer lifetime bugs;
4. median prefill/decode/window/acceptance comparison;
5. one 64k production-like gate if the MTP prefill memory shape permits it.

Promotion requires all six candidate streams coherent and median decode
improvement `>=10%` over production graphed non-MTP.

There is no graph phase in the initial plan. If the eager two-launch kernel wins
materially and profiling shows launch overhead remains important, write a new
narrow plan to graph only the proven fixed S=4 MoE calls. Do not restore the
killed full-segment verifier graph.

---

## 11. Failure handling and rollback

- All runtime code remains default-off until promotion.
- Preserve the current grouped S-row path as oracle/fallback.
- Remove prototype dispatch/scratch/flags if Gate B fails.
- Do not create native-FP4 weights or duplicate the production experts.
- Do not modify S=1 decode or prompt prefill to make the experiment look better.
- Do not claim success from component latency alone; the final result must report
  both prefill and decode plus coherent generation.

---

## 12. Experiment discipline

- Run all GPU/model/profiling work in named tmux sessions with logs under
  `/home/remichu/logs/`.
- Update `GLM/experiment_result.md` after every probe, test, correctness gate,
  or benchmark.
- Pin exact placement for every reference comparison.
- Use one fast-iterate candidate per full-model performance run.
- Commit each completed phase after validation.
- Preserve unrelated dirty-tree files.

Suggested sessions:

```text
glm-mtp-s4-moe-profile32k
glm-mtp-s4-moe-capture
glm-mtp-s4-moe-sm120
glm-mtp-s4-moe-tail
glm-mtp-s4-moe-safety4k
glm-mtp-s4-moe-gate32k
```

---

## 13. Gate-0 resolution

Phase 0 is complete. Do not edit CUDA for this route.

The first deliverable is a current-stack 32k D3/S=4 profile that answers one
binary question: does routed MoE contain at least 25 ms/window of realistically
removable work after accounting for shared expert, attention/indexer, and the
mixed-GPU tail?

The answer is no: total MLP time is `18.569 ms/window`, routed work is bounded
above by `10.845 ms/window`, and both are below the required saving. Phase 1-4
are cancelled. Treat vLLM's remaining advantage as a model-format, topology,
and whole-runtime result that cannot be recovered by one EXL3 MoE kernel on the
present rig.
