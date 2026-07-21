# Expert review proposal: C++/CUDA dispatch for the two-RTX-PRO EP island

**Date:** 2026-07-15 +08

**Status:** REVIEWED 2026-07-15 — verdict **DEFER / do not fund** for the
B1-B4 serving goal. The redirected bucketed-graph, b12x paged-indexer, and
batched-MLA experiments are also closed as production NO-GOs. Full verdict,
evidence, and EP re-entry conditions are in **section 18**.

**Scope:** GLM-5.2 routed-MoE decode on two RTX PRO 6000 Blackwell GPUs in one
process

**Owner decision requested:** whether a single asynchronous C++/CUDA EP
operation per MoE layer is a sound next experiment after the Python runtime
prototype failed

## 1. Executive summary

The two-PRO expert-parallel (EP) compute idea is still technically plausible,
but the existing implementation is a **NO-GO**. The ordered component probe
showed a real batch-four advantage: `420.998 -> 254.792 us` per routed-MoE
layer (`1.652x`). The full Python-integrated runtime did not preserve that
advantage. On the medium-26 model it changed synchronized S4 from `24.063` to
`25.631 ms` and S1 from `15.219` to `17.994 ms`.

The proposed materially different execution model is:

1. keep routing, transport, local expert launch, peer expert launch, return,
   and dependency management device-ordered;
2. replace the per-layer Python owner/peer dispatcher with one C++/CUDA call;
3. use fixed persistent buffers, streams, and event rings for B2/B3/B4;
4. leave B1 on the existing all-local production graph path;
5. attempt segment-graph capture only after the eager C++ operation passes.

This proposal is deliberately a bounded feasibility experiment. It does not
claim that removing Python dispatch will automatically make EP win. The old
runtime also failed a frozen S4 numerical comparison, and the second PRO may
compete with its own layer-split work. Both issues remain promotion blockers.

For the current concurrent B4 path, the safe workspace-slab candidate measured
`148.93 ms/step`, or `26.86` aggregate tok/s. A favorable EP projection is a
further `14-18 ms` reduction, approximately `131-135 ms/step` or
`29.6-30.6` aggregate tok/s. That would be useful but would not by itself reach
`35-40` aggregate tok/s. The `14-18 ms` range is a planning estimate from the
measured MoE share and component margin, not a measured full-model EP result.

**Post-review result (2026-07-15):** redirected item 1 passed its first exact
sparse gate. The vector-state B4 outer graph measured
`112.93 ms/step` / `35.42` aggregate tok/s, with four identical coherent
71-token streams and no OOB; B2 measured `71.14 ms` / `28.11` aggregate. This
lands inside the review's projected `95-115 ms` band and further weakens the EP
funding case. Its final three-wave admission/drain/cancel gate is nevertheless
a **production NO-GO**: after repairing an unsafe B2 -> B1 replay, three waves
were coherent and CUDA-safe, but distinct-tail B4 fell to a `27.72 tok/s`
median and graph memory grew on every wave. The cold API gate was therefore
skipped. A final fixed-B4 staging plus explicit graph-reset retry passed its
focused reset-memory micro-gate, but the exact model run faulted in the
canonical paged-indexer sidecar write before the first token; logical and
physical bounds passed, and an equivalent flattened write failed identically.
The retry was removed without another full gate. This does not reopen EP. The
subsequent exact 32k bsz1 b12x paged-
indexer gate also failed: **19.85 -> 18.37 decode tok/s** (`-7.5%`) with zero
FP8-vs-FP32 top-k set overlap on all 16 eligible full-indexer layers. The live
query at that seam was exactly zero, so the two implementations selected
different all-tie subsets. Generation remained coherent, but speed and
selection equivalence both failed. The experimental seam was removed and MTP
was not reopened from this lever. The final batched-MLA closure isolated the
concurrent crash to an invalid output view from the fixed-shape indexer-prefix
CUDA graph; eager indexer projection completed, but its first two same-cache P1
rows had final-logit cosine `0.993705` against a predeclared `>=0.9999` gate.
P1 was therefore closed without a full B2/B4 sweep, and all diagnostic source
changes were removed. The final redirected B1-MTP funding check also failed to
advance. In the only exact ideal-draft replay, a zero-cost D3 provider accepted
every proposal and achieved T=3.971, but decode fell from `19.97` to `12.15`
tok/s (`-39.1%`). Its target branch was degenerate, while two other fresh
processes failed the exact-branch quality contract, so this is diagnostic
ceiling evidence rather than a correctness-qualified promotion result. It is
nevertheless decisively below the predeclared +5% funding bar; no practical
n-gram proposer is funded from this proposal.

Leaving B1 all-local has a memory consequence: the owner must retain all 256
experts while the peer also stores its helper partition. If that duplicated
weight shape does not fit the intended placement, the proposed mixed B1/B4
profile must stop; it cannot claim a free B1 bypass.

## 2. Decision requested from reviewers

Please review these specific decisions:

1. Is the cross-device stream/event contract in section 6 correct and free of
   an implicit host or device synchronization?
2. Can the existing ExLlamaV3 routed-expert kernels be invoked from one native
   dispatcher without returning through Python between stages?
3. Is one native call per routed-MoE layer likely to recover enough of the
   measured integration loss, or is a segment-wide native loop/graph required
   from the start?
4. Is direct `cudaMemcpyPeerAsync` appropriate for this one-process, two-device
   topology, or would another primitive materially reduce small-message
   latency?
5. How should peer ownership be scheduled so that the helper GPU is not
   double-booked by its normal layer-split segment?
6. What numerical contract should the returned peer partial use: BF16, FP16,
   or FP32?

The recommended initial choice is **one native per-layer operation**, with the
existing layer-split execution and B1 path unchanged. A whole-segment graph has
greater upside but currently depends on unresolved vector per-request MLA/DSA
graph state.

## 3. What was actually tried

Two distinct results must not be conflated.

### 3.1 Ordered component result: the compute/transport hypothesis passed at S4

The component used two physical RTX PRO 6000 Blackwell GPUs, direct peer
access, real layer-30 GLM routed-expert weights, a static expert split
`[0,128) / [128,256)`, natural Top-8 routing, and the production grouped EXL3
expert kernels. It included the producer dependency, peer copy, local and peer
expert work, peer return, and owner combine.

| width | all-local ordered | EP ordered | delta/layer | speedup | hidden-only wire bound |
|---|---:|---:|---:|---:|---:|
| S1 | 99.082 us | 110.966 us | +11.885 us | 0.893x | 98.570 us |
| S4 | 420.998 us | 254.792 us | **-166.206 us** | **1.652x** | 243.066 us |
| S8 | 826.421 us | 459.822 us | -366.599 us | 1.797x | 462.963 us |
| S16 | 1646.272 us | 873.767 us | -772.505 us | 1.884x | 877.068 us |

All widths were finite with cosine `>=0.99999923` and relative mean error
`<=0.001026`. A 24-MiB peer copy measured about `55.3 GB/s` on this topology.
Two extra small copies for route IDs and weights cost about `12 us/layer`, so
the intended runtime must use one fused outbound wire or peer-resident route
metadata.

Interpretation:

- S1 has no EP compute margin. It should remain on the all-local production
  path.
- S4 and wider batches have a meaningful component margin.
- The margin is only hundreds of microseconds per layer, so several Python and
  framework transitions can consume it.

### 3.2 Full Python runtime result: the integration hypothesis failed

The opt-in runtime implemented same-process cross-device streams/events,
persistent buffers, direct P2P, split expert banks, and no intentional host
wait. The canonical medium-26 32k result was:

| arm | prefill tok/s | TTFT | S1 | S4 | S1 decode tok/s | quality |
|---|---:|---:|---:|---:|---:|---|
| grouped layer-split control | 2022.23 | 16.204 s | **15.219 ms** | **24.063 ms** | **65.71** | finite, coherent |
| final Python EP runtime | 2015.70 | 16.256 s | 17.994 ms | 25.631 ms | 55.57 | coherent, frozen S4 parity failed |

The component wire in the integrated environment was still favorable at S4:
`420.661 -> 217.825 us`. Across 23 routed-MoE layers, however, the complete
`BlockSparseMLP` region saved only `1.541 ms`, approximately `67 us/layer`,
while end-to-end S4 regressed by `1.568 ms`.

The difference between the component potential and the module result is an
integration tax of roughly `136 us/layer` in that fixture. This is an upper
bound on host-dispatch cost, not a pure measurement of Python alone: it also
includes routing/shared-expert sequencing, framework launches, rendezvous,
and interference with layer-split host run-ahead.

The frozen S4 comparison also failed: cosine minimum `0.8281`, top-32 overlap
minimum `0.09375`, and `0/4` argmax matches. Generation remained coherent, but
that is insufficient for promotion. FP32 return improved the earlier BF16 arm
but did not repair the full-module contract.

Conclusion: **do not tune the existing Python EP path further**. Reopening is
justified only by a materially different dispatch model and a fresh numerical
isolation.

## 4. Current concurrent-serving context

The production 3.1-bpw HQ8 MUL1 B4 attribution at a 33,024-token context was:

| batch | clean ms/step | aggregate tok/s | per-job tok/s |
|---|---:|---:|---:|
| B1 | 39.48 | 25.33 | 25.33 |
| B2 | 105.42 | 18.97 | 9.49 |
| B4 | 212.18 | 18.85 | 4.71 |

About 70% of the original B4 time was a per-row Python MLA/indexer path. MoE
was already batched: about `36 ms/step` at B4, versus approximately `17-20 ms`
at B1. The newly implemented batched-MLA candidate and per-row indexer slabs
reduced B4 to `148.93 ms/step` and B2 to `84.61 ms/step`.

That MLA candidate is now closed as a production NO-GO. Strict same-cache
replay differed on `3/426` row-steps. A later bounded-drift closure first
identified an invalid fixed-shape indexer-prefix graph output in the concurrent
reference arm; after disabling only that graph, the first two eager-indexer
row comparisons completed but had final-logit cosine `0.993705`, below the
predeclared `>=0.9999` contract. The slab state itself passed an exact 71-token
B4 stream gate, but it no longer has a promotable batched-MLA consumer. Any
future EP isolation must use the exact row-loop baseline rather than stacking
the rejected P1 candidate.

The prior medium-26 numbers and the current B4 numbers use different model
sizes, placements, and benchmark contracts. They establish mechanism and
budget; they are not directly interchangeable throughput baselines.

## 5. Proposed native API and ownership

The Python-visible surface should be one operation for the complete routed-MoE
subgraph, not one call for every transport and launch stage. A conceptual API
is:

```text
ep_moe_forward(
    x_norm,                 # owner-resident [B, hidden]
    gate,                   # owner router weights/handle
    owner_expert_bank,      # full bank; native EP executes owner partition
    peer_expert_bank,       # peer-resident experts [128, 256)
    shared_expert,          # owner-resident
    ep_state,               # persistent streams/events/buffers/device IDs
    batch_bucket,           # fixed B2/B3/B4 capacity
) -> owner_resident_output
```

The exact signature should follow extension conventions, but it must preserve
these properties:

- no `.item()`, `.tolist()`, Python route packing, Python future, or host wait;
- no steady-state allocation;
- no device-wide synchronize;
- fixed addresses for buffers and event-ring slots;
- output remains on the owner and is ordered on the caller's current stream;
- B1 bypasses the operation completely;
- the default runtime is unchanged unless an explicit experimental gate is on.

### 5.1 Routing placement alternatives

**Preferred:** route inside the native operation. The operation launches the
owner router, Top-8 selection, fused wire packing, split expert work, shared
expert, and combine. No route tensor returns to Python.

**Acceptable first de-risk:** compute routing immediately before the native
operation using existing device-side kernels, then pass device tensors without
host inspection. This is simpler but leaves an extra Python/framework launch
boundary and may not recover the required margin.

**Rejected:** route in Python, inspect expert counts, build per-peer lists, and
then call native transport. The old integration evidence says that boundary is
too expensive and capture-hostile.

### 5.2 Persistent native state

Each eligible routed-MoE layer needs an `EpIslandState` owned for the model
lifetime:

- owner and peer CUDA device ordinals plus validated device UUIDs;
- one persistent peer execution stream;
- timing-disabled CUDA event rings for `input_ready` and `peer_done`;
- fixed outbound wire and return buffers for B2/B3/B4;
- stable handles/pointers for the owner and peer expert banks;
- capacity, dtype, hidden size, and expert-partition metadata;
- an event-ring sequence number safe across consecutive requests;
- explicit teardown after all users are complete.

Peer access should be checked and enabled once during model load. A missing or
changed peer topology must fail closed to the all-local path before inference,
not silently insert a host bounce.

### 5.3 Weight-residency modes

There are two distinct deployment shapes:

1. **Split-only bank:** owner `[0,128)`, peer `[128,256)`. This matches the old
   prototype and minimizes memory, but B1 cannot use the all-local production
   path. The ordered S1 EP component was slower, so this shape is not suitable
   for a mixed B1/B4 serving profile.
2. **Full owner plus peer helper:** owner `[0,256)`, peer duplicates
   `[128,256)`. B1 uses the full owner bank; B2/B3/B4 use split execution. This
   is the proposed serving shape, subject to an exact placement/memory gate.

The component Phase 1 may use the split-only bank to de-risk dispatch. Before
any full-model speed claim, the full-owner-plus-helper shape must load with the
same cache and placement headroom intended for serving. A separate B1 server or
model reload is not an acceptable substitute for the concurrent profile.

## 6. Required stream and event contract

For one routed-MoE layer:

1. Enter the owner device with a device guard and obtain the caller's current
   CUDA stream. This stream owns the producer dependency.
2. Launch or consume owner-side routing entirely on that stream.
3. Pack one fixed outbound wire containing the normalized hidden rows and any
   route metadata the peer cannot reconstruct.
4. Record `input_ready[slot]` on the owner stream.
5. On the persistent peer stream, wait for `input_ready[slot]` and issue one
   `cudaMemcpyPeerAsync` into the peer wire buffer.
6. Launch the peer expert-bank computation on the peer stream.
7. Concurrently launch owner-bank experts and the shared expert on the owner
   stream.
8. Convert or accumulate the peer partial into its fixed return buffer and
   record `peer_done[slot]` on the peer stream.
9. Make the owner stream wait for `peer_done[slot]`, then issue the peer-to-
   owner asynchronous copy.
10. Accumulate local routed, peer routed, and shared contributions on the
    owner stream and return the owner-resident tensor.

The caller may enqueue the next layer immediately after the native call. The
returned tensor is not required to be complete at host-return time; it must be
correctly ordered for subsequent work on the owner current stream.

### 6.1 Native implementation constraints for review

- Use the framework's device/current-stream guards rather than assuming the
  default stream.
- Cross-device events must be legal for the installed CUDA runtime and graph
  mode. If an event cannot be waited across devices directly, document the
  required alternative without adding a host wait.
- The native dispatcher must call the actual expert launchers internally. A
  C++ wrapper that repeatedly re-enters ATen/Python stages is not sufficient.
- Error reporting must not reuse or destroy an event/buffer slot still in
  flight.
- If multiple owner layers can enqueue against the same peer, the event/buffer
  ring must cover maximum run-ahead or enforce stream ordering without host
  polling.
- No two owner stages may target each other simultaneously until a global
  deadlock-free schedule is designed and tested.

## 7. Fixed wire layout

The ordered probe showed that three small peer copies consumed about
`12 us/layer`. The experimental runtime should therefore use one outbound
copy. Two layouts are reasonable for expert review:

### Layout A: fused hidden plus route metadata

One fixed byte buffer per bucket contains:

```text
[header | B x hidden FP16/BF16 | B x Top-8 expert IDs | B x Top-8 weights]
```

The header is static or device-written; the host does not inspect it. Alignment
must satisfy the copy and expert kernels. This closely matches the successful
component and avoids duplicating the router on the peer.

### Layout B: hidden-only outbound wire

Only normalized hidden rows cross to the peer. The peer independently computes
or receives persistent route data through another graph-stable mechanism. This
matches the best measured transport bound (`243.066 us` at S4), but duplicated
routing could erase the saved copy latency and introduce Top-8 tie differences.

Layout A is the safer first implementation. Layout B is worth considering only
if reviewers identify a route-reconstruction method that is cheaper and
numerically stable.

## 8. Why not start with a segment-wide CUDA graph?

A graph containing attention, MLA/DSA state, routed MoE, and cross-device EP
would remove more host launch overhead than one native call per layer. It is
also the eventual best-case design.

It is not the recommended first gate because the July 15 B2/B3/B4 segment-graph
attempt failed immediately with an index out-of-bounds error. The production
graph contract carries scalar/single-row state. Concurrent decode needs vector
per-request cache positions, block tables, slab offsets, and Top-k publication
inside capture. That is separate, larger work.

A native per-layer EP operation can be tested under eager B2/B4 today. If it is
capture-safe, it becomes a useful building block for the later vector-state
segment graph. If it cannot beat the current path eagerly, graphing it should
not be funded merely to hide a fundamentally unfavorable split.

## 9. Alternative native designs

### A. One fused native operation per MoE layer — recommended first

Advantages:

- directly addresses the failed Python integration boundary;
- reuses current transformer ordering and layer placement;
- can be isolated on one layer and one expert pair;
- can later be captured inside a larger graph.

Limit:

- still pays one Python-to-native call per routed-MoE layer;
- cannot recover inter-layer host gaps outside MoE;
- may still disrupt host run-ahead between layer-split stages.

### B. Segment-wide native loop or graph — highest ceiling, larger prerequisite

Move several transformer layers, including MLA and MoE, behind one native
submission. This best amortizes dispatch but requires graph-safe vector request
state, cache writes, DSA Top-k publication, and cross-device segment boundaries.
It should be a separate funded phase, not hidden inside the EP prototype.

### C. Persistent peer worker with a device command ring — fallback

Keep Python on the owner but submit fixed descriptors to a persistent native
peer worker. This may remove repeated peer setup and can overlap well, but it
adds command-ring lifetime, backpressure, cancellation, and error-propagation
complexity. It is justified only if design A shows the peer side is still
host-dispatch bound.

### D. Python micro-optimization or `torch.compile` — not funded

Reducing dictionary lookups, combining a few Python functions, or compiling
isolated tensor expressions is unlikely to recover a margin measured in tens
to hundreds of microseconds per layer. It also does not solve cross-device
event lifetime or graph capture.

## 10. Performance model and gates

The native operation should first prove the component behavior, then prove the
full runtime. Do not promote from a component projection.

### 10.1 Native component gates

Use the same two-PRO layer-30 fixture and ordered producer dependency:

- S4 complete native MoE `<=270 us`; target near the `243-255 us` ordered
  component range;
- S1 all-local bypass, with no measurable regression to the existing path;
- S8 `<=490 us` as a scaling sanity check;
- no steady-state allocations or host/device synchronizations;
- one outbound P2P copy and one return P2P copy;
- S4 finite, cosine `>=0.999`, relative mean error bounded against all-local;
- identical route ownership accounting: every selected route executed once.

Stop if the native S4 operation loses more than `100 us/layer` relative to the
ordered component. That consumes most of the usable margin before transformer
integration.

### 10.2 Full-model isolated gates

First use the exact current row-loop decode plus the safe indexer slabs so EP is
the only numerical variable.

- exact production quant and pinned placement;
- B1 remains on the existing production graph and retains at least 90% of
  `25.33 tok/s`;
- B2 and B4 report both cold prefill/TTFT and clean decode;
- B4 improves the same-session control by at least `10 ms/step` and 5%;
- prefill is at least 95% of the same-session control;
- no memory growth across repeated requests;
- all rows coherent and non-degenerate;
- frozen logits/top-k pass the agreed bounded-drift contract.

The old full EP runtime's S4 cosine/top-k failure must be localized before a
speed result can pass. Suggested isolation order:

1. compare all-local and split routed contributions before shared-expert add;
2. compare owner and peer route IDs/weights exactly;
3. compare peer partial before and after return dtype conversion;
4. compare combined routed output before residual;
5. test repeated calls to expose event/buffer reuse corruption.

### 10.3 Stacked concurrent-serving stretch gate

Only after isolated correctness passes, combine native EP with the opt-in
batched-MLA path and slabs:

- reference: B4 `148.93 ms/step`, `26.86` aggregate tok/s;
- target: B4 `<=135 ms/step`, `>=29.5` aggregate tok/s;
- B2 must not regress versus `84.61 ms/step`;
- re-run the same-cache old/new token comparison because both changes alter
  arithmetic/order;
- record B3 after B2/B4 pass; do not broaden the first sweep.

This is a stretch target, not a promise. EP alone is not expected to reach
`35-40` aggregate tok/s.

## 11. Staged implementation plan

### Phase 0 — native feasibility and instrumentation

1. Confirm the extension can hold device guards, streams, events, and peer
   pointers for the model lifetime.
2. Add native timing around routing, wire pack/copy, local experts, peer
   experts, return, and combine.
3. Reproduce the ordered S1/S4 component before changing the full model.

**Gate:** section 10.1 passes. Otherwise stop and retain the existing NO-GO.

### Phase 1 — one layer, one direction

1. Integrate one routed-MoE layer with owner/peer `[0,128)/[128,256)`.
2. Use one-direction peer service only; do not permit reciprocal EP.
3. Compare intermediate tensors at every boundary listed in section 10.2.
4. Test repeated calls and B2/B4 buffer-ring reuse.

**Gate:** bounded numerical agreement and no stale event/buffer state.

### Phase 2 — bounded full-model eager EP

1. Enable only explicitly eligible layers on the two PRO devices.
2. Keep B1 all-local.
3. Run one same-session control and one B4 candidate in detached `tmux` with
   complete logs.
4. Measure GPU occupancy to determine whether the peer is stealing time from
   its normal layer-split segment.

**Gate:** section 10.2 passes. One clean failure should be diagnosed; repeated
failure or less than 5% upside stops the track.

### Phase 3 — stack with batched MLA and slabs

Run only after Phase 2 correctness and speed pass. Use the current concurrent
benchmark's B1 -> B4 -> B2 order and clean, non-instrumented wall windows.

**Gate:** section 10.3 passes, with generated-token comparison.

### Phase 4 — optional graph embedding

Only after the eager native operation wins:

1. make all state addresses capture-stable;
2. solve vector per-request MLA/DSA graph state independently;
3. capture B2/B3/B4 buckets;
4. leave B1 on its already validated graph key/path.

## 12. Main risks reviewers should challenge

### 12.1 Peer double-booking

In the full rig, the second PRO is not idle; it owns layer-split work. EP helper
compute may delay its own stage, erase host run-ahead, or serialize what the
component probe overlapped. The full-model profiler must show the exact owner
and peer timeline. A favorable isolated MoE number is not enough.

### 12.2 Cyclic stream dependencies

If GPU A uses B as an expert peer while B also queues a stage that later needs
A, naïve event waits can deadlock. The first prototype should be one-direction
only with an explicit global ordering. Reciprocal islands are out of scope.

### 12.3 Event/buffer reuse

One buffer pair is unsafe if Python/native run-ahead queues another layer or
request before the peer finishes. The ring size must be derived from maximum
in-flight work, not guessed. Reuse should be stream-ordered, without host event
queries in the steady state.

### 12.4 Return precision and accumulation order

The component tolerated BF16 return, but the full runtime's frozen S4 mismatch
was much larger than expected quantization drift. FP32 return costs twice the
bandwidth and did not repair the old runtime. The bug may instead be route
state, stale buffers, or shared/residual ordering.

### 12.5 Route imbalance

Static 128/128 ownership passed natural component routing, but individual
layers or prompts may route heavily to one side. Expert-frequency placement is
not part of the first gate; record imbalance first and only optimize it after a
correct full-model win.

### 12.6 Memory and weight duplication

An S1 local fallback requires all 256 experts on the owner in addition to the
duplicated peer partition, which defeats the original split-bank memory premise.
The proposed full model may use EP only on layers whose placement can keep the
full local bank and the peer helper without moving cache or attention weights
onto a slower path. If the exact serving cache no longer fits, stop the mixed
profile rather than benchmarking a smaller, non-production memory shape.

### 12.7 Capture compatibility

Current streams, cross-device events, peer copies, and extension-owned state
must be audited before graph capture. Eager correctness does not imply safe
multi-device capture/replay.

### 12.8 Cancellation and teardown

Request cancellation must not free buffers or expert handles still referenced
by a peer stream. Model unload needs an explicit final synchronization outside
the hot path or another lifetime-safe teardown mechanism.

## 13. Rollback and non-goals

The experiment must be opt-in, for example `GLM_MOE_EP_NATIVE=1`, default off.
Failure or unsupported topology must use the existing all-local/layer-split
path. Do not silently fall back to CPU-bounced transport.

Non-goals for the first implementation:

- no expert-frequency rebalance or EPLB;
- no reciprocal two-way EP islands;
- no NCCL/multiprocess TP conversion;
- no B1 EP;
- no broad context/batch sweep;
- no production default change;
- no segment-graph work before eager native EP wins;
- no claim that EP solves all concurrent B4 overhead.

## 14. Benchmark and recording contract

All real-model runs must execute in detached `tmux` sessions and log to files.
Use one candidate against one same-session control. Every reported point must
include:

- exact code state and experimental flag;
- model path, exact placement, physical GPU names/UUIDs, and visible order;
- cache type/size, prompt length, chunk size, warmup, and measured steps;
- prefill tok/s and TTFT;
- clean decode ms/step plus aggregate and per-job tok/s;
- route balance and native region timing;
- generated-text quality and frozen numerical metrics;
- conclusion and next action in `GLM/experiment_result.md`.

Instrumented CUDA-event windows must not be used as wall-throughput numbers;
the current B4 measurements showed about 38% instrumentation inflation.

## 15. Questions for expert reviewers

1. Is a cross-device event recorded on the owner and waited on by a persistent
   peer stream the correct primitive here, including under future capture?
2. Should the outbound copy be issued from the peer stream as proposed, or from
   an owner-side transfer stream with a different dependency chain?
3. Can the existing `exl3_gemv_mgemm_gr`/grouped expert launch machinery be
   called directly from one extension dispatcher, or must its API be refactored
   first?
4. Would a native CUDA graph instantiated per layer/bucket be cheaper than raw
   native launches while preserving dynamic route tensors?
5. What event-ring depth safely covers layer-split host run-ahead and concurrent
   requests?
6. Is fused hidden+route metadata the correct wire format, or is a hidden-only
   scheme practical without duplicated router cost or Top-8 drift?
7. How should the helper PRO be scheduled against its own layer-split stage to
   prevent occupancy contention?
8. Is FP16/BF16 peer return adequate if accumulation is FP32, or should the
   first correctness gate use FP32 transport despite its cost?
9. Are there CUDA graph, allocator, or tensor-lifetime constraints missing from
   the proposed `EpIslandState`?
10. Is there a lower-risk design that removes the measured per-layer
    integration tax while retaining direct P2P and split expert ownership?

## 16. Recommendation

> **Superseded 2026-07-15 by the section-18 review verdict.** The verdict is
> DEFER: the binding blocker on the production rig is peer-memory
> eligibility, which no dispatch mechanism changes. The text below is kept as
> the original proposal position.

Fund only a small Phase-0/Phase-1 native prototype if reviewers agree that the
stream contract is valid and the existing expert kernels can be launched
without returning through Python. The experiment has a clear positive S4
component result and a clear negative Python full-runtime result, so it is
well bounded.

Do not reopen the old Python runtime, do not promote EP from microbenchmarks,
and do not start with a full segment graph. A native per-layer operation must
first demonstrate both numerical agreement and at least a 5%/10-ms B4
full-runtime improvement. If it cannot, retain optimized layer split and close
the EP track.

## 17. Source artifacts

- Prior implementation plan and ordered component measurements:
  `GLM/PLAN_SM120_P2P_EP_ISLAND_RUNTIME_2026-07-14.md`
- Full Python-runtime NO-GO:
  `GLM/RESULT_SM120_P2P_EP_ISLAND_RUNTIME_NO_GO_2026-07-14.md`
- Initial two-PRO component feasibility result:
  `GLM/RESULT_SM120_P2P_EP_ISLAND_2026-07-14.md`
- Current concurrent B4 plan:
  `GLM/PLAN_CONCURRENT_SERVING_B4_2026-07-15.md`
- Chronological run record: `GLM/experiment_result.md`
- Existing opt-in prototype: `exllamav3/modules/block_sparse_mlp.py`
- Width/component probe: `GLM/probe_moe_ep_island_widths.py`

## 18. Review verdict (2026-07-15): DEFER — do not fund the native dispatcher for B1-B4 serving

**Verdict.** The per-layer native EP operation is not the best next spend for
the owner's stated serving objective (B1 at or above 18 tok/s, best possible
aggregate up to B4, later B1 recovery via MTP). The stream/event contract in
section 6, the Layout-A wire in section 7, and the gates in section 10 are
endorsed as written and should be reused if EP re-enters. But the experiment
itself should not run now, for the evidence-based reasons below. The budget is
redirected to the ranked plan in section 18.3, which projects roughly
`35-42` aggregate tok/s at B4 while keeping B1 at `25+`, versus this
proposal's own best case of `29.6-30.6`. The later `~27.5` B1 MTP figure is a
projection from the older 3.0-bpw 32k code-workload result, not a validated
3.1-bpw concurrent-serving result.

### 18.1 The dispatch-tax hypothesis is already half-tested — and half is not enough

This proposal was written as if native dispatch is an untried idea. It is
partially tried. Island V3 P0-P2 (2026-07-14 07:42-08:08,
`experiment_result.md`) exercised this ladder on the medium26 fixture. The
clean P0 host profile and bounded 2k P1/P2 S4 timings were separate runs, so
the columns below establish mechanism and scale rather than a single-session
end-to-end delta:

| mechanism | peer submission | total island host | S4 window |
|---|---:|---:|---:|
| Python dispatcher (P0/P1) | ~71 us/layer | ~180.2 us/layer | 18.759 ms |
| peer-body CUDA graph | 33.0 us/layer | 147.1 us/layer | 19.197 ms |
| + C++ enqueue (`GLM_MOE_EP_CPP_ENQUEUE=1`) | **17.4 us/layer** | **123.3 us/layer** | 18.611 ms |

The C++ extension hit its own sub-target (peer submission near 15 us) and S4
still barely moved, because the remaining ~106 us/layer lives in the
owner/pack/finish Python chain. P2 hit its explicit kill line and was removed.

To be fair to this proposal: it goes further than P2 did — a whole-layer
native op that also owns routing, pack, local launch, and combine could
plausibly reach ~10-15 us/layer total, worth ~2.5 ms on the medium26 S4
window, which is roughly the old 23.2 ms gate. The dispatch hypothesis is
therefore *plausible but unfalsified* — and it is also *moot*, because
dispatch is no longer the binding constraint (18.2).

### 18.2 The binding blocker on the production rig is peer-memory eligibility, and no dispatcher fixes it

The section-1 projection of `14-18 ms/step` implicitly assumes the island
covers essentially the whole routed-MoE share of the model. The measured
memory says it cannot, by an order of magnitude:

- P6 measured `1.693 GiB` per duplicated 128-expert half at 3.0 bpw. Four
  peer halves (`6.773 GiB`) already failed to load with an 8-GiB reserve and
  only fit after cutting the peer reserve to 1 GiB — at **16k** FP16 cache.
  The serving profile is 3.1 bpw HQ8 with four 32k+ Q8 cache rows: strictly
  less headroom.
- Eligibility arithmetic at B4: the S4 component margin is ~`166 us` per
  islanded layer. Four eligible layers recover ~`0.7 ms` of a `148.93 ms`
  step (~0.5%) — far below the 10-ms funding bar, before any dispatch work.
  P6's actual end-to-end measurement of exactly this shape confirmed it:
  S8 improved only 1.98%.
- Even the memory-neutral extreme does not clear the bar. A split-only bank
  across both PROs (no duplication, section 5.3 shape 1) rebalanced over all
  ~48 PRO-resident layers would recover ~`4 ms/step` one-directional at B4,
  ~`8 ms` only with reciprocal islands — which section 12.2 correctly rules
  out for deadlock risk — and it puts EP inside the B1 production graph, the
  highest-risk capture surface. Ordered component arithmetic projects up to
  ~1.5% B1 cost if both PRO-resident halves are split.

Conclusion: on this rig with this quant, EP at B4 is structurally capped at a
few ms/step. Section 12.6's own stop rule ("if the exact serving cache no
longer fits, stop the mixed profile") fires at the design stage. No dispatch
mechanism, Python or native, changes that arithmetic.

Two secondary blockers also remain untouched by a native dispatcher: the
frozen S4 numerical failure (cosine 0.8281 — state/sequencing-sized, not
dtype-sized), and peer double-booking during prefill wavefronts and staggered
arrivals (P6 flagged; never profiled).

### 18.3 Best option: redirect the budget to the levers that are 2-5x larger

Owner objectives restated: **B1 >= 18 tok/s** (measured today: 25.33 solo,
25.17 drained inside the `max_batch_size=4` generator — met with 40% margin,
and kept *by construction* as long as B1 stays on the production graph and no
expert weights are duplicated); **maximize B2-B4 aggregate**; **recover B1
with MTP later**. Dropping EP removes the only element of this proposal that
threatened the B1 floor (the section 5.3 weight duplication).

Ranked plan (this replaces section 11; items 1-2 are
`GLM/PLAN_CONCURRENT_SERVING_B4_2026-07-15.md` sections 4.3-4.4):

1. **B2/B3/B4 bucketed decode segment graphs with vector per-request state.**
   The July-15 OOB came from reusing the scalar verifier-window graph
   contract; the real fix is vector `cache_seqlens`/block-table/workspace-
   offset/top-k slab state per bucket. Projection: `148.93 -> ~95-115 ms/step`
   (~`35-42` aggregate) — two to three times this proposal's whole prize, and
   it is the same prerequisite this proposal defers to Phase 4 anyway, so the
   EP option loses nothing by waiting behind it.
   **First implementation gate passed:** `112.93 ms` / `35.42` aggregate B4,
   coherent and OOB-free; keep opt-in until the serving stability ladder. Pi's
   independent final review agreed with opt-in retention but held promotion on
   real-model bucket-transition and differing-row-length gates. Those gates now
   pass after binding each cached B2-B4 graph to its ordered compact request
   owners: mixed 33k/4k completed 46 replays/device, and aligned 4k/8k boundary
   transitions kept identical coherent rows without OOB. The fixed slab ceiling
   is `cache_tokens / max_batch_size` per request, so production sizing must
   include prompt, maximum generation, and margin rather than reusing the
   bounded 133,120-slot benchmark allocation.
   **Final operational result:** safe but not promoted. A transition epoch
   repaired the stale B1 return, and three waves including cancellation stayed
   coherent with median B1 `24.92 tok/s`; however, median distinct-tail B4 was
   only `27.72 tok/s`, and allocated/reserved memory grew every wave because
   owner/state transitions require recapture. Keep the path opt-in and stop its
   promotion ladder. One final fixed-capacity staging/explicit-reset retry
   passed 115 focused tests but faulted before the first exact-model token in
   the paged indexer write; in-bounds diagnostics and a second write form both
   failed. The candidate was removed, so `27.72/24.92` remains the last valid
   B4/B1 evidence rather than a production profile.
2. **b12x paged indexer FP8 top-k: tested and NO-GO.** The smallest bsz1
   decode-only mirror exercised the fused paged route on the 16 full-indexer
   layers resident on SM120 devices in the exact 32k placement. It changed
   prefill only `1510.6 -> 1517.8 tok/s` but regressed decode
   `19.85 -> 18.37 tok/s`; every live query was exactly zero and top-k set
   overlap was zero on all 16 layers because the scorers chose different
   all-tie subsets. Coherent text is not enough to override that failure. The
   runtime seam was removed. Do not advance this design to multi-row serving,
   paged MLA stacking, or MTP without a materially new nonzero/equivalent
   indexer-query contract.
3. **Batched-MLA numerics closure: tested and NO-GO.** The enhanced same-cache
   probe predeclared `<=1%` top-1 flips, top-32 overlap `>=30/32`, cosine
   `>=0.9999`, symmetric KL `<=0.02`, small flip margins, and coherent B2/B4.
   The initial graph-on runs faulted before metrics because the layer-0
   indexer-prefix graph returned an invalid source view at the exact Xid-31
   address. With only that graph disabled, two rows completed with zero top-1
   flips and tiny KL, but cosine was `0.993705`; this fails the contract before
   the full sweep. Instrumentation was removed. Do not stack the 151.82-ms P1
   candidate with slabs or reopen it by weakening the gate after measurement.
   **Production follow-up:** the prefix-graph pointer defect itself is now
   repaired by copying quantized projection results into module-owned persistent
   graph outputs. The previously collapsing 32k natural production gate is
   coherent at `1514.9` prefill / `20.15` decode tok/s (`unique=30`, max run 1),
   and the exact 64k FP16-contiguous outer-graph gate is coherent at `1479.5` /
   `25.88` (`unique=43`, max run 1). This production correctness repair does
   not change the failed batched-MLA numerical verdict.
4. **MTP for B1 recovery: funding check completed, do not advance.** The older
   3.0-bpw eager D3/f5 `+9.5%` code result did not transfer into a useful
   3.1-bpw ceiling. A diagnostic zero-cost D3 provider removed the draft model,
   draft cache, and proposer work entirely. Its one exact replay accepted
   `101/101` drafts across 34 windows and reached T=3.971, but decode regressed
   `19.97 -> 12.15 tok/s` (`-39.1%`) versus same-process control. That branch
   was degenerate, and the two other fresh processes did not preserve an exact
   coherent branch, so do not call it a correctness-qualified benchmark.
   Still, it misses the predeclared `>=+5%` funding bar by 44 points before any
   real proposer cost. The temporary harness was removed and the n-gram step
   was skipped. Keep MTP out of B1-B4 serving; reopen only for a materially
   faster correctness-equivalent verifier forward. A cheaper proposer alone
   is no longer a sufficient re-entry condition.
5. **Production 3.1 64k graph attribution: closed; no graph-coverage lever.**
   After the indexer-prefix output-lifetime repair, the exact production shape
   passed coherently at `1479.5` prefill / `25.88` decode tok/s. A final nsys
   comparison used the same 65,536-token sparse workload and normalized both
   traces to 31 measured tokens. Current 3.1 and historical 3.0 each executed
   exactly 210,924 graph kernels; uncaptured work was effectively identical
   (`713` / `20.490 ms` versus `682` / `20.591 ms` total). The 3.1 measured
   token wall was `39.858` versus `35.283 ms`, while graph-kernel time grew by
   `4.975 ms/token`. Kernel-name accounting localizes `4.650 ms/token` of that
   increase to the 3.1 HQ8 tensors replacing lower-bit GEMVs with K=8 GEMVs.
   This supersedes the earlier event-region inference: leaf instrumentation
   obscured the aggregate bit-width shift. Do not fund more outer-graph,
   boundary-copy, EP, or MTP work from this gap. Recovering it would require a
   genuinely faster K=8 bsz1 GEMV across the mixed SM120/SM89/SM86 rig, or
   giving back some HQ8 quality; neither is a configuration tweak.

### 18.4 EP re-entry conditions (all required, in this order)

1. After items 1-2 land, the measured MoE term is still >= 15 ms/step of the
   new B4 step.
2. A memory-feasible topology is proven **by an actual load** at the exact
   serving quant, cache, and placement, covering enough owner layers that
   `eligible layers x 166 us >= 10 ms/step`. Today's arithmetic says
   duplication cannot get there (60 halves ≈ 100 GiB) and split-only tops out
   near 4-8 ms; this condition is expected to fail, which is the point — it
   must be demonstrated, not projected, before any native code is written.
3. The frozen S4 numerical fault is localized on the cheap eager fixture via
   the section 10.2 isolation ladder, with in-session frozen references per
   the V3 parity methodology (stale-`.pt` comparisons previously produced
   bogus failures).
4. Implementation is a **graph-embedded MoE stage inside the then-existing B4
   bucket graph** (design B narrowed to MoE), not the standalone eager
   per-layer op: V3 P2 proved per-layer host chains survive partial
   nativization, and the bucket graph will exist by then.

### 18.5 Short answers to the section-2 review questions

1. The section-6 contract is sound. The installed CUDA 13.2 runtime contract
   explicitly permits `cudaStreamWaitEvent` to wait on an event from another
   device and provides `cudaEventWaitExternal` for capture as an external
   event node. Still derive the event-ring depth from measured run-ahead and
   validate the complete multi-device capture in PyTorch; V3 P2's peer-body
   graph with eager copies remains an acceptable fallback.
2. Yes with refactor: the current `exl3_gemv_mgemm_gr{,_grouped}` launchers
   are C++ entry points that use the guarded current CUDA stream, and V3 P2
   already submitted wait/copy/launch/event from C++. Extending ownership to
   routing/pack/local experts/combine is substantial code, but has no known
   API blocker.
3. No at width 4 on current evidence (P2: 18.611 vs 18.759 ms). A whole-layer
   op is plausibly sufficient on medium26 and moot on production (18.2).
4. `cudaMemcpyPeerAsync` is appropriate: 55.3 GB/s measured; use one fused
   Layout-A wire.
5. At synchronized B4 decode the layer-split pipeline leaves the peer mostly
   idle during owner layers, but prefill wavefronts and staggered arrivals
   double-book it; an nsys occupancy trace is mandatory before any schedule
   design.
6. BF16 wire with FP32 accumulation for speed arms; FP32 transport only in
   the correctness-isolation arm. The frozen-S4 failure magnitude indicates a
   state/sequencing bug, not a dtype problem.
