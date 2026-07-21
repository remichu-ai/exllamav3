# Plan: inter-request pipeline-parallel decode for GLM-5.2

**Date:** 2026-07-15 +08

**Status:** PROPOSED. No runtime or model-path change has been made for this
plan. All work remains opt-in until the correctness, memory, and two-prompt
performance gates below pass.

**Reviewed 2026-07-15.** Verdict: the architecture is sound and the code
anchors named below were verified against the working tree. Three material
corrections are embedded as dated review notes: (1) the `b ~= 5-8 ms`
bottleneck assumption is inconsistent with the plan's own 25/23/7/5/5/5/5/3
split — cuda:0 front+epilog is the likely bottleneck resource and must be
measured, not assumed; (2) the host-launch/GIL ceiling is a first-class
shared resource that bounds aggregate throughput regardless of GPU overlap
and needs its own Gate 0 measurement (new section 5.6); (3) the eager
per-request slab path has exact engagement preconditions in `mla.py` that,
if unmet, silently fall back to full-rehydrate behavior — eligibility must
assert them (sections 5.1, 6.1). Full summary in section 12.

## 1. Decision

Implement a real inter-request decode wavefront for the existing eight-GPU
layer-split model.

The current concurrent path forms one `[B, 1, hidden]` tensor and sends that
whole tensor through every layer segment in order:

```text
[B4] -> GPU0 -> GPU1 -> GPU2 -> GPU3 -> GPU4 -> GPU5 -> GPU6 -> GPU7
```

This improves small-row kernel utilization, but it still leaves almost all
layer stages idle at any instant. The new path keeps each request as a B1
microbatch and overlaps independent requests across layer stages:

```text
time 0: request A on GPU0
time 1: request A on GPU1, request B on GPU0
time 2: request A on GPU2, request B on GPU1, request C on GPU0
time 3: request A on GPU3, request B on GPU2, request C on GPU1, request D on GPU0
```

This is achievable because different requests have no autoregressive
dependency on each other. Each individual request remains serial across the
78 layers, but different requests can occupy different layer ranges at the
same time. The already-promoted prefill wavefront proves that independent
work can overlap across these layer-split devices; decode needs a scheduler
and per-request state ownership suited to single-token work.

The result is not guaranteed to reach the ideal ceiling. The honest unknowns
are stage balance, request-state/indexer overhead, host launch overlap, the
GPU7-to-GPU0 epilog return, and memory stability. They are measured before
promotion rather than assumed away.

## 2. Objective and success definition

Primary objective: increase aggregate sparse decode throughput for four
independent 32k-context requests without reducing B1 production speed or
changing generated-token quality.

The first implementation target is B4 because:

- it is the current serving objective and fits the proven concurrent harness;
- four requests can keep at most four pipeline stages busy, which is enough to
  prove the architecture even though it cannot saturate eight stages;
- the current Q8/indexer workspace can partition safely into four 32k+ request
  slabs;
- B8 sparse decode needs a separate capacity decision and is not required to
  prove B4.

Promotion target:

- **B4 pooled aggregate decode >= 70 tok/s** across the required code and
  creative fixtures;
- neither fixture below **60 aggregate tok/s**;
- B1 drain >= 90% of its matched same-process reference;
- prefill throughput/TTFT reported for every result and no material TTFT
  regression caused by the decode-only feature;
- coherent, non-degenerate output on both fixtures;
- stable allocated and reserved memory after warmup;
- clean admission, cancellation, compaction, and B4 -> B3 -> B2 -> B1 drain.
- a separate production-compatibility gate with the 48-GiB host RAM L2; the
  final serving profile must not discard RAM prefix reuse merely to publish a
  decode-throughput number.

A coherent, memory-stable **50-70 tok/s** result is still a valid engineering
win and funds one measured bubble-removal pass. It is not automatically a
production promotion. Below **50 tok/s B4**, stop and attribute the loss before
adding persistent scheduling or CUDA-graph complexity.

## 3. Current measured anchors and prediction

The latest opt-in concurrent reference measured:

| shape | result | meaning |
|---|---:|---|
| B1 drain | 24.95-25.00 tok/s | about 40 ms for one full token traversal |
| long distinct-row B4 | 27.91-28.50 aggregate tok/s | about 140 ms for four rows through sequential layer stages |
| fixed-identical-row B4 | 35.42 aggregate tok/s | graph anchor, not real serving throughput |
| serialized four-request serving | 21.85 aggregate tok/s | production admission with no decode overlap |

Those measurements used the opt-in concurrent stack and are useful anchors,
but Gate 0 must rerun a matched baseline on the current production placement
before any speed decision. Do not compare a new pipeline result against an
older placement or cache shape.

Let:

- `W` be the sum of all per-token stage work, including boundaries and epilog;
- `b` be the slowest physical-resource service time;
- GPU0's front segment and remote epilog count as one shared physical resource.

For a finite B-request wavefront that drains before sampling the next wave, a
useful first-order model is:

```text
wave wall ~= W + (B - 1) * b
aggregate throughput ~= B / wave wall
```

For a persistent closed-loop scheduler, the ideal steady bound is:

```text
aggregate throughput <= min(1 / b, B / W)
```

Using the observed `W ~= 40 ms` and an unmeasured `b ~= 5-8 ms` gives these
high-level expectations:

| mode | realistic target | optimistic ideal |
|---|---:|---:|
| finite B4 wavefront | 50-75 aggregate tok/s | about 73 tok/s if stages are balanced at 5 ms |
| persistent B4 feedback | 60-90 aggregate tok/s | 100 tok/s request-count ceiling |
| persistent B8+ | 90-140 aggregate tok/s | 125-200 tok/s stage-bound ceiling |

These are projections, not results. Gate 0 replaces `W` and `b` with measured
stage data.

**Review note (2026-07-15) — the `b ~= 5-8 ms` row is optimistic and the
model is missing a serial term.**

1. The exact split is `25/23/7/5/5/5/5/3` with the remote epilog also on
   cuda:0. The bottleneck resource is therefore almost certainly
   `cuda0-front (25 layers) + cuda0-epilog (final norm + lm_head)` — one
   serialized resource by section 5.2's own rule. With `W ~= 40 ms` over 78
   layers, cuda:0 carries roughly a third of the layers plus the epilog.
   Even granting that the two big segments sit on the fastest devices
   (device order 0,6,7,... puts the 25- and 23-layer segments on the PRO
   6000s, whose B1 GEMV per-layer time is roughly 2x faster than the 3090
   tail), a realistic prior is `b ~= 9-16 ms`, not 5-8. At `b = 12 ms` the
   finite B4 wall is `40 + 3*12 = 76 ms` -> ~53 tok/s and the persistent
   ceiling is ~80 tok/s, which puts the 70 tok/s promotion target at the
   edge of the stage-imbalance ceiling rather than comfortably inside it.
   Gate 0 must report `b` as the measured max over
   {cuda0 front+epilog, each cuda1-7 segment, host (see 5.6)} and rerun the
   projection with that number before any build decision.
2. The placement was tuned to minimize serial `W` for B1 (pile layers onto
   the fastest GPUs). Pipeline throughput is instead limited by the max
   stage service time, so the B1-optimal placement is structurally
   pipeline-pessimal. Placement sweeps stay out of scope for the proof, but
   if Gate 0 shows `b` dominated by cuda:0 real compute, the one named
   remedy is a single re-split moving layers off the cuda:0 segment — that
   is the "one targeted change" of section 10, not a sweep. Note the memory
   constraint runs the other way (moved layers need VRAM on the tail
   devices), so record per-device headroom in Gate 0 too.
3. The wave-wall model omits the per-wave serial host segment: batched
   sampling, logits readback, detokenization/streaming callbacks, and
   `iterate_gen` bookkeeping run while all eight GPUs are idle between
   waves. At B1 this is amortized invisibly; at wave granularity it is a
   pure adder. Use `wave wall ~= W + (B - 1) * b + s_host` and measure
   `s_host` in Gate 0 (it is already listed as "sampling/readback" — the
   correction is that it must be added to the projection, not just
   recorded).

## 4. Exact initial scope

### In scope

- Model:
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8`.
- Current exact production placement:
  `GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml`.
- Exact split: `25/23/7/5/5/5/5/3`, with final norm and lm_head on cuda:0.
- Device order: `CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5`.
- Q8 paged latent/indexer cache, sparse gather decode, fresh native indexer
  selection, 32k+ context, and 2,048-token prefill chunks.
- Independent normal greedy generation without a draft model.
- B2 and B4 correctness; B4 is the performance decision point.
- Existing validated hidden-state transport, including the targeted
  `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2` policy.

### Out of scope for the first proof

- MTP, n-gram drafting, DSpark, or any multi-token verifier window.
- TP, EP, expert sidecars, attention replication, or a placement sweep.
- Dense-only short-context optimization.
- Simultaneous prefill/decode scheduling on the same GPUs.
- B8 promotion or a promise of 256k context per concurrent request.
- Gallama production-profile changes before all gates pass. Host RAM L2 is
  included as a later compatibility phase, not excluded permanently.
- Changes to the hacked-driver/P2P configuration.

The existing production path remains untouched when the feature flag is off.
B1 always uses the current forward path, even when the concurrency profile is
enabled.

## 5. Important architectural constraints

### 5.1 Per-request indexer slabs are mandatory

Each full-indexer layer owns an address-stable contiguous scoring workspace.
If four pipeline items alternated through the ordinary B1 workspace, every
request switch could rehydrate the entire 32k `[L, 128]` indexer history from
paged storage. That would consume much or all of the pipeline gain.

Reuse the existing concurrent slab mechanism, but assign a stable pipeline
slot to each active request:

- `workspace_row`: stable slot number, not current compact-batch row;
- `workspace_rows`: configured pipeline capacity;
- `workspace_owner`: job serial/generation, used to detect slot reuse;
- first use by a new owner hydrates its slab once;
- subsequent tokens append one key and must not perform a full rehydrate;
- freeing/reassigning a slot invalidates its owner before cache pages can be
  reused.

Add counters to the profiler. During a stable 256-token B4 window, every
layer/request pair may hydrate on admission but must show **zero steady-state
full rehydrates**.

**Review note (2026-07-15) — verified engagement preconditions.** The eager
slab path exists and its owner/append logic matches this section
(`mla.py:3125-3183`), but it engages only when ALL of the following hold, and
silently falls back to full-rehydrate behavior otherwise:

- the item's params carry `_glm_concurrent_workspace_row/rows/owner` with
  `workspace_rows > 1` (`mla.py:3128-3131`) — pipeline items are `bsz == 1`,
  so the generator must set these explicitly per item even though the batch
  path that sets them today is the B>1 concurrent route;
- `hydrate_from_paged` is true, which requires `_glm_concurrent_row` in
  params (or slab mode already latched) (`mla.py:3986-3990`);
- the paged indexer sidecar is active — `glm_paged_indexer_cache` is set
  from `max_batch_size > 1` (`generator.py:236-239`), satisfied at B4;
- `glm_paged_indexer_deferred_write` is NOT set: `defer_paged_write` fires
  exactly at `bsz == 1` (`mla.py:3995`) and disables the slab path
  (`mla.py:3134`). This is why section 6.7 item 5 is mandatory, and it
  applies to pipeline mode generally, not only the L2 phase;
- `GLM_IDX_TAIL_GRAPH`, `GLM_IDX_SCORE_KERNEL`, and
  `GLM_IDX_FUSED_SCORE_TOPK` are all off, and the segment graph is not
  active (`mla.py:3134-3138`).

The 6.1 eligibility check must assert every one of these, and the zero-
rehydrate counter gate above is the backstop that catches a silent fallback.

The production cache/indexer workspace is finite. With four slabs, a 256,256
workspace provides about 64k logical rows per request, not 256k per request.
The initial 32k gate is therefore valid, but a future concurrency profile has
a per-request context/capacity tradeoff that must be exposed honestly.

### 5.2 GPU0 is both the first and final physical stage

The exact placement keeps embedding/layers 0-24 and the remote epilog on
cuda:0. Treat these as two logical operations on one serialized physical
resource:

```text
cuda0-front -> cuda1 -> ... -> cuda7 -> cuda0-epilog
```

Do not run front and epilog simultaneously against cuda:0 module scratch.
One cuda:0 worker/stream processes both operation types. For the finite B4
wavefront, front items naturally fill first. If persistent feedback is later
implemented, completed epilogs receive bounded priority so new admissions
cannot starve token completion.

### 5.3 Request-local side state must travel with the item

Every pipeline item owns its own params/state object, including:

- block-table view;
- cache length and position;
- stable pipeline slot and owner;
- paged indexer-cache handle;
- `_glm_dsa_topk` selection handed from a full-indexer layer to following
  shared-indexer layers;
- graph scalars/staging views if graphs are enabled later;
- completion, cancellation, and error state.

Only one stage may mutate a given item at a time. Different stages may mutate
different items concurrently because their model modules and device-local
cache layers are disjoint.

**Review note (2026-07-15) — module-level mutable state relies on segment
serialization.** The indexer modules mutate Python-level per-module state
inside forward: `_glm_idx_slab_owners`/`_glm_idx_slab_lens`,
`_glm_idx_cached_topk`/`_glm_idx_cached_topk_pos`, the DSA gather cache, and
`_glm_idx_workspace_mode` (`mla.py:3152-3183`). None of it is locked. It is
safe under this plan only because one worker serializes each segment, so at
most one item touches a module at a time. State that invariant in the worker
code, and treat any future "two items in one segment" optimization as
requiring a state audit first. The slab path clears the cached top-k on
every call, which is correct for interleaved requests (a position-keyed
cached top-k from request A must never serve request B).

### 5.4 Boundary ordering and lifetime must be explicit

The hidden boundary is small (roughly one hidden row), but correctness still
requires explicit stream ordering:

- producer records a CUDA event after its segment;
- consumer stream waits for that event;
- use the existing `_forward_ls_transfer_hidden` P2P/CPU-bounce machinery;
- retain the source tensor until the destination copy completes;
- use a fixed grow-once transfer ring, never a per-token allocation;
- record and transfer request-local top-k state with the same dependency when
  it crosses a segment boundary.

No worker may use a device-wide synchronize in the steady path. Final
benchmark synchronization is allowed only outside the measured pipeline wave.

### 5.5 Partial failure cannot fall back in place

A failed item may already have written the current token into some layer
caches. Do not catch a mid-pipeline exception and rerun the token through the
old batched path. Propagate the error, stop the affected wave, wait for all
in-flight work, and invalidate/cancel the affected request state. Silent
double-forward fallback is unsafe.

### 5.6 Host launch time is itself a shared serialized resource (review 2026-07-15)

The F7 prefill wavefront's own docstring states why it uses one thread per
segment: each per-segment forward is a long Python kernel-launch loop, and a
single host thread cannot launch segment s+1's kernels while inside segment
s's loop. Threads give overlap only because the GIL is released inside C++
kernel launches; the Python dispatch *between* launches still holds it. At
prefill (2,048-token chunks) GPU kernel time dwarfs host dispatch, so this is
nearly free. At decode (`seqlen == 1`) the kernels are tiny and the Python
dispatch chain is a large fraction of the 40 ms token wall — prior EP-island
work measured ~123 us/layer of host chain for MoE dispatch alone (~9.6 ms
over 78 layers), before indexer, attention, and boundary handling.

Let `H` be the GIL-held host milliseconds required to drive one token through
all 78 layers plus epilog. Because the GIL serializes that work across all
eight workers regardless of how well the GPUs overlap:

```text
aggregate throughput <= 1000 / H tok/s
```

`H > 20 ms` caps the pipeline below 50 tok/s (the stop line); `H > 14 ms`
caps it below 70 tok/s (the promotion target). This ceiling binds before any
stage-balance argument and is invisible to per-stage CUDA-event timing.

Consequences:

- Gate 0 must measure `H` directly on the current B1 path (py-spy or
  host-side NVTX spans around each segment's launch loop; CUDA event
  "host gaps" alone under-measure it because a gap only shows where the GPU
  starved, not total GIL occupancy). Proceed past Gate 0 only if
  `1000 / H >= 1.3x` the projected finite-wave target.
- If `H` binds, the mitigation ladder is: per-segment decode graphs
  (section 6.5 — graphs are the primary GIL mitigation, not just launch-gap
  smoothing), then the deferred C++ enqueue/dispatcher work from the
  EP-island track. Multi-process stage workers are out of scope.
- Report `H` alongside `W` and `b` in every Phase 0/3 result so a
  below-target outcome is attributed to the correct resource.

## 6. Proposed implementation

### 6.1 Master feature gate

Add one opt-in master gate:

```text
GLM_INTER_REQUEST_DECODE_PIPELINE=1
```

It is eligible only when all of the following are true:

- GLM-5.2 target model;
- segmented LS-only topology;
- normal decode with `seqlen == 1`;
- at least two independent active sequence rows;
- no draft/verify window;
- paged GLM indexer cache active;
- no restored host-cache transition in flight;
- (review 2026-07-15) the slab preconditions of section 5.1 all hold:
  `glm_paged_indexer_deferred_write` unset, `GLM_IDX_TAIL_GRAPH` /
  `GLM_IDX_SCORE_KERNEL` / `GLM_IDX_FUSED_SCORE_TOPK` off, segment graph
  inactive, and per-item workspace params populated — otherwise the items
  run but every request switch rehydrates its full indexer history.

If eligibility is false before dispatch, use the existing path and report the
reason in debug telemetry. If failure occurs after dispatch, fail closed as
described above.

### 6.2 Persistent stage workers

Create the workers once per loaded segmented model and reuse them:

- one queue/worker/CUDA stream for each physical device;
- cuda:0 worker accepts `front` and `epilog` operations;
- cuda:1-7 workers each own one layer segment;
- one completion queue returns logits or exceptions to the caller;
- fixed CUDA events and boundary rings grow during warmup, then remain stable;
- worker loop runs under `torch.inference_mode()`;
- model unload sends sentinels, joins workers, destroys queues/events, and
  drops references deterministically.

A pipeline item contains only the state required for one request token. Keep
the implementation in `model_segmented.py` initially, next to the proven F7
prefill wavefront. Do not create a general pipeline framework before this
single use case passes.

### 6.3 Finite wavefront model API

Add an internal segmented-model method with the conceptual contract:

```python
forward_segmented_decode_pipeline(items) -> logits_in_input_order
```

For each item:

1. prepare the B1 input and request-local params;
2. enqueue `cuda0-front`;
3. each worker executes its existing `forward_ls(..., fwd_modules=...)` and
   hands the result to the next physical stage;
4. cuda:7 returns the final hidden state to cuda:0;
5. cuda:0 runs `epilog_fwd_modules` and posts logits;
6. the caller gathers logits in original compact-job order.

The first version drains all items and returns one logits batch to the
existing sampler. This preserves current Generator semantics and limits the
initial code surface. It still overlaps layer execution across requests.

### 6.4 Generator integration and stable slots

In `Generator.iterate_gen`:

- keep the current batch-wide path unchanged behind the feature gate;
- build one row params object per eligible request using stable views into the
  staged block table, cache lengths, positions, and input IDs;
- allocate a pipeline slot when a job becomes decode-ready;
- preserve that slot across compact-batch changes;
- release the slot only after the last in-flight item for that job completes;
- concatenate returned B1 logits in the same order expected by current
  sampling code;
- retain the existing batched sampler/readback initially;
- route B1 drain directly through the current production forward.

Cancellation while an item is in flight marks it cancelled but defers cache
page deallocation and slot reuse until its completion is observed. Its logits
are discarded. Admission may use a newly free slot only after that handoff.

### 6.5 Graph policy

Start eager at the segment level. This isolates scheduler overlap from graph
state and avoids inheriting the existing concurrent-graph memory-retention
defect.

Only if host launch gaps are a measured blocker:

- reuse the existing B1 per-segment graph path, not the B4 batched graph;
- stage all per-request scalars/block tables into fixed addresses per pipeline
  slot;
- key captures by segment and length bucket, never by request owner;
- because one worker serializes a segment, one graph workspace per
  segment/bucket is sufficient;
- require capture count to plateau in wave 1 and remain zero in waves 2-3.

Do not add graphs merely because they helped the old batched route. The
current 32k production profile has outer graphs off, so graph adoption needs
its own matched correctness and speed gate.

**Review note (2026-07-15).** Two corrections to this section:

1. Graphs are not only a launch-gap smoother here — they are the primary
   mitigation if the section-5.6 GIL ceiling binds, because a replayed graph
   collapses the per-layer Python dispatch chain that holds the GIL. If Gate
   0 measures `H` near or above 14 ms, expect this "only if" branch to be
   mandatory rather than optional, and budget for it.
2. Switching to graphs changes the slab mechanism, not just the launch path:
   the eager slab requires the segment graph to be inactive, and the
   graph-mode slab is a different branch gated on
   `GLM_CONCURRENT_DECODE_SEGMENT_GRAPH` that additionally forbids the
   kernel indexer tails outright (`mla.py:3072-3086`). Graph adoption
   therefore reruns the section-5.1 zero-rehydrate gate from scratch; a
   passing eager hydration result does not carry over.

### 6.6 Conditional persistent feedback

Do not implement persistent autoregressive feedback in the first patch.

Fund it only when the finite wavefront is coherent and memory-stable, reaches
at least 50 tok/s, and profiling proves fill/drain bubbles are the remaining
dominant loss. The persistent version may sample a completed request and
reinsert its next token while other requests are still in later stages.

This phase requires an in-flight-aware Generator event loop rather than the
current one-forward/one-batch barrier. It must preserve fairness, filtering,
streaming callbacks, cancellation, page ownership, and request ordering. It
is skipped entirely if the finite wavefront already clears the promotion
target.

### 6.7 Host RAM L2 compatibility

The live production server uses a 48-GiB host page store, but
`Generator.enable_host_page_store()` currently rejects
`max_batch_size != 1`. Therefore a true B4 pipeline cannot be promoted by
simply turning on the existing L2 flag. The initial scheduler/speed proof runs
with host L2 off to isolate decode compute; a passing pipeline then funds the
smallest batch-aware L2 extension.

The page payload itself is already structurally suitable: RAM records contain
canonical paged latent cache and all 21 FP32 DSA indexer sidecars, and the page
store already locks records, pins referenced GPU pages, and interlocks
defragmentation with transfers. The remaining blocker is request lifecycle,
not a new cache format.

Required changes for B4 L2:

1. Replace the cache-global one-shot restore marker
   `_restored_cache_pages[cache_id]` with a request-scoped restore ticket. A
   ticket contains cache identity, physical pages, logical positions, and a
   monotonically increasing restore generation.
2. Return/bind that ticket to the admitted `Job`/sequence instead of relying
   on `PageTable.last_host_admission` or allowing a later admission to
   overwrite the earlier request's model restore state.
3. Attach the ticket only to that request's first suffix-prefill/decode params,
   consume it exactly once, and hydrate/invalidate only its pipeline slot.
4. Complete every H2D restore before the item can enter cuda0-front. A page
   that is restoring, referenced by an active job, or used by an in-flight
   pipeline item remains ineligible for spill, overwrite, defrag, or slot
   reuse.
5. Keep the paged indexer sidecar canonical in pipeline mode. The current
   batch-1 L2 optimization sets `glm_paged_indexer_deferred_write=True`; that
   is incompatible with alternating request slabs because it disables the
   steady slab append path. Pipeline+L2 must use immediate per-token paged
   indexer writes, then append to the request's contiguous slab.
6. On a GPU-L1 or RAM-L2 cached-prefix admission, hydrate the new owner's slab
   once from canonical pages. Do not hydrate every time the request returns to
   a stage.
7. Preserve physical-page sharing: when four jobs request the same prefix, the
   first RAM restore should create one referenced GPU-L1 chain and later jobs
   should share it, not restore four copies. Their private tails and indexer
   slabs remain independent.
8. Keep background D2H conservative initially. The current activity predicate
   pauses spills while any job exists, preventing PCIe spill traffic from
   competing with decode boundaries. Only replace it with a finer
   `prefill_or_pipeline_inflight` predicate if measurements show the bounded
   queue never drains under real serving; do not trade decode throughput for
   speculative background admission.

The finite wavefront naturally drains before the next Generator iteration,
so its first L2 version can admit/restore new jobs only at that safe boundary.
If persistent feedback is implemented, request-scoped tickets and page pins
must also support admission while other requests remain in flight; no global
graph/indexer invalidation may race active stage workers.

## 7. Files expected to change

Keep changes surgical:

- `exllamav3/model/model_segmented.py`
  - stage workers, finite decode wavefront, cuda:0 front/epilog serialization,
    boundary events, and shutdown;
- `exllamav3/model/model.py`
  - minimal internal dispatch method if needed;
- `exllamav3/generator/generator.py`
  - eligibility, per-row params, stable pipeline slots, output ordering, and
    deferred cancellation cleanup; later, batch-aware host-store enablement
    and request-scoped restore-ticket consumption;
- `exllamav3/generator/pagetable.py` and `exllamav3/generator/job.py`
  - only in the L2 compatibility phase: return and retain request-scoped
    restore metadata instead of a cache-global/last-admission side channel;
- `exllamav3/modules/mla.py`
  - only the minimum needed to let a B1 pipeline item select its existing
    stable concurrent indexer slab and expose hydration counters;
- `tests/test_glm_inter_request_decode_pipeline.py`
  - scheduler/state/ordering/cancellation tests;
- `GLM/profile_inter_request_pipeline_decode.py`
  - stage attribution, two-prompt speed/quality, memory, and wave telemetry;
- `GLM/run_profile_inter_request_pipeline_decode.sh`
  - exact reproducible tmux-friendly launcher;
- `GLM/experiment_result.md`
  - mandatory record after every test, model gate, and benchmark.

Do not modify Gallama profiles or `run_3bpw_production.sh` during development.

## 8. Execution phases and gates

### Phase 0 — matched stage profile before functional changes

Instrument the current sequential B1 path with CUDA events for:

- each of the eight layer segments;
- every inter-segment hidden/top-k transfer;
- cuda:0 remote epilog;
- host gaps between segment launches;
- full model wall and sampling/readback.

Run the current exact production placement at 33,024 sparse context with Q8
cache, 2,048 prefill chunk, `n_warm=4`, and at least 128 measured decode
tokens. Record both required prompt fixtures separately.

In the same loaded process, record:

- ordinary B1;
- current B4 batched route on the same placement/cache/env;
- stage sum `W`, physical bottleneck `b`, projected finite B4 wall, and
  projected persistent ceiling;
- (review 2026-07-15) GIL-held host time per token `H` measured per section
  5.6, the per-wave serial host segment `s_host` (sampling, readback,
  `iterate_gen` bookkeeping), cuda:0 front+epilog service time reported as
  its own resource, and per-device VRAM headroom.

Before trusting any number: the probe must pass `--tensor-p` alongside the
topology YAML, and placement must be verified against `nvidia-smi` plus an
eager NLL sanity check — the known silent-misplacement failure mode
(eager NLL ~12 instead of ~2.2) invalidates every downstream measurement.

Gate:

- all output coherent;
- both prefill throughput/TTFT and decode reported;
- stage accounting explains at least 90% of synchronized full-forward wall;
- proceed if the conservative finite-wave projection
  `B / (W + (B-1)*b + s_host)` is >=45 tok/s and at least 1.5x the matched
  current B4 route, AND `1000 / H` is at least 1.3x that projection.

If one stage dominates, do not immediately sweep placements. First determine
whether its time is real compute, hidden transfer, indexer hydration, epilog,
or host launch idle.

### Phase 1 — CPU/fake-stage scheduler contract

Build the smallest reusable worker/queue implementation and test without the
full model.

Required tests:

- B1, B2, B4 ordering through eight logical segments plus cuda:0 epilog;
- outputs returned in input order despite intentionally skewed stage times;
- cuda:0 front and epilog never overlap;
- at most one operation uses a segment resource at a time;
- exception propagation cannot deadlock downstream workers;
- cancellation discards output and delays slot reuse until completion;
- clean shutdown with empty, busy, and failed queues;
- repeated waves allocate no new worker/event objects after warmup.

No performance claim is made from fake-stage tests. Log the test result in
`GLM/experiment_result.md` with prefill/decode marked N/A.

### Phase 2 — full-model B1/B2 correctness

Enable eager segment workers with real caches and stable request slots.

Gates:

- pipeline B1 diagnostic follows the same greedy token stream as ordinary B1
  from one fixed prefill state;
- B2 same-state serialized-vs-pipeline comparison over >=128 positions has
  100% argmax agreement; if exact logits differ, also record top-32 overlap,
  symmetric KL, and maximum/mean absolute delta;
- each request's indexer slab hydrates once on admission and never fully
  rehydrates in the steady window;
- top-k ownership never crosses requests;
- per-layer cache positions advance exactly once per accepted token;
- output finite, coherent, `max_run=1`, and free of repeated `!`, token zero,
  NUL, or newline collapse;
- no CUDA illegal access, Xid, OOB, or page-table validation error.

The accepted target-prefill MoE nondeterminism is not a failure. Compare
decode routes from the same prefill/cache state and gate generated behavior,
not independent first-token identity.

**Review note (2026-07-15).** Two attribution cautions for these gates:

1. The repeated-`!` corruption is a pre-existing intermittent failure of the
   production config (~1 in 4 runs), independent of this feature. Before
   attributing a `!` event to the pipeline, establish the matched baseline
   flake rate in the same process/placement; conversely, the pre-existing
   flake does not excuse a pipeline run that reproduces it more often.
2. The bit-exactness expectation is stronger here than it was for the
   batched B4 route, and that is a strength worth gating on: every pipeline
   item runs the same `bsz == 1` kernels and shapes as ordinary B1, so the
   B1-diagnostic comparison should be exactly identical, not merely
   argmax-identical. Divergence at B1 means a state or ordering bug, not
   numerics — treat it as a hard failure rather than recording KL.

### Phase 3 — B4 overlap and performance

Run the finite wavefront at B4. Prove actual overlap with an NVTX/timeline or
equivalent stage trace; a faster wall alone is not sufficient attribution.

Fast gate:

- exact current model/placement and 33,024 sparse context;
- cache capacity sufficient for four request slabs (start with the proven
  133,120-token experiment shape; repeat at the intended serving capacity
  only after the fast gate passes);
- prefill chunk 2,048, `n_warm=4`, `n_meas>=128`;
- B1 -> B4 -> B3 -> B2 -> B1 admission/drain;
- cancel one B4 request after eight full occupancy steps;
- at least 256 generated tokens for stable B4 occupancy timing;
- both required prompt fixtures tested separately.

Decision:

- `<50 tok/s`: stop and profile; do not add graphs or persistent feedback;
- `50-70 tok/s`: keep only if coherent and memory-flat, then fund exactly one
  profile-directed bubble-removal phase;
- `>=70 tok/s`: proceed directly to stability/API gates without speculative
  scheduler complexity.

### Phase 4 — memory and lifecycle stability

Run at least three full admission/drain waves in one loaded process.

Required:

- all stage workers and streams created before the measured waves;
- wave 1 may allocate fixed rings/slabs;
- wave 2 -> wave 3 allocated and reserved growth <=16 MiB per device;
- zero new full-slab hydration for unchanged owners;
- zero stale references to completed job params, logits, hidden states, CUDA
  events, or graph pools;
- cancellation and new-owner slot reuse remain coherent;
- B1 drain stays >=90% of matched B1;
- no recapture loop if optional graphs are active.

The current opt-in batched concurrent path grows 128 MiB/wave on cuda:0-2 and
32.5 MiB/wave on cuda:3-7. Matching that behavior is a failure, even if the
pipeline is faster.

### Phase 5 — optional persistent feedback

Execute only under the funding condition in section 6.6.

Predeclare the expected value from Phase-3 stage traces. Implement one-token
completion feedback without changing sampling semantics. Repeat all Phase
2-4 gates. Keep it only if it improves pooled B4 decode by at least 10% or is
required to clear 70 tok/s; otherwise revert it and retain the finite
wavefront.

### Phase 6 — API and promotion gate

Before the final API gate, execute the host-L2 compatibility sub-gate:

- enable `max_batch_size=4` with the same 48-GiB host-store capacity;
- prove a cold prompt, a GPU-L1 shared-prefix hit, and a forced RAM-L2 restore;
- test four synchronized shared-prefix requests and four distinct-prefix
  requests;
- require one restore ticket per admitted job, exact ticket consumption, and
  no cross-request page/indexer ownership;
- require the same greedy output/top-k behavior as the matched GPU-L1 arm from
  the same cached state;
- record `cached_pages/tokens`, `kv_ram_pages/tokens`, H2D restore wall and
  bytes, slab hydration counts, TTFT, prefill tok/s, and decode tok/s;
- repeat cancellation while restored pages are referenced, then admit a new
  owner into the released pipeline slot;
- verify queued D2H spills drain when the server becomes idle and that RAM
  capacity, pinned staging, and pending-page bounds remain hard limits.

Host-L2 decode must remain within 5% of the host-off pipeline after the
one-time restore/hydration step. Restore time is charged to TTFT and reported,
not hidden from the result. If L2 compatibility fails, keep the pipeline
experimental; do not replace the live 48-GiB production profile with a
host-off profile solely for decode speed.

Only after the in-process gates pass:

- expose a separate opt-in Gallama concurrency profile;
- keep the existing `glm-5.2` production profile unchanged;
- run cold server startup, four independent API requests, staggered arrival,
  cancellation, and drain;
- report per-request TTFT, aggregate prefill throughput, aggregate decode
  throughput, per-request decode rate, p50/p95 inter-token latency, memory,
  and generated quality;
- repeat after a server restart to exclude warm allocator/capture luck.

Run the final API matrix with RAM L2 enabled. A host-off rerun is allowed only
as a diagnostic attribution arm, not as the promoted result.

Promotion requires the section-2 target and a one-variable rollback:

```text
GLM_INTER_REQUEST_DECODE_PIPELINE=0
```

## 9. Required two-prompt evaluation policy

Every performance decision uses both fixed 32k task fixtures already added to
the GLM benchmark tooling:

1. **Code task:** explicit request to implement and test an asynchronous DAG
   runner.
2. **Creative question:** the memory-as-currency street-musician task.

Run and report them separately. Do not promote from a WikiText-only stream or
from one favorable branch. For B4, each fixture is its own four-request wave;
use distinct private tails/request identifiers so cache ownership and outputs
are genuinely independent while the requested task remains fixed.

For each fixture record:

- prompt tokens, cache capacity, max chunk, warm/measured tokens;
- per-request and aggregate prefill tok/s plus TTFT;
- aggregate decode tok/s and per-request rate;
- B1 matched control and current B4 matched control;
- unique-token count, max run, token hash, and generated text excerpt;
- human coherence assessment appropriate to code or creative prose;
- stage timing, hydration counts, cancellation result, and memory deltas.
- prompt-cache source (`cold`, GPU L1, or RAM L2), restored bytes/wall, and
  `kv_ram_pages/tokens` for the L2 phase.

The equal-weight pooled result decides speed. A fast code branch cannot hide a
creative regression, or vice versa.

## 10. Stop rules

Stop and reassess instead of layering on more changes when any of these holds:

- Gate 0 shows no credible overlap ceiling above 45 tok/s;
- Gate 0 measures GIL-held host time `H > 20 ms` per token and per-segment
  decode graphs are ruled out — the section-5.6 ceiling then caps B4 below
  the 50 tok/s stop line no matter how well stages overlap;
- steady items rehydrate full 32k indexer slabs on request switches;
- boundary transport or cuda:0 epilog consumes the predicted gain;
- the finite pipeline is below 50 tok/s after correctness is established;
- memory continues growing after fixed rings/workers have warmed;
- batch-aware RAM L2 consumes another request's restore marker, restores the
  same shared chain redundantly, or permits an in-flight page to spill/reuse;
- the pipeline win disappears by more than 5% after L2's one-time restore and
  slab hydration are excluded from steady decode;
- output ownership crosses requests or cancellation permits slot/page reuse
  while work is in flight;
- either required prompt becomes incoherent or degenerate;
- persistent feedback projects less than a 10% improvement over a working
  finite wavefront.

Do not respond to a failed gate with a broad placement, flag, graph, or kernel
sweep. Profile the failed term, make one targeted change, and rerun the same
fast gate.

## 11. Expected outcome

The most likely useful outcome is a separate B4 concurrency profile delivering
roughly **60-90 aggregate decode tok/s** at 32k sparse context, while individual
requests receive approximately one quarter of aggregate throughput during
full occupancy. The current B1 path should remain near 25 tok/s when the batch
drains.

Four requests cannot keep eight physical stages busy simultaneously, so B4 is
not the hardware saturation point. B8 may raise aggregate throughput further,
but at the current 256,256-token workspace it leaves only about 32k indexer
rows per slot, which is insufficient for the current 33,024 sparse gate. B8
therefore requires a later capacity/workspace design and must not delay the B4
proof.

The architecture is worth implementing because it converts otherwise idle
layer-split GPUs into useful work on independent requests. The plan remains
honest about the boundary: feasibility is strong; the exact gain and memory
cost are experimental results, not assumptions.

## 12. Review addendum (2026-07-15)

Overall verdict: **proceed to Phase 0 as written, with the amendments
embedded above.** The plan's core claims were verified against the working
tree and hold:

- `enable_host_page_store` rejects `max_batch_size != 1`
  (`generator.py:395`), so section 6.7's premise is correct;
- the concurrent slab mechanism, owner tracking, and one-shot hydration
  exist as described (`mla.py:3125-3183`, params read at `mla.py:3991-3993`);
- `glm_paged_indexer_deferred_write` is set on the B1 L2 path
  (`generator.py:1033,1430`) and consumed only at `bsz == 1`
  (`mla.py:3995`), confirming section 6.7 item 5;
- the F7 wavefront uses one thread + one stream per segment with
  event-ordered boundaries (`model_segmented.py:1158-1368`), so the
  proposed decode worker model reuses a proven concurrency shape;
- `last_host_admission` is a genuine last-writer-wins side channel
  (`pagetable.py:545-665`), so the restore-ticket redesign in 6.7 is
  necessary, not optional;
- the arithmetic checks out: 256,256-row workspace / 4 slots = ~64k rows per
  request (32k gate valid), / 8 slots = 32,032 < 33,024 (B8 correctly
  deferred).

The three findings that change execution, in priority order:

1. **Host/GIL ceiling (new section 5.6).** The single largest unmodeled
   risk. Every pipeline item repeats B1's full Python dispatch chain, and
   the GIL serializes that across workers. Measured `H` decides between
   "eager pipeline works", "graphs are mandatory", and "stop". This must be
   a Gate 0 number, not a Phase 3 surprise.
2. **Bottleneck realism (section 3 note).** `b ~= 5-8 ms` assumed balance
   the 25/23/7/5/5/5/5/3 split does not have; cuda:0 front+epilog is the
   probable bottleneck and a realistic `b` puts the 70 tok/s target at the
   ceiling's edge. The finite-wave model also omits the per-wave serial
   sampler/bookkeeping term `s_host`.
3. **Slab engagement preconditions (sections 5.1/6.1 notes).** The eager
   slab path silently degrades to full rehydrates if any of several params
   or env conditions is unmet at `bsz == 1`. Eligibility must assert them;
   the zero-rehydrate counter is the backstop.

Minor additions: module-global indexer state safety rests solely on
one-item-per-segment serialization (section 5.3 note); graph adoption
re-opens the hydration gate because graph-mode slabs are a different branch
(section 6.5 note); probes must pass `--tensor-p` and verify placement via
`nvidia-smi` + eager NLL before any number is trusted (Phase 0); the
repeated-`!` flake needs a baseline rate before attribution (Phase 2 note);
B1-diagnostic divergence is a hard state bug, not numerics, because pipeline
items reuse exact B1 kernels (Phase 2 note).

One scope opinion, no plan change required: given the known ~70% per-row
Python MLA share measured on the batched B4 route, the pipeline's honest
comparison target in Phase 3 is the *current* B4 batched route on the same
placement (as Gate 0 already requires), not the 21.85 tok/s serialized
number — quote both, but the 1.5x bar is against the batched route.
