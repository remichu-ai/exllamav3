# Plan: two-PRO SM120 P2P expert-parallel island

**Date:** 2026-07-14 +08

**Status:** **IMPLEMENTED PROTOTYPE; NO-GO / STOPPED 2026-07-14 01:39 +08.**
The exact fused-wire component passed, but two clean canonical medium26 32k
runtime gates lost to optimized layer split and failed the S4 correctness
bound. Per sections 6 and 8, full-model and MTP phases were skipped. The
prototype remains disabled unless both its explicit EP topology and
`GLM_MOE_EP_ISLAND=1` are selected. See
`GLM/RESULT_SM120_P2P_EP_ISLAND_RUNTIME_NO_GO_2026-07-14.md`. **Updated
2026-07-14 00:57 +08** with the ordered-dependency realism probe
(section 3.3): the S1 component win was an ordering artifact (+11.9 us/layer
under real producer ordering, still inside the safety limit), S4 survives
(-166 us/layer, projected 20.61 ms), the win scales to 1.80x at S8 and 1.88x
at S16, and a single fused wire buffer buys back ~12 us/layer and holds S1 at
parity. Phase-A gates and the dispatch design amended accordingly.

**Scope:** GLM-5.2 sparse inference, first on the canonical medium-26 fixture,
then optionally as one stage in the full heterogeneous layer-split topology

**Final gate summary:** fresh grouped-LS control measured `2022.23` prefill
tok/s, `15.219 ms` S1 (`65.71 tok/s`), and `24.063 ms` S4. The first EP gate
measured `2035.78`, `17.377 ms`, and `25.993 ms`; the final direct-small-window
+ FP32-return EP gate measured `2015.70`, `17.994 ms`, and `25.631 ms`.
Prefill passed, but both decode widths lost and S4 missed the `<=23.2 ms` gate
twice. Frozen S4 parity also remained below contract (cosine min `0.8281`,
top-32 overlap min `0.09375`, 0/4 argmax), despite coherent generation. This
is the section-8 stop condition; no MTP speed claim was attempted.

## 1. Decision requested from review

Review whether a same-generation, direct-P2P pair should be implemented as an
asymmetric expert-parallel island:

- one RTX PRO 6000 Blackwell is the **owner** and runs the full transformer
  path, including MLA/DSA, cache/indexer, norms, router, shared expert, residual,
  and the local half of the routed experts;
- the second RTX PRO 6000 is an **expert peer** and runs only the complementary
  half of the routed experts;
- each routed-MoE layer has one owner-to-peer dispatch and one peer-to-owner
  partial-result return;
- there is no attention collective, no replicated attention execution, and no
  full-hidden-state all-reduce.

The component experiment funds one bounded medium-26 runtime prototype. It
does not yet justify a full-model port or production promotion.

## 2. Why this is a different hypothesis from failed TP and sidecars

The previous TP2 and heterogeneous-sidecar paths failed for different reasons:

1. Head-sharded MLA did not become faster at S1/S4 because the sparse attention
   kernel, latent cache/gather, and indexer are effectively head-invariant at
   these widths. TP retained roughly one rendezvous after attention and one
   after MoE per layer.
2. Replicating the complete short-row attention block removed attention
   collectives but duplicated q_b, QxWK, VxWV, and o_proj work. It regressed
   medium-26 from `17.887 -> 19.357 ms` at S1 and `31.397 -> 33.148 ms` at S4.
3. RTX 3090 expert sidecars had no CUDA P2P path from the SM120 owner and paid
   CPU-bounced transport plus slower SM86 expert kernels. The realistic static
   S4 projection was `23.660 ms`, missing the `23.2 ms` gate.

The proposed island avoids all three costs. Attention executes once on the
owner, only routed-expert work is split, and both sides use the same SM120
kernel over direct CUDA P2P.

This is expert parallelism, not conventional tensor parallelism. The peer does
not need the current layer's attention output or the next layer's residual. It
only needs the normalized MoE input, Top-8 routing data, and a place to return
its accumulated expert contribution.

## 3. Evidence available before implementation

### 3.1 Canonical medium-26 references

Model:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1-medium26
```

Fixed 32,768-token sparse workload:

| arm | prefill tok/s | S1 | S4 | quality |
|---|---:|---:|---:|---|
| optimized layer split / one PRO | 1698.02 | **14.769 ms** | **24.437 ms** | finite; coherent |
| TP2 32/32 | **3005.64** | 17.887 ms | 31.397 ms | parity pass; coherent |
| TP2 replicated short attention | 2985.46 | 19.357 ms | 33.148 ms | parity pass; coherent; NO-GO |

The primary development target remains S4 `<=23.2 ms`, at least 5% faster
than the optimized layer-split S4 reference. The S1 safety limit is
`<=15.507 ms`, no more than 5% slower than its layer-split reference.

### 3.2 Same-generation static-EP component result

The decisive probe used physical GPUs `0,6`, two RTX PRO 6000 Blackwell cards,
real layer-30 production MUL1 weights, all 256 experts, and a fixed
`[0,128) / [128,256)` expert partition. It included natural Top-8 partition
imbalance, both P2P transfers, overlapping local/remote expert compute, BF16
peer return, and owner accumulation.

| width | all 8 local | static EP end-to-end | per-layer delta | projected medium-26 |
|---|---:|---:|---:|---:|
| S1 | 97.575 us | 85.426 us | -12.148 us | 14.490 ms |
| S4 | 397.396 us | 218.217 us | -179.179 us | **20.316 ms** |

The P2P exchange-only round trip was `35.25 us`. The mean critical partition
held `5.14/8` routes at S1 and `5.10/8` at S4, so the projection does not assume
an impossible exact 4+4 route balance.

Correctness against all eight routes on the owner:

| width | cosine | relative mean error | max absolute error |
|---|---:|---:|---:|
| S1 | 0.99999958 | 0.00081325 | 0.00182283 |
| S4 | 0.99999923 | 0.00102593 | 0.00194347 |

The result is still a lower bound on runtime cost. It does not include the full
transformer, model loading/placement, per-layer integration, prefill, or graph
and scheduler interactions. **Superseded in part by section 3.3:** this probe
read a pre-materialized source with no cross-device producer ordering, and the
S1 "win" above does not survive real ordering.

### 3.3 Ordered-dependency realism, width scaling, and bandwidth (2026-07-14)

`GLM/probe_moe_ep_island_widths.py` re-ran the static 128/128 island with the
exact section-4.3 event sequence: a producer kernel writes the hidden state on
the owner stream and records `input_ready`; the peer stream waits on that event
before its P2P copies; the owner waits on `peer_done` before combining. The
baseline pays the same producer kernel. Log/JSON:
`/home/remichu/logs/glm-propro-ep-widths-r2-20260714.{log,json}`.

| width | baseline ordered | EP ordered | delta/layer | speedup | hidden-only wire | projected medium-26 |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 99.082 us | 110.966 us | **+11.885 us** | 0.893x | **98.570 us** | 15.042 ms (EP) / ~14.76 ms (fused wire) |
| S4 | 420.998 us | 254.792 us | -166.206 us | 1.652x | **243.066 us** | 20.614 ms (EP) / ~20.34 ms (fused wire) |
| S8 | 826.421 us | 459.822 us | -366.599 us | 1.797x | 462.963 us | n/a |
| S16 | 1646.272 us | 873.767 us | -772.505 us | 1.884x | 877.068 us | n/a |

Correctness held at every width through the ordered path (finite, cosine
`>=0.99999923`, relmean `<=0.001026`). Chunk-2048 P2P copies measured
`455 us` for 24 MiB in each direction, i.e. `~55.3 GB/s` sustained over the
NODE topology.

Four consequences for this plan:

1. **S1 is a small loss, not a win.** Real producer ordering costs
   `~25 us/layer` at S1 (event handshake plus three serialized small copies),
   flipping the funding probe's `-12.1 us` to `+11.9 us`. Projected S1 is
   `15.042 ms`, inside the `15.507 ms` safety limit but with only `0.47 ms`
   left for all runtime overhead. Treat S1 as a tolerated regression bounded
   by the safety gate, never as an expected improvement.
2. **S4 survives ordering** with `2.59 ms` of projected margin against the
   `23.2 ms` gate.
3. **The saving scales with window width** — 1.65x (S4), 1.80x (S8), 1.88x
   (S16) — approaching the ideal 2x as transport amortizes. Section 6.5 turns
   this into the speculative-decoding compounding argument.
4. **Two of the three small P2P copies cost ~12 us of serialized latency.**
   The `hidden-only wire` column keeps routing IDs/weights peer-resident so
   only hidden rows cross P2P; it restores S1 to parity (`98.57` vs
   `99.08 us`) and adds `-11.7 us/layer` at S4. The runtime must therefore
   dispatch with **one fused wire buffer** (section 4.3a), not three copies.

## 4. Proposed runtime architecture

### 4.1 Start with same-process, two-device execution

The first prototype should use the same Python process with one persistent CUDA
stream on each device, not the current multiprocess TP dispatcher. This is the
smallest design that matches the successful probe and avoids adding a pipe,
worker-command, NCCL rendezvous, or CPU shared-memory hop to a margin measured
in microseconds.

ExLlamaV3's layer-split runtime already owns modules on multiple CUDA devices
from one process. The expert peer can therefore be represented as a device-local
expert bank referenced by the owner's `BlockSparseMLP` without creating a full
TP rank.

Before integration, verify with an isolated cross-process A/B whether a future
persistent worker can match the same-process latency. Do not make the first
prototype depend on that result.

### 4.2 Static ownership

For every routed-MoE layer in the first prototype:

| component | owner PRO | peer PRO |
|---|---|---|
| MLA/DSA, cache, indexer | full | none |
| norms and routing gate | full | none |
| routed experts | `[0,128)` | `[128,256)` |
| shared expert and shared gate | full | none |
| residual and next-layer state | full | none |

No attention code or attention weight is added to the peer. Dense non-MoE
layers remain entirely on the owner for the medium prototype.

The `128/128` split is deliberate for Phase 1. It has already passed with
natural route imbalance and it keeps allocation auditable. Expert-frequency
placement or EPLB is a later optimization, not part of the feasibility gate.

### 4.3 One MoE-layer forward

For an input with S rows:

1. The owner completes attention, residual preparation, MoE pre-norm, and
   Top-8 routing on its normal stream.
2. The owner records an `input_ready` CUDA event.
3. The peer stream waits on `input_ready`, copies the normalized hidden rows,
   selected global expert IDs, and routing weights over P2P, then launches only
   experts `[128,256)`.
4. Without a host synchronization, the owner stream launches experts
   `[0,128)` and the shared expert.
5. The peer converts its accumulated routed contribution to BF16 in a
   persistent return buffer and records `peer_done`.
6. The owner stream waits on `peer_done`, copies the peer partial over P2P,
   accumulates it with the owner's FP32 local routed/shared contribution, and
   continues the residual path.

There must be no device-wide synchronize, Python future wait, or blocking
collective in this sequence. Dependencies must be stream-ordered CUDA events.
The producer event before the outbound copy is important: section 3.3 measured
its cost directly — the ordered handshake plus serialized small copies costs
`~25 us/layer` at S1 and `~35 us/layer` at S4 relative to the unordered probe.

### 4.3a Fused single wire buffer (required, from section 3.3)

Do not send hidden rows, expert IDs, and routing weights as three P2P copies.
Two of those copies cost `~12 us/layer` of serialized latency at S1/S4, which
is the entire difference between an S1 loss and S1 parity.

Instead, the owner packs one persistent wire tensor per island, e.g.
`[capacity, 6144 + 16]` FP16: the hidden row, followed by 8 expert IDs
(int16-in-half or a bitcast lane) and 8 routing weights. Packing is two tiny
device-side writes on the owner stream (overlappable with routing itself),
then exactly **one** P2P copy moves everything. The peer slices views; global
IDs translate to peer-local IDs inside the peer bank as before.

An alternative — replicating the tiny router (~3 MB) on the peer so the wire
carries only hidden rows — reaches the same measured bound, but pays an eager
gemv+sigmoid+topk launch chain on the peer per layer and duplicates routing
numerics. Prefer the fused pack; keep router replication as a fallback only if
packing measurably fails to reach `~99 us` at S1 in Phase A.

### 4.4 Persistent buffers

Allocate buffers once per EP island and reuse them:

- one fused wire tensor per direction (section 4.3a): owner-side packed
  `[capacity, hidden_size + routing_lanes]` FP16 source and its peer-side
  mirror; the peer's hidden/ID/weight views alias the mirror, so no separate
  peer copies exist;
- peer FP32 expert accumulator and BF16 wire buffer;
- owner BF16 receive buffer;
- one pair of reusable cross-device events per in-flight slot.

Use a small ring only if profiling proves that two in-flight slots restore
host run-ahead. Do not add a general queue in the first implementation.

Capacity must cover S1, S4, and the configured prefill chunk. A capacity change
may allocate only outside a timed forward. The benchmark must prove that no
per-layer `empty`, `zeros`, `.to(device)`, route packing, or host list
construction remains on the steady-state path.

### 4.5 Prefill policy

The first prototype should run the same owner-attention + expert-island design
for prefill rather than reviving the failed replicated-attention TP runtime.
This keeps one execution model and gives a fair comparison to the optimized
layer-split reference.

At chunk 2048, each hidden transfer is about 24 MiB. Section 3.3 measured the
actual pair: `455 us` per direction at `55.3 GB/s`, so the fully serialized
worst case is `~0.91 ms/layer`, `~21 ms` per 2048-token chunk across 23 MoE
layers. Against that cost the island halves per-GPU routed-expert FLOPs for
the chunk, and the outbound copy can overlap the previous layer's local
compute. Transport is therefore bounded and plausibly net-positive, but real
prefill uses different MoE kernels, so the 95% prefill gate in Phase B remains
mandatory; the component S1/S4 result does not predict prefill.

If medium EP passes decode but prefill falls below its gate, a second-stage
dual-mode design may use conventional head-sharded TP only for long prefill
and switch to owner-attention EP for S<=8. The previous P1 proved that
long-prefill sharded views and short-forward alternate views can coexist, but
that machinery should not be restored unless the simpler EP prefill actually
fails.

## 5. Minimal integration surface

Existing code already provides most of the weight-side behavior:

- `BlockSparseMLP.make_tp_allocation()` can allocate in whole-expert units;
- `BlockSparseMLP.tp_import()` supports `unit == "experts"`, imports one
  contiguous full-channel expert range, and tracks `routing_first/last`;
- the local grouped expert paths already ignore routes outside their owned
  range;
- owner-side routing and packed routing buffers already exist.

The new code should add an asymmetric execution path, not a second MoE
implementation. Expected touch points are:

1. `exllamav3/modules/block_sparse_mlp.py`: opt-in EP-island state, peer expert
   bank reference, persistent buffers/events, dispatch/combine forward path;
2. `exllamav3/model/model_tp_alloc.py` or a small adjacent allocator helper:
   exact `[0,128)` / `[128,256)` placement without creating a normal TP
   collective group;
3. segmented/model loading: allow one ordinary owner segment to declare one
   expert peer device and load its peer expert slices;
4. one exact-placement medium-26 YAML committed beside benchmark results;
5. the canonical medium benchmark harness extended only enough to select the
   EP-island placement and report its transport/compute phase timings.

Do not change MLA, DSA, cache ownership, generic TP collectives, or default
layer-split behavior for the first prototype.

Use one explicit rollback gate, for example `GLM_MOE_EP_ISLAND=1`, plus a
topology YAML that names owner, peer, and split expert. Default behavior must
remain byte-for-byte on the current path when the gate is off.

## 6. Phased execution and gates

### Phase R — expert review (current phase)

No runtime code is written. Resolve the review questions in section 9 and
choose the same-process transport unless there is concrete evidence that it
cannot coexist with the loader or graph scheduler.

Deliverable: an amended plan with transport and prefill policy explicitly
accepted.

### Phase A — transport and allocation realism

Build the smallest module-level harness that loads the owner/peer expert banks
through the intended runtime allocation path and executes the event-ordered
dispatch/combine loop.

Test S1, S4, and one chunk-sized point. Record:

- P2P capability and actual GPU names;
- outbound, peer-compute, local-compute, return/combine, and end-to-end timing;
- route counts on both partitions;
- peak memory on both GPUs;
- finite output, cosine, relative error, and max error against all-local.

Fast gates (amended 2026-07-14 to the **ordered** references from section 3.3,
which include the producer-event dependency the runtime cannot avoid):

- S4 integrated MoE E2E `<=270 us`; the ordered component references are
  `254.792 us` (three-copy) and `243.066 us` (hidden-only wire bound); the
  fused-wire runtime should land near `245 us`;
- S1 integrated MoE E2E `<=105 us`; the ordered references are `110.966 us`
  (three-copy, a loss) and `98.570 us` (hidden-only bound); this gate is only
  reachable with the fused wire buffer of section 4.3a;
- S8 integrated MoE E2E `<=490 us`; the ordered reference is `459.822 us`
  (record it even though no medium S8 gate exists yet — section 6.5);
- P2P exchange round trip remains `<=45 us` for S1/S4;
- S4 cosine `>=0.999`, finite output, no dropped or double-counted route;
- no steady-state allocation or host/device synchronization.

Kill the runtime prototype immediately if its transport layer loses more than
`~100 us` per S4 MoE layer relative to the ordered component result. That
would consume over half of the measured S4 advantage before the transformer is
integrated.

### Phase B — medium-26 full forward

Integrate only the canonical medium-26 fixture, with exact placement and outer
graphs/prefill pipeline disabled to match the retained reference. Use the same
fixed prompt/hash, cache, chunk, warmup, and measured window counts as
`PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13.md`.

Run one same-session optimized layer-split control and one EP candidate. Every
run reports:

- prefill tok/s and TTFT;
- S1 latency and tok/s;
- synchronized S4 mean latency;
- per-layer EP timing distribution and route imbalance;
- finite/logit metrics and coherent greedy generation.

Development gates:

- S4 `<=23.2 ms`;
- S1 `<=15.507 ms`;
- prefill at least 95% of the same-session optimized layer-split control;
- all rows finite, cosine `>=0.95`, top-32 overlap `>=0.50`, and no systematic
  S4 argmax regression outside the accepted GLM nondeterminism policy;
- coherent 24-token generation, no repeated-token/newline collapse;
- no memory growth across repeated requests.

The S4 gate is the primary funding decision. The ordered component projection
(section 3.3) has `2.59 ms` of margin versus the `23.2 ms` gate. S1 is
expected to be a small regression: the ordered projection is `15.042 ms`
against the `15.507 ms` limit (`0.47 ms` of margin), improving to roughly
parity with the fused wire buffer. An S1 miss with an S4 pass may justify a
later S1-local fallback only if memory permits, but it is not a promotion
pass by itself.

### Phase C — clean confirmation and scheduler compatibility

Only after Phase B passes:

1. repeat the winning candidate in a fresh tmux session;
2. test two sequential requests to catch stale event/buffer state;
3. test the promoted sparse prefill/decode flags relevant to the intended
   context, with outer cross-device graphs still off initially;
4. profile for accidental device sync and loss of host run-ahead;
5. decide whether graph capture is unsupported, unnecessary, or worth a
   separate scoped task.

Promotion gate: repeat the Phase-B performance and correctness result within
normal variance, with no request-reuse failure.

### Phase D — full-model topology study

Only after medium confirmation, design an exact full-model placement where the
two PROs form one joint EP stage and the remaining GPUs retain layer-split
segments. Rebalance layers from measured stage latency and memory; do not reuse
the current F7 boundaries unchanged.

The study must account for a major scheduling tradeoff: coupling the two PROs
for every routed-MoE layer removes their ability to advance independent
layer-split stages. A local medium win does not prove a full pipeline win.

Full-model gates at 16k first, then 32k sparse:

- both prefill/TTFT and decode throughput versus a same-session exact-placement
  layer-split control;
- coherent generation and bounded correctness metrics;
- no loss from pipeline-stage imbalance larger than the local EP saving;
- no use of the isolated RTX 4090 or cross-island CPU bounce in an EP group.

### Phase E — optional topology expansion

Do not include the RTX 5090 or RTX 3090 island in the first implementation.

- The 5090 is SM120 and CUDA reports P2P with both PROs, but visible pair `1:2`
  has previously required `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`. It needs an
  independent real-kernel transport gate before joining the island.
- The four RTX 3090s report mutual same-generation P2P, but their SM86 expert
  kernel and four-way Top-8 fanout/imbalance must be measured independently.
  The failed cross-generation result does not prove or disprove a 3090-only EP
  island.
- The RTX 4090 is outside every measured P2P island and is excluded.

### 6.5 Speculative-decoding compounding (added 2026-07-14)

The width-scaling result in section 3.3 changes where this island's value
peaks. The ordered speedup grows with window width — 1.65x at S4, 1.80x at
S8, 1.88x at S16 — because the fixed `~35-60 us` transport/handshake cost
amortizes while the split expert compute keeps halving. Per 23-layer medium
window, the island saves `3.8 ms` at S4, `8.4 ms` at S8, and `17.8 ms` at S16
of MoE time.

This is exactly the cost curve that has been blocking wider MTP windows:

- `GLM/PLAN_VERIFIER_COST_DOWN_2026-07-13.md` projects S=8 verify at
  `~130-140 ms` full-model after V1 slot-widen + V2 row-chunked scorer, from
  `165 ms`. Grouped-verify MoE is the dominant residual term, and the island
  attacks precisely that term at its best operating point.
- `GLM/PLAN_MTP_WINNING_2026-07-13.md` caps its ceiling partly because each
  extra speculative row costs near-linear MoE time on one GPU. With two PROs
  in an EP island the marginal row costs roughly half, which shifts the
  optimal window/acceptance trade toward larger S.

Concretely, after Phase B passes at S4, Phase C should add one S=8 measurement
using the V1 slot-widen surface (`TEMP_ROWS_GRAPH` 32 -> 64) so both tracks
share one number: EP-island S8 window latency on medium-26. If the ordered
component scaling holds (`~460 us/layer` vs `826 us` all-local), the combined
EP + verifier-cost-down path is the strongest known route to the `~42 tok/s`
MTP ceiling in the 3.0bpw roadmap, because it improves the verify step without
touching the (already killed) verifier-graph route and remains fully eager.

Two cautions:

- The verifier cost-down plan's S>=5 surfaces are not yet modernized (fused
  scorer capped at S<=5, grouped verify at 32 slots); the island does not
  remove that work, it multiplies its payoff.
- Draft-side costs (indexer score kernel, draft chain) are untouched by EP;
  the island only halves the verify MoE term. Do not re-project MTP ceilings
  until an integrated S8 window is measured.

## 7. Correctness contract

The reference is the same owner executing all eight routed experts. Check the
combined routed/shared contribution before the residual and the final layer
output.

Required invariants:

- every Top-8 route contributes exactly once;
- global expert IDs are translated to peer-local IDs only inside the peer
  expert bank;
- router weights are unchanged by transfer;
- local and peer output shapes/dtypes match for every S;
- the peer BF16 wire conversion occurs after its FP32 expert accumulation;
- owner accumulation order is fixed and documented;
- empty-local or empty-peer route sets return zeros without launching invalid
  grouped kernels;
- request reset cannot reuse an unfinished event or stale buffer contents.

Do not require exact final logits. Follow the repository's GLM policy: finite
and bounded metrics, top-k overlap/candidate margins, and coherent generation.
The narrow component comparison should remain much tighter than the final
model gate.

## 8. Stop/rollback conditions

Stop this track and leave the default runtime unchanged if any of these holds:

- direct P2P silently falls back to host staging on the chosen pair;
- Phase-A S4 module latency exceeds `250 us` after one focused transport fix;
- full medium S4 misses `23.2 ms` in two clean runs;
- prefill loses more than 5% versus the same-session layer-split control;
- the owner must duplicate all 256 experts to support correctness or S1;
- peer scheduling introduces a device-wide synchronize per MoE layer;
- output corruption, deadlock, stale-request state, or unbounded allocation
  remains after one root-cause attempt;
- the full-model stage loses more wavefront overlap than EP saves locally.

Rollback is the EP topology/env gate off. No existing TP or layer-split path
should need to be reverted.

## 9. Questions for expert advice

Questions 2, 4, and 6 now have measured partial answers from section 3.3;
they remain listed for review of the interpretation.

1. Is same-process multi-device stream/event execution the right low-latency
   transport here, or is there a CUDA-IPC/NCCL point-to-point mechanism that
   can preserve the measured `~35 us` exchange while isolating CUDA contexts?
2. What is the safest event ordering for a peer-stream P2P read of an owner
   tensor produced immediately beforehand? Are cross-device `wait_event`
   semantics sufficient on this PCIe topology, or should the implementation
   call a lower-level `cudaMemcpyPeerAsync` wrapper?
   *Measured 2026-07-14: cross-device `wait_event` ordering worked and stayed
   bit-consistent at S1-S16; its serialized cost is `~25-35 us/layer`, which
   the fused wire buffer partially recovers. Open sub-question: whether a
   lower-level copy path can shave the remaining handshake latency.*
3. Can peer expert kernels overlap owner expert kernels reliably when the
   outbound and return copies share the same PCIe root complex? Which Nsight
   counters best prove real overlap rather than asynchronous timestamping?
4. Is BF16 the correct wire dtype for the peer partial? It matches the current
   TP reduction semantics and passed the component comparison, but would FP32
   return materially improve stability for an acceptable transfer cost?
   *Measured 2026-07-14: BF16 return stayed bounded through the ordered path
   at S1-S16 (cosine `>=0.99999923`, relmean `<=0.001026`).*
5. Should prefill use the same asymmetric EP path first, or should the runtime
   retain conventional 32/32 head-sharded TP for long forwards from day one?
6. Is a static contiguous `128/128` expert partition preferable for launch
   simplicity, or is expert-frequency placement likely necessary even at
   batch/sequence width 1–4?
   *Measured 2026-07-14: static 128/128 with natural imbalance (mean critical
   side ~5.1 of 8 routes) still delivered 1.65-1.88x at S4-S16; frequency
   placement remains a later optimization, not a feasibility need.*
7. Can the peer expert bank reuse `BlockSparseMLP.tp_import(unit="experts")`
   cleanly without instantiating a TP process group, or should allocation be a
   new explicit module type?
8. Are there CUDA graph limitations for one graph launching work/copies on two
   devices that should make EP permanently eager, especially with request
   reuse and sparse dynamic routing?
9. For the full heterogeneous model, how should the wavefront scheduler model
   a two-device EP island so that the peer is not double-booked as an
   independent layer-split stage?

## 10. Experiment and change discipline

- Run every GPU/model task in tmux with a dedicated log and JSON result.
- Update `GLM/experiment_result.md` after every component, correctness, or
  performance run.
- Use the production 3.0bpw MUL1 quant and `EXL3_INT8_GEMV=1` unless an A/B
  explicitly targets that kernel.
- Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Pin exact layer and expert placement in YAML for every reference result.
- Fast-iterate one candidate against one retained control; do not sweep
  unrelated modes.
- Record physical GPU names, `CUDA_VISIBLE_DEVICES`, P2P matrix, prompt/cache,
  chunk, sparse knobs, prefill/TTFT, decode/S4, and generated-text quality.
- Commit validated code/docs; remove or disable candidates that miss their
  declared gate.

## 11. Existing artifacts

- Component probe: `GLM/probe_moe_ep_island_two_gpu.py`
- Ordered/width-scaling/bandwidth probe: `GLM/probe_moe_ep_island_widths.py`
- Ordered/width-scaling log/JSON:
  `/home/remichu/logs/glm-propro-ep-widths-r2-20260714.{log,json}`
- Feasibility result: `GLM/RESULT_SM120_P2P_EP_ISLAND_2026-07-14.md`
- Ideal 4+4 log/JSON:
  `/home/remichu/logs/glm-propro-ep-lb-20260714.{log,json}`
- Static 128/128 log/JSON:
  `/home/remichu/logs/glm-propro-ep-static-20260714.{log,json}`
- Failed cross-generation control:
  `GLM/RESULT_SM120_SM86_MOE_SIDECAR_2026-07-14.md`
- Prior TP root-cause and baseline:
  `GLM/PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13.md`
