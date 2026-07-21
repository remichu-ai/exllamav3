# Plan v3: make the two-PRO island beat layer split

**Date:** 2026-07-14 +08
**Status:** COMPLETE — P5 medium26 verifier-only PROMOTED; full-model P6 NO-GO
(supersedes the strategy sections of
`PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13.md` and
`PLAN_SM120_P2P_EP_ISLAND_RUNTIME_2026-07-14.md`; their measurements and
reopen conditions remain the evidence base)
**Scope:** GLM-5.2 sparse inference, canonical medium26 32k fixture first,
then MTP verify widths, then the full hybrid topology

## 1. Where the evidence stands (do not re-litigate)

Four parallelism designs are measured dead on this rig; none may be retried
without a new primitive:

| design | S1 | S4 | verdict |
|---|---:|---:|---|
| optimized LS (fresh control 2026-07-14) | **15.219 ms** | **24.063 ms** | reference |
| TP2 head-sharded 32/32 | 17.887 | 31.397 | dead — attention head-invariant at S<=8 |
| TP2 unsplit 64/0 | 18.248 | 31.180 | dead — proved head-split never contributed |
| TP2 replicated attention (P1) | 19.357 | 33.148 | dead — duplicated q_b/QxWK/VxWV/o_proj > deleted rendezvous |
| SM86 3090 sidecars | — | proj 23.66 | dead — CPU bounce + slow SM86 experts |
| whole-expert EP island runtime | 17.994 | 25.631 | NO-GO 01:39 |
| selective channel-TP island runtime | 17.088 | 25.600 | NO-GO 05:11 |

But both island **components** win decisively and correctly at S>=4:

| component (per MoE layer, S4) | all-local | island | saving x23 layers |
|---|---:|---:|---:|
| whole-expert EP, ordered events | 421.0 us | 254.8 us | **3.82 ms** (proj 20.61 ms) |
| channel-TP halves, SoA wire | 324.4 us | 210.3 us | 2.62 ms (proj 21.81 ms), cosine 1.0 |

And the saving scales with width: 1.65x (S4), 1.80x (S8), 1.88x (S16) —
8.4 ms/window at S8, 17.8 ms at S16.

### 1.1 The single remaining problem

Both runtimes lost the same way, and it is not transport, not correctness,
not kernel math:

- whole-expert runtime BSM: 9.548 ms measured vs 5.86 ms component projection
  → **+3.7 ms of in-BSM overhead**, plus ~1.3 ms leaked into attention;
- channel-TP runtime: BSM saved 1.52 ms but instrumented attention grew to
  25.04 ms → **~3.0 ms of exposure** outside BSM.

The per-layer island sequence in `_forward_ep_island`
(`block_sparse_mlp.py:1840`) is a Python-dispatched chain: wire views, three
`copy_` packs, event record, `torch.cuda.stream` context switch, a full
Python peer forward enqueue, return copy, event record, owner wait. That is
~100–160 us of **host** time per MoE layer executed from the one host thread
that layer split otherwise uses to run ahead. LS hides hundreds of small
launches behind enqueue depth; the island's per-layer host work drains that
pipeline and re-exposes launch latency everywhere — which is why *attention*
slowed down in a MoE experiment. This is the same disease that killed TP2
(rendezvous drain), reappearing as Python dispatch cost instead of
collectives.

**Thesis of this plan:** the island already wins on the device. It loses on
the host. Beat layer split by (a) never entering island code on the paths
where the island cannot win (S1, prefill), and (b) collapsing the per-layer
island host cost from ~100–160 us to ~10 us.

## 2. Budget math (medium26, 23 MoE layers)

Gates unchanged: S4 <= 23.2 ms, S1 <= 15.507 ms, prefill >= 95% of
same-session LS.

Whole-expert arithmetic: projection 20.61 ms + overhead <= 23.2 ms ⇒ total
runtime overhead budget **2.59 ms/window**. Measured overhead today is
~5.0 ms. Required cut: ~2.4 ms ≈ ~105 us/layer — squarely the size of the
Python dispatch term. The win does not require new kernels, only a cheaper
launch path for work that is already fast.

S1 is not fought at all: the design below makes S1 bit-identical to LS.

## 3. Design: selective whole-expert island with peer-side duplication

### 3.1 Placement (the key structural change)

- **Owner PRO:** the complete medium26 model, byte-identical to the LS
  placement — including the FULL 256-expert native bank per MoE layer. The
  LS reference already proves this fits one 96 GB PRO with 32k cache.
- **Peer PRO:** a duplicate copy of experts `[128,256)` only (plus wire and
  return buffers). Roughly half the routed weights; trivially fits. Nothing
  else — no attention, router, norms, cache.

This inverts the duplication that OOM'd on 2026-07-14 02:29: that attempt
duplicated on the *owner* (96 GB, full); the peer is nearly empty. Peer-side
duplication was proven viable by the selective channel-TP run — it failed on
execution shape, not memory.

### 3.2 Width policy

- **Prefill and S1: pure LS path.** `use_ep_island` is false; the forward
  never touches wire, events, peer stream, or halved banks. The owner bank is
  the native single-chain bank, so S1 = 15.2 ms and prefill = LS **by
  construction**, not by optimization. This resolves the S1 gate that both
  NO-GOs failed and removes the owner-halves repack that cost 12.3% at 32k.
- **Verifier widths 2 <= S <= 16: whole-expert EP.** Owner executes routes
  `< 128` on its native full bank via a **per-call routing-range override**
  (the grouped paths read `mine, maxe = self.routing_first, self.routing_last`
  at `block_sparse_mlp.py:1170,1656,2262`; make these call parameters
  defaulting to the attributes — no repack, no second bank, no extra
  launches). Peer executes routes `>= 128` on its duplicate bank. One flat
  SoA wire (the corrected contiguous layout — the 6,184-stride interleaved
  wire is retired permanently), FP32 return, owner adds.

Whole-expert is chosen over channel-TP for the island path because its
component saving is larger (166 vs 114 us/layer at S4), its owner-side subset
execution is free on the existing grouped kernel (expert granularity), and it
needs no strided-weight kernel work.

The prior plan's stop condition "owner must not duplicate all 256 experts"
was written for the full-model memory premise. For the medium26 gate and the
MTP-verify use case the owner holding the full bank IS the baseline
placement; the duplication lives on the otherwise-idle peer. Phase P6 re-opens
the memory question for the full model explicitly.

### 3.3 O(1) peer dispatch (the decisive engineering item)

Replace the per-layer Python peer sequence with a single pre-built launch.
Three candidate mechanisms, to be A/B'd at module level in P2 before any
full-forward run:

1. **Peer-side CUDA graphs, one per (layer, width).** The peer's work is
   shape-static: fixed-capacity wire slice in, grouped experts over data-driven
   IDs, fixed return buffer out. Capture once at load per width in
   {2,4,8,16}; steady state is `wait_event; graph.replay(); record_event` —
   ~5–10 us host. *This does not violate the 2026-07-13 verifier-graph ban:
   that finding killed graphing the owner window because the owner is ~93%
   device-busy with nothing to hide. The peer graph hides host dispatch on a
   nearly idle second device — the opposite regime. Confirm with one nsys
   trace in P2 before relying on it.* Risk: cross-device event semantics
   inside capture; P2P copy capture legality. If capture proves illegal for
   the copies, keep copies eager and graph only the grouped-expert body.
2. **C++ enqueue extension:** one `ep_island_dispatch(layer_idx, rows)` call
   that performs pack-copy, event record, peer copies, grouped launches,
   return copy, events from C++ (~10–20 us host). No capture-legality risk;
   more code.
3. **Dedicated peer enqueue thread** feeding pre-baked work descriptors.
   GIL-contended; least preferred; only if 1 and 2 both fail.

Also in scope, cheaper items measured to matter:

- pack the wire with one fused device-side kernel (or two writes overlapped
  with router epilogue), not three `copy_` calls;
- enqueue the owner's local grouped launch **before** touching any peer
  bookkeeping, so the owner stream is never idle behind Python;
- rebalance the static split away from 128/128 (sweep 112/144, 96/160): the
  owner also runs the shared expert, router, and next layer's attention
  enqueue, so equal expert counts over-load the owner side of the overlap.

### 3.4 Parity methodology fix (blocking, cheap)

The selective 32k run failed frozen parity with S1 cosine −0.06 while
generating coherently — on a width whose compute path was purely local. A
negative cosine against a frozen reference from a different session is not a
credible numeric drift signal; `probe_pipeline_gen_ab.py` already proved two
identical sequential LS prefills diverge by logitΔ~2.6. Before any gate run:

- freeze the reference **in-session** from the same process/prefill as the
  candidate comparison, and
- bound expected nondeterminism by comparing the LS arm against itself across
  two runs; the island contract is "within the LS self-distance", not
  "matches a stale .pt".

Without this fix a genuine win can fail promotion spuriously, and past
failures (0/4 argmax, overlap 0.09 on coherent output) are partly artifacts.

## 4. Phases and gates

**Progress 2026-07-14 07:48 +08:** P0 passed. The non-synchronizing host probe
measured `4.146ms/window` (`180.2us/layer`) inside the island dispatch block,
about 83% of the plan's approximate 5ms overhead. Matched Nsight captures found
`7.408ms` more owner internal gaps than LS, while 3.166/4.010ms of peer work
overlapped owner activity and both P2P directions cost only 0.069ms/window.
Host time and device gaps are causal/inclusive views and are not added. See
`RESULT_ISLAND_BEAT_LS_V3_P0_2026-07-14.md`. Proceed to P1.

**Progress 2026-07-14 08:00 +08:** P1 passed. The owner-full/peer-duplicate
topology loaded and kept prefill/S1 on the native owner path: canonical 32k
measured `2042.60 tok/s` prefill and `14.336ms` S1 versus retained LS
`2022.23 tok/s` and `15.219ms`. S4 island execution was finite at `24.873ms`;
generation was coherent (`unique=21`, max run 3). The existing real-weight SoA
component comparison supplies the tight arithmetic check; stale cross-process
full-logit parity was deliberately not reused. Proceed to P2 peer dispatch.

**Progress 2026-07-14 08:08 +08:** P2 hit its kill condition after the one
allowed focused fix. A peer-body graph reduced peer enqueue from about
`71.0` to `33.0us/layer`; one C++ wait/copy/graph/event submission reduced it
again to `17.4us/layer` and improved bounded S4 from `19.197` to `18.611ms`.
But total island host work was still `123.3us/layer`, above the explicit
`>60us/layer` kill line. The experimental graph/C++ runtime was removed. Do
not fund P3/P4 or further non-MTP S4 dispatch work.

**Progress 2026-07-14 08:13 +08:** P5 passed decisively with the retained P1
Python dispatcher and promoted the island as a **verifier-only medium26
feature**. On the identical 32k input/cache, S8 fell from LS `48.269ms` to EP
`26.760ms` (**-44.6%, 1.80x**), while prefill was `2021.15` vs `2034.31 tok/s`
(-0.65%), S1 was `14.870` vs `14.506ms` (+2.51%), and both 24-token streams
were coherent. S1/prefill remain pure LS by policy. See
`RESULT_ISLAND_BEAT_LS_V3_P5_2026-07-14.md`. P6 is now funded; no full-model
promotion is implied by the medium26 result.

### P0 — exposure attribution probe (half day, no new runtime)

Instrument the existing island runtimes: per-layer host-side duration of the
island block (perf_counter brackets), owner-stream exposed idle
(`probe_tp2_mla_region_breakdown.py --profile-kind busy`), peer-stream
timeline. Produce one table splitting the 5.0 ms whole-expert S4 overhead
into {host dispatch in BSM, owner idle outside BSM, peer critical path,
other}.

Gate: host dispatch + exposed idle account for >= 60% of the overhead.
**Kill:** if they do not — if the time is device-resident and structural —
the thesis is wrong; stop the non-MTP island and jump directly to P5.

### P1 — selective placement (owner-full + peer-duplicate) with LS bypass

Loader/topology work: peer segment loads duplicate experts `[128,256)`;
owner loads the unmodified LS placement; `use_ep_island` keys on
`2 <= rows <= 16`; per-call routing-range override for the owner's full bank.
Reuse the existing `ep` topology YAML machinery and `GLM_MOE_EP_ISLAND` gate.

Gate (canonical 32k, island enabled): prefill and S1 within noise of the
same-session LS control (this is a bypass-correctness test, not a speed
test); S4 island path finite, cosine 1.0-class on the component comparison
(the SoA wire already achieves relmean 2e-7).

### P2 — O(1) peer dispatch at module level

Extend `probe_moe_ep_island_widths.py` to drive the P1 banks through
mechanism 1 (peer graphs) and 2 (C++ enqueue) against the current Python
dispatch, S in {1,4,8,16} — measuring **host time per layer** and E2E.

Gates: host cost <= 15 us/layer; S4 island E2E <= 270 us/layer inside the
runtime banks; nsys shows peer compute overlapping owner compute.
**Kill:** best mechanism still costs > 60 us/layer host or S4 E2E > 300 us
after one focused fix — the exposure is then irreducible in-process; go to
P5 with the Python dispatcher as-is.

### P3 — full-forward integration + owner sequencing

Wire the P2 winner into `_forward_ep_island`; owner local launch first;
fused pack; split-ratio sweep (128/128, 112/144, 96/160) at S4/S8 module
level, take the best into the runtime.

Gate: instrumented 32k S4 BSM <= 7.0 ms (vs 11.09 LS / 9.55 prior) **and**
instrumented attention within 0.4 ms of the LS instrumented control — the
attention-inflation signature must be gone.

### P4 — canonical 32k decision gate

Same-session LS control + island candidate, parity per §3.4, tmux + JSON.

Gates: **S4 <= 23.2 ms**; S1 within 5% of LS (expected: equal); prefill >=
95%; coherent generation; parity within LS self-distance; no memory growth
over repeated requests. Two clean passes = promote medium26.
**Kill:** two clean S4 misses after P3's gate passed ⇒ the residual overhead
is structural; the non-MTP island is closed permanently, proceed to P5 only.

### P5 — the verify-width prize (runs even if P4 kills S4)

The island's economics are best exactly where MTP needs help: at S8 the
component saves 8.4 ms/window (826→460 us/layer), so even 3 ms of residual
exposure nets ~5 ms. Combine with V1 slot-widen (`TEMP_ROWS_GRAPH` 32→64,
`PLAN_VERIFIER_COST_DOWN_2026-07-13.md`) and measure the medium26 S8 window
EP vs LS. If S8 nets >= 15%, the island promotes as a **verifier-only**
feature for MTP mode — S1/prefill/decode stay pure LS by the §3.2 policy, so
it cannot regress the non-MTP product. This is the compounding route toward
the ~42 tok/s MTP ceiling, and it survives an S4 loss.

### P6 — full-model topology study (only after P4 or P5 promotes)

Re-open the memory question honestly: full-model owners cannot hold all
experts of their segment plus duplicates. Options to study: peer-duplicate
only the verify-width layers that fit; asymmetric layer counts (island pair
carries fewer layers, tail GPUs more); or owner-slim whole-expert with the
S1 loss confined to MTP-off contexts. Must model the wavefront double-booking
cost (`PLAN_SM120_P2P_EP_ISLAND_RUNTIME_2026-07-14.md` Phase D) and beat a
same-session all-LS control at 16k then 32k on both TTFT and decode.

**Final 2026-07-14 08:39 +08:** P6 is **NO-GO**. A four-layer full-model
candidate duplicated the peer's upper 128 experts for owner layers `[21,25)`
while preserving the exact `25/22/6/5/5/5/5/5` layer map. It failed to load
with 8 GiB peer reserve and loaded only after reducing peer headroom to 1 GiB.
At 16k it was finite and coherent, but S8 improved just `154.654 -> 151.597ms`
(`1.98%`) and S1 `45.691 -> 44.111ms` (`3.46%`). The raw TTFT difference
(`20.180 -> 13.589s`) is not attributable to EP because prefill bypasses the
island; an immediate cache-warm LS rerun segfaulted at pipeline prefill start,
so it cannot serve as a replacement control. The direct verifier gain is far
below P5's 15% bar, the memory margin is unsuitable for a 32k gate, and moving
layers to slower tail GPUs would work against the required TTFT win. Per the
gate, 32k was skipped. The selective-layer runtime and candidate YAML were
removed; only the production-prefill measurement option remains in the
benchmark harness. P5 stays a medium26 experimental promotion, not a full-model
production feature. See `RESULT_ISLAND_BEAT_LS_V3_P6_2026-07-14.md`.

## 5. Explicitly out of scope (proven dead or banned)

- Head-sharded, 64/0, or replicated-attention TP in any form.
- Owner-side weight repacking into channel halves (12.3% S1 loss) and
  owner-side duplication (OOM).
- The interleaved 6,184-stride wire.
- Owner-window CUDA graphs for the verifier (2026-07-13 nsys ban stands;
  §3.3 peer graphs are a different object and carry their own nsys gate).
- SM86/3090 expert sidecars and any cross-generation P2P island.
- Collective/transport tuning as a primary lever (1.2–1.35 ms total at S4).

## 6. Discipline (unchanged)

tmux + dedicated log + JSON per GPU run; update `GLM/experiment_result.md`
after every experiment; production 3.0bpw MUL1 + `EXL3_INT8_GEMV=1`;
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; exact placement YAML and
`--tensor-p` where applicable (verify placement via nvidia-smi + eager NLL
before trusting any probe); one candidate vs one retained control; commit
what passes, disable what misses.
