# Strategy: winning path for concurrent (B2-B4) batched MLA + DSA decode

**Date:** 2026-07-15 +08 (afternoon review of the full 2026-07-15 batching
campaign)

**Status:** PROPOSED — written before any code change, per owner instruction.
Phase A was then implemented and gated the same afternoon: `_idx_static_pos`
de-aliased (module-private + recorded cs copy + foreign-capture guard +
persistent `_idx_out_*`), focused suites 110/110, and the exact 11:37
crash configuration (synchronous B2 dual-forward, `GLM_IDX_DECODE_GRAPH=1`)
completed with zero illegal access / Xid
(`/home/remichu/logs/glm-idxpos-dealias-gateA-20260715.{log,json}`).
Phase B was executed the same afternoon (experiment_result.md 13:50 and
14:22 entries): fixed-capacity staging + owner-agnostic identity landed;
Gate C found and fixed a SECOND latent root cause (B1 segment graphs
captured raw per-step block-table temporaries — `mla.py` indexer and
`cache_block_table` paths — surviving on allocator reuse; the true B2→B1
OOB). Waves 2-3 now replay with ZERO captures, no OOB, coherent distinct
streams, clean cancel. Honest misses: B4 steady is 28.1-28.75 tok/s with
the numerics-closed batched path and **21.1-21.4 tok/s bit-exact** (below
the 21.85 serialization anchor — Exit 1 alone is not viable; Exit 2 mgemv
is the funded lever), and allocated memory grows +32.5..128 MiB/wave from a
per-wave serving retention that is independent of graphs and of the MLA
path (attribution open). Phase C/D remain unexecuted.

**Decision update (2026-07-15):** the owner chose the vLLM-style non-invariant
batch contract, with explicit rollback if real quality is unsatisfactory.
This supersedes the strategy's exact-B1 requirement and closes the proposed
M=4 bit-identical GEMV work as unnecessary for the current objective. The
already-measured batched MLA + compact-attention path is the candidate:
same-state argmax agreement must remain >=99%, mean top-32 overlap >=90%,
mean symmetric KL <=0.05, and every real stream must remain coherent. It
defaults on only under `GLM_CONCURRENT_DECODE_SEGMENT_GRAPH=1`; set
`GLM_CONCURRENT_BATCHED_MLA=0` for the exact rollback. Flat wave-to-wave
memory is still required before serving promotion.

The completed post-decision gate confirms this route: B4 reached 27.91 and
28.50 aggregate tok/s in the two long occupancy waves, B1 stayed at
24.95-25.00, all streams were coherent, and waves 2-3 performed zero graph
captures. The quality diagnostic passed the aggregate contract (426/426
argmax agreement, 0.9211 mean top-32 overlap, 0.02140 mean symmetric KL). A
row/row negative control itself flipped 1/426 argmaxes and had worse mean KL,
which rejects per-sample maximum drift as an oracle for this harness. Memory
still grew 128 MiB/wave on cuda:0-2 and 32.5 MiB/wave on cuda:3-7; Phase D/API
promotion remains blocked on that retention.

**Objective:** Recover a promotable concurrent-serving profile (B4 aggregate
>= 30 tok/s steady, bit-safe numerics, flat memory across waves) from the
three seemingly-dead ends of the 2026-07-15 campaign:

1. P1 batched MLA closed as numerics NO-GO (cosine 0.9937 < 0.9999; 3/426
   argmax flips).
2. P2 concurrent segment graphs fast on fixed rows (B4 112.93 ms / 35.42
   tok/s) but failed serving: distinct-tail B4 only 27.72 tok/s and 89-352
   MiB/device memory growth per wave.
3. The bounded fixed-slot/reset stability retry was closed after repeated
   CUDA illegal accesses in `_indexer_write_paged`.

The central claim of this document: **all three dead ends trace to two
specific, fixable structural facts, and one of the three closures was a
misattribution.** None of the standing NO-GO verdicts needs to be weakened;
they need to be routed around.

---

## 1. Root-cause finding R1 — the stability retry was killed by a
## pre-existing pointer-aliasing bug, not by the fixed-slot design

The 11:03-11:15 fixed-slot gate aborts and the 11:25-11:40 drift-gate aborts
all share one fault signature: CUDA illegal access / Xid 31 MMU **read** fault
sourced at the tensor fed into `MLA._indexer_write_paged()`. The 11:37 pointer
trace proved the invalid pointer is **the output of the layer-0 fixed-shape
indexer-prefix CUDA graph** (`_glm_indexer_decode_graphed`), and the fault
vanished with `GLM_IDX_DECODE_GRAPH=0`. The fixed-slot code had not replaced
or reset any graph at the failure point in any of the diagnostics.

The mechanism is visible in the source:

- `mla.py:2308-2311` (`_segment_graph_bind_state`): the indexer prefix
  graph's static position tensor is **aliased** to the generator-owned
  segment-graph scalar: `self._idx_static_pos = cs_dev`. The prefix graph is
  then captured against that raw address.
- `mla.py:3297-3300`: the alias is re-validated **only while
  `_segment_graph_active` is true**. Any *eager* step taken after the
  concurrent graph state has been replaced (owner-guard invalidation,
  transition epoch, explicit reset — exactly the events the serving waves
  generate) reaches the else-branch at `mla.py:3372-3375`, which does
  `spos.copy_(positions)` **into the old, possibly-freed `cs_dev`** and then
  replays a graph captured against dangling addresses. With
  `expandable_segments:True` the freed VA can be unmapped ⇒ Xid 31 at a
  repeatable address, which is precisely what was observed
  (`0xb4_80000000`).
- The same aliasing also runs in the opposite direction: when `cs_dev` is
  still alive, the eager arm's `spos.copy_(positions)` **corrupts the live
  segment graph's cache_seqlens scalar**. That is a parsimonious explanation
  for the r2/r4 dual-parity replay illegal accesses ("an eager forward
  before or after a live graph mutates module-side state the captured graph
  expects to own") and plausibly for the older sparse-replay cache
  corruption and the 1-in-4 flaky `!!!!` production corruption.

**Consequence:** the fixed-B4 staging + explicit `CUDAGraph.reset()` design
(10:59 preflight, 115 tests passed, independently approved by Pi) was rolled
back on evidence that did not implicate it. It should be reinstated *after*
R1 is fixed.

**Fix (Phase A):** make `_idx_static_pos` unconditionally module-private.

- Allocate it once next to `_idx_static_x` in `_ensure_idx_graph_state`;
  never rebind it to `cs_dev`.
- In the segment-active branch of `_glm_indexer_decode_graphed`, copy the
  live scalar into it (`spos.copy_(self._segment_graph_state_cs)`), matching
  the already-existing `_latent_graph_idx` copy pattern at `mla.py:3341-3342`.
  Inside an outer capture this records a D2D copy that re-binds at each
  capture, so replaced outer graphs can never leave a dangling read.
- Drop the alias assignment in `_segment_graph_bind_state` (keep the
  `_idx_graph = None` invalidation on pointer change as belt-and-braces).
- Audit the two remaining cross-owner aliases (`_decode_graph_T`,
  `_latent_graph_idx`) for the same eager-after-replacement hole; they are
  generator-owned and rebound on every bind, but the eager row-loop arm must
  never write through them.

**Gate A (predeclared):** synchronous (`CUDA_LAUNCH_BLOCKING=1`) two-token B2
concurrent probe with `GLM_IDX_DECODE_GRAPH=1` completes with no illegal
access / Xid — the exact configuration that faulted on 2026-07-15 11:37.
Focused suites (`test_glm_decode_segment_graph.py`,
`test_glm_indexer_topk_backends.py`, `test_glm_idx_topk_oracle.py`) stay
green. Bonus (not required): rerun the known flaky production config a few
times to see whether the 1/4 `!!!!` corruption frequency drops.

---

## 2. Root-cause finding R2 — the numerics NO-GO is a kernel-dispatch
## boundary, and there are two exact exits

The bounded-drift closure demands "a materially different numerically
equivalent kernel, not a looser post-hoc contract". The drift source is now
locatable rather than mysterious:

- `exllamav3/modules/quant/exl3.py:124-142`: `rows == 1` dispatches the INT8
  GEMV path (`EXL3_INT8_GEMV`, production-enabled) or `ext.exl3_gemv`;
  `rows > 1` goes through `self.bc.run_alloc` — the cooperative GEMM with a
  different accumulation schedule. A `[4,1,h] → [4,h]` batched projection
  **cannot** match four `[1,h]` GEMV calls bit-for-bit through this seam; the
  2/3 mismatch attribution to "packed EXL3 GEMV-to-small-GEMM arithmetic" is
  a structural fact, not noise.
- The INT8 GEMV kernel already contains a **multi-row template**:
  `exl3_gemv_int8.cu` templates `exl3_gemv_int8_sq_kernel<bits, M, ...>` on
  M with the comment "M activation rows share the decoded weights … Stage one
  slice for M activation rows … **Bit-identical in every block that stages
  the same slice**". Today the selector instantiates only `M=1,2` and the
  host path bails at `size_m > 2` (`exl3_gemv_int8.cu:1489-1491, 1532`).

Two exact exits, cheapest first:

**Exit 1 (no kernel work): per-row exact kernels under the bucket graph.**
Keep every quantized matmul and the attention epilog as the *existing*
per-row calls — bit-exact against the B1 reference by construction — and
recover the cost not by batching the math but by **capturing the whole
row-loop step inside the P2 bucket graph**, where the ~70-90 ms/step of
Python dispatch and inter-layer host gaps (Phase-0: ~38 ms gaps + ~29 ms
projection dispatch + idx/cache dispatch) replay for free. Expected B4 step:
~135-155 ms ⇒ **27-31 tok/s aggregate**, bit-exact, promotable on numerics
without touching the drift contract at all.

**Exit 2 (small kernel work, the "materially different numerically
equivalent kernel"): extend the INT8 sq-GEMV to M=4 with a pinned
decomposition.** Instantiate `M=3,4`, and pin `rows_per`/`ksplit` to the
values the M=1 schedule produces (the `decomp` lambda at
`exl3_gemv_int8.cu:1540-1550` currently lets `rows_max(M)` shrink the slice,
which would change the reduction order). Each row then accumulates the same
slices in the same order as a solo call, while the trellis decode and B
stream are read once for all four rows — the actual bandwidth win batching
was after. Risks to check *before* any model run: shared-memory budget at
`rows_per(M=1) × M=4` may not fit (if it doesn't, fall back to Exit 1 for
those shapes), and the per-slice epilogue combine must stay serial and
deterministic.

**Gate B (predeclared):** Exit 1 candidate must produce **bit-identical
greedy tokens** to the current row-loop reference over >= 64 steps on the 33k
fixture at B2 and B4 (this should hold by construction; any mismatch is a
bug, not a tolerance question). Exit 2 gets a standalone kernel unit gate
first: `M=4` output bit-equal to four `M=1` calls on randomized
weights/activations across all production shapes, on SM120 *and* SM86; only
then may it replace the per-row calls inside the graph, re-running the same
bit-identity model gate.

The historical P1 batched-GEMM path (`GLM_CONCURRENT_BATCHED_MLA` +
`GLM_CONCURRENT_BATCHED_ATTN`) stays closed. Batched elementwise ops
(RoPE/norm/concat) may be folded in later, but each op individually must
first pass a bit-equality unit check against its per-row form; anything that
fails stays per-row (under a graph, per-row elementwise is nearly free).

---

## 3. Root-cause finding R3 — the serving-speed gap and the memory growth
## are the same defect: owner-dependent graph identity

The three-wave gate failed on two numbers (B4 27.72 vs 35.42 tok/s; +89-352
MiB/device/wave) that share one cause: graphs are keyed by *(bucket, ordered
owner serials, transition epoch)*, so every admission/drain/cancel forces
recapture — five recaptures per wave on cuda:1-7. Each recapture allocates a
fresh graph pool (growth) and each wave spends its short occupancy windows
half-in-transition (speed). The wave gate's tiny `max_new` (28-48 tokens)
then amortizes capture cost over almost nothing.

Owner identity leaked into graph identity for exactly two reasons, both
removable:

1. **Per-request state captured by address.** The fixed-B4 staging design
   (10:59, rolled back on the misattributed R1 crash) already solved this:
   block tables, positions, incoming top-k, and per-layer/per-row scalars
   staged in backing tensors sized once for B4, each bucket seeing its
   first-B view. Reinstate it.
2. **Slab ownership by job serial.** Workspace *addressing* is already by
   compact row (`mla.py:4696`), but hydration validity is tracked by owner
   serial, and a replayed graph cannot run the host-side owner check. Invert
   the contract: slabs belong to **compact row indices**, and the generator's
   already-mandatory *eager transition step* (which runs on every compact-
   batch change) rehydrates any row whose owner changed and refreshes the
   staged block-table rows. Rehydrate cost is per-transition (rare), not
   per-step — the exact trade P2 was designed around.

With per-request state fully data-staged, graph identity reduces to
*(compact B, length bucket)*: **capture once, replay forever**. Owner guards
and transition epochs remain as *assertions* (they should never fire), not as
recapture triggers. Memory then plateaus at the fixed bucket set by
construction, and steady distinct-tail B4 should return to the fixed-row
speed class, because distinct tails change gather *indices*, not gather
*cost*.

Also make `_decode_graph_T` / `_latent_graph_idx` bucket-private (the 10:59
preflight explicitly noted batch mode rebinds them, forcing B1 recapture on
return); the B1 bucket keeps the production single-sequence graph untouched
so the drain gate stays structural.

**Gate C (predeclared):**

- capture count per device over three waves == bucket count touched in wave
  1; zero recaptures in waves 2-3 (assert, don't infer from memory);
- allocated+reserved memory flat wave-2 → wave-3 within +16 MiB/device
  (wave 1 is allowed to grow to the plateau);
- three-wave admission/drain/cancel with `max_new >= 256` per request
  (methodology fix: the 28-48-token waves measured transition cost, not
  serving) — B4 occupancy window >= 30 tok/s aggregate, B1 drain >= 90% of
  25.33, all streams coherent/distinct, cancel-safe;
- same-fixture identical-row bit-parity vs the eager row-loop (ties into
  Gate B).

---

## 4. What this strategy deliberately does NOT do

- Does not reopen the batched-GEMM P1 path or weaken the bounded-drift
  contract (Exit 1 sidesteps it; Exit 2 satisfies its stated re-entry
  condition literally).
- Does not touch b12x paged FP8 indexer top-k (NO-GO 2026-07-15: slower and
  zero selection overlap), the per-layer Python EP dispatcher (NO-GO
  2026-07-14), TP/head-split attention, or placement sweeps.
- Does not modify the RAM-L2 B1 production profile; all work stays behind
  `GLM_CONCURRENT_DECODE_SEGMENT_GRAPH` / concurrency-profile flags.
- Does not re-litigate DSA selection math: the indexer keeps the banked
  per-row slabs + captured torch top-k; only slab *ownership semantics*
  change (row-indexed + transition rehydrate).

## 5. Execution order and stop rules

| phase | content | gate | stop rule |
|---|---|---|---|
| A | `_idx_static_pos` de-aliasing (+ alias audit) | Gate A | if the 11:37 fault repro still faults with the fix in, stop and re-diagnose before any batching work |
| B | reinstate fixed-B4 staging + row-indexed slabs + owner-agnostic keys; capture the *unmodified per-row* step per bucket | Gates B(Exit 1) + C | if capture-once replay misses 27 tok/s B4 steady, profile the graph replay itself before adding kernels |
| C | INT8 mgemv M=4 pinned-decomposition kernel; swap into the graph | kernel bit-equality unit gate, then Gate B again; expect B4 → ~112-125 ms (33-35 tok/s) | if M=4 cannot be made bit-equal to 4×M=1 (smem or schedule), keep Exit 1 and close Exit 2 with the measured reason |
| D | cold Gallama API promotion run (`probe_concurrent_api.py --concurrency 4`) + staggered-arrival gate | plan §5-6 of `PLAN_CONCURRENT_SERVING_B4_2026-07-15.md` unchanged | promotion bar stays 22.95 tok/s minimum; target >= 30 |

Phase A is justified even if every batching phase dies: it removes a live
memory-corruption class from the production indexer prefix graph.

## 6. Evidence references

- `GLM/PLAN_CONCURRENT_SERVING_B4_2026-07-15.md` (Phase-0 attribution, P1/P2
  results, promotion gates).
- `GLM/experiment_result.md` 2026-07-15 entries: 01:20 attribution; 02:12 /
  02:15 parity isolation; 08:54 vector-state 35.42 gate; owner-guard and
  transition-epoch sections; 10:59 fixed-slot preflight; 11:03-11:15
  fixed-slot aborts; 11:25-11:40 drift gate + pointer trace (Xid 31 at
  `0xb4_80000000` == prefix-graph output; clean with
  `GLM_IDX_DECODE_GRAPH=0`; cosine 0.993705 closure).
- Source anchors: `exllamav3/modules/mla.py:2308-2311, 3280-3376, 4612-4740`;
  `exllamav3/modules/quant/exl3.py:124-142`;
  `exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu:777-793, 1480-1600`.
