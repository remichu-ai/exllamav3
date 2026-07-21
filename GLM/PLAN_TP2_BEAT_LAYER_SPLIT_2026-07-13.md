# Plan: make TP2 verification beat layer split (v2, evidence-based pivot)

**Date:** 2026-07-13 +08 (v2, late session; supersedes the v1 phase list)
**Status:** executed through P1; P1 NO-GO, P2-P5 skipped by prerequisite gate
**Scope:** GLM-5.2 sparse target verification on the two RTX PRO 6000
Blackwell cards, then the full 3.0bpw MUL1 hybrid topology

## 1. Objective

Make TP2 materially faster than an equally optimized layer-split/single-card
reference for a fixed-width target-verifier forward. Do not attribute general
verifier optimizations to TP.

The primary medium-model gate remains S4. The v1 plan assumed the S4 gap could
be closed by making head-sharded attention scale (v1 Phase D) plus dispatch
work. The measurements below show head-sharded attention **cannot** scale for
this workload; the plan now pivots to an unsplit/replicated-attention TP design
plus rendezvous/orchestration cost-down.

## 2. Canonical medium26 reference (unchanged)

Model:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1-medium26
```

Common workload:

- fixed 32,768-token WikiText prompt and input hash
  `b0a695424a1b045cfdd70fc2421b703fd1bc1a01efb103e16020913b5658114c`;
- FP16 paged cache 33,536, chunk 2,048, 8 warm + 64 measured forwards;
- sparse gather, native full/shared indexer schedule, all outer graphs and
  prefill pipeline off;
- `EXL_BSM_F_THRESHOLD=5 GLM_MTP_VERIFY_MOE_BATCH=1` on both LS and TP;
- finite output, same-argmax/bounded-logit parity, and coherent greedy sanity.

Fair measured baselines:

| arm | prefill tok/s | S1 ms / tok/s | S4 ms | quality |
|---|---:|---:|---:|---|
| optimized LS | 1698.02 | **14.769 / 67.71** | **24.437** | finite; unique=22, max run 1 |
| optimized TP2 32/32 | **3005.64** | 17.887 / 55.91 | 31.397 | parity pass; unique=23, max run 1 |
| diagnostic TP2 64/0 (2026-07-13, correctness-broken, see §4.1) | 2952.61 | 18.248 | 31.180 | parity FAIL (dtype bug) |

## 3. Measured root cause (2026-07-13 evening session)

All artifacts under `/home/remichu/logs/glm-tp2-medium26/` and logs
`glm-tp2-med26-{regions,busy}-*.log`, `glm-tp2-med26-b12x-attn64-0*.log`.
Probes: `GLM/probe_tp2_mla_region_breakdown.py` (`--profile-kind
regions|busy`), `GLM/probe_mtp_b12x_native_mla_s4.py --heads`,
`GLM/run_tp2_busy_probes.sh`.

### 3.1 Head-sharding sparse MLA attention saves exactly nothing

The S4 b12x extend attention kernel (`b12x::sparse_mla_sm120_prefill_mg`,
T=4 rows, topk 2048, ctx 32k) was measured three independent ways:

| measurement | 64 heads | 32 heads |
|---|---:|---:|
| standalone microbench (`probe_mtp_b12x_native_mla_s4`) | 0.213 ms | 0.218 ms |
| in-situ kineto, LS arm (26 layers) | 5.516 ms = 0.212 ms/layer | — |
| in-situ kineto, TP rank (26 layers) | — | 5.508 ms = 0.212 ms/layer |

The kernel packs 16 heads per CTA: T=4 gives 8–16 CTAs against 188 SMs, a
fraction of one wave, so it is launch/latency-bound and **head-invariant** for
every S <= ~8. In addition:

- the DSA indexer (8 full layers on medium26) is **replicated on both ranks by
  design** ("both ranks must select identical sparse keys", `mla.py`
  tp_import) — sglang does the same (`SGLANG_DSA_TOPK_BROADCAST` only syncs
  rank-0's finished top-k; there is no sharded-indexer implementation to
  import anywhere);
- the MLA latent cache and the sparse gather are shared across heads, hence
  replicated per rank and head-invariant;
- only q_b/kv_b/o_proj GEMVs shard, and at S<=4 they are a small, partly
  latency-bound slice.

Instrumented per-rank module profile at S4 (retained fused-wire artifact):
attn_total LS 25.99 ms vs TP-per-rank 25.0 ms — **no attention scaling**,
while mlp scales 11.44 → 7.3 ms (1.56x). The MoE tensor split is the only
component where the second GPU currently buys latency.

### 3.2 The remaining TP deficit is rendezvous-exposed launch latency plus TP-only staging

- A single S4 window contains a storm of small ops (kineto: ~600 `aten::copy_`
  rows, ~580 `aten::to`, thousands of dispatcher rows per window; hundreds of
  device launches per layer across indexer staging, rope, latent packing,
  wire conversion).
- LS hides the per-launch host latency by running ahead: one process, no sync
  points inside the window. TP2 32/32 has ~52 all-reduces + routing broadcasts
  per window; each is a two-rank rendezvous that drains the enqueue pipeline
  and re-exposes launch latency for the ops that follow.
- Direct evidence of host-sensitivity asymmetry: identical region
  instrumentation inflates the LS S4 wall by +6.3 ms (24.4 → 30.8) but the TP
  S4 wall by **+19 ms** (31.4 → 50.7). A host-slack window absorbs
  instrumentation; the TP window amplifies it.
- TP-only staging is real device time: `lat_pack` 3.6 ms/window on the TP rank
  vs 1.4 ms on LS (kineto device totals); wire conversions add more.
- Collectives proper stay small: 1.21–1.35 ms/rank at S4 (retained result).
  v1 was right that transport is not the lever.

### 3.3 The 64/0 confirmation experiment (pure YAML, ran 2026-07-13)

`GLM/tp2_attn_64_0.yaml` + `GLM/glm5_2_placement_medium26_tp2_b12x_attn64_0.yaml`
put ALL 64 heads on one rank; the other rank takes the existing
`tp_reduce && num_heads == 0` path (contributes zeros to the attn all-reduce).
MoE stays tensor-split 50/50.

Result: S1 18.248 ms / S4 **31.180 ms** — statistically identical to the
32/32 split (17.887 / 31.397). Moving the entire attention computation onto
one card changes nothing, closing the case that head-splitting was never
contributing. The idle rank parks 29.1 ms/window inside the attn all-reduce.

**Known defect found:** the run FAILS parity (degenerate generation). The
backend byte counts prove a per-layer dtype contract violation: at S1 the
zero-head rank pushed 26x12,288 B (fp16 `torch.zeros_like(x)`) into the attn
all-reduce while the 64-head rank pushed 26x24,576 B (fp32 partials). The
zero-head path in `MLA.forward` must emit zeros in the same wire dtype/shape
the reducing rank uses (fp32 partial, and respect the fused-wire min-rows
gate). This is repair item **P0** below. (A fused-wire-off A/B is logged
alongside; the dtype mismatch exists independent of the fused wire.)

## 4. Strategy pivot

Stop all work on making head-sharded attention faster (v1 Phase D is dead:
the kernel is head-invariant and the indexer/gather/cache are replicated by
construction). The TP design that can win is:

1. **Do not split what does not shard.** Attention runs unsplit (64/0) or
   replicated on both ranks. Replication is strictly better once correct: it
   deletes all 26 attention all-reduces because each rank already holds the
   full attention output, using the same cross-rank determinism contract the
   replicated indexer has relied on all along.
2. **Spend the second GPU only where it scales:** routed-MoE and dense/shared
   MLP tensor split (proven 1.56x), and compute-bound prefill (TP prefill is
   already 1.77x LS).
3. **Cut rendezvous count and restore host run-ahead** so the small-op storm
   goes back to being latency-hidden, as it is on LS.
4. **Shrink the common, non-scaling attention term.** Every ms removed from
   the attention block (on BOTH arms) increases TP's relative advantage,
   because TP's edge lives entirely in the MoE term:
   `TP/LS = 1 - (M/2 - sync) / (A + M)` — smaller `A` amplifies the margin.

Cost model from the measurements (clean numbers, medium26 S4):

```text
LS   24.44 = A (~16.6 attention+norms+misc) + M (~7.8 MoE+MLP)
TP32 31.40 = A' (~16.6-17.5: kernel identical, sharded GEMVs -1..1.5,
                 staging/wire +2) + M/2 (~3.9) + C (~1.3 collectives)
             + D (~8-9 rendezvous drain + orchestration)
```

Projected after P0–P2 (replicated attention + drain work):
`TP ≈ 16.6 + 3.9 + ~0.7 (23 MoE reduces) + 1–2 (residual drain) = 22.2–23.2 ms`
→ meets the development gate. P3 then widens the ratio on both gates.

## 5. Success gates (unchanged numbers, sharpened attribution)

### Medium development gate

- S4 synchronized mean at or below **23.2 ms**, at least 5% below optimized LS;
- no S1 regression beyond the current **17.887 ms** while optimizing S4
  (replication should in fact pull S1 toward ~15 ms);
- all outputs finite, S4 argmax parity on every saved row, cosine >= `0.95`,
  top-32 overlap >= `0.50`, coherent 24-token generation;
- report prefill throughput/TTFT and S1 decode throughput for every run.

### Medium promotion gate

- preserve the S4 gate in a clean confirmation run;
- S1 within 5% of LS (`R1 >= 0.95`, about 15.55 ms);
- the win must be attributable to the TP-specific change (replicated-attention
  topology + rendezvous elimination), with any general optimization (P3)
  enabled on the LS control as well;
- prefill must not regress below the LS arm's 1698 tok/s (see the P1 dual-mode
  note: decode replication must not silently serialize prefill attention).

### Full-model gate (unchanged from v1)

- full 3.0bpw MUL1 hybrid loads at 32k with finite TP-to-LS state, coherent
  generation, measured S1/S4 window cost vs a same-context all-LS control;
- TP-aware wavefront prefill remains a separate TTFT phase;
- placement rebalance is expected: with replicated attention + halved MoE the
  two Pros should carry MORE layers than an LS placement would give them.

## 6. Work plan

### P0 — repair the zero-head / unsplit-attention wire contract (small, first)

Fix `MLA.forward`'s `tp_reduce && num_heads == 0` branch to contribute zeros
in the exact dtype/shape/wire format the reducing rank uses (fp32 partial;
honor `EXL_TP_B12X_F32_BF16_FUSED[_MIN_ROWS]`). Re-run the 64/0 bench with the
parity reference. Gate: parity pass; expected S4 ≈ 31 ms (no speed win yet —
this is the correctness anchor for every later phase and the cheapest place to
debug the unsplit topology).

Deliverable: a correct "attention on one rank" TP mode, plus the measured cost
of one rank idling (upper bound for what replication must beat).

### P1 — replicated attention, MoE-only sharding (the primary structural change)

Implement an attention-replicated TP mode for the MLA layers:

- every rank loads the FULL q_a/q_b/kv_a/kv_b/o_proj weights and the full
  latent cache, and runs the identical attention forward (indexer already
  replicated — same determinism contract, now extended to the whole module);
- `tp_reduce` is dropped for MLA: **no attention all-reduce at all** (26 of 52
  rendezvous points deleted; the attn share of wire staging and fused-wire
  conversion disappears with it);
- MoE/dense/shared MLP keep the existing tensor split and their 23–26
  all-reduces;
- keep per-rank full attention outputs bit-identical: same kernels, same
  launch shapes, no rank-dependent reductions. Add a cheap cross-rank
  divergence assert (debug env) that compares a hash of the attn output every
  N windows.
- **prefill dual-mode note:** prefill attention IS compute-bound and currently
  scales (TP prefill 3005 vs LS 1698 tok/s). Since every rank holds full
  attention weights under replication, prefill can keep head-parallelism as a
  VIEW into the full weights (each rank computes its head slice + all-reduce,
  exactly today's path), while decode/verify-shaped forwards (seqlen <= 8)
  take the replicated no-reduce path. Weight memory cost is only the second
  copy of the attention shards (small vs the MoE); cache memory doubles only
  on the rank that previously had none.

Gate: parity vs the LS reference; S4 <= ~27 ms without any P2 work;
S1 <= 16 ms; rendezvous count per window measured at 26–29; prefill within
noise of the retained 3005 tok/s.

### P2 — restore host run-ahead across the remaining rendezvous

With only the MoE reduces left, attack `D` (drain/orchestration):

1. persistent fixed-shape S4 window dispatch (v1 Phase C survives): one parent
   command per window, preallocated routing/position/indexer/output staging,
   no per-window `torch.zeros([s, 2048])`-style allocations in the layer loop;
2. make the remaining collectives non-host-blocking so both ranks' hosts keep
   enqueueing the next layer while the reduce kernel spins on-stream;
3. only if the busy probe still shows >1.5 ms of exposed idle: batch the
   26-layer launch sequence (command batching, not CUDA graphs — the sparse
   window is ~93% device-busy only on LS; TP idle is exactly what we are
   removing, and graphs remain banned for verifier windows per the 2026-07-13
   finding).

Measurement tool: `GLM/probe_tp2_mla_region_breakdown.py --profile-kind busy`
(wall minus kernel-level busy = exposed idle; compare LS vs TP each
iteration). Gate: S4 <= **23.2 ms** (development gate), exposed idle <= ~1.5
ms/window.

### P3 — shrink the common attention term (ratio-positive, both arms)

Now general verifier cost-down work pays double: it also widens the TP/LS
ratio (§4). Ranked by measured size in the S4 window (instrumented LS):

1. indexer/selection staging around the b12x extend call (`tv_idx` 3.1 ms +
   fixed-width idx buffer building): preallocate, fuse clamps, reuse
   selections across the window where the shared-topk contract already allows;
2. `tv_lat_proj`/`lat_pack`/`pf_vdec` staging (5–6 ms combined instrumented):
   kill permute/contiguous/dtype round-trips (the S-row fused indexer scorer
   plan in `GLM/PLAN_MTP_WINNING_2026-07-13.md` overlaps here);
3. do NOT touch the attention kernel itself first — it is 0.21 ms/layer and
   already latency-floor.

Rule: every P3 change lands on BOTH arms and the LS reference is re-baselined
before claiming a TP ratio.

### P4 — S8 crossover (v1 Phase A, now with a stronger prior)

With unsplit/replicated attention the attention term is nearly FLAT in S (the
kernel is latency-bound through S=8: 16 CTAs at S4 → 32 at S8, still under one
wave), while the MoE term grows with rows on both arms — but at HALF slope on
TP. TP's advantage therefore grows with S. Extend the harness to S8 (same
minimal parser/position work as v1 Phase A), create the immutable LS S8
reference, and re-derive the best (S, acceptance) operating point together
with the draft overlay. Run this after P1 so the S8 numbers are taken on the
surviving topology.

### P5 — full-model port and placement rebalance

Only after the medium S4 development gate:

1. port replicated attention + P2 dispatch to the full `[0,48)` Pro TP
   segment; run the 32k target-only gate vs a matched all-LS control;
2. rebalance placement: the Pros' per-layer cost drops by the halved MoE, so
   they should absorb more layers from the 5090/3090 tail than the current
   split gives them — re-run the placement sweep rather than reusing
   `pro27_24` ratios;
3. TP-aware wavefront prefill stays a separate TTFT phase (the scheduler still
   rejects TP segments);
4. full-model reference to beat (pipeline off): S1 57.023 ms / S4 100.890 ms;
   96 reduces cost only 1.85–3.71 ms/rank, so the same replication arithmetic
   applies at 48 layers (48 of 96 reduces deleted).

## 7. Considered and rejected

- **Head-shard scaling work (v1 Phase D):** dead — kernel head-invariant,
  indexer/cache/gather replicated (§3.1).
- **More collective tuning (v1 Phase E):** dead — 1.2–1.35 ms total at S4.
- **Sequence/KV-split attention (context-parallel):** the only sharding that
  touches head-invariant work (indexer score over 32k, gather), but every
  split component is latency-bound at S<=8, so halving its *work* does not
  halve its *time*; it adds an LSE merge + a top-k merge collective and a
  large implementation. Revisit only if a future workload is context-bound
  (ctx >= 128k dense-score regime).
- **Row-split (split S=4 rows across ranks):** host-side per-layer work is
  per-call, not per-row; kernels are latency-bound; saves nothing structural.
- **Verifier CUDA graphs:** remain banned (2026-07-13 nsys finding); TP's
  problem is idle between launches, which P2 removes without capture.

## 8. Experiment discipline (unchanged)

- tmux + dedicated log + JSON artifact for every model benchmark;
- update `GLM/experiment_result.md` after every experiment/correctness check;
- one fast-iterate candidate per code change; exact placement YAMLs and fixed
  input hashes; report prefill/TTFT, S1, S4, and generation quality together;
- commit accepted changes; revert candidates that miss their gate.

## 9. Execution outcome (2026-07-13 23:34 +08)

P0 passed and is retained. The corrected 64/0 anchor matched all saved S1/S4
argmax rows, remained coherent (`unique=23`, max run 1), and measured 2511.11
prefill tok/s, 56.46 S1 tok/s, and 32.380 ms S4. Commit: `78f3b73`.

P1 was implemented with full q_b/kv_b/o projections and full latent WK/WV on
both ranks for S<=8, exact 32/32 sharded projections/views for long prefill,
and no short-forward attention all-reduce. It behaved exactly as designed:
prefill held at 2985.46 tok/s, reductions fell 52 -> 26, every S1/S4 parity row
passed, and generation remained coherent (`unique=21`, max run 2). It was still
a decisive **NO-GO** on latency: S1 regressed 17.887 -> 19.357 ms and S4
31.397 -> 33.148 ms, missing the P1 gates of <=16/~27 ms.

The falsified assumption is now explicit: the b12x attention kernel is
head-invariant, but the whole MLA block is not. Full q_b, QxWK, VxWV, and o_proj
work scales with heads and costs more than deleting the attention rendezvous
saves; the remaining MoE rendezvous in every layer still drains host run-ahead.
The failed P1 runtime was removed. P2, P4, and P5 all require the surviving P1
topology and were therefore skipped; P3 cannot create a TP-specific win and is
not funded independently. Reopen only for a design that removes rendezvous
without duplicating head-dependent MLA work, or a materially cheaper full-MLA
short-row kernel.
