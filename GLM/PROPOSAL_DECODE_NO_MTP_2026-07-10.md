# GLM-5.2 3.0bpw — Decode ≥30 tok/s WITHOUT MTP: the top big idea

**Date:** 2026-07-10
**Author:** analysis session (no code changes made here; validation delegated to subagent)
**Goal:** decode ≥30 tok/s at 16k on the production 8-GPU balanced placement
(`GLM/glm5_2_placement_8gpu_3bpw_balanced.yaml`), correctness preserved, MTP excluded.
**Current state:** 23.23 tok/s (pre RMSNorm fusion) → ~24.45 tok/s measured post-fusion
(contended; commit `c6dc5ac`), i.e. ~40–43 ms/tok wall.

> **Current handover (2026-07-10):** The proposal's original segment-graph idea is complete
> and production-promoted. Contiguous latent caching is validated opt-in; shared per-segment
> scalar staging is production-default. **N1 whole-token multi-GPU megagraph was not
> prototyped and is now killed** by its required post-shared-state profile on 2026-07-10: only
> `0.242 ms/token` of graph-to-graph boundary air remained, below the `<1.0 ms/token` kill
> threshold. See `GLM/HANDOVER_DECODE_NO_MTP_N1_2026-07-10.md`; do not implement the C++
> coordinator or raw multi-device CUDA graph without materially new evidence.

---

## The big idea (single highest-leverage item)

**The production decode CUDA segment graph (`GLM_DECODE_SEGMENT_GRAPH=1`) silently never
engages on the segmented 8-GPU topology. Decode has been running fully eager on every
8-GPU benchmark. Fix the dispatch guard so the per-device segment graphs actually
capture/replay, and the measured ~10.5 ms/tok CPU launch tax + most of the 15.5 ms/tok
zero-GPU air disappears.**

### The bug

`exllamav3/model/model_ls.py:399` gates the decode segment graph on:

```python
id(fwd_modules) == id(self.fwd_modules)   # only the default module list
```

but the segmented model's decode path (`exllamav3/model/model_segmented.py:536`) calls:

```python
x = self.forward_ls(x, params, fwd_modules=seg.fwd_modules)
```

where `seg.fwd_modules` is a per-segment **subset list** built at
`model_segmented.py:253`. The `id()` check is False for every segment, every token →
`_forward_ls_graphed` is never entered → the eager loop runs.

**This is the exact same dispatch bug already found and fixed for the MTP TV graph**
(experiment_result.md 2026-07-09: "`forward_ls` only selected `_forward_ls_tv_graphed`
when `id(fwd_modules) == id(self.fwd_modules)`, but segmented F7 tensor-p passes
per-segment `fwd_modules`, so graphing was requested but skipped for every segment").
The fix was applied to the TV dispatch only; the normal decode-graph dispatch at line
394–401 still has the stale guard.

### Evidence chain

1. **Flag no-ops on 8 GPUs:** A/B on the segmented 8-GPU config
   (`glm_3bpw_tp2pp_8gpu_48_b12x_oneshot_16k_20260708.log` vs `..._noseggraph_...`):
   17.71 vs 18.03 tok/s — no effect, within noise (the flag was on but did nothing).
2. **nsys proves decode is eager:** v4 balanced placement trace
   (`nsys_3bpw_8gpu_balanced_16k_20260709.sqlite`, run **with**
   `GLM_DECODE_SEGMENT_GRAPH=1`): **99,312 `cudaLaunchKernel` in 23 tokens ≈ 4.3k
   launches/token ≈ 10.5 ms/tok CPU launch time; GPU busy only 64% of wall (avg 0.64
   GPUs active) → ~15.5 ms/tok with zero GPU activity.** A working graph path produces
   ~159 launches/token (see next point).
3. **Measured effect when the graph DOES engage** (5-GPU exact placement, non-segmented,
   2.25bpw dense, F1 work 2026-07-04): launches 1,770 → **159**/tok, stream-sync CPU
   3.0 ms → ~0, decode **25.25 → 28.77 tok/s (+14%)**, residual non-GPU air only
   **~2.4 ms/tok**, and the graphed path became GPU-kernel-bound (93% busy). Coherent
   output, DG+SG matched bucket-only reference token-for-token in the mini matrix.
4. **The 8-GPU config has MORE to gain than the 5-GPU config did:** more segments = more
   Python dispatch + more launches (4.3k vs 1.77k/tok) and the air fraction is 36% vs
   ~6% — the eager tax scales with segment count and layer count (78 layers, 8 hops).
5. **Sparse-stack capture precedent:** the MTP draft head (same MLA+MoE block structure)
   engages this very segment-graph path under the full production sparse env and
   replays correctly at 16k (its only failure is a separate ≥33k gather OOB). So
   capturing the sparse b12x decode block at 16k is known-possible.

### Projected gain

- Wall today ≈ 43 ms/tok = ~27.5 ms GPU busy (sum, serial pipeline) + ~15.5 ms air.
- Graphed floor: busy + residual air. Residual air on 5 segments was 2.4 ms; scale to 8
  segments + 7 pinned handoffs → ~3.5–5 ms.
- **Projected: 31–32.5 ms/tok ≈ 30.8–32.3 tok/s** (pre-RMSNorm-fusion busy). The
  fusion (+9.4% eager) lowers busy further, but its win partially overlaps the graph's
  (fewer eager launches), so do not simply stack percentages. Realistic landing zone:
  **30–34 tok/s** — exactly the target, without MTP.

No other single lever is in this class: elementwise fusion (A4) is ~5 ms/tok bounded;
SM86 GEMV tuning touches only the 17 3090-hosted layers (~3–4 ms best case); contig
latent cache was +10.8% on dense but is subsumed/complicated by graphing. All of these
*stack later*; none reaches +30% alone.

---

## Validation plan (subagent scope)

**Change (minimal, mirrors the TV fix):** relax the guard at `model_ls.py:394-401` to
accept per-segment module lists, behind a new opt-in env flag
`GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1` so production behavior is unchanged until gated.
Notes for safety:

- The graph cache is keyed `_ls_graph_{dev.index}` × length-bucket
  (`model_ls.py:925`); each device appears in exactly one LS segment of the balanced
  placement, so per-segment lists cannot collide in the cache. Do NOT enable for
  module lists that are not the segment default (e.g. ad-hoc subsets); keying by the
  segment identity (`id(seg.fwd_modules)` stability) is acceptable since segments are
  built once at load.
- `params.get("disable_decode_segment_graph")` (used by the MTP draft-head fix) must
  keep working.
- Keep the `x.shape[1] == 1` and profile-mode guards as-is.

**A/B gate (back-to-back, same process env, idle GPUs):**

```
GLM/bench_step3_decode_vs_ctx.py -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 --sparse_only \
  --placement_yaml GLM/glm5_2_placement_8gpu_3bpw_balanced.yaml --reserve 8,8,2,1,1,1,1,1
```
with the production sparse env (copy from experiment_result.md 2026-07-09 v4 entry:
`EXL3_INT8_GEMV=1 EXL3_GEMV_BSZ1=1 GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 GLM_MLA_MODE=latent
GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 GLM_DSA_SPARSE=1 GLM_B12X_DECODE_GRAPH=1
GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1
GLM_DECODE_SEGMENT_GRAPH=1 GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 GLM_IDX_RECONSTRUCT=wq_b
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1`;
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5`,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

- Leg A: `GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=0` (current behavior, eager decode).
- Leg B: `GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1`.

**Pass criteria:**
1. Decode tok/s improves ≥ +15% (target ≥ 28; hope ≥ 30).
2. Generation coherent and non-degenerate (`unique` high, `max_run=1`), ideally
   token-identical to leg A (graph replay of identical kernels should be
   FP-order-stable per the F1 matrix precedent; small divergence acceptable if text
   coherent).
3. Prefill within noise of leg A (change must not touch prefill paths).
4. No CUDA errors across the full run (watch the known vectorized-gather OOB class).

**Instrumentation sanity (cheap, before the full A/B):** add a one-line capture/replay
counter print (or reuse existing debug counter pattern) and run a 4k smoke
(`--lengths 4096`, small n_meas) to confirm graphs actually capture once per
device×bucket and replay every token. If capture fails inside the sparse b12x/indexer
ops, record WHERE (module + op) — that becomes the follow-up work item; the idea is
falsified only if the sparse block is fundamentally uncapturable (unlikely given the
draft-head precedent).

**Known risks / out of scope:**
- ≥33k contexts: the decode segment graph has a known vectorized-gather OOB when the
  DSA gather path is active (seen on the MTP draft at 40k). Out of scope for this
  16k gate; do not enable ≥ `GLM_DSA_GATHER_MIN_CTX` until separately fixed (static
  idx/block-table buffers, same class as the TV-sparse work).
- First-token latency: capture cost (~8 captures + warmups) hits the first decode
  token(s); `n_warm=4` absorbs it in the bench; note it for serving.
- BC MLP internal graphs are auto-disabled during capture (existing default,
  measured-neutral: BC only saves launches, which the outer graph eliminates anyway).

**Kill criterion:** if graphs capture+replay correctly at 16k and the decode gain is
still <10%, the air must be cross-device handoff latency, not launch tax — then fall
back to the stacking list below.

---

## Stacking list (after the graph fix lands, in order)

1. **Contig latent cache under sparse** (`GLM_LATENT_CONTIG_CACHE`): +10.8% measured on
   dense decode; re-A/B under graphs (also removes the paged-read indirection the graph
   has to bake in).
2. **SM86 GEMV tuning:** `exl3_gemv_kernel` 51 µs/call on 3090 vs 16 µs on Pro; 17/78
   layers live on 3090s. Post-graph, decode is kernel-bound, so this becomes the next
   biggest bucket.
3. **A4 rope+norm fusion:** ~5 ms/tok of elementwise across 78 layers, partially
   already inside graphs (launch cost gone) — re-profile before investing.
4. **Placement re-balance for decode:** post-graph, per-segment cost = kernel time
   only; re-check whether shifting a layer off the 3090s helps decode without hurting
   prefill.

---

## VALIDATION RESULT (2026-07-10, subagent A/B — see experiment_result.md 01:25 +08 entry)

**Hypothesis half-confirmed. Speed mechanism proven; correctness gap scoped.**

- Dispatch fix implemented behind `GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1` (working tree,
  uncommitted) + `GLM_DECODE_SEGMENT_GRAPH_DEBUG=1` counters. Graphs now engage:
  exactly 1 capture × 8 devices, replays=48/48 tokens, no CUDA errors.
- 16k A/B (`GLM/logs/glm_3bpw_seggraph_fix_16k_ab_20260710.log`):
  eager **22.93** → graphed **26.70 tok/s (+16.4%)**; prefill delta noise (change is
  seqlen==1-gated).
- **BUT generation degenerates** (4k: phrase doubling; 16k: collapse to `!!!!` by
  ~50 tokens). Root cause found: capture succeeds but replay is semantically stale —
  the graph-safe per-token protocol (device scalars for T/cs + `index_copy_` writes)
  exists only for the DENSE path (`GLM_MLA_DECODE_GRAPH`); on the sparse stack
  `_decode_graph_set_per_token` armed zero modules (`bucket_W=0`) and the captured
  block bakes host-int cache-write positions: `mla.py:1351` b12x packed-cache write
  (`self._b12x_cache[cs : cs+seqlen, 0, :] = packed`), the legacy write at
  `mla.py:1679`, the indexer kcache row write, and the b12x/idx internal-graph
  pre-replay scalar copies. Every replay rewrites the capture-time row.
- **Follow-up (the actual work item to land the win):** extend the device-scalar /
  `index_copy_` protocol to those sparse-path writes. The +16.4% was launch-tax
  removal alone with the arming machinery inert; once armed correctly, correctness
  should land and there is plausible headroom beyond 26.7 (remaining air: 8 handoffs
  + any indexer ops still outside the graphs) toward the 30+ projection.
- Flag stays default-off. ≥33k gather OOB remains out of scope.

## SPARSE PROTOCOL IMPLEMENTATION RESULT (2026-07-10 07:52 +08)

**Mini-model correctness gate passed; full 8-GPU promotion gate is pending free GPUs.**

- Extended the outer segment graph's fixed-address `cs/T` staging to all MLA modules, not
  only `GLM_MLA_DECODE_GRAPH` dense-contiguous modules. The production paged latent cache,
  b12x packed cache, legacy absorbed cache, and indexer K-cache now use device-indexed writes
  during capture/replay. Sparse indexer and b12x lengths are staged before replay.
- Dense paged decode now reads a fixed length bucket and masks stale rows with device `T`.
  Indexer score/top-k likewise uses a fixed bucket. Existing b12x/indexer inner graphs emit
  raw kernels when the outer graph is capturing, avoiding illegal nested graph replay.
- Added cache-pointer invalidation so a graph cannot retain a fresh sequence's old indexer
  K-cache address. Added four focused unit tests; combined relevant suite passes `25/25`.
- RTX 4090 mini4 production-like A/B at 4k, `n_warm=4`, `n_meas=64`: eager
  **5607.6 prefill / 330.91 decode tok/s** versus graph **5602.9 / 385.28**
  (**+16.4% decode**). Both emitted the same 67 tokens (`unique=24`, `max_run=1`), so the
  prior progressive collapse after ~50 tokens is absent. An actual one-segment
  `Model_Segmented` subset smoke also captured/replayed coherently.
- Forced-gather diagnostic with the graph-safe custom top-k was also token-identical:
  eager **5551.1 / 326.51** versus graph **5602.0 / 356.91 tok/s** (**+9.3% decode**).
  This is diagnostic only; ≥33k remains a separate gate and is not promoted.
- Full 8-GPU 3.0bpw 16k A/B was not run because GPUs 0, 6, and 7 are occupied by an active
  quantization process. Keep `GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=0` by default until the
  proposal's exact balanced-placement full-model gate passes.

### Full-model follow-up after quantization moved to the RTX 5090

- Added an exact seven-segment 2.25bpw placement over physical GPUs
  `0,6,2,1,3,4,5`, excluding the occupied RTX 5090. At 16k, eager measured
  **1220.8 prefill / 23.49 decode tok/s** and graphed measured
  **1226.1 / 26.90** (**+14.5% decode**). Both produced the same coherent 51 tokens
  (`unique=41`, `max_run=1`); all seven devices captured and replayed without errors.
- Enabled the explicit single-sequence contiguous latent cache alongside b12x sparse
  prefill. Graph+contig measured **1213.7 prefill / 28.33 decode tok/s**, another
  **+5.3%** over graph-only and **+20.6%** over eager, with identical coherent output.
  The mirror costs about **1.39 GiB** over 78 layers at the 16,640-token cache size.
- This validates the sparse graph protocol and first stacking lever on the full model.
  It does not promote the production 3.0bpw topology: `28.33` is on a slower no-5090
  placement, and the exact balanced 3.0bpw gate still remains to be run when available.

### 32k full sparse-gather promotion gate

- Full 2.25bpw, exact no-5090 seven-segment placement, `L=32768`, custom top-k on both
  legs, indexer amortization off: eager **1411.6 prefill / 18.32 decode tok/s** versus
  graphed **1401.8 / 20.38** (**+11.2% decode**).
- Both generations were coherent and non-degenerate (`max_run=1`); the graph leg had
  `unique=39`. All seven devices captured/replayed without gather OOB or CUDA errors.
- This closes the missing actual sparse-decode gate. Promote segmented decode graph dispatch
  under the existing master graph flag, with custom top-k forced inside outer capture and
  host-controlled indexer amortization bypassed. Keep the segmented flag's explicit `=0`
  rollback and keep contiguous latent caching opt-in for single-sequence deployments.

## Additional ideas (NOT validated — ranked by expected leverage after the graph fix)

These are hypotheses only. Each should get the standard treatment (evidence → cheap
A/B → kill criterion) before any investment. Numbers below assume the graph fix has
landed and decode is ~26.7 tok/s (37.5 ms/tok) kernel-bound-ish.

### N1. Whole-token multi-GPU megagraph (the endgame of the graph line)

- **Hypothesis:** after per-segment graphs, the residual air is 7 boundary handoffs +
  8 Python-dispatched replays per token (~3–5 ms/tok). CUDA graphs *can* span devices
  (nodes on multiple GPUs with event-edge dependencies; the pinned-bounce copies can be
  memcpy nodes). One `graph.replay()` per token would collapse all remaining host work
  to a single launch.
- **Expected:** +2–4 ms/tok (~+7–12%). **Effort:** high (manual graph assembly or
  cross-device stream capture; torch's capture API is per-device, so likely raw CUDA
  graph node APIs). **Kill if:** per-hop handoff latency measures <0.3 ms total — then
  there is nothing left to erase.

**Status 2026-07-10: NOT STARTED.** Shared segment scalar staging (`c4f345c`, promoted by
`fcea797`) is only a precursor: execution still performs seven host-dispatched segment graph
replays and six handoffs per token. The pre-shared-state trace showed about `2.7 ms/token`
total air; shared staging removed only `0.47 ms/token`. Re-profile the production default and
apply the go/no-go gate in `GLM/HANDOVER_DECODE_NO_MTP_N1_2026-07-10.md` before implementation.

### N2. Post-graph placement re-balance for DECODE (the "flat per-layer" fact expires)

- **Hypothesis:** the settled "decode is flat 0.43–0.50 ms/layer across all card
  types" was measured on the *eager launch-bound* path. Once graphs make decode
  kernel-bound, 3090 layers become genuinely slower than Pro layers (GEMV 51 µs vs
  16 µs/call). Shifting 2–4 MoE layers from 3090s to the Pros (VRAM headroom exists:
  reserve is 8 GB on each Pro) may now buy real decode ms without hurting prefill
  (Pros are not the prefill-bounding stage).
- **First step:** re-run the per-device region profile WITH graphs on; if 3090
  ms/layer > Pro ms/layer by ≥30%, redo the §3b stage-balance with decode weights.
- **Effort:** YAML only. **Kill if:** post-graph per-layer times are still flat.

### N3. GLM_IDX_AMORTIZE=4 on plain decode (config-sanctioned, zero code)

- **Hypothesis:** the model config itself sanctions reusing the DSA top-k for 4
  consecutive tokens (`index_topk_freq=4`, only 21/78 layers are full indexer layers).
  The indexer score+topk runs per token today. Amortizing removes ~1–2.5 ms/tok at 16k
  (grows with context; 2.4 ms/tok idx.score alone at 64k).
- **First step:** A/B `GLM_IDX_AMORTIZE=4` at 16k and 32k, gate on coherent gen +
  KLD-ish spot check (the MTP plan already trusts this machinery).
- **Effort:** zero code (flag exists). **Kill if:** quality drifts or gain <0.5 ms/tok.
  Note: also interacts well with N1/graph work (fewer dynamic-shape ops per token).

### N4. Move the epilog (final norm + lm_head) off the 3090

- **Evidence-ish:** lm_head on a 3090 measured 1.75 ms/tok (160 µs/call GEMV bucket,
  F1 nsys); the epilog currently rides on cuda:7 (3090_d). The Pros have both VRAM
  slack and 3× faster GEMV. Costs one extra hidden-state hop (~10 KB, tens of µs) but
  saves ~1–1.2 ms/tok.
- **Effort:** YAML/placement only. **Kill if:** the extra boundary hop + lost cache
  locality eats the saving (measure, don't assume).

### N5. Fold the RMSNorm-fusion trick across the rest of lat_proj (rope + q/kv norms)

- **Evidence:** `lat.rope` 3.27 + `lat.q_a_norm` 0.78 + `lat.kv_norm` 1.01 ≈ 5 ms/tok
  of elementwise across 78 layers (eager profile). The upstream fused residual-in
  RMSNorm just bought +9.4% eager — same class of win. Under graphs the *launch* cost
  vanishes but the kernel time (~2–3 ms/tok) remains fusable into the GEMV epilogues.
- **Effort:** medium (custom kernel, must run on SM86/89/120). **Kill if:** post-graph
  re-profile shows <1.5 ms/tok remaining in these ops.

**2026-07-10 result: KILLED as the next big lever.** A no-5090 seven-GPU Nsight profile of
the promoted segment-graph + contiguous-cache path bounded the attributable MLA norms, RoPE,
concat, and cache-write work at roughly `0.8-1.0 ms/token`, below the stated `1.5 ms` kill
criterion. The same trace exposed ~242 eager per-token scalar-staging launches. Coalescing those
to one state-update kernel per segment was coherent but only improved `28.27 -> 28.65 tok/s`
(`+1.3%`, ~`0.47 ms/token`). Shared staging was briefly promoted, then rolled back after the
production stack reproduced flaky silent `!!!!` corruption. It is now diagnostic opt-in via
`GLM_DECODE_SEGMENT_STATE_SHARED=1`. See the 08:38/08:48 and 10:41 entries in
`GLM/experiment_result.md`.

### N6. SM86 GEMV tuning (existing A5, now sharper)

- 3090s host 17/78 layers; `exl3_gemv_kernel` 51 µs vs 16 µs on Pro. Post-graph this
  is pure kernel time on the critical path. BitBLAS/marlin layouts are the reference.
  Best case ~3–4 ms/tok. **Effort:** high (kernel work). Do N2 first — if layers move
  off the 3090s, this shrinks.

### N7. Contiguous latent cache under sparse (existing A5 item, re-scoped)

- +10.8% measured on *dense* decode; unvalidated under the sparse b12x stack. Under
  graphs it also simplifies the graph-safety work (fixed base address, plain row
  `index_copy_`, no paged block-table indirection inside the capture). Consider doing
  it AS PART OF the sparse graph-safety protocol rather than after it.

### N8. GPU-side sampling + on-device token feedback (host-trim for plain decode)

- **Hypothesis:** each token pays a logits D2H, CPU sampling, and token H2D before the
  next forward can start. MTP profiling measured generator host overhead ~17 ms/window;
  the plain-decode share is unknown but nonzero (part of the 15.5 ms air was between
  epilog and next prolog). Greedy/temperature sampling can run on cuda:7 and feed the
  embedding directly; the host copy becomes fire-and-forget for output only.
- **First step:** measure the epilog→next-token gap in the existing nsys trace before
  writing anything. **Kill if:** gap <1 ms/tok.

### N9. n-gram / prompt-lookup speculative decoding (NO MTP head)

- **Hypothesis:** speculative decode without the MTP head: draft tokens from n-gram
  matches against the prompt/history (zero model cost), verify with the batch-verify
  forward. Uses the same TV machinery but no draft model, no layer-78 VRAM, no MTP
  TTFT regression.
- **Caveat that probably kills it on this rig:** verify S=2/3 forward is seqlen-flat
  ~76 ms eager — the whole reason the MTP line needed the TV graph. Only viable AFTER
  a correct TV/verify graph exists, and only on repetitive/extractive workloads.
  Park unless both preconditions land.

### N10. Quantized (q8/fp8) latent cache read for decode bandwidth

- At 16k the per-layer latent read is 16k×576 bytes-ish per token; fp8-with-inline-
  scale (SGLang ships exactly this for the 576-dim MLA latent; b12x already
  understands the layout) halves read bandwidth. Mostly a ≥64k-context play; at 16k
  expect <1 ms/tok. Sequence it with the 512k-context work (C2b), not the 30-tok/s
  push.

**Current sequencing:** N1 is killed by the production-default re-profile (`0.242 ms/token`
boundary air; `0.151 ms` inter-token GPU idle). N2/N4 placement work waits for the RTX 5090 to
become free. N5 is killed by profile; N3 does not currently stack with outer graphs. If
placement cannot remove the SM86 tail, N6 kernel work is the remaining non-MTP class.

## 2026-07-10 kernel-level busy-time decomposition (post-N1-kill profiling session)

N1 killed the "remove air" line: the wall is now device busy time. This session decomposed
the production shared-state trace (`nsys_n1_sharedstate_no5090_contig_16k_20260710.sqlite`)
kernel-by-kernel to find busy-time reductions. Production wall is `34.90 ms/token`
(28.65 tok/s); median summed device busy is `34.1-34.5 ms`. Target 30 tok/s = `33.33 ms`,
so **`>=1.6 ms/token` of kernel time (or the remaining ~0.8 ms of air) must go**.

Per-device busy on the median token (union of kernel intervals):

| dev | card | layers | busy ms | ms/layer |
|---|---|---:|---:|---:|
| 0 | Pro 6000 | 27 | 8.92 | 0.330 |
| 1 | Pro 6000 | 32 | 10.41 | 0.325 |
| 2 | 4090 | 6 | 3.10 | 0.517 |
| 3 | 3090 | 4 | 3.38 | 0.846 |
| 4 | 3090 | 3 | 2.49 | 0.829 |
| 5 | 3090 | 3 | 2.36 | 0.787 |
| 6 | 3090 +epilog | 3 | 3.46 | 1.154 (0.79 excl. 1.08 ms lm_head) |

Kernel census (ms/token, all devices, 11-token average): MoE expert GEMV path
(`exl3_gemv_mgemm*` + reduce) **9.74**; dense projections `exl3_gemv_kernel` **8.12**
(includes the 1.08 ms eager lm_head); cutlass `Kernel2` batched GEMMs **5.01**;
elementwise/copy/cat **~4.5**; `exl3_mgemm_kernel` **1.90**; nvjet tf32 (Pros) **0.68**;
`dot_kernel` (Pros) **0.66**; attention softmax **0.48**; router+topk **~0.4**;
norms **0.70**; rope **0.23**; memcpy **0.39**. Sum ≈ 34.2 ms.

### G1 — 16k sparse decode never uses the selection: it runs dense-masked attention (TOP IDEA, A/B in flight)

The single sparse-mode-specific discovery: at 16k, decode attention on **every** device is
the torch dense MASK path over all `L=16384` cached keys — softmax appears exactly once
per layer on all 7 devices, and the b12x FP8 kernel is bypassed
(`dense_decode_below_min` at `mla.py:3471` because `GLM_DSA_GATHER_MIN_CTX=32768 > L`).
The DSA indexer selects 2048 keys per token, then the score matmul reads the **entire
18.9 MB latent cache per layer per token anyway** and masks non-selected keys to `-inf`:

- Pros: score GEMM (nvjet tf32, 11.6 µs/layer) runs at ~1.6 TB/s — line rate, but still
  reads 8x more keys than selected. Attention-class cost ≈ 38 µs/layer
  (nvjet + s1688 PV + softmax + dot) ≈ **2.2 ms/token over 59 layers**.
- 3090s/4090 (19 layers): same ops via cutlass sm80 tf32 at **146 µs/layer** (88.9 + 56.7 µs
  GEMMs) plus fp32 upcasts ≈ **2.3 ms/token**. 7x the Pro cost where hardware justifies ~2x.

The `~32k crossover` comment at `mla.py:3465` predates segment graphs (host-sync-bound era)
and was only re-checked on a 4k mini-model A/B, where mask won (4k mask reads just 4.7 MB —
gather overhead dominated). At 16k mask reads 4x more; the crossover is almost certainly
below 16k now. Gather at 2048 keys should cost <1 ms/token total, saving **~2.5-3.5 ms**.

**Validation:** `GLM/run_gather16k_ab.sh`. Attempt 1 (tmux `glm-gather16k-ab`, log
`GLM/logs/glm_2p25_7gpu_gather16k_ab_20260710.log`) established two things:

1. The mask leg reproduced coherent production output but only `25.71` decode — the
   wrapper was missing the unprinted `EXL3_GEMV_BSZ1=1` from the reference runs' shell
   env (the bench logs only echo `GLM_*` vars). Corrected in attempt 2.
2. **The gather + contig + segment-graph combination is broken as predicted**: leg B died
   in `vectorized_gather_kernel index out of bounds` surfaced at the next capture sync.
   Mechanism confirmed in code: `latent_contig` is the host-length-sliced view
   `_latent_contig_cache[:L]` (`mla.py:1977`); the mask path re-derives the fixed `[:W]`
   bucket via `_decode_graph_latent`, but the gather branch (`mla.py:3641`) does
   `latent[sel]` on the sliced view, so the baked `ind_dim_size` is the capture-time `L`
   and any replay token whose top-k includes a newer position asserts. **Fix candidate
   (1-3 lines):** in the segment-graph+contig gather branch, gather from
   `self._latent_contig_cache[:W]` exactly like `_decode_graph_latent` does. This is the
   same bug class as the known ≥33k gather OOB.

Attempt 2 (tmux `glm-gather16k-ab2`, log
`GLM/logs/glm_2p25_7gpu_gather16k_ab2_20260710.log`) ran three legs with
`EXL3_GEMV_BSZ1=1`. Results (decode tok/s, 47 timed tokens):

| leg | attn path | latent cache | decode | generation |
|---|---|---|---:|---|
| A1 (attempt 1) | mask | contig | 25.71 | coherent (no `EXL3_GEMV_BSZ1`) |
| A2 | mask | contig | 28.61 | **DEGENERATE `!!!!` (unique=1)** |
| B2 | gather | paged | 27.21 | coherent, unique=33, max_run=1 |
| C2 | mask | paged | 27.06 | coherent, unique=41 (reference text) |

Two decisive facts:

1. **Gather works and is coherent at 16k under segment graphs, but the same-footing win
   is only +0.6%** (27.21 vs 27.06, both paged): the ~3.5 ms of avoided mask-attention
   GEMM/softmax time is almost exactly cancelled by the paged gather machinery itself —
   per layer per token: `sel.long()` cast, page/token offset math (3 elementwise
   kernels), block-table `index_select`, advanced-indexing gather, `.contiguous()` —
   ~40 µs/layer × 78 layers. The contig-gather fix (single `index_select` into the
   fixed-address mirror, zero page math) is the version that can actually bank the
   savings; A/B'ing it now (attempt 3, `glm-gather16k-ab3`), projected ~29 tok/s.
2. **`EXL3_GEMV_BSZ1=1` + mask + contig produced degenerate replay output at production
   speed (28.61 ≈ the 28.65 reference)** while the same flag was coherent on both paged
   legs. The reference run's speed strongly suggests it also had `EXL3_GEMV_BSZ1=1` and
   was coherent — so this is either a nondeterministic capture hazard in the production
   default stack or an interaction specific to mask+contig+BSZ1.

Attempt 3 (tmux `glm-gather16k-ab3`, log
`GLM/logs/glm_2p25_7gpu_gather16k_ab3_20260710.log`), with the contig-gather bucket fix
in the working tree:

| leg | attn path | latent cache | decode | generation |
|---|---|---|---:|---|
| D | gather (contig fix) | contig | 28.62 | mostly coherent but **stray `0\n` tokens every ~8 tokens** (unique=34) |
| A2-repeat | mask | contig | 28.61 | coherent, unique=41, reference text |

Conclusions from the matrix:

- **The A2 degeneration is FLAKY**: the identical mask+contig+BSZ1 leg produced perfect
  reference output on repeat. There is a nondeterministic capture/replay hazard in the
  production default stack (present before this session's change — the reference run was
  simply lucky).
- **The projected gather win did NOT materialize: 28.62 vs 28.61 at contig footing,
  +0.6% at paged footing.** The gather path's per-layer machinery and small-shape GEMM
  inefficiency eat almost exactly what the full-cache mask reads cost.

### G1 FINAL VERDICT (2026-07-10 ~09:45 +08): KILLED, and the mla.py fix REVERTED

The confirmation profile of the gather+contig config
(`GLM/run_gather16k_profile.sh`, log `/home/remichu/logs/glm-gather16k-profile.log`)
**crashed with `cudaErrorIllegalAddress` during warm decode** — the same config that
produced leg D's `0\n`-contaminated output. Leg D's 28.62 was therefore running on
silent memory corruption and is not a valid measurement. Interpretation: the contig
gather consumes top-k indices raw (`_latent_contig_cache[sel]`), so any occasionally
invalid index from the graph-safe top-k under multi-segment replay is an immediate OOB
read; the mask path only uses indices to place `-inf` (garbage-tolerant, wrong-but-
in-bounds), and the paged path launders indices through the block table (also
in-bounds). This also offers a plausible unified mechanism for the FLAKY A2 `!!!!`
corruption: occasionally-garbage selection indices corrupt the mask instead.

Decisions:

1. **Gather-at-16k is dead as a speed lever**: the only correct, coherent variant
   (paged) gains +0.6%, inside noise. The `~32k crossover` comment stands for the wrong
   reason — not because mask is fast, but because gather overhead scales per-layer while
   its savings only grow with L.
2. **The working-tree contig-gather branch was reverted** (`mla.py` clean). The original
   `latent[sel]` OOB assert is fail-fast; the "fixed" version corrupts silently. If
   contig+gather is ever needed (≥33k contig serving), it requires validated index
   ranges out of the graph-safe top-k first, not just a fixed-address gather base.
3. **G0 resolved for production:** the stressed shared-state + BSZ1 arm corrupted 2/5 fresh
   processes. Both BSZ1-off and shared-state-off passed 5/5; the new default (shared env
   unset, BSZ1 on) also passed 5/5 at 28.48 tok/s median. Shared staging is opt-in only.

### Revised sequencing to 30 tok/s (post-G1-kill)

1. **G0 complete for production:** shared segment state was rolled back to opt-in. The exact
   shared-state x BSZ1 interaction remains unrooted, but the default passed the repeated
   corruption gate. See `GLM/HANDOVER_FLAKY_DECODE_CORRUPTION_2026-07-10.md`.
2. **G2 host prolog overlap / on-device sampling feed**: ~0.8 ms bounded, code-level,
   no placement → ~29.3 tok/s.
3. **G3/N4 epilog lm_head to a Pro** the moment placement unfreezes: ~0.7 ms, YAML-only
   → ~29.9-30.2 tok/s with G2. This pair is the realistic 30 tok/s path.
4. **G5/N6 SM86 MoE GEMV kernel tuning** (~1-1.5 ms, high effort) and **G4 quantized
   absorption weights** (~1.1 ms, accuracy gate) as reserves if placement stays frozen.

### G2 — ~0.8 ms/token of host-side prolog air the N1 analysis structurally missed

Every token shows one global-GPU-idle window right after the input staging copies and
before the segment-0 graph replay (profiled p50 ~1.1 ms, range 0.5-2.2 ms; nsys inflates
host time — the production ceiling is `34.90 wall - 34.1 busy ≈ 0.8 ms`). It fell between
the N1 analysis's two air metrics: "inter-token idle" ended at the first staging copy, and
"boundary gaps" started at graph 0's end. This is Python per-token work (sampling
bookkeeping, next-forward param setup) serialized before the first replay. Idea class =
N8: keep greedy sampling + embedding-row feed on-device so the next forward's segment-0
replay can be enqueued without waiting for the host round-trip; the logits D2H becomes
output-only. Bounded at ~0.8 ms; do after G1.

### G3 — the epilog lm_head is a 1.08 ms eager GEMV on a 3090 (quantified; still deferred)

`exl3_gemv_kernel<8,...>` grid 9680 on dev6, outside all graphs. The same bandwidth-bound
read on a Pro would take ~0.35 ms. This is exactly N4 (move epilog to a Pro, one extra
~10 KB hop): **~0.7 ms/token** for a YAML-only change, no 5090 required — but placement
work stays deferred per Meo. First candidate when placement reopens.

### G4 — absorption einsums are bandwidth-bound at near peak on BOTH archs: fusion won't help

The two f16 per-head einsums (`q_nope@wk_b`, v-decompress `@wv_b`) read ~29 MB of
absorption weights per layer per token (~2.3 GB/token over 78 layers) and run at 70-75%
of each card's peak bandwidth (Pro 22.9 µs/layer, 3090 42 µs/layer). Kernel fusion or
layout work gains little; the only real lever is making the operands smaller (fp8/int8
absorption weights, ~1.1 ms/token at half size, accuracy gate required) or folding into a
kernel that reads quantized weights directly. Park behind G1/G2.

### G5 — SM86 MoE expert GEMV tail (N6, sharpened numbers)

`exl3_gemv_mgemm_kernel` per call: Pro 28-30 µs, 4090 44 µs, 3090 78-85 µs. The 19
non-Pro layers spend ~3.2 ms/token in MoE expert GEMVs that would cost ~1.1 ms at Pro
per-layer speed. Some of the gap is bandwidth (0.94 vs 1.79 TB/s ≈ 1.9x), the rest is
kernel fit on sm86. Realistic kernel-tuning recovery ~1-1.5 ms at high effort. Do only if
G1+G2 land short of 30 and placement remains blocked.

### Sequencing to 30 tok/s (need -1.6 ms from 34.9)

1. **G1 gather-at-16k** (env-only, A/B running): projected -2.5-3.5 ms → **~30-31.5 tok/s alone if it holds**.
2. **G2 host prolog overlap / on-device sampling** (medium, code): up to -0.8 ms.
3. **G3 epilog move** (-0.7 ms) the moment placement unfreezes; **G5 SM86 GEMV** and
   **G4 quantized absorption weights** as the high-effort reserves.

## Bottom line

The stale segmented dispatch guard and sparse replay-state hazards are fixed and promoted.
On the no-5090 2.25bpw placement, graph+contiguous+shared-state decode is quality-gated at
`28.65 tok/s`; actual 32k sparse gather is quality-gated at `20.38 tok/s`. N5 fusion is not
large enough, placement is deferred, and N1 was killed without a prototype after the current
trace found only `0.242 ms/token` of boundary air. Resume with placement when the RTX 5090 is
free, or profile/tune the remaining SM86 kernel tail if placement cannot eliminate it.
