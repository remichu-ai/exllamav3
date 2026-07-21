# Expert strategy review — GLM-5.2 3.0bpw MUL1 @ 64k: paths to 35 (no MTP) and 45 (MTP/parallel)

**Date:** 2026-07-11
**Scope:** senior CUDA / distributed-inference review of the whole campaign at the
current tip (best promoted 64k stack: contiguous mirror + packed indexer +
`GLM_MLA_DECODE_BMM=1`, **1590.8 prefill / 23.96 decode**, coherent unique=41 max_run=1).
**Inputs reviewed:** `experiment_result.md` (through the 02:13 tiled-MLA kill),
`DECODE_SPEED_NATIVE_IDX_PROFILE_2026-07-10.md`, `PROPOSAL_DECODE_NO_MTP_2026-07-10.md`
(incl. G0–G5, N1 kill, 16k kernel census), `SPEED_IDEAS_POST_TOPOLOGY_2026-07-09.md`,
`PROPOSAL_MTP_BEAT_BASELINE_2026-07-09.md`, `HANDOVER_mtp_sparse_verify_eager_2026-07-09.md`,
`HANDOVER_FLAKY_DECODE_CORRUPTION_2026-07-10.md`, the 2026-07-10 20:00–21:20 graph-autopsy
chain, `mla.py`, `block_sparse_mlp.py`, `model_ls.py`/`model_segmented.py` dispatch,
`run_3bpw_64k_baseline.sh`, `glm5_2_placement_8gpu_3bpw_64k.yaml`,
`/mnt/nvme2n1/gallama2/minimaxm3/RELEVANT_SM86_SM89_SM120_kernel.md`.

---

## 0. The accounting that everything below follows from

Clean wall at the promoted 64k best is **41.7 ms/token**. The instrumented profile
(56.88 ms under events; deflator ≈ 0.73) plus the 16k nsys kernel census give this
decomposition, which every idea must be priced against:

| bucket | est. clean ms/tok | nature |
|---|---:|---|
| MoE (routed GEMV + shared + route) | ~9 | **bandwidth-bound** (~10 GB of expert weights/token at 8-of-E routing, 3bpw) |
| lat_proj (q_a/q_b/kv_a/norms/rope/q_abs, 78 layers) | ~11 (of which ~5 kernel) | half bandwidth (EXL3 GEMV + 2.3 GB/tok fp16 absorption weights), **half launch/dispatch** |
| DSA indexer (21 full layers) | ~5 (of which ~1.8 score+topk) | mostly launch + prefix-graph glue; score/topk kernels small |
| gathered attention + vdec + oproj | ~7 | small kernels, launch-dominated at k_sel=2048 |
| lat_cache (contig) | ~1.3 | fine |
| host dispatch, hops, sampling, epilog | **~8–12** | the 16k nsys measured 4.3k launches/tok ≈ 10.5 ms CPU launch + air on this exact eager path class |

Two consequences:

1. **True device busy is ~28–31 ms/token.** The bandwidth floor (expert reads ~10 GB
   + dense/absorption reads ~4–5 GB + cache/indexer reads, distributed over the
   26/24/6/5/4/4/4/5 split at 0.94–1.79 TB/s) is ~24–27 ms as placed. llama.cpp's
   46.7 tok/s (21.4 ms) on a 2.7bpw GGUF with leaner attention is consistent.
2. **No eager micro-optimization can reach 35 tok/s (28.6 ms).** The five consecutive
   post-BMM non-wins are not bad luck; they are the shape of the residual: many ~0.5–3 ms
   buckets, none removable eagerly without touching the ~10 ms host-tax block. The only
   ≥+20% non-MTP lever left is removing that block — i.e. the outer per-device decode
   segment graph, which is measured (+14.5–16.4% twice on the full model, +20.6% with
   contig stacked) and currently blocked ONLY by the 32k+ quality failure.

So the strategy is not "find another BMM". It is: (A) repair the segment graph's
correctness at long context with a provably-valid selection path, (B) bank the small
independent host/kernel trims that stack under it, (C) reopen MTP D2 only on top of (A),
because the verify-window win is the same launch-tax physics.

---

## 1. Ranked non-MTP paths

### N-A. Outer decode segment graph at 64k with provably-valid in-graph selection — THE lever

**1) Gain/ceiling:** +25–35% end-to-end (41.7 → ~30–32 ms ⇒ **31–33 tok/s**), on top of
which N-B/N-C/N-D stack toward 35. Confidence the speed materializes if quality passes:
**high** (measured three times: +16.4% 16k A/B, +14.5% no-5090 full model, +11.2% at 32k
sparse gather). Confidence quality can be fixed: **medium (~50%)** — see (2).

**2) Bottleneck and why prior negatives don't kill it:** the R2 failures
(2026-07-10 20:03–21:19) form a specific causal chain, not a blanket "graphs corrupt":

- The initiating replay difference was the **unordered atomic output of
  `glm_idx_topk_fill_kernel`** (21:06 autopsy). Canonical sorting made steady replay
  **bit-exact** (21:11) — so replay mechanics are sound.
- The remaining all-segment R2 collapse (+0.605 nat, `@-@1` markup degeneration, 21:19)
  and the unified mechanism behind the FLAKY `!!!!` / stray-`0\n` / gather-IMA family
  (G1 verdict + `HANDOVER_FLAKY_DECODE_CORRUPTION`) both point at **occasionally
  invalid/garbage indices out of the graph-safe custom top-k under multi-segment
  replay** — garbage-tolerated by the mask path (wrong-but-in-bounds), fatal to any
  raw gather.
- **The one configuration never tested: `torch.topk` INSIDE the capture.**
  `mla.py:3598` (`graph_requires_custom_topk`) force-selects the custom kernel whenever
  capture is active. That was necessary when T was a dynamic shape; it no longer is:
  under `_segment_graph_active` the score tail already runs on a fixed W-row bucket
  with device-side causal/-inf masking of stale rows (`mla.py:3363–3376`, 4232–4237,
  and the sparse-state staging at `_segment_graph_set_sparse_state`). Over a fixed
  `[1, W]` fp32 buffer whose rows ≥ T are −inf and with k=2048 ≪ T, `torch.topk` is
  (a) CUDA-graph-capturable (static shape, cub radix select, no host sync — the same
  reason it wins eagerly), (b) deterministic for a fixed input, (c) score-descending
  (canonical order for free), and (d) **provably in-range** — every returned index has a
  finite score, hence < T. It kills both failure mechanisms (atomic permutation AND
  garbage indices) by construction, and it is *faster* than the custom kernel
  (69 µs vs 611 µs at T=32k). The remaining confounder — the graph's different MLP
  kernel path (`run_bsz1_capture`, noted 21:11 as deliberate kernel-choice drift) —
  is isolable with `EXL_BSM_DISABLE_BC=1` on both arms.
- Note the gate context honestly: the 2026-07-11 01:1x entry proved identical eager
  64k reruns diverge logitΔ~2.6 with a greedy cliff, and the R2 reference itself
  flaked once. Use the predeclared R2 NLL fixture + repeated samples, not single
  generations.

**3) Code locations / design:**
- `mla.py:3598–3610`: relax `use_topk_kernel` so outer-graph capture uses
  `index_scores.topk(k_sel)` on the fixed bucket (keep the custom kernel available
  behind an env for A/B).
- Score inside capture: the eager fp32 einsum tail over the fixed W bucket
  (`mla.py:3574–3594`) — verify the `positions`-based causal mask reads the staged
  device position (it does under `_segment_graph_active` per 3363-3376 comments);
  leave `GLM_IDX_SCORE_KERNEL=0` (it is 2.4× slower anyway).
- Gather source under graph+contig: re-apply the 1–3-line change gathering from
  `self._latent_contig_cache[:W]` (the reverted fix at `mla.py` gather branch,
  G1 attempt 3). It corrupted before **because** indices could be garbage; with
  topk-validity by construction it becomes safe, and `GLM_DSA_GATHER_BOUNDS_CHECK`
  plus the (sel ≥ T).any() invariant probe from the FLAKY handover give a cheap
  tripwire.
- Dispatch already promoted: `GLM_DECODE_SEGMENT_GRAPH_SEGMENTED` path in
  `model_ls.py` / `model_segmented.py`; the sparse device-scalar protocol
  (cs/T staging, fixed buckets, index_copy_ writes) is landed and unit-tested.

**4) Cheapest decisive experiment:** one flag-path change + one 64k run matrix
(see §4, Experiment 1). Decides the entire non-MTP 30+ line in a session.

**5) Risks / rollback / kill:**
- Risk: torch.topk emits an op that refuses capture on some driver (unlikely; verify
  with a 4k mini-model capture smoke first — the mini4 harness exists).
- Risk: R2 still fails with valid-by-construction indices AND BC-parity kernels →
  the drift is cross-segment staging or cuBLAS-in-graph numerics. **Kill criterion:**
  if the all-segment R2 NLL regression stays > +0.05 nat vs the eager fixture with
  both confounders removed, declare the graph line dead for 32k+ and cap the non-MTP
  campaign at the eager ceiling (~27–28 tok/s with N-B..D).
- Rollback is env-only (`GLM_DECODE_SEGMENT_GRAPH=0`), as today.
- Any promotion must pass the 5× fresh-process corruption gate
  (FLAKY handover protocol) — the `!!!!` class is timing-sensitive; single runs
  prove nothing. Always set/log `EXL3_GEMV_BSZ1` explicitly.

**6) Interactions:** subsumes most of lat_proj/indexer/attention launch cost;
contig mirror becomes *more* valuable inside the graph (fixed-address gather, no page
math — the +5.3% stack measured on 16k); packed indexer and BMM are capture-neutral
(same kernels); prefill pipeline untouched (decode-only, seqlen==1-gated);
heterogeneous GPUs fine (graphs are per-device); ≥33k gather OOB class is exactly what
the valid-index repair addresses — keep `GLM_DSA_GATHER_BOUNDS_CHECK=1` for the gate.

### N-B. Host prolog overlap + epilog relocation (G2 + G3/N4) — the eager-safe ~1.5–2 ms

**1) Gain:** ~1.5–2 ms/token (23.96 → ~25.0–25.3 eager; proportionally bigger under
N-A). Confidence **high** — both halves were quantified on the 16k trace (p50 ~1.1 ms
prolog gap; lm_head 1.08 ms eager GEMV on a 3090 vs ~0.35 on a Pro).
**2) Bottleneck:** per-token Python between epilog and segment-0 start (sampling
bookkeeping, param setup) + the lm_head riding on the slowest card. Prior negatives
don't apply: the "placement killed" result (01:48/01:53) moved *transformer layers*
and died on prefill workspace; the epilog (final norm + lm_head, ~0.3–1.6 GiB
depending on head quant) is far smaller than a 3.5 GiB layer and cuda:0 holds
11.2 GiB free at the loaded 64k state.
**3) Code:** greedy/temperature sampling on the epilog device feeding the next token's
embedding row directly (logits D2H becomes output-only, fire-and-forget) —
generator hot loop + `model_ls.py` prolog; epilog move is YAML
(`include_epilog: true` from `rtx3090_d` to `rtx6000_a`) + one boundary hop (~10 KB).
**4) Decisive experiment:** epilog-move YAML alone is a 30-minute A/B on the exact
64k runner; on-device sampling is 1–2 days code. Do YAML first.
**5) Risks/kill:** extra hop eats the win (measure; kill if <0.3 ms net); on-device
sampling must reproduce the host sampler bit-for-bit on greedy (compare token streams);
rollback = YAML revert / env flag.
**6) Interactions:** independent of graphs (banked either way); the sampling feed is
what N-A needs anyway to enqueue segment-0 replay without a host round-trip. Check
64k VRAM admission with the same reserve string before promoting (use C2a dead-V
cache fix — `CacheLayer_fp16` allocates an unread `v` in latent mode — if the Pro
needs headroom; that change alone halves paged-cache bytes, zero quality risk).

### N-C. Quantize the absorption weights (G4): wk_b/wv_b fp16 → fp8/int8-with-scale

**1) Gain:** ~1.0–1.2 ms/token (2.26 GB/token of fp16 absorption reads at 70–75% of
peak BW on every arch → halve the bytes). Ceiling exact: the einsums are proven
bandwidth-bound (G4), so ~½ the 2.2–2.5 ms bucket. Confidence **medium-high** on
speed, **medium** on accuracy (needs gate).
**2) Bottleneck:** pure weight bandwidth; prior negatives (BF16 regression, FP16-attn
rejection, tiled kernel loss) were *compute-path* changes — none reduced bytes read.
This is the only idea in the attention block that does.
**3) Code:** `mla.py:2270–2274` (`_ensure_absorbed` builds `self.wk_b`/`self.wv_b`
half); store per-head-row scaled fp8_e4m3 (SM89/120 native; SM86 lacks fp8 MMA but
this is a *GEMV-style bandwidth op* — dequant-to-half in registers inside a small
custom kernel, or int8+scale via the existing `EXL3_INT8_GEMV` machinery pattern).
`torch._scaled_mm` covers SM89/SM120 for the bmm shapes; SM86 needs the small
custom path or stays fp16 (3090s host only 17/78 layers — shipping SM120/SM89-only
still banks ~0.8 ms).
**4) Decisive experiment:** offline: quantize wk_b/wv_b for one layer, measure
q_abs/vdec parity (cosine/max-abs vs fp16) + microbench the bmm at [64,1,192]×[64,192,512];
then the standard full 64k gate. Half a day to a signal.
**5) Risks/kill:** quality — absorption touches every token's attention output;
gate on coherent 64k generation + teacher NLL within the R2 thresholds. Kill if
NLL worsens >0.02 nat or decode gain <0.6 ms. Rollback: env flag, weights are
derived at load (`_ensure_absorbed`), no requant needed.
**6) Interactions:** orthogonal to graphs (same op count); reduces the largest
per-layer fp16 read the graph will replay; SM-specific dispatch follows the existing
`_f9_non_sm120_matmul_mode_for_device` pattern.

### N-D. SM86 MoE expert-GEMV tuning (G5/N6)

**1) Gain:** ~1.0–1.5 ms/token (3090s: 78–85 µs/call vs Pro 28–30 µs; 0.94 vs
1.79 TB/s explains ~1.9× — the residual ~1.5× is kernel fit). Confidence **medium**;
effort high.
**2) Bottleneck:** `exl3_gemv_mgemm` occupancy/ILP on GA102 (register pressure,
non-vectorized trellis reads). Not previously attempted — prior kernel losses were
*attention* kernels vs cuBLAS; this is against our own extension kernel, where the
Pro/3090 gap exceeds the bandwidth ratio.
**3) Code:** `exllamav3/exllamav3_ext` GEMV/mgemm kernels; profile with ncu on a
3090 (`GLM/bench_b12x_decode.py`-style harness or a standalone expert microbench);
look at launch bounds, `__ldg`/16B loads on trellis words, per-CTA expert tiling.
BitBLAS/marlin layouts are the reference (RELEVANT_SM86 doc: marlin fp8 is SM89-only;
for SM86 it's mma.sync/int8 territory — but GEMV here is bandwidth, not MMA).
**4) Decisive experiment:** ncu capture of `exl3_gemv_mgemm_kernel` on one 3090 at the
production shapes; if achieved DRAM BW < ~75% of peak, there is a real ~1 ms to take;
if ≥85%, kill immediately (it's already at line rate).
**5) Risks/kill:** none to correctness if bit-parity is enforced (same math, better
schedule); kill per (4).
**6) Interactions:** fully stacks with N-A (graph replays the faster kernel);
irrelevant if a future placement ever moves MoE off the 3090s (it can't at 64k —
placement is admission-frozen, so this is live).

### N-E. Dual-stream shared-expert overlap (small, do only under N-A)

Routed experts and the shared expert consume the same layer input and are
independent until the residual add (`block_sparse_mlp.py` forward). On a second
stream (capturable into the same graph), overlap hides the smaller of the two
(~0.7–1 ms best case — both are bandwidth-bound on the same device, so the overlap
yield is the non-BW-limited fraction only). Cheap to prototype inside the graph
capture; kill if <0.4 ms. Do not bother eagerly (launch tax dominates).

### N-F. Explicit non-goals re-confirmed by this review

- Tiled/fused MLA attention at k=2048: correctly killed (0.55–1.0× torch on all
  8 GPUs); integration would only add overhead.
- TF32/BF16 forcing: neutral/regressive, correctly rejected.
- Gather-vs-mask at 16k, N1 megagraph, N5 elementwise fusion, TP-anything,
  CPU offload: measured dead; nothing in the new evidence reopens them.
- Power limits: prefill-only lever, target already met; leave to user discretion.
- Ready-kernel survey: FlashMLA-Ampere (dense full-cache decode — wrong op, our
  decode is 2048-row gather), MSA (SM100-only), FlashInfer graph topk (needs 128 KiB
  smem > ~100 KiB available), tilelang DSA (prefill-class; prefill is at goal).
  Only b12x `run_row_topk` (SM120) and vLLM persistent top-k remain relevant, and
  ONLY as fallbacks if torch.topk-in-capture fails
  (`HANDOVER_HETEROGENEOUS_INDEXER_TOPK_2026-07-10.md` stays the playbook).

---

## 2. Ranked MTP / parallel paths

### M-1. Fix sparse-verify state drift, then measure D2 acceptance at 64k/3bpw (eager)

**1) Gain:** none directly — this is the **gating data + correctness debt** for the
entire 45-tok/s line. Confidence the bug is findable: high (fast 4k repro exists:
`GLM_DSA_GATHER_MIN_CTX=2048 --lengths 4096`, crashes in seconds;
`HANDOVER_mtp_sparse_verify_eager_2026-07-09.md` has the exact command and a
3-hypothesis shortlist led by `rewind_speculative` not rewinding the b12x cache
while `_glm_idx_kcache_len`/latent positions do).
**2) Why prior negatives don't kill it:** the 24.29-vs-25.49 eager loss at 32k was
*with* ~25–37 ms/window of dispatch idle that only capture removes; eager was never
the endgame. The crash is a state bug, not a design refutation.
**3) Code:** `mla.py` `rewind_speculative` (~1982) vs `_b12x_pack_new`/
`_glm_indexer_cache_update` length bookkeeping; generator rewind path.
**4) Decisive experiment:** run the handover's blocking+trace repro to completion,
fix the drift, survive 48 windows at 4k, re-gate 32k, then ONE eager D2 run at 64k
3.0bpw MUL1 with `--natural_text` to record a1/a2. The acceptance number at
64k/3bpw is the single cheapest fact that decides whether 45 is real.
**5) Kill:** if median T = 1+a1+a1·a2 < ~1.9 at 64k/3bpw, the stretch target dies
regardless of graph work (see §3 arithmetic); shelve MTP and pocket non-MTP.
**6) Interactions:** none with the non-MTP stack (default-off flags); shares the
graph-safety machinery later.

### M-2. Graphed D2 verify window on top of N-A (the 40–45 path)

**1) Gain/ceiling:** with non-MTP graphed decode at ~30–33 ms, the D2 window costs
~decode_floor + 2×7.1 ms MoE marginal + ~4 ms debris ≈ **48–54 ms** earning
T≈2.1 (median) → **~23–25 ms/token ⇒ 40–43 tok/s**; strong acceptance (2.47) →
~46–48. The 32k unsafe-graph floor measurement (D2 65.0 ms vs eager ~87) is the
hard evidence the win exists. Confidence: **low-medium** (two prerequisites must
both land: N-A's correctness repair, M-1's acceptance ≥ median).
**2) Bottleneck:** identical physics to N-A — ~7k launches/window of dispatch idle.
The prior TV-graph failures (state corruption, acceptance collapse) were the same
custom-topk/staging hazards N-A repairs; the dense TV graph already works
(+10.6% promoted at 16k), proving the window graph mechanics.
**3) Code:** TV dispatch in `model_ls.py` (dense-only gate currently uncommitted per
handover — commit it), `forward_cache_latent_target_verify` path, grouped verify MoE
(`_run_expert_mgemm_grouped`, S≤3 until the S=4 cliff is fixed).
**4) Decisive experiment:** after N-A+M-1, capture the D2 window with the SAME
in-graph selection rules as N-A (per-row fresh selection inside the window — this is
native prefill-style semantics and compliant with the fresh-selection guardrail) and
gate on: acceptance parity with eager (±0.05), coherent 48-window survival, e2e
> non-MTP bar by ≥10%.
**5) Risks/kill:** guardrail note — the "selection-free window" design in
`PROPOSAL_MTP_BEAT_BASELINE` §4 reuses the decode-step top-k across window rows;
the vendor config sanctions it (`index_topk_freq=4`,
`index_share_for_mtp_iteration=True`) but it conflicts with the stated
no-stale-topk guardrail. **Do not build it without explicit user sign-off**; the
per-row-fresh window is the compliant variant and the graphed floor measurement
says it is enough. Kill M-2 if the graphed window exceeds ~T×(non-MTP ms) at
measured acceptance for two sessions of effort.
**6) Interactions:** 64k prefill pipeline needs graphs off while MTP capture
historically needed graph on — the promoted config resolves this (pipeline graphs
off is now the pipeline default; decode/TV graphs are a separate flag family), but
verify TTFT stays within spec in the e2e gate (known MTP prefill regression must be
re-checked at 64k).

### M-3. EP / TP / heterogeneous parallelism — still dead, with numbers

A materially different EP design was requested; the arithmetic still refuses:
decode EP requires per-MoE-layer hidden-state scatter (10 KB) + partial gather over
PCIe with ~30–80 µs latency per hop; 75 MoE layers × 2 hops = **4.5–12 ms/token of
pure latency**, versus ~0 for LS boundaries (7 hops/token total today). Batching
across layers is impossible (sequential dependency); expert-frequency placement is
killed by the flat router (top-64/256 ≈ 75% coverage); duplicating hot experts on
Pros buys <25% of expert reads for GiB of VRAM that placement admission does not
have at 64k. Fine-grained all-reduce TP re-measures at 14–18 tok/s on this rig.
**Reopen only with NVLink-class interconnect or a batch>1 serving goal.** The one
"parallelism" idea that survives is intra-device: N-E dual-stream overlap.

### M-4. Draft-head economics (for completeness)

The draft head itself is cheap (~1.1 ms/step measured); redesigning it is not a
lever. The S=4 grouped-MoE cliff capping D at 2 is worth one look ONLY if M-2 lands
and acceptance is strong (D3 at strong acceptance ≈ +1 token/window for +7 ms —
marginal win exists on paper). N-gram/prompt-lookup drafting (N9) stays parked
behind a working TV graph, then is nearly free to test (no head, no VRAM).

---

## 3. Honest target assessment

- **Prefill 1500 @ 64k: DONE** (1590–1644 across the promoted stack). Only guard it:
  every decode promotion re-checks prefill within noise. Spend zero further effort.
- **Decode 35 no-MTP:** requires −13.1 ms from 41.7. The only credible sum:
  segment graph (−8 to −11) + epilog/prolog (−1.5) + absorption fp8 (−1) +
  SM86 GEMV (−1 to −1.5) ≈ −11.5 to −15 ms ⇒ **33–36 tok/s if N-A's quality repair
  lands; 26.5–28 if it does not.** So 35 is *possible but not probable*
  (~40–50% — exactly the probability of the graph repair). A realistic planning
  number is **30–33**; treat 35 as the stretch of the non-MTP line, not its base case.
- **Decode 45 with MTP:** arithmetic works only as N-A × M-1 × M-2:
  graphed decode ~30–32 ms AND median-or-better acceptance at 64k/3bpw AND a correct
  graphed window ⇒ 40–45 band, with 45 at the optimistic edge (strong acceptance or
  a ~48 ms window). Joint probability is **low-medium (~25–35%)**. The honest
  practical ceiling for this hardware/model/bpw, all lines landing:
  **~33 ± 2 non-MTP, ~42 ± 4 with MTP.** PCIe topology and the 3bpw MoE bandwidth
  floor — not kernels — are what caps it.

---

## 4. The next 3 experiments, in order

**E1 — Segment-graph correctness isolation at 64k with provably-valid selection
(decides the campaign).**
Change: allow `torch.topk` + eager fp32 einsum score over the fixed bucket inside
outer capture (relax `mla.py:3598` behind `GLM_IDX_TOPK_CAPTURE_TORCH=1`); re-apply
the contig-bucket gather line but run leg 1 on PAGED cache first (known-coherent at
32k, +11.2%). Matrix at 64k, exact promoted runner + `GLM_DECODE_SEGMENT_GRAPH=1`:
(a) paged + torch.topk-in-capture, BC parity kernels both arms (`EXL_BSM_DISABLE_BC=1`
if the non-BC bsz1 path captures; else BC on both with `run_bsz1_capture` noted);
(b) winner + contig-bucket gather + `GLM_DSA_GATHER_BOUNDS_CHECK=1` + the
(sel≥T).any() invariant probe.
Measure: decode tok/s, R2 teacher-NLL vs eager fixture (predeclared thresholds),
256-token generation stats, capture/replay counters, then the **5× fresh-process
corruption gate** on any winner. Expected if it works: **28–31 tok/s coherent**.
Kill: R2 NLL > +0.05 nat with both confounders removed ⇒ graph line dead for 32k+,
pivot the campaign to E2-only ceiling (~27–28).

**E2 — Epilog lm_head to cuda:0 (YAML) + on-device greedy sampling feed (banked
either way E1 goes).**
First the 30-minute YAML A/B (move `include_epilog` to `rtx6000_a`; verify 64k
admission with the current reserve, use the C2a dead-V cache fix if cuda:0 needs
headroom). Then the sampling feed (token stays on device; logits D2H becomes
output-only). Gate: ≥ +1 ms combined, coherent, prefill within noise. Kill each
half independently if <0.3 ms.

**E3 — MTP sparse-verify drift fix (4k fast repro) → single eager D2 acceptance
probe at 64k 3.0bpw.**
Follow `HANDOVER_mtp_sparse_verify_eager_2026-07-09.md` steps 1–3 (blocking+trace,
find the rewind drift — prime suspect: b12x cache not rewound in
`rewind_speculative`), survive 48 windows at 4k and re-gate 32k, then one 64k
`--mtp --num_draft_tokens 2 --natural_text` run purely to record a1/a2 and window
ms. Decision rule: median T ≥ ~2.0 keeps the 45 line alive (proceed to M-2 after
E1 lands); T < 1.9 shelves MTP and re-scopes the stretch target to ~[33–36].

Standing rules for all three: medians over ≥3 runs for any <10% delta (machine
variance is documented at ±10%); every promotion passes coherent-generation +
the corruption-rate gate; `EXL3_GEMV_BSZ1` explicitly set and logged; no stale
top-k anywhere in normal decode.
