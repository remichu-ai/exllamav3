# GLM-5.2 3.0bpw — Parallel Topology Proposal (2026-07-09)

**Goal:** pick the parallel scheme (TP / EP / PP-LS / mixes) that runs GLM-5.2 EXL3 3.0bpw MUL1
fastest for decode **and** prefill on this rig. Based on (a) all recorded topology experiments in
`GLM/experiment_result.md`, (b) two new profiling runs from this session (per-device decode
attribution + per-stage prefill pipeline balance at 16k), and (c) a new placement A/B benchmark.

**TL;DR — recommendation:**

1. **Keep layer-split (LS) as the macro-topology. Do not spend more time on TP or EP for this
   rig.** Every TP variant measured decodes at 14–18 tok/s vs 22.6 LS, and prefills at 200–600
   tok/s vs 1032 LS; the physics (below) says this is structural, not an implementation bug.
2. **Rebalance the LS split using measured per-stage prefill times** (this session's YAML
   `GLM/glm5_2_placement_8gpu_3bpw_balanced.yaml`, split `25/24/7/5/4/4/4/5`): the prefill
   pipeline is bounded by the slowest 3090 stage, not by total compute. **Validated: 1182.5
   prefill (+14.6%) / 23.23 decode (+2.8%) vs the 1032.2/22.59 baseline, coherent generation.**
   Promote this as the production 3.0bpw placement.
3. **Decode gains do not come from topology.** Decode is a latency-bound chain: ~0.43–0.50
   ms/layer on *every* card type (measured), so redistribution/TP cannot shorten it. The two real
   decode levers are **MTP TV-extend** (already validated +10.6% e2e; TV-graph fix is worth up to
   3× on the verify window if its state corruption is solved) and per-layer kernel/launch-count
   reduction.
4. Two zero-code system knobs worth testing: **raise the 3090/4090 power limits** (all cards are
   capped: 3090s at 220 W vs 390–420 W default; the bounding prefill stages are compute-bound and
   throttled) and a **prefill chunk-size sweep** (pipeline-bubble vs GEMM-efficiency trade).
5. For the **512k–1M cache goal** (§5b): the current fp16 cache allocates a dead `v` tensor in
   latent mode — fixing that plus a q8/fp8 latent cache makes 512k fit on this rig; 1M is gated
   on q4-class latent cache quality, not on topology.

---

## 1. Hardware reality (what the topology must respect)

| logical | physical | card | VRAM | SM | PCIe (max) | power cap / default |
|---|---|---|---:|---|---|---|
| cuda:0 | 0 | RTX PRO 6000 Blackwell | 96 GB | SM120 | gen5 x16 | 480 / 600 W |
| cuda:1 | 6 | RTX PRO 6000 Blackwell | 96 GB | SM120 | gen5 x16 | 480 / 600 W |
| cuda:2 | 7 | RTX 5090 | 32 GB | SM120 | gen5 x16 | 435 / 575 W |
| cuda:3 | 2 | RTX 4090 | 24 GB | SM89 | gen4 x16 | 270 / 450 W |
| cuda:4 | 1 | RTX 3090 | 24 GB | SM86 | gen4 (x8 electrical) | 220 / 420 W |
| cuda:5 | 3 | RTX 3090 | 24 GB | SM86 | gen4 (x4 electrical) | 220 / 390 W |
| cuda:6 | 4 | RTX 3090 | 24 GB | SM86 | gen4 (x4 electrical) | 220 / 390 W |
| cuda:7 | 5 | RTX 3090 | 24 GB | SM86 | gen4 (x8 electrical) | 220 / 420 W |

- No NVLink anywhere; all GPU↔GPU traffic is PCIe through the host bridge (`nvidia-smi topo -m`:
  everything NODE/PHB). P2P works within generations; NCCL all-reduce of a 12 KiB decode hidden
  state is ~9–13 µs (same-gen pairs), b12x PCIe one-shot ~7–11 µs.
- b12x SM120 kernels (sparse MLA extend/decode, fused indexer, fast MoE) run **only** on
  cuda:0/1/2. The 4090/3090s use fallback attention + generic EXL3 GEMM — measured **5–7× slower
  per layer at prefill** (and ~equal per layer at decode, see §3).
- Weights: 269.6 GiB total; every MoE layer ≈ **3.49 GiB**; dense layers 0–2 ≈ 0.21 GiB; MTP
  layer 78 = 4.61 GiB; embed 1.77 GiB; lm_head 0.89 GiB. Rig total 320 GB ⇒ **all 8 GPUs are
  required at 3.0bpw**; the 24 GB cards must collectively hold ~16–18 MoE layers no matter what.
- Capacity ceilings measured this session (16k cache, production sparse env): the 5090 holds
  **at most 7** MoE layers (an 8th OOMs at load even with reserve 1.0); the 4090 holds **at most
  5** (6 load fine but OOM during prefill in `reconstruct_hgemm` scratch); a 3090 holds 4–5; the
  Pros hold 24–25 each. Net: the fast SM120 cards are all full — spare capacity exists only on
  the 3090s.

## 2. What was already tried (do not re-litigate)

All at 16k, 3.0bpw MUL1, coherent-generation-required:

| topology | prefill tok/s | TTFT | decode tok/s | verdict |
|---|---:|---:|---:|---|
| **all-LS 8-GPU `24/24/7/5/5/5/4/4`** (baseline) | **1032.2** | 15.9 s | **22.59** | production reference |
| pure uneven TP8 (NCCL, b12x off, chunk 512) | 201.1 | 81.5 s | 14.22 | coherent but 5× slower prefill |
| TP8 head-aligned attn2 (b12x on) | 593.4 | 27.6 s | 16.81 | **degenerate output** + slower |
| TP2 Blackwell `[0,48)` + LS + TP4 3090 tail (NCCL) | 375.7 | 43.6 s | 17.79 | coherent, −64% prefill −21% decode |
| TP2 Blackwell + LS tail (b12x one-shot allreduce) | 448–492 | 33–37 s | 17.7–18.0 | **degenerate output**, still slower |
| TP2+PP `[0,54)`/`[0,60)` over Pros | — | — | — | OOM before benchmark |
| EP cold-expert spill to 3090 sidecars | — | — | — | no-go: routing too flat (top-64/256 experts cover only 75% of routed calls; need ≥85–90%) |

Reference points: 2.25bpw on 5 GPUs (fewer, faster stages) does 1399 / 27.3; llama.cpp GGUF
2.7bpw on the same class of rig does ~46 tok/s decode — the decode gap is kernel/launch
efficiency, **not** parallel topology.

## 3. New profiling (this session, 2026-07-09)

### 3a. Decode, 16k, per-device (`GLM/logs/glm_3bpw_8gpu_decode_profile_16k_20260709.log`)

Leaf-region compute sums (profiled; region *shares* valid, absolutes inflated ~25%):

| device | layers | MLA+MoE ms/tok | ms/layer |
|---|---:|---:|---:|
| cuda:0 Pro | 24 | 11.94 | 0.50 |
| cuda:1 Pro | 24 | 10.16 | 0.42 |
| cuda:2 5090 | 7 | 3.04 | 0.43 |
| cuda:3 4090 | 5 | 2.17 | 0.43 |
| cuda:4–7 3090 | 18 | 7.81 | 0.43 |
| **SUM** | 78 | **35.1** | ~0.45 avg |

**The decisive fact: decode cost is ~0.45 ms/layer flat across all four card generations.** A
220 W 3090 decodes a layer as fast as a 480 W Blackwell Pro because the path is
launch-latency-bound (~30–40 small kernels/layer at ~10–15 µs each), not FLOP- or
bandwidth-bound. Corollaries:

- Moving layers between cards does ~nothing for decode.
- TP-splitting a layer's weights cannot shorten it (same kernel count + an all-reduce added);
  this is exactly what every TP experiment measured.
- The decode critical path is `78 × ~0.45 ms ≈ 35 ms` compute + ~9 ms launch gaps / boundary
  hops / epilog ⇒ 44 ms/tok (22.6 tok/s). The recoverable levers are *fewer/cheaper kernels per
  layer* (e.g. `lat_proj` is 15.9 ms/tok — 45% of leaf compute — with ~5 ms of it elementwise
  rope/norms) and *more tokens per forward* (MTP).

### 3b. Prefill, 16k, per-stage (`GLM/logs/glm_3bpw_8gpu_prefill_profile_16k_20260709.log`)

Per-layer-per-chunk (2048-token chunks) forward cost and resulting stage time:

| stage | layers | ms/layer/chunk | stage ms/chunk |
|---|---:|---:|---:|
| cuda:0 Pro | 24 | 32.3 | 775 |
| cuda:1 Pro | 24 | 33.7 | 808 |
| cuda:2 5090 | 7 | 39.1 | 274 |
| cuda:3 4090 | 5 | 87.9 | 439 |
| cuda:4 3090 | 5 | 177.1 | 885 |
| cuda:5 3090 | 5 | 231.1 | **1156** |
| cuda:6 3090 | 4 | 197.3 | 789 |
| cuda:7 3090 | 4 | 151.4 | 606 |

- The chunked prefill pipeline (`GLM_PREFILL_PIPELINE=1`) works: 45.9 s of summed stage busy
  time completes in 15.1 s wall (~3 GPUs busy on average). Steady-state throughput is bounded by
  the **max stage** (cuda:5, 1156 ms/chunk), and TTFT ≈ pipeline fill + `(chunks−1) × max_stage`
  matches the measured 15.1–15.9 s well.
- A 3090 layer costs **5–7× a Pro layer** at prefill (compute-bound MoE GEMM at 220 W + fallback
  non-b12x attention); `tb_moe_experts` is 94.7% of MLP time; `pf_attn` is 56% of MLA time.
- The Pro stages sit at ~800 ms/chunk. **Any split whose worst stage gets under ~810 ms/chunk
  makes the Pros the bound** — that is the best this pipeline can do without making 3090 layers
  cheaper (power limit, kernels) or changing chunk size.

### 3c. nsys trace of the balanced placement (16k, 23 decode tokens + full prefill)

`GLM/logs/nsys_3bpw_8gpu_balanced_16k_20260709.{nsys-rep,sqlite}`, analyzed with
`GLM/analyze_nsys_sqlite.py` (absolute times inflated by tracing; shares/structure valid):

- **Decode**: summed GPU busy = 64% of wall with an average of only **0.64 GPUs active at a
  time** (dev0 15.6%, dev1 14.9%, the rest 4–8%) — a strictly sequential chain. Memcpy is
  irrelevant (~5 ms/phase D2D total, P2P hops ~0.1 ms). The dominant cost is **~4,300 kernel
  launches per token** (99,312 `cudaLaunchKernel` in 23 tokens ⇒ ~10.5 ms/token of CPU launch
  time) over GEMV kernels that run 3–80 µs each. This is the quantitative proof that decode
  speed is a launch/kernel-granularity problem, not a placement/topology problem.
- **Prefill**: per-GPU busy — 3090s 46–61%, Pros 48%, 4090 25%, **5090 only 17%** — i.e. the
  3090 stages are the saturated pipeline governors exactly as the region profile said.
  `exl3_moe_kernel` per layer-chunk: Pro ≈ 10.8–11.4 ms vs 3090 ≈ 33.6–51.8 ms (3–5× slower;
  cuda:5 is confirmed the slowest silicon, 51.8 ms). The 3090s also run large `Kernel2`/cuBLAS
  `ampere_s1688gemm` fallback-attention volumes that the SM120 cards handle in b12x.

## 4. Why TP and EP structurally lose on this rig

- **TP lockstep vs LS proportionality.** In TP every layer runs at the pace of the slowest rank;
  with 5–7× per-layer prefill spread (and uneven VRAM forcing uneven shards), lockstep wastes the
  fast cards. LS instead gives each card work proportional to its speed *and* capacity. TP is the
  right answer for homogeneous NVLink rigs; this rig is the opposite of that.
- **TP prefill communication scales with tokens.** Each TP layer all-reduces
  `2 × tokens × hidden` — ~50 MB per layer per 2048-chunk in bf16. Over PCIe (8–25 GB/s
  effective), that alone is ≥ 2–6 ms/layer/chunk before compute, vs the 1.3 µs/token boundary hop
  LS pays once per *stage*. Measured outcome matches (201–594 vs 1032 tok/s).
- **TP decode adds latency to a latency-bound path.** Two ~10 µs all-reduces per layer × 78
  layers ≈ +1.6 ms/tok minimum (plus sync jitter, plus b12x HPB=16 head-shard constraints), while
  saving ~zero kernel time (§3a). Measured: 14–18 vs 22.6 tok/s.
- **EP has no skew to exploit and no cheap wire.** Router coverage is flat (top-64 of 256 ≈ 75%),
  so hot/cold spill moves too many rows. Full EP all-to-all pays two hidden-state scatters per MoE
  layer over PCIe; at decode it would save at most ~4 ms/tok of MoE compute while adding ~150
  small cross-GPU transfers per token. Dead on arrival at bsz=1.
- **CPU MoE offload (ktransformers-style)** is capacity- and bandwidth-impossible here: 125 GB
  system RAM vs ~207 GiB of routed-expert weights, and host DRAM (~80–100 GB/s) is 9× slower than
  the 3090s that already hold those experts.
- b12x's PCIe one-shot all-reduce now works (7.3 µs vs 10.9 NCCL on the Pro pair) — keep it in
  the toolbox, but a faster all-reduce does not change any conclusion above (the TP2 one-shot run
  was still slower *and* degenerate).

## 5. P0 — Rebalanced all-LS placement (tested this session)

`GLM/glm5_2_placement_8gpu_3bpw_balanced.yaml`, final split **25/24/7/5/4/4/4/5** (Pro-a takes a
25th layer; the cheapest 3090, cuda:7 at ~151 ms/layer, takes a 5th layer + epilog; the three
other 3090s drop to 4). Two tighter splits were capacity-rejected on the way: 5090×8 (load OOM,
v1/v2) and 4090×6 (runtime prefill OOM, v3).

Predicted from §3b: worst stage falls 1156 → ~924 ms (cuda:5's 4 layers) ⇒ prefill ~+20–30%;
decode ~neutral (per-layer flat).

**Measured (16k fast-iterate, `--n_meas 48`, production sparse env):**

| config | prefill tok/s | TTFT | decode tok/s | generation |
|---|---:|---:|---:|---|
| baseline `24/24/7/5/5/5/4/4`, reserve `8,8,2,1,1,1,1,1` | 1032.2 | 15873 ms | 22.59 | pass |
| **balanced `25/24/7/5/4/4/4/5`**, reserve `8,8,2,1,1,1,1,1` | **1182.5 (+14.6%)** | **13856 ms (−12.7%)** | **23.23 (+2.8%)** | pass (identical text to baseline) |

Measured 2026-07-09, `GLM/logs/glm_3bpw_8gpu_balanced_v4_16k_20260709.log`. Generation:
`tokens=51 unique=41 max_run=1`, the same fox/bridge continuation as the baseline row.
Verification rerun later the same day (`GLM/logs/glm-3bpw-balanced-verify-20260709.log`) measured
`1135.0` prefill / `22.94` decode with the same coherent `unique=41` generation. That is lower
than the best v4 sample but still beats the baseline by `+10.0%` prefill / `+1.5%` decode, so the
promotion holds and the best row remains `1182.5 / 23.23`.
The gain is below the naive max-stage model (+20–30%) because pipeline fill/drain and the
still-uneven 3090 stages (177–231 ms/layer spread) absorb part of it — see follow-ups.

Follow-ups if the direction holds:
- **Per-stage re-measure and iterate once**: re-run the prefill profiler on the balanced split;
  if one 3090 stage is still the bound (the per-3090 spread 151–231 ms/layer is real — the two
  x4-slot cards were the slowest), shift one layer from the slowest 3090 to the cheapest
  (`4/3/4/5` style asymmetry), or to Pro-b if cache headroom allows.
- **Power-limit A/B (user decision, zero code):** `nvidia-smi -pl 300` on the four 3090s (+4090
  to 350 W) and re-run the 16k benchmark. The bounding stages are compute-bound MoE GEMMs at 220 W
  — this is likely worth another double-digit % of prefill; PSU budget is +320–400 W transient.
- **Chunk-size sweep** (`--max_chunk 1024/1536/3072`): smaller chunks shrink the pipeline quantum
  (steady bound = max_stage(chunk)) and the fill bubble but lose GEMM efficiency on the Pros;
  measure, don't guess.

## 5b. Long-context requirement: 512k–1M cache changes the placement math

Meo plans to spend leftover VRAM on cache (targeting 512k, ideally 1M context). Cache lives on
the device that hosts the layer, so cache demand scales with per-device layer count and directly
competes with the placement above. Measured/derived numbers:

- Latent MLA cache today (`CacheLayer_fp16`, latent mode = 1 KV head × 576 dims): it allocates
  **both** `k` and `v` at fp16 ⇒ **2304 B/token/layer**, but the latent path only ever reads `k`
  (`mla.py:523` discards `v`) — **half of the cache allocation is dead weight in latent mode.**
  Plus the DSA indexer k-cache (`_glm_idx_kcache`, 128 dims/token/layer) ≈ 256 B/token/layer.
- Whole-model: ≈ 200 KB/token as-is ⇒ 16k = 3.3 GB (trivial), 128k = 26 GB, **512k = 105 GB,
  1M = 210 GB**. Usable slack at 3.0bpw is only ~35–40 GB (320 GB rig − 269.6 GB weights −
  runtime scratch/reserve). So:

| cache format | B/tok/layer (incl. idx) | 512k total | 1M total | fits at 3.0bpw? |
|---|---:|---:|---:|---|
| fp16 k+v (today) | 2560 | 105 GB | 210 GB | ~190k max — no |
| fp16 k-only (drop dead V alloc) | 1408 | 58 GB | 115 GB | no (close at 512k) |
| **q8/fp8 latent k-only** (SGLang ships fp8+groupscale for this exact 576-latent) | ~780 | **32 GB** | 64 GB | **512k yes** (with placement tweak), 1M no |
| q4 latent k-only (`CacheLayer_quant` k_bits=4; quality unproven for MLA latent) | ~460 | 19 GB | **38 GB** | 1M borderline |

Actionable sequence for the long-context goal:

1. **Stop allocating `v` in latent MLA mode** — a small cache-layer change that halves cache
   VRAM with zero quality risk (latent path never reads it). This alone moves max context from
   ~190k to ~380k on the current placement.
2. **Validate quantized latent cache** (`CacheLayer_quant` exists, 2–8 bits, or port the
   SGLang/FlashMLA fp8-with-inline-group-scale layout that b12x already understands): k_bits=8
   first, KLD/quality gate vs fp16. With (1)+(2), **512k fits** while keeping ~the balanced
   placement (Pro cache share ≈ 25 layers × 0.4 GB ≈ 10 GB — raise Pro reserve to ~12).
3. **1M needs q4-class latent cache or weight changes** (e.g. 2.25bpw quant, or accepting 2–3
   layers moved from the Pros onto the 3090s, which §3b says costs prefill). Treat 1M as a
   stretch goal gated on q4 latent quality, not as a placement problem.
4. Keep a **two-preset placement scheme**: the throughput preset (§5, up to ~128k) and a
   long-context preset derived the same way but with per-device cache bytes added to the
   capacity model before layer counts are chosen. Re-run the §3b per-stage profile once per
   preset; expect the long-context preset to give back part of the +14.6% prefill.
5. Note for ≥33k: decode attention stays cheap under DSA (top-k capped at 2048) but `idx.score`
   grows linearly with context (2.4 ms/tok at 64k → ~10 ms/tok at 256k, ~20 at 512k, projected)
   and is amortized by `GLM_IDX_AMORTIZE`. Long-context decode work should profile the indexer
   first — another kernel problem, not a topology one.

## 6. P1 — Decode: MTP, not topology

- **Promote MTP TV-extend (`GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1`, D≤2) onto the 3.0bpw
  8-GPU config and benchmark it there.** It is already validated end-to-end at 16k on the 2.25bpw
  5-GPU config: 21.96 → 24.28 tok/s (+10.6%), coherent, acceptance 0.43. Its window cost is a
  seqlen-3 extend (~61 ms) that shares the latent read across 3 queries — exactly the
  amortization that helps the launch-bound decode path. Watch the known MTP prefill/TTFT
  regression (623 vs 1319 tok/s on 2.25bpw) — needs the Phase 2 TTFT fix before serving
  promotion.
- **Fix the TV-graph state corruption** (`GLM_MTP_TV_GRAPH=1`): the graphed verify window
  measured 20.6 ms vs 68.6 ms eager at 16k — a 3× window win that would translate to roughly
  +30–50% e2e decode at current acceptance — but it currently changes acceptance/text and
  crashes the e2e gate with an async OOB gather. This is the single highest-value decode
  workstream; it is runtime scheduling, not topology.
- Kernel follow-ups (out of scope here, listed for completeness): `lat_proj` elementwise fusion
  (~5 ms/tok of rope/norm launches), `pf_vdec` einsum, the 17k `aten::copy_` calls, and the
  paged-vs-contiguous latent read (+10.8% measured earlier on dense decode).

## 7. What NOT to do (explicit anti-goals)

1. No pure TP8, no head-aligned TP8, no TP2+LS hybrids, no TP over 3090s — all measured slower;
   two variants also produce degenerate output (unresolved TP correctness bug in GLM MLA/DSA side
   channels — only worth debugging if TP ever becomes attractive again, i.e. on different
   hardware).
2. No expert-parallel spill and no full EP — router coverage measured too flat; PCIe all-to-all
   cost dominates.
3. No CPU MoE offload on this box (RAM too small, DRAM BW too slow).
4. Don't chase CUDA-graphing the gather decode attention (Idea 3 — killed: pf_attn is ~100%
   kernel-bound) or torch-level union-gather prefill (Idea 1 — killed: gather already L2-cached).

## 8. Validation gates

Every promoted change must pass the standard 16k fast-iterate gate on the 3.0bpw MUL1 quant:
prefill + decode + coherent generation (`unique≳40/51, max_run=1`) with the exact placement YAML
recorded, vs the `1032.2 / 22.59` row (or the new balanced row once promoted). Spot-check 32k
(gather path engages at `GLM_DSA_GATHER_MIN_CTX=32768`) and one 64k run (pipeline currently must
be off at 64k) before calling a placement production-ready. For MTP runs, additionally record
acceptance rate and verify the TTFT regression is understood.

## 9. Logs from this session

- `GLM/logs/glm_3bpw_8gpu_decode_profile_16k_20260709.log` — per-device decode attribution
- `GLM/logs/glm_3bpw_8gpu_prefill_profile_16k_20260709.log` — per-stage prefill balance
- `GLM/logs/glm_3bpw_8gpu_balanced_16k_20260709.log` — v1 split (5090×8) load OOM
- `GLM/logs/glm_3bpw_8gpu_balanced_v2_16k_20260709.log` — v2 split (5090×8, reserve 1) load OOM
- `GLM/logs/glm_3bpw_8gpu_balanced_v3_16k_20260709.log` — v3 split (4090×6) runtime prefill OOM
- `GLM/logs/glm_3bpw_8gpu_balanced_v4_16k_20260709.log` — v4 split (25/24/7/5/4/4/4/5) benchmark
- `GLM/logs/nsys_3bpw_8gpu_balanced_16k_20260709.{nsys-rep,sqlite}` +
  `GLM/logs/glm_3bpw_8gpu_balanced_nsys_16k_20260709.log` — nsys capture of the v4 placement
  (prefill + 23 decode tokens, NVTX-phased), analyzed via `GLM/analyze_nsys_sqlite.py`
