# GLM-5.2 3.0bpw — Speed Improvement Ideas (post-topology study)

**Date:** 2026-07-09
**Status:** idea backlog for future sessions. Each item is a hypothesis with evidence, expected
gain, effort, first step, and a kill criterion. Dig in one at a time; every promoted change must
pass the standard 16k fast-iterate gate (prefill + decode + coherent generation).

**Context:** the topology question is settled — see
`GLM/PROPOSAL_PARALLEL_TOPOLOGY_3BPW_2026-07-09.md`. All-LS is the right macro-topology; TP/EP
lose structurally on this rig. Production placement is now
`GLM/glm5_2_placement_8gpu_3bpw_balanced.yaml` (25/24/7/5/4/4/4/5).

**Current reference row (16k, 3.0bpw MUL1, balanced placement, 2026-07-09):**

```text
prefill 1182.5 tok/s   TTFT 13856 ms   decode 23.23 tok/s   gen PASS
log: GLM/logs/glm_3bpw_8gpu_balanced_v4_16k_20260709.log
```

**Headroom proof:** llama.cpp runs GLM-5.2 GGUF 2.7bpw at ~46.7 tok/s decode on this class of
rig (`GLM/HANDOVER_dense_decode_llamacpp_gap.md`) — decode has ~2× kernel/scheduling headroom.

---

## A. Decode ideas (now 23.23 tok/s ≈ 43 ms/tok)

### A1. MTP TV-extend on 3.0bpw — highest confidence, zero code

- **Evidence:** validated end-to-end at 16k on the 2.25bpw 5-GPU config: 21.96 → 24.28 tok/s
  (**+10.6%**), coherent, acceptance 0.432 (`GLM/logs/glm_mtp_tv_extend_e2e_16k_20260708.log`).
  Never benchmarked on the 3.0bpw 8-GPU config.
- **Expected gain:** ~+10% decode (acceptance-dependent).
- **Effort:** zero code — run `bench_step3_decode_vs_ctx.py --mtp --num_draft_tokens 2
  --natural_text` with `GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1` on the balanced placement.
  Note: MTP layer 78 weighs 4.61 GiB and loads on the epilog device (cuda:7, has ~5 GB slack at
  5 layers — verify fit, else shift one layer).
- **Watch:** the known MTP prefill/TTFT regression (623 vs 1319 tok/s on 2.25bpw) — needs the
  Phase 2 TTFT fix before serving promotion; and keep D≤2 (MoE fused-batch cliff at S=4).
- **Kill if:** acceptance on natural text at 3.0bpw drops so low that e2e is neutral.

### A2. Fix MTP TV-graph state corruption — biggest single decode prize

- **Evidence:** graphed verify window measured **20.6 ms vs 68.6 ms eager** at 16k
  (3.3×), but the graph path changes acceptance/text in the microbench and crashes the e2e gate
  with an async vectorized-gather OOB (`GLM/experiment_result.md` 2026-07-09 entries).
- **Expected gain:** rough e2e projection +30–50% decode at D2 if acceptance is preserved.
- **Effort:** medium-high debugging. Next step already scoped in the experiment log: diff eager
  vs graph target-verify state after one window (cache positions, block table/static block
  table, `_glm_idx_kcache_len`, draft/target rewind, emitted token IDs after first replay).
- **Kill if:** replay-safe state handling requires re-capturing per window (negates the win).

### A3. Launch-count reduction / wider decode graphs

- **Evidence (nsys, this rig, 3.0bpw balanced placement):** ~**4,300 kernel launches per token**
  (99,312 `cudaLaunchKernel` / 23 tokens), ~10.5 ms/tok of CPU launch time, 36% of decode wall
  with **no GPU busy at all**, avg 0.64 GPUs active
  (`GLM/logs/nsys_3bpw_8gpu_balanced_16k_20260709.sqlite` + `GLM/analyze_nsys_sqlite.py`).
- **Ideas:** extend `GLM_DECODE_SEGMENT_GRAPH` coverage to more eager per-layer ops; graph
  across segment boundaries (launch all 8 segments' graphs from one CPU pass with events);
  reduce Python dispatch between segments.
- **Expected gain:** 10–20% decode (the gap is partly non-graphable cross-GPU sync).
- **Caution:** past torch-profiler work (2.25bpw, 32k) found decode 82% kernel-bound and killed
  the *gather-attention-only* graph idea (Idea 3). The new nsys data shows a bigger gap at
  3.0bpw/8 GPUs (more segments = more Python/launch overhead), so re-scoping at the
  *whole-token* level is justified — but measure the graphable fraction first.
- **Kill if:** a token-level launch census shows most of the 36% idle is cross-device
  sync/boundary latency rather than launch tax.

### A4. `lat_proj` elementwise fusion (rope + norms)

- **Evidence:** decode region profile at 3.0bpw: `lat_proj` = **15.9 ms/tok (45% of leaf
  compute)**; within it `lat.rope` 3.27 + `lat.q_a_norm` 0.78 + `lat.kv_norm` 1.01 ≈ **5 ms/tok
  of elementwise launches** across 78 layers
  (`GLM/logs/glm_3bpw_8gpu_decode_profile_16k_20260709.log`).
- **Idea:** fused rope+norm kernel (or fold into GEMV epilogues); batch the per-layer small ops.
- **Expected gain:** 5–10% decode. **Effort:** medium (custom kernel, all-arch).

### A5. Known kernel-level backlog (from earlier profiling, still valid)

- `pf_vdec` V-decompress einsum — 2nd-largest decode kernel cost (16% of Self CUDA at 2.25bpw).
- ~17k `aten::copy_` calls per profile window (dtype conversions/contiguous) — audit and remove.
- Contiguous latent cache for single-user decode: **+10.8% measured** on dense decode
  (`GLM_LATENT_CONTIG_CACHE`, `GLM/HANDOVER_dense_decode_llamacpp_gap.md`); revisit under the
  current sparse stack.
- SM86 GEMV tuning: `exl3_gemv_kernel` runs **51 µs/call on 3090 vs 16 µs on Pro** (nsys); the
  3090s host 17 layers (~22% of the decode chain). BitBLAS is the reference point
  (`GLM/WEB_search_answer.md`).

---

## B. Prefill ideas (now 1182.5 tok/s, pipeline bounded by 3090 stages)

### B1. Raise 3090/4090 power limits — zero code, same-day A/B

- **Evidence:** all cards deliberately capped: 3090s at **220 W (default 390–420)**, 4090 at
  270 W (default 450). The bounding pipeline stages are compute-bound 3090 MoE GEMMs
  (`exl3_moe_kernel` 34–52 ms/layer-chunk vs 11 ms on a Pro; 3090s 46–61% busy in nsys while
  the 5090 idles at 17%).
- **First step:** `sudo nvidia-smi -i <3090 ids> -pl 300` (and 4090 → 350), rerun the 16k
  fast-iterate benchmark, watch temps/PSU. User decision — transient budget is roughly +320 W.
- **Expected gain:** +10–20% prefill (clock-proportional on the bounding stages); decode
  unchanged (decode is launch-bound, not clock-bound).

### B2. Faster MoE prefill on SM86/SM89

- **Evidence:** same as B1 — the 3–5× per-layer gap vs the Pros is mostly `exl3_moe_kernel` and
  fallback attention volumes (`Kernel2`, `ampere_s1688gemm_fp16`).
- **Ideas:** int8/TF32 paths for the MoE GEMM on SM86 (`GLM_F9_NONSM120_TF32` covers some fp32
  matmuls already); repack experts into a FlashInfer/marlin-style layout for prefill only;
  check whether `EXL3_INT8_GEMV`-style quantized-activation tricks extend to the batched case.
- **Expected gain:** every ms/layer-chunk shaved off the worst 3090 stage is ~pure pipeline
  throughput until the ~810 ms/chunk Pro stage becomes the bound (≈ +15% more prefill from
  where v4 sits).

### B3. Chunk-size sweep — cheap experiment

- **Evidence:** pipeline TTFT ≈ fill + (chunks−1) × max_stage. Smaller chunks shrink the
  pipeline quantum and fill bubble but lose GEMM efficiency; never swept on the 8-GPU 3.0bpw
  config (2048 inherited from the 5-GPU config).
- **First step:** A/B `--max_chunk 1024 / 1536 / 3072` at 16k on the balanced placement.
- **Expected gain:** unknown, possibly ±5–10%. One session, zero code.

### B4. cuda:5 outlier investigation — possibly free

- **Evidence:** the two region profiles and nsys agree cuda:5 (phys3) is the slowest 3090 per
  layer (231 vs 151–197 ms/layer-chunk; `exl3_moe_kernel` 51.8 vs 33.6 ms/call on the identical
  card at cuda:4). Same power cap, so suspect thermals/clock residency or host-side placement.
- **First step:** log `nvidia-smi dmon` clocks/temps during a prefill; compare cuda:5 vs cuda:4.
  If thermal: fan curve/reseat. If intrinsic: shift one layer from cuda:5's stage to cuda:7
  (which has slack) in the YAML.

### B5. (Speculative) idle-5090 attention offload for 3090 layers

- **Evidence:** the 5090 is only 17% busy during prefill (capacity-capped at 7 layers, can't
  take more *weights*) while 3090 stages saturate; a large share of 3090 stage time is fallback
  attention, which needs activations + that layer's latent cache (~18 MB at 16k), not the 3.5 GiB
  weights.
- **Idea:** keep LS ownership but ship `pf_attn` for 3090-hosted layers to the 5090
  (compute-follows-cache variant: mirror those layers' latent cache on the 5090).
- **Cost model to validate first:** 25 MB activations each way per layer-chunk over PCIe
  (~3–6 ms) vs the 3090 attention time actually saved — needs a per-region per-device prefill
  profile of `pf_attn` on the 3090s before any implementation.
- **Kill if:** 3090 `pf_attn` < ~30 ms/layer-chunk (transfer would eat the win) — this is the
  one "scheduling-topology" idea left alive; treat as last on the list.

---

## C. Structural (helps both phases)

### C1. Mixed-bpw quant to shrink the 24 GB-card tail

- **Evidence:** the 2.25bpw model on 5 fast GPUs does 1399/27.3 — a lighter tail moves layers
  onto SM120 cards and off the slow stages. The uncommitted `allocation.py` change
  (`GLM_FORCE_BPW_GROUPS=<bpw>:<classes>`, classes attn/shared/dense/moe) already enables
  per-class bitrate control at quant time.
- **Idea:** ~2.6–2.8 bpw-effective MoE with 6–8 bpw attention/shared/dense; re-derive the
  placement with the §3b stage-balance method; KLD-gate quality vs the 3.0bpw quant
  (`compute_weight_kld.py` / `model_diff` flow exists).
- **Expected gain:** meaningful for both phases; cost is a multi-hour requant + quality gate.

### C2. Cache VRAM for the 512k–1M context goal (sequenced with placement)

- **C2a. Stop allocating dead `v` in latent mode:** `CacheLayer_fp16` allocates k *and* v
  (2304 B/tok/layer) but the latent path reads only k (`mla.py:523`). Halves cache VRAM, zero
  quality risk. Max context on current placement: ~190k → ~380k.
- **C2b. Quantized latent cache:** `CacheLayer_quant` (2–8 bit) exists but is unvalidated for
  the 576-dim MLA latent; SGLang ships fp8+inline-group-scale for this exact tensor (layout b12x
  already understands — `GLM/FINDINGS_ktransformers_sglang_dsa_mla.md` §2b). q8 first, KLD gate.
  With C2a+C2b, 512k fits (~32 GB incl. indexer cache); 1M needs q4-class latent quality.
- **C2c. Indexer cost at long context:** `idx.score` grows linearly (2.4 ms/tok @64k → ~20
  projected @512k); `GLM_IDX_AMORTIZE` exists — profile before assuming 512k decode is usable.
- Keep **two placement presets**: throughput (current v4) and long-context (same stage-balance
  method with per-device cache bytes in the capacity model; expect to give back part of the
  +14.6% prefill).

---

## D. Explicit anti-goals (measured dead ends — do not reopen without new hardware)

1. TP in any form (pure TP8 14.2 tok/s, head-aligned TP8 degenerate, TP2+LS 17.8–18.0 and/or
   degenerate) — decode is launch-bound and flat per-layer across cards; TP prefill all-reduce
   volume scales with tokens over PCIe.
2. Expert-parallel spill / full EP — router coverage too flat (top-64/256 ≈ 75%); PCIe
   all-to-all dominates.
3. CPU MoE offload — 125 GB RAM < 207 GiB routed experts; host DRAM ~9× slower than a 3090.
4. Graphing gather-decode attention alone (Idea 3, killed: 100% kernel-bound) and torch-level
   union-gather prefill (Idea 1, killed: gather already L2-cached).

---

## Suggested order of attack

| # | item | code? | expected | one-liner gate |
|---|---|---|---:|---|
| 1 | A1 MTP TV-extend on 3.0bpw | none | +10% decode | e2e 16k ≥ 25 tok/s coherent |
| 2 | B1 power-limit A/B | none | +10–20% prefill | 16k fast-iterate, temps stable |
| 3 | B3 chunk-size sweep | none | ±5–10% prefill | best of 1024/1536/3072 |
| 4 | B4 cuda:5 outlier | none/YAML | free prefill | dmon clocks parity |
| 5 | A2 TV-graph fix | debug | +30–50% decode | window ≤25 ms AND acceptance parity AND e2e no crash |
| 6 | A3 launch reduction | medium | +10–20% decode | launch census first |
| 7 | C2a dead-V cache fix | small | context 2× | 16k regression-free |
| 8 | A4/A5 kernel fusion backlog | medium | +5–15% decode | per-region A/B |
| 9 | B2 SM86 MoE prefill kernel | high | +10–15% prefill | worst-stage ms/chunk |
| 10 | C1 mixed-bpw requant | quant run | both phases | KLD + 16k benchmark |
| 11 | C2b quantized latent cache | medium | 512k context | KLD + long-ctx smoke |
| 12 | B5 5090 attention offload | high/speculative | prefill | profile pf_attn on 3090 first |
