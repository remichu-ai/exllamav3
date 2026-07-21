# GLM-5.2 3.0bpw MUL1 @ 64k — fresh decode profile + remaining speed levers (2026-07-11 afternoon)

**Question answered:** is there any way to speed up decode further at 64k context?
**Answer:** yes — but not with another eager micro-kernel. The profile confirms there is
no dominant kernel left. The remaining time is (1) ~10 ms/tok of host launch/dispatch tax
that only the outer decode segment graph removes, (2) ~2.5–3 ms/tok of *machine state*
(power caps / clock residency — today's runs are 12% slower than last night's on identical
code), and (3) three independent ~1–2 ms bandwidth/placement trims. Ranked plan in §4.

**Final outcome (21:15-22:24 +08): R1 and R2 placement PROMOTED; R3 KILLED.** After the power configuration was
handled externally, a current-code same-session A/B measured eager **1641.6 prefill /
20.55 decode tok/s** versus corrected outer graph **1660.3 / 28.42** with coherent
generation: **+38.3% decode**. The first contiguous-cache graph attempt exposed a real
growing-length bug: capture froze the gather source at `[:L]`, then replay selected the
new row `L` and OOBed. The fix reuses the existing fixed-capacity graph bucket for the
contiguous gather source. A 259-token natural-text run passed at 1555.6 / 26.99 with
`unique=123`, `max_run=1`; five fresh post-fix processes completed without CUDA/OOB or
corruption. `GLM/run_3bpw_64k_baseline.sh` now enables the promoted graph stack; use
`GLM/run_3bpw_64k_eager.sh` to roll back.

R2 runtime support now permits an LS segment other than the tail to own final norm +
lm_head. The exact 64k A/B measured tail/cuda:7 **1659.0 prefill / 28.36 decode**
versus cuda:0 **1651.6 / 28.69**, with an identical coherent token stream. The move
saved about **0.41 ms/token**, below the original 0.5 ms automatic promotion gate. Meo
explicitly chose to bank the measured positive win, so cuda:0 epilog ownership is now
the production YAML. Roll back with
`GLM/glm5_2_placement_8gpu_3bpw_64k_epilog_cuda7.yaml`.

R3's offline E4M3 probe was decisively negative. A graph-captured per-row-scale
dequantizing GEMV was slightly slower in aggregate than FP16 BMM on SM120/SM89 and
dramatically slower on SM86, where FP8 conversion is software-emulated. A follow-up
INT8 pivot fixed the SM86 conversion pathology and improved local error, but the
combined q_abs+vdec pair still lost on SM120/SM89 and saved only `4.23 us/layer` on
SM86. Even a best measured hybrid using INT8 only for vdec projects to about `0.20
ms/token` on the exact placement, below the 0.6 ms continuation gate. Both experimental
kernels were removed without a 64k model run. Do not retry compressed absorption
storage without a materially faster DP4A/MMA design and a new operation-level estimate.

**Task status:**

- **R0 power configuration: COMPLETE** — handled by the user.
- **R1 outer decode segment graph: COMPLETE and PROMOTED** — fixed, quality-gated,
  corruption-gated, and enabled by the production 3bpw/64k runner.
- **R2 epilog/lm_head placement: COMPLETE and PROMOTED by user decision** — runtime
  support is validated and the measured 0.41 ms/token positive gain is banked. The proposed sampling
  half was based on a stale premise: greedy argmax already executes on the logits GPU;
  only the token ID is copied to CPU for generator bookkeeping, and GLM embeddings are
  CPU-resident.
- **R3 compressed absorption weights: COMPLETE, KILLED** — FP8 was net negative and
  unusable on SM86; INT8 fixed compatibility but remained far below the speed gate.
- **R4 3090 expert-GEMV profile: BACKLOG** — measure first and pursue only with
  new profiling evidence.

**Model/config:** `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`,
exact promoted 64k stack (`GLM/run_3bpw_64k_baseline.sh`): 8-GPU `26/24/6/5/4/4/4/5`
placement, contiguous latent mirror, packed indexer, `GLM_MLA_DECODE_BMM=1`,
sparse gather (`GLM_DSA_GATHER_MIN_CTX=32768` → gather active at 64k), torch.topk
captured selection, b12x+idx prefix graphs on, corrected outer segment graph on with
raw BC capture. 64k prompt,
greedy, 47 timed decode tokens, coherent (`unique=41 max_run=1`) on every run.

---

## 1. Fresh measurements (all this session, tip = `d4e36b3`)

| run | code | prefill tok/s | decode tok/s | log |
|---|---|---:|---:|---|
| baseline r1 | tip | 1569.4 | 21.25 | `GLM/logs/glm_3bpw_64k_baseline_20260711.log` |
| baseline r2 | tip | 1611.4 | 21.45 | `..._run2_20260711.log` |
| baseline r3 | tip | 1616.0 | **21.50** | `..._run3_20260711.log` |
| bisect A/B | `3790e6f` (RoPE fix, pre prompt-cache trio) | 1570.2 | 20.99 | `..._at3790e6f_20260711.log` |
| bisect A/B | `a488e52` (pre RoPE fix) | 1574.4 | 20.72 | `..._ata488e52_20260711.log` |
| region profile | tip, `GLM_PROFILE_REGIONS=1` | 1622.9 | 15.73 instrumented (63.56 ms/tok) | `..._regionprof_20260711.log` |
| powered eager control | current code | 1641.6 | 20.55 | `/home/remichu/logs/glm-3bpw-64k-r1-power-eager-20260711.log` |
| **R1 promoted graph** | fixed contig gather + captured top-k + raw BC | **1660.3** | **28.42** | `/home/remichu/logs/glm-3bpw-64k-r1-power-graph-contigfix-20260711.log` |
| R1 natural 256 | same, WikiText, 255 timed | 1555.6 | 26.99 | `/home/remichu/logs/glm-3bpw-64k-r1-graph-natural256-20260711.log` |

### Finding A — the 23.96→21.4 "regression" is machine state, not code

The pinned best (1590.8 / **23.96**, 01:39 +08 last night) does not reproduce this
afternoon: five runs spanning three code states (`a488e52` → `3790e6f` → tip) all land in
**20.7–21.5**. The interleaved-RoPE fix and the prompt-cache trio
(`5017b0b`/`6655eb2`/`d4e36b3`) are individually exonerated — tip is if anything the
fastest of the three states (the per-token `_indexer_write_paged` mirror that
`max_batch_size>1` now enables costs ≈ nothing measurable at bsz=1).

Supporting evidence for the ambient explanation: mid-run the 3090s sat at
**1095–1455 MHz SM** (vs ~1900 boost) at only 50–64 °C — i.e. power-cap behavior, not
thermal; every GPU is capped far below default:

| GPU | current PL | default PL |
|---|---:|---:|
| 2× RTX PRO 6000 | 480 W | 600 W |
| 4× RTX 3090 | **220 W** | 390–420 W |
| RTX 4090 | 270 W | 450 W |
| RTX 5090 (also drives the desktop: Chrome/VS Code gpu-process) | 435 W | 575 W |

Consequences: (1) treat ~21.5 as today's baseline and **only same-session A/Bs are
valid**; (2) there is a free ~2.5 ms/tok sitting in clock/power state — see R0.

---

## 2. Where a 64k decode token goes (region profile, tip)

CUDA-event regions (`GLM/profile_sparse_decode.py`, 31 profiled tokens). Instrumented
wall 63.56 ms/tok vs same-session clean wall 46.6 ms/tok → deflator 0.734 (matches the
documented ≈0.73). "Clean est" = instrumented × 0.734.

| bucket | instr ms/tok | clean est | notes |
|---|---:|---:|---|
| `lat_proj` (78 layers: q_a/q_b/q_abs/kv_a/norms/rope) | 16.13 | **11.8** | biggest single sub-item is `lat.rope` 3.36 → 2.5; `q_abs` 2.54 → 1.9 |
| MoE (`tb_mlp` + norm) | 13.99 | **10.3** | leaf kernels only 8.98 instr (experts 3.34, shared 3.28, route 1.77, combine 0.59); ~4 ms envelope is glue/host inside the region |
| gathered attention (`pf_attn`+`pf_vdec`+`pf_oproj`) | 10.12 | **7.4** | k_sel=2048, context-independent |
| DSA indexer (`pf_idx`, 21 full layers) | 7.86 | **5.8** | topk 1.67, wp 1.60, proj 1.25, score 1.17, cat 0.24 (+~1.9 glue) |
| `lat_cache` | 1.93 | 1.4 | contig mirror, fine |
| **unattributed host/glue** (wall − regions) | 13.52 | **~9.9** | launch/dispatch bubbles, x-device hops, sampling epilog |
| **total** | 63.56 | 46.6 | |

Cross-check: the per-device leaf-kernel sum is 35.2 instr ≈ **25.8 ms/tok clean device
busy** — squarely inside the strategy review's ~24–27 ms bandwidth-floor estimate. This
profile independently reconfirms the review's accounting at 64k on the exact 3.0bpw
promoted stack: **no single kernel is left to win; the wall is ~10 ms host tax +
~26 ms of bandwidth-bound device time.**

### Finding B — the launch tax is visible, parked on segment 0

Per-device, per-layer region costs are uniform across all 8 GPUs *except* cuda:0
(first segment, 26 layers): `moe.expert_fused_bsz1` **112 µs/layer vs 15 µs/layer on the
identical cuda:1**, `pf_oproj` 61 vs 23 µs/layer — ~3.2 ms/tok of excess that exists
nowhere else. Interpretation: at token start the host and device-0 start together, so
every host launch gap lands as device idle inside cuda:0's regions; by the time execution
reaches cuda:1 the host has queued ahead and regions show pure kernel time
(`tb_forward`/call is ~0.79 ms on both Pros). This is the host tax made visible, and it is
exactly what an outer segment graph deletes. (A per-layer event dump on cuda:0 would
separate any residual real stall from the bubble; only worth doing if E1 fails.)

---

## 3. What the reference stacks say (sglang / vLLM / sgl-kernel under `~/minimaxm3/`)

Mined for the specific open blockers, not generalities:

1. **torch.topk inside CUDA graphs is the reference design, not a gamble.** sglang's DSA
   top-k contract (`sglang/.../attention/dsa/dsa_topk_backend.py::_topk_unfused`) is
   literally: mask scores outside `[row_start, row_start+length)` to −inf on a
   fixed-shape buffer → `torch.topk` → int32 indices with **−1 padding** for invalid
   rows; the flashinfer variant passes `dsa_graph_safe=True`. This is the same shape as
   the proposed E1 selection repair (`mla.py:3772` `graph_requires_custom_topk` relax).
2. **A ready radix-256 fallback kernel now exists with the smem objection fixed.**
   `sgl-kernel/csrc/elementwise/topk.cu` (`fast_topk_v2`, adapted from tilelang's
   deepseek_v32 selector, "fix the potential illegal memory access") was explicitly
   reduced **128 KB → 32 KB smem** for occupancy. Pure CUDA, no arch guards, one
   1024-thread block per row, k=2048 hardcoded, −1 padding, graph-safe. This is the
   "radix-256 top-k backlog item" already written and battle-tested — port it only if
   torch.topk-in-capture disappoints.
3. **vLLM sanctions the same fallback tier on SM120.** Its decode top-k explicitly
   excludes `cooperative_topk` on capability family 120 and routes to `persistent_topk`
   (multi-CTA radix, 1 MB workspace) — matching our b12x-oneshot experience that
   cluster/cooperative tricks don't pay on these parts.
4. **Absorbed-MLA bmm in FP8 has precedent.** sglang requantizes `kv_b_proj` (the
   absorption weights w_kc/w_vc) to FP8 per-tensor for `bmm_fp8` / DeepGEMM blockwise
   (`deepseek_common/deepseek_weight_loader.py`, NOTE(HandH1998)) — accepting the same
   accuracy trade the N-C lever proposes for `wk_b`/`wv_b`.
5. **Indexer scoring in FP8 with a quantized indexer K-cache** is how both stacks run
   (vLLM `fp8_fp4_paged_mqa_logits` + fused q-rope-quant). On our rig the whole
   score+topk block is only ~2 ms clean, so this is a parked idea, not a lever.

---

## 4. Ranked answer: how to get decode faster at 64k

Priced against today's 46.6 ms/tok (21.5 tok/s) baseline. R0–R4 stack.

### R0 — Recover the machine-state ~2.5 ms/tok (free, no code)
Raise/restore power limits (or lock clocks, `nvidia-smi -lgc`) on the four 3090s +
4090 for decode sessions, and re-measure at night-equivalent state. Decode is
segment-serial — at any instant only 1–2 GPUs draw meaningful power, so a higher PL for
decode-heavy serving does not multiply worst-case rig draw the way prefill does (prefill
pipelines overlap devices; keep caps there if PSU-bound). **Needs root + a PSU-budget
decision, so left to user.** Expected: back to ~24 tok/s before any code change; also
makes every future A/B trustworthy. Cheap check: one baseline run after
`sudo nvidia-smi -i <3090s,4090> -pl <default>`.

### R1 — E1: outer decode segment graph with torch.topk inside capture — PROMOTED (+38.3%)

**Status: promoted for the dedicated 3.0bpw/64k runner.**
`GLM_IDX_TOPK_CAPTURE_TORCH` exists in `mla.py`: when the outer
segment graph is active it routes selection to fixed-shape `torch.topk` over the stable
`[1, W]` −inf-masked bucket instead of the custom kernel (which
`graph_requires_custom_topk` otherwise forces under capture). The comment in code states
the remaining condition verbatim: *"Keep this opt-in until the full sparse quality gate
passes."* The graph-side contig fixed-slice read (`_latent_contig_cache[:W]`,
address-stable, capture-safe T staging) now also feeds sparse gather. Previously, gather
captured the exact `[:L]` view and OOBed as soon as replay selected the newly appended
row.

Why this specific repair should fix the 32k+ R2 quality failure (review §N-A): both prior
failure mechanisms — unordered atomic output of `glm_idx_topk_fill_kernel` and
occasionally-garbage indices under multi-segment replay — are impossible by construction
with `torch.topk`: deterministic, score-descending, and every returned index has a finite
(non-masked) score hence < T. sglang ships exactly this shape in production (§3.1).

**Run matrix (one session, exact 64k runner, all legs same-session per Finding A):**
1. **Leg 0 — capture smoke (5 min):** mini-4layer harness or 4k run with
   `GLM_DECODE_SEGMENT_GRAPH=1 GLM_IDX_TOPK_CAPTURE_TORCH=1`; confirm capture succeeds
   (no "operation not permitted during capture" from cub) and replay counters advance.
2. **Leg 1 — paged cache (known-coherent at 32k):**
   `GLM_DECODE_SEGMENT_GRAPH=1 GLM_IDX_TOPK_CAPTURE_TORCH=1
   GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0` on `run_3bpw_64k_baseline.sh`.
   To remove the known kernel-choice confounder, run BOTH arms (graph on/off) with
   `EXL_BSM_DISABLE_BC=1` (`block_sparse_mlp.py:1479`) if the non-BC bsz1 path captures;
   otherwise leave BC on both arms and note `run_bsz1_capture` (line 1485) is the
   graph-arm MoE path.
3. **Leg 2 — winner + contig-bucket gather:** re-enable
   `GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1`, keep `GLM_DSA_GATHER_BOUNDS_CHECK=1`, and add the
   `(sel >= T).any()` invariant probe from `HANDOVER_FLAKY_DECODE_CORRUPTION_2026-07-10.md`
   as a cheap tripwire (valid-by-construction indices make the raw gather safe now).
4. **Gates on any winner:** decode tok/s + R2 teacher-NLL vs the predeclared eager fixture
   (threshold +0.05 nat — do NOT gate on single generations; identical eager 64k reruns
   diverge logitΔ~2.6), 256-token generation stats (unique/max_run), capture/replay
   counters, then the **5× fresh-process corruption gate** (the `!!!!` class is
   timing-sensitive). Log `EXL3_GEMV_BSZ1` explicitly.

**Expected:** 28–31 tok/s at today's ambient (~31–33 with R0). Prior seggraph wins:
+16.4% (16k A/B), +14.5% (no-5090 full model), +11.2% (32k gather).
**Kill:** R2 NLL > +0.05 nat with both confounders removed (torch.topk selection AND BC
parity) ⇒ graph line dead for 32k+; cap non-MTP at eager ceiling ~27–28 (R0+R2+R3+R4 only).
**Fallbacks if `torch.topk` itself refuses capture** (unlikely — fixed shape, cub radix
select, no host sync): port `fast_topk_v2` from
`~/minimaxm3/sglang/sgl-kernel/csrc/elementwise/topk.cu` (self-contained, k=2048
hardcoded = our k_sel, 32 KB smem, one 1024-thread block/row, −1 padding, no arch guards —
drop-in as a `glm_idx_topk` replacement); or vLLM `persistent_topk`
(`~/minimaxm3/vllm/csrc/`, 1 MB workspace, SM120-sanctioned §3.3).

### R2 — E2: epilog/lm_head move + on-device sampling feed — PLACEMENT PROMOTED

The segmented runtime now supports assigning final norm + lm_head to an explicit
non-final LS segment. Transformer layers still execute in topology order; the remote
epilog executes once after the tail and determines `model.output_device`. Existing
last-segment and TP behavior is unchanged. A project-environment topology suite passed
21/21 tests, including remote-epilog execution order, and the real model loaded at 64k
with `output_device=cuda:0`.

Same-session exact-placement A/B (`b4e3a30` + R2 changes, 65,536 prompt, cache 65,792,
chunk 2,048, 4 warm + 48 measured, production sparse outer-graph stack):

| epilog | prefill tok/s | TTFT | decode tok/s | ms/token | quality |
|---|---:|---:|---:|---:|---|
| cuda:7 RTX 3090 control | 1659.0 | 39.503 s | 28.36 | 35.26 | unique=41, max_run=1, coherent |
| cuda:0 RTX PRO 6000 | 1651.6 | 39.681 s | 28.69 | 34.86 | identical token stream |

Net: **+1.16% decode / about 0.41 ms saved**, with prefill **-0.45%** (noise). This
falls between the predeclared kill and automatic-promotion thresholds. Meo explicitly
chose to promote the positive measured win. Production
`GLM/glm5_2_placement_8gpu_3bpw_64k.yaml` now owns the epilog on cuda:0; use
`GLM/glm5_2_placement_8gpu_3bpw_64k_epilog_cuda7.yaml` through
`GLM_64K_PLACEMENT_YAML` to roll back. Log:
`/home/remichu/logs/glm-3bpw-64k-r2-epilog-ab-20260711.log`.

The sampling half is already partially present and was incorrectly described above:
`SS_Argmax` runs `torch.argmax` on the logits device. `Job.receive_sample` then copies
only the selected token ID to CPU because stop conditions, filters, page hashes, text
decoding, and sequence state are host-owned. GLM's `Embedding` is also deliberately
CPU-resident (`prefer_cpu`). Therefore there is no logits-D2H/host-argmax/H2D-token path
to replace. Removing the remaining synchronization would require speculative/asynchronous
host bookkeeping plus a GPU embedding replica, not a surgical sampler change; do not add
that without fresh profiling showing the host token boundary is still material after R1.

### R3 — N-C: quantize absorption weights wk_b/wv_b fp16 → fp8/int8 — KILLED

The einsums are proven bandwidth-bound (G4): `lat.q_abs` 1.9 + `pf_vdec` 2.0 ms clean are
dominated by reading 2.26 GB/tok of fp16 absorption weights; halving bytes ≈ 1–1.2 ms.
sglang ships the same trade with coarser (per-tensor!) scaling than proposed here (§3.4).

1. **Where:** `mla.py` — `self.wk_b`/`self.wv_b` are *derived at load* in
   `_ensure_absorbed()` (`mla.py:1267`; wk_b built at `mla.py:2361`, shapes
   `[H, qk_nope_head_dim, kv_lora_rank]` / `[H, v_head_dim, kv_lora_rank]` per
   `mla.py:569–570`). No requantization of the checkpoint needed; rollback is an env flag.
2. **Offline probe (half a day, decisive):** for one layer, build fp8_e4m3 +
   per-head-row scale copies; measure q_abs/vdec output parity (cosine, max-abs vs fp16)
   and microbench the bmm at the deployed shapes (`[64,1,192]×[64,192,512]` class) on one
   Pro (SM120), the 4090 (SM89), and one 3090 (SM86).
3. **Dispatch:** SM89/SM120 via `torch._scaled_mm` (or keep fp16 math and just store
   fp8 + dequant-in-registers in a small custom GEMV-style kernel — it's a bandwidth op,
   not an MMA op). SM86 (3090s) lacks fp8 MMA but the dequant-kernel route works there
   too; if skipped, shipping SM120+SM89-only still banks ~0.8 ms (3090s host only 17/78
   layers). Follow the existing `_f9_non_sm120_matmul_mode_for_device` per-arch dispatch
   pattern (used at `mla.py:3894`).
4. **Gate:** coherent 64k generation + teacher NLL within +0.02 nat; kill if decode gain
   < 0.6 ms. Absorption touches every token's attention output — gate seriously.

**Measured outcome (22:16-22:18 +08): kill before the full-model gate.** The available
Torch primitives do not implement batched FP8 matmul; `_scaled_mm` is 2-D only and the
deployed SM89 shape had no cuBLASLt algorithm. A custom graph-capturable kernel therefore
stored canonical `[H,O,I]` rows in E4M3 with one FP32 row scale and performed FP16-input,
FP32-accumulate dequant-in-register GEMV. Synthetic deployed-shape parity was bounded at
cosine `0.99965-0.99967` and relative RMSE `2.58-2.64%`.

Graph-embedded per-call results (`FP16 BMM - FP8 GEMV`, positive is a saving):

| device | q_abs `64x192->512` | vdec `64x512->256` | net/layer |
|---|---:|---:|---:|
| RTX PRO 6000 SM120 | `-1.435 us` | `+1.119 us` | **`-0.316 us`** |
| RTX 4090 SM89 | `-2.265 us` | `+1.164 us` | **`-1.101 us`** |
| RTX 3090 SM86 | `-12.224 us` | `-15.615 us` | **`-27.839 us`** |

The original bandwidth estimate over-attributed the profiled regions to weight reads:
captured FP16 BMM is already only 3-7 us/call on SM120/SM89, and SM86 software FP8
conversion reverses the byte saving. The candidate is nowhere near the `>=0.6 ms/token`
continuation gate, so no 64k/NLL run was justified. The kernel, runtime flag, and probe
were removed.

**INT8 follow-up prompted by the SM86 result:** ExLlamaV3's existing MUL1 INT8 GEMV
confirms the correct Ampere-compatible mechanism: quantize activations and use native
DP4A, optionally with a residual INT8 pass. It cannot be reused directly because it
consumes EXL3 trellis/codebook storage, while `wk_b/wv_b` are dense derived matrices.
A lower-overhead dense probe instead kept FP16 activations, quantized weights per row
to symmetric INT8, and used native int8-to-float FMA. This improved relative RMSE to
`0.67-0.75%` and removed the catastrophic SM86 E4M3 conversion cost, but did not clear
the performance gate:

| device | q_abs saving | vdec saving | net/layer |
|---|---:|---:|---:|
| RTX PRO 6000 SM120 | `-1.459 us` | `+1.101 us` | **`-0.358 us`** |
| RTX 4090 SM89 | `-2.297 us` | `+1.024 us` | **`-1.273 us`** |
| RTX 3090 SM86 | `-3.390 us` | `+7.622 us` | **`+4.232 us`** |

Using FP16 q_abs and only the winning INT8 vdec on all devices projects to roughly
`0.20 ms/token` across the production `50/6/5/17` Pro/5090/4090/3090 layer map. That
is an optimistic operation-level sum, still one third of the continuation threshold
and likely below end-to-end noise. A DP4A activation-quantized implementation may make
the 17 SM86 layers faster, but cannot plausibly recover the missing ~0.4 ms from the
already 3-7 us SM120/SM89 BMM calls. R3 is therefore closed; both experimental kernels
and probes were removed, leaving only the negative results and logs.

### R4 — N-D: 3090 expert-GEMV ncu look (~1–1.5 ms, effort high, measure-first)

The Pro/3090 per-call gap (28–30 µs vs 78–85 µs) exceeds the 1.79/0.94 TB/s bandwidth
ratio by ~1.5× — that residual is kernel fit, if it's real.
1. **Do R0 first** — at 220 W the "kernel fit" gap may partly be clock residency; ncu at
   throttled clocks will mislead.
2. **Measure:** `ncu --set full --kernel-name regex:exl3_gemv_mgemm` on a standalone
   expert microbench (clone `GLM/bench_b12x_decode.py` harness style) pinned to one 3090
   at production shapes (8-of-E routing, 3bpw trellis, bsz1). Decision rule: achieved
   DRAM throughput < ~75% of peak ⇒ there is ~1 ms to take (look at launch bounds,
   `__ldg`/16-byte vectorized trellis loads, per-CTA expert tiling, register pressure);
   ≥ 85% ⇒ **kill immediately** — it's already at line rate and only R0/placement can help.
3. Bit-parity is the only correctness gate (same math, better schedule).
4. Stacks fully with R1 (the graph replays whatever kernel is fastest).

### R5 — MTP line (the 40+ band): unchanged sequencing
E3 (sparse-verify rewind drift fix, 4k repro) → one eager 64k D2 acceptance probe →
graphed D2 window only on top of R1. Decision arithmetic in the strategy review §2–3
still holds. Kill if median T < 1.9 at 64k/3bpw.

### Parked / re-confirmed dead
Tiled/fused MLA attention, TF32/BF16 forcing, gather-vs-mask below 32k, EP/TP variants,
CPU offload, elementwise fusion — all measured dead previously; nothing in this profile
reopens them. New parked: indexer FP8 K-cache (§3.5, ~0.5 ms, below the noise floor
until R1 lands), dual-stream shared-expert overlap (only inside R1's graph, kill <0.4 ms),
`lat.rope` per-layer cos/sin (2.5 ms clean across 78 layers — subsumed by R1's capture;
not worth an eager fix given five prior eager non-wins).

---

## 5. Honest ceiling (unchanged, restated at today's ambient)

Bandwidth floor as placed ≈ 24–27 ms device-busy (measured 25.8). With R0+R1+R2(+R4):
**~29 tok/s measured non-MTP, perhaps ~30–31 if R4 lands**;
**~40–44 with MTP** if acceptance holds at 64k/3bpw. PCIe topology + 3bpw MoE bandwidth —
not kernels — remain the cap.

## 6. Repro

```bash
# promoted corrected outer graph
bash GLM/run_3bpw_64k_baseline.sh

# eager rollback / A-B control
bash GLM/run_3bpw_64k_eager.sh

# region profile (same env + GLM_PROFILE_REGIONS=1, contig mirror via env)
GLM_PROFILE_REGIONS=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 \
python GLM/profile_sparse_decode.py -m .../GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  -L 65536 --warm 6 --prof 32 --max_chunk 2048 \
  --reserve 4,4,1,0.5,0.5,0.5,0.5,0.5 \
  --placement_yaml GLM/glm5_2_placement_8gpu_3bpw_64k.yaml --tensor_p
```
Logs: `GLM/logs/glm_3bpw_64k_{baseline,baseline_run2,baseline_run3,regionprof,at3790e6f,ata488e52}_20260711.log`
