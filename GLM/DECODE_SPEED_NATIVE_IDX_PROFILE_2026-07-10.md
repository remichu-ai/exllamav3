# Decode speed after native IndexCache schedule: profile + recovery ideas (2026-07-10)

**Context.** Commit `481592c` removed the ExLlama-only cross-token
`GLM_IDX_AMORTIZE` reuse and mirrors the native HF/SGLang/vLLM IndexCache
schedule: every full-indexer layer computes a fresh top-k for the current
token; only same-token shared-indexer layers reuse it. This is the correct
semantics and is not up for reversal. The faithful eager 32k benchmark dropped
to `20.57` decode tok/s (log `glm-native-indexcache-32k-20260710.log`). This
doc profiles where that time actually goes (no MTP) and identifies recovery
levers that do NOT reintroduce stale cross-token selection.

All runs: `GLM-5.2-exl3-2.25bpw-idx6.0`, 5-GPU F7 tensor-p placement
(`27/32/9/8/2` on PRO6000/PRO6000/5090/4090/3090), 32k prompt, production
sparse gather env, `GLM_DECODE_SEGMENT_GRAPH=0` (eager), 47 timed decode
tokens. Profiler: `GLM/profile_sparse_decode.py` (`GLM_PROFILE_REGIONS=1`
cuda-event regions; an "ALL regions" dump was added to the script this
session). Region absolute times carry event overhead — compare shares and
deltas between profile runs, not against clean-bench wall times.

## Profile: production eager env (exact env of the 20.57 benchmark)

Log: `GLM/logs/glm_profile_native_idx_32k_20260710.log` (profiled tok/s 15.62,
wall 64.0 ms/tok under profiling).

| bucket | ms/tok | share of tb_forward (63.1) | notes |
|---|---:|---:|---|
| `pf_idx` (DSA indexer, 21 full layers/tok) | 14.55 | 23% | the cost the amortization removal exposed |
| `lat_proj` (MLA latent projections) | 15.00 | 24% | q_a/q_b/q_abs/kv_a/norms/rope, 78 layers |
| `tb_mlp` (MoE) | 10.23 | 16% | route + fused bsz1 experts |
| `pf_attn`+`pf_vdec`+`pf_oproj` | 9.49 | 15% | gathered attention (k_sel=2048) |
| `lat_cache` | 3.84 | 6% | latent cache append/read |
| unattributed inside `tb_forward` | ~9 | ~14% | host dispatch bubbles, x-device hops, the `latent[sel]` gather (unwrapped) |

`pf_idx` breakdown (987 calls = 21 full-indexer layers x 47 tok):

| region | ms/tok | us/call | what |
|---|---:|---:|---|
| `idx.topk` | 4.90 | 232 | **`ext.glm_idx_topk` custom kernel — see finding 1** |
| `idx.wp` | 1.85 | 88 | weights_proj GEMV + einsum (eager) |
| `idx.proj` | 1.71 | 81 | wq_b/wk/k_norm GEMVs (eager) |
| `idx.rope` | 1.56 | 74 | eager rope on q/k |
| `idx.cossin` | 1.38 | 66 | cos/sin recomputed per layer per token |
| `idx.score` | 1.13 | 54 | eager fp32 einsum score (see finding 2) |
| `idx.cat` | 0.31 | 15 | indexer K-cache append |

## Finding 1 — `GLM_IDX_TOPK_KERNEL=1` is a large self-inflicted eager cost

The production env carries `GLM_IDX_TOPK_KERNEL=1` (a leftover from the
Phase-C TV/segment-graph work, where a graph-safe top-k is mandatory).
`ext.glm_idx_topk`'s select pass is a 32-bit-serial radix select launched as
**one 256-thread block per row** (`glm_idx.cu`: `<<<rows, 256>>>`); at decode
`rows=1`, so one SM scans all T scores 32 times. Microbench (3090, rows=1,
k=2048):

| T | `glm_idx_topk` | `torch.topk` |
|---:|---:|---:|
| 16384 | 141 us | 98 us |
| 32768 | 611 us | 69 us |
| 65536 | 1369 us | 68 us |

The kernel is linear in T while `torch.topk` is flat, so the penalty grows
with exactly the long contexts the sparse stack targets (21 full layers x
~1.3 ms = ~27 ms/tok at 64k — more than the entire rest of the model).
Membership parity with `torch.topk` verified (set match 1.0).

**Fix (env):** drop `GLM_IDX_TOPK_KERNEL=1` from eager configs.
**Fix (code, better):** in `mla.py` `use_topk_kernel`, honor the env flag only
when `self._segment_graph_active` or capture is in progress, so eager decode
always takes `torch.topk` and graphed paths keep the graph-safe kernel.
**A/B (this session):** see results table below.

## Finding 2 — indexer prefix graph helps; the custom score kernel does not

Profile with `GLM_IDX_DECODE_GRAPH=1` (score kernel+graph active), log
`GLM/logs/glm_profile_native_idx_graph_32k_20260710.log`: `tb_forward`
63.12 -> 57.20 ms/tok, `pf_idx` 14.55 -> 10.36. The prefix graph folds
`idx.cossin`+`idx.proj`+`idx.rope`+`idx.wp` (~6.5 ms/tok eager) into one
replay (~1.3 ms/tok). BUT `idx.score` went 1.13 -> 2.78 ms/tok: the
`glm_idx_score` kernel (132 us/call) is ~2.4x slower than the eager fp32
einsum it replaces at T=32k on these GPUs (it launches `max_tokens` blocks
regardless of T and re-touches the whole preallocated buffer). And
`GLM_IDX_SCORE_KERNEL=1` without `GLM_IDX_DECODE_GRAPH=1` is silently inert
(`score_kernel = graphed and ...`), which is what the production env has been
doing — the flags were on but the kernel never ran.

**Proposed eager combo:** `GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=0
GLM_IDX_TOPK_KERNEL=0` — graphed prefix, eager einsum score (uses the graph's
`wp` output), eager `torch.topk`.

## A/B results (32k, production command; log `GLM/logs/glm_native_idx_ab_topk_20260710.log`)

| config | decode tok/s (runs) | prefill | quality |
|---|---|---|---|
| production eager (baseline, prior session) | 20.57 | 1526 | coherent, unique=40 max_run=1 |
| + `GLM_IDX_DECODE_GRAPH=1` only (topk+score kernels still on) | 19.68 | 1528 | coherent, unique=41 max_run=1 |
| A: `GLM_IDX_TOPK_KERNEL=0` only | 19.03, 22.71 | 1439, 1436 | run1 clean; run2 `max_run=18` (pre-existing flaky corruption class, not selection: kernel/torch membership parity is 1.0) |
| **B: `GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=0 GLM_IDX_SCORE_GRAPH=0 GLM_IDX_TOPK_KERNEL=0`** | **21.45, 25.67** | 1519, 1516 | both `max_run=1`, coherent |

Run-to-run variance on this config is large (the AM4 recheck measured
20.71/24.86/22.51 on three identical runs), so single runs under ~10% delta
are not conclusive. Config B is the only variant with BOTH runs above the
baseline, its median (23.6) is **+15%** over 20.57, and the direction matches
the region-profile attribution (prefix graph −4.2 ms/tok, torch.topk
−4 ms/tok, eager einsum score −1.7 ms/tok vs the score kernel). Note config
A's two runs also had ~6% slower PREFILL than every other run on an identical
prefill path — whole-run machine-state drift, which is why medians and
profiles, not single benches, should gate promotion.

## Further ideas / follow-up status

1. **Fast graph-safe top-k kernel — ATTEMPTED AND REVERTED 2026-07-10.** Four
   MSD radix-256 passes with a multi-block grid reached 42.36 / 39.37 / 35.74
   us at T=16k/32k/64k on the same 3090, versus 141 / 611 / 1369 us. Exact
   random-set parity, tied-score validity, and changing-input CUDA graph replay
   passed. However, the 32k full-model segmented-graph gate reached 29.98
   tok/s but duplicated phrases (`unique=30 max_run=2`). Adding deterministic
   score-descending order cost ~47 us (still 7x faster than original at 32k)
   and changed the branch, but the final 29.10 tok/s run still duplicated
   phrases. Per the mandatory quality gate, both variants were rejected and
   the original extension API/kernel restored. See `GLM/experiment_result.md`.
2. **Faster `glm_idx_score` decode kernel**: launch T-proportional blocks via
   the device-T indirection (grid sized to max but early-exit whole blocks is
   already the pattern — the cost suggests occupancy/ILP problems; profile with
   ncu). Only worth it if the seg-graph path needs it; eager einsum is fine.
3. **Share per-token cos/sin across full-indexer layers** (eager path only):
   `idx.cossin` is position-only, recomputed 21x/tok (1.4 ms/tok in profile
   terms). One per-device per-token cache would remove ~90% of it where the
   prefix graph is not active.
4. **Wrap the `latent[sel]` gather and x-device hops in regions** to shrink
   the ~9 ms/tok unattributed bucket before chasing it.
5. **Structural (tracked elsewhere):** eager decode remains host-dispatch
   bound (`lat_proj` = 7 GEMV/norm launches x 78 layers); the real fix is the
   sparse-safe segment graph (device-scalar protocol,
   `GLM/PROPOSAL_DECODE_NO_MTP_2026-07-10.md`) — with the native schedule the
   graph replays the indexer fresh per token, so it is semantically identical
   to SGLang/vLLM and needs no host amortization.

## Conclusion / recommendation

The native (correct) indexer schedule does not have to cost what the 20.57
benchmark suggested. Most of the regression is recoverable inside the correct
semantics:

1. **Validated eager 32k fallback config** (third confirmation completed after
   code hardening):
   `GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=0 GLM_IDX_SCORE_GRAPH=0
   GLM_IDX_TOPK_KERNEL=0` — the original two runs measured 21.45/25.67; a
   third post-hardening run measured 21.25 with 1548.1 prefill tok/s / 21.166s
   TTFT and coherent `max_run=1` generation. All three are clean; median decode
   is 21.45 (+4.3% vs the faithful 20.57 reference), with large machine
   variance. This changes nothing about selection semantics: fresh top-k per
   token per full-indexer layer. The code hardening makes the explicit
   `GLM_IDX_TOPK_KERNEL=0` unnecessary for ordinary eager execution, but keep
   it in documented eager commands for clarity. This is an eager fallback,
   not a replacement for the production segmented-graph path.
2. **Code hardening — IMPLEMENTED 2026-07-10:** `use_topk_kernel` is now gated
   on active segment/prefill graph state or current-stream capture instead of
   the bare env flag, so ordinary eager execution cannot pay the 32-pass
   single-block kernel by accident. A possible follow-up is to make
   `GLM_IDX_SCORE_KERNEL` warn (or noop loudly) when `GLM_IDX_DECODE_GRAPH`
   is off, since that combination silently does nothing.
3. **Kernel work with lasting value:** the radix experiment proves the old
   graph-safe selector's serialization can be removed, but set parity alone is
   not a sufficient correctness gate for this numerically sensitive model.
   Any retry needs full-attention-boundary equivalence and coherent 32k
   generation from the start; do not restore the rejected kernel as-is.

## Addendum — heterogeneous ready-kernel survey and next-session plan

A local source survey found a better retry strategy than writing another
unproven universal radix kernel. The pinned `27/32/9/8/2` F7 placement executes
19 of the 21 full-indexer top-k calls on SM120 GPUs, two on the SM89 4090, and
none on the SM86 3090. Segment graphs are already per-device and per-length
bucket, so the selector can be specialized without changing model semantics.

Decision for the next implementation session:

- first test b12x `run_row_topk` on SM120 with caller-owned outputs and live
  device lengths;
- keep the current extension as the initial SM89/SM86 rollback;
- after the SM120 gate, port/benchmark vLLM persistent top-k as the portable
  long-row/tail candidate;
- do not enable the current b12x persistent path unchanged until its inter-CTA
  state initialization is made graph-safe;
- do not use FlashInfer's current graph-safe mode: it requires 128 KiB shared
  memory while every GPU in this rig exposes about 100 KiB.

Full design and handover:

- `GLM/HETEROGENEOUS_INDEXER_TOPK_BACKENDS_2026-07-10.md`
- `GLM/HANDOVER_HETEROGENEOUS_INDEXER_TOPK_2026-07-10.md`
