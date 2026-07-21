# Handover: FLAKY silent output corruption in the production 16k decode config

**Date:** 2026-07-10 (afternoon profiling session)
**Branch:** `glm5.2-mtp-allocator-fix` (no runtime code change involved; `exllamav3/` clean)
**Status:** **RESOLVED FOR PRODUCTION by shared-state rollback.** The exact low-level
shared-state x BSZ1 interaction remains unrooted; shared staging is diagnostic opt-in only.
**Severity:** production-correctness. The promoted default can emit degenerate output at full
speed with **no CUDA error, no assert, no log symptom** — only the generated text is wrong.

## What was observed

All runs used the exact production stack: model
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`,
`CUDA_VISIBLE_DEVICES=0,6,2,1,3,4,5`, placement
`GLM/glm5_2_placement_7gpu_no5090_2p25.yaml`, 16k prompt, cache 16640, segmented decode
graphs + shared segment state + contiguous latent cache, full 26-var sparse env
(see `GLM/run_gather16k_ab.sh`) **plus `EXL3_GEMV_BSZ1=1`**.

| run | config | decode tok/s | output |
|---|---|---:|---|
| ab2 leg A2 | mask+contig+BSZ1 (production) | 28.61 | **DEGENERATE: 51×`'!'`, unique=1** |
| ab3 leg A2-repeat | identical | 28.61 | perfect reference text, unique=41 |
| reference (segstate A/B, same day AM) | identical | 28.65 | coherent |
| N1 profile run (same day AM) | identical | 27.12 (nsys) | coherent |

Logs: `GLM/logs/glm_2p25_7gpu_gather16k_ab2_20260710.log` (the corrupt run),
`GLM/logs/glm_2p25_7gpu_gather16k_ab3_20260710.log` (the coherent repeat).

Corroborating same-session evidence pointing at occasionally-invalid selection indices:

- The (now-reverted) contig-gather experiment consumed DSA top-k indices as raw gather
  indices (`_latent_contig_cache[sel]`) and produced stray-`0\n` output once
  (`ab3` leg D) and `cudaErrorIllegalAddress` on the next identical run
  (`/home/remichu/logs/glm-gather16k-profile.log`). The mask path uses the same indices
  only to place `-inf` — garbage-tolerant, wrong-but-in-bounds — which would present
  exactly as silent bad text at full speed.
- The paged gather leg launders indices through the block table (also in-bounds), coherent
  in its single run — consistent with, but not proof of, the same mechanism.

## Important env fact discovered while reproducing

`EXL3_GEMV_BSZ1=1` **is part of the real production environment but is invisible in the
benchmark logs** (they echo only `GLM_*` vars). Without it decode drops to 25.71 tok/s
(mask+contig, coherent). Any future repro/bisect must set it explicitly; any A/B that
matches 28.6x tok/s implicitly had it.

## Non-hypotheses (ruled out today)

- Not deterministic in the config: identical leg was coherent on repeat.
- Not introduced by this session: `exllamav3/` had zero working-tree changes for the
  corrupt A2 run; the same stack was promoted earlier the same day (`fcea797`).
- Not the known ≥33k gather OOB: gather was disabled (`GLM_DSA_GATHER_MIN_CTX=32768`, L=16k).

## Leading hypotheses (unverified)

1. **Graph-safe top-k occasionally emits garbage indices** under segmented replay (race
   between the per-segment `glm_decode_state_set` scalar staging and the indexer
   score/top-k reading `T`/scores, or a stale score-bucket row) — unifies the `!!!!` run,
   the `0\n` run, and the gather IMA.
2. `EXL3_GEMV_BSZ1` mgemm-gr path capture interaction (its Graph param-patching machinery
   under the OUTER torch segment graph). Weakened by: both paged BSZ1 legs were coherent.
3. Capture-time race in shared segment state (`GLM_DECODE_SEGMENT_STATE_SHARED=1`,
   promoted today) — the corrupt run was all-`'!'` from the first token, which looks like
   capture-time state baked wrong, not gradual drift.

## Investigation plan (do this before more speed work)

1. **Rate estimation:** ~10 back-to-back short runs (16k prompt, n_meas 16 is enough; the
   corruption showed from token 1) of the exact production config. Record coherent/corrupt
   per run. Cheap: ~6 min/run.
2. **Bisect on the corrupt config**, 10 runs each arm, in this order:
   `EXL3_GEMV_BSZ1=0` → `GLM_DECODE_SEGMENT_STATE_SHARED=0` →
   `GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0` → `GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=0` (eager).
3. **Cheap invariant probe for hypothesis 1:** an env-gated eager check after each decode
   token that asserts `0 <= sel < T` on every layer's published top-k (indices are already
   on device; a `(sel >= T).any()` reduction per token is ~free) — if it ever fires on a
   coherent-looking run, the index-garbage mechanism is confirmed without waiting for a
   corrupt generation.
4. Only then root-cause the winning arm (capture-order audit of state staging vs indexer
   reads, or the mgemm-gr capture path).

## Related records

- `GLM/PROPOSAL_DECODE_NO_MTP_2026-07-10.md` § "G1 FINAL VERDICT" and "Revised sequencing"
  (this bug is G0 there).
- `GLM/experiment_result.md` 2026-07-10 09:45 entry.
- Rollbacks if a bisect arm implicates a promoted default: `GLM_DECODE_SEGMENT_STATE_SHARED=0`
  (shared staging), `GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0` (contig mirror is opt-in anyway).

## Resolution (2026-07-10 10:41 +08)

The production default now uses legacy per-layer segment state staging again.
`GLM_DECODE_SEGMENT_STATE_SHARED=1` is an explicit experimental opt-in. The change keeps
segmented decode graphs and `EXL3_GEMV_BSZ1=1` enabled.

Controlled fresh-process results on the exact 7-GPU 16k config:

| arm (5 runs each) | median prefill / TTFT | median decode | result |
|---|---:|---:|---|
| shared on, BSZ1 on, `AMORTIZE=0` | 1210.0 tok/s / 13.540s | 28.61 tok/s | 5/5 coherent |
| shared on, BSZ1 on, `AMORTIZE=2` | 1224.2 / 13.384s | 28.62 | **2/5 corrupt (`51x !`)** |
| shared on, BSZ1 off, `AMORTIZE=2` | 1227.4 / 13.349s | 25.70 | 5/5 coherent |
| shared off, BSZ1 on, `AMORTIZE=2` | 1230.0 / 13.320s | 28.46 | 5/5 coherent |
| new default, shared env unset, BSZ1 on, `AMORTIZE=2` | 1225.4 / 13.371s | 28.48 | **5/5 coherent** |

`GLM_IDX_AMORTIZE` is not active at 16k in this setup: decode is below the 32768 gather
threshold and uses `cache_only=True`, while outer segment graphs bypass host-side
recompute/reuse scheduling. A focused test confirms two `AMORTIZE=2` graph steps both run
the indexer. Treat the pre-fix 2/5 correlation as a timing-sensitive trigger, not evidence
that stale amortized selections caused the corruption.

The BSZ1-off arm also suppressed the issue but costs about 10% decode throughput. Rolling
back shared staging preserves almost all speed and is therefore the production mitigation.
See the 10:41 entry in `GLM/experiment_result.md` for exact commands, logs, and checks.

## Next session: recover shared-state speed with coalesced private state

**Status (updated 2026-07-10 11:35 +08): IMPLEMENTED AS EXPERIMENTAL, NOT PROMOTED.** Keep
the safe per-layer production default until every gate below passes. The objective is to
recover most of the measured shared-staging gain
(`28.27 -> 28.65 tok/s`, about `0.47 ms/token`) without making captured MLA layers alias the
same scalar addresses.

Implementation and validation summary:

- `GLM_DECODE_SEGMENT_STATE_COALESCED=1` now allocates stable per-segment private backing
  arrays/views and updates them with one `glm_decode_state_set_many` CUDA launch. Shared and
  coalesced modes are mutually exclusive; legacy per-layer staging remains the default.
- Focused pointer/value/kernel/mode tests pass 11/11. The CUDA test covers heterogeneous
  top-k, and repeated updates preserve backing/view addresses.
- The exact no-5090 known-corruption stress passed 10/10 fresh processes (median 1209.95
  prefill tok/s, 13.5405s TTFT, 28.725 decode tok/s; all coherent). This was run before a
  later surgical narrowing of graph invalidation; final promotion still requires rerunning
  the full matrix on the final code.
- The first actual 32k gather candidate completed without OOB/IMA (1527.7 prefill, 21.449s
  TTFT, 22.94 decode), but output quality was lower than the historic baseline. An exact
  legacy control reproduced comparable lower quality (1527.1 / 21.458s / 22.75), so the
  symptom was not coalesced-specific.
- The completed-rig 5090 16k gate is currently blocked by an independent baseline quality
  regression: coalesced paged, legacy paged, and coalesced contiguous runs all produced the
  same repeated `"jumps over the"` phrase loop with no CUDA error. Therefore gates 3/4 are
  not green and no production promotion was made.

Logs and exact commands are recorded in the 11:05-11:35 entries of
`GLM/experiment_result.md`.

### Design

Replace pointer-aliasing shared state with **one coalesced update over private per-layer
state**:

1. Allocate stable per-segment backing arrays sized to the number of MLA layers:
   `T_all[n]` (`int32`), `cs_all[n]` (`int64`), and `active_all[n]` (`int32`). Keep the
   backing tensors alive for the lifetime of the segment graph.
2. Bind layer `i` to one-element views (`T_all[i:i+1]`, `cs_all[i:i+1]`,
   `active_all[i:i+1]`). Each layer therefore retains a distinct captured pointer for
   `_decode_graph_T`, `_latent_graph_idx`, `_idx_score_tdev`, `_idx_static_pos`, and
   `_b12x_static_active`; do **not** call the current aliasing
   `_segment_graph_bind_shared_state()` path.
3. Add one `glm_decode_state_set_many` kernel per segment/token. One thread/layer writes
   `T_all[i]=T`, `cs_all[i]=T-1`, and `active_all[i]=min(T, topk[i])`. Use a stable
   per-layer `topk_all` tensor rather than assuming every MLA layer has the same top-k.
4. Launch that single kernel eagerly on the segment's current stream immediately before
   graph replay, preserving the host-launch reduction. The outer graph continues reading
   private scalar addresses, matching the validated legacy pointer topology.
5. Include the backing-array pointers in segment-graph invalidation state (or allocate them
   exactly once before capture) so a replay can never retain freed/reallocated scalar storage.

Use a new experimental gate such as `GLM_DECODE_SEGMENT_STATE_COALESCED=1`. Leave
`GLM_DECODE_SEGMENT_STATE_SHARED=1` as the known-unsafe pointer-aliasing diagnostic only;
neither option should become default during development.

### Focused tests before a full-model run

- two MLA layers receive distinct scalar pointers but values update together;
- heterogeneous per-layer top-k produces the correct `active_all[i]` values;
- indexer position, latent-cache row, score length, and b12x active length all use the
  correct layer slice;
- repeated updates do not reallocate backing arrays or invalidate captured addresses;
- env unset uses legacy per-layer staging, coalesced env uses the new path, and the old
  shared env remains explicit-only;
- `GLM_IDX_AMORTIZE=2` remains bypassed under the outer segment graph.

### Validation sequence and promotion gates

1. **Known-corruption gate first (do not change hardware/placement):** use the exact
   no-5090 7-GPU reproduction (`CUDA_VISIBLE_DEVICES=0,6,2,1,3,4,5`, placement
   `GLM/glm5_2_placement_7gpu_no5090_2p25.yaml`, reserve `16,16,5,2,2,2,2`, 16k prompt,
   cache 16640, chunk 2048, `EXL3_GEMV_BSZ1=1`, contiguous latent cache,
   `GLM_IDX_AMORTIZE=2`, `n_warm=4`, `n_meas=16`). Run **10 fresh processes** in tmux.
   Require 10/10 coherent, no repeated `!`, no CUDA error, and no invalid-index symptom.
   The unsafe implementation failed 2/5 under this stress; 10 clean runs reduce the chance
   of missing the same 40% failure rate to about 0.6%.
2. **Known-layout performance:** on the same 7-GPU config, record median prefill tok/s,
   TTFT, decode tok/s, and generation quality. Compare with safe per-layer staging
   (`1230.0 / 13.320s / 28.46`) and the unsafe shared result
   (`1224.2 / 13.384s / 28.62` under the `AMORTIZE=2` matrix). The candidate should retain
   the safe quality gate and recover most of the decode delta.
3. **Completed-rig 5090 16k gate:** after passing the reproduction, run the normal fast
   production layout with `CUDA_VISIBLE_DEVICES=0,6,7,2,1`,
   `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`, `--tensor_p`, and reserve
   `16,16,5,2,2`. Use the standard sparse/high-context env and report both prefill and
   decode plus coherent generation.
4. **Actual 32k sparse-gather gate:** use the same 5090 layout with reserve
   `8,8,4,1.5,2`, `GLM_PREFILL_PIPELINE=1`, `GLM_PREFILL_PIPELINE_GRAPH=0`, and actual
   gather decode. This is mandatory because `T`/`active` drive real selection there,
   unlike the 16k dense/cache-only reproduction. Require coherent non-degenerate output,
   no OOB/IMA, and both prefill/TTFT and decode measurements.

Only promote the coalesced-private mode after all four gates. Until then, rollback is simply
leaving `GLM_DECODE_SEGMENT_STATE_COALESCED` unset.

### Hardware availability update

As of 2026-07-10 after quantization completed, physical GPU 7 (RTX 5090) is available again.
Verified locally at 0% utilization with about 1.6 GiB resident out of 32.6 GiB. The `quant`
tmux session still exists but is not using GPU compute; do not kill it merely to run these
tests. Use the original no-5090 layout only for the known-corruption gate, then use the
completed-rig `0,6,7,2,1` layout for production performance and 32k sparse validation.
