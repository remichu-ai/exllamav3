# GLM MTP TV-Extend Phase 0 Findings — current speed, problem, and next actions

> **RESOLVED / SUPERSEDED (2026-07-08 late session).** The measurements below are
> invalid: `bench_mtp_verify_window.py` defined `configure_backend()` but never
> called it, so every "backend" run below (scalar AND extend) executed with all
> TV flags unset — i.e. the legacy TV-forced-gather **fallback** path (~78-82 ms),
> NOT the new TV-extend path. The true `GLM_MTP_TV_EXTEND=1` window measured
> **132.4 ms** at 16k, and the entire delta vs the 63.7 ms probe was the
> `qsub = 1 if target_verify` forcing in `mla.py` (per-row dense attention).
> After (a) fixing the bench to actually call `configure_backend()` and
> (b) letting tv_extend windows use the batched extend qsub, the real
> generator-driven window is **60.8 ms** — Phase 0 gate (≤65 ms) **PASSED**,
> coherent output. 16k end-to-end now BEATS baseline: 24.28 vs 21.96 tok/s
> (+10.6%), acc_rate 0.432, coherent. See the addendum in
> `GLM/MTP_PROPOSAL_VERIFY_LIKE_DECODE_2026-07-08.md` (§0.1) and the 2026-07-08
> late-session entry in `GLM/experiment_result.md`. The "unexplained 15-17 ms
> overhead" problem statement below no longer exists.

**Date:** 2026-07-08 +08  
**Branch:** `glm5.2-mtp-allocator-fix`  
**Relevant commits:**
- `3856d67` — implemented `GLM_MTP_TV_EXTEND=1` target-verify-as-extend gate
- `a3efba1` — logged Phase 0 window validation results

## Summary

The new `GLM_MTP_TV_EXTEND=1` path is a large improvement over the old generic target-verify path, but it still misses the Phase 0 speed gate.

At 16k, D2 (`S=3`) target-verify window speed is now:

```text
~80 ms/window, coherent generation, acc_rate ~0.65
```

This is much better than the old TV-special path:

```text
old TV verify: ~230–290 ms/window
new TV-extend: ~80 ms/window
speedup: ~2.9x–3.6x
```

But it is still slower than the proposal target/probe:

```text
proposal Phase 0 gate: <=65 ms/window
plain extend probe dense fallback: ~63.7 ms/window
current actual TV-extend: ~80.4 ms/window
extra overhead to explain: ~15–17 ms/window
```

Do **not** promote this path or proceed to end-to-end promotion yet. The window is coherent and close enough to debug, but not under the gate.

## What was implemented

File: `exllamav3/modules/mla.py`

`GLM_MTP_TV_EXTEND=1` now changes GLM generic MTP target-verify windows so they avoid the old TV-special attention branches and mirror decode/extend policy:

- Below `GLM_DSA_GATHER_MIN_CTX`:
  - skip TV-forced DSA gather scoring
  - run indexer in cache-only mode
  - fall through to dense causal fallback attention
- At/above `GLM_DSA_GATHER_MIN_CTX`:
  - allow b12x sparse extend for target-verify windows
- Legacy scalar/BMM TV branches are skipped when `GLM_MTP_TV_EXTEND=1`

File: `GLM/bench_mtp_verify_window.py`

Added:

```text
--backend extend
```

which sets:

```text
GLM_MTP_GENERIC_VERIFY=1
GLM_MTP_DRAFT_ONLY_VERIFY=0
GLM_TARGET_VERIFY_FUSED=0
GLM_MTP_TV_BMM_ATTN=0
GLM_MTP_TV_EXTEND=1
```

## Validation setup

Model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
```

Placement:

```text
GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
```

GPU/env:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Visible devices:

```text
cuda:0 RTX PRO 6000 Blackwell Workstation Edition
cuda:1 RTX PRO 6000 Blackwell Workstation Edition
cuda:2 RTX 5090
cuda:3 RTX 4090
cuda:4 RTX 3090
```

Core production sparse env used:

```text
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
GLM_MLA_MODE=latent
GLM_MLA_B12X_LATENT=1
GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1
GLM_MLA_ABSORBED=0
GLM_B12X_DECODE_GRAPH=1
GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1
GLM_IDX_SCORE_GRAPH=1
GLM_DECODE_SEGMENT_GRAPH=1
GLM_DSA_GATHER=1
GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1
GLM_DSA_PREFILL_GATHER=1
GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16
EXL3_GEMV_BSZ1=1
GLM_IDX_RECONSTRUCT=wq_b
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=1
GLM_F9_NONSM120_TF32=1
```

Bench args:

```text
--depths 2
--natural_text
--n_warm 3
--n_meas 6
--max_chunk 2048
--reserve 16,16,5,2,2
--placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
--tensor_p
```

## Measured results

Logs:

```text
GLM/logs/glm_mtp_tv_extend_2k_20260708.log
GLM/logs/glm_mtp_tv_scalar_2k_ab_20260708.log
GLM/logs/glm_mtp_tv_extend_16k_20260708.log
GLM/logs/glm_mtp_tv_extend_profile_16k_20260708.log
```

Window bench results:

| run | window mean | min / max | acceptance | quality |
|---|---:|---:|---:|---|
| 2k scalar | 81.93 ms | 72.05 / 100.86 | 0.545 | coherent, unique=22, max_run=1 |
| 2k extend | 78.09 ms | 76.19 / 79.81 | 0.545 | coherent, unique=22, max_run=1 |
| 16k extend | 80.37 ms | 74.66 / 103.17 | 0.650 | coherent, unique=21, max_run=1 |

16k generated text sample:

```text
'37 , Hyūga transported 1 @,@ 000 soldiers of the 10th Infantry Division to Shanghai ,'
```

No degeneration was observed in these window-bench runs.

## Profiling note

A diagnostic profiler run was also executed with:

```text
GLM_PROFILE_REGIONS=1
GLM_MTP_GENERIC_VERIFY=1
GLM_MTP_TV_EXTEND=1
GLM_TARGET_VERIFY_FUSED=0
GLM_MTP_TV_BMM_ATTN=0
```

Command summary:

```text
GLM/profile_mtp_target_verify.py \
  --length 16384 \
  --num_draft_tokens 2 \
  --natural_text \
  --n_warm 1 \
  --n_meas 3 \
  --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p
```

Profile output is inflated by region timing, but it shows the current actual target-verify execution is still expensive:

```text
tv_model_forward = 236.6 ms/window
tv_idx           = 39.0 ms/window
tv_attn          = 42.3 ms/window
tb_mlp           = 50.9 ms/window
tb_forward       = 201.9 ms/window
```

Important: region names remain `tv_*` for target-verify forwards even when `GLM_MTP_TV_EXTEND=1`, so the names alone do **not** prove the old scalar/BMM TV branch is still running. The env explicitly had `GLM_TARGET_VERIFY_FUSED=0` and `GLM_MTP_TV_BMM_ATTN=0`.

## Problem statement

The proposal expected the real target-verify-as-extend window to match the plain extend probe:

```text
plain dense extend S=3 at 16k: ~63.7 ms
actual TV-extend S=3 at 16k: ~80.4 ms
```

So there is an unexplained overhead of roughly:

```text
~15–17 ms per D2 verify window
```

This overhead matters. At acceptance around `0.65`, an 80 ms verifier is unlikely to beat the 24.3 tok/s non-MTP baseline once draft/host overhead is included. The next useful work is to identify and remove this delta, not to promote or graph the current path blindly.

## Likely hypotheses to investigate

### 1. Target-verify still does extra work vs plain extend

Compare `GLM_MTP_TV_EXTEND=1` target-verify windows against `GLM/bench_verify_as_extend_probe.py --dense_windows`.

Possible differences:

- `glm_forward_mode="target_verify"`
- `glm_verify_num_tokens`
- `glm_verify_cache_locs`
- `glm_verify_positions`
- `glm_verify_allow_mask`
- `glm_capture_hidden=True`
- hidden export via `export_state_norm_keys`
- logits returned for all rows instead of only last/current row
- cache/rewind bookkeeping

### 2. Hidden export / `glm_capture_hidden` overhead

GLM MTP sets `glm_capture_hidden=True`, and the MTP draft model attaches:

```python
"export_state_norm_keys": {target_norm.key}
```

This may force final RMSNorm hidden export for the whole verify window. Need to test whether exporting hidden for all `S=3` rows causes measurable overhead, and whether only accepted/needed rows can be exported.

Relevant files:

```text
exllamav3/generator/generator.py
exllamav3/architecture/glm5_moe_dsa_mtp.py
exllamav3/modules/rmsnorm.py
exllamav3/modules/transformer.py
```

### 3. Dense/cache-only policy may not exactly match the plain probe

At 16k and `GLM_DSA_GATHER_MIN_CTX=32768`, TV-extend should be below the gather threshold and therefore use dense/cache-only behavior.

Verify during actual target-verify windows:

```text
prefill_gather == False
dsa_topk is cache_only
mask_dsa == False
gather_prefill == False
target_verify_direct_paged_attn == False
```

If `tv_idx` is still high, check whether `_glm_dsa_topk(..., cache_only=True)` is doing more than the plain probe path.

### 4. The bench timer may include generator/host overhead that the plain probe excludes

`GLM/bench_mtp_verify_window.py` wraps `model.forward`, so it should mostly be target forward time, but confirm it does not include extra synchronization or hidden sampling overhead. The plain probe times direct `model.forward` with synthetic windows.

### 5. Position/cache-loc shape differences

The plain probe uses direct positions/cache state. Generic target-verify uses explicit verify cache locs/positions. Verify those do not push any path into slower per-token logic or extra device transfers.

## Recommended next actions

1. **Do a focused A/B between actual TV-extend and plain dense extend.**
   - Same loaded model, same prompt/cache state, same `S=3` input shape.
   - Toggle only target-verify params.
   - Report raw CUDA-event model.forward time.

2. **Add temporary branch diagnostics in `mla.py` for one window only.**
   Print or record:
   - `tv_extend`
   - `L`, `seqlen`
   - `gather_min_ctx`
   - `prefill_gather`
   - `prefill_cache_only`
   - `dense_decode_below_min`
   - `target_verify_direct_paged_attn`
   - whether b12x extend returned early
   - whether BMM/scalar TV branches were skipped

3. **Measure hidden export cost.**
   Run a diagnostic with `glm_capture_hidden=False` / no `export_state_norm_keys` just to measure the lower bound. It does not need correct MTP acceptance; it only answers whether hidden export explains the ~15 ms delta.

4. **If window reaches ≤65 ms eager, then run end-to-end 16k.**
   Command target:
   ```text
   GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1 \
   GLM/bench_step3_decode_vs_ctx.py \
     --lengths 16384 \
     --mtp \
     --num_draft_tokens 2 \
     --natural_text \
     --sparse_only \
     --tensor_p \
     --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
   ```
   Must report both prefill and decode, plus `gen:` quality and acc_rate.

5. **Do not start Phase 1 graphing until the eager delta is understood.**
   Graphing may hide part of the overhead, but if TV-extend still differs from plain dense extend by ~15–17 ms, graphing the wrong path may leave performance below target.

## Decision

Current status:

```text
Functional: yes
Coherent: yes
Faster than old TV: yes, ~3x
Meets Phase 0 gate: no
Ready for promotion: no
Recommended next step: debug TV-vs-plain-extend overhead
```
