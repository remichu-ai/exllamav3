# Handover — tensor_p sparse baseline crash after final GPU install

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest committed doc entry:** `658f32c Log completed GPU rig F2b validation blocker`

## TL;DR

The final RTX 3090 arrived and the rig is now 8 GPUs. After updating the
5-GPU mask to preserve the old role order, the current GLM-5.2 F7 tensor_p
sparse baseline crashes before any timing/generation. This is not yet an F2b
decode issue: the same crash happens with the baseline path, before batch-1
raw MoE fallback can be isolated.

## 2026-07-06 follow-up triage addendum

Follow-up triage refined the root-cause hypothesis:

- The apparent `reconstruct.cu` / `exl3_moe.cu` failures are mostly async fallout. With `CUDA_LAUNCH_BLOCKING=1`, the first real failing kernel for the 16k baseline is b12x sparse MLA prefill (`sparse_mla_sm120_prefill_mg`) on logical `cuda:2`, the RTX 5090 under the corrected mask `0,6,7,2,1`.
- `GLM_PREFILL_PIPELINE=0` still fails at 16k with the same b12x kernel, so the crash is not primarily the segmented prefill pipeline.
- Disabling b12x disk cache (`B12X_CUTE_COMPILE_DISK_CACHE=0`) did not fix the 16k b12x failure.
- A WIP guard in `exllamav3/modules/mla.py` avoids b12x extend while `L < index_topk` and made the original 2k/max_chunk512 smoke pass, but that is only a crash smoke. It is not a 16k quality fix.
- Forcing b12x-extend fallback on cuda:2 (`GLM_B12X_EXTEND_SKIP_DEVICES=2`, WIP diagnostic env) avoids the 16k crash but generated repeated `!` (`unique=1`), so do **not** promote it.

Updated logs/entry: see `GLM/experiment_result.md` entry `2026-07-06 — completed-rig F7 tensor_p crash triage` and logs under `/home/remichu/logs/glm-*20260706.log`.
Do **not** trust old masks after the hardware change.

Current physical ordinals:

```text
0 = RTX PRO 6000
1 = RTX 3090
2 = RTX 4090
3 = RTX 3090
4 = RTX 3090
5 = RTX 3090
6 = RTX PRO 6000
7 = RTX 5090
```

Old 5-GPU role order was:

```text
Pro, Pro, 5090, 4090, 3090
```

On the completed rig that maps to:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
```

Older masks such as `0,3,4,1,2` are stale on this rig.

## Current working tree state

Committed:

- `GLM/Fable_handover.md` updated with completed-rig/F10 note.
- `GLM/experiment_result.md` updated with the failed validation attempts.
- Commit: `658f32c Log completed GPU rig F2b validation blocker`

Uncommitted:

- `exllamav3/modules/block_sparse_mlp.py` contains a WIP F2b raw-fallback patch:
  `_run_expert_mgemm_bsz1(...)` routes raw batch-1 MoE `ext.exl3_mgemm` calls
  through `ext.exl3_gemv_mgemm_gr` when `EXL3_GEMV_BSZ1=1`.
- This WIP was **not committed** because the tensor_p sparse baseline crashes
  before F2b can be benchmarked.
- Untracked old nsys artifacts remain:
  `GLM/logs/nsys_f8_32k_gather_current.nsys-rep` and `.sqlite`.

For baseline troubleshooting, either ignore the WIP by running with
`EXL_BSM_DISABLE_BC` unset and `EXL3_GEMV_BSZ1=1`, or explicitly inspect/revert
only that file if you need a pristine code baseline.

## Failing baseline command

This is the minimal 2k smoke that should pass before any F2b work continues.
Run long jobs in tmux and log output.

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 2048 --n_warm 1 --n_meas 4 --max_chunk 512 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only
```

Expected topology printed by the failing runs:

```text
rtx6000_a: layers=(0, 27)  devices=[0]
rtx6000_b: layers=(27, 59) devices=[1]
rtx5090:   layers=(59, 68) devices=[2]
rtx4090:   layers=(68, 76) devices=[3]
rtx3090:   layers=(76, 78) devices=[4] + epilog
```

## Logs from the failed attempts

All logs are in `/home/remichu/logs/`.

```text
f2b-baseline-normal.log   baseline, no launch blocking, no raw fallback forcing
f2b-baseline-smoke.log    baseline with CUDA_LAUNCH_BLOCKING=1
f2b-raw-smoke.log         forced raw fallback with EXL_BSM_DISABLE_BC=1
f2b-raw-blocking.log      forced raw fallback with CUDA_LAUNCH_BLOCKING=1
```

Observed failures:

- Baseline normal: loaded in `49.4s`, then failed before timing/generation with
  async CUDA illegal access reported at:

```text
reconstruct.cu:138
```

- Baseline launch-blocking: loaded in `49.2s`, then failed before timing/generation
  with first attributed CUDA illegal access at:

```text
exl3_moe.cu:283
```

- Raw fallback normal: loaded in `48.8s`, then failed before timing/generation
  with async CUDA illegal access at:

```text
reconstruct.cu:138
```

- Raw fallback launch-blocking: loaded in `48.2s`, then failed before timing/generation
  with first attributed CUDA illegal access at:

```text
exl3_moe.cu:283
```

Conclusion: the crash is in the sparse prefill/fused MoE path, not proven to be
caused by the F2b raw-fallback WIP.

## What was attempted for F2b

Goal was the lower-risk part of F2b:

- Existing Phase 3 GEMV-MoE path already lives inside the BC C++ path.
- When segment graph disables BC, Python raw fallback still calls
  `ext.exl3_mgemm`.
- WIP routes that raw fallback to `ext.exl3_gemv_mgemm_gr` under the existing
  `EXL3_GEMV_BSZ1=1` gate.

Checks:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  exllamav3/modules/block_sparse_mlp.py
```

Passed.

Routed GEMV probe:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
EXL3_GEMV_BSZ1=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f2_mgemv_routed.py
```

Result in this session:

```text
Gate: relmean=0.000343 OK
Up:   relmean=0.000359 OK
Down: reference row from exl3_mgemm was all-zero, relmean=inf FAIL
```

This differs from the historical Phase 3 entry where all three passed. Treat the
probe as not currently useful until the reference-side all-zero down row is
explained.

## Suggested troubleshooting order

1. Get a clean baseline reproducer without F2b WIP.
   - Either revert/ignore only `exllamav3/modules/block_sparse_mlp.py`, or run a
     committed checkout in a separate worktree.
   - Use the corrected mask `0,6,7,2,1`.

2. Confirm whether the crash is specific to `GLM_PREFILL_PIPELINE=1`.
   - Try the same 2k command with `GLM_PREFILL_PIPELINE=0`.
   - If pipeline-off passes, the issue is in segmented prefill handoff / F7
     pipeline interaction after the ordinal/hardware change.

3. Confirm whether it is specific to the fused MoE prefill kernel.
   - Launch-blocking already points to `exl3_moe.cu:283`.
   - Try disabling the fused MoE path if an env gate exists, or force the older
     eager/BC path for prefill.
   - Inspect `exl3_moe.cu` around line 283 before changing anything.

4. Confirm whether the new 5-GPU mask has a P2P/host-bounce assumption problem.
   - Run `GLM/probe_p2p_latency.py` or the repo's P2P probe on `0,6,7,2,1`.
   - The two Pros should be adjacent in the logical chain; consumer cards may
     host-bounce.

5. Only after a 2k sparse baseline passes:
   - Run the 16k fast-iterate baseline on the completed rig.
   - Then re-test the F2b raw-fallback WIP.

## Success criteria for next session

First milestone:

- `2048` sparse/tensor_p smoke passes with coherent/nondegenerate generation.
- Log includes prefill tok/s, TTFT, decode tok/s, cache size, chunk size, exact
  mask, reserve, placement YAML, and gen quality.

Second milestone:

- `16384` fast-iterate sparse/tensor_p baseline passes on the completed rig.
- Only then benchmark F2b.

Do not promote any speed result without coherent generation.
