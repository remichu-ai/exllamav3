# Handover — GLM MTP target-verify fused attention kernels are implemented but not the bottleneck

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-mtp-allocator-fix`  
**Latest relevant commit:** `cd0b71a Add env-gated GLM target-verify attention kernels`

## TL;DR

The env-gated fused GLM target-verify MLA attention kernels now exist and pass
synthetic CUDA correctness checks, but generic MTP target-verify is still far
too slow end-to-end:

- previous Torch scaffold at 2k generic MTP D2: `0.11 tok/s`
- fused attention path at 2k generic MTP D2: `0.28 tok/s`
- baseline sparse decode at 2k: `25.43 tok/s`

Do **not** keep adding attention microkernel variants yet. The next useful step
is to profile the generic target-verify forward with `GLM_PROFILE_REGIONS=1` and
find the real bottleneck.

Production default remains draft-only-verify. The generic verifier still needs
both opt-in env flags:

```bash
GLM_MTP_GENERIC_VERIFY=1
GLM_TARGET_VERIFY_FUSED=1
```

## What changed

Commit `cd0b71a` added:

- `exllamav3/exllamav3_ext/glm_mla_attn.cu`
  - `glm_mla_attn_target_verify`: scalar fused attention over already-gathered
    per-query latent rows `[S,K,576]`.
  - `glm_mla_attn_target_verify_paged`: scalar fused attention that reads DSA
    selected logical positions directly from the paged latent cache
    `[pages,256,1,576]`.
- `exllamav3/exllamav3_ext/glm_mla_attn.cuh`
  - declarations for both kernels.
- `exllamav3/exllamav3_ext/bindings.cpp`
  - pybind exports for both kernels.
- `exllamav3/modules/mla.py`
  - `GLM_TARGET_VERIFY_FUSED=1` routes `glm_target_verify && seqlen>1` through
    the paged fused kernel when DSA top-k is available.
  - `GLM_TARGET_VERIFY_FUSED_GATHER=1` forces the older gathered fused kernel
    for A/B comparison.
  - fallback is still the existing Torch gather path.
- `GLM/experiment_result.md`
  - added the full 2026-07-07 23:10 experiment entry.

## Validation already done

Static/build checks:

```bash
python -m py_compile exllamav3/modules/mla.py
git diff --check
/home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
```

Build logs:

- `/home/remichu/logs/glm_target_verify_ext_build_20260707.log`
- `/home/remichu/logs/glm_target_verify_paged_ext_build_20260707.log`

Synthetic CUDA checks on `CUDA_VISIBLE_DEVICES=0`:

- gathered kernel vs Torch reference: `max_diff=9.09e-07`, finite
- paged kernel vs Torch reference: `max_diff=1.37e-06`, finite
- paged kernel vs gathered kernel: exact match (`0.0`)

These checks included causal masking of future selected positions.

## Model-level probes already run

Model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
```

Placement/runtime:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
--placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
--tensor_p
--reserve 16,16,5,2,2
```

Sparse env was the 16k fast-iterate stack from `AGENTS.md`, plus the MTP flags
noted per run.

### Strict target-window probes

Logs:

- `/home/remichu/logs/glm-mtp-targetverify-fused-smoke.log`
- `/home/remichu/logs/glm-mtp-targetverify-torch-control.log`

Command shape:

```bash
GLM/probe_mtp_target_verifier.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --target_verify_window --tensor_p --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
```

Results:

- Fused path: current draft token matched (`draft=14364`, `target=14364`), but
  bonus token diverged (`oracle_next=26582`, `verify_next=5949`).
- Torch fallback control also failed strict greedy match
  (`draft=14364`, `target=565`, `oracle_next=9604`, `verify_next=8428`).

Conclusion: the strict short-prompt target-window oracle is not a clean
promotion gate for this scaffold. The new fused attention kernel is not the sole
cause of this instability because the old Torch fallback also fails.

### 2k generic MTP smoke benchmark

Logs:

- `/home/remichu/logs/glm-mtp-generic-fused-2k.log`
- `/home/remichu/logs/glm-mtp-generic-paged-2k.log`

Command shape:

```bash
GLM_MTP_GENERIC_VERIFY=1 GLM_TARGET_VERIFY_FUSED=1 \
GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 2048 --n_warm 1 --n_meas 6 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2
```

Results:

| config | prefill tok/s | TTFT | decode tok/s | accept | generation |
|---|---:|---:|---:|---:|---|
| sparse baseline | 332.2 | 6164 ms | 25.43 | n/a | coherent, unique=6, `' water as the sun climbs above'` |
| generic MTP D2 + gathered fused | 418.1 | 4898 ms | 0.28 | 1.000 | coherent, unique=4, `' water as the sun'` |
| generic MTP D2 + paged fused | 430.0 | 4762 ms | 0.28 | 1.000 | coherent, unique=4, `' water as the sun'` |

The paged path did not improve over the gathered fused path, which strongly
suggests full latent materialization/gather was not the dominant bottleneck.

## Important conclusion

The fused attention kernels are useful scaffolding and locally correct, but they
do **not** make generic MTP viable. The generic verifier still runs at
`0.28 tok/s` on the small 2k smoke, so a 16k fast-iterate run is not worth doing
until profiling shows a much larger bottleneck has been removed.

Keep the status as:

- draft-only-verify remains production default
- generic verifier remains experimental behind `GLM_MTP_GENERIC_VERIFY=1`
- fused target-verify attention remains experimental behind
  `GLM_TARGET_VERIFY_FUSED=1`

Do not update `AGENTS.md` MTP status to claim a speedup.

## Next recommended step

Profile a tiny generic target-verify run with region timing enabled. The likely
question is no longer "is the target-verify attention kernel slow?" but "which
parts of the seqlen>1 target forward still pay prefill/multitoken costs?"

Suggested approach:

1. Add or adapt a small profiler harness around one generic MTP verifier window.
2. Enable:

```bash
GLM_PROFILE_REGIONS=1
GLM_MTP_GENERIC_VERIFY=1
GLM_TARGET_VERIFY_FUSED=1
```

3. Capture per-region timings for at least:

```text
lat_proj
pf_idx
pf_attn_tv_paged
pf_vdec
pf_oproj
tb_mlp_norm
tb_mlp
moe.*
tb_forward
```

4. Compare against normal single-token decode regions at the same context.

Expected high-value suspects:

- full MoE/projection path for `seqlen>1` still costing much more than
  single-token decode
- V-decompress / o_proj over `S` positions not fused or graphed
- indexer top-k path still doing too much per verifier window
- generator/accept-loop overhead is not likely large enough to explain
  `0.28 tok/s`, but should be ruled out after region timings

## Commands/env to reuse

Base env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1
```

2k smoke command:

```bash
GLM_MTP_GENERIC_VERIFY=1 GLM_TARGET_VERIFY_FUSED=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 2048 --n_warm 1 --n_meas 6 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2
```

Always run long tasks in `tmux` and log output under `/home/remichu/logs/`.

## Guardrails

- Do not promote generic MTP until it beats the 16k baseline with coherent
  generation and both prefill/decode numbers logged.
- Do not rerun depth sweeps on draft-only-verify; already proven monotonic
  slowdown.
- Do not use exact first-token identity as a correctness gate; GLM prefill MoE
  nondeterminism is accepted. Use coherent generation, top-k/margins, bounded
  metrics, and accept/reject sanity.
- Do not change layer placement; placement work is paused.
- Do not treat the new fused kernels as production default. They are opt-in
  profiling/scaffolding until the full verifier forward is fast.
