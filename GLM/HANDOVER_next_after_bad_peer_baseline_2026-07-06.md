# Handover — next step after completed-rig bad-peer baseline restore

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Start from commits:**  
- `3bd7bfa` — targeted bad-peer GLM transfer bounce
- `de09efc` — promoted completed-rig GLM baseline in `AGENTS.md`

## TL;DR

The completed-rig sparse/tensor_p baseline is correct again with targeted CPU staging for logical cuda `1:2`.

This is **not** the whole F7 pipeline graph issue. It fixes a lower-level inter-GPU transfer correctness problem that affected hidden-state and DSA top-k handoff across the Pro→5090 layer-split boundary. Multi-GPU CUDA graph capture/replay remains a separate issue and should not be the next focus.

Recommended next action: resume F2b raw-fallback isolation against the restored baseline, using `GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`.

## Restored baseline

Promoted in `AGENTS.md`:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
--tensor_p
reserve: 16,16,5,2,2
length: 16384
max_chunk: 2048
n_warm/n_meas: 4/48
```

Validated result:

```text
prefill=1394.7 tok/s
TTFT=11747 ms
decode=24.75 tok/s
gen: tokens=51 unique=41 max_run=1 coherent
```

Relevant logs:

```text
/home/remichu/logs/glm-target-bounce-4k-20260706b.log
/home/remichu/logs/glm-target-bounce-16k-20260706.log
```

## Why this is separate from pipeline graph

The fixed bug:

- Direct logical cuda `1 -> 2` transfer corrupted DSA top-k int32 tensors.
- The same boundary zeroed hidden state entering layer 59 on cuda:2.
- Targeted CPU staging restores serial and pipelined sparse correctness on the completed rig.

The still-open F7 graph problem:

- Multi-GPU tensor_p CUDA graph capture/replay still has MoE/capture/fallback issues.
- Previous full graph attempts could become slower than pure pipeline because failed captures add overhead and fallback disabled graph globally.
- Do not spend the next session profiling or debugging graph capture unless F2b is already unblocked.

## Recommended next sequence

### 1. Re-run the F2b raw-fallback 2k smoke

Purpose: confirm the old completed-rig illegal-access blocker is gone now that logical cuda `1:2` transfer is staged through CPU.

Use tmux and log output:

```bash
mkdir -p /home/remichu/logs
tmux new-session -d -s f2b-raw-smoke-restored 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
EXL_BSM_DISABLE_BC=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 2048 --n_warm 1 --n_meas 4 --max_chunk 512 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only \
2>&1 | tee /home/remichu/logs/f2b-raw-smoke-restored-20260706.log'
```

Success criteria:

- No CUDA illegal access.
- A `[sparse]` benchmark line prints both prefill and decode.
- `gen:` is non-degenerate (`unique > 1`, no repeated `!!!!`/NUL/newline collapse).

### 2. If 2k passes, run one 16k fast-iterate benchmark

Use the promoted command from `AGENTS.md`, adding the F2b env under test (`EXL_BSM_DISABLE_BC=1` for raw fallback). Compare against:

```text
prefill=1394.7 tok/s
decode=24.75 tok/s
quality=unique=41 coherent
```

Do not run a sweep. One run, one comparison.

### 3. Profile only if there is a specific question

Do **not** profile first. Profile only after F2b is correct and one of these is true:

- F2b is slower than the restored baseline and needs attribution.
- Decode remains unexpectedly low and you need to know whether raw MoE fallback, gather/indexer, or transfer staging is the bottleneck.

Good profiling questions:

- "Does raw fallback still hit the slow mgemm path?"
- "How much decode time is lost to the targeted CPU staging?"
- "Is F2b improving MoE kernels but losing time elsewhere?"

Avoid broad profiling before correctness is re-established.

## Logging requirement

After every smoke/benchmark, update `GLM/experiment_result.md` with:

- exact command/env
- GPU mask and logical→physical map
- placement YAML, `--tensor_p`, reserve
- context length, cache size, chunk size, warm/measured decode tokens
- prefill tok/s + TTFT
- decode tok/s
- `gen:` quality line
- conclusion and next action

If F2b passes and is promoted, also update the fast-iterate target in `AGENTS.md`.
