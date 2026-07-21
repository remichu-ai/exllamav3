# Handover — GLM-5.2 MTP verifier trace follow-up

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit at handover:** `9c7878b Trace GLM MTP verifier divergence`  
**Depends on:** `GLM/HANDOVER_mtp_runtime_2026-07-06.md` and
`GLM/HANDOVER_mtp_verifier_correctness_2026-07-06.md`

## TL;DR

Do **not** re-enable active GLM MTP yet.

The MTP draft head can load, but the target verifier path is still not
correctness-safe. The latest probe instrumentation narrowed the verifier
mismatch:

- With `GLM_DSA_PREFILL_GATHER=1`, the two-token verifier window uses a
  different DSA/top-k path than sequential `seqlen==1` decode.
- With `GLM_DSA_PREFILL_GATHER=0`, that obvious path mismatch is removed, but
  logits still diverge.
- Narrow hidden-state trace puts the first meaningful remaining divergence
  around **layer 24**, still inside the first layer-split segment and before any
  cross-GPU hidden transfer or shared top-k handoff.

The likely next target is inside-block tracing for layer 24: attention output
vs MLP output, with RoPE / causal-mask / cached-latent attention mode checks for
`seqlen=2` verifier vs two sequential `seqlen=1` forwards.

## Current committed state

Commit `9c7878b` updates:

- `GLM/probe_mtp_target_verifier.py`
  - adds `--trace_layers`
  - adds `--trace_mla_state`
  - adds `--trace_diff_threshold` (default `1e-3`)
  - prints verifier params: `cache_seqlens`, `position_ids`, whether
    `_glm_dsa_topk` is populated
  - uses existing `TransformerBlock` `export_state_layers` support, so the
    production model/generator code is not modified for tracing
- `GLM/experiment_result.md`
  - logs the traced verifier runs and conclusions

Active GLM MTP remains guarded off by `mtp_force_reject=True` in
`exllamav3/architecture/glm5_moe_dsa_mtp.py`. Do not remove this guard until
the target-only verifier invariant is fixed.

## Important runtime context

The MTP trace runs needed the five GLM GPUs. The temporary serving tmux session
`gallama-glm52-correctness` was stopped to free VRAM, then restarted after the
probes. At handover, it reported ready again:

```text
tmux session: gallama-glm52-correctness
frontend: 127.0.0.1:8000
worker/model port: 8001
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
profile: glm-5.2-correctness-16k
prompt cache: full-page enabled, partial-page disabled
```

If the next session needs the GPUs for another full-model probe, stop that tmux
session first and restart it afterward.

## Verified commands

Static checks passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_target_verifier.py
git diff --check
```

All model probes used:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
reserve: 16,16,5,2,2
cache: 512 tokens
prompt length: 28 tokens
max_chunk: 512
GPU mask: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
logical cuda: 0=RTX PRO 6000, 1=RTX PRO 6000, 2=RTX 5090, 3=RTX 4090, 4=RTX 3090
```

Common env:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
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
GLM_DSA_GATHER=1
GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1
GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16
EXL3_GEMV_BSZ1=1
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=1
GLM_F9_NONSM120_TF32=1
```

## Trace results

### 1. Fast-stack verifier with prefill gather on

```text
tmux: glm-mtp-verifier-trace-20260706
log: GLM/logs/glm_mtp_target_verifier_trace2_20260706.log
env add-on: GLM_DSA_PREFILL_GATHER=1
trace layers: 0,27,58,59,68,76,77
command suffix:
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
    --trace_layers 0,27,58,59,68,76,77 --trace_mla_state
```

Result:

```text
seq=(334, 6397)
verifier=(565, 52599)
diff0=2.95898
diff1=2.79688
sequential topk0=False topk1=False
verifier topk=True
```

Conclusion: the generic two-token verifier enters a different DSA/prefill-gather
path than the sequential `seqlen==1` decode path. This alone makes active MTP
unsafe under the fast stack.

### 2. Gather-off verifier, wide boundary trace

```text
tmux: glm-mtp-verifier-densepf-trace-20260706
log: GLM/logs/glm_mtp_target_verifier_densepf_trace_20260706.log
env add-on: GLM_DSA_PREFILL_GATHER=0
trace layers: 0,27,58,59,68,76,77
command suffix:
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
    --trace_layers 0,27,58,59,68,76,77 --trace_mla_state
```

Result:

```text
seq=(565, 26582)
verifier=(565, 26582)
diff0=3.46289
diff1=1.60547
sequential topk0=False topk1=False
verifier topk=False
first meaningful hidden divergence: layer 27 for both token positions
```

Conclusion: turning off prefill gather removes the explicit top-k path mismatch
and can make greedy match, but logits still diverge. The remaining mismatch
starts no later than the first segment boundary.

### 3. Gather-off verifier, narrow first-segment trace

```text
tmux: glm-mtp-verifier-densepf-narrow-20260706
log: GLM/logs/glm_mtp_target_verifier_densepf_narrow_20260706.log
env add-on: GLM_DSA_PREFILL_GATHER=0
trace layers: 0,1,2,4,8,12,16,20,24,26,27
command suffix:
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
    --trace_layers 0,1,2,4,8,12,16,20,24,26,27
```

Result:

```text
seq=(565, 26582)
verifier=(13865, 26582)
diff0=4.13574
diff1=1.33789
verifier topk=False
first meaningful hidden divergence: layer 24 for both token positions
```

Layer trace details:

```text
token0:
  <= layer 20 max diff <= 0.000976562
  layer 24 max diff = 0.00853729
  layer 26 max diff = 0.0195312
  layer 27 max diff = 0.0234375

token1:
  <= layer 20 max diff <= 0.000854492
  layer 24 max diff = 0.00146484
  layer 26 max diff = 0.00292969
  layer 27 max diff = 0.00219727
```

Conclusion: after gather-off, the first meaningful mismatch appears around
layer 24, before any cross-device transfer. The next debug should focus inside
that block.

## Current interpretation

There are two separate verifier issues:

1. **Path mismatch with prefill gather on.** `seqlen=2` verifier is treated as
   prefill and can produce/use DSA top-k, while the validated short-context
   sequential decode path below `GLM_DSA_GATHER_MIN_CTX` is dense and reports no
   top-k. This is semantically unsafe for speculative verification.

2. **Residual seqlen>1 vs seqlen==1 mismatch with prefill gather off.** Even
   when both paths report no top-k, two-token cached latent forward is not
   logit-identical to two sequential single-token forwards. The first material
   hidden difference appears around layer 24.

This means a GLM-specific MTP verifier fallback that verifies drafted tokens
through sequential `seqlen==1` target forwards is still the safe implementation
path unless/until the seqlen>1 verifier window is fixed.

## Recommended next session plan

1. Read this file, then confirm repo/log state:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
git log --oneline -3
git status --short
sed -n '1,260p' GLM/HANDOVER_mtp_verifier_trace_2026-07-06.md
```

2. Add inside-block trace for layer 24 in `TransformerBlock.forward` or a
   probe-local wrapper:

- input to layer 24
- attention norm output
- MLA/attention output before residual add
- post-attention residual
- MLP norm output
- MLP output before residual add
- final block output

Keep this gated behind probe parameters or debug env. Do not make production
generator behavior depend on the trace.

3. Rerun only the gather-off narrow probe first:

```bash
mkdir -p GLM/logs
tmux new-session -d -s glm-mtp-verifier-l24-next 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=0 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
  --trace_layers 20,21,22,23,24,25,26,27 \
2>&1 | tee GLM/logs/glm_mtp_target_verifier_l24_next.log'
```

4. Based on the layer-24 substage:

- If divergence begins at MLA output, inspect `forward_cache_latent` for
  `seqlen > 1` versus `seqlen == 1`: RoPE positions, causal mask, latent cache
  write/read ordering, dtype conversion, and whether b12x pack/extend branches
  differ.
- If divergence begins at MLP output, inspect MoE routing/scatter/gather for
  batch/sequence-length sensitivity.
- If layer 24 input already diverges after a denser trace of layers 20-24,
  move earlier with binary search.

5. Only after target-only verifier passes:

- remove or gate `mtp_force_reject` behind an explicit env
- start with `num_draft_tokens=1`
- tiny prompt, 8 generated tokens
- then one 16k quality-gated fast-iterate benchmark

## Non-goals

- Do not report MTP speed or acceptance rate.
- Do not run broad context sweeps.
- Do not change placement.
- Do not touch gallama serving correctness while debugging this, except to stop
  and restart the temporary serving session when the GPUs are needed.
- Do not remove `mtp_force_reject` until target-only verifier identity is
  proven.

