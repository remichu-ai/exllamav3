# GLM MTP Internal Drift Localization Plan

**Date:** 2026-07-06 +08
**Scope:** Localize the remaining 3.0bpw sparse-cached same-prefix distribution
drift before revisiting MTP acceptance.
**Status:** MTP remains gated. Start here after the same-prefix logit matrix
work in `GLM/MTP_TARGET_LOGIT_STABILITY_PLAN_2026-07-06.md`.

## Current finding

The 8-GPU 3.0bpw target is usable for correctness probes:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0
placement: GLM/glm5_2_placement_8gpu_3bpw.yaml
CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
reserve=8,8,2,1,1,1,1,1
layer split=24/24/7/5/5/5/4/4
```

3.0bpw removed the major 2.25bpw dense-cached instability:

- dense recompute: stable on inspected prefixes
- dense cached: stable on inspected prefixes
- sparse recompute: stable on inspected prefixes
- sparse cached: argmax can be stabilized with graph flags off, but the
  same-prefix logit distribution still drifts across repeats

Graph-off + one throwaway cached warmup result:

```text
case=sparse_cached_graph_off_warmup1
initial argmaxes: 334,334,334
initial run1 vs measured run0: JS=0.067, top20_overlap=14/20
initial run2 vs measured run0: JS=0.035, top20_overlap=12/20
```

This means the remaining issue is not just first-use graph capture or an argmax
near-tie. The next task is to locate where cached and no-cache paths first
diverge internally.

## Goal

Find the first boundary where same-prefix cached inference diverges from
no-cache recompute under the 3.0bpw sparse graph-off configuration.

The answer should be one of:

- cache population / prefill differs before decode starts
- decode attention differs inside an MLA/DSA layer
- layer-split segment handoff differs
- hidden state matches through the model but epilog/lm-head differs
- drift is only final-logit scale/noise with no meaningful hidden-state drift

## Probe to add

Add a new diagnostic probe, suggested name:

```text
GLM/probe_mtp_internal_drift.py
```

It should reuse the helpers from `GLM/probe_mtp_same_prefix_logits.py` and
`GLM/probe_mtp_target_recompute_oracle.py` for:

- model/tokenizer loading
- fixed prompt construction
- cache construction
- cache zeroing
- runtime state reset
- same prefix case definitions

Start with only the `initial` prefix. Add other prefixes only after the first
boundary is identified.

## Required comparison modes

For the same fixed prefix, collect:

1. **No-cache recompute reference**
   - `attn_mode=flash_attn_nc`
   - full prompt/prefix tokens in one forward
   - graph flags off

2. **Cached path under test**
   - prefill `prefix_len = input_ids.shape[1] - 1`
   - decode the final prefix token with cache at `cache_pos=prefix_len`
   - graph flags off
   - zero cache before each measured attempt

Use the same exact input IDs and prefix. Do not compare generated sequences.

## Instrumentation levels

Implement in increasing depth. Stop when the first divergent boundary is found.

### Level 1: final logits and pre-lm-head hidden state

Capture for both paths:

- final logits top-20
- candidate logits for `334`, `14364`, `15680`
- final hidden state immediately before norm/lm-head if easy to hook
- `max_abs_diff`, `mean_abs_diff`, cosine similarity for hidden state
- `max_abs_diff`, `mean_abs_diff`, JS/KL/top20 overlap for logits

If hidden states match but logits diverge, focus on epilog/lm-head.

### Level 2: per-segment output checksums

Hook segment boundaries in segmented LS forward and print for each segment:

```text
segment=<name> device=<cuda:n> shape=<...> dtype=<...>
sum=<fp32> mean=<fp32> std=<fp32> norm=<fp32>
sha256_sample=<hash of small CPU float32 sample>
max_abs_diff_vs_ref=<...>
mean_abs_diff_vs_ref=<...>
cosine_vs_ref=<...>
```

Compare cached path vs no-cache path after each segment. The first segment with
large drift is the next target.

Use a bounded sample for hashes so logs stay readable:

```text
flatten hidden state, take first 4096 float32 values on CPU, hash bytes
```

### Level 3: per-layer output checksums inside first divergent segment

Only after Level 2 identifies a segment. Hook modules/layers within that segment
and compare post-layer outputs.

Print only the first divergent segment by default. Avoid logging every layer of
the whole model unless necessary.

## Environment for the first run

Run in tmux and log to both repo log and home log:

```bash
mkdir -p /home/remichu/logs GLM/logs
tmux new-session -d -s glm-mtp-internal-drift-3bpw \
  'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5 \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
   GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
   GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \
   GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
   GLM_DSA_SPARSE=1 GLM_DSA_GATHER=1 GLM_DSA_PREFILL_GATHER=1 \
   GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 \
   GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=0 \
   GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
   GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
   GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=0 \
   GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0 \
   GLM_F9_NONSM120_TF32=1 \
   /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
     GLM/probe_mtp_internal_drift.py \
       -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0 \
       --model_label 3.0bpw \
       --placement_yaml GLM/glm5_2_placement_8gpu_3bpw.yaml \
       --reserve 8,8,2,1,1,1,1,1 \
       --tensor_p --max_chunk 512 \
       --prefix_case initial \
       --zero_target_cache \
       --level segment \
   2>&1 | tee -a GLM/logs/glm_mtp_internal_drift_3bpw_20260706.log | \
   tee -a /home/remichu/logs/glm-mtp-internal-drift-3bpw.tmux.log'
```

## Success criteria

The next session should end with one of these concrete outcomes:

1. First divergent segment identified.
2. First divergent layer inside that segment identified.
3. Hidden state matches but logits diverge, making epilog/lm-head the target.
4. Probe cannot capture the required boundary without code changes; document
   exactly which model API boundary is missing.

Do not promote MTP based only on stable argmaxes. Promotion needs same-prefix
target distribution stability, or a clearly bounded near-tie explanation.

## What not to do yet

- Do not run broad performance benchmarks.
- Do not rerun 2.25bpw unless needed as a contrast after the 3.0 boundary is
  found.
- Do not change layer placement for speed.
- Do not re-enable MTP acceptance.
- Do not compare generated sequences after the first mismatch.

## Logging requirement

After every run, update `GLM/experiment_result.md` with:

- command/log path
- model path and placement
- GPU mask and reserve
- prefix case and token count
- graph flags
- cache size and max chunk
- segment/layer where divergence first appears
- final conclusion and next action

These are correctness probes; prefill/decode tok/s are N/A unless an explicit
benchmark is run.
