# GLM-5.2 Attention RoPE Cache-vs-Recompute Handover - 2026-07-06

## Objective

Continue the attention cache-vs-recompute correctness phase, now focused on the
RoPE / `k_rope` boundary in GLM latent MLA.

The previous hypothesis that paged latent cache write/readback was the likely
earliest issue is not supported by the mini diagnostic. The next question is:

```text
Why does the layer-0 `k_rope` / latent key row differ when the same final token
is computed inside a full-prefix no-cache forward versus as a single-token
cached decode?
```

Do not resume MTP promotion work in this phase. MTP remains gated until the base
target cached path is bounded or fixed.

## Current State

Latest relevant commit:

```text
d8f8199 Add GLM cache recompute diagnostics
```

Latest logged entries:

```text
GLM/experiment_result.md
2026-07-06 23:20 +08 - HF mini cache-vs-recompute oracle
2026-07-06 23:44 +08 - ExLlama EXL3 mini dense cache-vs-recompute layer trace
2026-07-06 23:52 +08 - ExLlama EXL3 mini layer-0 MLA cache internals
```

New probes added:

```text
GLM/probe_hf_cache_vs_recompute_mini.py
GLM/probe_exl_layer0_mla_cache_vs_recompute.py
```

Small helper change:

```text
GLM/probe_mtp_internal_drift.py
```

An empty `--placement_yaml ""` now disables segmented placement, which is useful
for single-GPU mini diagnostics.

## Results So Far

### HF repaired mini oracle

Model:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx
```

Log:

```text
GLM/logs/glm_hf_cache_vs_recompute_mini_20260706.log
```

HF full-prefix no-cache vs prefill+single-token cached decode is not bit-exact,
but the drift is tiny:

```text
full argmax=19613
cached argmax=19613
logits max_abs_diff=0.03125 mean_abs_diff=0.0052105589
cosine=0.99998051 KL=3.5040066e-05 JS=8.8102674e-06
top20_overlap=20/20
first_divergent_boundary=layer0.attn_out
layer0.input max_abs_diff=0
layer0.attn_out max_abs_diff=1.5258789e-05 mean_abs_diff=7.5645703e-09
```

Conclusion: exact cached-vs-recompute equality is not a valid bitwise oracle,
but HF drift on the repaired mini is small and distribution-preserving.

### ExLlama EXL3 mini layer trace

Model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6
```

Log:

```text
GLM/logs/glm_exl_mini_internal_drift_dense_20260706.log
```

Dense latent, DSA/b12x/graphs off:

```text
recompute argmax=19613
cached argmax=19613
final logits max_abs_diff=0.012695312 mean_abs_diff=0.0020264871
KL=4.0752275e-06 JS=9.8269629e-07 top20_overlap=20/20
first_divergent_layer_boundary=layer=0 event=attn_out
layer0.layer_input max_abs_diff=0
layer0.attn_norm max_abs_diff=0
layer0.attn_out max_abs_diff=6.1035156e-05 mean_abs_diff=1.217617e-06
```

Conclusion: the EXL3 mini reproduces the same first boundary (`layer0
attn_out`) but remains tightly bounded over only four layers.

### ExLlama layer-0 MLA internals

Log:

```text
GLM/logs/glm_exl_mini_layer0_mla_cache_vs_recompute_20260706.log
```

Key result: cached paged latent write/readback is exact for the decoded final
token. The larger early delta appears in `k_rope` / latent key construction
before cache read:

```text
q_nope_abs max_abs_diff=1.8994324e-06 mean_abs_diff=1.8882842e-07
q_rope_pre max_abs_diff=0
c_kv max_abs_diff=7.6293945e-06 mean_abs_diff=1.0039657e-06
k_rope_pre max_abs_diff=0.00390625 mean_abs_diff=0.00042192638
Q max_abs_diff=1.8994324e-06 mean_abs_diff=1.6784749e-07
k_rope_post max_abs_diff=0.00390625 mean_abs_diff=0.00045181811
latent_fresh_half max_abs_diff=0.00390625 mean_abs_diff=5.1094426e-05
```

Direct latent-cache checks:

```text
recompute.latent_fresh_half_vs_cached.latent_read
  max_abs_diff=0.00390625 mean_abs_diff=1.7618768e-06
cached.latent_fresh_half_vs_latent_write
  max_abs_diff=0 mean_abs_diff=0
cached.latent_write_last_vs_read_last
  max_abs_diff=0 mean_abs_diff=0
```

Reconstructed dense attention from recorded `Q` and latent rows:

```text
recon_scores max_abs_diff=0.00096845627 mean_abs_diff=3.3395558e-05
recon_attn max_abs_diff=9.1955066e-05 mean_abs_diff=6.3388543e-06
recon_PV max_abs_diff=1.4598481e-06 mean_abs_diff=2.1023779e-07
recon_out_h max_abs_diff=6.8405643e-07 mean_abs_diff=5.1419807e-08
recon_pre_o_proj max_abs_diff=3.8146973e-06 mean_abs_diff=5.0378731e-08
```

Conclusion: do not focus first on paged latent cache corruption. The cache
write/read path is exact in this diagnostic. Focus next on RoPE input and
position parity for `k_rope`.

## Relevant Code Paths

Primary ExLlama paths:

```text
exllamav3/modules/mla.py::_project_latent
exllamav3/modules/mla.py::_latent_rope
exllamav3/modules/mla.py::forward_nc_latent
exllamav3/modules/mla.py::forward_cache_latent
```

Relevant probe:

```text
GLM/probe_exl_layer0_mla_cache_vs_recompute.py
```

Current probe already monkeypatches the selected MLA module and records:

```text
q_nope_abs
q_rope_pre
c_kv
k_rope_pre
q_resid
Q
k_rope_post
latent_fresh_float
latent_fresh_half
latent_write
latent_read
reconstructed scores/attn/PV/out_h/pre_o_proj
```

The next edit should extend it to record RoPE inputs explicitly.

## Next Step - RoPE Parity Probe

Start with the same EXL3 mini, same dense latent env, layer 0, prefix case
`initial`.

Use the existing command shape:

```bash
tmux new-session -d -s glm-exl-layer0-rope-cache \
  'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
   GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \
   GLM_MLA_B12X_LATENT=0 GLM_MLA_B12X_EXTEND=0 \
   GLM_DSA_SPARSE=0 GLM_DSA_GATHER=0 GLM_DSA_PREFILL_GATHER=0 \
   GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 \
   GLM_IDX_SCORE_KERNEL=0 GLM_IDX_SCORE_GRAPH=0 \
   GLM_MLA_DECODE_EINSUM_FP16=1 EXL3_GEMV_BSZ1=0 \
   /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
     GLM/probe_exl_layer0_mla_cache_vs_recompute.py \
       -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
       --reserve 4 --placement_yaml "" --max_chunk 512 \
       --prefix_case initial --layer 0 --zero_target_cache \
   2>&1 | tee GLM/logs/glm_exl_mini_layer0_rope_cache_vs_recompute_20260706.log \
              /home/remichu/logs/glm-exl-layer0-rope-cache.log'
```

Before running, extend the probe or add a nearby probe to capture:

- raw `params` position metadata consumed by `_apply_rope`
- resolved position IDs for full-prefix no-cache and cached final-token decode
- RoPE `sin` / `cos` slices used for the final token
- `q_rope` and `k_rope` immediately before rotation
- `q_rope` and `k_rope` immediately after rotation
- dtype of every RoPE operand and whether the operation is done in half, bf16,
  or float

The target comparison is the final token only:

```text
full-prefix token index 28
cached decode cache_pos 28
```

Expected cases:

1. If position IDs or sin/cos slices differ, fix position plumbing first.
2. If RoPE inputs are equal but rotated `k_rope` differs, inspect `_apply_rope`
   dtype/path differences between seqlen 29 and seqlen 1.
3. If rotated `k_rope` is equal after a forced common dtype/path but default
   remains different, decide whether to normalize the production path or only
   bound this as expected numeric drift.

## Useful Hypothesis Tests

### Force same RoPE position

For a diagnostic run only, force cached decode RoPE to use the same absolute
position ID that full-prefix uses for token 28. If the delta collapses, the bug
is position plumbing.

### Force same RoPE dtype

For a diagnostic run only, make both no-cache and cached decode apply RoPE in
float32, then downcast to the existing downstream dtype. If the delta collapses,
the drift is dtype/path dependent, not a semantic position bug.

### Force full-prefix-style single-token slice

For a diagnostic run only, compute the final token's `k_rope` through the same
full-prefix RoPE tables/slices used in recompute, then feed that row into the
cached attention reconstruction. If scores/attention collapse, the remaining
drift is isolated to RoPE.

## What Not To Do

- Do not resume active MTP acceptance.
- Do not debug DSA top-k first; DSA is off in the reproducer.
- Do not debug b12x or CUDA graphs first; both are off in the reproducer.
- Do not chase paged latent cache corruption unless a new probe contradicts the
  exact write/read result above.
- Do not use speed numbers as correctness evidence. These probes are
  correctness-only; record `prefill/decode tok/s: N/A`.

## Logging Requirement

After every RoPE probe, update:

```text
GLM/experiment_result.md
```

Each entry must include:

- date/time
- exact command
- model path
- HF vs ExLlama mode
- cache mode: full-prefix no-cache vs prefill+single-token cached
- prefix token count and cached decode `cache_pos`
- GPU/device settings
- sparse/DSA/b12x/graph flags
- first divergent RoPE boundary
- final logits/top-k metrics if a full model forward is run
- conclusion and next action
- `prefill/decode tok/s: N/A`
