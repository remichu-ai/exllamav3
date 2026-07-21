# GLM-5.2 Attention Cache-vs-Recompute Phase Handover - 2026-07-06

## Objective

Start a new correctness phase focused on the earliest cached-vs-recompute drift
boundary in GLM-5.2 inference. The immediate question is whether the observed
ExLlama drift is expected numerical behavior for cached decode, or whether our
latent MLA cached path differs from the HF/reference behavior.

Do not resume MTP promotion work in this phase. MTP remains gated until the base
target path is stable or the remaining drift is bounded well enough to justify a
safe verifier policy.

## Current state

The latest logged result is:

```text
commit: 62b5513 Log GLM dense internal drift control
log: GLM/experiment_result.md, 2026-07-06 22:49 +08
```

Dense 3.0bpw cached-vs-recompute control under the same 8-GPU placement showed
that drift is not sparse-only:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0
placement: GLM/glm5_2_placement_8gpu_3bpw.yaml
CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
reserve: 8,8,2,1,1,1,1,1
env: dense latent control, b12x off, DSA off, graphs off
prefix_case: initial
prompt/prefix tokens: 29
cache_pos: 28
cache size: 512
```

Layer trace:

```text
layer=0 layer_input: exact match
layer=0 attn_out: max_abs_diff=3.0517578e-05 mean_abs_diff=1.0908019e-06
layer=13 mlp_norm: max_abs_diff=0.0010375977 mean_abs_diff=0.00019582365
layer=17 mlp_out: max_abs_diff=0.0051469803 mean_abs_diff=0.001036212
layer=23 layer_output: max_abs_diff=0.01171875 mean_abs_diff=0.001661282
final logits: same argmax 334, but max_abs_diff=3.9492188 mean_abs_diff=0.6153028
```

Conclusion from that run: exact embedding/layer input matches; tiny drift first
appears inside layer-0 attention output, then RMSNorm and MoE amplify it. Sparse
DSA, b12x, and CUDA graphs are not required to reproduce the issue.

## Working hypothesis

The most likely class of causes is a general latent cached-decode vs full-prefix
recompute numeric difference, not an MTP-specific or DSA-specific bug.

Important ExLlama code paths:

- `exllamav3/modules/mla.py::forward_nc_latent`
- `exllamav3/modules/mla.py::forward_cache_latent`
- `exllamav3/modules/mla.py::_project_latent`
- `exllamav3/modules/mla.py::_latent_rope`
- `exllamav3/modules/mla.py::_latent_attention_out`
- `exllamav3/modules/mla.py::_latent_write_paged`
- `exllamav3/modules/mla.py::_latent_read_paged`

Key difference to inspect:

- `forward_nc_latent()` computes full-prefix attention directly from freshly
  projected latent tensors.
- `forward_cache_latent()` writes `latent_new = torch.cat([c_kv, k_rope]).half()`
  into the paged cache, reads the prefix back, and runs single-token attention
  over cached latent rows.

That half-cache write/read and single-token attention path can plausibly create
the layer-0 `~3e-05` drift that later norms/MoE amplify. This is only a
hypothesis; prove or disprove it.

## Reference implementation availability

The repaired HF-reference mini model exists and should be used first:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx
```

Use this mini, not the original Phase 1 mini, because the original omitted DSA
indexer tensors and HF initialized missing indexer weights randomly.

Installed Transformers already has GLM-MoE-DSA support:

```text
transformers version: 5.12.0
config model_type: glm_moe_dsa
architecture: GlmMoeDsaForCausalLM
source:
/home/remichu/miniconda3/envs/exl_glm/lib/python3.12/site-packages/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py
```

Relevant HF classes/functions:

- `GlmMoeDsaForCausalLM`
- `GlmMoeDsaModel`
- `GlmMoeDsaDecoderLayer`
- `GlmMoeDsaAttention`
- `GlmMoeDsaIndexer`
- `DynamicCache`

## Phase plan

### Step 1 - HF mini cached-vs-full-prefix oracle

Build a small HF-only probe that compares the same fixed prefix using:

1. full-prefix forward with no cache
2. prefill first `prefix_len - 1` tokens with cache, then decode the final token
   with `past_key_values`

Use the repaired mini and the same `initial` prefix case if convenient. The
exact token IDs can be reused from existing helpers in:

```text
GLM/probe_mtp_same_prefix_logits.py
GLM/probe_mtp_target_recompute_oracle.py
```

Capture at least:

- final logits for the last token
- top-20 overlap
- `max_abs_diff`, `mean_abs_diff`, cosine, KL/JS if helper exists
- hidden state after each decoder layer if practical
- attention output for layer 0 if practical

Success criterion:

- If HF cached-vs-full-prefix is tight, ExLlama's cached latent path is suspect.
- If HF also drifts materially, exact cached-vs-full-prefix identity is not a
  valid oracle; then characterize tolerated HF drift and compare ExLlama drift
  against that.

Suggested output log:

```text
GLM/logs/glm_hf_cache_vs_recompute_mini_20260706.log
```

This is a correctness probe, not a benchmark; prefill/decode tok/s are N/A.

### Step 2 - ExLlama mini/full layer-0 MLA internal diff

After the HF oracle result, add a focused ExLlama diagnostic around layer-0
attention internals. Start on the repaired mini if it is easier, then repeat on
3.0bpw full only if the mini reproduces the relevant drift.

Capture no-cache vs cached tensors at these boundaries:

```text
input to layer 0 attention
q_nope_abs
q_rope before/after RoPE
c_kv
k_rope before/after RoPE
Q
latent_new before cache write
latent read back from paged cache
scores
attn
out_pv / PV
V-decompressed out_h
attention output before o_proj
attention output after o_proj
```

First local hypothesis test:

- Compare freshly computed `latent_new` against the paged-cache readback at the
  same logical positions.
- Force the no-cache path to use the same half latent representation as the
  cached path for one diagnostic run.
- If this collapses the layer-0 `attn_out` diff, the drift is mostly expected
  cache quantization/path parity.
- If it does not, inspect RoPE positions, causal mask, score matmul dtype, and
  softmax/PV dtype differences.

Suggested output logs:

```text
GLM/logs/glm_exl_mini_layer0_mla_cache_vs_recompute_20260706.log
GLM/logs/glm_exl_3bpw_layer0_mla_cache_vs_recompute_20260706.log
```

### Step 3 - Decide whether to fix, bound, or avoid

Based on Step 1 and Step 2:

- If ExLlama has a clear bug relative to HF, fix the earliest wrong boundary and
  rerun the same probe.
- If ExLlama drift is explained by intentional half-cache representation, decide
  whether to accept it, use a higher-precision debug/cache path for MTP verifier
  correctness, or make recompute use cache-equivalent precision when comparing.
- If HF itself drifts similarly, stop using cached-vs-full-prefix exact equality
  as an oracle and switch to HF-calibrated tolerances plus generation stability.

## What not to do in this phase

- Do not re-enable active GLM MTP acceptance.
- Do not use speed-only results as correctness evidence.
- Do not start with the full 78-layer HF model; use the repaired 4-layer HF mini
  first.
- Do not debug DSA top-k first. Dense DSA-off already reproduces the first drift.
- Do not change layer placement for speed.

## Logging requirement

After every probe, update:

```text
GLM/experiment_result.md
```

Each entry should include:

- date/time
- exact command
- model path
- HF vs ExLlama mode
- cache mode: full-prefix no-cache vs prefill+single-token cached
- prefix/token counts and cache position
- GPU/device settings
- whether sparse/DSA/b12x/graphs are enabled
- first divergent boundary
- final logits/top-k metrics
- conclusion and next action

Because these are correctness probes, explicitly state:

```text
prefill/decode tok/s: N/A
```

