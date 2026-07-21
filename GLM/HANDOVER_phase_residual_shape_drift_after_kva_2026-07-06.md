# GLM-5.2 Residual Shape-Drift Handover After `kv_a` Reconstruct - 2026-07-06

## Objective

Continue the cached-vs-recompute correctness investigation after confirming that
`kv_a_proj_with_mqa` packed EXL3 shape drift is real and locally fixable.

The next question is:

```text
After all GLM MLA `kv_a_proj_with_mqa` calls use the stable reconstruct/HGEMM
path, where is the first remaining full-prefix no-cache vs cached decode drift?
```

Do not resume MTP promotion work in this phase. MTP remains gated until the base
target cached path is bounded or fixed.

## Current State

Latest relevant commit:

```text
a2cfd04 Add GLM targeted reconstruct controls
```

Recent commit trail:

```text
a2cfd04 Add GLM targeted reconstruct controls
68771bc Add GLM kv_a linear parity probe
351ed1d Add GLM RoPE parity diagnostics
5240bee Add GLM RoPE cache drift handover
d8f8199 Add GLM cache recompute diagnostics
```

Latest logged entries:

```text
GLM/experiment_result.md
2026-07-06 23:14 +08 - ExLlama mini RoPE parity probe localizes layer-0 drift to `kv_a_proj_with_mqa`
2026-07-06 23:20 +08 - Linear-only parity confirms packed EXL3 shape drift in `kv_a_proj_with_mqa`
2026-07-06 23:25 +08 - Targeted `kv_a` reconstruct fixes layer-0 latent boundary but not final logits
```

New / changed diagnostics:

```text
GLM/probe_exl_layer0_mla_cache_vs_recompute.py
GLM/probe_exl_kv_a_linear_shape_parity.py
```

## What Was Proven

### RoPE and latent cache are not the first problem

Mini model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6
```

Dense latent, DSA/b12x/graphs off, layer 0, prefix case `initial`.

RoPE metadata showed both paths use the same final-token position:

```text
recompute resolved positions: [0..28], final token 28
cached positions/cache_seqlens: [28], resolved final token 28
rope_sin max_abs_diff=0 mean_abs_diff=0 cosine=1
rope_cos max_abs_diff=0 mean_abs_diff=0 cosine=1.0000001
```

Paged latent cache write/read was exact for the cached final token:

```text
cached.latent_fresh_half_vs_latent_write max_abs_diff=0 mean_abs_diff=0
cached.latent_write_last_vs_read_last    max_abs_diff=0 mean_abs_diff=0
```

### `kv_a_proj_with_mqa` packed EXL3 shape drift is confirmed

Linear-only parity probe:

```text
GLM/probe_exl_kv_a_linear_shape_parity.py
GLM/logs/glm_exl_mini_kv_a_linear_shape_parity_20260706.log
```

Same captured final hidden row, same weights:

```text
full shape: [1, 29, 6144], compare final row
row shape : [1, 1, 6144]
```

Default packed EXL3 path reproduces the earlier mismatch:

```text
packed.raw_padded max_abs_diff=0.00390625 mean_abs_diff=7.5232892e-05
packed.unpadded   max_abs_diff=0.00390625 mean_abs_diff=8.3592102e-05
packed.k_rope     max_abs_diff=0.00390625 mean_abs_diff=0.00042192638
packed.full_repeat max_abs_diff=0
packed.row_repeat  max_abs_diff=0
```

Forced reconstruct/HGEMM makes full-shape vs row-shape output bit-exact:

```text
reconstruct.raw_padded max_abs_diff=0 mean_abs_diff=0
reconstruct.unpadded   max_abs_diff=0 mean_abs_diff=0
reconstruct.k_rope     max_abs_diff=0 mean_abs_diff=0
```

Conclusion: this is deterministic shape-dependent packed-kernel numeric drift,
not stochastic corruption.

### Targeted `kv_a` reconstruct fixes layer-0 MLA latent boundary

Logs:

```text
GLM/logs/glm_exl_mini_layer0_kva_reconstruct_cache_vs_recompute_20260706.log
GLM/logs/glm_exl_mini_all_kva_reconstruct_cache_vs_recompute_20260706.log
GLM/logs/glm_exl_mini_global_reconstruct_cache_vs_recompute_20260706.log
```

Layer-0 selected `kv_a` reconstruct:

```text
kv_a_proj_raw_padded max_abs_diff=0
kv_a_proj_unpadded   max_abs_diff=0
c_kv_pre_norm        max_abs_diff=0
k_rope_from_kv_a     max_abs_diff=0
kv_norm_output       max_abs_diff=0
k_rope_pre/post      max_abs_diff=0
latent_fresh_half    max_abs_diff=0
recompute.latent_fresh_half_vs_cached.latent_read max_abs_diff=0
recon_attn           max_abs_diff=0
recon_pre_o_proj     max_abs_diff=0
```

All-layer `kv_a` reconstruct also keeps the layer-0 latent boundary exact:

```text
patched_layers=3
k_rope_pre/post max_abs_diff=0
latent_fresh_half max_abs_diff=0
```

### But final logits still drift

Packed baseline:

```text
final_logits max_abs_diff=0.012695312 mean_abs_diff=0.0020264871 cosine=0.99999368
```

Layer-0 `kv_a` reconstruct:

```text
final_logits max_abs_diff=0.015625 mean_abs_diff=0.0020232226 cosine=0.99999285
```

All-layer `kv_a` reconstruct:

```text
final_logits max_abs_diff=0.014648438 mean_abs_diff=0.0021300935 cosine=0.9999935
```

Global reconstruct control is not useful:

```text
global reconstruct final_logits max_abs_diff=0.015625 mean_abs_diff=0.002170004 cosine=0.99999309
q_rope_pre max_abs_diff=0.00390625 mean_abs_diff=0.00011576251
Q max_abs_diff=0.001953125 mean_abs_diff=1.2881314e-05
```

Conclusion: `kv_a_proj_with_mqa` is a real local culprit but not the only
cached-vs-recompute drift source. Do not switch all linears to reconstruct.

## Next Best Step

Use a layer-boundary drift probe with the all-layer `kv_a` reconstruct policy
enabled, then identify the first remaining transformer-block event that exceeds
threshold.

Target question:

```text
After `kv_a_proj_with_mqa` is neutralized, does residual drift first appear in:
- Q projections (`q_a_proj` / `q_b_proj`)?
- attention output projection (`o_proj`)?
- MLP projections?
- norm/residual amplification of an earlier tiny difference?
```

Start on the EXL3 mini model before touching the full 2.25bpw/3.0bpw model.

## Recommended Implementation

Add a diagnostic-only flag to:

```text
GLM/probe_mtp_internal_drift.py
```

Suggested flag:

```text
--force_all_kv_a_reconstruct
```

Implementation shape:

1. Add the same helper used in `GLM/probe_exl_layer0_mla_cache_vs_recompute.py`:

```python
def install_kv_a_reconstruct_all(model: Model) -> int:
    patched = 0

    def make_forced(orig_forward):
        def forced_kv_a_forward(_linear_self, x, params):
            call_params = dict(params)
            call_params["reconstruct"] = True
            return orig_forward(x, call_params)
        return forced_kv_a_forward

    for module in model.modules:
        attn = getattr(module, "attn", None)
        linear = getattr(attn, "kv_a_proj_with_mqa", None)
        if linear is None:
            continue
        orig_forward = linear.forward
        linear.forward = types.MethodType(make_forced(orig_forward), linear)
        patched += 1
    return patched
```

2. Install it after `model.load(...)` and before running recompute/cached:

```python
if args.force_all_kv_a_reconstruct:
    patched = install_kv_a_reconstruct_all(model)
    print(f"[kv_a_reconstruct_all] patched_layers={patched}", flush=True)
```

3. Use `--level layer` on the mini model with all layers traced.

The existing `probe_mtp_internal_drift.py` already has layer-boundary tracing
via `export_block_trace_layers`; reuse that rather than writing a new layer
probe unless it blocks.

## Suggested Mini Command

Run in tmux and log output:

```bash
tmux new-session -d -s glm-mini-drift-after-kva-recon \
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
     GLM/probe_mtp_internal_drift.py \
       -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
       --model_label mini-kva-recon \
       --reserve 4 --placement_yaml "" --max_chunk 512 \
       --prefix_case initial --zero_target_cache \
       --level layer --diff_threshold 1e-5 \
       --force_all_kv_a_reconstruct \
   2>&1 | tee GLM/logs/glm_mini_drift_after_kva_recon_20260706.log \
              /home/remichu/logs/glm-mini-drift-after-kva-recon.log'
```

Notes:

- `probe_mtp_internal_drift.py` defaults to the full 3.0bpw model, so the mini
  command must override `-m`.
- If `--placement_yaml ""` is not already handled correctly in that probe, use
  `segment_topology_yaml=args.placement_yaml or None` like the other probes.
- Keep `EXL3_GEMV_BSZ1=0` for continuity with the existing evidence.
- This is correctness-only; record prefill/decode tok/s as N/A.

## How To Interpret The Output

Look for:

```text
[summary] first_divergent_layer_boundary=layer=N event=...
```

If the first remaining event is:

- `attn_out`: inspect Q-side projections and `o_proj` next.
- `mlp_norm`: likely attention/residual drift is entering the MLP; inspect prior
  `attn_out` / residual events at a lower threshold.
- `mlp_out`: inspect MLP packed linears (`gate_proj`, `up_proj`, `down_proj` or
  local GLM names).
- `layer_input` at layer > 0: the previous layer output is the true source.

Do not conclude that higher bpw is needed until a specific additional projection
family is identified.

## What Not To Do

- Do not re-quantize the full model yet.
- Do not promote MTP or turn off `mtp_force_reject`.
- Do not switch every EXL3 linear to reconstruct; the global reconstruct control
  introduced Q-side drift and did not improve final logits.
- Do not chase RoPE position plumbing or paged latent cache corruption for this
  reproducer; those were ruled out by the mini diagnostics.
- Do not treat mini final-logit drift as deployment failure by itself. The mini
  is a microscope for drift localization; the full 2.25bpw/3.0bpw model still
  needs its own gated validation after a targeted policy is found.

## Logging Requirement

After every run, update:

```text
GLM/experiment_result.md
```

Include:

- date/time
- exact command
- model path
- HF vs ExLlama mode
- cache mode: full-prefix no-cache vs prefill+single-token cached
- prefix token count and cached decode `cache_pos`
- GPU/device settings
- sparse/DSA/b12x/graph flags
- whether `--force_all_kv_a_reconstruct` was enabled and how many layers patched
- first divergent layer/event after `kv_a` reconstruct
- final logits/top-k metrics
- conclusion and next action
- `prefill/decode tok/s: N/A`

