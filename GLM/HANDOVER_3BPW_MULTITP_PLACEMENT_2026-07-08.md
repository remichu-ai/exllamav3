# Handover — GLM-5.2 3.0bpw multi-TP placement probe (2026-07-08)

## Continuation update (2026-07-08 later)

Blocker fixed and validated. Root cause was the 64 MiB TP shared-memory arena overflow path: at 2048-token chunks the LS→tail-TP hidden state is ~50 MiB (`1 x 2048 x 6144 fp32`), and `SMProducer.send()` fell back to embedding a CUDA `shared_tensor` in the multiprocessing payload. Workers then failed unpickling with CUDA IPC (`pidfd_getfd: Operation not permitted`). Fixes made after this handover:

- `exllamav3/model/model_tp.py`: drop process-local `params["dev_cache"]` before TP dispatch and add env-gated `EXL_TP_DEBUG_CUDA_IPC=1` recursive CUDA-payload scanner.
- `exllamav3/model/model_tp_shared.py`: make the overflow `share_memory` fallback CPU-only (`tensor.detach().cpu().contiguous().share_memory_()`) so multiprocessing never receives CUDA tensors.

Validation:

- `py_compile` passed for `model_tp.py` and `model_tp_shared.py`.
- 8k: `GLM/logs/glm_3bpw_multitp_8k_fixed2_20260708.log` — `368.8` prefill tok/s, TTFT `22.210s`, `18.52` decode tok/s, coherent generation (`unique=28`).
- 16k: `GLM/logs/glm_3bpw_multitp_16k_fixed_20260708.log` — `375.7` prefill tok/s, TTFT `43.611s`, `17.79` decode tok/s, coherent generation (`unique=29`).

Conclusion: topology works but is slower than all-LS 3.0bpw MUL1 16k baseline (`1032.2` prefill / `22.59` decode). Do not promote; treat as negative placement data unless future work avoids the large LS→TP hidden-state handoff or changes the topology substantially.

## Continuation update — pure uneven TP8 probe (2026-07-08 later)

Pure uneven TP8 was tested after patching `GLM/bench_step3_decode_vs_ctx.py` to honor `--tensor_p` without a placement YAML and to pass `--tp_backend` / TP max-parallelism knobs.

Results:

- Naive pure TP8 + b12x sparse prefill (`GLM_MLA_B12X_EXTEND=1`) loads, but fails at first prefill because uneven attention head shards are not multiples of b12x HPB=16 (`got 18`, `got 6`). Log: `GLM/logs/glm_pure_tp8_3bpw_mul1_16k_20260708.log`.
- Naive pure TP8 + native backend + b12x prefill off reaches runtime but hits CPU all-reduce synchronization timeouts and 3090 OOM. Log: `GLM/logs/glm_pure_tp8_3bpw_mul1_16k_noextend_20260708.log`.
- Pure TP8 + NCCL + b12x prefill off + `max_chunk=512` + reserve `8,8,4,2,2,2,2,2` completes coherently, but is slow: `201.1` prefill tok/s, TTFT `81.463s`, `14.22` decode tok/s. Log: `GLM/logs/glm_pure_tp8_nccl_3bpw_mul1_16k_headroom_noextend_20260708.log`.
- Attempting `--tp_max_parallelism_attn 4` to force b12x-compatible attention shard sizes fails at load because zero-attention-shard workers still import MLA and hit `qmap=None` in `MLA.__init__`. Log: `GLM/logs/glm_tp8_attn4_nccl_3bpw_mul1_16k_20260708.log`.

Conclusion: uneven TP8 is real and runs, but not competitively in current form. The next plausible TP direction is to fix zero-shard MLA import and/or add head-aligned attention placement so b12x prefill can stay on while MoE/MLP remain uneven across all 8 GPUs. Until then, all-LS 3.0bpw MUL1 remains much faster (`1032.2`/`22.59` baseline vs completed pure TP8 `201.1`/`14.22`).

## Continuation update — head-aligned TP8 probe (2026-07-08 later)

Zero-attention-shard MLA import/forward support was added so ranks with zero local attention heads can load and contribute zeros to the attention all-reduce. Head-aligned attention TP placement YAMLs were added:

- `GLM/glm5_2_tp8_attn4_headaligned.yaml`: 16 heads on cuda:0/1/2/3, zero on cuda:4-7.
- `GLM/glm5_2_tp8_attn2_headaligned.yaml`: 32 heads on cuda:0/1, zero on cuda:2-7.

Results:

- `--tp_max_parallelism_attn 4` without explicit placement still failed b12x HPB=16 because allocator picked uneven head shards (`got 26`). Log: `GLM/logs/glm_tp8_attn4_nccl_fix_3bpw_mul1_16k_20260708.log`.
- attn4 head-aligned, `max_chunk=2048`: OOM on 24GB rank during load. Log: `GLM/logs/glm_tp8_attn4_yaml64_nccl_3bpw_mul1_16k_20260708.log`.
- attn2 head-aligned, `max_chunk=2048`: OOM on 24GB rank during load. Log: `GLM/logs/glm_tp8_attn2_yaml_nccl_3bpw_mul1_16k_20260708.log`.
- attn2 head-aligned, `max_chunk=512`: completed but generation failed (`unique=6`, repeated digits/spaces/newlines). Speed was `593.4` prefill tok/s, TTFT `27.609s`, `16.81` decode tok/s, but speed does not count due bad quality. Log: `GLM/logs/glm_tp8_attn2_yaml_nccl_3bpw_mul1_16k_chunk512_20260708.log`.
- attn4 head-aligned, `max_chunk=512`: still OOM on 4090 attention/cache allocation. Log: `GLM/logs/glm_tp8_attn4_yaml64_nccl_3bpw_mul1_16k_chunk512_20260708.log`.

Conclusion: head-aligned b12x TP8 is partially runnable but not promotable. The only completed b12x-on variant fails generation quality and remains slower than all-LS. Next useful work would be a correctness investigation of zero-attention-shard GLM MLA/DSA side channels, or moving away from full-model TP toward true MoE EP.

## Context

Meo wants to test placement for the production **GLM-5.2 3.0bpw MUL1** quant using same-generation TP groups:

- TP group over the two RTX PRO 6000 Blackwell cards
- 5090 / 4090 as layer-split middle
- TP group over all four RTX 3090 cards

This is in repo `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch currently at commit `01af5b2`.

Read first:

- `AGENTS.md` repo instructions
- `GLM/README.md`
- latest entries in `GLM/experiment_result.md`

## Commits from this session

- `a45de80 Probe 3bpw TP placement`
  - Added initial 3.0bpw TP+PP probe YAMLs.
  - Fixed TP-import-only `None` config bugs in `Module` and `LinearEXL3`.
  - Fixed GLM DSA top-k transfer target-device handling for TP worker device ordinals.
- `01af5b2 Probe multi-TP 3bpw placement`
  - Added multi-TP topology and equal-attention split YAMLs.
  - Added partial segmented/TP param plumbing for `positions` and `_glm_dsa_topk` across TP boundaries.
  - Logged results in `GLM/experiment_result.md`.

## Files added/changed

New placement/probe files:

- `GLM/glm5_2_placement_3bpw_tp2pp_6gpu.yaml`
- `GLM/glm5_2_placement_3bpw_tp2pp_8gpu.yaml`
- `GLM/glm5_2_placement_3bpw_tp2pp_blackwell_3090tp.yaml`
- `GLM/tp2_attn_equal.yaml`
- `GLM/tp4_3090_attn_equal.yaml`

Code touched:

- `exllamav3/modules/module.py`
- `exllamav3/modules/quant/exl3.py`
- `exllamav3/modules/mla.py`
- `exllamav3/model/model_segmented.py`
- `exllamav3/model/model_tp.py`
- `exllamav3/model/model_tp_fn.py`

## Current target topology

`GLM/glm5_2_placement_3bpw_tp2pp_blackwell_3090tp.yaml`:

```yaml
segments:
  - {kind: tp, name: blackwell_tp, devices: [0, 1], layers: [0, 48], output_device: 0,
     options: {tp_backend: nccl, moe_tensor_split: true, placement_yaml: GLM/tp2_attn_equal.yaml}}
  - {kind: ls, name: rtx5090_mid, devices: [2], layers: [48, 55]}
  - {kind: ls, name: rtx4090_mid, devices: [3], layers: [55, 60]}
  - {kind: tp, name: rtx3090_tail_tp, devices: [4, 5, 6, 7], layers: [60, 78], output_device: 7,
     options: {tp_backend: nccl, moe_tensor_split: true, placement_yaml: GLM/tp4_3090_attn_equal.yaml}, include_epilog: true}
```

Current completed-rig visible mapping:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
cuda:0 = phys0 RTX PRO 6000 Blackwell
cuda:1 = phys6 RTX PRO 6000 Blackwell
cuda:2 = phys7 RTX 5090
cuda:3 = phys2 RTX 4090
cuda:4 = phys1 RTX 3090
cuda:5 = phys3 RTX 3090
cuda:6 = phys4 RTX 3090
cuda:7 = phys5 RTX 3090
```

## What worked

### P2P checks

Blackwell pair (`CUDA_VISIBLE_DEVICES=0,6`):

- peer access true both directions
- NCCL all-reduce mostly ~`9 us`, with one anomalous `64 us` at 12 KiB

Representative 3090 pair (`CUDA_VISIBLE_DEVICES=1,3`):

- peer access true both directions
- D2D copy floor ~`8-9 us`
- NCCL all-reduce: `12.59 us` at 16 KiB, `28.05 us` at 64 KiB, one anomalous `73.78 us` at 12 KiB
- GLOO is slow/CPU-staged; keep `tp_backend: nccl`

### Multi-TP topology load

The multi-TP topology loaded successfully at 8k after adding equal attention split YAMLs:

```text
[segmented] loaded. output_device=None
[load] autosplit in 203.4s
```

Attention split overrides printed:

```text
attn: 48 allocation(s), sample=model.layers.0.self_attn, total=64 heads cuda:0=32 cuda:1=32
attn: 18 allocation(s), sample=model.layers.60.self_attn, total=64 heads cuda:4=16 cuda:5=16 cuda:6=16 cuda:7=16
```

The equal splits are required because automatic uneven MLA attention splitting produced local head counts that were not compatible with b12x prefill assumptions (`HPB=16`).

## What failed / current blocker

No throughput/correctness number yet.

The current 8k smoke loads, then first sparse prefill fails before timing. Final log:

- `GLM/logs/glm_3bpw_multitp_8k_20260708.log`

Failure symptom:

```text
RuntimeError: pidfd_getfd: Operation not permitted
...
TimeoutError: Timed out waiting for worker
```

The CUDA IPC error occurs while the second TP group workers receive the forward command after LS -> TP boundary. This means some CUDA tensor is still inside the dispatch payload and is being pickled through multiprocessing directly instead of sent through the TP shared-memory producer path.

Partial fixes already attempted:

- Added `positions` and `_glm_dsa_topk` to segmented/TP preserved tensor lists.
- Added a generic fallback in `prepare_inputs_for_tp()` to send any top-level `torch.Tensor` values in `params` through `tp_producer.send()`.
- Added matching worker-side receive for dict descriptors with `method`.

Despite that, CUDA IPC still happens. Likely cause: a CUDA tensor nested inside a list/dict in `params` or another dispatch argument, not top-level. Candidates to inspect include `export_states`, hidden-state side channels, recurrent states, indexed embeddings, or GLM/MTP-related fields.

## Exact 8k smoke command used

Run in tmux, not foreground:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=0:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DECODE_SEGMENT_GRAPH=0 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 EXL3_INT8_GEMV=1 \
GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  --lengths 8192 --n_warm 4 --n_meas 32 --max_chunk 2048 \
  --reserve 8,8,2,1,1,1,1,1 \
  --placement_yaml GLM/glm5_2_placement_3bpw_tp2pp_blackwell_3090tp.yaml \
  --tensor_p --sparse_only
```

Important: keep `GLM_PREFILL_PIPELINE=0` and `GLM_DECODE_SEGMENT_GRAPH=0` for now. Current segmented prefill pipeline/segment graph paths are LS-oriented and are not validated for multiple TP groups.

## Suggested next steps

1. Instrument `prepare_inputs_for_tp()` and/or `tp_worker_dispatch()` to recursively scan the complete payload for CUDA tensors before sending.
   - Print key paths, shape, dtype, device.
   - Include nested lists/dicts/tuples, not just top-level `params`.
2. Route any remaining CUDA tensor through `tp_producer.send()` / worker `consumer.recv()`.
   - Or drop it if it is stale/unused for prefill.
3. Re-run the 8k smoke above.
4. If 8k completes, log both prefill and decode plus `gen:` quality.
5. Only then run 16k with the same topology.

## Notes / pitfalls

- Do not claim speed without generation quality.
- Every run must update `GLM/experiment_result.md`.
- Same-generation TP is comm-viable, but many small all-reduces were historically expensive in this implementation. Even if this loads and runs, expect speed to be uncertain.
- The current all-LS 3.0bpw MUL1 baseline at 16k is `1032.2` prefill tok/s and `22.59` decode tok/s with coherent generation (`GLM/logs/glm_3bpw_mul1_int8_16k_r2_20260708.log`).
