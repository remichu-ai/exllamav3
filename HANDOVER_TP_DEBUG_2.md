# MiniMax-M3 TP Debug Handover — Session 2026-06-21 (Part 2)

## What Was Done

Continued debugging the 2-GPU tensor-parallel issue discovered in the previous session.

### Bug Fix
Fixed a bug in `util/compare_minimax_m3_exl3_hf_reference.py`:
- `--use-per-device` had default `"20"` (never None), so the TP path always took the `use_per_device` branch, creating `active_devices = [0]` (only device 0) regardless of `--tp-devices` setting
- Changed default to `None` and added `args.use_per_device is not None` guard on the parse call
- This was causing `AssertionError: Output device must be part of split.` when running TP

### Key Finding: LM Head Gather is the Problem

Used monkey-patching on `OutputGather.forward` to capture the pre-gather lm_head output on GPU 4 (pseudo-worker runs in main process, so monkey-patch works there).

**GPU 4's lm_head output BEFORE gathering is CORRECT:**
```
GPU 4 pre-gather (153856 entries) vs reference[46208:200064]:
  max_diff: 0.070312   (fp16 precision)
  mean_diff: 0.011315
  GPU4 top: local_idx=151484, global_idx=197692  ← matches reference!
```

**But the FULL gathered logits are WRONG:**
```
Full logits diff: max=18.683594, mean=2.830965
2-GPU top-1: 187083  (should be 197692)
```

### Test Results Summary

| Setup | Top-1 Token | Notes |
|---|---|---|
| 1-GPU TP (GPU 4, native) | 197692 ✓ | Correct baseline |
| 2-GPU auto-split (1/3 heads, NCCL) | 187083 ✗ | Hidden state correct, gather corrupts |
| 2-GPU auto-split (1/3 heads, native) | varies ✗ | Also fails |
| 2-GPU forced split (2/2 heads, NCCL) | varies ✗ | Fails |
| 2-GPU forced + MoE tensor split (NCCL) | varies ✗ | MoE split type irrelevant |
| 2-GPU, only GPU 4 active (NCCL) | 197692 ✓ | No gather needed → correct |
| 2-GPU, GPU 0 has 0 attn/MLP but 640 lm_head | 197052 ✗ | Off-by-640! (197692-640=197052) |

The off-by-640 result is exactly `reference_top1 - GPU0_lm_head_channels`, suggesting GPU 4's logits are placed at offset 0 instead of offset 640 in the gathered output.

### Auto-Split Configuration (1 head on GPU 0, 3 on GPU 4)

```
                          CUDA:0  CUDA:4
layer0 self_attn (heads):    1       3
layer0 mlp (channels):    2816    9472
layer1 self_attn:            1       3
layer1 mlp:               2816    9472
layer2 self_attn:            1       3
layer2 MoE (experts):       30      98
layer3 self_attn:            1       3
layer3 MoE (experts):       30      98
lm_head (channels):      46208  153856
```

### Confirmed Non-Issues

- Attention head splitting: correct (GQA ensures each Q head only needs its corresponding KV head)
- MLP channel splitting: hidden state is correct before lm_head (proven by GPU4-only 2-GPU test)
- MoE expert parallelism: not the issue (MoE tensor split also fails)
- Norm handling: `tp_import_split` correctly splits 1D span_heads norm weights by element index
- Backend: both NCCL and native fail

### Code Locations for Diagnosis

- **Gather module**: `exllamav3/modules/gather.py` — `OutputGather.forward()`
- **Gather setup**: `exllamav3/model/model_tp_fn.py` — `mp_model_append_gather()` (line 178)
- **Native gather backend**: `exllamav3/model/model_tp_backend.py` — `TPBackendNative.gather()` (line 413)
- **NCCL gather fallback**: `TPBackendNCCL.gather()` (line 120) — delegates to native fallback
- **Gather CUDA kernel**: `exllamav3/exllamav3_ext/parallel/gather.cu` — `pg_gather()` (line 398), `pg_gather_kernel()` (line 27)
- **Gather header**: `exllamav3/exllamav3_ext/parallel/gather.cuh`

### Offset Computation in C++ Gather (line 428-433)

```cpp
Offsets all_offsets = {};
for (int i = 0; i < MAX_DEVICES + 1; ++i) all_offsets[i] = 0;
for (int i = 0; i < devices.size(); ++i) all_offsets[devices[i]] = ldims[i] * esize;
int p = 0;
for (int i = 0; i < MAX_DEVICES + 1; ++i) { int q = p; p += all_offsets[i]; all_offsets[i] = q; }
```

This computes cumulative offsets by device INDEX (0,1,2,...), not by order in `devices` list. Should always produce correct result: GPU 0 data at offset 0, GPU 4 data at offset `ldims[GPU0] * esize`.

### Next Steps

1. **Add debug logging to C++ gather kernel** — print `all_offsets`, `device_mask`, `this_device`, `data_size` to verify offsets
2. **Check GPU 0's OutputGather** — verify it uses the same ldims/gather_devices (need to log from spawned worker, e.g. write to file)
3. **Test with simpler gather scenario** — write a standalone test that does a gather between two GPUs with known data, bypassing the model entirely
4. **Check shared memory registration** — GPU 0 (spawned worker) and GPU 4 (main process) must share the same shbuf for gather data transfer; verify they use the same UUID
5. **Investigate world_size=1 vs world_size=2** — when only GPU 4 is active, `num_ranks=1`, gather returns early. When both are active, `num_ranks=2`, full gather runs. Something in the multi-rank path is wrong.
6. **Check `pg_gather` C++ for thread-block synchronization issues** — the consumer launches `num_ranks` thread blocks; check if block synchronization works correctly when source and consumer are the same device

### GPU Identities (PCI_BUS_ID order)

```
0: NVIDIA GeForce RTX 5090 (32GB)
1: NVIDIA GeForce RTX 3090 (24GB)
2: NVIDIA GeForce RTX 4090 (24GB)
3: NVIDIA GeForce RTX 3090 (24GB)
4: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (98GB)
5: NVIDIA GeForce RTX 3090 (24GB)
```

### Required Env Vars

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Quick Test Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/tp_gather_debug.py
```

### Files Modified

- `util/compare_minimax_m3_exl3_hf_reference.py`: Fixed `--use-per-device` default (changed from `"20"` to `None`)
- `util/tp_gather_debug.py`: NEW — monkey-patches OutputGather to capture pre-gather lm_head output

### Conclusion

The 2-GPU TP failure is **definitively in the gather operation** that concatenates split lm_head outputs. Each GPU computes its lm_head portion correctly (verified for GPU 4). The gather either places data at wrong offsets or corrupts data during transfer. Focus investigation on the `pg_gather` CUDA kernel and the shared memory communication between GPU 0 (spawned worker) and GPU 4 (main process pseudo-worker).
