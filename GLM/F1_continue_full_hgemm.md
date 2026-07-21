# F1 Continue — full-model segment graph follow-up

**Date:** 2026-07-04
**Start commit:** `5e7458f` (`Fix GLM F1 segment graph replay`)
**Updated:** 2026-07-04 00:35 +08
**Use with:** `GLM/Fable_handover.md` F1, `GLM/F1_handover_troubleshooting.md`,
and `GLM/experiment_result.md` latest F1 entry.

This handover supersedes the original `hgemm.cu:76` isolation instructions
below. The full-model cuBLAS blocker is fixed and the target F1 path has been
validated at 8k and 16k with coherent generation.

## 2026-07-04 wrap-up

Root cause:

- `_forward_ls_graphed()` originally captured the whole first-to-last
  `TransformerBlock` span as one CUDA graph on the first block's device.
- With exact 5-GPU placement, the full model's default `fwd_modules` span crosses
  device boundaries (`cuda:0 -> cuda:1 -> cuda:2 -> cuda:3`).
- A trace run showed the old segment graph entering module 60 while still in
  `dev=cuda:0` warmup, then failing with
  `CUBLAS_STATUS_INTERNAL_ERROR ... hgemm.cu 76`.

Fix:

- `exllamav3/model/model_ls.py` now walks `fwd_modules` and graph-captures only
  contiguous `TransformerBlock` runs on the same CUDA device.
- Non-transformer modules and inter-device transfers remain eager.
- No debug trace hook is left in the code; the final change is just the
  per-device graph split.

Validated runs:

| run | flags | result |
|---|---|---|
| 8k dense eager | `DG=0 SG=0` | passes, 297.8 prefill tok/s, 29.24 decode tok/s, coherent |
| 8k MLA bucket only | `DG=1 SG=0` | passes, 299.1 prefill tok/s, 28.53 decode tok/s, coherent |
| 8k segment only before fix | `DG=0 SG=1` | failed before TTFT/gen with `hgemm.cu:76` |
| 8k segment only after fix | `DG=0 SG=1` | passes, 299.6 prefill tok/s, 31.22 decode tok/s, but loopy text (`unique=11`) |
| 8k target after fix | `DG=1 SG=1` | passes, 297.1 prefill tok/s, 29.83 decode tok/s, coherent |
| 16k target after fix | `DG=1 SG=1` | passes, 187.7 prefill tok/s, 27.17 decode tok/s, coherent |

Key logs:

- `GLM/logs/f1_full_8k_seg_trace_1tok_20260704_002055.log` — trace proving
  cross-device capture root cause.
- `GLM/logs/f1_full_8k_seg_only_1tok_fix_20260704_002403.log` — first-token
  post-fix crash smoke passes.
- `GLM/logs/f1_full_8k_target_fix_20260704_002915.log` — target path 8k passes.
- `GLM/logs/f1_full_16k_target_fix_20260704_003200.log` — target path 16k passes.

Interpretation:

- The original full-model `hgemm.cu:76` blocker is resolved.
- Target F1 path is quality-validated at 8k and 16k.
- 16k target decode is **27.17 tok/s**, slightly below the dense-only 16k
  reference **27.37 tok/s**. Do **not** claim a speed win or update AGENTS best
  tables.
- Segment-only (`DG=0 SG=1`) remains a diagnostic path and produces loopy
  generation. Use target path (`DG=1 SG=1`) for meaningful validation.

Next-session recommendation:

1. Do not repeat the hgemm isolation sequence unless a regression appears.
2. If continuing F1, profile why full-model segment graph does not beat the
   dense-only 16k decode reference despite removing dispatch overhead.
3. Focus on graph capture/replay overhead, per-device graph boundaries,
   inter-device transfer cost, and whether first-token graph capture is leaking
   into measured decode despite `n_warm=4`.
4. Keep quality-gating every run with the `gen:` line.

## Current known-good mini state

Mini model:
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`

Validated:

- `GLM/probe_f1_graph_core_vs_eager.py`: graph-vs-eager hidden states exact for
  the first three decode steps after the fixes.
- `GLM/probe_f1_matrix.py`: target path `GLM_MLA_DECODE_GRAPH=1` +
  `GLM_DECODE_SEGMENT_GRAPH=1` exactly matches bucket-only for all 31 generated
  mini tokens.
- `GLM/probe_decode_segment_graph.py -L 4096 --n_warm 4 --n_meas 32`:
  mini decode `449.27 -> 494.62 tok/s` (`1.101x`), bucket-crossing test passed.

Important interpretation: pure eager vs bucketed still diverges on the truncated
mini model due to known padded-bucket FP reduction-order noise. That is not the
remaining F1 bug. The F1 target path now equals bucket-only.

## Goal for the next session

Isolate whether the full-model `hgemm.cu:76` crash is:

1. unrelated to F1 and present in the current full dense-only path,
2. caused by MLA decode bucketing (`GLM_MLA_DECODE_GRAPH=1`), or
3. caused by whole segment capture (`GLM_DECODE_SEGMENT_GRAPH=1`).

Do not claim a full-model F1 speed win until a run reports:

- prefill tok/s and TTFT,
- decode tok/s,
- generation quality from the `gen:` line.

## Required environment

Use tmux for every full-model run. Log each run to `GLM/logs/`.

Common model/runtime:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,5,6,2,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export GLM_MLA_MODE=latent
export GLM_MLA_ABSORBED=0
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1
```

Device mapping under PCI order should be:

```text
cuda:0 RTX PRO 6000 Blackwell
cuda:1 RTX PRO 6000 Blackwell
cuda:2 RTX 5090
cuda:3 RTX 4090
cuda:4 RTX 3090
```

Model:
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`

Placement:
`GLM/glm5_2_placement_5gpu.yaml`

Reserve:
`16,16,5,2,2`

## Diagnostic sequence

Run **one** diagnostic at a time. Start at 8k to avoid wasting time. Only move to
16k once 8k passes.

### Step 1 — baseline full dense-only eager, no F1 graphs

Purpose: determine whether the current full dense-only path crashes even without
F1.

```bash
tmux new-session -d -s f1-full-8k-dense-eager \
'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 \
GLM_MLA_DECODE_GRAPH=0 GLM_DECODE_SEGMENT_GRAPH=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 8192 --n_warm 4 --n_meas 32 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --dense_only --single_seq_contig_latent_cache \
  2>&1 | tee GLM/logs/f1_full_8k_dense_eager_$(date +%Y%m%d_%H%M%S).log'
```

Expected interpretation:

- If this fails with `hgemm.cu:76`, F1 is not the immediate cause. Investigate
  dense-only full path/artifact/env first.
- If this passes, record TTFT, prefill tok/s, decode tok/s, and `gen:` quality,
  then run Step 2.

### Step 2 — MLA bucket only, no segment graph

Purpose: test whether `GLM_MLA_DECODE_GRAPH=1` triggers the full-model crash.

Use the Step 1 command with only these flag changes:

```bash
GLM_MLA_DECODE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=0
```

Suggested tmux session/log stem:

```text
f1-full-8k-mla-bucket
GLM/logs/f1_full_8k_mla_bucket_<timestamp>.log
```

Interpretation:

- If Step 1 passes but Step 2 fails, isolate `_decode_graph_latent` /
  bucket-width attention on the full model.
- If Step 2 passes, run Step 3.

### Step 3 — segment graph only, no MLA bucket

Purpose: test whether whole-segment capture alone triggers the full-model crash.

Use the Step 1 command with only these flag changes:

```bash
GLM_MLA_DECODE_GRAPH=0 GLM_DECODE_SEGMENT_GRAPH=1
```

Suggested tmux session/log stem:

```text
f1-full-8k-seg-only
GLM/logs/f1_full_8k_seg_only_<timestamp>.log
```

Interpretation:

- If this fails while Step 1 passes, the capture itself is interacting badly
  with EXL3 hgemm/MLP/linear kernels on the full model.
- If this passes, run Step 4.

### Step 4 — target F1 path at 8k

Purpose: verify the actual intended F1 full dense path.

Use the Step 1 command with:

```bash
GLM_MLA_DECODE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1
```

Suggested tmux session/log stem:

```text
f1-full-8k-target
GLM/logs/f1_full_8k_target_<timestamp>.log
```

If this passes, repeat Step 4 at 16k:

```bash
--lengths 16384 --n_warm 4 --n_meas 48
```

Compare 16k dense-only decode against the prior dense-only isolation reference:

```text
27.37 tok/s @16k, TTFT 83389 ms, dense BF16 fp16-einsum + contig cache
```

## If the crash is capture-specific

Likely places to inspect:

- `exllamav3/exllamav3_ext/hgemm.cu:76`
- EXL3 linear/GatedMLP/BlockSparseMLP paths called under CUDA capture
- Any extension path that creates or reuses cuBLAS handles/workspaces during
  capture
- Whether warmup on a side stream is enough for the specific full-model hgemm
  shapes that are first seen during decode

Useful probes already committed:

- `GLM/probe_f1_graph_core_vs_eager.py`
- `GLM/probe_f1_matrix.py`
- `GLM/probe_f1_replay_cache_rows.py`
- `GLM/probe_f1_disable_mlp_bc.py`

For full-model capture debugging, prefer adding a narrow layer/segment isolator
instead of rerunning all four full commands repeatedly.

## Logging requirement

After every run, update `GLM/experiment_result.md` with:

- exact command and graph flags,
- model path,
- placement YAML and reserve,
- visible GPU mapping,
- cache size, prompt length, max chunk, n_warm, n_meas,
- prefill tok/s + TTFT if available,
- decode tok/s if available,
- generation quality if available,
- exact crash if failed.

If a run fails before TTFT/decode, say that explicitly. Do not report it as a
speed result.

## Success criteria

Minimum for F1 to proceed:

1. 8k target path (`GLM_MLA_DECODE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1`) completes
   with coherent generation.
2. 16k target path completes with prefill tok/s, TTFT, decode tok/s, and coherent
   generation.
3. The 16k decode result is compared against dense-only 27.37 tok/s and practical
   hybrid 23.05 tok/s baselines.

Only after that should F1 be considered full-model validated.
