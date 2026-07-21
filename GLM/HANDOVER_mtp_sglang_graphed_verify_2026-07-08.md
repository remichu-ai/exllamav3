# Handover — GLM MTP speed path after SGLang-style graphed target-verify

**Date:** 2026-07-08 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-mtp-allocator-fix`  
**Validated code:** `fbac2df` plus the validation runs listed below

## TL;DR / decision

The CUDA-graph target-verify work is useful infrastructure, but **it is not the speed path by itself**.

Validated end-to-end at 16k natural text with the required flags
`GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_GRAPH=1 GLM_TARGET_VERIFY_FUSED=1`:

| path | prefill tok/s | TTFT | decode tok/s | acc_rate | result |
|---|---:|---:|---:|---:|---|
| sparse baseline | 1339.2 | 12.234s | **24.22** | — | coherent |
| D2 generic graphed verify | 618.5 | 26.491s | **9.28** | 0.700 | coherent, **−61.7%** |

So the current generic seqlen>1 verifier is **worse than draft-only-verify** and must not be promoted.

The best way forward to make MTP beat baseline is:

1. **First build a truly fast batched target verifier** at D2/16k. Hard gate: whole verifier window must be about **≤90–100ms/window** and then must beat the sparse baseline end-to-end with coherent generation. The current profiled window is **~290ms/window**, so it needs about a **3× whole-window reduction**, not just one kernel tweak.
2. **Do not spend primary effort on only `tv_attn` bmm or only indexer graphing.** They are useful sub-prototypes, but even optimistic savings leave the window far above the gate.
3. **After the verifier is under gate, address draft cost/acceptance.** The current GLM MTP draft head is a full MoE block and natural-text acceptance is only ~0.5–0.7. A real speedup likely needs both a batched verifier and a cheaper/distilled draft head. A cheaper draft head alone does not help draft-only-verify much because draft-only-verify saves no target forwards.

Production/default behavior remains **draft-only-verify** (`seqlen==1` sequential) for correctness. It is coherent but speed-negative. The generic graphed verifier remains experimental behind:

```text
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_GRAPH=1 GLM_TARGET_VERIFY_FUSED=1
```

## Fresh validation performed for this handover

### 16k natural-text end-to-end validation — generic graphed verifier loses badly

**Command/log:** tmux `glm-mtp-tv-graph-16k-validate`, log
`GLM/logs/glm_mtp_tv_graph_16k_validate_20260708.log` and
`/home/remichu/logs/glm_mtp_tv_graph_16k_validate_20260708.log`.

Key config: full GLM-5.2 EXL3
`/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`, F7 tensor-p
placement `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`,
`CUDA_VISIBLE_DEVICES=0,6,7,2,1`, reserve `16,16,5,2,2`, prompt 16384
WikiText-2 natural tokens, cache `16640`, `max_chunk=2048`, `n_warm=4`,
`n_meas=48`, `--tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text`.

The important correction versus the previous handover command: the benchmark must
include `GLM_TARGET_VERIFY_FUSED=1`; the profiler sets this by default, but
`bench_step3_decode_vs_ctx.py` does not.

### 16k region profile — attention is not the only blocker

**Command/log:** tmux `glm-mtp-tv-graph-prof-16k`, log
`/home/remichu/logs/glm_tv_graph_16k_prof_20260708.log`.

16k D2 profile, 4 measured verify windows:

| region | ms/window |
|---|---:|
| `tv_model_forward` | **290.5** |
| `tb_forward` | 267.9 |
| `tv_attn` | 72.6 |
| `tb_mlp` | 52.0 |
| `tv_idx` | 37.2 |
| `tv_lat_proj` | 22.7 |
| `tv_vdec` | 8.1 |
| `tv_oproj` | 2.4 |

Even if `tv_attn` dropped from ~73ms to ~15ms and `tv_idx` from ~37ms to ~5ms,
the verifier would still be roughly **~200ms/window**, far above the ~90–100ms
D2/16k gate. Therefore, optimizing attention/indexer alone is not the best route
to a speed win.

> Note on profile numbers: region timings are CUDA-event/cumulative diagnostic
> timings across nested regions/devices. End-to-end decode tok/s is the promotion
> gate. Use region timings only to rank bottlenecks.

## Current known MTP speed results

| mode | context/prompt | decode tok/s | acc_rate | conclusion |
|---|---:|---:|---:|---|
| sparse baseline | 16k natural | **24.22–24.32** | — | target to beat |
| D2 draft-only-verify | 16k natural | **23.92** | 0.500 | coherent, −1.6%; least-bad MTP path but no speedup |
| D2 generic graphed verify | 16k natural | **9.28** | 0.700 | coherent, −61.7%; do not pursue as-is |
| D2 generic graphed verify | 2k natural | 21.11 vs 25.11 baseline | 0.565 | coherent, −15.9% |

Why draft-only cannot be the speed solution: every accepted draft is verified by
another single-token target forward. It may be correctness-safe, but it does not
amortize multiple draft tokens into fewer target forwards. With the current
full-MoE draft head, it only adds overhead.

## What was implemented and remains useful

### Commit `ead6000` — `EXL_BSM_F_THRESHOLD` env override

**File:** `exllamav3/modules/block_sparse_mlp.py`

Added `_compute_f_threshold()` and env override `EXL_BSM_F_THRESHOLD`. This lets
small-batch forward route through fused batched MoE for experiments.

Finding: at M=3, fused `ext.exl3_moe` was slower than the per-token mgemm loop.
Keep the override as diagnostic infrastructure, not as a promoted speed knob.

### Commit `831670c` — CUDA graph capture for target-verify

**File:** `exllamav3/model/model_ls.py`

Added `_forward_ls_tv_graphed`, `_forward_ls_tv_graph_core`, and
`_tv_graph_set_per_token`. It captures same-device TransformerBlock groups for
seqlen>1 target-verify windows, using `_prefill_graph_active` and device-scalar
cache-start metadata so MLA cache writes are graph-safe.

Gate:

```text
GLM_MTP_TV_GRAPH=1
params["glm_forward_mode"] == "target_verify"
x.shape[1] > 1
```

The graph key is seqlen-only; cache start varies through device scalar state.

### Commit `2994aeb` — graph-safe fused attention kernel

Files:

- `exllamav3/exllamav3_ext/glm_mla_attn.cu`
- `exllamav3/exllamav3_ext/glm_mla_attn.cuh`
- `exllamav3/exllamav3_ext/bindings.cpp`
- `exllamav3/modules/mla.py`

Added `glm_mla_attn_target_verify_paged_graph`, which reads cache start from a
device int32 scalar rather than a baked host integer so one captured graph can
replay at different decode positions.

This is correct infrastructure. It just does not make the current generic verifier
fast enough.

## Why the previous “preallocated cuBLAS bmm next” recommendation is downgraded

The existing gather-prefill torch path uses `torch.bmm`, which can be much faster
than the scalar fused target-verify attention kernel. A graph-safe preallocated
bmm path may still be a useful experiment, but it is **not** the primary path to
beating baseline because:

1. `tv_attn` is ~73ms/window at 16k, but the full verifier is ~290ms/window.
2. Optimistic `tv_attn≈15ms` and `tv_idx≈5ms` still leaves about ~200ms/window.
3. The D2/16k break-even budget is about 90–100ms/window at current baseline
   speed and acceptance.
4. A naive bmm implementation may reintroduce a full latent-cache gather/read or
   graph-unsafe softmax/mask allocations. It must gather directly from paged
   cache or use fixed preallocated buffers for every intermediate.

If someone still prototypes it, measure it as a **whole end-to-end MTP run**, not
just `tv_attn`, and stop if the full verifier remains above gate.

## Recommended next plan to actually get MTP speedup

### Gate 0 — fix measurement before more implementation

Add or use a narrow verifier microbench that reports:

- whole target-verify window wall time with CUDA events around the full target
  forward, not only nested region sums;
- D2 and D3 at 16k natural prompt state;
- both cache correctness/coherent generation and speed;
- no promotion unless end-to-end `bench_step3_decode_vs_ctx.py` beats sparse
  baseline with coherent generation.

Hard gates for 16k natural text:

| gate | target |
|---|---:|
| D2 whole verifier window | **≤90–100ms/window** |
| end-to-end MTP decode | **>24.3 tok/s** minimum; preferably >26 tok/s to justify complexity |
| generation | coherent, non-degenerate |

### Path A — build a real batched decode verifier, not generic prefill-shaped verify

The current generic verifier runs `[current, draft...]` through a prefill-shaped
path: per-token latent projection, DSA scoring/topk, target-verify attention,
MoE/MLP for all verifier tokens, and graph replay overhead. That shape is too
slow.

The best technical target is a **decode-style batched verifier**:

- one verifier window verifies D drafts in one target pass;
- attention uses tensor-core optimized paged/gathered MLA over only selected DSA
  keys, not scalar one-key-at-a-time blocks;
- all variable metadata (`cs`, positions, selected rows) uses fixed-address device
  tensors compatible with CUDA graph replay;
- no full latent-cache materialization unless it is proven faster;
- correctness gate is coherent generation / bounded metrics, not exact first-token
  equality.

Two implementation options:

1. **Absorbed-MLA target-verify path** like SGLang, if feasible with existing GLM
   weights. This could allow FlashInfer/Triton-style attention kernels because
   QK/V head dimensions become compatible. This is probably the highest-upside
   route, but it is larger architecture work.
2. **Custom non-absorbed tensor-core verifier kernel** for GLM MLA. It must compute
   QK over 576 dims and PV over 512 dims from paged cache/selected rows. Do this
   only if it can plausibly cut the whole verifier below 100ms/window, not merely
   `tv_attn`.

### Path B — replace or distill the draft head after Path A has a fast verifier

The current GLM MTP draft head is a full MoE block and natural acceptance is not
high enough to hide its cost. After Path A proves a fast batched verifier, pursue
a cheaper draft head:

- dense/non-MoE NextN head;
- distilled draft module trained from target outputs;
- lower precision or smaller expert subset only if generation/acceptance stays
  coherent.

Do not spend much time here before Path A: without batched verification, a cheaper
draft head still does not save target forwards.

## Commands for future validation

### 16k end-to-end generic graphed verifier (current negative control)

Run in tmux; this is a **negative-control** benchmark to ensure no regression or
accidental promotion.

```bash
mkdir -p /home/remichu/logs GLM/logs
tmux new-session -d -s glm-mtp-tv-graph-16k-validate 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
HF_DATASETS_OFFLINE=1 \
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
GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_GRAPH=1 GLM_TARGET_VERIFY_FUSED=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text \
  2>&1 | tee GLM/logs/glm_mtp_tv_graph_16k_validate_$(date +%Y%m%d_%H%M%S).log'
```

### 16k target-verify profile

```bash
mkdir -p /home/remichu/logs
tmux new-session -d -s glm-mtp-tv-graph-prof-16k 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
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
GLM_F9_NONSM120_TF32=1 \
GLM_MTP_TV_GRAPH=1 GLM_TARGET_VERIFY_FUSED=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/profile_mtp_target_verify.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --length 16384 --n_warm 3 --n_meas 6 --num_draft_tokens 2 \
  --max_chunk 2048 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml --tensor_p \
  2>&1 | tee /home/remichu/logs/glm_tv_graph_16k_prof_$(date +%Y%m%d_%H%M%S).log'
```

## Guardrails

- Do **not** change layer placement for this MTP work unless the user explicitly
  asks; placement work is paused.
- Do **not** chase exact final-logit equality. GLM target prefill MoE
  nondeterminism is accepted; gate on coherent generation and bounded metrics.
- Do **not** promote generic graphed target-verify until it beats sparse baseline
  at 16k natural text with coherent generation.
- Always record both prefill and decode throughput plus generation quality in
  `GLM/experiment_result.md`.

## Key reference files

- SGLang target verify pattern:
  `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py`
- SGLang “verify is prefill” statement:
  `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/spec_info.py:186-189`
- Decode segment graph pattern:
  `exllamav3/model/model_ls.py` — `_forward_ls_graph_core`
- Target-verify segment graph:
  `exllamav3/model/model_ls.py` — `_forward_ls_tv_graphed`, `_forward_ls_tv_graph_core`
- Graph-safe fused MLA target verify:
  `exllamav3/modules/mla.py` around the `GLM_TARGET_VERIFY_FUSED` target-verify branch
- Existing gather-prefill torch attention path:
  `exllamav3/modules/mla.py:3297-3326`
- Plan document:
  `GLM/PLAN_sglang_style_mtp_target_verify_2026-07-07.md`
