# F8 handover — residual decode cleanup / gathered-latent reuse

**Date:** 2026-07-05
**Context:** GLM-5.2 2.25bpw sparse/gather decode after F4 (`GLM_IDX_AMORTIZE`) and F7 tensor_p placement.
**Status:** implemented env-gated in `exllamav3/modules/mla.py`, but direct gathered-latent reuse is unsafe in the current runtime; keep `GLM_DSA_GATHER_CACHE=0`.

## TL;DR

F4 is already implemented (`GLM_IDX_AMORTIZE=N`) in `exllamav3/modules/mla.py`.

The old F8 target — per-layer 4-byte D2H readback / sync — is mostly gone in the current code. Do **not** spend time chasing that old hypothesis unless a fresh profile proves it regressed.

The only F8 cleanup that still looks worth a small implementation is:

> When F4 reuses the same `dsa_topk` on skipped indexer tokens, each MLA layer still executes `latent = latent[sel]` every token. Cache the gathered latent rows for reused top-k tokens, per MLA layer, so skipped tokens reuse the previous `[k_sel, 576]` gathered latent block.

Expected speedup is small:

- 32k current promoted decode: **25.49 tok/s** (`~39.2 ms/tok`)
- If this saves:
  - `0.5 ms/tok` → `~25.8 tok/s`
  - `1.0 ms/tok` → `~26.2 tok/s`
  - `1.5 ms/tok` → `~26.5 tok/s`
- Realistic target: **~26.0–26.5 tok/s @32k**
- 64k current promoted decode: **18.92 tok/s**; likely **~19.1–19.5 tok/s** after cleanup.

This is a cleanup/nibble, not a llama.cpp-gap lever. F2b/MTP remain bigger.

**2026-07-05 update:** `GLM_DSA_GATHER_CACHE=1` was implemented and debugged at the current 32k promoted settings. Direct reuse improved decode modestly (**26.9–27.1 tok/s**) but reproducibly caused low-diversity quick-brown loops. `GLM_DSA_GATHER_CACHE_CHECK=1` found exact equality between cached and freshly gathered rows and recovered coherent output, while `GLM_DSA_GATHER_CACHE_CLONE=1` also recovered quality but slowed decode to **23.92 tok/s**. Conclusion: this is likely a downstream tensor lifetime/scheduling/graph interaction with reusing the old tensor object, not a simple stale top-k mismatch. Do not promote F8 cache; diagnostics are logged in `GLM/experiment_result.md`.
---

## Evidence from current profile

Logged in `GLM/experiment_result.md` entry:

`2026-07-05 +08 — F8 decode-air assessment profile (32k gather, F4 amortize=2)`

Artifacts:

- `GLM/logs/nsys_f8_32k_gather_current.nsys-rep`
- `GLM/logs/nsys_f8_32k_gather_current.sqlite`
- tmux log: `~/logs/f8-nsys-32k.log`

Profiler harness change already committed in `edffec9`:

- `GLM/probe_nsys_profile.py` now accepts `--tensor_p`, so exact tensor_p YAML placement can be profiled.

Profile command summary:

```bash
TMPDIR=$PWD/GLM/logs/nsys_tmp \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 GLM_PREFILL_PIPELINE=1 \
GLM_PREFILL_PIPELINE_GRAPH=0 GLM_IDX_AMORTIZE=2 \
/usr/local/cuda-13.2/bin/nsys profile \
  -t cuda,nvtx -s none --cpuctxsw=none \
  -c cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -f true \
  -o GLM/logs/nsys_f8_32k_gather_current \
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_nsys_profile.py \
    --model_dir /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    --length 32768 --n_warm 4 --n_meas 16 --warm_new_tokens 4 \
    --max_chunk 2048 --reserve 8,8,4,1.5,2 \
    --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
    --tensor_p --sparse
```

Run result under Nsight overhead:

- Prefill: `1463.3 tok/s`, TTFT `22393 ms`
- Decode: `18.76 tok/s` under Nsight overhead, **not promoted**
- Generation: coherent short continuation (`tokens=19 unique=14 max_run=1`)

Important profile observations:

- Old 4-byte D2H issue is basically fixed:
  - no 4-byte D2H copies in decode
  - only `D2H 8B` 18x over 15 tokens (`~1.2/tok`)
  - `H2D 4B` 369x over 15 tokens (`~24.6/tok`)
- Decode memcpy GPU time is tiny:
  - total decode memcpy ~5 ms over 961.7 ms profiled decode phase
  - `~0.33 ms/tok` GPU-time scale
- CPU API counts are still high, but Nsight inflates absolute CPU times:
  - `cudaMemcpyAsync`: 6021 calls / 52.4 ms over profiled decode
  - `cudaStreamSynchronize`: 495 calls / 14.4 ms
  - `cudaGraphLaunch`: 1782 calls / 40.1 ms
- Largest real buckets remain kernels:
  - GEMV / routed MoE GEMV dominate
  - gather/indexer buckets visible but modest:
    - `vectorized_gather_kernel`: 28.2 ms total over 15 tokens
    - `glm_idx_score_kernel`: 30.7 ms total over 15 tokens

Conclusion from evidence: F8 is now a small cleanup bucket.

---

## Code location for proposed cleanup

Main code path:

`exllamav3/modules/mla.py`

Relevant areas:

- F4 amortized top-k:
  - `_glm_dsa_topk(...)`
  - around the `GLM_IDX_AMORTIZE` logic
  - it sets/reuses `self._glm_idx_cached_topk`
- Gather decode:
  - `forward_cache_latent(...)`
  - around the `gather_sparse` branch:

```python
if gather_sparse:
    # dsa_topk is [1, k_sel] int32 indexing [0, L) logical positions.
    sel = dsa_topk[0].long().to(latent.device)      # [k_sel]
    latent = latent[sel]                            # [k_sel, 576] gathered
    mask_dsa = False
```

That `latent[sel]` regathers even when F4 reuses the exact same `dsa_topk` for a skipped recompute token.

---

## Implementation sketch

Keep this env-gated at first, e.g.:

```bash
GLM_DSA_GATHER_CACHE=1
```

Suggested state on each MLA module:

```python
self._glm_gather_cached_topk = None        # tensor identity or cached topk ref
self._glm_gather_cached_topk_pos = None    # optional int/debug only
self._glm_gather_cached_latent = None      # [k_sel, 576] half/bfloat/float as current path expects
self._glm_gather_cached_L = None           # cache length used when gathering
```

Simpler/safer cache key:

- Cache only when all are true:
  - `GLM_DSA_GATHER_CACHE=1`
  - `gather_sparse`
  - `seqlen == 1`
  - current `dsa_topk is getattr(self, "_glm_idx_cached_topk", None)` or `not recompute` state is exposed somehow
- Invalidate/cache-miss when:
  - `dsa_topk` object changes
  - `L` changes in a way that matters for selected rows
  - new sequence/reset clears indexer state
  - `latent` storage changes unexpectedly

Important correctness nuance:

- The BF16 latent cache is append-only during decode.
- If F4 reuses the same top-k, selected old rows do not change.
- But the current token's latent row is newly appended every decode step.
- The reused top-k may or may not include the newest token depending on the F4 design. Current F4 skip path does **not** append newest positions to selection; it reuses cached top-k while separately appending indexer K-cache. Therefore reusing gathered rows should be algebraically equivalent on skipped tokens.
- If future F4 changes append a “fresh token delta” to reused top-k, this gather-cache must be disabled or updated to append/gather only the delta.

Minimal implementation option:

1. In `_glm_dsa_topk`, expose whether this token recomputed top-k or reused cached top-k.
   - For example set `params["_glm_dsa_topk_reused"] = True/False`.
   - Shared layers read the same `params` flag.
2. In gather decode branch:
   - If env on and `params.get("_glm_dsa_topk_reused")` and cached gathered latent exists for this module, reuse it.
   - Else gather normally and update the cached gathered latent.
3. Reset cache on fresh sequence.
   - If there is a model/module reset hook for `_glm_idx_cached_topk`, clear gather cache there too.
   - Otherwise detect `cs == 0` or `L <= 1` and clear lazily.
4. Keep dtype/device identical to current path.
   - Current gather happens before `latent = latent.to(torch.bfloat16) if mode == "bf16" else latent.float()`.
   - Best cache `latent[sel]` in the same dtype as current gathered `latent` at that point (likely half from latent cache) and let the existing cast happen after.

Do **not** add complex workspace pooling first. The profile says memcpy/GPU copy time is tiny. Start with gathered-row reuse only.

---

## Validation plan

### 1. Syntax / smoke

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile exllamav3/modules/mla.py
```

### 2. Correctness/generation gate

Run one fast benchmark at 32k because gather-cache only matters at/above gather threshold and F4 amortize is promoted at 32k.

Use the current 32k promoted settings, only adding `GLM_DSA_GATHER_CACHE=1`:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 GLM_IDX_AMORTIZE=2 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_DSA_GATHER_CACHE=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 32768 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 8,8,4,1.5,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only
```

Compare against current promoted 32k:

- Prefill: **1424 tok/s**, TTFT **23.0s**
- Decode: **25.49 tok/s**
- Quality: `unique=40`, coherent

Success criteria:

- Generation coherent; no lower-quality/loopy output.
- Prefill roughly unchanged.
- Decode improves enough to matter; target **≥26.0 tok/s**. If `<25.8 tok/s`, probably not worth keeping enabled by default.

### 3. Optional 64k validation if 32k wins

Only if 32k is a quality-gated win, run 64k once with the current 64k recipe plus `GLM_DSA_GATHER_CACHE=1`.

Current 64k promoted baseline:

- Prefill: **475.2 tok/s**
- Decode: **18.92 tok/s**
- Pipeline disabled (`GLM_PREFILL_PIPELINE=0`)
- Reserve `8,8,4,1.5,2`
- Same F7 tensor_p YAML

### 4. Experiment log

Update `GLM/experiment_result.md` after every run with:

- exact command/env
- placement/reserve
- cache size, prompt/prefill tokens, decode tokens, chunk size
- prefill tok/s + TTFT
- decode tok/s
- generation quality (`gen:` unique/max_run/text symptoms)
- conclusion: promote / keep env-gated / discard

---

## Guardrails

- Do not run a sweep. One 32k run is enough for this cleanup.
- Do not report speed without quality.
- Do not update AGENTS best tables unless it beats the promoted quality-gated 32k row.
- Keep the feature env-gated until 32k and preferably 64k pass.
- If implementing this takes more than a small patch, stop and switch to F2b/MTP; the expected gain is too small to justify a big refactor.
