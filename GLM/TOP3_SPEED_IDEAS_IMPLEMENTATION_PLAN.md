# GLM-5.2 Top 3 Speed Ideas — Implementation / Experiment Plan

**Status:** planning document, not a commitment that any idea will work. Each item is a hypothesis to validate with small experiments before larger implementation.

**Created:** 2026-07-01  
**Repo:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Model:** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`  
**Reference placement:** `GLM/glm5_2_placement_5gpu.yaml`  
**Reference GPU order:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1`

## Current numbers to beat

These are the active reference targets from `AGENTS.md` / `GLM/experiment_result.md`.

### Fast-iterate prefill target: b12x extend, 8k

```text
L=8192, max_chunk=512
TTFT: 11.86s
Prefill: 691 tok/s
```

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  -L 8192 --decode 1 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

### Fast-iterate decode target: dense BF16 latent, 8k

```text
Current-hardware clean A/B, L=8192, max_chunk=512, n_warm=4, n_meas=64
Contig OFF decode: 22.87 tok/s
Contig ON + fp32 einsums decode: 24.35 tok/s
Contig ON + GLM_MLA_DECODE_EINSUM_FP16=1 decode: 25.28 tok/s
TTFT fp16 ON: 27186 ms
```

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 8192 --n_warm 4 --n_meas 64 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --dense_only --single_seq_contig_latent_cache
```

### Long-context prefill target: b12x extend, 32k

```text
L=32768, max_chunk=512
TTFT: 130.5s
Prefill: 251 tok/s
```

This is the usability blocker for long prompts. Current profiling shows MoE/MLP dominates this point.

## Common guardrails for all experiments

1. **Always report both prefill and decode** for benchmark claims.
2. **Use exact placement YAML** for reference comparisons.
3. **Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** for GLM/ExL runs.
4. **Use one fast-iterate benchmark per code change** unless taking a reference snapshot.
5. **Correctness before speed:** every native/kernel change needs an isolated numeric gate and a generation/non-degeneracy gate before accepting speed.
6. **Do not silently change placement strategy.** Placement changes are paused until hardware stabilizes.
7. **Log every run in `GLM/experiment_result.md`.**

---

# Step 0 — Preparation: build a 10-layer medium speed-iteration model

## Goal

Create a medium-sized GLM-5.2 EXL3 model for fast speed iteration. The existing 4-layer minimodel is useful for smoke tests, but it is too small to show whether MoE, MLA, cache, and per-layer launch changes scale in a way that predicts full-model speed.

This medium model is **not** a correctness oracle. It is a speed-iteration fixture only. Correctness claims still require the existing minimodel gates and full-model generation/coherence checks.

## Requirements

- Use the existing full EXL3 quant as the source:
  `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
- Do **not** requantize.
- Copy/remap selected already-quantized tensors into a standalone 10-layer EXL3 model.
- Rewrite `config.json`, `model.safetensors.index.json`, and tensor names so selected source layers become target layers `0..9`.
- Copy tokenizer / generation config files.
- Record the exact source-layer-to-target-layer map in this file or in a companion note and in `GLM/experiment_result.md`.

## Layer-selection rule

Try to mirror the full 78-layer model proportionally where possible, while still preserving important structure:

1. Keep the first three dense layers from the full model (`source 0,1,2`) so dense-MLP startup behavior remains represented.
2. Select seven sparse/MoE layers spread across the remaining depth, not only the first layers.
3. Preserve both `full` and `shared` DSA indexer layer types where possible. Prefer selecting small full/shared pairs from multiple depth regions so shared-indexer behavior is exercised.
4. Preserve at least one early dense-to-MoE transition layer.
5. The exact map should be generated from the source config rather than guessed. If a proposed proportional layer has an awkward indexer dependency, move to the nearest layer that preserves a valid `full`/`shared` mix.

Example shape of the map, not final until scripted and logged:

```text
target 0 <- source 0   dense
target 1 <- source 1   dense
target 2 <- source 2   dense
target 3..9 <- seven sparse/MoE layers sampled across early/mid/late depth,
               including both full and shared indexer types
```

## Implementation task

Add a dedicated builder script, for example:

```text
GLM/build_glm5_2_medium10_from_exl3.py
```

It should be modeled on `GLM/build_glm5_2_minimodel.py`, but unlike the original 4-layer script it must support non-contiguous source layers and therefore must rewrite layer indices in tensor keys.

Expected output path:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10
```

## Validation / use

1. Load the medium10 model on one fast GPU or a small pinned split.
2. Run short generation only to ensure it is non-degenerate and loads correctly.
3. Run the same profiling scripts used by the full model at shorter iteration settings.
4. Use it to answer: "does this optimization move per-layer or per-token speed in the expected direction?"
5. Do **not** use it to claim final correctness or final speed. Any promising change still needs the full-model fast-iterate benchmark.

---

# Idea 1 — Unified M=1 decode quant + fusion

## Goal

Close the dense decode gap:

```text
ExL dense latent decode: ~24 tok/s @ 8k
llama.cpp GGUF UD-IQ2_M baseline: ~46-47 tok/s @ 8k
```

Treat the decode hot spots as one root problem: many small batch-size-1 / M=1 quantized matvecs and small launches.

Decisive evidence for this framing: the prior SM120 MoE K-tile tuning improved prefill/MoE by ~25-30%, but decode was unchanged because M=1 decode is not helped by larger GEMM tiles. That points to dequant/memory/launch efficiency, not ordinary compute tiling, as the decode bottleneck.

Hot spots from prior dense decode profiling:

- `lat_proj`, especially `lat.rope` and runtime `lat.q_abs`
- MoE bsz=1 expert path
- `pv @ wv_b`
- `o_proj`
- paged latent cache overhead

## External leads

From `GLM/WEB_search_answer.md`:

- **BitBLAS** — best open lead for low-bit M=1 GEMV experiments. Not a drop-in EXL3 backend, but useful for shape-matched microbenchmarks.
- **llama.cpp CUDA graph / IQ2_M kernels** — useful reference for the ~47 tok/s external baseline.
- **b12x / FlashInfer / vLLM MoE kernels** — useful references for fused MoE and quantized M=1 expert paths.

Local references:

- Dense decode profiler: `GLM/profile_dense_decode.py`
- MLA module: `exllamav3/modules/mla.py`
- MoE module: `exllamav3/modules/block_sparse_mlp.py`
- b12x MoE reference: `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/moe/fused/`
- FlashInfer MoE reference: `/mnt/nvme2n1/gallama2/minimaxm3/flashinfer/flashinfer/fused_moe/`

## Experiment plan

### A0 — First gate: profile + shape inventory + BitBLAS/reference microbench

Purpose: decide whether replacing EXL3 decode kernels is worth deeper work.

Tasks:

1. Build a shape inventory for current decode-critical M=1 operations:
   - q projections / q absorption path
   - kv projections where relevant
   - `o_proj`
   - MoE expert bsz=1 gate/up/down fused path
   - `pv @ wv_b`
2. Measure current EXL3 / torch timing per operation on:
   - one SM120 GPU
   - one SM89 GPU if feasible
   - optionally one SM86 GPU for tail behavior
3. Install or clone BitBLAS separately and run shape-matched M=1 GEMV microbenches for int2/int4/fp16/bf16 activation variants.
4. Compare against current EXL3 operation timings, not just standalone theoretical throughput.

Success criteria:

- A clear table of shapes, current timings, candidate timings, and speedup/loss.
- If candidate kernels do not beat current EXL3 for the actual shapes, do not invest in integration.
- If they beat EXL3 materially, choose the smallest tensor family to prototype first.

**2026-07-01 status:** A0 shape/timing inventory is implemented in `GLM/profile_dense_decode.py` (commit `4566d1a`). Stable full-model 8k profile with current hardware, contig ON, `--prof 16` showed hot spots: MoE bsz=1 expert **4.8518 ms/tok**, latent attention/chunked matmul **4.2275 ms/tok**, `lat.rope` **3.2348 ms/tok**, `pf_vdec` **2.6838 ms/tok**, `lat.q_abs` **2.6550 ms/tok**, `pf_oproj` **2.2898 ms/tok**. `latent_attn` is chunked `torch.matmul` because latent width 576 exceeds flash-attn head-dim cap; do not call it SDPA. Full details are logged in `GLM/experiment_result.md` under "Idea 1/A0 decode-critical shape inventory".

### A1 — Parallel low-risk subtask: productize single-sequence contiguous latent cache

Prior result: `GLM_LATENT_CONTIG_CACHE=1` improved dense decode from `23.70 tok/s` to `26.25 tok/s` in profiling (+10.8%).

Tasks:

1. Convert the temporary gate into an explicit single-sequence serving option.
2. Keep it default-off for general multi-sequence/batched serving.
3. Add clear memory accounting because it duplicates cache storage.
4. Run the dense 8k decode benchmark and a short generation coherence check.

Success criteria:

- Decode improves versus 24.10 tok/s target without generation degeneration.
- No accidental behavior change when the option is off.

**2026-07-01 status:** A1 is implemented and accepted (commit `be080b7`). The productized option is `--single_seq_contig_latent_cache` / `GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1`, default-off, bsz=1 only, with memory accounting and stale-prefix guard. Clean current-hardware A/B on full 8k dense decode: contig OFF **22.87 tok/s**, contig ON **24.31 tok/s** (+6.3%), generated tokens identical. The older 24.10 tok/s target was pre-reconfiguration hardware and is only historical.

**2026-07-01 follow-up:** decode-only fp16 runtime einsums are implemented as opt-in `GLM_MLA_DECODE_EINSUM_FP16=1` (commit `c0dbd79`). Same-process full 8k A/B with contig ON and `n_meas=64`: fp32-einsum **24.35 tok/s**, fp16-einsum **25.28 tok/s** (+3.8%). Generated 67 tokens identical; top1 logit agreement 1.0000 over 67 positions; finite logit mean_abs 0.712647, max_abs 13.998. Region profile showed `q_abs` improved (2.6550 → 2.3654 ms/tok) but `pf_vdec` regressed (2.6838 → 2.8706 ms/tok), so this is a modest accepted speed knob, not the big win.

### A2 — Product-quant fused output path: `W_out_eff = o_proj @ wv_b`

Hypothesis: avoid runtime `pv @ wv_b` plus `o_proj` by computing an effective output tensor from high-precision source weights and quantizing that product once as its own tensor.

Important distinction:

- The old absorbed path failed because it effectively compounded products of quantized/dequantized weights and caused huge divergence.
- This experiment must compute from high-precision source weights, then quantize the product as a standalone tensor.

Tasks:

1. Build an offline script to compute `W_out_eff` from source/BF16 weights.
2. Quantize `W_out_eff` as its own tensor.
3. Add an opt-in runtime path for decode only.
4. Compare logits and generated tokens against the current dense latent path.

Correctness gates:

- Minimodel: logit stats close enough to current dense latent path, no repeated-token collapse.
- Full model: short-prompt generation non-degenerate.
- Full model: 8k generation smoke non-degenerate.

Success criteria:

- Meaningfully reduce combined `pf_vdec + pf_oproj` time.
- Improve 8k dense decode above 24.10 tok/s.

**2026-07-01 status / caution:** Do **not** start A2 product fusion yet. Co-agent review challenged A2 as higher risk than the cheaper experiments. A2 adds a large product tensor/requant path and revives the absorbed-weight correctness risk. Reconsider only after lower-risk `lat.rope` graph/fusion and/or fused latent-attention work is exhausted.

### A3 — Prototype M=1 GEMV kernel only after A0 supports it

Tasks:

1. Pick the smallest high-impact tensor family based on A0.
2. Implement a gated prototype, not a broad rewrite.
3. Add isolated numeric tests using real GLM weights and representative activations.
4. Run full generation gate before speed claims.

Risk:

- Native low-bit kernels can be numerically unsafe. The previous SM120 MoE K64/stage4 tuning caused huge activations, NaNs, and token-0 collapse. Every kernel change must have an isolated numeric gate before full-model benchmarks.

## Benchmark command

Use the fast-iterate decode command from the top of this file. Any accepted improvement must beat:

```text
Current-hardware 8k dense decode target: 25.28 tok/s
Current-hardware 8k dense TTFT for that run: 27186 ms
Required accepted flags: --single_seq_contig_latent_cache and GLM_MLA_DECODE_EINSUM_FP16=1
```

## Next recommended Idea 1 step (start here in a new session)

Start with **`lat.rope` graph/fusion investigation**, not A2. A0 showed `lat.rope` is ~**3.23 ms/tok** at 8k and remains one of the largest low-risk MLA decode costs. Inspect `exllamav3/util/rope.py` and `exllamav3/modules/mla.py` around `_latent_rope`; note RoPE already uses `ext.rope`, so the likely issue is per-layer decode launch overhead / graph capture feasibility, not Python elementwise math. Keep changes gated and default-off, add numeric/token gates before speed claims, and ask the co-agent to review the plan before committing a larger native/kernel change.

If RoPE graph/fusion is not viable, next candidates are:
1. BF16 fused latent attention/chunked matmul (`pf_attn`, ~4.23 ms/tok), likely native-kernel work.
2. MoE bsz=1 expert path (`moe.expert_fused_bsz1`, ~4.85 ms/tok), but this belongs partly to Idea 2/B-track.
3. Revisit A2 product fusion only after the lower-risk targets above.
---

# Idea 2 — Prefill MoE / expert optimization, especially older-GPU tail

## Goal

Reduce long-context prefill TTFT, especially 32k:

```text
Current 32k b12x-extend prefill: 130.5s / 251 tok/s
Current 8k b12x-extend prefill: 11.86s / 691 tok/s
```

Current evidence:

- At 32k, MoE/MLP is ~81.7% of TTFT.
- RTX 3090 and RTX 4090 tail layers are much slower per layer than SM120.
- After b12x extend, tail dense attention fallback is small. The bottleneck is MoE/expert work, not attention.

## External leads

From `GLM/WEB_search_answer.md`:

- **b12x MoE**: direct SM120 lead, but likely does not solve SM89/SM86 tail.
- **FlashInfer fused MoE**: broad MoE library, supports older architectures more broadly than b12x.
- **vLLM fused experts matrix**: useful map of Triton, FlashInfer, Marlin, CUTLASS, DeepGEMM MoE kernels.
- **DeepGEMM**: reference for FP8/FP4 MoE, likely not direct SM120/consumer-GPU fit.

Local references:

- b12x MoE:
  - `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/moe/fused/w4a16/`
  - `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/moe/fused/w4a8/`
- FlashInfer MoE:
  - `/mnt/nvme2n1/gallama2/minimaxm3/flashinfer/flashinfer/fused_moe/`
  - `/mnt/nvme2n1/gallama2/minimaxm3/flashinfer/include/flashinfer/trtllm/fused_moe/`
- Current ExL MoE implementation:
  - `exllamav3/modules/block_sparse_mlp.py`
  - `exllamav3/exllamav3_ext/quant/exl3_moe_common.cuh`

## Important split: SM120 vs SM89/SM86

Keep these sub-tracks separate:

1. **SM120 MoE path**
   - b12x MoE may help here.
   - Safe native EXL3 tuning may help prefill.
   - Must avoid prior unsafe K64/stage4 regression.

2. **SM89/SM86 tail MoE path**
   - b12x likely does not target these GPUs.
   - FlashInfer / vLLM Triton / Marlin-style kernels are more relevant.
   - This is the active way to make better use of 4090/3090 without changing layer placement.

3. **Expert parallelism / expert offload**
   - Important future direction.
   - Deferred until hardware/placement stabilizes because placement changes are currently paused.

## Experiment plan

### B0 — Isolated MoE numeric + speed harness

Purpose: prevent another kernel-speed change that silently breaks generation.

Tasks:

1. Build or extend a harness that runs a real GLM MoE layer with representative inputs.
2. Capture baseline output stats:
   - mean/std
   - min/max
   - NaN/Inf count
   - top-k expert routing distribution
3. Run on SM120, SM89, and SM86 where possible.
4. Include layer 3 / early MoE checks because prior failure showed up there.

Success criteria:

- Harness catches activation explosions like the prior `std≈251` failure.
- Baseline numbers are logged before any kernel changes.

### B1 — Inspect b12x MoE for SM120 applicability

Tasks:

1. Read b12x W4A16/W4A8 MoE host and kernel code.
2. Determine required weight layout and activation format.
3. Determine whether GLM experts can be repacked from source or EXL3 quant.
4. Identify smallest possible prototype: one layer, one expert group, prefill chunk path or decode bsz=1 path.

Success criteria:

- Written feasibility note: supported architectures, required layout, expected conversion cost, expected correctness risk.
- If feasible, one isolated layer numerical comparison before full-model integration.

### B2 — Inspect FlashInfer / vLLM MoE paths for SM89/SM86 tail

Tasks:

1. Inspect FlashInfer `fused_moe` and vLLM MoE dispatch matrix.
2. Identify kernels that support Ampere/Ada and relevant quant formats.
3. Determine whether repacking from BF16/source weights is more realistic than adapting EXL3 tensors.
4. Build a microbench with GLM-like expert dimensions if possible.

Success criteria:

- A candidate kernel exists for SM89/SM86.
- Candidate beats current ExL tail MoE timing in a shape-matched isolated bench.
- Numeric output matches baseline within acceptable tolerance.

### B3 — Full-model prefill benchmark after one validated MoE change

Only run after B0 + isolated kernel correctness pass.

Benchmark targets:

```text
8k b12x-extend prefill: 11.86s / 691 tok/s
32k b12x-extend prefill: 130.5s / 251 tok/s
```

Use fast-iterate first:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  -L 8192 --decode 1 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

If 8k wins and generation is sane, take a 32k reference point.

## Risks

- Kernel changes can produce good speed with broken logits/generation.
- b12x MoE may be SM120-only and not solve tail GPUs.
- FlashInfer/vLLM kernels may require a new expert weight layout, not direct EXL3 tensors.
- EP/offload may be the eventual best answer but is intentionally deferred.

---

# Idea 3 — DSA selector / indexer long-context R&D

## Goal

Make dynamic sparse attention selector work scale beyond 32k toward 100k+ / 1M context.

Near-term 32k caveat:

- Current full-model 32k TTFT is dominated by MoE/MLP, not selector.
- Exact selector optimization has limited 32k payoff.

Long-context reason:

- b12x extend fixed sparse attention to O(N·k) on SM120.
- Exact DSA selector still scores every query against every key.
- Naive fused exact prefill score kernel was correct but slower than cuBLAS.
- Real long-context win requires fewer candidates or exact top-k acceleration that avoids full work.

## External leads

From `GLM/WEB_search_answer.md`:

1. **TensorRT-LLM GVR Top-K**
   - Exact top-k method.
   - Decode-only.
   - Safest first selector experiment because it should preserve outputs.
2. **HISA**
   - Hierarchical coarse block filter then token refinement.
   - Approximate, quality-gated.
3. **IndexCache**
   - Reuses sparse indices across nearby layers.
   - Approximate/reuse-based, quality-gated.
4. **StreamIndex**
   - Streaming top-k to avoid giant score tensors.
   - Useful for 1M memory scaling.
5. **b12x indexer**
   - Production fused indexer/top-k reference.
   - Integration depends on layout bridge.

Local references:

- b12x indexer:
  - `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/fused_indexer.py`
  - `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/persistent_topk.py`
  - `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/tiled_topk.py`
  - `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/contiguous_kernel.py`
- Current GLM indexer path:
  - `exllamav3/modules/mla.py::_glm_dsa_topk`
  - `exllamav3/modules/mla.py::_glm_indexer_forward`
  - `exllamav3/exllamav3_ext/glm_idx.cu`

## Two-track experiment plan

### C1 — First track: exact decode GVR Top-K

Purpose: exploit temporal correlation in decode top-k without changing semantics.

Tasks:

1. Locate TensorRT-LLM GVR Top-K implementation details.
2. Instrument our decode `_glm_dsa_topk` to record per-layer top-k overlap across decode steps.
3. Prototype warm-start thresholding using previous decode step top-k indices.
4. Verify/refine to exact top-k, with fallback to current top-k when overlap is poor.
5. Compare selected indices exactly against current implementation.

Correctness gate:

- Exact top-k set match and order match where required.
- Generated tokens identical to baseline for deterministic tests.
- Fallback path preserves current behavior.

Success criteria:

- Indexer/top-k decode subregion improves without changing generation.
- If end-to-end gain is small, still keep findings for long-context decode.

### C2 — Second track: approximate prefill selector for 100k+

Order of investigation:

1. HISA-style hierarchical selector
2. IndexCache-style cross-layer index reuse
3. StreamIndex-style memory-bounded streaming top-k
4. b12x indexer layout bridge feasibility

Tasks:

1. Build an offline evaluator that compares candidate selector indices against exact current DSA indices:
   - set overlap / IoU
   - top-k rank overlap
   - first-token logits difference
   - generated token non-degeneracy
2. Start on minimodel and short contexts.
3. Move to full model only after candidate passes minimodel quality gate.
4. Measure selector scaling at 32k, then 64k/100k if memory allows.

Quality gate:

- No repeated-token / NUL / newline collapse.
- Full-model generation remains coherent on a real prompt.
- For approximate methods, log exact-match/IoU and generated-token divergence explicitly.

Success criteria:

- Demonstrate sub-O(N²) or much lower-memory selector behavior.
- Preserve generation quality well enough to justify more integration.
- Do not claim success from speed alone.

## Benchmark / measurement notes

There is no current 32k target to beat for C because it is not the primary 32k bottleneck. Use these gates instead:

```text
C1 decode exactness: exact top-k + no token changes
C2 prefill scaling: pf_idx no longer scales as exact O(N²), with quality acceptable
```

Any end-to-end benchmark still must report both prefill and decode.

---

# Recommended order of work

## Immediate

0. **Step 0:** build the 10-layer medium speed-iteration model from the existing EXL3 quant.
1. **A0:** M=1 shape inventory + BitBLAS/reference microbench, using medium10 first where useful, then full model for accepted changes.
2. **B0:** isolated MoE numeric + speed harness, using medium10 as the fast speed proxy where useful.
3. **A1:** productize single-sequence contiguous latent cache in parallel.

## Next if A0 is positive

4. **A2:** product-quant `W_out_eff = o_proj @ wv_b` experiment.
5. **A3:** prototype one M=1 GEMV replacement for the strongest shape.

## Next if B0 identifies a feasible candidate

6. **B1/B2:** b12x MoE for SM120 and FlashInfer/vLLM MoE for SM89/SM86, kept separate.
7. **B3:** 8k fast-iterate prefill benchmark, then 32k if 8k wins.

## R&D track

8. **C1:** exact GVR Top-K for decode.
9. **C2:** HISA / IndexCache / StreamIndex approximate prefill selector research.

# Final note

The highest-confidence near-term speed work is not another attention kernel. After b12x extend, attention is no longer the main full-model 32k wall. The current practical bottlenecks are:

1. decode M=1 quant/fusion efficiency, and
2. MoE/expert performance on the mixed GPU rig.

The DSA selector work remains important for future 100k+ context, but should be treated as an R&D track with strict quality gates.

---

# Session 2026-07-01 — decode-track findings + decision: **TP-tail first, prefill (C) fallback**

**Owner decision (Meo):** test the **tensor-parallel-the-slow-tail** idea (below) FIRST in the next session. If it does not pan out, continue with **C (prefill / the 32k blocker, Idea 2)**. Do NOT start lower-bit requant (A) or full EP (B) without explicit re-confirmation.

## What was tried and FALSIFIED this session (do not re-try)

All on the 8k decode fast-iterate target (~25 tok/s). Full details in `GLM/experiment_result.md` (entries dated 2026-07-01 09:35–11:20 +08). Every experiment was correctness-gated (minimodel bit-exact + full same-process A/B) and co-agent reviewed.

1. **`GLM_MLA_ROPE_GRAPH` — CUDA-graph the `lat.rope` region.** FALSIFIED: naive `torch.cuda.graph()` capture produced EMPTY graphs on non-primary split GPUs → silent RoPE skip → repeated-token collapse on 4/5 GPUs. Minimodel (single-GPU) cannot catch this. Reverted.
2. **`GLM_MLA_ROPE_Q_KERNEL` — fused C++ `rope+cast+cat` kernel.** Correctness-perfect (67/67 tokens identical, top1=1.0) but speed-neutral (25.3→25.2). Root cause: `lat.rope` is dominated by the inherent Q-assembly memory copy (q_nope_abs ~128 KB/layer into materialized Q), which both the reference `torch.cat` and the fused kernel pay — launch fusion cannot remove a copy that IS the output contract. Reverted.
3. **`GLM_FUSED_MLA_ATTN` — built-in fused attention (scalar + tiled).** Both correctness-perfect but SLOWER (scalar 0.62×, tiled 0.92×). Root cause: the large `scores` intermediate is a PREFILL figure; at decode `seqlen==1` so `scores=[H,1,L]` ≈ 2 MB, not 64 MB — eliminating it can't beat cuBLAS on a batched M=1 GEMV. Stays OFF; `--fused_attn_ab` bench mode kept as a permanent test tool.
4. **B0 — MoE bsz=1 diagnosis.** `moe.expert_fused_bsz1` = 4.69 ms/tok is the #1 single decode op. Sub-op split (via `EXL_BSM_DISABLE_BC=1`): `expert_gate_up` 2.87 + `down` 1.56 ms/tok dominate. Only 2 multi-GEMM launches/layer (NOT launch-bound); time tracks expert-weight bytes (~56 MB gate_up + ~28 MB down = **~84 MB/layer/token** at 2.25 bpw). **MoE decode is memory-bandwidth-bound reading expert weights.** A custom M=1 MoE kernel CANNOT beat HBM bandwidth — falsified.

**Thesis falsified:** *"at decode M=1, every MLA-side sub-op and the MoE expert path are already at their memory/cuBLAS floor, because the intermediates fusion targets are tiny at M=1."* The practical decode ceiling on this rig is ~25–26 tok/s without either lower-bit expert quant (quality risk) or faster-HBM hardware. **Do not re-attempt MLA decode fusion (graph / rope-fuse / attn-fuse) or an MoE decode kernel — they are proven dead ends for this rig.**

## The chosen next idea: Tensor-Parallel the slow tail (TP-tail)

**Origin:** Meo, 2026-07-01. **Status:** hypothesis to validate; NOT yet measured or implemented.

**Hypothesis:** Apply tensor parallelism to ONLY the slow tail GPUs (RTX 4090 + RTX 3090, ~1 TB/s and ~0.9 TB/s HBM, both 24 GB), so they behave as one ~2 TB/s virtual GPU for the layers they host. This directly attacks the B0 bottleneck (the memory-bound expert-weight read) without EP's routing imbalance.

**Why it is a better fit than EP for this rig:**
- Directly halves the proven bottleneck: each tail GPU reads ~42 MB instead of 84 MB, in parallel.
- Perfect load balance (TP splits every weight evenly) — unlike EP where tokens route to different experts and GPUs idle. This is exactly why pairing similar-speed GPUs (4090+3090) is the TP sweet spot.
- Tiny comm cost at decode M=1: the per-layer all-reduce is over a few KB (the M=1 output vector), so PCIe latency (~µs) dominates, not bandwidth. The parallel-read win should exceed the comm cost on the slow tail.
- Do NOT TP the fast (Blackwell) layers — adding an all-reduce there would slow already-fast layers. TP only the tail.
- Stacks with future lower-bit quant (A) — they compound.

**Why EP (Idea B) is NOT chosen instead:** AGENTS.md has EP deferred (hardware not stable); the co-agent's analysis shows EP onto incoming 3090s (~0.9 TB/s) barely relieves the 4090 tail. TP-tail sidesteps that because here the 3090 *assists* the 4090 rather than replacing it.

### Step TP-0 (MANDATORY first): measure the tail — diagnose, do not assume

The whole session's lesson: premises about where decode time goes were repeatedly wrong; measure first. Before any TP implementation, quantify the tail:

1. Per-layer, per-device decode breakdown, splitting each tail layer into **MoE-expert-read vs dense-MLP vs MLA-attention**. The existing profiler already emits `tb_forward by CUDA device` (ms/call) and the MoE subregions; confirm HOW MANY layers sit on cuda:3 (4090) and cuda:4 (3090), and CRUCIALLY whether those layers are MoE or dense (AGENTS notes the first 3 layers are dense; if the 3090 hosts dense layers, TP helps them little).
2. Estimate the TP-tail ceiling: if the tail is N MoE layers each ~0.7 ms (≈60% expert read), TP-ing them roughly halves the read → save ~0.2 ms/layer × N. Compare to total ~40 ms/token decode to get the % gain. Decision rule: if < ~3% gain, skip TP-tail and go to C; if ≥ ~6%, TP-tail is worth implementing.

Commands (reuse the dense decode profiler; placement YAML pins layers to devices):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_dense_decode.py \
  --ctx 8192 --warm 4 --prof 16 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --single_seq_contig_latent_cache
```
Also dump `GLM/glm5_2_placement_5gpu.yaml` to see the exact layer→device map and which tail layers are MoE vs dense. Record findings in `GLM/experiment_result.md` under a TP-0 entry BEFORE implementing.

### Step TP-1 (only if TP-0 shows ≥~6% ceiling): prototype TP-tail

- Scope: tensor-parallel the MoE expert GEMMs (and dense MLP if tail hosts dense layers) on cuda:3 (4090) + cuda:4 (3090) only. Column-parallel (split N) is preferred for M=1 GEMV (cheap output concat, no all-reduce sum needed) — confirm against the EXL3 multi-GEMM layout.
- ExLlamaV3 already has TP scaffolding (`model_tp_alloc`, `TPAllocation`) — investigate whether it supports per-subgroup TP for specific layers before writing new code.
- **Correctness gate (mandatory, before any speed claim):** minimodel is single-GPU and CANNOT validate multi-GPU TP. Use the full-model same-process A/B (token-for-token identical + top1_agree=1.0 over ≥16 decode positions, prefill unchanged) — the same gate that caught the graph bug. Also run the full 3.0bpw MiniMax-M3 generation smoke if relevant.
- **Speed gate:** full 8k decode fast-iterate A/B vs the current 25.28 tok/s target (contig ON + `GLM_MLA_DECODE_EINSUM_FP16=1`). Report both prefill and decode.
- Pin exact placement (YAML) for any reference number — autosplit is not reproducible.

### Risk / known unknowns
- PCIe all-reduce latency per tail layer may eat the win at low N (measure in TP-0).
- Heterogeneous pair (4090 slightly faster than 3090) → the slower partner bounds each parallel step; still ~2× over single-4090, but not 2× over a hypothetical matched pair.
- ExLlamaV3 TP may not cleanly support "TP only some layers on a device subgroup" — may need engine work. If that work is large, re-evaluate vs C.
- Placement changes are nominally paused per AGENTS, but TP-tail is a *compute-distribution* change on a pinned placement, not an autosplit/placement-strategy change — confirm with Meo if it blurs the line.

## Fallback (if TP-tail is < ~3% or engine work is too large): C — prefill / the 32k blocker

If TP-tail does not pan out, continue with **Idea 2 (prefill MoE / expert optimization)** targeting the **32k TTFT = 130 s** usability blocker. This is where the large-removable-intermediate fusion thesis GENUINELY holds (unlike decode): MoE prefill is ~81% of TTFT and the intermediates are large at prefill M>1. It is also the lowest quality-risk option (no requant). Start at B1/B2/B3 in this plan. Co-agent tie-breaker: prefill is the technically highest-EV target; the only gate was whether long-context is the priority — Meo's call, deferred until TP-tail resolves.

## Reusable toolbox (all default-off, zero cost, tested)

- `--single_seq_contig_latent_cache` / `GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1` (+6% decode)
- `GLM_MLA_DECODE_EINSUM_FP16=1` (+4% decode)
- `GLM/bench_step3_decode_vs_ctx.py --fused_attn_ab` (same-process A/B harness for the live `GLM_FUSED_MLA_ATTN` feature; useful if anyone targets prefill fusion later)
- `GLM/profile_dense_decode.py` (region profiler; `EXL_BSM_DISABLE_BC=1` exposes MoE expert sub-ops)
These stack on top of any future direction (e.g. fp16 einsum + contig + a future IQ2 quant, or + TP-tail).
- `GLM/profile_dense_decode.py::summarize_per_device` (per-device MLA/MoE attribution, R=0, module-.device-keyed)
- `GLM/probe_layer_placement.py --placement_yaml` (dump runtime module→device map under a YAML load)
These stack on top of any future direction.

---

# Session 2026-07-01 (cont., ~11:30 +08) — TP-0 DONE: tail-TP is NO-GO; reframe to matched-device TP+PP

**Owner decision (Meo):** the NEXT session tests **matched-device TP + pipeline (layer-split) hybrid** — TP the matched fast GPUs (the two RTX PRO 6000 Blackwell), pipeline/layer-split the rest (5090 / 4090 / 3090 group). Meo believes ExLlamaV3 already has both layer-split and TP-split capabilities available (to verify first). This supersedes the immediate prefill/C pivot as the primary next task; C remains the fallback.

## TP-0 outcome (decode tail-TP) — NO-GO, do not retry
Full details in `GLM/experiment_result.md` (entry dated 2026-07-01 ~11:00). Co-coded and co-validated with the second pi session.

- **Tail-TP (4090+3090) ceiling: ~1.9% realistic, ~3.9% hard ceiling — below the 3% skip bar and far below 6%.** The slow tail is structurally only ~11% of decode leaf compute; fully deleting all 10 tail layers caps at ~7.7%. No >6% case exists.
- **cuda:4 (3090) is NOT idle at runtime.** YAML load-time map is 27/33/10/8/0 (cuda:4 idle by contract — the rtx4090 `ls`-segment autosplit is constrained to device [3] only). Runtime map (after first-forward cross-segment rebalance onto cuda:4's 2GB reserve) is **27/32/9/8/2** — 2 boundary MoE layers (76,77) spill onto the 3090. The `glm5_2_placement_5gpu.yaml` comment was corrected.
- **Profiler per-device rotation bug found & fixed** (would have repeated last session's wrong-premise mistake). First reconstruction was off-by-one because `tb_forward._region_start` fires before the region-recording flip on the first windowed token → tb_forward = 77+78×14 = 1169 events, rotated. Fixed by keying the device map off the module objects (`mlas[k].device`/`mlps[k].device` post-warmup = truthful runtime device) and bucketing MLA/MoE leaf regions with R=0 alignment (MLA=1170=78×15, MoE=1125=75×15).
- **Caveat carried forward:** the per-device table keys off block `.device`, not independently-verified tensor residency; they agree here but future TP/kernel work needing exact tensor location should re-verify.

## Corrected per-device decode compute (ms/tok) — THIS is why tail-TP was doomed and matched-TP is promising

| device | GPU | layers | ms/tok | share |
|---|---|---|---|---|
| cuda:0 | RTX PRO 6000 | 27 | **13.12** | **46%** |
| cuda:1 | RTX PRO 6000 | 32 | 9.50 | 33% |
| cuda:2 | 5090 | 9 | 2.75 | 10% |
| cuda:3 | 4090 | 8 | 2.42 | 8.5% (tail) |
| cuda:4 | 3090 | 2 | 0.67 | 2.4% (loaded) |

- **Decode is cuda:0/cuda:1-bound (~79%), NOT tail-bound (~11%).** cuda:0 is further inflated by HBM contention from hosting the 'full' DSA indexer scoring + embed + 27 layers (signature: per-region slowdown scales monotonically with op size — route 1.4×, q_a 1.8×, o_proj 3.6×, expert 12× per-layer vs cuda:1; a dev-map error would scramble uniformly, not scale with op bytes).
- **Implication:** any tail-only optimization is structurally capped ~6%. To move decode you must attack the two 6000 Pros. That is what matched-device TP does.

## The new idea: matched-device TP + pipeline (TP+PP hybrid)

**Hypothesis:** TP only the matched fast GPUs (the two RTX PRO 6000 Blackwell — same SM120, same ~1.8 TB/s GDDR7), so each 6000 Pro reads HALF of each shared layer's weights per decode token; keep layer-split (pipeline) to the 5090/4090/(3090) tail. Optionally TP the 3× 3090 group similarly for whatever tail layers it hosts.

**Why this is categorically different from tail-TP (and why it could be a real win):**
1. **It attacks the 79%, not the 11%.** The two 6000 Pros hold 59/78 layers and ~79% of decode compute.
2. **At decode M=1, TP parallelizes the weight-bandwidth read across 2× HBM.** Decode is memory-bandwidth-bound reading weights (B0: ~84 MB expert weights/layer/token). 2-way TP halves each 6000 Pro's per-layer weight read. Matched HBM speed means neither GPU idles (unlike 4090+3090 where the slower partner bounds each step).
3. **Per-layer all-reduce is tiny at M=1.** Hidden = 6144 → ~12 KB; comm is latency-bound, not bandwidth-bound. If PCIe peer latency ≈ 10–30 µs/op, 59 layers ≈ ~1–1.5 ms comm — small vs the ~10–12 ms saved by halving the 6000-Pro section.
4. **Rough upside:** 6000-Pro section ~halves → potentially **+20–30% decode** (≈30–32 tok/s from ~25). Possibly more, since spreading the indexer/embed load could relieve the cuda:0 contention that inflates it today.
5. **Stacks with the existing decode toolbox** (contig latent cache + fp16 einsums) and with future lower-bit quant.

**This is the EP/TP mechanism the plan had deferred.** The deferral was "wait for hardware to stabilize"; hardware is now stable (3× 3090s present). The TP-0 data shows EP/TP-on-the-fast-GPUs — not on the tail — is the highest-value decode direction.

### Future amplification: 3.0bpw makes matched-device TP MORE impactful, not less
Meo's forward note: the rig will move from 2.25bpw to **3.0bpw** (~+33% weight bytes). Effects that grow the TP win:
- More weight bytes → more VRAM consumed → more layers spill onto the 3090 group at runtime (the tail slice grows beyond today's 11%).
- More weight bytes per layer → the memory-bound weight read dominates decode even more → parallelizing it across more HBM (TP) yields a larger absolute saving.
- So a matched-device-TP path validated at 2.25bpw should give a **bigger** relative win at 3.0bpw. Design the prototype so the TP group sizing is reconfigurable for the future 3.0bpw footprint.

### Step MTP-0 (MANDATORY first, next session): verify capability + measure the deciding factor
Same lesson as this session (and decode-fusion): premises about where time goes and what the engine supports were repeatedly wrong; verify before building.

1. **Verify ExLlamaV3 already supports per-subgroup TP + pipeline.** Meo believes both layer-split and TP-split are available. Concretely check `exllamav3/model/model_tp_alloc.py` / `TPAllocation` and the segmented loader (`model_segmented.py`): can a `segment_topology_yaml` express "these layers are 2-way TP across devices [0,1], the rest are pipeline (ls) across [2,3,...]"? If yes, quantify the config effort. If no, this is engine work — re-evaluate scope vs the ~20–30% prize before writing engine code.
2. **PCIe P2P latency/bandwidth probe between the two 6000 Pros** (the deciding factor for the all-reduce cost). Cheap, decisive: a direct torch P2P copy + a small all-reduce latency sweep. If peer latency is ~10–30 µs, the win stands; if it routes through CPU at ~50–100 µs, recompute the ceiling (still likely positive but smaller).
3. **Re-confirm the runtime layer→device map and the 79%/11% split** with `GLM/probe_layer_placement.py --placement_yaml` + `summarize_per_device`, so the TP group is sized against ground truth, not the misleading YAML comment.

### Step MTP-1 (only if MTP-0 is positive): gated prototype
- Scope: 2-way TP across cuda:0+cuda:1 (the two 6000 Pros) for the layers they currently host, pipeline to the 5090/4090/3090 tail. Start with the smallest viable slice (even a few TP'd layers) to measure per-layer speedup and all-reduce cost in isolation before full integration.
- **Correctness gate (mandatory, before any speed claim):** the minimodel is single-GPU and CANNOT validate multi-GPU TP. Use the full-model same-process A/B (token-for-token identical + top1_agree=1.0 over ≥16 decode positions, prefill unchanged) — the same gate that caught the graph bug last session. Also run the full 3.0bpw MiniMax-M3 generation smoke if relevant.
- **Speed gate:** full 8k decode fast-iterate A/B vs the current **25.28 tok/s** target (contig ON + `GLM_MLA_DECODE_EINSUM_FP16=1`). Report BOTH prefill and decode. Pin exact placement (YAML).
- If decode wins and generation is sane, also re-benchmark at 3.0bpw once that quant is loaded, since the win should grow.

### Risk / known unknowns
- PCIe all-reduce latency per TP'd layer (measure in MTP-0-2). No NVLink expected on workstation boards.
- Whether ExL's TP scaffolding supports "TP a subgroup + pipeline the rest" without engine work (MTP-0-1).
- TP changes numerics → full-model A/B gate required.
- This is a parallelism-scheme change on a pinned placement (a compute-distribution change, not an autosplit/placement-strategy change — same category the plan carved out for TP-tail). Confirm with Meo if it blurs the placement-pause line.

## Fallback ordering if matched-device TP does not pan out
1. **C / prefill / 32k TTFT blocker** (the plan's original fallback) — prefill is compute-bound so fusion genuinely holds there; the tail is likely a bigger prefill villain too (prefill latency = Σ over layers). Start with a per-device PREFILL breakdown (reuse the corrected module-.device attribution, NOT event reconstruction — prefill hits the transformer.py `if prefill` early-exit that breaks event ordering), then decide B-track kernel vs prefill-TP-tail.
2. A-track lower-bit expert quant (quality-gated, multi-day) — deferred unless explicitly re-confirmed.
# Session 2026-07-01 (cont., ~12:30 +08) — MTP-0 DONE (POSITIVE); MTP-1 BLOCKED on missing MLA tp_export/tp_import

**Owner decision (Meo):** implement DeepSeek-style MLA tensor-parallel sharding in the NEXT session and continue matched-device TP from there. Full MTP-0/1 detail is logged in `GLM/experiment_result.md` (entry dated 2026-07-01 ~12:30). This section is the handover.

## MTP-0 outcome — POSITIVE on all three gates (do NOT re-verify)

1. **Capability (MTP-0-1): YES.** `Model.load(segment_topology_yaml=<yaml>, tensor_p=True, ...)` runs the segmented TP+PP loader in `exllamav3/model/model_segmented.py`. The YAML accepts arbitrary interleaving of `kind: tp` segments (tensor-parallel a layer range across a device group, with `options: {tp_backend, moe_tensor_split, tp_dev_limits, placement_yaml}`) and `kind: ls` segments (pipeline/layer-split). Multiple TP segments coexist via disjoint NCCL process groups. GPU ownership is disjoint across segments by construction. **CRITICAL gotcha:** the segmented/TP branch is gated on `tensor_p=True` (model.py:456 `if not tensor_p:`); a segment topology YAML is silently ignored unless `tensor_p=True` is also passed. `GLM/probe_layer_placement.py` is already fixed to set it.

2. **Comm latency (MTP-0-2): POSITIVE — NCCL mandatory.** `GLM/probe_p2p_latency.py` between GPU0 + GPU5 (the two RTX PRO 6000):
```text
can_device_access_peer 0->1: True   1->0: True
raw D2D copy: ~5.7 us flat floor (64..32768 bf16 elems), 11.5 GB/s @ 64 KB
NCCL all_reduce: 6144 elem(12KB) = 9.5 us, 8192(16KB) = 21 us, median ~10-15 us
GLOO all_reduce: ~70-100 us (CPU-staged, too slow)
```
7 GPUs, ALL pairs = NODE (PCIe via host bridge, one NUMA node), NO NVLink/PIX/PXB anywhere. ExL backend mapping: `TPBackendNCCL` -> `dist.all_reduce` (~10-15 us, USE THIS); `TPBackendNative` -> `pg_all_reduce_cpu` shared-memory CPU-staged (~80 us, kills the win). **TP segment MUST set `tp_backend: nccl`.** Ceiling: ~2 reductions/layer x 60 TP'd layers = ~120 tiny reductions/token x ~12 us = **~1.4 ms/tok (~3.5% of the ~40 ms decode)** vs ~11 ms projected weight-read saving -> net ~+9-10 ms -> ~33 tok/s from 25 (+~30%). NCCL also has a built-in profiler: `EXL_TP_PROFILE=1` (TPBackendNCCL.profile_summary) to measure the REAL comm cost end-to-end after load.

3. **Layer map (MTP-0-3):** runtime map 27/32/9/8/2 (cuda:4/3090 carries ~2 boundary MoE layers at runtime). The TP group is the 59 layers on cuda:0+cuda:1 (~79% of decode leaf compute).

## MTP-1 outcome — segmented loader WORKS; blocked ONLY on MLA (not infra)

The topology `GLM/glm5_2_tp2pp_topology.yaml` (2-way TP over cuda:0/1 for layers [0,60) + ls tail 5090/4090, tp_backend=nccl, moe_tensor_split=true) loads correctly into the segmented TP path and NCCL inits + warms on both ranks:
```text
[segmented] topology=... segments=3 inner_layers=[0,78)
[segmented]   pros_tp: kind=tp layers=(0,60) devices=[0,1] modules=61 output_device=0 backend=nccl opts={'moe_tensor_split': True}
[segmented]   rtx5090: kind=ls layers=(60,70) devices=[2] modules=10
[segmented]   rtx4090: kind=ls layers=(70,78) devices=[3] modules=10 +epilog
 -- NCCL init: world_size 2, rank 0/1 ... Finished NCCL warmup
```
Then crashes in TP weight export:
```text
model_tp.py:531  exported = module.tp_export(self.plan, producer)
transformer.py:401 TransformerBlock.tp_export iterates (attn_norm, attn, attn_post_norm, mlp_norm, mlp, mlp_post_norm)
module.py:123  raise NotImplementedError()   <- the `attn` child is MLA
```

**Root cause:** MLA implements NEITHER `tp_export` nor `tp_import` (they inherit `Module`'s `NotImplementedError`). Every OTHER block child (RMSNorm/GatedRMSNorm, Linear, BlockSparseMLP/MoE) implements TP. MLA's `forward` already has the runtime hook `if self.tp_reduce: params["backend"].all_reduce(o, tag="attn")` (mla.py:499), and `tp_reduce` is set True inside each module's `tp_import` — but MLA has no `tp_import`, so the hook never fires. **The runtime is TP-ready; only the weight sharding was never written.** This is NOT an infra problem.

## NEXT SESSION: implement DeepSeek-style MLA TP sharding (the unblock)

**Start here.** Add `tp_export` + `tp_import` to `exllamav3/modules/mla.py::MLA`, following `exllamav3/modules/attn.py::Attention.tp_export/tp_import` as the template. The scheme is the standard DeepSeek-V3 MLA TP:

- **REPLICATE** (full weights on every rank): `q_a_proj` (hidden->q_lora_rank), `kv_a_proj_with_mqa` (hidden->kv_lora_rank+qk_rope), `q_a_layernorm`, `kv_a_layernorm`, and ALL DSA indexer linears (`glm_indexer_wq_b`, etc.) — the selector MUST pick identical keys on both ranks, so it cannot be sharded.
- **HEAD-SPLIT** by `num_heads`: `q_b_proj` (out = num_heads * qk_head_dim), `kv_b_proj` (out = num_heads * (qk_nope_head_dim + v_head_dim)), `o_proj` (in = num_heads * v_head_dim). Per-rank `num_heads` = local contiguous head shard; set `self.tp_reduce = True` so the partial `o_proj` outputs sum via the existing all_reduce.
- **Latent-mode interaction (GLM_MLA_MODE=latent, the production path):** num_kv_heads=1 single 576-wide MQA latent is produced by the REPLICATED `kv_a_proj_with_mqa`, so both ranks write the same latent KV — consistent, just a duplicated cache. Verify the latent cache page accounting still keys correctly when two ranks hold identical num_kv_heads=1 cache for the same layer. `_latent_mode` is fixed at construction from env; confirm the exported `kwargs` carry it (or that import re-reads the same env) so both ranks agree on latent vs decompressed.
- Set `module.tp_reduce = True` on the MLA instance in `tp_import` (mirror attn.py:1992, mlp.py:363).

**Scope:** ~150–250 lines, but correctness-sensitive. The plan unit for attention in the TP `plan` is `"heads"` (see attn.py tp_import `first, last, unit = plan[key]; assert unit == "heads"`). MLA's q_b/kv_b/o must be registered with a channel key the allocator plans in heads — check how MLA's linears are keyed today and whether the allocator already emits a heads plan for them; if not, register one (mirror how Attention registers q_proj/k_proj).

### Correctness gate (MANDATORY before any speed claim) — the minimodel CANNOT validate multi-GPU TP

Use the **full-model same-process A/B**: load the TP+PP topology once, generate with (a) the new MLA-TP path and (b) confirm token-for-token identical to the current dense-BF16 latent reference path + `top1_agree = 1.0` over >=16 decode positions, prefill unchanged. This is the SAME gate that caught last session's CUDA-graph bug. Also run a short generation coherence check on a real prompt (no repeated-token / NUL / newline collapse). Logit stats (mean_abs, max_abs, finite check) over >=16 positions.

### Speed gate (only after correctness passes)

Full 8k decode fast-iterate A/B vs the current **25.28 tok/s** target (contig ON + `GLM_MLA_DECODE_EINSUM_FP16=1`). Report BOTH prefill and decode. Pin exact placement (the TP topology YAML). Use `EXL_TP_PROFILE=1` to dump the real end-to-end all_reduce cost and compare to the ~1.4 ms/tok estimate. If decode wins and generation is sane, re-benchmark at 3.0bpw later (the win should grow with weight bytes).

### Commands (next session)

Load probe (does MLA TP load now? does the device map show every TP'd layer on BOTH cuda:0 and cuda:1?):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/probe_layer_placement.py \
  --placement_yaml GLM/glm5_2_tp2pp_topology.yaml --reserve 16,16,5,2
```
P2P/comm re-probe (already done; rerun only if hardware changes): `CUDA_VISIBLE_DEVICES=0,5 python GLM/probe_p2p_latency.py`

### Why this unblocks BOTH decode-TP and prefill-TP (fallback C)

Prefill-TP — the likely best lever for the 32k TTFT blocker (fallback C, MoE is ~81% of TTFT) — hits the SAME MLA-TP blocker. Implementing MLA `tp_export`/`tp_import` once unblocks both tensor-parallel decode (this track) and tensor-parallel prefill (fallback C). So this is not decode-only work.

## Artifacts produced this session (committed)

- `GLM/probe_p2p_latency.py` — P2P copy + NCCL/gloo all_reduce latency probe (module-level `_ar_worker`).
- `GLM/glm5_2_tp2pp_topology.yaml` — the 2-way-TP [0,60) over cuda:0/1 + ls 5090/4090 topology (tp_backend=nccl, moe_tensor_split=true).
- `GLM/probe_layer_placement.py` — fixed to pass `tensor_p=True` alongside `segment_topology_yaml`.
- `GLM/experiment_result.md` — full MTP-0/1 entry (2026-07-01 ~12:30 +08).

## If MLA TP turns out to be larger than expected

Re-apply the plan's risk rule: if the MLA head-split + latent-mode interaction proves to be deep engine work (e.g. the latent cache page accounting or the b12x/indexer runtime path fights the per-rank head shard), STOP and re-evaluate vs fallback C (prefill / 32k). Do NOT burn more than one session on it without re-confirming with Meo. The cheapest partial win — TP-shard only MoE/MLP and REPLICATE MLA attention — is NOT recommended: it doubles MLA VRAM (likely won't fit on the 96 GB cards already holding ~76 GB) and skips the attention BW saving, so go straight for full MLA head-sharding.

---

# Session 2026-07-01 (cont., ~14:00 +08) — NEW PHASE TRACK: borrowable ideas from SGLang + ktransformers

**Owner decision (Meo):** capture the findings from the ktransformers + SGLang investigation into a new *future* phase track. Do NOT start this track now — the active work is the MLA `tp_export`/`tp_import` unblock above. This section is a backlog of ideas to investigate in a later phase, with explicit file references so a new session can find the reference code without re-discovery.

**Full investigation writeup:** `GLM/FINDINGS_ktransformers_sglang_dsa_mla.md` (read this first).

**Cloned reference repos (read-only, do not modify):**
- `/mnt/nvme2n1/gallama2/work/ktransformers` (v0.6.3.post1) — CPU MoE-offload framework.
- `/mnt/nvme2n1/gallama2/work/sglang` (shallow clone, commit a7390b1) — the real MLA+DSA code.

**Key framing conclusion:** ktransformers does NOT implement MLA or DSA. It is a CPU MoE-expert-offload layer; for GLM-5.2 it delegates all attention to SGLang's `dsa`/`nsa` backend. The meaningful comparison is **SGLang DSA+MLA vs our latent-MLA + b12x path**. The headline discovery: **SGLang ships fully-absorbed latent MLA in production FP8** — the exact thing our `FINDINGS.md` declared "DEAD for the quant (74× logit-std divergence)". Our breakage smells like a scale-precision / precompute-absorption-compounding artifact, not absorption itself.

## Phase S — borrowable ideas, ranked (investigate in a LATER phase)

These are grouped by where they slot into the existing Idea 1/2/3 structure. Each item lists the SGLang file to study and the relevant anchor inside it.

### S1 — Reframe absorbed MLA: useful sanity check, NOT the next speed path

**2026-07-01 review conclusion:** do **not** treat S1 as the next big speed idea. It is useful because it clarifies the old failure: absorbed MLA algebra is valid, but **precomputed absorbed products from EXL3 weights are dead**. The current latent/no-product path is already the right response to that failure.

The SGLang finding does **not** directly supersede our current latent path. SGLang's generic MLA path still performs runtime `q_nope @ w_kc`, latent attention, runtime `attn_output @ w_vc`, and `o_proj`; that is the same cost family as our `lat.q_abs`, `pf_vdec`, and `pf_oproj`. To turn this into speed, we would need SGLang's real kernel advantages around those operations (FP8/quantized BMM for `w_kc/w_vc`, graph/split-op handling, and sparse prefill kernels), not just the FP8 cache layout.

- **The SGLang cache layout** (per token, per layer, MQA):
  ```
  [ fp8_e4m3 nope(512) | fp32 scales(4 groups × 4B = 16B) | bf16 rope(64 dims = 128B) ]
  = 528 + 128 = 656 bytes/token/layer
  ```
  i.e. per-128-element FP8 group scales inline-packed; rope kept bf16 (too short / angle-sensitive to quantize).
- **Reference files (study in this order):**
  - `/mnt/nvme2n1/gallama2/work/sglang/python/sglang/srt/layers/attention/dsa/quant_k_cache.py` → `quantize_k_cache_separate` (layout + the separate nope/rope quantization path) and `_quantize_k_cache_ref` (the readable reference impl of the inline-group layout).
  - `/mnt/nvme2n1/gallama2/work/sglang/python/sglang/srt/layers/attention/dsa/triton_sparse_mla.py` → `triton_sparse_mla_fwd` (proof that the nope latent is reused as V — only valid because MLA is absorbed).
- **What is already known locally:** our `_pack_mla_kv` already implements this 656-byte layout, and `GLM/experiment_result.md` records it as byte-identical to b12x and numerically faithful in the isolated oracle test. The later EXL3 failure came from precomputed folded products (`kv_b^T @ q_b`, `o_proj @ kv_b_v`) and dense folded-weight storage, not from this cache byte layout.
- **If this is revisited:** do **not** re-test the old precomputed-product absorbed path. Test only a SGLang-style runtime/no-product absorbed path against the current BF16 latent path, and only accept it if it reduces the measured `q_abs`, `pv@wv_b`, or `o_proj` costs without reintroducing FP8-cache generation collapse.
- **Where our original breakage is documented:** `GLM/FINDINGS.md` §3 (V-head-dim convention) and the "absorbed MLA / b12x is DEAD" line in `GLM/README.md`.
- **Interaction with active work:** independent of the MLA-TP track. Can be spiked in isolation on a single SM120 GPU.

### S2 — FP8 P→V GEMM trick in sparse prefill (extends Idea 2 / C2)

- **Trick:** softmax probs P ∈ [0,1], so scale to fp8 range before the PV GEMM: `p_fp8 = (p * fp8_max).to(fp8); pv = dot(p_fp8, kv)/fp8_max`. Halves the PV tensor-core cost (fp8 vs bf16), numerically safe because P is bounded.
- **Only possible because MLA is absorbed** (V = the nope latent `kv_main`, reused for both qk and pv dots).
- **Reference:** `/mnt/nvme2n1/gallama2/work/sglang/python/sglang/srt/layers/attention/dsa/triton_sparse_mla.py` → `_sparse_mla_fwd_kernel`, lines around `p_fp8` / `pv = tl.dot(p_fp8, kv_main)`.
- **Slot:** prefill-path optimization only if/when we are already building a sparse-extend kernel. This is attention-side work; current 32k TTFT is mostly MoE/MLP, so do not start here as the main 32k speed effort.

### S3 — Skip-topk early exit (extends Idea 3 / indexer)

- **Trick:** if `seq_len <= index_topk`, skip the entire score + topk and just take every block. Free correctness+speed win for short-context runs and correctness fixtures.
- **Reference:** `/mnt/nvme2n1/gallama2/work/sglang/python/sglang/srt/layers/attention/dsa/dsa_indexer.py` → `_should_skip_logits_computation` (and the call site inside `forward_cuda`).
- **Our indexer:** `exllamav3/modules/mla.py::_glm_dsa_topk` / `_glm_indexer_forward`.

### S4 — NaN guards in every flash/sparse kernel (cheap correctness insurance)

- `m_safe = where(m_new == -inf, 0, m_new)` before `exp` (avoids exp(-inf+inf)=NaN on all-masked rows); `l_safe = where(l_i == 0, 1, l_i)` for empty topk.
- **References:** `triton_sparse_mla.py` (`m_safe`, `l_safe`), and the decode partial kernel in `tilelang_kernel.py` → `sparse_mla_fwd_decode_partial[_fp8]`.
- **Slot:** defensive addition to any triton/tilelang kernel we write.

### S5 — Decode partial + combine two-kernel strategy

- **Why:** decode is memory-bound; a single fused kernel underutilizes SMs at batch=1 / small topk. SGLang splits into many small parallel tiles (grid = `seq_len × N_GROUPS`), each writes a partial `(O, lse)`, then a combine kernel does log-sum-exp merge.
- **References:** `/mnt/nvme2n1/gallama2/work/sglang/python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` → `sparse_mla_fwd_decode_partial`, `sparse_mla_fwd_decode_partial_fp8`, `sparse_mla_fwd_decode_combine`.
- **Slot:** relevant only if/when we build a native sparse/DSA decode attention kernel. Do **not** apply this to dense BF16 decode: dense decode fusion was already falsified as a speed path in this session.

### S6 — Dual-stream KV / index_k cache store overlapped with q-projection

- **Trick:** overlap the KV-cache / index_k-cache *store* with q-projection compute on an alt CUDA stream (free latency hide if a spare stream exists).
- **Reference:** `dsa_indexer.py` → `forward_cuda` `enable_dual_stream` / `self.alt_stream` paths.
- **Slot:** minor prefill/decode latency hide. Low risk, but only worth a measured spike if profiling shows KV/index-cache store cost is visible.

### S7 — Un-concatenated q_nope / q_rope into the kernel

- **Trick:** feed `q_nope[512]` and `q_rope[64]` as two separate tensors through the kernel instead of materializing a concatenated 576-wide q. Avoids a pointless concat inside kernels that already consume the two halves separately. Our standalone `GLM_MLA_ROPE_Q_KERNEL` experiment showed this is not enough by itself because the Q output copy remains part of the contract.
- **Reference:** `triton_sparse_mla.py` → `triton_sparse_mla_fwd` (signature takes `q_nope`, `q_rope` separately).
- **Slot:** use this only as part of a new sparse prefill/decode kernel interface; do not treat it as its own optimization project.

## Phase KT — ktransformers CPU MoE expert offload (the one different idea from ktransformers)

**This is the ONLY genuinely different idea ktransformers contributes.** Everything else above came from SGLang.

- **Idea:** keep only a hot subset of the 256 experts on GPU, offload the rest to CPU RAM, and **dynamically swap** experts based on router output (uniform expert placement). MLA/DSA stay on GPU; only experts move. This directly attacks our documented bottleneck (3090/4090 MoE layers ~30× slower than 6000 Pro).
- **Reference files:**
  - `/mnt/nvme2n1/gallama2/work/ktransformers/kt-kernel/operators/moe_kernel/` (AMX/AVX2/llamafile CPU MoE backends).
  - `/mnt/nvme2n1/gallama2/work/ktransformers/kt-kernel/operators/mla-tp.hpp` (NUMA-sharded CPU MLA — legacy DeepSeek path, reference only).
  - `/mnt/nvme2n1/gallama2/work/ktransformers/doc/en/kt-kernel/GLM-5.2-Tutorial.md` (the SGLang+KT launch recipe; flags `--kt-cpuinfer`, `--kt-num-gpu-experts`, `--kt-enable-dynamic-expert-update`, `--kt-expert-placement-strategy uniform`, `--kt-gpu-prefill-token-threshold`).
- **Caveats:** needs large CPU RAM + many CPU threads (their tuned config = 96 threads, 2 NUMA pools); our rig's CPU side is untested. **Worth a spike only AFTER MLA correctness lands and after the TP-tail/TP-fast work is exhausted** — not before. This overlaps conceptually with Idea 2's deferred "expert parallelism / expert offload" sub-track (B-split track 3).

## SGLang reference file map (for future sessions)

DSA/MLA backend root: `/mnt/nvme2n1/gallama2/work/sglang/python/sglang/srt/layers/attention/dsa/`

| File | What to study |
|------|---------------|
| `triton_sparse_mla.py` | FP8 P→V trick (S2), absorbed V-reuse, un-concat q (S7), NaN guards (S4) |
| `tilelang_kernel.py` → `sparse_mla_fwd_decode_partial[_fp8]`, `..._combine`, `fp8_index`, `act_quant` | decode partial+combine (S5), indexer FP8 score GEMM |
| `quant_k_cache.py` → `quantize_k_cache_separate`, `_quantize_k_cache_ref` | the per-128-group inline-scale FP8 latent layout (S1) |
| `dsa_indexer.py` → `forward_cuda`, `_should_skip_logits_computation`, `forward_indexer` | skip-topk early exit (S3), dual-stream store (S6) |
| `dsa_topk_backend.py` | pluggable topk backend (`fast_topk_v2` / torch / flashinfer) |
| `dsa_backend_mtp_precompute.py` | multi-step speculative-decode metadata precompute |
| `../nsa/triton_decode/triton_mla_kernels_decode_fused.py` (3059 LOC) | dense (non-sparse) MLA decode kernel reference |

## Decision / ordering note

These are FUTURE-phase backlog items, not next-session work. The active next task remains the **MLA `tp_export`/`tp_import` unblock** (matched-device TP, section above).

**Updated recommendation after 2026-07-01 review:** do **not** start with S1 as a speed project. S1 is a sanity/reframing note: it confirms the current latent/no-product direction and warns against precomputed absorbed products on EXL3. It does not by itself unlock speed.

Practical ordering:

1. **Do S3/S4 opportunistically** whenever touching the indexer or writing a sparse/flash kernel. Skip-topk and NaN guards are cheap and low-risk.
2. **Consider S6 only with a profile trigger** showing KV/index-cache store overhead worth hiding.
3. **Do S2/S5/S7 only inside a future sparse prefill/decode kernel effort.** They are kernel-design details, not standalone next projects.
4. **Keep KT CPU MoE expert offload as a larger later spike.** It is the only borrowed idea that directly attacks the MoE bottleneck from a different direction, but it has significant system-integration risk.

For near-term speed, prioritize the non-SGLang tracks already selected above: **TP-tail / TP-fast** if the goal is mixed-GPU utilization, or **Idea 2 prefill MoE optimization** if the goal is reducing 32k TTFT. SGLang remains useful as an engineering reference, not as a direct attention-speed shortcut for the current bottleneck.

---

# Session 2026-07-01 (~15:00 +08) — MLA tp_export/tp_import IMPLEMENTED (loads OK); blocked on latent-cache × TP plumbing

**Status: PROGRESS, handover.** The DeepSeek-style MLA TP sharding is implemented and proven to LOAD and run through the head-split projection math. One engine-integration item remains (latent cache under TP). Full detail in `GLM/experiment_result.md` (entry dated 2026-07-01 ~15:00).

## Done this session (do NOT redo)
- `MLA.__init__` accepts optional pre-built (head-sharded) submodules for the TP-import path; non-TP construction unchanged.
- `MLA.load` split into `load` + `load_local(device)` (post-load setup without recursing into already-placed submodules).
- `MLA.make_tp_allocation`: one heads-keyed allocation (channel_width=2 for GLM-5.2 so kv_b's 448/head stays 128-aligned).
- `MLA.tp_export` / `MLA.tp_import`: DeepSeek scheme — REPLICATE q_a/kv_a/norms/indexer, HEAD-SPLIT q_b/kv_b/o, all_reduce on o_proj.
- Two bring-up bugs fixed: (B1) shared-vs-full indexer layers; (B2) `Linear.tp_export` padded-out_features latent bug (kv_a 576→640).
- **MLA TP now LOADS** (`probe_layer_placement --tensor_p` clean exit, NCCL warms both ranks). Generation runs through `_project_latent` (head-split shapes correct).
- New gate script: `GLM/test_mla_tp_correctness.py` (full-model greedy A/B; prints TOKENIDS for diffing).

## The single remaining blocker (start here next session)
`model_tp.py:574-575` sends `params["cache"] = id(cache)` (int) to workers. MLA's `forward_cache_latent` calls `cache.get_layer(...)` on it → `AttributeError: 'int' object has no attribute 'get_layer'`.

**MUST understand first:** how does a basic-TP Attention worker resolve that int back to a cache layer? `Attention` has `if self.has_split_cache: cache = self.tp_cache_lookup[cache]` but `has_split_cache` is only set when cache_layers are exported — and basic TP exports `cache_layers=[]`. No worker-side `params["cache"]` restoration was found in `model_tp*.py`/`model.py`. Likely answer: the worker holds a per-rank engine Cache via `cache_weakrefs[id]`, created when the Generator attaches the Cache to the TP model (trace `Cache.attach_to_model` + the TP dispatch path). Confirm, then apply the same resolution to MLA's `forward_cache_latent`. The MLA latent cache is num_kv_heads=1 (replicated, not head-split), so this is plumbing, not sharding.

## Correctness + speed gates (unchanged from prior handover; only after the blocker is fixed)
1. `GLM/test_mla_tp_correctness.py --tensor_p` to a full generation, then the non-TP reference; diff `TOKENIDS` (must be token-identical; top1_agree=1.0).
2. Only then: fast-iterate decode bench vs **25.28 tok/s**; report BOTH prefill and decode; pin exact placement YAML.

## If the cache plumbing turns into deep engine work
Re-apply the plan's risk rule: STOP after this one session of MLA-TP work and re-confirm with Meo vs fallback C (prefill/32k). Note prefill-TP (C's best lever) hits the SAME MLA-TP code, so finishing MLA TP unblocks both.

---

# Session 2026-07-01 (~13:20-13:40 +08) — MLA TP functional gate PASS; speed gate negative/blocked

**Status: MTP-1 functional unblock complete, but speed path is not accepted.** Full details are logged in `GLM/experiment_result.md` under the matching entry.

## Done
- Fixed MLA latent cache under TP by exporting/importing worker-local cache layers and resolving `params["cache"]` to a `CacheLayer` in TP workers.
- Fixed TP-imported MLA DSA state:
  - `tp_export` now includes `glm_indexer_present` / `glm_indexer_topk`.
  - Segmented TP+PP now returns `_glm_dsa_topk` from the TP segment output rank so downstream layer-split shared-indexer layers can reuse it.
- Fixed TP profiler metadata crash where `TransformerBlock.device` can be an int.
- Fixed `GLM/test_mla_tp_correctness.py` so `--reserve` is actually passed to `model.load`.
- Added `--tensor_p` to `GLM/bench_step3_decode_vs_ctx.py` for topology YAMLs with `kind: tp`.

## Correctness result
Short full-model greedy A/B is token-identical:

```text
TP TOKENIDS  = [785, 6722, 315, 9621, 374, 12089, 13]
REF TOKENIDS = [785, 6722, 315, 9621, 374, 12089, 13]
TEXT         = "The capital of France is Paris."
```

This proves the MLA TP cache/DSA plumbing works for the short full-model generation gate. It is not yet the >=16-position top1/logit gate.

## Speed / capacity result
- Mandatory 8k dense decode fast-iterate benchmark with `GLM/glm5_2_tp2pp_topology.yaml` **cannot load**. Cache size 8448 tokens; 4090 tail segment `[70,78]+epilog` fails at `idx=9/10 module=TransformerBlock` even with tail reserve reduced from 2 GB to 0 GB.
- 4k fallback benchmark loads and generates coherent text, but is **slow**:
  - prefill 560.7 tok/s, TTFT 7305 ms
  - decode 11.98 tok/s
  - historical non-TP 4k dense baseline is 24.29 tok/s, TTFT 7219 ms

## Decision point
Do **not** update the fast-iterate target and do **not** claim matched-device TP is a speed win. The current 4-GPU TP+PP topology is both 8k-capacity-blocked and slower at 4k.

Recommended next choice:

1. If Meo still wants TP investigated, first approve a topology change that includes the 3090 tail device so 8k can load, then profile the 4k TP fallback to find why decode collapses to 11.98 tok/s.
2. Otherwise pivot to C / prefill-32k work. The matched-device TP speed thesis is not validated by this prototype.

---

# Session 2026-07-01 13:50 +08 — TP slowdown profile complete

**Status: profile says the current TP+PP speed path is structurally bad as implemented.** Full detail is in `GLM/experiment_result.md` under the matching entry.

## What was profiled
4k dense latent fallback, same topology:

```text
TP [0,60) on cuda:0/1 RTX PRO 6000, NCCL, moe_tensor_split=true
LS [60,70) on cuda:2 RTX 5090
LS [70,78]+epilog on cuda:3 RTX 4090
```

Instrumentation added to `GLM/profile_dense_decode.py`: `--tensor_p`, TP worker module summaries, NCCL all-reduce summaries, and BSM phase summaries. `EXL_BSM_PHASE_PROFILE=1` initially crashed on `torch.device`; fixed in `block_sparse_mlp.py`.

## Result
Profile-window speed: TTFT 7413.6 ms, prefill 552.5 tok/s, decode 14.34 tok/s with profiler overhead; generation was coherent (`19` tokens, `17` unique, `max_run=1`).

The slowdown is **not mainly the 5090/4090 tail**:

- `tb_forward`: TP/front segment ~54.2 ms/tok, 5090 tail ~9.1 ms/tok, 4090 tail ~7.2 ms/tok.
- TP workers spend ~1063 ms over 19 decode-shaped tokens, i.e. ~56 ms/decode-token per rank, for the front 60 layers alone.
- Decode-shaped NCCL all-reduces are large: `(1,1,6144)` reductions cost roughly 6-10 ms/decode-token per rank, with 120 tiny reductions/token across the TP segment.
- Original assumption "NCCL is ~1.4 ms/tok" is false for the current implementation.

## Decision update
Do **not** keep pushing this exact `moe_tensor_split` matched-device TP+PP path as a speed track unless the next change directly reduces all-reduce count/latency or changes the parallelization strategy. Adding the 3090 tail may make 8k load, but it does not fix the main 4k slowdown shown by the profile.

Best next choices:

1. Pivot to C / prefill-32k work.
2. If continuing TP, do a narrow ablation/prototype around MoE expert parallelism or reduced all-reduce frequency, not another placement-only experiment.

---

# Handover 2026-07-01 — Continue with default MoE TP (`moe_tensor_split=false`) ablation

**User correction / next-session direction:** Meo recalls that ExLlama default TP made the rig faster, and that is plausibly a different path from the tested `moe_tensor_split=true` topology. Continue testing TP, but test the **default MoE expert-parallel mode**, not the tensor-split MoE mode.

## Key distinction

The bad profile above applies to this explicit topology option:

```yaml
options: {tp_backend: nccl, moe_tensor_split: true}
```

That makes `BlockSparseMLP.make_tp_allocation()` use `channel_unit="channels"`:

```text
GPU0: channel slice of all 256 experts
GPU1: channel slice of all 256 experts
```

Every selected expert participates on both ranks and then reduces partial hidden outputs. This created many small per-token reductions and was slow.

Default ExLlama MoE TP is different. If `moe_tensor_split` is omitted or false, `BlockSparseMLP.make_tp_allocation()` uses `channel_unit="experts"`:

```text
GPU0: subset of whole experts
GPU1: subset of whole experts
```

For bsz=1 decode with top-k=8, this can be faster because only ranks owning selected experts do expert GEMMs, and the MoE work is expert-parallel rather than channel-split. Therefore **do not treat the `moe_tensor_split=true` failure as proof that default TP is slow**.

## Start here next session

Create a second topology YAML next to `GLM/glm5_2_tp2pp_topology.yaml`, for example:

```text
GLM/glm5_2_tp2pp_topology_moe_ep.yaml
```

Same segments and devices, but remove `moe_tensor_split: true` or set it false:

```yaml
segments:
  - {kind: tp, name: pros_tp, devices: [0, 1], layers: [0, 60], output_device: 0,
     options: {tp_backend: nccl}}
  - {kind: ls, name: rtx5090, devices: [2], layers: [60, 70]}
  - {kind: ls, name: rtx4090, devices: [3], layers: [70, 78], include_epilog: true}
```

Keep this as an ablation only; do not edit the existing `glm5_2_tp2pp_topology.yaml` until the result is known.

## Required test order

1. **Short correctness first** using `GLM/test_mla_tp_correctness.py` with `--tensor_p` and the new topology. Compare against the existing non-TP reference. Token IDs should match for the short prompt before any speed claim.
2. **4k fallback speed next** because the current 4-GPU topology cannot load 8k with the 4090 tail. Use the same command as the prior 4k fallback, only swapping `--placement_yaml` to the new `moe_ep` topology. Record BOTH prefill and decode and generated-token degeneracy stats.
3. **Profile only if speed is still bad.** Use `GLM/profile_dense_decode.py --tensor_p` with `EXL_TP_MODULE_PROFILE=1 EXL_TP_PROFILE=1`. Check whether all-reduce count and decode-shaped `(1,1,6144)` NCCL time dropped versus the `moe_tensor_split=true` run.
4. **8k remains capacity-blocked** on this 4-GPU topology unless the tail placement changes. Do not spend time rerunning 8k until the topology includes enough tail VRAM or Meo approves placement changes.

## Baselines to compare

- Bad `moe_tensor_split=true` 4k fallback benchmark: prefill **560.7 tok/s**, TTFT **7305 ms**, decode **11.98 tok/s**, coherent generation.
- Bad `moe_tensor_split=true` profile: instrumented decode **14.34 tok/s**, TP/front `tb_forward` ~**54.2 ms/tok**, decode-shaped all-reduce roughly **6-10 ms/decode-token/rank**, ~120 tiny reductions/token.
- Historical non-TP 4k dense baseline: decode **24.29 tok/s**, TTFT **7219 ms**. Treat this as historical, not current-hardware perfect A/B, but it is still the rough speed target for the 4k fallback.

## Decision rule

If default MoE expert-parallel TP improves meaningfully over **11.98 tok/s** and generation stays sane, continue TP work. If it is still far below non-TP 4k, stop TP placement experiments and pivot to the prefill/C track or a real MoE expert-parallel redesign.

## Result 2026-07-01 14:13 +08 — NEGATIVE

Default MoE expert-parallel TP was tested with the new ablation topology
`GLM/glm5_2_tp2pp_topology_moe_ep.yaml` (same TP+PP segments, `tp_backend=nccl`,
`moe_tensor_split=false` by omission).

**Correctness:** PASS. Short full-model TP generation produced the same token IDs
as the recorded non-TP reference:

```text
[785, 6722, 315, 9621, 374, 12089, 13]
```

**4k fallback speed:** still bad. Full 4k dense latent benchmark with contig cache
and `GLM_MLA_DECODE_EINSUM_FP16=1`:

```text
prefill 538.5 tok/s, TTFT 7606 ms, decode 11.79 tok/s
generated 67 tokens, unique 41, max_run 1
```

This is slightly worse than the prior `moe_tensor_split=true` 4k fallback
baseline (**11.98 tok/s**) and far below the rough non-TP 4k target
(historical **24.29 tok/s**).

**Profile:** instrumented 4k decode was **14.49 tok/s**. Default expert-parallel
MoE did not remove the synchronization cost:

- TP worker module time was about **70 ms/decode-token per rank** for layers
  `[0,60)`, worse than the tensor-split profile's ~56 ms/tok.
- Decode-shaped `(1,1,6144)` all-reduces still had **2280 calls over 19 decode
  tokens** = 120 reductions/token, costing about **11.4 ms/tok** on rank0 and
  **20.4 ms/tok** on rank1.
- MoE phase profile showed very large default-EP broadcast overhead
  (~72-74 ms/decode-token on the two Pro ranks), while local expert GEMM was
  only ~10 ms/decode-token.

**Decision:** stop TP placement/allocation ablations. The current segmented
TP+PP implementation is correct but too communication-heavy for decode, with
both tensor-split MoE and default expert-parallel MoE. Continue only if the next
change directly reduces all-reduce/broadcast count or implements a real
reduced-communication MoE parallelism design. Otherwise pivot to the C/prefill
track (32k TTFT blocker). Do not update fast-iterate targets.

## Follow-up 2026-07-01 14:40 +08 — prefill chunk-size probe was negative

Meo asked whether TP prefill might be slow only because `max_chunk=512` was too
small, and whether adding 3090s could avoid OOM while using larger chunks.

Tested one targeted point:

```text
L=8192, max_chunk=1024, b12x extend, TP [0,60) over the two 6000 Pros,
tail split over 5090 + 4090 + 3090s
```

Two topology files were added:

- `GLM/glm5_2_tp2pp_topology_5gpu_tail.yaml`
- `GLM/glm5_2_tp2pp_topology_6gpu_tail.yaml`

`profile_prefill.py` was also given `--tensor_p` so TP segment topologies engage
correctly.

Outcome:

- 5-GPU tail split still failed to load at 8k/chunk1024: the 5090 `[60,70)`
  segment had insufficient VRAM.
- 6-GPU tail split loaded and measured, but was slow:

```text
TTFT 20.541s
prefill 398.8 tok/s
```

This is much worse than the current layer-split 8k fast target:

```text
TTFT 11.86s
prefill 691 tok/s
```

Root cause from the profile: adding 3090s solved capacity but hurt latency.
Prefill is sum-over-segments; the 3090 tail was extremely slow:

```text
cuda:4 3090: 4 layers -> 6.18s tb_forward, 193 ms/call
cuda:5 3090: 3 layers + epilog -> 2.78s tb_forward, 116 ms/call
```

Conclusion: increasing chunk size may still be a valid lever on a better
placement, but **not by spilling prefill-critical tail layers onto 3090s**. This
specific TP+PP+3090-tail path is not a speed path. Do not update targets.
