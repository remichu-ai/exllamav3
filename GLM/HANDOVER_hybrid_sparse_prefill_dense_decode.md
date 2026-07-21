# GLM-5.2 Hybrid Mode: Sparse Prefill + Dense Decode

**Created:** 2026-06-28  
**Goal:** implement and benchmark a practical serving mode that uses the current fastest ExL prefill path, but avoids the slower sparse/b12x decode path.

## Hypothesis

Use:

```text
prefill: b12x fused sparse prefill / DSA top-k extend
decode:  dense BF16 latent decode over the normal ExL latent KV cache
```

Expected at 8k/16k/32k:

- prefill should be close to current b12x sparse-extend best
- decode should be close to current dense BF16 best
- total mode should be more useful than sparse decode, especially at 8k/16k where sparse decode is slower than dense

This is **not what llama.cpp is currently doing** in the local tree. The local llama.cpp GLM-DSA graph appears to reuse `llama_model_deepseek2::graph`, so its measured baseline is effectively **dense prefill + dense decode**. This hybrid is an ExL-specific performance experiment.

## Important correctness caveat

Hybrid is not strict HF/reference GLM behavior. Native GLM-DSA is sparse in both prefill and decode. Hybrid means prompt hidden states are produced by sparse prefill, then generated tokens use dense decode. Treat this as an experimental serving mode and validate generation quality/non-degeneracy before accepting speed results.

## Implementation sketch

Current problem: existing runtime ties b12x/sparse decode and b12x sparse prefill together through `_b12x_latent_wanted`, `_b12x_extend_wanted`, and `GLM_DSA_SPARSE`.

Add a new explicit mode, e.g.:

```bash
GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE=1
```

Behavior in `exllamav3/modules/mla.py::forward_cache_latent`:

```text
if seqlen > 1 and hybrid:
    allow GLM_DSA_SPARSE + GLM_MLA_B12X_EXTEND path
    pack/update b12x FP8 cache as needed for extend
    run forward_cache_latent_b12x_extend(...)

if seqlen == 1 and hybrid:
    force dense BF16 latent decode
    do not run _glm_dsa_topk
    do not mask DSA scores
    do not call forward_cache_latent_b12x
```

Be careful: b12x sparse prefill still needs the normal latent cache to be written, because dense decode will read the engine FP16 latent cache afterwards.

## Benchmark target

Compare ExL hybrid vs llama.cpp at:

```text
L = 8192, 16384, 32768
max_chunk / batch = 512
same visible GPUs: CUDA_VISIBLE_DEVICES=0,3,4,2,1
```

Record both:

- prefill tok/s and TTFT
- decode tok/s
- correctness / generation symptoms

## ExL command template

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE=1 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 8192,16384,32768 --n_warm 4 --n_meas 16 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

The existing bench may need a `--hybrid_only` mode or updated `set_config()` so it does not silently switch decode back to sparse.

## llama.cpp command template

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/llama.cpp
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
/tmp/llama-cpp-glm-build/bin/llama-bench \
  -m /home/remichu/gallama/models/GLM-5.2-GGUF/UD-IQ2_M/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf \
  -ngl 999 -fa on -p 8192 -n 128 -b 512 -ub 512 -r 1 -o md
```

Repeat with `-p 16384` and `-p 32768`.

## Acceptance criteria

1. Hybrid generation is coherent/non-degenerate at 8k/16k/32k.
2. ExL hybrid prefill beats ExL dense prefill and is near current b12x-extend numbers.
3. ExL hybrid decode is near dense BF16 decode, not sparse b12x decode.
4. Results table includes both ExL and llama.cpp prefill/decode at all three lengths.
5. Log every run in `GLM/experiment_result.md` with commands, env, placement, TTFT, prefill tok/s, decode tok/s, and correctness notes.
