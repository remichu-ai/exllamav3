# GLM-5.2 Dense Decode Optimization Handover — Close the llama.cpp Gap

**Date:** 2026-06-28  
**Worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Goal:** bring ExLlamaV3 **dense latent decode** closer to llama.cpp's GLM-5.2 decode speed before doing more sparse/b12x decode work.

## TL;DR

Current 8k decode baseline:

| Runtime | Model | Decode |
|---|---|---:|
| llama.cpp | GGUF UD-IQ2_M, 222 GiB, 2.7 bpw | **~46.7 tok/s** |
| ExLlamaV3 | EXL3 2.25bpw idx6.0, ~199 GiB | **~24-26 tok/s** |

Paged cache is **not** the main issue. A temporary contiguous latent cache improved ExL dense decode only:

```text
23.70 tok/s -> 26.25 tok/s (+10.8%)
```

So the remaining ~1.8x gap is likely mostly:

1. EXL3 trellis/codebook decode overhead vs llama.cpp IQ2_M kernels
2. many small Python/Torch/EXL3 launches per layer/token
3. unfused GLM MLA dense latent path (`lat_proj`, `pv @ wv_b`, `o_proj`)
4. llama.cpp's cleaner ggml CUDA graph/kernel scheduling

**Recommendation:** ignore sparse/b12x decode for now. First profile and optimize **dense**.

---

## Relevant recent commits

```text
82265ca Log llama.cpp GLM baseline
32920c7 Profile GLM dense decode baseline
22d3b0c Measure GLM contiguous latent cache
```

New/modified files from those commits:

- `GLM/profile_dense_decode.py` — dense latent decode profiler
- `exllamav3/modules/mla.py` — added temporary `GLM_LATENT_CONTIG_CACHE=1` profiling gate and `lat_cache` region
- `GLM/experiment_result.md` — contains detailed results and exact commands

---

## Baseline commands

### llama.cpp baseline

Build was done in `/tmp` because the repo filesystem rejected shared-library symlinks:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/llama.cpp
cmake -B /tmp/llama-cpp-glm-build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama-cpp-glm-build --config Release -j $(nproc) --target llama-bench llama-cli
```

Benchmark:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/llama.cpp
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
/tmp/llama-cpp-glm-build/bin/llama-bench \
  -m /home/remichu/gallama/models/GLM-5.2-GGUF/UD-IQ2_M/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf \
  -ngl 999 -fa on -p 8192 -n 128 -b 512 -ub 512 -r 1 -o md
```

Result:

```text
pp8192: 1157.91 tok/s
tg128:    47.41 tok/s
```

nsys run:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
/usr/local/cuda-12.8/bin/nsys profile \
  --trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=true --force-overwrite=true \
  -o /tmp/llamacpp_glm_8k_tg \
  /tmp/llama-cpp-glm-build/bin/llama-bench \
    -m /home/remichu/gallama/models/GLM-5.2-GGUF/UD-IQ2_M/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf \
    -ngl 999 -fa on -p 8192 -n 32 -b 512 -ub 512 -r 1 -o md
```

llama.cpp nsys TG-window kernel mix (final ~0.75s window):

| Kernel family | Share |
|---|---:|
| `mul_mat_q` quant matmul | ~58.9% |
| `flash_attn` MLA attention | ~33.1% |
| everything else | ~8% |

### ExL dense latent baseline

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_LATENT_CONTIG_CACHE=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_dense_decode.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  -L 8192 --warm 4 --prof 8 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

Result:

```text
normal paged cache: 23.70 tok/s
```

Temporary contiguous-cache test:

```bash
# same as above, but:
GLM_LATENT_CONTIG_CACHE=1
```

Result:

```text
private contiguous cache: 26.25 tok/s
```

Conclusion: paged cache costs ~10-11%, not the 2x gap.

---

## Current ExL dense region breakdown at 8k

Normal paged cache profile:

| Region | ms/token | us/layer | Share |
|---|---:|---:|---:|
| `lat_proj` | 8.83 | 113.2 | 37.3% |
| `lat_cache` | 4.34 | 55.7 | 18.4% |
| `pf_attn` | 4.44 | 56.9 | 18.8% |
| `pf_vdec` (`pv @ wv_b`) | 3.13 | 40.2 | 13.3% |
| `pf_oproj` | 2.28 | 29.3 | 9.7% |
| `pf_idx` | 0.62 | 8.0 | 2.6% |
| **MLA total** | **23.65** | **303.3** | 100% |

Contiguous-cache profile:

| Region | ms/token | us/layer | Share |
|---|---:|---:|---:|
| `lat_proj` | 8.34 | 106.9 | 42.3% |
| `lat_cache` | 1.81 | 23.2 | 9.2% |
| `pf_attn` | 4.40 | 56.4 | 22.3% |
| `pf_vdec` | 2.64 | 33.8 | 13.4% |
| `pf_oproj` | 2.11 | 27.0 | 10.7% |
| `pf_idx` | 0.42 | 5.4 | 2.1% |
| **MLA total** | **19.71** | **252.7** | 100% |

Even after removing most paged-cache cost, `lat_proj`, dense latent attention, V-decompress, and o_proj remain large.

---

## Important code locations

| File | Function | Notes |
|---|---|---|
| `exllamav3/modules/mla.py` | `forward_cache_latent` | Dense latent cached path; current target |
| `exllamav3/modules/mla.py` | `_project_latent` | `lat_proj` region; needs finer subregions |
| `exllamav3/modules/mla.py` | `_latent_attention_out` | V-decompress helper / output shaping |
| `exllamav3/modules/mla.py` | `_latent_read_paged`, `_latent_write_paged` | Paged cache path |
| `exllamav3/modules/mla.py` | `_latent_write_read_contig` | Temporary profiling-only contiguous cache gate |
| `exllamav3/modules/block_sparse_mlp.py` | MoE forward | Need better decode subregion profiling |
| `GLM/profile_dense_decode.py` | profiler harness | Use this for dense-only profiling |
| llama.cpp | `src/llama-graph.cpp` | MLA graph, `v_mla`, `flash_attn_ext_f16<576,512>` appears in nsys |
| llama.cpp | `ggml/src/ggml-cuda/*` | `mul_mat_q`, `flash_attn_ext_f16` kernels |

---

## Recommended next steps

### Step 1 — Add finer ExL dense profiling before optimizing

Do this first. Split `lat_proj` into subregions inside `_project_latent`:

```text
lat.q_a          q_a_proj
lat.q_a_norm     q_a_layernorm
lat.q_b          q_b_proj
lat.q_abs        q_nope @ wk_b runtime absorption
lat.kv_a         kv_a_proj_with_mqa
lat.kv_norm      kv_a_layernorm
lat.rope         _latent_rope / rope application
```

Also split decode MoE (`tb_mlp`) better. Current decode harness records `tb_mlp`, but `tb_moe_experts` did not record in decode, so add/widen regions around the actual decode fast path:

```text
moe.route
moe.expert_gate_up
moe.act
moe.expert_down
moe.shared
moe.combine
```

Then rerun:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 GLM_LATENT_CONTIG_CACHE=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_dense_decode.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  -L 8192 --warm 4 --prof 8 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

Success criterion: clear ms/token attribution for q_a/q_b/q_abs/kv_a/rope/MoE expert pieces.

**2026-06-28 progress:** Step 1 instrumentation is now implemented and logged in `GLM/experiment_result.md` (`Dense llama.cpp-gap Step 1`). Dense profile now reports:

- `lat_proj` nested regions: `lat.q_a`, `lat.q_a_norm`, `lat.q_b`, `lat.q_abs`, `lat.kv_a`, `lat.kv_norm`, `lat.rope`.
- MoE nested regions: `moe.route`, `moe.expert_fused_bsz1`, `moe.combine`, `moe.shared`; Python fallback/batch paths also have `moe.expert_gate_up`, `moe.act`, `moe.expert_down`, `moe.expert_fused_batch` where reachable.
- Actual dense decode uses `BC_BlockSparseMLP.run_bsz1`, so gate/up/act/down are fused inside the C++/CUDA extension and are **not separable** without native-side instrumentation or disabling BC (not speed-representative).

At 8k, the new nested run showed `lat.rope` (~3.2 ms/tok) and `lat.q_abs` (~2.7 ms/tok) as the largest `lat_proj` subregions; MoE expert work was mostly `moe.expert_fused_bsz1` (~4.5 ms/tok). The nested cuda.Event instrumentation slows decode (~20.9 tok/s), so use it for attribution only, not as the speed baseline.

### Step 2 — Decide if the gap is mostly quant-kernel cost

If q_a/q_b/o_proj/MoE expert EXL3 matvecs dominate, the main gap is likely EXL3 trellis/codebook vs GGUF IQ2_M. Then dense parity probably needs one of:

1. a simpler GLM decode quant format/kernel, even if slightly larger than 2.25bpw
2. an EXL3 decode kernel optimization for single-token MoE/matvec
3. a mixed strategy: keep EXL3 for fit, but use special faster quant for critical attention/MoE tensors

Remember: llama.cpp's GGUF is larger (2.7 bpw / 222 GiB) but much faster. For this single-token MoE workload, simpler dequant can beat lower bpw.

### Step 3 — Dense MLA kernel/fusion targets

If attention/V-decompress/output dominates enough, target these:

#### 3A. Dense MLA decode kernel for `[H=64, qdim=576, vdim=512]`

Current ExL dense attention uses Torch ops:

```text
scores = Q @ latent.T
softmax
out_pv = attn @ V
```

llama.cpp nsys shows `flash_attn_ext_f16<576,512>` for GLM MLA. A custom ExL CUDA kernel or adapted implementation could reduce `pf_attn` and some cache/copy overhead.

Potential gain: maybe 2-4 ms/token.

#### 3B. Fuse / remove `pv @ wv_b` + `o_proj`

Current costs:

```text
pf_vdec  ~2.6-3.1 ms/token
pf_oproj ~2.1-2.3 ms/token
combined ~4.7-5.4 ms/token
```

Possible approaches:

1. **Direct absorbed-output tensor quantized as its own tensor**
   - Compute product from high-precision source once: `W_out_abs = o_proj @ wv_b`
   - Quantize the product directly, not product of dequantized EXL3 weights
   - Avoids the previous EXL3 absorbed compounding failure because the product itself is quantized as a tensor
   - Costs extra storage/memory; but maybe only for attention output path

2. **Custom fused kernel**
   - consume `out_pv [H,512]` and `wv_b`, then feed o-proj without materializing `[H*256]`
   - harder because o-proj is EXL3 quantized

Potential gain: maybe 2-4 ms/token.

### Step 4 — Keep contiguous cache as a side option only

`GLM_LATENT_CONTIG_CACHE=1` is useful evidence and maybe useful for future single-user serving, but it is not the main parity path.

Do **not** make it a default serving change yet. It duplicates cache memory and is single-sequence only.

---

## Guardrails

- Do not benchmark sparse/b12x decode while working on dense parity. It adds indexer/FP8 mirror costs and confuses the target.
- Use the pinned placement YAML for reference comparisons:

```text
GLM/glm5_2_placement_5gpu.yaml
CUDA_VISIBLE_DEVICES=0,3,4,2,1
reserve 16,16,5,2,2
```

- Always record both prefill and decode if reporting a new benchmark in `GLM/experiment_result.md`.
- For fast iteration on dense decode, use 8k only.
- If a change improves dense decode materially, also run a short coherence/non-degeneracy generation check before calling it successful.

---

## Current hypothesis

To get from ~24-26 tok/s to llama.cpp's ~47 tok/s, ExL likely needs both:

```text
A. faster/simpler decode quant path or significant EXL3 matvec optimization
B. denser fusion/graphing of the GLM MLA decode path
```

Paged cache can provide ~10%, but the rest is kernel/quant/fusion.
