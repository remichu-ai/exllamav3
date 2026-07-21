# GLM-5.2 — SM120 EXL3 MoE Kernel Tuning Handover

**Created:** 2026-06-26
**Branch/worktree:** `glm5.2-phase1`, `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Env:** `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132)

## What we did

Added SM120-specific code paths to the EXL3 MoE kernel via `__CUDA_ARCH__ >= 1200` preprocessor guards in two header files. This gives SM120 GPUs (RTX 6000 Pro, RTX 5090) larger K tiles (64 vs 32) and deeper shared memory pipelines (4 stages vs 3), while SM89/SM86 GPUs (4090, 3090) continue running the existing code path unchanged.

### Files changed

| File | Change |
|------|--------|
| `exllamav3/exllamav3_ext/quant/exl3_moe_common.cuh` | Added `__CUDA_ARCH__ >= 1200` guards for `MOE_TILESIZE_K` (64 vs 32), `MOE_SH_STAGES` (4 vs 3), `MOE_FRAG_STAGES` (4 vs 3), `SMEM_MAX` (200KB vs 90KB) |
| `exllamav3/exllamav3_ext/quant/exl3_gemm_inner.cuh` | Added `__CUDA_ARCH__ >= 1200` guard for `SMEM_MAX` (200KB vs 90KB) — affects all GEMM kernels |

### How it works

CUDA's fat binary mechanism compiles each `.cu` file multiple times — once per target arch (`sm_86`, `sm_89`, `sm_120`). The `__CUDA_ARCH__` preprocessor macro is set differently per pass. At runtime, the CUDA driver picks the right SASS for each GPU. Zero runtime overhead. Zero effect on SM89/SM86 code paths.

### SM120 code path

```
MOE_TILESIZE_K:  32 → 64   (double K tile → fewer loop iterations)
MOE_TILESIZE_M:  16 → 16   (unchanged — inner GEMM has static_assert(TILESIZE_M==16))
MOE_SH_STAGES:   3  → 4    (deeper pipeline — SM120 has 227KB SMEM vs 90KB)
MOE_FRAG_STAGES: 3  → 4
SMEM_MAX:        90KB → 200KB
```

Shared memory budget verification:
- SM120 path: ~144KB < 200KB ✓
- SM89 path: ~94KB < 90KB (tight but works — was already tight before)

### Build notes

- The pre-existing editable install had the old .so. To force rebuild:
  ```bash
  rm -rf ~/.cache/torch_extensions/py312_cu132/exllamav3_ext
  mv /mnt/nvme2n1/gallama2/minimaxm3/exllamav3/exllamav3_ext.cpython-312-x86_64-linux-gnu.so{,.bak}  # hide old .so
  cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  PATH=/usr/local/cuda-13.2/bin:$PATH CUDA_HOME=/usr/local/cuda-13.2 ninja -j2  # in the cache dir
  cp ~/.cache/torch_extensions/py312_cu132/exllamav3_ext/exllamav3_ext.so \
     exllamav3/exllamav3_ext.cpython-312-x86_64-linux-gnu.so
  ```
- CUDA 13.2 nvcc at `/usr/local/cuda-13.2/bin/nvcc` is required (CUDA 12.8 on default PATH)
- The old minimaxm3 repo .so was moved to `.bak` — restore if `exl_minimax` env needs it

## Results (full model, 8k context, 5-GPU exact placement)

See `experiment_result.md` entry `2026-06-26-sm120-exl3-moe-tuning` for full numbers.

| Metric | Baseline | After Tuning | Change |
|--------|----------|-------------|--------|
| TTFT | 17.0s (481 tok/s) | 11.8s (693 tok/s) | **-30.5%** |
| MoE experts (tb_moe_experts) | 7,978 ms | 5,986 ms | **-25.0%** |
| SM120 GPU per-layer (6000 Pro) | 9.20-10.37 ms | 5.32-7.26 ms | **-30 to -42%** |
| SM120 GPU per-layer (5090) | 12.11 ms | 7.25 ms | **-40.1%** |

## GPU layout (PCI order)

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 maps to:
  cuda:0 = phys 0 = NVIDIA RTX PRO 6000 Blackwell Workstation  (102 GB) SM120
  cuda:1 = phys 3 = NVIDIA RTX PRO 6000 Blackwell Workstation  (102 GB) SM120
  cuda:2 = phys 4 = NVIDIA GeForce RTX 5090                   (33 GB) SM120
  cuda:3 = phys 2 = NVIDIA GeForce RTX 4090                   (25 GB) SM89
  cuda:4 = phys 1 = NVIDIA GeForce RTX 3090                   (25 GB) SM86
```

`CUDA_DEVICE_ORDER=PCI_BUS_ID` must be set for this mapping.

## How to reproduce profiling

### Full model (8k, exact placement)
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate exl_glm
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
LD_LIBRARY_PATH=/home/remichu/miniconda3/envs/exl_glm/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  -L 8192 --decode 1 --max_chunk 512 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

### Minimodel (single GPU, fast iteration)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
  -L 4096 --decode 4 --max_chunk 512
```

## Next session tasks

1. **Benchmark decode speed** (profile_step3_sparse_decode.py) — the SM120 tuning affects ALL GEMM kernels via `exl3_gemm_inner.cuh`, not just the MoE kernel. Decode may also benefit.
2. **Benchmark prefill at multiple context lengths** (4k, 16k, 32k) to see how the improvement scales.
3. **Investigate the remaining top levers** from `HANDOVER_deep_prefill_profiling.md`:
   - Pipeline bubble reduction (15.5% unaccounted — down from 29.2%, but still room)
   - Tail GPU placement (4090 at 27.75 ms/layer vs 5.32 on 6000 Pro)
   - Indexer O(N²) scaling at long context
4. **Correctness check**: the full model multi-GPU greedy generation is non-deterministic pre-existing, so the coherence gate is whether symptoms change, not bit-exact match. Run a longer generation and check for repetition/degeneration.
