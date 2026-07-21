# GLM-5.2 — Deep Prefill Profiling Handover

**Created:** 2026-06-26
**Branch/worktree:** `glm5.2-phase1`, `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Env:** `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132)

## What this handover covers

Extended the prefill profiler from MLA-only to full-model deep profiling:
- **MoE sub-breakdown**: router vs. experts vs. shared experts (inside `tb_mlp`)
- **Per-device pipeline breakdown**: per-GPU aggregate time from `tb_forward` region
- **Per-layer totals**: `tb_forward` wraps entire `TransformerBlock.forward`

## Files changed (ALL committed)

| File | Change |
|------|--------|
| `exllamav3/modules/_region_profiler.py` | **NEW** — shared profiling utility with `_region()`, `_region_start()`, `_region_end()`. `_region_end` accepts optional `extra` dict for metadata (e.g. `{"dev": device_idx}`) |
| `exllamav3/modules/mla.py` | Refactored to import from `_region_profiler` instead of local `_region`. Removed local `_REGION_RECORDING` to avoid stale-reference bug |
| `exllamav3/modules/transformer.py` | Added `_tb_region` calls: `tb_forward` (per-layer total, with device extra), `tb_mlp_norm`, `tb_mlp` |
| `exllamav3/modules/block_sparse_mlp.py` | Added `_bsm_region` calls: `tb_moe_route` (routing), `tb_moe_experts` (expert forward, start/stop), `tb_moe_shared` (shared experts) |
| `GLM/profile_prefill.py` | Rewrote with: MoE/MoE-sub/per-layer regions, per-device aggregation, multi-length sweep support (`-L 4096,8192,...`), combined+unaccounted breakdown |
| `GLM/profile_step3_sparse_decode.py` | Updated to use `_region_profiler` directly instead of stale mla attrs |

### Important: stale-reference import pattern

`_REGION_RECORDING` toggling must go through the MODULE object, not a `from`-import:
```python
# WRONG — creates stale local reference:
from exllamav3.modules._region_profiler import _REGION_RECORDING
_REGION_RECORDING = True  # only changes local binding

# CORRECT:
from exllamav3.modules import _region_profiler as _rp
_rp._REGION_RECORDING = True  # mutates the module attribute
```
Both `profile_prefill.py` and `profile_step3_sparse_decode.py` use the correct pattern.

## GPU layout (PCI order)

```
CUDA_VISIBLE_DEVICES=0,3,4,2,1 maps to:
  cuda:0 = phys 0 = NVIDIA RTX PRO 6000 Blackwell Workstation  (96 GB) SM120
  cuda:1 = phys 3 = NVIDIA RTX PRO 6000 Blackwell Workstation  (96 GB) SM120
  cuda:2 = phys 4 = NVIDIA GeForce RTX 5090                   (32 GB) SM120
  cuda:3 = phys 2 = NVIDIA GeForce RTX 4090                   (24 GB) SM89
  cuda:4 = phys 1 = NVIDIA GeForce RTX 3090                   (24 GB) SM86
```

## Exact placement (glm5_2_placement_5gpu.yaml)

```
cuda:0 → layers [0, 27)   (27 layers, first block)
cuda:1 → layers [27, 60)  (33 layers, middle block)
cuda:2 → layers [60, 70)  (10 layers, last SM120 block)
cuda:3 → layers [70, 78)  (8 layers + epilog) — 4090 tail
cuda:4 → idle              (2 layers appear in profiling — embedding/head?)
```

## Models

- **Minimodel** (fast iteration): `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`
- **Full quant** (validation): `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`

## Key findings from deep profiling

### Full model at 8k (5-GPU exact placement)

**TTFT**: 17.0s (481.5 tok/s), 16 chunks × 512 tokens

#### Per-device pipeline analysis (tb_forward region)

| GPU | ms total | calls | ms/call | pct |
|-----|----------|-------|---------|-----|
| cuda:0 RTX 6000 Pro | 4,491 | 433 | 10.37 | 26.6% |
| cuda:1 RTX 6000 Pro | 4,708 | 512 | **9.20** | 27.9% |
| cuda:2 RTX 5090 | 1,744 | 144 | 12.11 | 10.3% |
| **cuda:3 RTX 4090** | **4,256** | **128** | **33.25** | **25.2%** |
| **cuda:4 RTX 3090** | **1,660** | **32** | **51.89** | **9.8%** |

Pipeline bottleneck: **cuda:3 (4090) at 33.25 ms/layer vs 9.20 ms on 6000 Pro = 3.6x slower**.

Per-chunk serial pipeline time (all GPUs summed):
- cuda:0: 27 layers × 10.37 ms = 280 ms
- cuda:1: 32 layers × 9.20 ms = 295 ms
- cuda:2: 9 layers × 12.11 ms = 109 ms
- cuda:3: 8 layers × 33.25 ms = 266 ms ← straggler
- cuda:4: 2 layers × 51.89 ms = 104 ms

#### MoE sub-breakdown (inside tb_mlp, 8,284 ms total)

| Region | ms | % of tb_mlp | us/layer/chunk |
|--------|-----|------------|----------------|
| **tb_moe_experts** | 7,978 | **97.5%** | **6,392** |
| tb_moe_shared | 155 | 1.9% | 126 |
| tb_moe_route | 43 | 0.5% | 35 |

Expert forward is **183x** more expensive than routing. Routing is essentially free.

#### Combined TTFT ownership

| Category | ms | % of TTFT |
|----------|-----|-----------|
| **MLP/MoE** | **8,306** | **48.8%** |
| MLA (all) | 3,734 | 21.9% |
| Unaccounted | 4,974 | 29.2% |

### Minimodel at 4k/16k/32k (single GPU, scaling check)

| Region | 4k us/layer | 16k us/layer | 32k us/layer | Pattern |
|--------|------------|-------------|-------------|---------|
| pf_idx (indexer) | 3,986 | 3,201 | 4,697 | O(N²) grows |
| b12x_kernel (attn) | 1,957 | 1,629 | 1,593 | flat O(N·k) |
| lat_proj | 2,456 | 1,068 | 836 | shrinks (amortized) |
| tb_mlp (MoE) | 917 | 929 | 944 | **flat O(chunk)** |
| tb_forward | 14,598 | — | — | per-layer total |

MLP/MoE is flat with context (O(chunk_size)), as expected. Only the indexer grows O(N²).

## Open levers ranked by TTFT impact

### 1. MoE Expert Optimization (48.8% of TTFT, 6,392 us/layer) — BIGGEST WIN

The expert forward (`tb_moe_experts`) is 97.5% of MoE time. Per-layer cost is 6,392 us.
75 of 78 layers are MoE. This is by far the largest single target.

**Possible paths:**
- **b12x SM120 MoE kernels**: `b12x/moe/` has NVFP4/W4A16/W4A8 TP MoE kernels (compact + dynamic; SwiGLU-OAI). Currently the expert forward uses `ext.exl3_moe` (fused path) + per-expert torch loop. b12x could dramatically speed this up on SM120 GPUs (cuda:0,1,2).
- **Expert fusion**: fuse gate+up into single kernel per expert
- **FP8/W4A8 expert weights**: reduce memory bandwidth (the bottleneck for MoE)
- **Better expert grouping**: larger batches per expert = better GEMM utilization

### 2. Tail GPU Placement (25.2% + 9.8% of pipeline time)

cuda:3 (4090) at 33.25 ms/layer and cuda:4 (3090) at 51.89 ms/layer are major stragglers.
Moving layers 70-78 + embedding/head to 6000 Pros could save ~17% per-chunk.

**Challenge**: the 6000 Pros are nearly full with 27+33=60 layers. May need to offload
less-critical parts (e.g., shared experts, infrequent experts) to 4090/3090.

### 3. Indexer O(N²) Fix (growing with context)

At 8k, `pf_idx` is 743 ms (4.4% of TTFT). At 32k it grows to dominate.
The indexer scores every query against every key in the cache — inherently O(N²).

**Paths:**
- Algorithmic approximation (block-sparse / sliding window / approximate top-k)
- Integrate b12x fused indexer (`b12x/attention/indexer/` — persistent CTAs + tiled radix topk)
- Triton fused kernel for the ~1.5x constant-factor win

### 4. Pipeline Wait Reduction (29.2% unaccounted)

The "unaccounted" includes pipeline bubbles, embedding, lm_head, Python overhead.
At 8k full model: 4,974 ms unaccounted (29.2% of TTFT). On minimodel (single GPU):
only 7-15% unaccounted — suggesting the bulk is multi-GPU pipeline overhead.

**Paths:**
- Profile at the engine level (model_segmented.py forward loop) to measure per-GPU idle time
- Asynchronous pipeline: overlap GPU computation on one device with I/O on another
- Reduce max_chunk to increase parallelism opportunities

### 5. (Decode) Custom topk kernel

Decode-only. Current `idx.topk` is ~27 us/layer, still eager (not graphed).
A custom bitonic/radix topk kernel would fold it into the existing score graph.
Modest win; decode has already been heavily optimized (+54%).

### 6. (Decode) Long-context measurement

Sparse decode is flat O(N·k) so it wins at hundreds-of-k context.
16k+ full bench currently OOMs — genuine VRAM-headroom, not a bug.
See `GLM/HANDOVER_16k_oom_investigation.md` for diagnosis and next steps.

## How to reproduce profiling runs

### Quick minimodel check (single GPU)

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
exl_glm/python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
  -L 4096 --decode 4 --max_chunk 512
```

### Multi-length sweep (minimodel)

```bash
exl_glm/python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
  -L 4096,16384,32768 --decode 4 --max_chunk 512
```

### Full model (5-GPU, exact placement)

```bash
CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
exl_glm/python GLM/profile_prefill.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  -L 8192 --decode 1 --max_chunk 512 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

## Profiling region reference

### Region names

**MLA regions** (from mla.py):
- `lat_proj` — q/kv projection + rope
- `pf_idx` — DSA indexer scoring (O(N²))
- `pf_attn` — dense matmul attention loop (O(N²), only when no b12x extend)
- `b12x_kernel` — fused b12x sparse prefill kernel (GLM_MLA_B12X_EXTEND=1)
- `pf_vdec` — V-decompress einsum
- `pf_oproj` — o_proj forward

**Non-MLA regions** (from transformer.py):
- `tb_mlp_norm` — post_attention_layernorm (RMSNorm)
- `tb_mlp` — MLP/MoE forward (GatedMLP or BlockSparseMLP)

**MoE sub-regions** (from block_sparse_mlp.py):
- `tb_moe_route` — routing (gate + topk, inside `routing_fn`)
- `tb_moe_experts` — expert forward (fused + loop, 97.5% of MoE time)
- `tb_moe_shared` — shared experts forward + shared gate

**Per-layer total** (from transformer.py):
- `tb_forward` — entire TransformerBlock.forward (attn + MLP + residual).
  Includes extra metadata `{"dev": device_index}` for per-GPU aggregation.

### How the region mechanism works

1. `GLM_PROFILE_REGIONS=1` enables cuda.Event timing (default off)
2. `_REGION_RECORDING` gates which calls are captured (toggled by profiler)
3. Events are stored in `_REGION_EVENTS` dict: `{name: [(s, e), ...]}` or `{name: [(s, e, extra), ...]}`
4. Profiler sums `s.elapsed_time(e)` for each region and prints breakdown

### Adding new regions

- Use `_region(name)` context manager for simple blocks
- Use `_region_start(name)` / `_region_end(name, s, extra)` for blocks that span
  multiple control flow paths or where reindenting would be too invasive
- Import from `exllamav3.modules._region_profiler`

## Known limitations / gotchas

1. **Minimodel MoE layer skipped**: The minimodel has 4 layers (0,1,2 dense + 3 MoE).
   Layer 3 is the last layer, and its MLP is skipped during prefill due to the
   `params["prefill"]` early return in TransformerBlock.forward. So MoE sub-regions
   only fire on the full model. Use the full model for MoE profiling.

2. **b12x CuTeDSL JIT**: First run in a fresh process JIT-compiles b12x kernels
   (CuTeDSL → PTX → SASS). This can take 1-2 minutes. Subsequent runs within the
   same process are fast. The exllamav3_ext CUDA extension also recompiles if any
   source files under `exllamav3_ext/` change.

3. **Stale reference bug**: Never use `from _region_profiler import _REGION_RECORDING`
   then reassign it. Always go through the module: `import ... as _rp; _rp._REGION_RECORDING = True`.

4. **Per-layer vs combined mismatch**: `tb_forward` total > combined (MLA + MLP) total
   because tb_forward includes attn_norm, residual addition, layer_scalar, etc.
   that aren't covered by sub-regions.

5. **Multi-GPU non-determinism**: Full model (multi-GPU) greedy generation is
   non-deterministic run-to-run (pre-existing, inherent to multi-GPU config).
   Use the minimodel for bit-exact correctness checks. Use the full model for
   profiling and coherence gate.

## Next session: pick a lever

The top three levers, in order:

1. **MoE expert optimization** (48.8% of TTFT) — b12x SM120 MoE kernels, expert fusion
2. **Tail GPU placement** (25.2% of pipeline) — move layers off 4090, add 6000 Pro VRAM headroom
3. **Indexer O(N²) fix** — for long-context (32k+) scaling

Each is a self-contained workstream. The MoE expert path is the highest impact at
current context lengths. The indexer becomes dominant at 32k+.
