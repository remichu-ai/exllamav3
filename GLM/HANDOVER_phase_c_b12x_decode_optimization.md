# Phase C — Optimize b12x SM120 MLA Decode for Latent Path

**Created:** 2026-06-26
**Branch/worktree:** `glm5.2-phase1`, `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Env:** `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132)

## TL;DR — The gap

`forward_cache_latent_b12x` (the b12x SM120 FP8 MLA decode kernel for the latent
path) is already IMPLEMENTED and WIRED. It works correctly (non-degenerate greedy
generation validated). BUT it is **2.6× slower than BF16 latent SDPA** on the full
model:

| Config | BF16 dense SDPA | b12x FP8 decode | Ratio |
|--------|----------------|-----------------|-------|
| 3-GPU SM120 only (8k) | 27.2 tok/s | 10.6 tok/s | 0.39× |
| 5-GPU mixed (8k) | **24.1 tok/s** | **16.1 tok/s** | 0.67× |

The sparse path is FLAT with context (O(2048) per token, proven correct), but the
per-token fixed overhead makes it lose to dense at every real context length up
to 32k. The crossover where sparse beats dense is estimated beyond 100k context.

**Goal:** reduce the per-token b12x decode fixed overhead until it beats BF16
dense SDPA at realistic context lengths (8k–32k). Target: **≥24 tok/s sparse
decode at 8k** (match dense).

## Current architecture

### What happens per decode token (b12x path)

```
1. lat_proj:        q_a→q_a_norm→q_b, kv_a→split→kv_a_norm→kv_b, wk_b(50% kv_b) → fused quant GEMM
2. lat_pack:        _b12x_pack_new() — mirror new latent into uint8 FP8 cache (656 B/token)
3. idx_topk:        _glm_dsa_topk() — indexer forward every token:
   3a.  idx.wq_b:   indexer_wq_b (fused quant Linear)
   3b.  idx.wk:     indexer_wk (fused quant Linear) over just the new token
   3c.  idx.norm:   indexer_k_norm
   3d.  idx.rope:   RoPE on new q/k
   3e.  idx.cat:    append to _glm_idx_kcache [T, hd]
   3f.  idx.score:  glm_idx_score kernel → [T] scores (O(T) per token)
   3g.  idx.wp:     indexer_weights_proj (fused quant Linear)
   3h.  idx.topk:   topk selection → [1, k_sel] int32 indices
4. b12x_kernel:     run_unified_decode(q=[1,H,576], FP8 paged cache, selected indices) → pv [1,H,512]
5. v_decompress:    pv @ wv_b.float() → [H,256] → reshape → [1,1,H*256]
6. o_proj:          o_proj.forward (fused quant Linear) → [1,1,hidden]
```

Steps 3-4-5-6 run every decode token, across all 78 layers, on every GPU in the
pipeline. The fixed costs that kill throughput:

- **idx_topk (Step 3):** indexer forward every token — runs wk/wq_b/k_norm/weights_proj
  + scoring + topk. This runs on EVERY layer (shared layers reuse the full layer's
  params["_glm_dsa_topk"] but still do the projections).
- **b12x kernel launch (Step 4):** cute-DSL Python dispatch per layer per token.
  `GLM_B12X_DECODE_GRAPH=1` CUDA-graphs this already (verified ~376us/layer savings).
- **V-decompress + o_proj (Steps 5-6):** two separate Python-launched ops (einsum
  `pv@wv_b` then `o_proj.forward`). These are small GEMMs that could be fused.

### Code pointers

| File | Function/Class | Purpose |
|------|---------------|---------|
| `exllamav3/modules/mla.py:811` | `forward_cache_latent_b12x` | Main b12x decode path (single token) |
| `exllamav3/modules/mla.py:1776` | `forward_cache_latent` | Dispatch: calls b12x path when `_b12x_latent_wanted` and `seqlen==1` |
| `exllamav3/modules/mla.py:652` | `_b12x_sparse_decode` | Gate: True when DSA sparse + indexer present |
| `exllamav3/modules/mla.py:662` | `_ensure_b12x_decode_plan` | Lazy init: b12x plan, scratch, uint8 cache, indices buffer |
| `exllamav3/modules/mla.py:1218` | `_glm_dsa_topk` | Indexer topk selection (full layers compute, shared reuse) |
| `exllamav3/modules/mla.py:1485` | `_glm_indexer_score_kernel` | Fused glm_idx_score kernel for decode |
| `exllamav3/modules/mla.py:1166` | `_project_latent` | Latent projections (q_a→q_b, kv_a→kv_b, wk_b split) |
| `exllamav3/modules/mla.py:1197` | `_latent_attention_out` | BF16 SDPA path's V-decompress (for reference) |
| `b12x/attention/mla/kernel.py` | `run_unified_decode` | The b12x FP8 MLA decode kernel (external, SM120-only) |
| `GLM/test_latent_b12x_gate.py` | — | Correctness gate: b12x decode vs BF16 SDPA greedy match |
| `GLM/bench_step3_decode_vs_ctx.py` | — | Decode tok/s benchmark (dense + sparse) |
| `GLM/profile_step3_sparse_decode.py` | — | Per-token decode profiler with region timing |

### Env flags controlling the b12x decode path

```
GLM_MLA_MODE=latent          # Required: use latent cache path
GLM_MLA_B12X_LATENT=1        # Engage b12x decode (sets _b12x_latent_wanted per layer)
GLM_DSA_SPARSE=1             # Engage DSA indexer → _b12x_sparse_decode() True → top-2048 keys
GLM_MLA_ABSORBED=0           # Must be 0 for latent (absorbed precompute is broken on quant)
GLM_B12X_DECODE_GRAPH=1      # CUDA-graph the b12x kernel launch (verified working, ~376us saved/layer)
GLM_IDX_DECODE_GRAPH=1       # CUDA-graph the indexer fixed-shape prefix (cossin + projections)
GLM_IDX_SCORE_KERNEL=1       # Use fused glm_idx_score CUDA kernel (bit-exact, graph-safe)
GLM_IDX_SCORE_GRAPH=1        # CUDA-graph the score kernel launch
```

## Optimization targets (ranked by likely impact)

### 1. Profile: find where the per-token time goes (START HERE)

Before optimizing, profile a single decode token to see the cost breakdown.
The quick way is `profile_step3_sparse_decode.py` which has region timing.
Or run with `GLM/profile_step3_sparse_decode.py -n 16` and look at the per-region
breakdown.

Command (minimodel, faster iteration):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
python GLM/profile_step3_sparse_decode.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
  -n 16 -cs 8192
```

Expected: identify whether idx_topk, b12x_kernel, v_decompress, or o_proj dominates.

### 2. Fuse V-decompress + o_proj (medium effort, medium impact)

The current code in `forward_cache_latent_b12x` (lines ~880-895):

```python
# Step 5: V-decompress (separate launch)
pv_h = pv[0].float().unsqueeze(1)                              # [H,1,512]
out_h = torch.einsum("hsd,hed->hse", pv_h, self.wv_b.float())  # [H,1,256]
out = out_h.permute(1, 0, 2).contiguous().reshape(
    1, self.num_heads * self.v_head_dim)                        # [1, H*256]
out = out.unsqueeze(0).half()                                   # [1,1,H*256]
# Step 6: o_proj (separate launch)
return self.o_proj.forward(out, params)                         # [1,1,hidden]
```

These are two separate Python launches with CPU→GPU sync points between them.
Consider:

- **Option A:** Fuse `wv_b` into `o_proj` weight. Precompute `o_proj_eff = o_proj_weight @ wv_b_reshaped` — this is a precomputed product, BUT wv_b is a quantized EXL3 weight (2.25bpw). If we multiply it into the ALSO quantized o_proj weight, the error compounds. This is exactly the absorbed-path bug (7.4× divergence). **Do NOT do this.**

- **Option B:** Fuse the operations into a single CUDA kernel or use `torch.compile` / Triton fused matmul. The einsum `pv @ wv_b` is [H,512] × [H,512,256] → [H,256], then reshape to [H*256] and apply o_proj [H*256, hidden]. A fused Triton kernel doing both matmuls without intermediate global writes could help.

- **Option C:** Use a single combined Python launch via `torch.matmul` chain:
```python
out = torch.matmul(pv[0].float(), self.wv_b.float())           # [H,256]
out = out.reshape(1, self.num_heads * self.v_head_dim).half()  # [1, H*256]
return self.o_proj.forward(out, params)
```
This removes the squeeze/unsqueeze/permute gymnastics but doesn't help much.

The real win would be a fused kernel. Check if exllamav3_ext has any fused Linear
that can accept an intermediate tensor. Or use `torch.compile` on the chain.

### 3. Reduce indexer forward cost per token (medium effort, low-medium impact)

The indexer runs EVERY token on EVERY layer. Shared layers reuse the previous
full layer's topk selection but still do:
- wk project (just the new token's hidden state)
- k_norm
- Append to K-cache
- (wq_b + weights_proj + score + topk — skipped on shared layers)

Potential optimizations:
- **Skip indexer on shared layers entirely** during decode (they just need the
  previous full layer's topk, which is already in params). The K-cache append
  is needed for future tokens, but the projection is lightweight.
- **Reduce indexer score frequency:** the selection changes slowly. Could the
  topk be reused for multiple tokens? For greedy decode, the last token barely
  changes the hidden state → indexer selection is nearly identical. Re-scoring
  every N tokens instead of every token could save 1/N of the indexer cost.
  This is a QUALITY-CHANGING change — must gate with coherence check.

### 4. CUDA-graph the full decode loop (high effort, high impact)

Currently only the b12x kernel launch and the indexer score are graphed. The
V-decompress and o_proj are NOT. If the entire decode path could be captured
into a single CUDA graph per layer, the CPU→GPU launch overhead for Steps 5-6
would vanish.

The challenge: wv_b is a quantized weight. The o_proj is a fused quant Linear.
If both use EXL3 dequant (variable-time based on weight layout), they may not
be graph-safe. Check if `o_proj.forward` supports CUDA graph capture in the
current build.

### 5. Fuse _project_latent + b12x_pack + b12x_kernel (very high effort)

The ultimate optimization: fuse the entire decode pipeline into one kernel per
layer: `q_a→q_b + kv_a→kv_b + wk_b absorption + RoPE + FP8 pack + b12x QK/PV
+ wv_b decompress + o_proj`. This would need a new custom CUDA kernel. Only
worth doing if profiling shows these individual steps are the majority of time
and cannot be fused with existing tools.

High risk. Defer until Steps 1-4 are exhausted.

## Verification

### Correctness gate
```bash
# Full model — compare b12x decode vs BF16 SDPA greedy generation
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
python GLM/test_latent_b12x_gate.py
```

### Speed benchmark (fast iterate — 8k decode)
```bash
# Just the sparse decode at 8k (compare against 16.05 tok/s best)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 8192 --n_warm 4 --n_meas 16 --max_chunk 512 --sparse_only \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```

### Per-token decode profile (seeing where time goes)
```bash
# Minimodel — fastest iteration, shows per-region cost
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
python GLM/profile_step3_sparse_decode.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6 \
  -n 32 -cs 16384 --placement_yaml GLM/glm5_2_placement_5gpu.yaml 2>&1 | grep -E "region|tok/s|b12x|idx|v_dec|o_proj|lat_proj"
```

## Existing related docs in this repo

- `GLM/EVAL_sm120_optimization_plan.md` — §3 Step 1 describes the Phase C plan (the architecture is already done; what remains is optimization)
- `GLM/EXPERT_BRIEF_sm120_mla_optimization.md` — §5 (Phase C: reuse b12x QK stage, runtime wk_b/wv_b)
- `GLM/experiment_result.md` entries:
  - `2026-06-25 — Step 3 Task 3: decode tok/s vs context benchmark (sparse b12x vs dense BF16)` — the 10.6 vs 27 tok/s baseline
  - `2026-06-25 — Phase 3 Step 3 Step 0` — the 68.7 tok/s minimodel b12x decode
  - `2026-06-26 — Step 3 Task 3, Step 2+3: CUDA-graph the indexer` — idx graph work (+7% full model)
  - `2026-06-26 — Step 3 Task 3, Step 5: fused CUDA kernel for idx tail` — glm_idx_score kernel
- `GLM/profile_step3_sparse_decode.py` — per-token decode timing with region breakdown

## Session plan

1. **Profile first** (Step 1 above) — ✅ DONE 2026-06-26. Ran profile_step3_sparse_decode.py
   on the minimodel at 16k + 8k with 32 decode tokens. idx_topk is #1 cost (31.3% at 16k,
   26.9% at 8k). idx_topk internal: idx.proj 122us + idx.score 106us + idx.topk 47us =
   275us/layer at 16k.

2. **Attack the #1 cost** — ✅ DONE 2026-06-26. Implemented GLM_IDX_AMORTIZE=N: reuses DSA
   topk selection for N consecutive decode tokens. On minimodel: saves 24% per-layer cost
   at N=3 (880→708 us/layer). On full model: only saves ~5% (16.24→16.68 tok/s at N=3,
   ceiling 17.06 tok/s at N=8) because only 21/78 layers are full indexer layers.

3. **Benchmark at 8k** — ✅ DONE. Full model results above. Target of 24 tok/s NOT reached.
   Analysis shows the real bottlenecks (lat_proj 200us, b12x_kernel 211us, lat_pack 155us)
   apply to ALL 78 layers. Eliminating b12x path overhead entirely only yields ~20 tok/s.
   The 24 tok/s target requires kernel-level fusion or a different architecture.

4. **Correctness gate** after every change — ✅ DONE. N=3 vs N=0 both non-degenerate
   (max_run=2 at 128 tokens). Amortization does not degrade quality.

## Updated findings (2026-06-26)

### Why 24 tok/s at 8k is structurally hard

The minimodel profile reveals the full per-layer decode cost breakdown:

| Region | us/layer (8k) | Applies to |
|--------|---------------|------------|
| lat_proj | 200 | ALL 78 layers |
| b12x_kernel | 211 | ALL 78 layers |
| lat_pack | 155 | ALL 78 layers |
| idx_topk (full layers) | 237 | 21 layers only |
| v_decompress+o_proj | 75 | ALL 78 layers |
| **Effective MLA total** | **~707** | average across 78 layers |
| MLP/MoE + norms | ~124 | ALL 78 layers |
| **Total per layer** | **~831** | |

At 8k, the dense BF16 SDPA path replaces b12x_kernel(211)+lat_pack(155)+idx_topk_eff(64)
with dense_attn(257us). The b12x path overhead is 211+155+64-257 = +173 us/layer.
Even eliminating ALL overhead yields only 831-173=658 us/layer → 19.5 tok/s.

### Next steps

The remaining levers from the handover have limited impact:
- **#2 Fuse v_decompress+o_proj:** 75 us/layer (8.5% of MLA). Saves maybe 20-30us.
- **#4 CUDA-graph full decode loop:** Saves CPU launch overhead, not GPU time.
- **#5 Fuse lat_proj+lat_pack:** Could save 50-80us (30-50% of lat_pack). Most promising
  remaining lever but high effort (custom CUDA kernel).

Recommendation: if 24 tok/s at 8k is the hard requirement, the b12x sparse path needs
lat_proj+lat_pack fusion PLUS b12x kernel optimization. Otherwise, accept that the b12x
sparse path wins at 32k+ contexts (where dense_attn O(L) dominates) but not at 8k.
