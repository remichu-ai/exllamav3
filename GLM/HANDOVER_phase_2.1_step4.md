# HANDOVER — GLM-5.2 Phase 2.1: continue from Step 4 (integrate absorbed MLA)

**Written:** 2026-06-24. **Branch:** `glm5.2-phase1` (worktree, see below).
**For:** a fresh session picking up Phase 2.1. Read this fully before coding.

> **Terminology note:** the user referred to this as "phase 12.1". There is no
> Phase 12. **It is Phase 2.1** ("MLA absorption + b12x SM120 kernel"). The phase
> numbering is 0 → 1 → 1.1 → 2.1-pre → **2.1 (here)** → 2.2 → 2.3 → 3 → 4 → 5.
> If asked for "12.1" again, proceed with Phase 2.1.

---

## TL;DR — where things stand

Phase 2.1 has **4 steps**. **Steps 1-3 are DONE and validated** (commits
`476337f`, `f4b5bcc`, `a19495a`, `4bb68da`). The absorption algebra, the b12x
FP8 byte layout, and the **real SM120 MLA kernel** are all proven correct on real
GLM-5.2 layer-0 weights on the RTX 5090. The b12x kernel launches cleanly
(first real cute-DSL kernel run on this rig) and matches its oracle to
cos=0.999999.

**Next: Step 4** — integrate an absorbed MLA path into
`exllamav3/modules/mla.py` (the actual deliverable), then verify end-to-end
minimodel generation is non-degenerate and faster. Phase 2.2 (mixed
Blackwell+Ampere dispatch) comes after.

---

## ⚠️ Read this first — where the code lives & which env

- **Worktree (NOT master):** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`,
  branch `glm5.2-phase1`. Master (`/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`)
  is the active MiniMax-M3 work and has **no GLM code**. Always `cd` to the
  worktree or set `PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.
- **Env: `exl_glm`** — `/home/remichu/miniconda3/envs/exl_glm/bin/python`.
  **CUDA 13.2 / torch 2.12.1+cu132.** b12x needs torch>=2.12 (cu132-only).
  Do NOT use `exl_minimax` (cu128/torch2.11 — MiniMax quant host, b12x not importable).
- **Required env var on every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **GPUs** (`nvidia-smi`, PCI order):
  - 0, 3 = **RTX PRO 6000 Blackwell**, 96 GB, **SM120**
  - 4 = **RTX 5090**, 32 GB, **SM120** ← use for minimodel testing
  - 1 = RTX 3090 (SM86), 2 = RTX 4090 (SM89)
  - b12x kernels are **SM120-only at runtime**; the PyTorch reference is the fallback.

### Standard run prefix (for any test in this phase)
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4          # RTX 5090, SM120 (mini-model testing)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2:/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
```
(The `:GLM` on PYTHONPATH lets the Step 1-3 scripts `from test_mla_absorbed import ...`.)

---

## What Phase 2.1 proved (the validation chain — all DONE, logged in `GLM/experiment_result.md`)

| Step | What | Gate | Result |
|------|------|------|--------|
| 1 | absorbed MLA == decompressed MLA (pure float32, real layer-0 weights) | < 1e-2 | **max\|Δ\|≈3e-8** (machine precision) at seq 8/137/1024 |
| 2 | our 656-byte FP8 pack **byte-identical** to b12x `pack_mla_kv_cache_reference`; b12x oracle within FP8 tol of exact | pack identical; rel<0.2 | **byte-identical; output rel err ~6e-3** |
| 3 | real SM120 kernel `run_unified_decode` vs b12x `sparse_mla_reference` | cos>0.995, O<3e-2 | **cos=0.999999, max\|Δ\|=7.6e-6** |

So: **SM120-kernel absorbed MLA ≈ exact float32 absorbed MLA, within FP8
tolerance.** The math, the byte layout, and the kernel are all correct.

Test scripts (all in `GLM/`, all PASS):
- `test_mla_absorbed.py` — Step 1 (reusable helpers: `load_weights`,
  `build_absorbed_weights`, `make_rope_tables`, `rope_apply`, `rmsnorm`, dims).
- `test_mla_fp8_layout.py` — Step 2 (defines `our_pack`, the 656-byte packer).
- `test_mla_sm120_kernel.py` — Step 3 (the real kernel launch).
- `test_flashinfer_mla_smoke.py` — FlashInfer probe (negative result, see below).

---

## The absorption math (already derived & proven — DO NOT re-derive)

GLM-5.2 MLA dims (from config): H=64, hidden=6144, q_lora=2048, kv_lora=512,
qk_nope=192, qk_rope=64, v_head=256, GPTJ (interleaved) RoPE on the 64-dim rope
subspace only. `sm_scale = 256^-0.5` (unchanged by absorption).

Decompressed (Phase 1, known-correct): per head `h`,
`score = q_nope·k_nope + q_rope·k_rope`, `v_h` is 256-dim, `output = Σ o_h @ W_o_h^T`.

**Absorbed:** fold `kv_b` into `q_b` (query side) and into `o` (output side).
The latent KV cache stores `[c_kv(512) | k_rope(64)]` (width 576); **the latent
`c_kv` (512) is V** (v_head_dim=512 absorbed). Two absorbed matrices computed
ONCE at load, full precision:

```
W_qb  = q_b_proj.weight  viewed as [H, 256, 2048]        # rows [0:192]=nope, [192:256]=rope
W_kvb = kv_b_proj.weight viewed as [H, 448, 512]         # rows [0:192]=nope, [192:448]=v
W_o   = o_proj.weight    viewed as [6144, H, 256]

W_qb_nope = W_qb[:, 0:192, :]      # [H,192,2048]
W_qb_rope = W_qb[:, 192:256, :]    # [H,64,2048]   (NOT absorbed)
W_kvb_nope = W_kvb[:, 0:192, :]    # [H,192,512]
W_kvb_v   = W_kvb[:, 192:448, :]   # [H,256,512]
W_o_h     = W_o.permute(1,0,2)     # [H,6144,256]

B_h         = W_kvb_nope_h^T @ W_qb_nope_h   -> [H,512,2048]  (query absorb; replaces q_b nope)
W_out_abs_h = W_o_h         @ W_kvb_v_h      -> [H,6144,512]  (output absorb; replaces o_proj)
```

Runtime, per token (latent cache width 576, V = latent 512):
```
c_q   = q_a_proj(x) -> q_a_ln                              # 2048
Q_nope_h = c_q @ B_h^T        ; Q_rope_h = c_q @ W_qb_rope_h^T   # 512 / 64
Q_h   = cat([Q_nope_h, Q_rope_h])  (RoPE on the 64 rope part)    # 576
c_kv  = kv_a_proj_with_mqa(x)[:512] -> kv_a_ln                  # 512  (shared = the "MQA")
k_rope= kv_a_proj_with_mqa(x)[512:] -> RoPE
PV_h  = attention(Q_h, K=[c_kv|k_rope], V=c_kv, scale=256^-0.5) # 512 per head
output = Σ_h  PV_h @ W_out_abs_h^T                              # 6144
```
Proof this is exact: `Q_nope_h·c_kv = q_nope_h·k_nope_h`; `PV_h = softmax·c_kv`
so `PV_h @ W_out_abs_h^T = o_h @ W_o_h^T`. Confirmed empirically to 3e-8 (Step 1).

---

## The b12x contract (NSA/unified, NOT DSV4) — for Step 3 wiring & Step 4

GLM-5.2 uses `sparse_mla_decode_forward` / `sparse_mla_extend_forward`
(`b12x/attention/mla/api.py`), which on SM120 route to
`run_unified_decode` / `run_unified_prefill` in `b12x/attention/mla/kernel.py`.
Constants: `_MLA_UNIFIED_GLM_Q_HEAD_DIM = 576`, head_dim 576, **v_head_dim 512**.

- **`q_all`:** `(rows=tokens, H, 576)` **bf16**. H **must be divisible by 16** (HPB=16) — GLM's 64 ✓.
- **`kv_cache`/`swa_k_cache`:** `(tokens, 1, 656)` **uint8**, packed `[512 FP8e4m3
  nope | 16B = 4×FP32 per-128-group scales | 128B = 64 BF16 rope]`. Use
  `GLM/test_mla_fp8_layout.py::our_pack` (byte-identical to b12x's
  `pack_mla_kv_cache_reference`).
- **`sm_scale` = 256^-0.5. `v_head_dim` = 512. `swa_page_size` (page) = 64.**
- **Calling convention (from `b12x/tests/test_attention_mla_sm120.py::_run_unified_glm`):**
  ```python
  from b12x.integration.sparse_mla_scratch import B12XSparseMLAScratchCaps, plan_sparse_mla_scratch
  from b12x.attention.mla.kernel import run_unified_decode
  caps = B12XSparseMLAScratchCaps(device, num_q_heads=H, max_q_rows, max_batch,
        max_width=topk, max_kv_rows, head_dim=576, v_head_dim=512,
        max_chunks_per_row=max(8, n_chunks), page_size=64, mode="decode")
  plan = plan_sparse_mla_scratch(caps); (spec,) = plan.scratch_specs()
  storage = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
  binding = plan.bind(scratch=storage, q=q, selected_indices=idx,
                      cache_seqlens_int32=csl, nsa_cache_seqlens_int32=nsa)
  out = run_unified_decode(q_all=q, swa_k_cache=cache, swa_indices=idx,
        swa_topk_lengths=nsa, workspace=binding.scratch, sm_scale=sm_scale,
        swa_page_size=64, forced_num_splits=1)        # out: [tokens,H,512] bf16
  ```
  - Decode (single token): attend `idx` = `[0..cache_len)` (dense).
  - Prefill/extend (multi-token, causal): use `run_unified_prefill` / mode
    `"extend"`; see `test_attention_mla_sm120.py` (`_run_unified_prefill`).
- **Gate tolerance (b12x's own): cos > 0.995, O atol 3e-2** — GLM's K
  dequant→requant e4m3 path is lossier than DSV4. We measured far better (7.6e-6).
- The **DSV4 compressed** API (`compressed_mla_*`, nope=448) is a DIFFERENT
  contract — not GLM-5.2. Don't use it.

---

## Finding: FlashInfer is NOT usable on this rig (decisive negative result)

FlashInfer (cloned at `/mnt/nvme2n1/gallama2/minimaxm3/flashinfer`, v0.5.3,
installed in `exl_glm`) was probed as a possible cross-arch MLA backend. Its MLA
**layout** fits GLM-5.2 exactly (ckv=512 latent=V, kpe=64 rope), but **no kernel
runs here**:
- `BatchDecodeMlaWithPagedKVCacheWrapper` (classic): **SM80/A100-only** — raises
  `GPUArchitectureError` on the 5090 (SM120) AND the 3090 (SM86). Neither the
  SM120 fast path nor the Ampere/Ada fallback.
- `BatchMLAPagedAttentionWrapper` (cute_dsl): SM120+ → redundant with b12x.

**Conclusion:** b12x stays the SM120 path. The Phase 2.2 Ampere/Ada (3090/4090)
fallback remains the planned **torch/Triton absorbed path** (FlashInfer covers
neither SM86 nor SM89). Logged in `experiment_result.md`.

---

## Step 4 — the actual deliverable (what to do next)

Integrate an absorbed MLA path into **`exllamav3/modules/mla.py`** (the `MLA`
class; currently decompressed-only, ~230 lines). Suggested approach:

1. **Compute absorbed matrices at `load()`**: `B_h` (query absorb, [H,512,2048])
   and `W_out_abs_h` (output absorb, [H,6144,512]) from the loaded
   `q_b_proj`/`kv_b_proj`/`o_proj` weights, per the math above. Keep the original
   decompressed weights available for the fallback path.
2. **New cache layout (latent, width 576):** the absorbed path stores
   `[c_kv(512) | k_rope(64)]` packed to 656 bytes/token (FP8+scale+rope), NOT the
   Phase-1 decompressed 64×256. This needs either a new cache layer type or a
   width override — check how `exllamav3/cache/fp16.py` sizes layers
   (`(pages, page, num_kv_heads, head_dim)`) and how `MLA.__init__` sets
   `num_kv_heads`/`head_dim`/`cache_layers`. **(Investigate before coding: the
   b12x cache is a flat uint8 byte tensor, not the exl3 paged fp16 cache — there
   may be a real impedance mismatch to bridge. This is the main unknown of Step 4.)**
3. **`forward_cache` (decode) / `forward_nc` (prefill) absorbed variant**, gated
   by a device-capability check: `b12x.cute.fp4.get_sm_version(device) >= 120` →
   SM120 absorbed+kernel path; else the existing Phase-1 decompressed path.
   Wire the `run_unified_decode` / `run_unified_prefill` call per the contract
   above (plan scratch + bind + forward).
4. **Keep Phase-1 decompressed path intact** as the non-SM120 fallback (Phase 2.2
   will dispatch per-device). Do not remove it.
5. **Validate end-to-end** with `GLM/test_minimodel_generate.py` pointed at the
   absorbed path on the 5090: non-degenerate greedy generation (no repeats/NULs/
   newlines) AND **measurably faster decode** than the decompressed path (Phase
   2.1 success criteria).

**After Step 4 → Phase 2.2:** mixed Blackwell+Ampere layer-split dispatch on the
minimodel + the run/inference script (see `GLM/PLAN.md` Phase 2.2).

### Useful existing files for Step 4
- `exllamav3/modules/mla.py` — the `MLA` class (decompressed). Read fully first.
- `exllamav3/cache/fp16.py` — how the paged cache is sized (the cache-width question).
- `exllamav3/modules/attention_fn/__init__.py` + `dispatch.py` — `attn_dispatch`.
- `GLM/test_minimodel_generate.py` — the end-to-end generation test (Phase 1.1).
- `GLM/test_mla_sm120_kernel.py` — the standalone kernel call to copy into `mla.py`.

---

## Mandatory rules (from AGENTS.md — do not skip)
- **Log every run** in `GLM/experiment_result.md`: date, code state, command,
  model/mode, GPU/`CUDA_VISIBLE_DEVICES`/allocator, cache/prefill/decode, speed,
  correctness (token symptoms if bad), conclusion + next. **Never report a speed
  result without greedy-generation correctness.**
- **Commit** completed/tested changes on `glm5.2-phase1` (incremental commits fine).
- This is **GLM-only** work; do not touch MiniMax-M3 root files or `exl_minimax`.
