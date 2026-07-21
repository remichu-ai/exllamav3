# Phase 2.1 — MLA absorption + b12x SM120 kernel (minimodel)

**Status:** Steps 1-3, 4a, 4b DONE (minimodel absorbed/b12x correct, speed gate
NOT met); **Step 5 DONE (2026-06-24)** — decompressed MLA validated correct on the
**full 2.25bpw quant** (coherent generation, ~39 tok/s decode). Absorbed MLA /
Step 4c **SHELVED**: it can't run on the quant and only matters if long-context
VRAM binds. Decompressed is the stable default. Prereqs DONE: Phase 1 / 1.1 (decompressed MLA correct, matches
HF), Phase 2.1-pre (`exl_glm` env, b12x importable). Companion docs: `PLAN.md`
(Phase 2.1), `phase_2.1_pre.md` (env), `phase_1.1.md`, `FINDINGS.md` §1/§3.
**Latest handover is the source of truth: `HANDOVER_phase_2.1_step5.md`.**

## Goal

Make MLA fast on the SM120 cards (RTX 6000 Pro ×2, 5090) by **absorbing** the
projections (store the 576-wide latent cache instead of the 64×256 decompressed
cache) and calling the **b12x SM120 MLA kernel**. Validated entirely on the
4-layer minimodel on one Blackwell GPU.

## The absorption math (the foundation — derived & triple-checked)

GLM-5.2 MLA dims: H=64, hidden=6144, q_lora=2048, kv_lora=512, qk_nope=192,
qk_rope=64, v_head=256, GPTJ RoPE on the 64-dim rope subspace only.

Per head `h`, decompressed (Phase 1, known-correct):

```
c_q   = q_a_proj(x) -> q_a_ln                       # 2048
q_nope_h = W_qb_nope_h @ c_q                        # 192   (W_qb rows [0:192])
q_rope_h = W_qb_rope_h @ c_q                        # 64    (W_qb rows [192:256])
c_kv  = kv_a_proj_with_mqa(x)[:512] -> kv_a_ln      # 512  (shared across heads = the "MQA")
k_rope = kv_a_proj_with_mqa(x)[512:]                # 64   (shared)
k_nope_h = W_kvb_nope_h @ c_kv                      # 192  (W_kvb rows [0:192])
v_h      = W_kvb_v_h @ c_kv                         # 256  (W_kvb rows [192:448])
score_h  = (q_nope_h·k_nope_h + q_rope_h·k_rope) * sm_scale      # sm_scale = 256^-0.5
o_h      = softmax_k(score_h) @ v_h                 # 256
output   = sum_h  o_h @ W_o_h^T                     # 6144
```

Absorbed (fold `kv_b` into `q_b` and into `o`). The latent KV cache stores
`[c_kv (512), k_rope (64)]` per token; the latent serves as V (v_head_dim=512):

```
# two absorbed matrices, computed ONCE at load (full precision):
B_h            = W_kvb_nope_h^T @ W_qb_nope_h      # 512x2048  (query absorb; replaces q_b nope)
W_out_abs_h    = W_o_h       @ W_kvb_v_h            # 6144x512  (output absorb; replaces o_proj)

# runtime, per token:
c_q   = q_a_proj(x) -> q_a_ln
Q_nope_h = B_h         @ c_q                        # 512   = c_q @ B_h^T
Q_rope_h = W_qb_rope_h @ c_q                        # 64    (q_b rope slice, NOT absorbed)
Q_h      = cat([Q_nope_h, Q_rope_h])                # 576
c_kv  = kv_a_proj_with_mqa(x)[:512] -> kv_a_ln      # 512
k_rope = kv_a_proj_with_mqa(x)[512:]  -> RoPE
cache[token] = pack([c_kv(512), k_rope(64)])        # 656 bytes: 512 FP8e4m3 + 16B(4x fp32 scale) + 128B(64 bf16 rope)
PV_h  = attention(Q_h, cache=[c_kv|k_rope], V=c_kv) # 512 per head, sm_scale=256^-0.5 (absorption preserves the dot product)
output = sum_h  PV_h @ W_out_abs_h^T                # 6144
```

Why this is exact: `Q_nope_h·c_kv = c_q^T B_h^T... ` reduce to `q_nope_h·k_nope_h`,
and `PV_h = softmax·c_kv` so `PV_h @ W_out_abs_h^T = o_h @ W_o_h^T`. The only lossy
step is the **FP8 packing of `c_kv`** in the cache (and the kernel's internal Q→FP8);
steps 1–3 below isolate each lossy stage.

## b12x contract being used (NSA / unified, NOT DSV4)

`sparse_mla_decode_forward` / `sparse_mla_extend_forward`
(`b12x/attention/mla/api.py`), matching GLM-5.2's kv_lora=512:

- `q_all`: `(rows, H, 576)` BF16 — `_MLA_UNIFIED_GLM_Q_HEAD_DIM = 576`.
- `kv_cache`: `(pages, 1, 656)` uint8, packed by `pack_mla_kv_cache_reference`:
  `[512 FP8e4m3 nope | 16B = 4×FP32 per-128-group scales | 128B = 64 BF16 rope]`.
- `v_head_dim = 512` (latent = V). `sm_scale = 256^-0.5`.
- Decode requires SM120 (`get_sm_version(device) >= 120`); the PyTorch
  `sparse_mla_reference` is the non-SM120 fallback AND our validation oracle.
- Calling convention: `plan_sparse_mla_scratch(B12XSparseMLAScratchCaps(...))`
  → `.bind(scratch, q, selected_indices, cache_seqlens_int32,
  nsa_cache_seqlens_int32)` → `sparse_mla_decode_forward(kv_cache=..., binding=..., sm_scale=..., v_head_dim=512)`.

(The separate `compressed_mla_*` API is the DSV4 contract, nope=448 — NOT GLM-5.2.)

## Steps (each a correctness gate, run on the minimodel)

### Step 1 — Absorption MATH in pure torch (no FP8, no b12x)  ✅ DONE

`GLM/test_mla_absorbed.py`. Reuses `test_mla_numerical.py`'s weight loader +
decompressed `reference_forward` (the known-correct oracle). Adds an
`absorbed_forward` that uses the full-precision latent cache (BF16, width 576, no
packing) and the two absorbed matrices above.

- **Run**: `exl_glm` on RTX 5090 (`CUDA_VISIBLE_DEVICES=4`), layer-0 real weights.
- **Gate**: `absorbed_forward == decompressed reference_forward`, max abs diff
  < 5e-3 (BF16 attention; should be ~1e-3). Proves the absorption algebra alone.

### Step 2 — Byte layout: FP8-pack the latent cache, validate vs oracle  ✅ DONE

Same script, extended: pack `[c_kv, k_rope]` into the 656-byte NSA layout with
**our own** `pack` (matching `pack_mla_kv_cache_reference`), run torch attention
over the unpacked FP8 cache, and also call b12x's `sparse_mla_reference`
(independent oracle implementing the same layout). 

- **Gate**: our-packed attention == `sparse_mla_reference` (same layout → near
  exact); both within FP8 tolerance (~1e-2) of the Step-1 full-precision absorbed
  path. Proves the byte layout / packing WITHOUT the kernel.

### Step 3 — b12x SM120 kernel on the minimodel  ✅ DONE (standalone kernel probe)

Wire the real `sparse_mla_decode_forward` SM120 path (plan scratch → bind →
forward) on a Blackwell GPU. Build `q_all` + packed `kv_cache` from the minimodel
and compare to Step 2's `sparse_mla_reference`.

- **Gate**: kernel output ≈ reference within tight tolerance (combined FP8 Q+KV
  error). Then end-to-end minimodel generation through the absorbed path must be
  **non-degenerate** (no repeats/NULs/newlines), matching Phase-1 output within
  FP8 tolerance. SM120 decode measurably faster than decompressed.

### Step 4a — Integrate absorbed path (torch) into `modules/mla.py`  ✅ DONE

Committed `1789dde`. SM120-gated absorbed `forward_nc`/`forward_cache` variants;
absorbed matrices computed lazily on first forward (NOT in `load()` — see the
critical lazy-init note in the handover). Correct: absorbed==decompressed logits
max|Δ|=3.9e-3, top-1 agree; generation non-degenerate, first 6 tok == HF.

### Step 4b — b12x SM120 FP8 decode kernel in absorbed decode  ✅ DONE (correct) / ❌ speed gate NOT met

Committed `b48c643`. `run_unified_decode` wired into `forward_cache_absorbed`
decode (`seqlen==1`), SM120-gated (`GLM_MLA_B12X_DECODE`). The real integration
fix: the cute-DSL kernel RECOMPILES (~1-2s) when the indices WIDTH changes, so the
width is held constant (= cache capacity) and only the runtime active length
varies → 0.4-0.5ms/call flat. Correct (identical token stream to torch), but
**NOT faster** than torch absorbed, let alone decompressed — see the handover and
the experiment log for the negative finding and why attention swaps can't fix it.

## Run settings

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4          # RTX 5090, 32 GB, SM120 (mini-model testing)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python   # exl_glm, NOT exl_minimax
```
(Devices 0/3 = RTX PRO 6000 Blackwell, also SM120; 1=3090 SM86, 2=4090 SM89.)

## Success criteria (Phase 2.1 done)

- [x] Step 1: absorbed == decompressed — max|Δ|≈3e-8 (float32 machine precision).
- [x] Step 2: our FP8 pack byte-identical to b12x; oracle within ~6e-3 rel of exact.
- [x] Step 3: b12x SM120 kernel == b12x `sparse_mla_reference` — cos=0.999999, max|Δ|=7.6e-6.
- [x] Step 4a: torch absorbed path integrated in `modules/mla.py`; absorbed ==
      decompressed logits (max|Δ|=3.9e-3, top-1 agree); minimodel absorbed
      generation non-degenerate (62/63 unique), first 6 tokens match HF.
- [~] Step 4b: b12x SM120 FP8 kernel (`run_unified_decode`) integrated into
      absorbed decode; generation correct (non-degenerate, identical stream to
      torch, first 6 tok == HF). BUT absorbed decode is NOT faster than
      decompressed (~46 tok/s flat vs 195-252) — projections dominate, not
      attention. Speed gate FAILED; see `HANDOVER_phase_2.1_step4c.md`.
- [x] `GLM/experiment_result.md` updated (Steps 1-4b entries); committed on `glm5.2-phase1` (`b48c643`).

## Phase 2.1 outcome + next
The correctness goal is MET on BOTH the minimodel (absorbed + b12x kernel correct
end-to-end) AND the **full 2.25bpw quant** (decompressed MLA generates coherent
English, ~39 tok/s decode, ~268 ms TTFT — Step 5). The absorbed speed gate is NOT
met and is now **parked**: absorbed can't run on the EXL3 quant anyway, and its
only upside (50× smaller KV cache → long-context VRAM) only matters once
projections are fused AND VRAM is binding. Decompressed is the stable default.
**Continue from `HANDOVER_phase_2.1_step5.md`** for next-step priorities
(higher-bitrate quant, longer-context quality, server integration).
