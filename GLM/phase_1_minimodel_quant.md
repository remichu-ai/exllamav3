# Phase 1 — Enable Quanting: 4-Layer MLA Minimodel → EXL3 Quant

**Status:** DONE (2026-06-23). All success criteria below met — see
`GLM/experiment_result.md` (Phase 1 + Phase 1.1 entries). Reference:
`FINDINGS.md`, `PLAN.md`.

## Goal

Prove that GLM-5.2's architecture + MLA attention are understood correctly, by building a small
4-layer minimodel and quantizing it end-to-end through the existing EXL3 pipeline. This is the
first real code milestone and unblocks everything else.

**Scope of Phase 1:** decompressed dense MLA only. **No b12x, no DSA, no MTP.** Those are later
phases. The point is to get the tensor wiring + MLA math right and verified.

## The minimodel

Take **layers 0, 1, 2, 3** from the full model, plus the global tensors.

| Layer | MLP | Attention | DSA indexer | Why include it |
|-------|-----|-----------|-------------|----------------|
| 0 | dense (12288) | MLA | full (own weights) | MLA + dense MLP + DSA-capable |
| 1 | dense (12288) | MLA | full | MLA |
| 2 | dense (12288) | MLA | full | MLA |
| 3 | **MoE** (256 exp) | MLA | shared (no own weights) | **first MoE layer** → tests expert routing |

Globals: `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`.

This is the smallest cut that exercises all three subsystems that matter for correctness:
**MLA** (the priority), **dense MLP**, and **MoE routing**. It mirrors the MiniMax-M3 `mini-4layer`
minimodel philosophy (first N consecutive layers + globals).

### Minimodel config adjustments

- `num_hidden_layers`: 78 → **4**
- `first_k_dense_replace`: keep **3** (layer 3 stays MoE)
- `mlp_layer_types` / `indexer_types`: trim to first 4 entries
- Layer 3 is `"shared"` indexer — in the minimodel it references a layer we keep, so either point
  it at layer 2's full indexer or simply leave DSA off for layer 3 (Phase 1 runs dense MLA anyway).
- `max_position_embeddings`: keep 1048576 (or reduce for the mini; does not affect MLA math)

### Approximate size (sanity)

- Layer 3 MoE dominates: 256 experts × 3 mats × (6144×2048) × 2 bytes ≈ **~19 GB BF16**.
- Layers 0-2 dense + MLA + globals: a few GB.
- Minimodel total ≈ **~20-25 GB BF16** → EXL3 3bpw ≈ **~4-5 GB**. Single-GPU quant is feasible;
  the script keeps the multi-GPU option (matches the MiniMax mini4 approach).

## Steps (high level — detail added at execution)

### Step 1 — `glm5_moe_dsa.py` config class
Register architecture string `glm_moe_dsa`. Read the MLA + MoE + DSA fields listed in
`FINDINGS.md §1` from `config.json`. Add to `architecture/architectures.py` registry.

### Step 2 — MLA attention module (decompressed path)
New attention path (extend `modules/attn.py` or a dedicated MLA module):
`q_a_proj (6144→2048)` → `q_a_layernorm` → `q_b_proj (2048→64·(192+64))`
`kv_a_proj_with_mqa (6144→512+64)` → split → `kv_a_layernorm` (on the 512 part) → `kv_b_proj`
interleaved RoPE (GPTJ, existing `util/rope.py`) on the 64-dim decoupled rope part
concat nope(192)+rope(64) → standard attention → `o_proj`.

### Step 3 — GLM-MoE wiring
Reuse `architecture/glm4_moe.py`'s dense/MoE branch + `BlockSparseMLP(router_type="dots")`.
GLM-5.2 tensor keys (`experts.E.gate_proj/up_proj/down_proj`, `shared_experts.*`, `gate`,
`gate.e_score_correction_bias`) match the GLM-4-MoE layout already implemented.

### Step 4 — Minimodel extraction
Script that copies tensors for layers 0-3 + globals into a new HF-format dir and rewrites the
config to 4 layers. Approach options (decide at execution):
- (a) Pure safetensors copy (no exl3 load needed) — fastest, mimics how the MiniMax minimodel was built.
- (b) Load via exl3 once Step 1-3 land, then save a subset.
Prefer (a) to avoid requiring full MLA forward to work before we can even build the fixture.

### Step 5 — Quant script + run
`GLM/quantize_glm5_2_minimodel_3bpw.sh` (skeleton drafted below in this folder). Run it; it is a
bash wrapper around `convert.py`, modeled on `quantize_minimax_m3_3bpw_mini4_3gpu.sh`.

## Quant script

A skeleton is at `GLM/quantize_glm5_2_minimodel_3bpw.sh`. Key differences vs the MiniMax mini4
script: input/output paths point at the GLM minimodel; everything else (devices, calibration,
sharding, resume) is identical because the EXL3 pipeline is model-agnostic once the arch is
registered. **Not runnable until Steps 1-4 are done** (it requires the GLM arch + minimodel to exist).

## Success criteria

- [x] `Config.from_directory(<full model>)` loads with `glm_moe_dsa` without error.
- [x] Minimodel extraction produces a 4-layer HF model that loads.
- [x] EXL3 3bpw quant of the minimodel completes (calibration + sharding).
      — done 2026-06-23; output at `models/GLM-5.2-exl3-3bpw-mini-4layer` (3.19 bpw).
- [x] Quantized minimodel loads and produces **non-degenerate greedy output**
      (no repeated tokens, no NULs, no repeated newlines).
      — Phase 1.1 `test_minimodel_generate.py`: 48/63 unique, 0 NUL/newline, cache
        token within no-cache top-5. Cache-vs-no-cache top-1 matches exactly on the
        unquantized model, proving the MLA cache plumbing.
- [x] (Stretch) top-1 logit agreement vs HF dense reference on fixed token IDs.
      — HF (`GlmMoeDsaForCausalLM`, transformers 5.12) greedy matches the EXL3
        unquantized minimodel token-for-token for the first 6 tokens; top-1 agrees.
- [x] Progress logged in `GLM/experiment_result.md`.

### Implementation notes (done)

- MLA is a **new `MLA(Module)`** in `exllamav3/modules/mla.py`, not a subclass of
  `Attention` (which is hardwired around q/k/v/o + full-head RoPE). It reuses
  `Linear`/`RMSNorm`/`RoPE`/`attn_dispatch` and exposes `num_kv_heads=64`,
  `head_dim=256` for the cache.
- Calibration runs only `flash_attn_nc` (no-cache), so only that path was needed
  for the quant; the cache path is also implemented for the generation check.
- MLA math validated against an independent reference on real layer-0 weights
  (max abs diff 1.3e-5).
- DSA indexer tensors are intentionally omitted from the minimodel (Phase 1 runs
  dense MLA; the arch does not reference `indexer.*` keys).

## What Phase 1 deliberately does NOT do

- No MLA absorption / b12x kernels → Phase 2.
- No DSA sparse attention (indexer weights load but are unused; dense MLA is run) → Phase 3.
- No MTP head (layer 78) → Phase 5.
- No full-model quant → Phase 4.

## Prerequisites for the user

- The full model is present at `/home/remichu/gallama/models/GLM-5.2-Full` ✅.
- Conda env with exllamav3 installed (the `exl_minimax` env used by the MiniMax scripts) ✅.
- ~50 GB free on the models/work filesystem for the minimodel + quant work dir.
- The minimodel quant will run on the same 3 GPUs the MiniMax mini4 used (RTX 6000 + 5090 + 4090).
