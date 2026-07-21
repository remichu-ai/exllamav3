# GLM-5.2 — Master Implementation Plan

High-level roadmap. Each phase ends in a verifiable correctness milestone. Detailed sub-plans are
written per-phase when we start that phase. See `FINDINGS.md` for the research basis and file
pointers, and `README.md` for model paths.

## Guiding principles

1. **Correctness before speed.** Never report a speed result without greedy-generation correctness.
2. **Reuse, don't fork.** GLM-MoE body, MoE router, DSA engine, TP/PP, RoPE, quant pipeline all
   exist — wire them, don't rewrite.
3. **DSA/MTP are optional for correctness.** Dense MLA is fully correct (rtx6kpro-confirmed).
   Defer sparse attention and speculative decode to later phases.
4. **Backend split follows the GPU.** SM120 layers → b12x kernels (fast). SM86/89 layers →
   generic MLA (slow but correct). ExLlamaV3's layer-split TP is what makes this possible.

---

## Phase 0 — Planning ✅ (this document set)

Done. No GLM code in `exllamav3/` yet.

---

## Phase 1 — Enable quanting: 4-layer MLA minimodel → quant ✅ DONE

**Goal:** prove the GLM-5.2 architecture + MLA attention load correctly, by building a small
minimodel and quantizing it end-to-end through the existing EXL3 pipeline. **No b12x, no DSA, no
MTP** — decompressed dense MLA only.

**Minimodel:** layers 0,1,2,3 from the full model + `embed_tokens` + `norm` + `lm_head`.
- Layers 0,1,2: dense MLP + MLA attn + full DSA indexer weights (indexer present but unused when
  DSA is off).
- Layer 3: MoE (256 experts) + MLA attn + shared indexer (no own indexer weights).
- This covers MLA (priority), dense MLP, MoE routing, and (optionally) DSA on layers 0-2.

**Steps (detail filled when we start the phase):**
1. `exllamav3/architecture/glm5_moe_dsa.py` — config class (register `glm_moe_dsa`) reading the
   MLA/MoE/DSA config fields from `FINDINGS.md §1`.
2. MLA attention module — decompressed path: `q_a_proj`→`q_a_layernorm`→`q_b_proj`,
   `kv_a_proj_with_mqa`→split→`kv_a_layernorm`→`kv_b_proj`, interleaved RoPE (GPTJ) on the 64-dim
   rope part, `o_proj`. No absorption yet.
3. GLM-MoE wiring — reuse `glm4_moe.py` MLP branch + `BlockSparseMLP(router_type="dots")`.
4. Minimodel extraction — copy layers 0-3 + globals into a 4-layer HF-format dir; rewrite
   `num_hidden_layers=4`, keep `first_k_dense_replace=3`, remap layer-3 "shared" indexer.
5. Quant script + run — `quantize_glm5_2_minimodel_3bpw.sh` (skeleton already drafted here).

**Success criteria:**
- Config loads from the full model dir without error.
- Minimodel extraction produces a loadable 4-layer HF model.
- EXL3 3bpw quant of the minimodel completes.
- Minimodel loads and produces **non-degenerate greedy output** (no repeats / NULs / repeated
  newlines).
- (Stretch) logit/top-1 agreement vs HF reference on fixed token IDs.

See `phase_1_minimodel_quant.md` for the worked-out phase plan.

---

## Phase 2 — MLA absorption + SM120 fast path (b12x)

**Goal:** make MLA fast on the SM120 cards (RTX 6000 Pro ×2, 5090) by absorbing the projections
and calling b12x kernels; keep the Phase-1 decompressed MLA as the fallback for the 3090/4090
layers.

Split into three sub-phases. **2.1 and 2.2 are developed entirely on the minimodel — do not wait
for the full-model quant.** **2.3 is full-model-only and starts after Phase 4 (the full 3.0bpw
quant) lands.** Kick off Phase 4 in parallel with 2.1–2.2 so 2.3 is unblocked when the code is
ready.

**Prerequisite (blocks all of 2.1):** the b12x import currently fails in `exl_minimax`
(`cutlass-dsl` version mismatch — `cannot import name 'Field' from cutlass.cute.nvgpu.warp.mma`).
Fix the `cutlass-dsl`/`b12x` environment before anything else in this phase.

### Phase 2.1 — MLA absorption + b12x kernel integration (SM120)

**Scope:** per-layer math + the SM120 fast path. Minimodel on one Blackwell GPU.

**Steps:**
1. Absorbed-MLA decode/extend path (fold `kv_b` K-part into `q_b`, V-part into `o_proj`); latent
   cache width 576 (= 512 nope + 64 rope), vs the decompressed path's 64×256 = 16384.
2. **Validate b12x byte layout** against GLM-5.2 HF tensors on the minimodel (the `MLA_V_HEAD_DIM`
   convention, e4m3 + arbitrary-fp32-scale packing) — the single biggest correctness risk in the
   whole plan.
3. Wire `b12x.attention.mla.api.sparse_mla_decode_forward` / `sparse_mla_extend_forward` behind
   a device-capability (SM120) check.

**Success criteria:** minimodel absorbed-MLA output bit-matches the Phase-1 decompressed output;
SM120 decode measurably faster than the decompressed path.

### Phase 2.2 — Mixed-backend dispatch + end-to-end run script

**Scope:** make absorbed (SM120) and decompressed (Ampere/Ada) MLA coexist, and build the
multi-GPU run/inference script. Still minimodel.

**Steps:**
1. Per-layer backend dispatch tied to the device that owns the layer in the layer-split plan:
   SM120 layers → absorbed/b12x (576-wide latent cache); SM86/SM89 layers → Phase-1 decompressed
   path (full-width cache). The Ampere/Ada correctness fallback needs no new code — it is the
   Phase-1 path. (A Triton/torch *absorbed* fallback for SM86/SM89 is an optional later
   optimization to keep the small latent cache on the 24 GB cards; correctness does not need it.)
2. Force the 4-layer minimodel to span a Blackwell + an Ampere via layer-split, to test mixed
   cache-widths coexisting and the dispatch on a small debuggable model.
3. The run/inference script itself: multi-GPU `model_init` load + `Generator`
   greedy/sampled generation (generalize `GLM/test_minimodel_generate.py`).

**Success criteria:** minimodel runs end-to-end across the mixed Blackwell+Ampere split with
correct non-degenerate greedy output; dispatch routes per device capability.

### Phase 2.3 — Full-model load, fit, and throughput (starts after Phase 4 quant)

**Scope:** everything that genuinely needs the full 744B model. **Blocked on Phase 4** (the full
3.0bpw quant). Cannot be done on the minimodel.

**Steps:**
1. Load the full quant across the rig; real autosplit / memory-fit (the minimodel ~5 GB does not
   stress allocation).
2. Weighted layer placement biasing MLA/DSA-heavy + large layers onto the RTX 6000 Pros,
   minimizing the number of layers on the Ampere cards.
3. Real throughput + the Ampere pipeline-straggler: 4 layers is a trivial pipeline, so the
   straggler only surfaces here.
4. Full MoE routing at scale (75 MoE layers vs the minimodel's 1).

**Success criteria:** full model loads across all GPUs; correct greedy output; decode throughput
logged; Ampere straggler characterized.

---

## Phase 3 — DSA sparse attention (long-context speedup)

**Goal:** port the GLM-DSA indexer so long-context prefill/decode skip irrelevant blocks, using
b12x indexer kernels on SM120 and the reused MiniMax DSA gather engine elsewhere.

**Steps (outline):**
1. GLM-DSA index computation (`indexer.wq_b` q-latent reuse, `weights_proj`, biased `k_norm`,
   shared/full layer reuse pattern).
2. b12x `b12x/attention/indexer/` (persistent top-k 2048) on SM120; MiniMax gather on others.
3. Dual KV cache (latent MLA + lightning indexer) à la `llama-kv-cache-dsa`.

**Success criteria:** output bit-identical to dense MLA at all contexts; faster at long context;
correctness gated (no repeats/NULs), especially at 128K+.

---

## Phase 4 — Full-model 3.0bpw quant

**Goal:** quantize the full 744B model to EXL3 3.0bpw across the rig. This is the long-running
mechanical step; kick it off in parallel with Phase 2.1–2.2. The multi-GPU load, placement, and
throughput work on the resulting quant lives in Phase 2.3.

**Steps (outline):**
1. Full quant run (large; multi-GPU parallel quant like the MiniMax full scripts), from a
   full-model quant script modeled on the minimodel one.
2. Golden correctness fixture (like the MiniMax mini4 sandwich fixture) for future regression
   tests.

**Success criteria:** full-model EXL3 3.0bpw quant completes (calibration + sharding); golden
fixture recorded. (Loading + validating it across the rig is Phase 2.3.)

---

## Phase 5 — MTP speculative decode (optional)

**Goal:** wire the NextN head (layer 78) for speculative decode. Skip until Phases 1-4 are solid.

**Steps (outline):**
1. Load layer 78 (`eh_proj`, `enorm`, `hnorm`, `shared_head`).
2. NEXTN draft + verify using the b12x decode/extend kernels for the drafted tokens.

**Success criteria:** correct output; measurable decode speedup; accept-rate logged.

---

## Where things live / will live

| Artifact | Location |
|----------|----------|
| Config + model wiring (new) | `exllamav3/exllamav3/architecture/glm5_moe_dsa.py` |
| MLA attention (new) | likely `exllamav3/exllamav3/modules/attn.py` extension or a new MLA module |
| MoE body (reuse) | `exllamav3/exllamav3/architecture/glm4_moe.py` + `modules/block_sparse_mlp.py` |
| DSA engine (reuse) | `exllamav3/exllamav3/modules/minimax_m3_*.py` |
| RoPE interleave (reuse) | `exllamav3/exllamav3/util/rope.py` (GPTJ) |
| TP/PP (reuse) | `exllamav3/exllamav3/model/model_segmented.py`, `model_tp_*.py` |
| SM120 MLA/DSA kernels (external) | `b12x/b12x/attention/mla/`, `b12x/b12x/attention/indexer/` |
| Quant script (this folder) | `GLM/quantize_glm5_2_minimodel_3bpw.sh` (+ full-model script in Phase 4) |
| Experiment log | `GLM/experiment_result.md` |

## Risks to watch

- **b12x byte-layout match** (Phase 2) — dims check out, packed-e4m3-with-fp32-scales layout needs
  empirical confirmation against HF. Highest-risk item.
- **SM86/SM89 MLA** (Phase 2) — no optimized kernels; those layers will be stragglers. Mitigate with
  weighted layer placement toward the 6000 Pros (existing allocator supports it).
- **MoE calibration cost** — 256 experts × many layers is heavy during quant; minimodel (Phase 1)
  exercises this on a single MoE layer first.
