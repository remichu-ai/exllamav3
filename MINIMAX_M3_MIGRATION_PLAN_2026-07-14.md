# MiniMax-M3 Migration Plan — bring `glm5.2-mtp-allocator-fix` up to latest M3 support

**Date:** 2026-07-14
**Target (destination) branch:** `glm5.2-mtp-allocator-fix` @ `43f020b` — worktree `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Source branch:** `minimax-m3-vision` @ `f331c61` — worktree `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
**Common ancestor (merge-base):** `1c3b8b5`

---

## 1. Goal

The current branch already carries a *baseline* MiniMax-M3 implementation (it was branched off `1c3b8b5`, which already had M3 text support). Since the split, the two branches went in opposite directions:

- **This branch (`glm5.2-mtp-allocator-fix`)** — large GLM-5.2 effort: host-RAM L2 cache, MTP, MLA, segmented/LS model, DSpark, etc. (69 code files changed since merge-base).
- **`minimax-m3-vision`** — MiniMax-M3-specific work: the **vision/multimodal tower**, plus **sparse-decode indexer** improvements (8 code files changed since merge-base).

We want to graft the MiniMax-M3 work from `minimax-m3-vision` onto the current branch **without disturbing the GLM work**, so this branch can run MiniMax-M3 (text *and* vision) at the latest quality/speed.

**Bottom line up front:** the migration is confined to **exactly 8 code files**. Five have *no* GLM-side changes and can be copied wholesale; the other three are touched by GLM but only in **disjoint line regions**, and a 3-way `git apply --check` of the M3 changes onto the current tree **succeeds cleanly for all three**. This is a low-risk migration.

---

## 2. What changed on the source branch (the migration set)

Diff of `1c3b8b5..f331c61` restricted to code:

| # | File | Δ lines | GLM branch also touched it? | Strategy |
|---|------|---------|------------------------------|----------|
| 1 | `exllamav3/architecture/minimax_m3.py` | +324 | **No** | Copy wholesale |
| 2 | `exllamav3/modules/arch_specific/minimax_m3_vl.py` | +227 (**new file**) | n/a (doesn't exist here) | Copy new file |
| 3 | `exllamav3/modules/minimax_m3_indexer_triton.py` | +135 | **No** | Copy wholesale |
| 4 | `exllamav3/modules/minimax_m3_sparse_attn.py` | +33 | **No** | Copy wholesale |
| 5 | `exllamav3/generator/minimax_m3_env.py` | +15 | **No** | Copy wholesale |
| 6 | `exllamav3/modules/attn.py` | +188 | **Yes** (disjoint) | 3-way patch |
| 7 | `exllamav3/model/model_tp.py` | +9 | **Yes** (disjoint) | 3-way patch |
| 8 | `exllamav3/model/model_tp_fn.py` | +2 | **Yes** (disjoint) | 3-way patch |

Everything else the source branch touched is **docs / logs / `.tokens` / quant `.sh` / `runs/`** — none of it needs to come over. Notably, **no** changes are needed to `architectures.py`, `generator.py`, `job.py`, `transformer.py`, `convert_model.py`, or `model_ls.py` (verified: zero diff on those since the merge-base).

### Optional extra (not strictly M3)
- `exllamav3/model/model_tp_backend.py` — the source **worktree** has one *uncommitted* change: pass `device_id=torch.device(device)` to `dist.init_process_group(...)` to silence a per-forward NCCL `UserWarning`. General TP robustness, not M3-specific. The current branch's `init_process_group` (line 61) does **not** have it, so it applies cleanly. Migrate only if you want the warning gone.

---

## 3. Conflict analysis (why this is safe)

### Files 1–5: no overlap at all
The current branch has **not modified** any of these five files since the merge-base (confirmed against the current branch's 69-file change list). Files 1, 3, 4, 5 are therefore byte-identical to the merge-base on this side; file 2 doesn't exist here. Copying the source-branch version in is equivalent to a clean fast-forward for those files.

All module dependencies the vision code needs already exist on this branch:
- `Conv` (supports `flat=`, `out_dtype=`, tuple `kernel_size=`) ✓
- `LayerNorm`, `Linear`, `Module` exported from `exllamav3.modules` ✓
- `MMEmbedding` supports `embeddings=`, `token_string=`, `text_alias=`, `grid_thw=` ✓
- `arch_specific/` dir already hosts sibling VL models (`qwen2_5_vl.py`, `glm4v.py`, `gemma3.py`, …) ✓
- The vision model registers itself via `Config.model_classes = {"text":…, "vision":…}` (see `minimax_m3.py`), **not** via `architectures.py` — so no registry edit is required.

### Files 6–8: touched by both, but disjoint
- **`attn.py`** — GLM edits live at lines ~150–600 and ~1315–2016. The M3 edits live at lines ~677–1259 (the `run_minimax_m3_indexer` / index-K-cache / cross-layer-topk methods) plus one import line at the top (line 27). These ranges do not intersect.
- **`model_tp.py`** — M3 edits: `SMProducer` buffer `64→256 MB` (line ~88) and an idempotent-teardown guard (line ~147). Both sit *between* GLM's hunks (GLM: lines 18–72, then 165+).
- **`model_tp_fn.py`** — M3 edit: single `return_producer` buffer `64→256 MB` (line ~162), between GLM's hunks (66 and 410+).

**Validation performed (read-only):** generated the `1c3b8b5..f331c61` patch for each of the three files and ran `git apply --3way --check` against the *current working tree*:

```
attn.py:        Applied patch ... cleanly.   CLEAN
model_tp.py:    Applied patch ... cleanly.   CLEAN
model_tp_fn.py: Applied patch ... cleanly.   CLEAN
```

---

## 4. What the migrated features actually do

**Vision / multimodal (files 1 + 2) — the headline feature.**
Adds `MiniMaxM3VisionModel` and the `minimax_m3_vl` building blocks (`MiniMaxM3VisionBlock`, `MiniMaxM3VisionAttention`, `MiniMaxM3Projector`, `MiniMaxM3PatchMerger`). Pipeline: Conv3D patch-embed → 32 CLIP pre-norm blocks (LayerNorm eps 1e-5, biased q/k/v/out, **3D RoPE**, gelu MLP) → `pre_layrnorm` → `multi_modal_projector` (1280→6144) → `patch_merge_mlp` (2×2 spatial merge, 24576→6144) → text-dim image embeddings. Config auto-detects vision tensors (`vision_tower.` / `multi_modal_projector.` / `patch_merge_mlp.` in the weight map) so **text-only M3 checkpoints are unaffected**. Includes `preprocess()` (smart-resize + normalize, ported from `image_processor.py`) and `get_image_embeddings()` returning an `MMEmbedding`.
> ⚠️ Highest-risk piece per the source author's own notes: the 3D-RoPE is validated only against their standalone reference oracle (cosine 0.999998), *not* an external backend. No public M3-VL reference exists.

**Sparse-decode indexer speedups (files 3, 4, 6).**
- Default decode/prefill indexer switched from `triton-fused` → unfused two-kernel `triton` + `parallel_blocks` score backend (~2.7× faster decode at 32k, ~16–19× faster prefill; byte-identical output).
- The slower opt-in `sglang-topk` decode experiment was not carried into the
  public branch; the qualified Triton decode backends remain.
- Low-precision indexer tiers via `minimax_m3_index_score_dtype`: `fp32` (default, unchanged behavior), `fp16` (Tier 1, ~1.9× score kernel), `fp8` E4M3 (Tier 2b, SM89+, ~1.3–1.4× over fp16; auto-falls-back to fp16 on SM86). Index-K side-cache is now keyed by `(id(cache), dtype)`.
- Cross-layer top-k reuse (`minimax_m3_sparse_cross_layer_freq`) and `force-last-block` diagnostic mode (`minimax_m3_force_last_block`), the latter backed by the variable-length top-k loop added to `minimax_m3_sparse_attn.py` (`BLOCK_TOPK`, `-1` sentinel handling).

**Env plumbing (file 5).**
`EXLLAMAV3_MINIMAX_M3_FORCE_LAST_BLOCK` env var, and registers `hybrid_sparse_decode` as a recognized sparse mode.

**TP transfer-arena fixes (files 7, 8).**
Bumps the per-forward `SMProducer` arenas `64 MB → 256 MB` so a 4096-token bf16 boundary hidden (~50 MB) no longer overflows into the CUDA-IPC `share_memory_()` fallback (which is blocked by `pidfd_getfd` in this env). Plus an idempotent TP-teardown guard. These are **generic long-context prefill fixes** that also benefit GLM — worth taking regardless.

---

## 5. Migration procedure

Run all commands from the destination worktree: `cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`

Both worktrees share the same object store, so the source blobs are directly reachable by hash.

### Step 0 — branch off for safety
```bash
git checkout -b migrate/minimax-m3-vision   # off glm5.2-mtp-allocator-fix
```

### Step 1 — copy the 5 no-conflict files wholesale (from source tree at f331c61)
```bash
SRC=/mnt/nvme2n1/gallama2/minimaxm3/exllamav3
mkdir -p exllamav3/modules/arch_specific
cp "$SRC/exllamav3/architecture/minimax_m3.py"                 exllamav3/architecture/minimax_m3.py
cp "$SRC/exllamav3/modules/arch_specific/minimax_m3_vl.py"     exllamav3/modules/arch_specific/minimax_m3_vl.py
cp "$SRC/exllamav3/modules/minimax_m3_indexer_triton.py"       exllamav3/modules/minimax_m3_indexer_triton.py
cp "$SRC/exllamav3/modules/minimax_m3_sparse_attn.py"          exllamav3/modules/minimax_m3_sparse_attn.py
cp "$SRC/exllamav3/generator/minimax_m3_env.py"                exllamav3/generator/minimax_m3_env.py
```
(Equivalent, hash-based: `git checkout f331c61 -- <path>` for each — safe *only* because the current branch never modified these five.)

### Step 2 — 3-way apply the 3 shared files
```bash
for f in exllamav3/modules/attn.py exllamav3/model/model_tp.py exllamav3/model/model_tp_fn.py; do
  git diff 1c3b8b5 f331c61 -- "$f" | git apply --3way
done
```
All three were pre-verified to apply cleanly (§3). If a future edit to this branch changes that, `--3way` leaves standard conflict markers to resolve by hand — the M3 hunks are self-contained (`run_minimax_m3_indexer` and friends), so keep GLM code everywhere except those methods.

### Step 3 — (optional) NCCL warning fix
```bash
# adds device_id=torch.device(device) to init_process_group in model_tp_backend.py
```
Apply only if you want to silence the per-forward NCCL `UserWarning`. Not required for M3 correctness.

### Step 4 — byte-check the wholesale copies
```bash
for f in exllamav3/architecture/minimax_m3.py \
         exllamav3/modules/arch_specific/minimax_m3_vl.py \
         exllamav3/modules/minimax_m3_indexer_triton.py \
         exllamav3/modules/minimax_m3_sparse_attn.py \
         exllamav3/generator/minimax_m3_env.py; do
  diff -q "$f" "/mnt/nvme2n1/gallama2/minimaxm3/exllamav3/$f" && echo "OK $f"
done
```

---

## 6. Verification / testing

1. **Import smoke test** — `python -c "import exllamav3"` then instantiate a `MiniMaxM3Config` on a *text-only* checkpoint; confirm `config.vision is None` and text load path is byte-unchanged (regression guard for the GLM side).
2. **Text-model regression** — run the existing MiniMax-M3 text benchmark (`hybrid_sparse_decode`, 32k) and confirm decode tok/s ≥ pre-migration and greedy output matches the FP32-indexer baseline. This exercises files 3/4/6.
3. **Vision e2e** — load a checkpoint carrying `vision_tower.*` weights; confirm the `"vision"` model class registers, `get_image_embeddings(tokenizer, PIL_image)` returns an `MMEmbedding`, and a text+image prompt generates. Cross-check vision embeddings against the source branch's reference oracle (cosine ≥ 0.9999).
   > Per the source branch's handover, vision e2e was still flagged as *blocked at text prefill* in some commits before the `5c580b1` 3D-RoPE / `pre_layrnorm` fix — validate end-to-end, don't assume.
4. **TP long-context** — a 4096-token prefill under TP to confirm the 256 MB arenas don't overflow and teardown is clean.

---

## 7. Risks & notes

- **Low overall risk.** No registry/config edits; disjoint hunks; dry-run clean. The GLM work and M3 work barely touch the same code.
- **Vision 3D-RoPE is the one genuinely unverified piece** — validated only vs the author's oracle. Budget time for a real image-generation sanity check.
- **`.pyc` staleness** — both worktrees carry `__pycache__/*.pyc`. After copying, delete stale bytecode: `find exllamav3 -name '*.pyc' -path '*minimax*' -delete`.
- **Default behavior changes** — the indexer default flips to unfused `triton`/`parallel_blocks`. This is the source branch's validated faster default, but if you have GLM-side benchmarks pinned to `triton-fused`, note the new default. Low-precision (`fp16`/`fp8`) and cross-layer reuse remain **opt-in**; `fp32` default output is unchanged.
- **`model_tp_backend.py`** shows as `M` in this worktree's `git status`, but `git diff` reports no content change (stale mtime/index entry) — nothing to preserve there.
- **Don't cherry-pick the ~40 source commits.** They interleave code with logs/docs/`.tokens`; the file-level approach above is cleaner and produces the identical code result.

---

## 8. One-shot summary for the impatient

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
git checkout -b migrate/minimax-m3-vision
SRC=/mnt/nvme2n1/gallama2/minimaxm3/exllamav3
# 5 clean files
for f in exllamav3/architecture/minimax_m3.py \
         exllamav3/modules/arch_specific/minimax_m3_vl.py \
         exllamav3/modules/minimax_m3_indexer_triton.py \
         exllamav3/modules/minimax_m3_sparse_attn.py \
         exllamav3/generator/minimax_m3_env.py; do
  mkdir -p "$(dirname "$f")"; cp "$SRC/$f" "$f"
done
# 3 shared files, 3-way
for f in exllamav3/modules/attn.py exllamav3/model/model_tp.py exllamav3/model/model_tp_fn.py; do
  git diff 1c3b8b5 f331c61 -- "$f" | git apply --3way
done
find exllamav3 -name '*.pyc' -path '*minimax*' -delete
python -c "import exllamav3; print('import OK')"
```
