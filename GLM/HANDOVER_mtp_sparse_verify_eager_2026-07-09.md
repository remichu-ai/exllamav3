# Handover — GLM MTP sparse verify: crash is state-accumulation over MANY windows (eager AND graph), NOT just the TV graph

**Date:** 2026-07-09 +08
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-mtp-allocator-fix`
**Supersedes (for next work):** `GLM/HANDOVER_mtp_sparse_verify_next_2026-07-09.md` (that doc blamed the b12x-extend assert on the TV-graph capture of the sparse path; this session disproves "graph-only" — the **eager** path also crashes after enough windows).
**Read first (context, already done this session):** `GLM/MTP_PROPOSAL_VERIFY_LIKE_DECODE_2026-07-08.md` (esp. addenda §0.1–§0.6) and `GLM/MTP_TV_EXTEND_PHASE0_FINDINGS_2026-07-08.md`.

## TL;DR — what changed this session

| belief from the prior handover | what this session proved |
|---|---|
| sparse verify asserts because the **TV graph** captures the b12x-extend path (not graph-safe) | **Wrong / incomplete.** The eager sparse-verify path **also** crashes after enough verify windows. The graph makes it surface faster, but the root cause is state accumulation in the sparse-verify path itself. |
| 32k crash is the open task; reproduce with the 22s 32k prefill | **Faster repro found:** lower `GLM_DSA_GATHER_MIN_CTX` to 2048 and run `--lengths 4096`. The sparse-verify code path triggers identically at L≈4097 in **seconds**, not 22s. This is the key enabler. |
| fix the graph capture of the sparse path | The graph-capture issue is real but **secondary**. A dense-only TV-graph gate was added (correct, per proposal §4, kept in the tree, **uncommitted**) but it does NOT fix the crash — eager still crashes. The real bug is downstream. |

**One sentence:** the sparse (b12x-extend) target-verify window gathers out of bounds (`vectorized_gather_kernel: index out of bounds`) after running enough verify windows in a row, in BOTH eager and TV-graph modes; the first 1–2 windows are fine, so it is a drift/state bug across repeated verify+rewind cycles, not a single-window indexing bug.

## The fast reproduction (USE THIS — do not re-run 32k for triage)

Same full production sparse env as the 32k repro, but two changes so the sparse-verify path triggers at small context:

- `GLM_DSA_GATHER_MIN_CTX=2048` (instead of 32768) — the verify window routes into `forward_cache_latent_b12x_extend` once L ≥ 2048.
- `--lengths 4096` (instead of 32768), `--n_warm 4 --n_meas 48` (need enough windows to trigger the drift).

Load ~45s, prefill ~6s, then it crashes mid-decode during `[MTP_D2]` before printing results. Reproduces the same `vectorized_gather_kernel index out of bounds` as the 32k crash. Keep `CUDA_VISIBLE_DEVICES=0,6,7,2,1` (cuda:0/1 = PRO 6000 Blackwell SM120, cuda:2 = 5090 SM120, cuda:3 = 4090 SM89 tail, cuda:4 = 3090 SM86 tail — the SM120/tail split matters, see below).

Minimal command (set `GLM_MTP_TV_GRAPH` to taste; the eager crash reproduces either way):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=2048 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 4096 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text
```

## Isolation matrix (4k + MIN_CTX=2048, sparse verify) — the core evidence

| run | TV graph | window budget | result |
|---|---|---|---|
| eager | OFF | few (`n_warm 1 n_meas 4` → ~2 windows) | **OK** — coherent, " around ", no crash |
| graph | ON | few | crash only at process **teardown** (block [0,0,0], `Py_Finalize`/GC) — unclean-exit artifact, NOT the prod bug |
| graph | ON | many (`n_warm 4 n_meas 48`) | **mid-decode crash** during `[MTP_D2]`, block [18,0,0], before any results |
| **eager** (via dense-only gate, see below) | — | many | **mid-decode crash**, block [17,0,0] — **eager still crashes** |

**Interpretation:** the trigger is **number of verify windows**, not the graph. The graph just makes it appear at a different/larger block. Both eager and graph need many windows → the bug is state that drifts across repeated verify→rewind cycles.

Logs:
- eager few-window OK: `/home/remichu/logs/glm-mtp-sparse-diag-4k.log`
- graph many-window crash (block [18]): `/home/remichu/logs/glm-mtp-tvgraph-4k-manywin.log`
- graph dense-only-gate many-window crash (block [17]): `/home/remichu/logs/glm-mtp-tvgraph-4k-fix.log`
- eager+blocking+trace (was still in prefill when session wrapped): `/home/remichu/logs/glm-mtp-eager-blocking-4k.log`
- original 32k crash (block [163]): `/home/remichu/logs/glm-mtp-pipe-32k-g1.log`

## What the trace showed so far

`GLM_B12X_EXTEND_TRACE=1` prints `cs/seqlen/L/s/k_sel/idx_min/idx_max/cache_shape` per layer per b12x-extend call. The PREFILL extend calls (seqlen 2048, L up to 4095) are all in-bounds: `idx_max = L-1 < cache_shape[0] = 4352`, `len_max = k_sel = 2048`. So prefill-time b12x extend is clean. The verify-window extend calls (seqlen=3) were not yet captured when the session wrapped (the blocking+trace run was still in the second prefill chunk). **First task next session: capture the verify-window trace lines** — the OOB will show up as `idx_max >= cache_shape[0]` or `len_max`/`k_sel` going wrong on some layer/window, identifying the exact divergence.

## Code change this session (UNCOMMITTED, in working tree)

**File:** `exllamav3/model/model_ls.py`, in `forward_ls` (the TV-graph dispatch, ~line 335-373).

Added a **dense-only gate** to the TV graph: sparse verify (`L >= GLM_DSA_GATHER_MIN_CTX`) now runs EAGER because the captured sparse-verify graph is not graph-safe (live `block_table` pointer in tail-layer `_latent_read_paged`; fresh `idx` buffers in `forward_cache_latent_b12x_extend`). This is **correct and matches proposal §4** ("if sparse capture fails, ship dense-only, leave sparse eager"). py_compile passes.

**But it is NOT the fix** — it only removes the graph-triggered crash; eager still crashes after many windows. Keep it (it is right and harmless) but do not consider the task done. Not committed because it is neither a complete fix nor 16k-regression-validated; leaving it uncommitted so the next session can decide whether to fold it into the real fix commit.

## Leading hypotheses for the real (eager) bug

The crash is a PyTorch `vectorized_gather_kernel index out of bounds` — i.e. an **index gather** somewhere reads an index ≥ the source dim. Candidates inside the sparse-verify path, in priority order:

1. **`forward_cache_latent_b12x_extend` (`exllamav3/modules/mla.py:1336`) top-k vs cache length drift.** The verify window (seqlen = 1+num_draft = 3) builds `idx` from `_glm_dsa_topk` selection clamped to `L-1`, then `run_unified_prefill(..., topk_indices=idx, topk_length=...)` gathers `self._b12x_cache[idx]`. As L grows over windows, if the selection / `topk_length` / `_glm_idx_kcache_len` drifts out of sync with the b12x-cache valid range, `idx` (or a stale slot past `topk_length`) can exceed the cache. **The `GLM_B12X_EXTEND_TRACE` lines for the verify window will confirm or refute this directly.**

2. **Rewind mismatch across verify windows.** `MLA.rewind_speculative` (`mla.py:1710`) rewinds `_glm_idx_kcache_len` and clears cached top-k, but does **not** rewind the b12x cache (`_b12x_cache`). The generator (`generator.py:1203-1217`) rewinds the paged latent cache + calls `rewind_speculative(rejected)` on each module + rewinds the draft model. Check that latent `kv_position`, `_glm_idx_kcache_len`, and the next window's `cs` stay exactly in sync after partial-accept / full-reject windows. A 1- or 2-token cumulative drift would eventually push a gather index out of range.

3. **Tail-layer (non-SM120: 4090 SM89 / 3090 SM86) `_latent_read_paged` gather.** Those layers skip b12x-extend and read `k_cache[block_table]` (`mla.py:1658`). In eager mode this uses the **live** block_table (rebuilt each forward), so it should be safe — but verify the block_table page indices never exceed `k_cache.shape[0]` as `num_pages = ceil(L/64)` grows.

Note: `_b12x_pack_new` writes `self._b12x_cache[cs:cs+seqlen]` — at 4k, cs+3 is well under `cache_shape[0]=4352`, so the WRITE is not the OOB; the READ gather is.

## Recommended first actions for the next session

1. **Re-launch the eager+blocking+trace run** (`/tmp/run_mtp_eager_blocking.sh` exists; or rebuild from the fast-repro command above with `CUDA_LAUNCH_BLOCKING=1 GLM_B12X_EXTEND_TRACE=1` and `GLM_MTP_TV_GRAPH=0`). The blocking run will now give the **real Python frame** of the gather OOB (eager + blocking localizes; graph replays do not). It was still in prefill when this session wrapped — let it reach `[MTP_D2]`.
2. **Grep the trace log for the last `[B12X EXTEND TRACE]` lines with `seqlen=3`** (the verify windows) and find the first one where `idx_max >= cache_shape[0]` or `len_max`/`k_sel` is wrong. That line's layer + the blocking traceback frame pin the bug.
3. If the trace shows the b12x-extend `idx` going OOB, audit `_glm_dsa_topk` / `_glm_indexer_cache_update` / `rewind_speculative` for a length drift between the indexer K-cache and the latent/b12x cache across verify windows.
4. After the eager path is fixed and verified coherent over ≥48 windows at 4k+MIN_CTX=2048, **re-validate at the real 32k** (`GLM_DSA_GATHER_MIN_CTX=32768 --lengths 32768`, the original repro) — that is the actual success gate.
5. **Regression-check 16k** (`GLM_DSA_GATHER_MIN_CTX=32768 --lengths 16384`, dense TV verify) is still coherent — confirms the dense-only TV-graph gate did not break the working 16k path.

## Success criteria (unchanged from prior handover)

- 32k TV-extend run completes with **no device-side assert**, coherent generation (no repeats/NULs, `max_run=1`, reasonable `unique=`), over a real multi-window decode (`n_meas 48`).
- MTP decode tok/s beats the non-MTP sparse baseline at 32k (≈25.7–26.0 tok/s). draft-only-verify does not (24.01); a working seqlen>1 sparse verify amortizing one target forward over multiple drafts should.
- Acceptance sane (16k dense TV-extend got acc ≈0.43–0.65).
- 16k dense TV verify still works (no regression).

## Notes / guardrails

- **GPU topology note:** the rig now shows 8 GPUs in nvidia-smi (indices 0,6 = PRO 6000 Blackwell; 7 = 5090; 2 = 4090; 1,3,4,5 = 3090s). The handover mask `CUDA_VISIBLE_DEVICES=0,6,7,2,1` still maps correctly (cuda:0/1 SM120, cuda:2 5090 SM120, cuda:3 4090, cuda:4 3090). All GPUs were free this session.
- **Do not** revert the unrelated dirty topology-study work in the tree (`GLM/experiment_result.md` topology entries, `exllamav3/conversion/allocation.py`, untracked `GLM/*_3bpw_*` / `GLM/logs/*`) — belongs to a parallel session.
- The dense-only TV-graph gate in `model_ls.py` is this session's only source edit; it is uncommitted and correct-but-insufficient.
- Decode numbers are run-to-run variable (GLM target prefill atomic-MoE nondeterminism). Use coherent-generation + multi-window survival as the gate, not a single window.
- The `GLM_MTP_PREFILL_PIPELINE=1` prefill fix (commit `2887e49`) is independent and promoted; leave it on.
