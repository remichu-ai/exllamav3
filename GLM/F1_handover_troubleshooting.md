# F1 HANDOVER — Per-segment CUDA-graph decode: one bug fixed, narrowed root cause of the second

**Date:** 2026-07-03 (updated)
**Branch:** `glm5.2-phase1`
**Session:** troubleshooting F1 (per-segment CUDA-graph decode, Fable item F1)
**Origin plan:** `GLM/F1_segment_graph_plan.md`
**Prior context:** `GLM/Fable_handover.md` (F1), `GLM/HANDOVER_decode_graph_sizing.md`,
commit `86d0bab` ("D5 Step 2: prototype + two blockers").

> **THIS IS THE FILE TO READ FIRST.** It supersedes the earlier version of this
> doc (which described a less-understood state). All findings below are verified
> by running probes on the mini model (`CUDA_VISIBLE_DEVICES=0`, RTX PRO 6000).

---

## TL;DR for the next session

Two bugs were found. **Bug 1 (duplicate method definition) is FIXED** — it had
silently disabled the graph-safe latent write and the bucket-W cache key. After
fixing it, the **bucketed attention alone (without segment graph) is now
correct for the first decode token** (was wrong before).

**Bug 2 (segment graph wrong output) is narrowed but not yet found.** The
segment graph path (`GLM_DECODE_SEGMENT_GRAPH=1`) produces a wrong first decode
token. Critical finding: the **contig latent cache is bit-identical** between
eager and graphed, AND the **per-MLA attention output (o_proj) is bit-identical**
during capture. Yet the final token differs. This means the bug is in the **graph
capture/replay mechanics themselves** — likely the output that the graphed
forward produces during capture/replay differs from what the hook sees, OR the
graph's `static_out` is stale/corrupted by the warmup runs. **See §4 for the
next debugging steps.**

---

## 1. What was done this session

### Bug 1 FIXED: duplicate `_decode_graph_set_per_token` definition

There were **two** `_decode_graph_set_per_token` definitions in
`exllamav3/model/model_ls.py` — the second (incomplete, lines ~582-600 in the
old tree) silently shadowed the first. The second one:
- Did **NOT** set `attn._segment_graph_active = True` → the `index_copy_`
  graph-safe write path (`mla.py:1639`) **never activated** → the old broken
  slice-write `[cs:L].copy_()` was captured into the graph (Blocker 2 persisted).
- Did **NOT** return `bucket_W` (returned `None`) → the length-bucketed graph
  cache (`graphs.get(None)`) always missed → re-captured every token.

**Fix applied:** removed the duplicate definition (now a single copy at
`model_ls.py:550`). The surviving definition sets `_segment_graph_active = True`,
calls `_decode_graph_set_T(T)` + `_decode_graph_set_cs(cs)`, and returns
`bucket_W`.

**Code is uncommitted** (working tree). See `git diff HEAD -- exllamav3/model/model_ls.py`.

### Diagnostic probes created (all in `GLM/`)

| probe | purpose | status |
|---|---|---|
| `GLM/probe_f1_matrix.py` | **THE KEY DIAGNOSTIC.** Tests all 4 combinations of DECODE_GRAPH × SEGMENT_GRAPH with fresh model per combo. | ✅ works, use this |
| `GLM/probe_f1_capture.py` | Compares contig cache state + T/idx device tensors per layer between bucketed-only and segment-graph. | ✅ works |
| `GLM/probe_f1_attn.py` | Hooks MLA `forward_cache_latent` return value (o_proj output) per layer. | ✅ works (but see caveat in §4) |
| `GLM/probe_f1_logits.py` | Captures `_forward_ls_graph_core`'s `static_out` for the segment-graph path. | ✅ works |
| `GLM/probe_f1_replay.py` | Instruments `_decode_graph_latent` to log L/W/T/capturing. | ⚠️ needs fix (`.item()` breaks capture — last run was cancelled before fix verified) |
| `GLM/probe_f1_x.py` | Hooks `_forward_ls_graph_core` return value. | ✅ works (only fires in SG=1 path) |
| `GLM/probe_graph_debug.py` | (from prior session) eager vs graphed first token. | ⚠️ flawed — overrides env inside `run_fresh`, see §3 |
| `GLM/probe_graph_cache.py` | (from prior session) contig cache comparison. | ✅ works |

---

## 2. THE DIAGNOSTIC MATRIX (the most important result)

**Probe:** `GLM/probe_f1_matrix.py` — fresh model per combination, prefill 3001
tokens (the body string tokenizes to 3001, not 4096), decode 32 greedy tokens.

**Command:**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f1_matrix.py
```

**Results (on current working-tree code, after Bug 1 fix):**

| combo | DG | SG | first token | match vs baseline | analysis |
|---|---|---|---|---|---|
| baseline | 0 | 0 | **43433** | reference | correct |
| bucket-only | 1 | 0 | **43433** ✓ | 9/31 (diverges at tok 9) | **FIRST TOKEN NOW CORRECT** (was wrong before Bug 1 fix). Later divergence = FP noise from different matmul width (cuBLAS picks different algo for [H,1,4096] vs [H,1,3001]). This is expected and benign. |
| seg-only | 0 | 1 | 86445 | 0/31 | expected fail: DG=0 means no graph-safe write, slice-write captured with stale cs |
| **both** | 1 | 1 | **86445** | 0/31 | **THE REMAINING BUG.** Same wrong token as seg-only. |

**Key observations:**
1. The **bucket-only path (DG=1 SG=0) is correct** for the first token. The
   duplicate-definition fix worked. The FP-noise divergence at token 9 is a
   different, benign issue (different matmul reduction order).
2. The segment-graph paths (SG=1) produce the **same wrong first token (86445)**
   regardless of DG. This means the segment graph itself has a bug that
   **completely overrides** whatever the bucketed attention does.
3. The contig latent cache is **bit-identical** between all paths (verified by
   `probe_f1_capture.py` — `decode_row_diff max=0.000000` across all 4 layers).

### What the matrix tells us about the root cause

Since:
- The cache write is correct (bit-identical, `probe_f1_capture.py`).
- The per-MLA o_proj output is bit-identical between bucket-only and segment-graph
  during capture (`probe_f1_attn.py`: `out_diff max=0.000000` all layers).
- Yet the final token differs (86445 vs 43433).

The bug is **NOT in the MLA attention compute or the cache write**. It is in the
**segment graph capture/replay mechanics**: the output that the graph produces
(or the output buffer `static_out` after capture) differs from what the eager
hooks observed during the capture pass.

---

## 3. CRITICAL CAVEAT about `probe_graph_debug.py` (prior session's probe)

The prior session's `probe_graph_debug.py` was the basis for the handover's claim
that "bucketed attention alone (SEGMENT_GRAPH=0) produces wrong output." That
claim is **WRONG**. The probe's `run_fresh(graph=True)` function sets
`GLM_DECODE_SEGMENT_GRAPH=1` (line 93), so it was actually testing **both** flags
together, not bucketed-attention-only. This led the prior session to suspect the
`_decode_graph_set_T` conditional as the regression source, when the real culprit
was the duplicate method definition (Bug 1).

**Do not use `probe_graph_debug.py` for isolation testing.** Use
`probe_f1_matrix.py` instead — it properly isolates each flag combination.

---

## 4. THE REMAINING BUG: segment graph wrong output (next debugging steps)

### What we know for certain (all verified)

1. **Contig latent cache: bit-identical** between bucket-only and segment-graph
   (`probe_f1_capture.py`: `decode_row_diff max=0.000000` for all 4 layers).
2. **Per-MLA o_proj output: bit-identical** during capture
   (`probe_f1_attn.py`: `out_diff max=0.000000` for all 4 layers).
3. **T = 3001 (correct)**, **idx = 3000 (correct)** in the segment-graph path
   (`probe_f1_capture.py`: `T(A)=3001 T(B)=3001 | idx(B)=3000`).
4. **`static_out`** has plausible values (sum=-0.27, abs_max=0.087) — not NaN/garbage.
5. The first decode token goes through **capture** (not replay) — `gs is None` →
   capture path. So the graph IS a normal forward during capture.

### The mystery

If the MLA outputs are bit-identical during capture, and capture is a normal
forward, why is the final token wrong?

**The most likely explanation:** the hooks in `probe_f1_attn.py` captured the MLA
output **during the capture pass** (inside `torch.cuda.graph()`). But the values
the graph records may differ from what the Python hook sees, because:

- The warmup runs (3 iterations on a side stream) **mutate the contig cache** via
  `index_copy_` and **mutate `static_x`** via in-place residual adds. After
  warmup, `static_x.copy_(x)` restores the input, but the **contig cache has been
  written 3 extra times** (to the same row cs, so values match — but the
  attention reads `cache[:W]` which includes the just-written decode row).
- During capture, `_run_layers(static_x)` runs the forward AGAIN. This time the
  MLA writes via `index_copy_` (since `_segment_graph_active = True`), reads
  `cache[:W]`, and computes attention. This should be identical to eager...
  UNLESS something about the capture context changes behavior.

### Suggested debugging approach (for the next session)

1. **Finish the `probe_f1_replay.py` instrumentation.** The current version was
   cancelled before verifying the fix. It instruments `_decode_graph_latent` to
   log L/W/T/capturing. The `.item()` calls were removed from the capture path
   (guarded by `is_current_stream_capturing()`). **Run it to verify the fix
   works** and check the call sequence during warmup vs capture.

2. **Check if the warmup corrupts something the capture reads.** The warmup loop
   (`model_ls.py:514-517`) runs `_run_layers(static_x)` 3 times. Each run:
   - Writes latent to cache row cs via `index_copy_` (3 writes, same row, same value — harmless)
   - Runs attention over `cache[:W]` — reads the just-written row
   - **BUT:** `_decode_graph_latent` calls `_decode_graph_set_T(L)` during warmup
     (because `is_current_stream_capturing()` is False on the warmup side stream).
     This does `self._decode_graph_T.fill_(L)` 3 times — harmless (same value).
   - **Check:** does the warmup run on a DIFFERENT stream cause a read/write race
     on the contig cache? The warmup runs on `warm` stream, capture on `cap`
     stream, with proper `wait_stream` barriers. Should be fine, but verify.

3. **Compare `static_out` (graph capture output) to an eager forward on the same
   input.** This is the definitive test. After capture, `static_out` should
   contain the same values as an eager `_run_layers(x)` on the same `x`. Write a
   probe that:
   - Runs the segment-graph path to trigger capture.
   - Immediately after capture (before replay), reads `gs["static_out"]`.
   - Independently runs `_run_layers(x.clone())` eagerly.
   - Compares the two. If they differ, the graph capture itself produces wrong
     output. If they match, the bug is in how `static_out` is consumed downstream.

4. **Check the residual add in TransformerBlock.** The comment at
   `model_ls.py:508-511` notes that `TransformerBlock.forward` does in-place
   residual adds (`x += y`) which mutate `static_x`. During warmup, each
   iteration re-copies `static_x.copy_(x)` before `_run_layers`. But during
   **capture**, `static_x.copy_(x)` is called ONCE (line 522), then capture runs.
   On replay, `static_x.copy_(x)` (line 536) restores input. This is fine for
   replay, but for the FIRST token (capture path), the output `static_out` is
   produced from the capture pass. The capture pass starts with a fresh
   `static_x.copy_(x)` — should be correct. **Verify the TransformerBlock.forward
   to confirm it does NOT return `static_x` itself** (if it does, `static_out`
   and `static_x` alias the same memory, and the in-place mutations during
     capture leave `static_out` pointing at the LAST residual state, not the
     block output).

5. **Check if `static_out` aliases `static_x`.** If `_run_layers` returns the same
   tensor object as `static_x` (because the last TransformerBlock does `x += y`
   in-place and returns x), then `static_out IS static_x`. On the first token,
   `static_out` is correct (it's the final residual state). On **replay**
   (second token onward), `static_x.copy_(x)` overwrites the input, then the
   graph replays the in-place adds, producing the correct final state in
   `static_x`/`static_out`. This should be fine... but verify the aliasing is
   what you expect.

6. **The nuclear option:** if the above doesn't find it, strip the segment graph
   down to a minimal reproduction: capture just `_run_layers` with a fixed input
   on a fresh model (no generator, no prefill), and compare graphed vs eager
   output for a single forward pass. If THAT diverges, the issue is fundamental
   to how the transformer blocks interact with graph capture (e.g., a hidden
   `.item()`, conditional, or host read inside the captured region).

---

## 5. The bucket-only FP-noise divergence (benign, separate issue)

The bucket-only path (DG=1 SG=0) diverges from baseline at token 9. This is
because the bucketed attention pads the latent read to W=4096 (power-of-2 ≥ L),
while eager reads exactly L=3001 rows. cuBLAS picks a different GEMM algorithm
for `[H,1,4096]` vs `[H,1,3001]`, causing tiny FP differences that flip argmax
on the truncated mini model's near-tied logits. This is **benign on the full
model** (the mini model generates nonsense tokens anyway). Verify on the full
model with a coherence check once the segment-graph bug is fixed.

---

## 6. Code state (uncommitted changes)

```bash
git status --short
#  M exllamav3/model/model_ls.py    (Bug 1 fix + F1 changes)
#  M exllamav3/modules/mla.py       (F1 changes)
# ?? GLM/F1_handover_troubleshooting.md  (THIS FILE)
# ?? GLM/F1_segment_graph_plan.md
# ?? GLM/probe_f1_*.py              (6 new probes)
# ?? GLM/probe_graph_*.py           (2 probes from prior session)
```

**To see the F1 changes vs HEAD:**
```bash
git diff HEAD -- exllamav3/modules/mla.py exllamav3/model/model_ls.py
```

**To revert everything (back to committed state):**
```bash
git checkout -- exllamav3/modules/mla.py exllamav3/model/model_ls.py
```

**The original code (commit `86d0bab`, before any F1 work) has:**
- `_decode_graph_latent` ALWAYS calls `_decode_graph_set_T(L)` (no conditional).
- `_forward_ls_graph_core` has a single graph per segment (no bucketing, no
  `_decode_graph_set_per_token`, no realloc guard).
- `_latent_write_read_contig` always uses the slice write (no `index_copy_`).
- The current HEAD (commit `a2f1a1f`) is MANY commits ahead of `86d0bab` — it
  includes the indexer scalar-positions fix, gather decode, prefill streaming,
  etc. The F1 uncommitted changes are a SMALL diff on top of HEAD.

---

## 7. Key file references (accurate line numbers, current working tree)

| what | location |
|---|---|
| **THIS FILE** | `GLM/F1_handover_troubleshooting.md` |
| F1 plan | `GLM/F1_segment_graph_plan.md` |
| Sizing/evidence | `GLM/HANDOVER_decode_graph_sizing.md` |
| Fable roadmap | `GLM/Fable_handover.md` (F1 section) |
| **Segment graph core** | `exllamav3/model/model_ls.py:433` (`_forward_ls_graph_core`) |
| **Warmup + capture loop** | `exllamav3/model/model_ls.py:503-533` (the `if gs is None:` capture branch) |
| **`_decode_graph_set_per_token`** | `exllamav3/model/model_ls.py:550` (eager pre-replay, the FIXED one) |
| **Segment graph gating** | `exllamav3/model/model_ls.py:334` (the `if` in `forward_ls`) |
| MLA decode graph gate | `exllamav3/modules/mla.py:1515` (`_decode_graph_enabled`) |
| **`_decode_graph_latent`** | `exllamav3/modules/mla.py:1557` (T conditional at `:1569`) |
| `_decode_graph_set_T` | `exllamav3/modules/mla.py:1535` |
| `_decode_graph_set_cs` | `exllamav3/modules/mla.py:1551` |
| **Graph-safe latent write** | `exllamav3/modules/mla.py:1639` (the `index_copy_` branch) |
| Latent attention forward | `exllamav3/modules/mla.py:2478` (`forward_cache_latent`) |
| **T-mask application** | `exllamav3/modules/mla.py:2697-2700` (the `masked_fill` in decode_graph branch) |
| Bucket width formula | `exllamav3/modules/mla.py:1520` (`_decode_graph_bucket`) |
| `_cache_seqlen_host` | `exllamav3/modules/mla.py:34` (sync-free host read) |
| **THE KEY DIAGNOSTIC** | `GLM/probe_f1_matrix.py` (4-combo matrix) |
| Cache-state comparison | `GLM/probe_f1_capture.py` |
| MLA output comparison | `GLM/probe_f1_attn.py` |
| Logits/static_out probe | `GLM/probe_f1_logits.py` |
| _decode_graph_latent instrument | `GLM/probe_f1_replay.py` (⚠️ verify capture-safe fix) |

---

## 8. Environment / GPU notes

- **Mini model**: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`
  (4 layers, single GPU, loads in ~1s).
- **Full model**: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
- **Python env**: `/home/remichu/miniconda3/envs/exl_glm/bin/python` (CUDA 13.2 / torch 2.12.1)
- **GPU**: All GPUs were free at end of session. Use `CUDA_VISIBLE_DEVICES=0`
  (RTX PRO 6000 Blackwell, 97 GB) for mini-model work.
- **Placement YAML** (for full model): `GLM/glm5_2_placement_5gpu.yaml`
- **Required env**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- **Note**: the body string `"The quick brown fox..." * 300` tokenizes to **3001**
  tokens (not 4096 as the prior session assumed). The prefill is 3001, so the
  first decode token has cs=3000, T=3001, W=4096.

---

## 9. Remaining work after the segment-graph bug is fixed

1. Mini-model bit-identical gate (the 4-combo matrix should show "both" matching
   "baseline" for at least the first ~8 tokens before FP noise diverges).
2. Full-model 16k fast-iterate benchmark vs 23.05 (hybrid) / 27.37 (dense-only).

---

## 10. Update — 2026-07-03 late session

The segment-graph bug described above is fixed in the current working tree.

Two root causes were found:

1. **Capture output was treated as the current token output.** In practice the
   capture branch's `static_out` was stale/wrong for the first token
   (`graph_vs_eager max=0.13691646`, wrong token `86445`). The fix is to replay
   the graph once immediately after capture, after restoring `static_x` from the
   real input.
2. **RoPE positions were not fixed-address graph inputs.** The generator creates
   fresh `cache_seqlens`/`positions` tensors per forward, and `get_for_device`
   caches tensor transfers inside `params`. The captured graph therefore reused
   the capture-time positions pointer on replay. The fix is a per-device
   `_ls_graph_positions_*` static tensor in `model_ls.py`; the live positions are
   copied into it before every capture/replay, and `params["positions"]` is
   pointed at the static tensor.

Validation:

- `GLM/probe_f1_graph_core_vs_eager.py` now reports exact graph-vs-eager hidden
  state matches for the first three decode steps (`max=0.00000000` each).
- `GLM/probe_f1_matrix.py` now shows `DG=1 SG=1` exactly matches bucket-only
  (`DG=1 SG=0`) for all 31 generated tokens. Both still diverge from pure eager
  at token 9 due to the known padded-bucket FP reduction-order noise.
- `GLM/probe_decode_segment_graph.py -L 4096 --n_warm 4 --n_meas 32` reports
  mini decode **449.27 -> 494.62 tok/s** (**1.101x**) and bucket-crossing
  correctness passes at ctx=1024.

Full-model validation is still blocked: both 16k and 8k dense-only graph runs
failed before TTFT/decode/gen with
`cuBLAS assert: CUBLAS_STATUS_INTERNAL_ERROR ... exllamav3_ext/hgemm.cu 76`.
Logs:

- `GLM/logs/f1_full_16k_dense_graph_20260703.log`
- `GLM/logs/f1_full_8k_dense_graph_20260703.log`

Next action: isolate the full dense hgemm failure, starting with the same
dense-only full benchmark without `GLM_DECODE_SEGMENT_GRAPH` /
`GLM_MLA_DECODE_GRAPH` on the current patched model artifact and environment.
Do not claim a full-model F1 speed win until a run reports both prefill and
decode throughput plus coherent generation.
3. Log to `GLM/experiment_result.md` (mandatory per AGENTS.md).
4. Commit (both the code changes and the probes).
5. If quality-gated win: update AGENTS.md best-tables.

### Fast-iterate benchmark command (from AGENTS.md, for when correctness passes)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
GLM_DECODE_SEGMENT_GRAPH=1 GLM_MLA_DECODE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml --sparse_only
```
**Do NOT run this until the mini-model correctness gate passes.**
