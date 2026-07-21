# Upstream `origin/dev` Impact Analysis for GLM-5.2 (2026-07-15 batch)

**Date:** 2026-07-15
**Author:** analysis by the pi assistant (grounded in an actual non-destructive test merge, not speculation)
**Purpose:** Permanent record so the next session can execute the sync without re-deriving it. Decides how to adopt the
newest `turboderp-org/exllamav3` `origin/dev` changes into the GLM-5.2 branch. Supersedes nothing in
`UPSTREAM_DEV_ANALYSIS_2026-07-09.md`; this is a **new batch** with a different character (TP infra, not forked
GEMV/MoE kernels) — read both.

---

## TL;DR / Decision

This batch is **more merge-worthy than the 2026-07-09 batch.** The 07-09 batch was GEMV/MoE/attn kernels we had
already forked (so a merge was a high-risk kernel reconciliation). This batch is dominated by **TP (tensor-parallel)
infrastructure that we actively use and that upstream made faster + more correct**, plus a clean sampler fix.
Most of the wins are net-new for us.

**Still: no blanket merge.** Reasons it must be a guided merge, not `git merge` + auto-resolve:

1. **We deleted the upstream attention backend** (`bc_attn.py`, `libtorch/attention.{cpp,h}`, `attention_bc.h`) —
   these produce 4 *modify/delete* conflicts. We keep the deletion (verified safe; see §3).
2. **Two TP files and the generator are heavily customized on both sides** — but the changes are
   **complementary, not mutually exclusive**: we want *both* our PP/TP-boundary features *and* upstream's latency
   wins. Resolution is "union", not "pick one".
3. **One correctness fix of ours would be silently lost** in a blind merge: the fp32→bf16 **round-to-nearest-even**
   pack helper in `all_reduce_cpu.cu`. Upstream's rewritten file still uses round-half-up (see §5 + PR note).

**Recommended path:** a real `git merge origin/dev` (NOT rebase — we are 1029 commits ahead; rebase is impractical
and would rewrite history), resolving 9 conflicts as specified in §6.

### Quick decision table

| Category | Decision |
|---|---|
| TP latency & correctness (spin-recv, no-fwd-barrier, all-reduce elasticity, F16C, ForkingPickle, pg_gather race fix) | ✅ **ADOPT** — highest value; we use TP heavily (F7 tensor_p, TP2-beat-layer-split) |
| Sampler gumbel clamp (`3291708`) | ✅ **ADOPT** — clean correctness fix, no conflict |
| Dynamic draft window (`e22b90e`, experimental) | 🟡 **EVALUATE** — could interact with our MTP path; A/B only; do NOT chase (MTP is a current NO-GO speed track) |
| bc_attn / Trinity Nano attn BC/graph (`ccd5626`, `550ca42`) | ❌ **SKIP** — we deleted bc_attn; dead for us |
| recurrent ngram / banned_strings / single-token checkpoint | ❌ **SKIP** — GLM/MiniMax-M3 are not recurrent |
| chat history, legacy-quant workaround, example/eval tweaks, v1.0.0 bump | ❌ **SKIP** (but they merge clean, so free) |

---

## 1. Scope of the upstream changes

- **Remote:** `origin` = `https://github.com/turboderp-org/exllamav3.git` (upstream)
- **Merge base:** `36d5b69` (2026-06-14 18:56 +0200)
- **Our HEAD at analysis time:** `0fd16a9` ("Add EXL3 dual-row M=2 scalar GEMV kernel"), branch `glm5.2-mtp-allocator-fix`
- **New tip:** `3291708`
- **New commits:** **24**, +1,677 / −438 lines across **45 files**
- **Divergence:** we are **1029 commits ahead**; upstream is **24 ahead**. A fast-forward is impossible.

### Commit list (newest first)

| SHA | Theme | Summary |
|-----|-------|---------|
| `3291708` | sampler | Clamp `curand_uniform()` output to prevent gumbel noise input of exactly 1.0 (sampling correctness) |
| `7a16d87` | TP | Fix another ForkingPickle regression |
| `c61337b` | TP | Native all-reduce elasticity + slice across threadblocks + multiple CPU accumulator threads + bigger block size |
| `ad5cbba` | TP | Fix ForkingPickle regression for recurrent models |
| `7c00e72` | TP | Document new env variables (`doc/env_vars.md`) |
| `63cf596` | TP | Worker spin-recv between tokens + ForkingPickler param broadcast + drain trailing acks + skip redundant forward barrier |
| `e0d0391` | TP | F16C support for CPU all-reduce |
| `ccd5626` | TP/attn | Update attn BC/graph eligibility check (touches bc_attn — **we deleted it**) |
| `74d2f4c` | TP | Debug instrumentation |
| `f3c8d5f` | misc | Work around torch bug affecting very old legacy quants |
| `e22b90e` | generator | Dynamic draft window (experimental) |
| `3ea966a` | eval | Update spec_decode eval |
| `cf4359a` | generator | Enable banned_strings for recurrent models |
| `f322077` | example | chat.py: prompt history |
| `dee9ed5` | config | model_init: standard ngram config + correct max_history for cache when ngram enabled |
| `230f909` | example | Update banned_strings example |
| `568bc47` | merge | Merge remote-tracking branch 'origin/dev' into dev |
| `644dd0e` | TP | Device-side pointer aliases for shared/pinned buffers (WSL2/Windows fix; no-op on Linux) |
| `56e0b84` | TP | Missing `__syncthreads()` before updating counter in `pg_gather_kernel` (race fix) |
| `783bfa7` | TP | Missing `__syncthreads()` before updating counter in `pg_gather_kernel` |
| `b5c7dc6` | generator | Fix recurrent checkpoint edge case when prompt is a single token |
| `514e1f5` | eval | compare_q.py typo |
| `7a76c30` | release | Bump to v1.0.0 |
| `550ca42` | attn | Trinity Nano: enable attn BC/graph for unquantized g_proj |

---

## 2. Test-merge result (run in a throwaway worktree at HEAD `0fd16a9`)

`git merge origin/dev` produced **9 conflicts**. Everything else auto-merged.

### Conflict inventory

| File | Kind | Hunks | Resolution |
|---|---|---|---|
| `exllamav3/modules/attention_fn/bc_attn.py` | modify/delete | — | **keep deletion** (`git rm`) |
| `exllamav3/exllamav3_ext/libtorch/attention.cpp` | modify/delete | — | **keep deletion** (`git rm`) |
| `exllamav3/exllamav3_ext/libtorch/attention.h` | modify/delete | — | **keep deletion** (`git rm`) |
| `exllamav3/exllamav3_ext/libtorch/attention_bc.h` | modify/delete | — | **keep deletion** (`git rm`) |
| `exllamav3/modules/sliding_attn.py` | content | 1 | **take theirs** (trivial) |
| `exllamav3/exllamav3_ext/parallel/all_reduce_cpu.cu` | content | 2 | **take theirs + re-apply RNE fix** (§5) |
| `exllamav3/model/model_tp_fn.py` | content | 2 | **union** (§6) |
| `exllamav3/model/model_tp.py` | content | 6 | **union** (§6) |
| `exllamav3/generator/generator.py` | content | 6 | **union** (§6) |

**Auto-merged clean (we modified but no conflict):** `model_tp_backend.py`, `model_tp_fn.py` (partially),
`all_reduce_cpu_avx2.cpp`, `all_reduce_cpu_avx512.cpp`, `modules/gated_delta_net.py`, `modules/quant/exl3.py`,
`modules/short_conv.py`, `model_init.py`, `examples/chat.py`, `examples/chat_console.py`.

**Clean (we never touched — 26 files):** `doc/env_vars.md`, `eval/spec_decode.py`, `eval/compare_q.py`,
`examples/banned_strings.py`, `examples/common.py`, the generator CUDA files (`gumbel.cu`, `sampling_extra.cu`,
`sampling_fused.cu`), most of `parallel/*` (`all_reduce.cu/.cuh`, `barrier.*`, `broadcast.*`, `context.*`,
`gather.*`), `avx2_target.*`, `all_reduce_cpu_avx2.h`, `all_reduce_cpu_avx512.h`, `ptx.cuh`, `sam.cpp`,
`model_tp_cuda.py`, `version.py`.

---

## 3. The modify/delete conflicts — why we keep the deletion

We deleted the upstream attention backend. Verified safe:

- The **only** remaining reference in our tree is a **comment** in `exllamav3/modules/attention_fn/triton_paged.py:41`
  (`# bc_attn still bakes ...`) — not an import.
- No GLM code (latent MLA + b12x + DSA gather) or MiniMax-M3 code (sparse attention) imports `bc_attn`.
  Confirmed by full `grep` of `exllamav3/` and `architecture/`.

**Consequence:** upstream commits `ccd5626` (attn BC/graph eligibility) and `550ca42` (Trinity Nano BC/graph) become
**dead / no-op** for us. Acceptable — those target standard paged-attention serving on other architectures, not our
MLA/DSA stack. We continue to diverge on the attention backend. (See the 2026-07-10 addendum in
`UPSTREAM_DEV_ANALYSIS_2026-07-09.md`: GLM production hot paths do not route through the generic paged-attn dispatch.)

**Action:** `git rm` all four files when resolving the merge.

---

## 4. The TP wins — why this batch matters for us

We use tensor parallelism heavily (F7 tensor_p production placement; the `PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13`
work; `model_tp*` customization). Upstream's TP work in this batch is almost entirely **net-new for us**:

- **`63cf596` — worker spin-recv + ForkingPickler broadcast + ack drain + skip fwd barrier.** Cuts per-token TP
  overhead directly. Adds env knobs `EXL3_TP_SPIN_RECV` (ms) and `EXL3_TP_NO_FWD_BARRIER`. These are the headline
  decode-latency wins.
- **`c61337b` — native all-reduce elasticity + threadblock slicing + multi CPU accumulator + bigger block.** Throughput
  on the all-reduce itself.
- **`e0d0391` — F16C CPU all-reduce.** Faster CPU-side reduce half-precision path.
- **`56e0b84` / `783bfa7` — `pg_gather_kernel` race fix** (missing `__syncthreads()` before counter update). This is a
  **correctness fix** and comes in **clean** (we did not touch `gather.cu`).
- **`644dd0e` — device-side pointer aliases** for shared/pinned buffers. No-op on Linux; fixes WSL2/Windows. Harmless.
- **`7a16d87` / `ad5cbba` — ForkingPickle regressions.** Correctness; clean.
- **`7c00e72` — env-var docs** (`doc/env_vars.md`, clean file).

These are complementary to our PP/TP-boundary work (return-worker / `return_hidden` hybrid pipeline-parallel
handoff), so resolution is **union**, not either-or.

---

## 5. ⚠️ CRITICAL — `all_reduce_cpu.cu` RNE fix must be re-applied (PR candidate)

### The divergence

Upstream's GPU-side fp32→bf16 wire pack (still live on `origin/dev`, lines ~161-166 and ~194-198) does:

```cpp
// comment: "Round FP32 -> BF16 to nearest (see cooperative kernel)"
((v.y + 0x8000u) & 0xffff0000u) | ((v.x + 0x8000u) >> 16),
((v.w + 0x8000u) & 0xffff0000u) | ((v.z + 0x8000u) >> 16)
```

That `+0x8000`-then-truncate is **round-half-up** (on a tie it rounds away from zero), **not** round-to-nearest-even.
So the code's own comment ("to nearest") is inaccurate, and it deviates from:

- **IEEE 754 default** rounding (round-to-nearest-even),
- **CUDA's own** `__float2bfloat16()` / `__float2bfloat16_rn()` (both RNE), and
- the new **AVX-512 BF16** intrinsics on the CPU path (`_mm256_cvtne2ps_pbh` etc. are RNE) — upstream is even
  internally inconsistent: the same all-reduce rounds differently on the GPU pack path vs the CPU AVX path.

### Our fix (currently in the branch, would be lost in a blind merge)

```cpp
__device__ __forceinline__ uint32_t fp32_bits_to_bf16_rne(uint32_t bits)
{
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
```

applied at the two fp32→bf16 pack sites (float path + half path), with the comment corrected to "Round FP32 -> BF16
to nearest-even".

### Honest impact assessment (do NOT overstate)

- Divergence only occurs on **exact ties** (discarded bits exactly `0x8000`: guard bit set, all 15 sticky bits zero).
  For any non-tie value, round-half-up and RNE give the **identical** result. Ties are relatively rare.
- Worst case is still **≤ 0.5 ULP** — the same as RNE. The difference is only the *direction* of the bias on ties,
  accumulated statistically.
- This is a **deliberately lossy** path (bf16 wire compression of all-reduce partials); the rounding-mode bias is a
  second-order effect on top of an already-lossy reduction.
- The "compounds in recurrent scans" rationale is **upstream's concern** (they support GatedDeltaNet/Mamba-style
  recurrent models), **not ours** — GLM (MLA) and MiniMax-M3 are not recurrent. Do not claim a measurable GLM
  quality/throughput win without an A/B.

### Resolution on merge

Take upstream's rewritten `all_reduce_cpu.cu` wholesale (the 418/226 rewrite: F16C, multi-accumulator, elasticity),
then **re-apply the RNE helper + the two pack-site substitutions** onto their new `arc_wire_send` helper and the
cooperative kernel's float path. Also fix the trivial arg addition: upstream adds `wire_dtype` to
`push_reduce_job(...)` at ~line 470 — pass it through. **A blind `git merge` silently reverts us to round-half-up.**

### PR candidate (consider raising upstream)

This is a clean, defensible upstream contribution:

- **One-liner** helper + two call-site substitutions; no API change, no perf cost.
- **Correctness rationale:** matches IEEE 754 round-to-nearest-even and CUDA's native `__float2bfloat16`; eliminates
  a systematic upward bias on exact ties; makes the GPU pack path consistent with the CPU AVX-512 BF16 path
  (already RNE). Fixes the misleading "to nearest" comment.
- **Zero downside:** round-half-up is never *better* than RNE here — only different on ties.
- The bias is most defensible for upstream's **recurrent** model users (GatedDeltaNet etc.), where tie-bias can drift
  over many scan steps.

> **NOTE: consider raising this as a PR to `turboderp-org/exllamav3`.** Suggested scope: just the
> `fp32_bits_to_bf16_rne` helper + the two pack-site fixes in `all_reduce_cpu.cu` + the corrected comment. Keep the PR
> tightly scoped to the rounding fix (no GLM-specific changes). Decide and file **after** the merge is verified and
> committed, so the exact diff is known. Title suggestion: *"all_reduce_cpu: round fp32→bf16 to nearest-even to match
> IEEE 754 / CUDA-native / AVX-512 path"*.

---

## 6. Conflict resolution guide (per file)

### 6a. modify/delete (4 files) — `git rm`

```
exllamav3/modules/attention_fn/bc_attn.py
exllamav3/exllamav3_ext/libtorch/attention.cpp
exllamav3/exllamav3_ext/libtorch/attention.h
exllamav3/exllamav3_ext/libtorch/attention_bc.h
```

### 6b. `modules/sliding_attn.py` (1 hunk, trivial)

Upstream added two class attributes to `SWAState`: `exported = False` and `guaranteed_rollback = PAGE_SIZE`.
We have nothing there. `git checkout --theirs`.

### 6c. `exllamav3_ext/parallel/all_reduce_cpu.cu` (2 hunks)

- Hunk 1 (~line 370-445): take upstream's version, then **re-apply the RNE helper and the two pack-site fixes** (§5).
- Hunk 2 (~line 470): trivial — add `wire_dtype` arg to the `push_reduce_job(...)` call.

### 6d. `model/model_tp_fn.py` (2 hunks) — UNION

- Keep our: `is_output_worker = device == output_device`, `master = is_output_worker`, the `return_producer` /
  `return_init` handshake, the `return_hidden` docstring, and the `_glm_dsa_topk` param in the passthrough list.
- Add upstream's: `spin_recv_s = float(os.environ.get("EXL3_TP_SPIN_RECV", "0")) / 1e3`, the spin-recv poll loop in
  the dispatch `while True:` (before `conn.recv()`), the `_no_fwd_barrier` guard around `backend.fwd_barrier()`
  (`EXL3_TP_NO_FWD_BARRIER`), and their `recurrent_slots` / `inv_freq` params in the passthrough list.

These are complementary: ours = PP/TP boundary return path; theirs = per-token latency. We want both.

### 6e. `model/model_tp.py` (6 hunks) — UNION

Conflict regions at lines 68, 206, 269, 681, 731, 780. Combine our TP2-beat-layer-split / segment-topology logic with
upstream's ForkingPickle broadcast + native all-reduce elasticity wiring. Resolve per-hunk, keeping both feature sets.
This is the most labor-intensive file; expect to read each hunk.

### 6f. `generator/generator.py` (6 hunks) — UNION

Conflict regions at lines 45, 97, 1625, 1688, 1821, 1870. Combine our concurrent-serving / MTP draft-only-verify /
host-RAM-cache-reporting work with upstream's:

- **Dynamic draft window** (`e22b90e`, experimental) — ⚠️ can interact with our bespoke `iterate_mtp_draft_only_verify_gen`.
  Gate any adoption behind a 16k sparse A/B vs the production bar. **Do NOT chase MTP speed** — per AGENTS.md it is a
  current NO-GO speed track (Phase C/D closed 2026-07-12; adaptive depth closed 2026-07-13).
- Pinned staging buffers for inference params.
- Recurrent `banned_strings` (n/a to GLM; just don't break it).

---

## 7. Recommended execution plan (priority order)

> **Pre-req:** the working tree is dirty (8 modified `GLM/*.md`, untracked `GLM/PLAN_*` / `GLM/RECOMMENDATION_*` /
> `GLM/bench_dense_gateup_dual.py`, and a new `DSV4/` folder). **Commit or stash these first** so the merge is isolated
> and the diff is reviewable.

1. **Commit/stash the dirty GLM docs + `DSV4/`** (do not lose WIP).
2. **`git merge origin/dev`** (not rebase). Expect the 9 conflicts from §2.
3. **Resolve in this order** (easiest → hardest):
   1. `git rm` the 4 modify/delete files.
   2. `sliding_attn.py` → `git checkout --theirs`.
   3. `all_reduce_cpu.cu` → take theirs, re-apply RNE helper + 2 pack fixes + `wire_dtype` arg (§5).
   4. `model_tp_fn.py` → union (§6d).
   5. `model_tp.py` → union, per-hunk (§6e).
   6. `generator.py` → union (§6f); leave dynamic draft window off/un-evaluated unless A/B-gated.
4. **Rebuild the C++ extension** — TP changes touched `all_reduce_cpu*.cu/cpp`, `all_reduce_cpu_avx2.cpp`,
   `all_reduce_cpu_avx512.cpp`, `gather.cu`, `broadcast.*`, `context.*`. Must recompile, not just reload.
5. **Verification gates** (per AGENTS.md):
   - Fast-iterate **16k sparse** (`CUDA_VISIBLE_DEVICES=0,6,7,2,1`, F7 tensor_p). Target to beat: **1399.5 prefill /
     27.29 decode tok/s**. Always report **prefill AND decode**. Gate on coherent generation (`unique=41`).
   - **TP2 smoke**: confirm the new all-reduce / spin-recv / no-fwd-barrier path is stable (no race, no hang). The
     `pg_gather` race fix must not regress.
   - Log every step in `GLM/experiment_result.md`.

6. **After the merge is committed and green:** revisit the `all_reduce_cpu.cu` RNE PR decision (§5).

---

## 8. Why we still do NOT blanket-merge (consistent with 07-09)

- 1029-commits-ahead divergence; the attention backend is deleted on our side (modify/delete conflicts).
- `model_tp.py` / `model_tp_fn.py` / `generator.py` are customized on both sides → guided union, not auto-resolve.
- The RNE correctness fix would be silently lost in a blind merge.
- MTP remains a bespoke local path; upstream's experimental dynamic draft window is not safe to adopt without A/B.

---

## 9. How to reproduce this analysis (do not redo from scratch)

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
git fetch origin dev
git log --oneline 36d5b69..origin/dev          # the 24 new commits
mb=$(git merge-base HEAD origin/dev)           # 36d5b69
git diff --stat $mb origin/dev                 # all 45 upstream-touched files
git diff --stat $mb HEAD                       # our side (huge — 1029 commits)

# files touched by BOTH sides (conflict risk):
comm -12 <(git diff --name-only $mb origin/dev | sort) <(git diff --name-only $mb HEAD | sort)

# non-destructive test merge in a throwaway worktree:
git worktree add -f /tmp/upstream-merge-test HEAD
cd /tmp/upstream-merge-test
git merge --no-commit --no-ff origin/dev       # observe conflicts, do NOT commit
git diff --name-only --diff-filter=U           # the conflict list
grep -c '^<<<<<<<' <conflict_file>             # hunk count per file
git worktree remove --force /tmp/upstream-merge-test
```

### Key facts that make this analysis valid (so it doesn't need redoing)

- Merge base is `36d5b69` (2026-06-14); our HEAD is `0fd16a9`; upstream tip is `3291708`.
- 24 upstream commits, 45 files. 9 conflicts (4 modify/delete + 5 content), all hand-resolvable.
- `bc_attn.py` / `libtorch/attention.{cpp,h}` / `attention_bc.h` are deleted on our side; only a **comment** in
  `triton_paged.py:41` references `bc_attn` — deletion is safe.
- `all_reduce_cpu.cu`: our change is +13/-8 (RNE rounding); upstream's is +418/-226 (rewrite). Upstream **did not**
  fix the rounding — still `+0x8000u` round-half-up at lines 161-166 / 194-198 on `origin/dev`.
- `model_tp_fn.py` conflicts are **complementary** (our return-worker PP/TP boundary vs their spin-recv /
  no-fwd-barrier / recurrent_slots / inv_freq).
- `sliding_attn.py` conflict is 1 trivial hunk (two class attributes we don't have).
- Dynamic draft window (`e22b90e`) is experimental and may interact with `iterate_mtp_draft_only_verify_gen`; A/B-gate
  any adoption; MTP is a current NO-GO speed track.
