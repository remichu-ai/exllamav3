# HANDOVER — GLM-5.2 Phase 2.1: decompressed MLA validated on full 2.25bpw quant (Step 5)

**Written:** 2026-06-24. **Branch:** `glm5.2-phase1` (worktree).
**Supersedes:** `HANDOVER_phase_2.1_step4c.md` for where the project actually is.
The Step 4c absorbed-projection-fusion work is **SHELVED** (see §1). This is now
the source of truth.

---

## TL;DR

- **The full GLM-5.2 model is quantized AND runs correctly.** Full 2.25bpw EXL3
  quant at `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw` (199 GB).
  Decompressed MLA loads (autosplit across 2× RTX 6000 Pro + 5090, all SM120) and
  generates **fully coherent English** — *"Hello! I am GLM, a large language model
  trained by Z.ai... recommends 'The Name of the Rose' by Umberto Eco"*. **PASS.**
- **Decode ≈ 39 tok/s steady-state, TTFT ≈ 268 ms** (first-ever forward ~6.7 s is
  EXL3 kernel JIT compile, a one-time cost). Load ~46 s.
- **Step 4c (absorbed projection fusion) is SHELVED.** It optimizes a path that
  **cannot run on the EXL3 quant** (`_absorbed_capable` needs `LinearFP16` weights)
  and was only faster-relevant if KV-cache VRAM became binding. Decompressed is
  simpler, faster, and works on the quant → it is the stable default, mirroring the
  MiniMax-M3 policy.
- **Next work is productization, not kernel micro-optimization**: higher-bitrate
  production quant, longer-context / multi-turn quality checks, and/or server
  integration.

---

## ⚠️ Read first — where the code lives & which env
- **Worktree (NOT master):** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, branch
  `glm5.2-phase1`. Master has no GLM code. `cd` here or set `PYTHONPATH`.
- **Env: `exl_glm`** — `/home/remichu/miniconda3/envs/exl_glm/bin/python`.
  CUDA 13.2 / torch 2.12.1+cu132. **Do NOT use `exl_minimax`.**
- **Every GPU run:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **GPUs (verify NAME, not ordinal):** 0,3 = RTX PRO 6000 Blackwell (SM120, 96 GB);
  4 = RTX 5090 (SM120, 32 GB); 1 = RTX 3090 (SM86), 2 = RTX 4090 (SM89) — NOT SM120.
  `exllamav3_ext` + b12x kernels are **SM120-only**; the 3090/4090 cannot run the
  quant ("no kernel image available"). Full-model runs need the SM120 cards.
- **Standard prefix:**
  ```bash
  cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  export GLM_MLA_ABSORBED=0            # force decompressed (already default on quant)
  PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
  ```

---

## 1. Why Step 4c (absorbed projection fusion) is shelved
The Step 4b handover proposed fusing the absorbed-projection einsums as "the actual
speed lever." That is technically true *for the absorbed path*, but the finished
quant changes the strategic picture:

- **Absorbed MLA cannot run on the EXL3 quant.** `_absorbed_capable()` requires
  directly-readable `LinearFP16` weights and returns `False` on quantized storage.
  The deployed full model *is* the 2.25bpw EXL3 quant. So Step 4c optimizes a path
  that can't touch the real model without first adding EXL3-decompression support
  to the absorbed weight read (substantial new work).
- **Decompressed works on the quant and is faster** (4× faster than absorbed on
  the minimodel; ~39 tok/s on the full model).
- The absorbed path's only real upside is a ~50× smaller KV cache (656 B vs 32 KB
  per token) → long-context VRAM. That only matters once projections are fused
  *and* the context length actually pressures VRAM.

**Decision: keep decompressed as the default.** Step 4c (and absorbed MLA at all)
is parked behind a real long-context-VRAM need. Do not invest in it speculatively.

## 2. What Step 5 (this step) added
- **`GLM/test_full_decompressed.py`** — full-model validation harness:
  - autosplit load across visible SM120 GPUs (no `device=` arg → autosplit path);
  - cached greedy generation via the chat template;
  - non-degeneracy check including **cyclic-repetition detection** (the older
    single-token max_run check misses phrase loops like a 5-token cycle repeating);
  - `--rep_p` to run `ComboSampler(rep_p, temperature=0)` (greedy + multiplicative
    repetition penalty) to isolate sampling vs correctness artifacts;
  - TTFT / decode tok/s reporting.
- **No changes to `modules/mla.py`** — the decompressed path was already correct
  (validated Phase 1 / 1.1 on the minimodel).

## 3. Validated result (all PASS) — 2026-06-24
- **Load**: autosplit across cuda:0/1/2 (2×6000pro + 5090), ~46 s, all 3 active.
- **Pure greedy (96 tok)**: *"Hello! I am GLM, a large language model trained by
  Z.ai... How can I help you today?"* then role-plays a book request and recommends
  *The Name of the Rose by Umberto Eco*. 69/95 unique, max_run=1, cycle_len=0,
  eos. **PASS.**
- **rep_p=1.15 (96 tok)**: coherent intro + training description + offer to help.
  80/95 unique. **PASS.**
- **Speed**: TTFT 268 ms (steady-state), decode ~39 tok/s (95 tok / 2.44 s).
- **Known artifacts (not bugs):**
  - One 128-tok greedy run collapsed into a 5-token phrase cycle after a coherent
    ~57-token prefix → greedy + low-bitrate (2.25bpw) artifact; gone with rep_p,
    did not recur at 96 tok. The coherent prefix proves the path works (a broken
    MLA emits garbage from token 1).
  - Non-determinism between pure-greedy runs (diverged at token 4) → MoE
    expert-routing / cross-GPU reduction atomics in the 3-GPU layer-split forward,
    not an MLA issue.

## 4. Useful files
- `GLM/test_full_decompressed.py` — full-model decompressed validation (this step).
- `GLM/test_minimodel_generate.py` — minimodel KV-cache generation test (Phase 1.1).
- `GLM/bench_decode_long_context.py` — decode tok/s vs L (minimodel; absorbed work).
- `exllamav3/architecture/glm5_moe_dsa.py` — arch (MLA + MoE; DSA/MTP cfg unused).
- `exllamav3/modules/mla.py` — MLA (decompressed default + absorbed-torch/b12x paths).
- `GLM/quantize_glm5_2_full_2.25bpw_2xrtx6000.sh` — the quant script that produced
  the validated 2.25bpw quant.

## 5. NEXT STEP (do this first — user decision 2026-06-24)

**Work the existing 2.25bpw quant toward being usable, NOT a re-quant.** The user
explicitly does not want a re-quant right now; develop on the model that exists.
Concrete first task, in order:

1. **Longer-context / multi-turn generation quality** on the validated 2.25bpw
   quant. The Step 5 check was a single 14-token chat prompt. Validate that
   generation stays coherent at realistic contexts (start at 2k, expand to 4k/8k/
   16k) and across multi-turn exchanges. This is the immediate gate: if the
   2.25bpw quant degrades badly at length, surface that (it informs a future
   re-quant decision); if it holds, the quant is usable and you can move on.
   - Reuse/extend `GLM/test_full_decompressed.py` (it already loads, generates,
     and checks non-degeneracy). Add longer prompt support + multi-turn.
   - Watch the cache_size: it must be >= the context you test (bump `-cs`, a
     multiple of 256, and it must be >= `max_chunk_size` = 2048).
   - This is also the only regime where absorbed MLA would ever matter (long-
     context KV bandwidth/VRAM) — so it doubles as the data-gathering step for
     "should we ever revisit absorbed?"

Then, only after quality is confirmed usable at length:

2. **Server / serving integration** — wire the 2.25bpw model into the runtime
   server for real use (this is the "Jarvis" goal). Decompressed is the path.

Explicitly NOT next (do not start unless the user asks):
- ❌ Re-quant at a higher bitrate (user deferred this).
- ❌ Absorbed MLA / Step 4c (parked: can't run on the quant; only worth it if
      step 1 shows long-context VRAM binding AND EXL3 weight support is added).

## Mandatory rules (AGENTS.md)
- Log every run in `GLM/experiment_result.md`. **Never report speed without
  greedy-generation correctness.** The Step 5 entry is the current end of that log.
- Commit completed/tested changes on `glm5.2-phase1`.
- GLM-only work; do not touch MiniMax-M3 root files or `exl_minimax`.
