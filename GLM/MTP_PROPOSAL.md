# [SUPERSEDED 2026-07-08] MTP Proposal — Tensor-Core BMM Target-Verify Attention (Path A, Step 1)

> **SUPERSEDED:** see `GLM/MTP_PROPOSAL_VERIFY_LIKE_DECODE_2026-07-08.md`. New probe
> data (`GLM/bench_verify_as_extend_probe.py`) showed a plain seqlen=3 extend forward
> costs 63.7 ms (dense) / ~75 ms (sparse b12x) at 16k — the BMM-attention step below
> targets the wrong bottleneck. This file is kept for history only.

**Date:** 2026-07-08 +08
**Author:** planning session for `glm5.2-mtp-allocator-fix` branch
**Related:** `GLM/HANDOVER_mtp_sglang_graphed_verify_2026-07-08.md`,
`GLM/PLAN_sglang_style_mtp_target_verify_2026-07-07.md`
**Status:** PROPOSED — not yet implemented

---

## 1. Problem Statement

The GLM MTP generic graphed target-verify path is a net slowdown:

| path | prefill tok/s | TTFT | decode tok/s | acc_rate | result |
|---|---:|---:|---:|---:|---|
| sparse baseline | 1339.2 | 12.234s | **24.22** | — | coherent |
| D2 generic graphed verify | 618.5 | 26.491s | **9.28** | 0.700 | coherent, **−61.7%** |

The 16k D2 profile (4 measured windows) shows where the time goes:

| region | ms/window | share |
|---|---:|---:|
| `tv_model_forward` | **290.5** | 100% |
| `tb_forward` | 267.9 | 92% |
| `tv_attn` | **72.6** | 25% |
| `tb_mlp` | 52.0 | 18% |
| `tv_idx` | **37.2** | 13% |
| `tv_lat_proj` | 22.7 | 8% |
| `tv_vdec` | 8.1 | 3% |
| `tv_oproj` | 2.4 | 1% |

The D2/16k break-even gate (from the handover) is **≤90–100 ms/window**, so the whole
verifier needs roughly a **3× reduction**.

### Root cause of `tv_attn` = 72.6 ms

The current graphed attention kernel, `glm_mla_attn_target_verify_paged_graph`
(`exllamav3/exllamav3_ext/glm_mla_attn.cu:845`), is a **scalar** kernel: one CUDA block
per `(head_group, query)` pair, thread-level FMA over ~2048 keys.

At D2 (`seqlen = D+1 = 3`), the launch is only `3 queries × 8 head_groups = 24` blocks. The
GPU is **severely underutilized** — a 6000 Pro / 5090 has hundreds of SMs, but only 24 blocks
are in flight, each doing serial scalar accumulation over 2048 keys. This is exactly the kind
of small-batch problem that cuBLAS tensor-core GEMM handles far better.

This was already suspected in the handover ("SGLang uses optimized FlashInfer/Triton prefill
kernels with tensor-core GEMM"), but the prior session correctly decided not to chase it alone
because even optimistic savings leave the window above gate. This proposal agrees with that
framing but argues the bmm change is still the right **first** step because:

1. It is the single largest region (25% of the window).
2. It is the cheapest change to implement and validate (no new CUDA kernel — reuse cuBLAS).
3. The resulting microbench (Gate 0) gives a clean whole-window number that decides whether
   to continue with `tv_idx` / `tb_mlp` or stop.

---

## 2. Proposed Change — Tensor-Core BMM Target-Verify Attention

Replace the scalar fused attention kernel with a **batched cuBLAS bmm** that processes all
verifier queries (`seqlen`) in one tensor-core GEMM, gathering the DSA-selected keys directly
from the paged cache via pure tensor ops (graph-safe).

### 2.1 New branch in `exllamav3/modules/mla.py`

Location: `_forward_cache_latent_impl`, inserted as a new `elif` between the existing fused
branch (~line 3236) and the torch fallback (~line 3271).

**Gate:**

```python
elif (
    target_verify_window and gather_prefill and
    _env_flag("GLM_MTP_TV_BMM_ATTN")
):
```

**Body (sketch — exact code to be finalized during implementation):**

```python
    sel = dsa_topk                                        # [seqlen, k_sel] int32 (indexer output, in-graph)
    sel_long = sel.long()                                 # graph-safe: produced inside graph
    # 1. Gather selected latent rows directly from the PAGED cache (no full read).
    #    Same indexing arithmetic as _latent_write_paged's graph branch (mla.py:1587-1595).
    page_idx = torch.div(sel_long, PAGE_SIZE, rounding_mode="floor")   # [seqlen, k_sel]
    tok_idx  = sel_long - page_idx * PAGE_SIZE                         # [seqlen, k_sel]
    bt_long  = block_table[0].long()                                   # [max_pages]
    pages    = bt_long[page_idx]                                       # [seqlen, k_sel]
    latent_gathered = k_cache[pages, tok_idx, 0, :]                   # [seqlen, k_sel, 576] half

    # 2. Batched QK (cuBLAS tensor cores): [seqlen,H,576] x [seqlen,576,k_sel]
    q_t  = Qh.permute(1, 0, 2)                                         # [seqlen, H, 576]
    gath = latent_gathered.to(torch.bfloat16) if mode == "bf16" else latent_gathered.float()
    q_mm = q_t.to(torch.bfloat16) if mode == "bf16" else q_t
    with _tf32_matmul(mode == "tf32"):
        scores = torch.bmm(q_mm, gath.transpose(1, 2)) * self.sm_scale # [seqlen, H, k_sel]
    if mode == "bf16":
        scores = scores.float()

    # 3. Causal mask via device-scalar cs (graph-safe under TV graph).
    if self._prefill_graph_active:
        cs_dev = self._prefill_graph_cs.to(torch.long)
    else:
        cs_dev = torch.tensor([cs], device=device, dtype=torch.long)
    pos_q = torch.arange(seqlen, device=device, dtype=torch.long) + cs_dev  # [seqlen, 1]
    fut   = sel_long > pos_q                                            # [seqlen, k_sel] future keys
    scores = scores.masked_fill(fut.unsqueeze(1), float("-inf"))

    # 4. Softmax over k_sel.
    attn = torch.softmax(scores, dim=-1)                               # [seqlen, H, k_sel]

    # 5. Batched PV (cuBLAS tensor cores): [seqlen,H,k_sel] x [seqlen,k_sel,512]
    with _tf32_matmul(mode == "tf32"):
        pv = torch.bmm(
            attn.to(torch.bfloat16) if mode == "bf16" else attn,
            gath[:, :, :self.kv_lora_rank])                           # [seqlen, H, 512]
    out_pv = pv.float().permute(1, 0, 2)                              # [H, seqlen, 512]
```

This mirrors the **existing gather-prefill torch path** (mla.py:3297-3326) but with two
critical differences:

| aspect | existing gather-prefill (torch fallback) | proposed bmm path |
|---|---|---|
| latent source | `read_latent_cache()` then `latent[sel_gather]` (full L-row read first) | direct `k_cache[pages, tok_idx]` from paged cache |
| query batching | `qsub = 1 if target_verify` — **one query at a time** | all `seqlen` queries in one `torch.bmm` |
| matmul shape | `[1,H,576] × [1,576,k_sel]` per query (D2 → 3 launches) | `[seqlen,H,576] × [seqlen,576,k_sel]` (1 launch) |
| graph capture | the torch fallback is inside the TV graph already, but qsub=1 serializes | single batched bmm — graph-friendly |

The existing torch path already proves the bmm *algebra* is correct (it uses `torch.bmm` at
mla.py:3313); it just doesn't batch across queries for target-verify. This proposal removes
the `qsub=1` serialization for the target-verify case and gathers from the paged cache
directly.

### 2.2 Gate logic / env precedence

Add the new branch with its own flag so all existing paths keep working:

```
GLM_TARGET_VERIFY_FUSED_GATHER=1  →  gather-then-fused (existing, glm_mla_attn_target_verify)
GLM_TARGET_VERIFY_FUSED=1         →  paged fused scalar kernel (existing, glm_mla_attn_target_verify_paged[_graph])
GLM_MTP_TV_BMM_ATTN=1             →  NEW: tensor-core bmm (this proposal)
else                              →  torch gather-prefill fallback (existing)
```

For benchmarking, set `GLM_MTP_TV_BMM_ATTN=1` instead of `GLM_TARGET_VERIFY_FUSED=1`.
No auto-enablement — keep it explicit so the scalar kernel remains the stable A/B baseline.

### 2.3 Graph-safety analysis (under `GLM_MTP_TV_GRAPH=1`)

Every varying input must be either (a) produced inside the captured graph, or (b) read from a
fixed-address device tensor whose value is set eagerly before replay.

| varying input | mechanism | graph-safe? |
|---|---|---|
| `dsa_topk` (sel) | produced by `_glm_dsa_topk` → `_glm_indexer_forward` inside the graph; pool-stable address, values recomputed on replay | ✓ |
| `k_cache` | engine cache, fixed address for the sequence | ✓ |
| `block_table` | device tensor via `get_for_device`; allocator-reuse stable for bsz=1 (same as existing fused path at mla.py:3258) | ✓ (same assumption the scalar kernel relies on) |
| `cs` | `_prefill_graph_cs` — fixed-address `[1]` int64 device scalar, `fill_`'d eagerly before replay by `_tv_graph_set_per_token` | ✓ |
| `Qh` | produced by `_project_latent` + `_latent_rope` inside the graph | ✓ |
| `PAGE_SIZE` | compile-time constant | ✓ |
| intermediates (`scores`, `attn`, `pv`) | pool allocation under capture | ✓ |

All operations are pure tensor ops (`div`, `index_select`/advanced-index, `bmm`,
`masked_fill`, `softmax`, `permute`). No Python-int slicing, no `.item()`, no Python control
flow depending on tensor values. This is the same graph-safety discipline already proven by
the decode segment graph and the prefill pipeline graph.

### 2.4 Correctness

Algebraically identical to the scalar fused kernel: same QK dot products, same causal mask,
same softmax, same PV over the same DSA-selected keys. The only difference is FP reduction
order (cuBLAS tree-reduce vs scalar serial accumulate), which falls under the accepted GLM
drift policy in `AGENTS.md` ("Do not chase exact final-logit equality"). Gate on coherent
generation and bounded top-k overlap, not exact-token identity.

The existing gather-prefill torch path (mla.py:3297-3326) already computes attention the same
way with `torch.bmm`; this just removes the per-query serialization for target-verify.

---

## 3. Gate 0 — Verifier Microbench

Per the handover, before more implementation, add a narrow verifier microbench that reports
**whole-window CUDA event wall time** (not nested region sums), because region timings are
cumulative/nested diagnostics and the promotion gate is end-to-end.

### New file: `GLM/bench_mtp_verify_window.py`

Modeled on `GLM/profile_mtp_target_verify.py`. Structure:

1. **Prefill** a prompt to the given context length (2k smoke, 16k real) using the normal
   sparse prefill stack.
2. **Verify window timing**: run D2 (and optionally D3) verify windows with
   `torch.cuda.Event(start=True)` / `Event(end=True)` around the full `model.forward()` call
   (the whole `[current, draft...]` target-verify forward). Synchronize and record
   `elapsed_time`. Repeat for `n_meas` windows after `n_warm` warmups.
3. **Report**:
   - whole-window ms (CUDA events) — min/mean/max
   - decode-tok/s equivalent: `seqlen_emitted / window_ms * 1000`
   - acc_rate (greedy argmax match)
   - generation quality (unique token count, first-120-token text sample)
4. **A/B**: run both `GLM_MTP_TV_BMM_ATTN=1` (bmm) and `GLM_TARGET_VERIFY_FUSED=1` (scalar)
   in separate sub-runs within the same process (reload state between them), so the
   comparison is on the same hardware/placement.
5. **Baseline**: also run sequential single-token decode (seqlen=1, normal sparse decode)
   for the same number of tokens, to report the decode-tok/s the verifier must beat.

Env passthrough: same fast-iterate env as `bench_step3_decode_vs_ctx.py`
(`GLM_MLA_MODE=latent`, `GLM_MLA_B12X_LATENT=1`, full sparse stack, F7 tensor_p placement).

### Hard gates (16k natural text, D2)

| gate | target |
|---|---:|
| D2 whole verifier window (bmm) | **≤90–100 ms/window** |
| `tv_attn` region (bmm, from profiler) | **<20 ms/window** (from 72.6) |
| end-to-end MTP decode | **>24.3 tok/s** minimum; preferably >26 tok/s |
| generation | coherent, non-degenerate |

If the bmm path does not clear the whole-window gate, **stop and reassess** — do not promote.
The microbench result will show whether `tv_idx` (37ms) or `tb_mlp` (52ms) is the next
blocker.

---

## 4. Validation Plan

### 4.1 `python -m py_compile` on touched files

`exllamav3/modules/mla.py`, `GLM/bench_mtp_verify_window.py`.

### 4.2 2k smoke (fast correctness + speed gate)

Run the microbench at 2k first (fast iteration). Expect coherent generation and a
whole-window time well under the 100ms gate (2k baseline decode ≈ 26.9 tok/s ≈ 37 ms/token;
D2 break-even ≈ 111 ms for 3 tokens; target ≤ 60 ms/window per the plan doc).

### 4.3 16k natural-text end-to-end (promotion gate)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 \
EXL3_GEMV_BSZ1=1 GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_GRAPH=1 GLM_MTP_TV_BMM_ATTN=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text \
  2>&1 | tee GLM/logs/glm_mtp_tv_bmm_16k_$(date +%Y%m%d_%H%M%S).log
```

(The only change vs the handover's negative-control command is
`GLM_TARGET_VERIFY_FUSED=1` → `GLM_MTP_TV_BMM_ATTN=1`.)

ALWAYS check the `gen:` line — a speed number without coherent generation does not count.

### 4.4 16k profile (region breakdown)

Run `GLM/profile_mtp_target_verify.py` with `GLM_MTP_TV_BMM_ATTN=1` (instead of
`GLM_TARGET_VERIFY_FUSED=1`) to get the new `tv_attn` region time and confirm the bmm path is
actually being used. The profiler already reports `tv_attn`, so no profiler change is needed.

### 4.5 Log in `GLM/experiment_result.md`

Record: date, code state, exact command, model, GPU/placement, cache size, prompt/decode
tokens, prefill+decode throughput, acc_rate, generation quality, region breakdown,
conclusion.

---

## 5. What This Does NOT Change

- **Normal prefill/decode paths** (seqlen==1, non-target-verify) — completely untouched.
- **Scalar fused kernel** (`GLM_TARGET_VERIFY_FUSED=1`) — remains as the A/B baseline and
  fallback.
- **Layer placement** — unchanged (handover guardrail; placement work is paused).
- **Production default** (draft-only-verify) — unchanged. The generic verifier remains
  experimental behind `GLM_MTP_GENERIC_VERIFY=1`.
- **Draft head cost** — Path B (cheaper/distilled draft head), only after this proves the
  verifier can be fast enough.

---

## 6. Expected Outcome & Decision Tree

**Expected:** `tv_attn` drops from ~73ms to ~10–20ms (cuBLAS bmm vs 24-block scalar kernel).
Whole window drops from ~290ms to ~220–230ms on attention savings alone.

| microbench result | decision |
|---|---|
| bmm window ≤ 100ms, end-to-end > 24.3 tok/s, coherent | **Promote** to next step: tackle `tv_idx` (37ms) and `tb_mlp` (52ms), then Path B draft head. |
| bmm `tv_attn` < 20ms but window still > 150ms | **Continue**: `tv_idx` is the next blocker. Try `GLM_IDX_PREFILL_SCORE_KERNEL` for the verify window or reuse the decode DSA selection. |
| bmm `tv_attn` still > 40ms | **Reassess**: the gather or softmax is dominating, not the GEMM. Profile intermediates. |
| bmm window unchanged (~290ms) | **Stop**: the graph isn't taking the bmm path (gate/dispatch bug). Fix and re-measure. |
| generation incoherent / degenerate | **Stop**: correctness regression. The bmm path is wrong; fall back to scalar kernel. |

### Why this is only Step 1 (honest framing)

Even if `tv_attn` hits ~15ms, the window is ~220ms — still above the 100ms gate. The handover
is right that attention alone doesn't win. **But**: the bmm change is the cheapest, largest
single-region win, and the microbench it enables gives the whole-window number needed to
decide whether `tv_idx` + `tb_mlp` optimization can plausibly close the remaining gap. Without
the bmm change, the window cannot get below gate regardless of indexer/MLP work, because
`tv_attn` alone is 73ms and the scalar kernel has no headroom. With it, the remaining budget
(`tv_idx` 37ms + `tb_mlp` 52ms + `tv_lat_proj` 23ms + rest ≈ 130ms) is within reach of
indexer + MoE-batched-verify work.

The realistic endgame for beating baseline may still require a cheaper draft head (Path B),
but that only matters once the verifier is under gate. This step is prerequisite, not
sufficient.

---

## 7. Files to Change (implementation session, not this one)

| file | change |
|---|---|
| `exllamav3/modules/mla.py` | add bmm `elif` branch in `_forward_cache_latent_impl` (~line 3236-3271) |
| `GLM/bench_mtp_verify_window.py` | **new** — Gate 0 verifier microbench |
| `GLM/experiment_result.md` | log validation results |

No changes to: `model_ls.py` (TV graph machinery already correct), C++ extension (no new
kernel), `generator.py`, architecture files, placement YAMLs.

---

## 8. Key Reference Code (for the implementation session)

- **Existing scalar fused TV branch:** `exllamav3/modules/mla.py:3236-3270`
- **Existing gather-prefill torch bmm (the algebra to copy):** `exllamav3/modules/mla.py:3297-3326`
- **Paged-cache gather via tensor ops (graph branch of `_latent_write_paged`):** `exllamav3/modules/mla.py:1587-1595`
- **Device-scalar cs (`_prefill_graph_cs`):** `exllamav3/modules/mla.py:1754-1769`
- **TV graph capture/replay:** `exllamav3/model/model_ls.py:516-674`
- **TV graph per-token setup (`_tv_graph_set_per_token`):** `exllamav3/model/model_ls.py:676-686`
- **Indexer DSA top-k orchestrator:** `exllamav3/modules/mla.py:1935` (`_glm_dsa_topk`)
- **Profiler (no changes needed, reports `tv_attn`):** `GLM/profile_mtp_target_verify.py`
- **End-to-end benchmark:** `GLM/bench_step3_decode_vs_ctx.py`
- **Matmul mode helper (`_f9_non_sm120_matmul_mode_for_device`, `_tf32_matmul`):** `exllamav3/modules/mla.py` (used throughout the torch fallback)
