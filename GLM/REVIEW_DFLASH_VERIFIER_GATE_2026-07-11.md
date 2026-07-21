# Review — where the DFlash S=16 verifier gate went wrong (2026-07-11)

**Scope:** review of the STOP decision recorded in
`PLAN_DFLASH_SPECULATIVE_SPEED_2026-07-11.md` §0/§7/§16 and the
2026-07-11 13:29–13:40 entry of `GLM/experiment_result.md`, against the code in
`GLM/bench_dflash_verify_window.py` and `exllamav3/modules/mla.py`.

**TL;DR:** The verifier contract is probably fine. The gate is broken. At 33k
with the production env, the sequential "oracle" and the S=16 verify window run
on **materially different numeric stacks** (BF16-gather decode + INT8 GEMV MoE
vs FP8 b12x-extend attention + multi-row MoE), so an exact top-1 parity bar is
unsatisfiable by construction. The minimodel "exact pass" ran with a *matched*
stack, so the mini/production contrast localizes the b12x/kernel numeric
envelope, not a verifier bug. The 202.5 ms cost figure was accepted without any
profiling and without measuring how cost scales with window size, so the
"cannot fit the budget" conclusion is premature. The agent's own stated
hypothesis ("the normal multi-row MoE path is the likely parity-drift source")
is directly contradicted by the row structure of the failure.

---

## 1. What actually executed at 33k (the two arms are different code paths)

Production env for the 32k/33k runs (per the experiment entry): b12x latent
**and extend** on, DSA sparse/gather with `GLM_DSA_GATHER_MIN_CTX=32768`,
`GLM_MTP_TV_EXTEND=1`, `EXL3_GEMV_BSZ1=1`, `EXL3_INT8_GEMV=1`, FP16 decode
einsum, TV graph off.

**Oracle arm** (`_run_sequential_oracle`, seqlen==1, L≥32768 →
`gather_decode`):

- Attention reads the **BF16 latent cache** through the torch gather path
  (`mla.py:4077` — gather is explicitly documented at `mla.py:3971-3974` as
  *never reading the uint8 b12x cache*; the FP8 pack is even skipped).
- MoE/linears run the bsz-1 decode kernels: `EXL3_GEMV_BSZ1`,
  **`EXL3_INT8_GEMV`**.
- Indexer top-k scored with the s==1 decode shape.

**Verify arm** (seqlen=16, `tv_extend` and `L ≥ gather_min_ctx`):

- On every SM120 module — layers 0–55 of 78 (PRO 6000 ×2 + 5090, split
  25/24/7) — the forward returns early at `mla.py:3980-3986` into
  `forward_cache_latent_b12x_extend`, whose `run_unified_prefill` attends over
  the **FP8 uint8 b12x cache** (`mla.py:1631-1633`). The in-code debug comment
  at `mla.py:1727-1730` states the expected FP8 re-quant noise is **~1e-2
  relative per layer**.
- Layers 56–77 (4090/3090s, non-SM120) use the torch `gather_prefill` path —
  BF16, but per-row multi-query kernels.
- MoE/linears run the multi-row (s=16) dispatch — GEMV/INT8-GEMV do not apply.
- Indexer top-k scored with the s>1 prefill shape (different cuBLAS
  kernels/reduction order than the s==1 einsum).

So the two arms differ on **three independent axes**: attention value/key
precision (FP8 vs BF16) on 56/78 layers, MoE kernel family (INT8 GEMV vs
multi-row GEMM) on all 78 layers, and indexer scoring shape on every
full-indexer layer. Top-2048 selection out of ~33k candidates is discrete:
boundary-rank flips from tiny score differences change *which keys are
attended*, which is then amplified through 78 quantized (3.0bpw) layers. A
max-abs logit delta of 16 with 11/16 top-1 is an unsurprising outcome of that
construction — it is not evidence that the S=16 verify contract mis-executes.

## 2. Why the minimodel pass does not clear the verifier, and the row data does

- The mini run (4-layer fixture, one GPU, `max_abs=0.047`) cannot have had b12x
  on — with an FP8 verify arm vs BF16 oracle, 0.047 max-abs is implausible. So
  mini compared *matched* stacks and passed exactly; production compared
  *mismatched* stacks and failed. The harness hides this: its `flags=` banner
  (`bench_dflash_verify_window.py:164-177`) prints only 6 env vars and omits
  `GLM_MLA_B12X_LATENT/EXTEND`, `EXL3_INT8_GEMV`, `EXL3_GEMV_BSZ1`,
  `GLM_MLA_DECODE_EINSUM_FP16` — i.e. exactly the numerically decisive ones.
- The 33k per-row overlaps are
  `[5, 11, 11, 12, 11, 12, 9, 14, 16, 14, 16, 13, 14, 12, 13, 14]`. **Row 0 is
  the worst row (5/16, top-1 flip) and rows 8/10 are exact.** Row 0 carries no
  speculative-window semantics at all: its positions, causal set, and indexer
  candidate set are identical to a plain decode step. A bug in the verify
  contract (positions, cache locs, intra-window causality, rewind) *cannot*
  touch row 0, and a genuine intra-window bug would make *later* rows worse,
  not better. Row 0 failing worst is therefore near-proof that the divergence
  is stack-level numerics (plus a flat next-token distribution right after 33k
  of WikiText, which makes row 0 the most flippable), not a window bug.
- The same evidence contradicts the handover's stated suspicion that the
  "normal multi-row MoE path" is a *drift* source: accumulated drift has no
  mechanism to prefer row 0. Multi-row MoE matters only as one of the three
  stack mismatches above.
- All contract-level checks the harness does make — explicit locs/positions,
  indexer +16 growth, exact rewind, logical pages, five export states — passed
  in both production runs. The parts of the gate that actually test the
  verifier passed; the part that failed tests numeric-stack equality.

## 3. Decisive, cheap next experiments (in order)

1. **Same-stack parity rerun (the one that matters):** rerun the 33k gate with
   `GLM_MLA_B12X_LATENT=0 GLM_MLA_B12X_EXTEND=0 EXL3_INT8_GEMV=0` (keep
   gather + TV_EXTEND). Both arms then read the same BF16 latent cache and the
   arms' MoE kernels are much closer. Expected result: parity recovers to
   minimodel-like levels; then the verifier contract at S=16 is clean and §1 is
   confirmed. If row-0 top-1 flips persist on a matched stack, *then* there is
   a real bug and it is worth bisecting (start with the s>1 vs s==1 indexer
   scoring by dumping per-row `dsa_topk` membership for one early full-indexer
   layer in both arms).
2. **FP8-vs-selection attribution (no rerun of the oracle needed):**
   `GLM_B12X_EXTEND_DEBUG=1 GLM_B12X_EXTEND_DEBUG_LAYERS=1` on the verify arm.
   This existing hook (`mla.py:1726-1766`) compares the b12x kernel output
   against a torch-sparse reference computed on the *same selection* from the
   BF16 cache — it was built exactly to separate FP8 re-quant noise from a
   selection/causal bug.
3. **Cost scaling:** run the harness at `--window_size 2 4 8 16` on the same
   33k prefix. S=2 has a known comparison point (~72–79 ms isolated D2 window).
   This splits fixed dispatch cost from per-row cost and immediately answers
   whether a smaller verify window fits the budget (see §5).
4. **Profile before proposing MoE work:** `GLM_PROFILE_REGIONS=1` exists
   (`exllamav3/modules/_region_profiler.py`) and mla.py is already annotated
   (`tv_idx`, `tv_attn`, `b12x_kernel`, `tv_vdec`, `tv_oproj`). The bench
   harness never flips `_REGION_RECORDING`, so add a toggle around the timed
   loop and print the aggregated per-region ms. The 202.5 ms number currently
   has zero attribution; the handover admits this ("no profiling campaign was
   started").

## 4. What the parity gate should be instead

`parity_ok` in `bench_dflash_verify_window.py:304-308` requires
`top1_agree == 1.0` against a different numeric stack. This repeats the
fused-indexer mistake already documented in this repo (fixture-exact gate
unsatisfiable: reference error 1.2e-2 vs decision gap 2.5e-4). Recommendations:

- **Contract gate (hard, exit-code):** keep exactly what already passes —
  explicit locs/positions, growth, rewind, pages, export states — *plus* the
  same-stack parity of experiment §3.1 (b12x/INT8 off in both arms). That is
  the test of "the verifier executes the window correctly".
- **Numeric-envelope gate (calibrated, not exact):** if production DFlash will
  run with b12x extend on, the verify logits define the output distribution, so
  judge them the same way every other numeric path change (gather, b12x,
  prefill pipeline) was promoted: teacher NLL / top-k drift envelope and
  coherent free generation — not token-parity against a decode arm that uses
  different kernels. Calibrate the envelope with a null: e.g. compare b12x
  decode vs gather decode on the same 16 steps; verify-vs-oracle disagreement
  of similar magnitude is "accepted numeric variation", not failure.
- Note the acceptance economics don't need parity either: acceptance compares
  verify argmax to *draft* tokens; a boundary-tie flip relative to sequential
  decode changes which valid continuation is emitted, not correctness.

## 5. The 140 ms cost gate — real, but the conclusion is premature

202.5 ms > 140 ms is a genuine miss, but three levers were never measured:

1. **Smaller verify window.** Nothing forces verifying all 15 drafts of a
   block-16 DFlash. The model card's mean accepted length is ~3–8, so an S=8
   window (7 drafts) captures most of the acceptance mass. If §3.3 shows cost
   is roughly linear in S, an S=8 window lands near ~100 ms — under the bar —
   and the break-even table in the plan (§1) still clears at T≈3. If cost is
   flat in S (dispatch-bound), that instead points at lever 3.
2. **The predeclared grouped-MoE extension** (32 → 128 expert slots) — but only
   after §3.4 profiling shows MoE actually dominates. Note the D2 grouped win
   was ~7 ms at S=2; do not assume it scales.
3. **Dispatch/launch overhead across 8 GPUs.** The verify window crosses 8
   devices with 78 layers; if profiling shows gaps rather than kernels
   dominate, the fix is batching/fewer launches (or fewer devices in the
   window path), not MoE work.

Also check what share of the 202.5 ms is the five export-state snapshots +
`glm_capture_hidden=True` (cross-device copies). A `--no_export_states` timing
run attributes it in one shot; production DFlash needs the exports, but the
budget math should know their price.

## 6. Harness fixes (small, do regardless)

- Print the full numeric-stack env in the banner: `GLM_MLA_B12X_LATENT`,
  `GLM_MLA_B12X_EXTEND`, `EXL3_INT8_GEMV`, `EXL3_GEMV_BSZ1`,
  `GLM_MLA_DECODE_EINSUM_FP16`, `GLM_DSA_PREFILL_GATHER`,
  `GLM_MTP_VERIFY_SHARED_TOPK` — a gate log that hides the variables that
  decide the result cannot be audited.
- Separate exit codes: contract failure vs parity-metric failure vs cost
  failure. Today `SystemExit(2)` conflates them.
- Report per-row `max_abs` (the 16.063 is currently not localized to a row).
- Add `--window_size` sweep support in one process (reuse the prefix) so §3.3
  is one run, not four prefills.

## 7. Optional lever worth one bounded probe

`GLM_MTP_VERIFY_SHARED_TOPK` (`mla.py:2522` — broadcast the last decode
selection over the window instead of scoring 16 rows) is both a `tv_idx` cost
saving and closer to how GLM-5.2 was trained for MTP-style iteration
(stale/shared selections). It will *increase* divergence from a sequential
oracle — which is fine once the gate of §4 is acceptance/quality-based. Only
try it after the same-stack parity rerun establishes the baseline contract is
clean.

## 8. Bottom line for the resume decision

The plan's §16 says "resume only for a materially new verifier lever". That
framing assumes the verifier was proven bad. It wasn't: the failed gate
compared two different numeric configurations against an exact bar, and the
cost bar was set without attribution or window-size scaling. The cheapest path
to un-stopping DFlash is not a new MoE implementation — it is the four
experiments in §3, which are hours, not days, and which decide whether any
verifier work is needed at all before the (already-quantized, already-audited)
draft is ever loaded.
