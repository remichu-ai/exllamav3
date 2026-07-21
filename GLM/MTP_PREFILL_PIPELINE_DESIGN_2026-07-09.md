# GLM MTP prefill TTFT fix — bring the F7 wavefront pipeline to the MTP target prefill

**Date:** 2026-07-09 +08
**Branch:** `glm5.2-mtp-allocator-fix`
**Supersedes:** the "overlap/defer the draft-head prompt prefill" plan in
`HANDOVER_mtp_next_after_tvgraph_2026-07-09.md` Step 3.

## The diagnosis (measured, not inferred)

Profiled with `GLM_MTP_PREFILL_PROFILE=1` (commit `b86d308`). 16k D2 natural-text,
F7 tensorp placement, `--tensor_p`, `--reserve 16,16,5,2,2`:

| config | prefill tok/s | TTFT | wall split |
|---|---:|---:|---|
| baseline pipeline (F7) | 1350.0 | 12.137s | (pipeline path) |
| baseline sequential (`GLM_PREFILL_PIPELINE=0`) | 592.2 | 27.664s | target_fwd 100.0% |
| MTP sequential | 625.8 | 26.180s | target_fwd 99.2%, **draft_prefill 0.8% (203ms)** |

See `GLM/experiment_result.md` 2026-07-09 entry for full numbers and logs.

**The draft head is 0.8% of the MTP prefill wall.** The regression is 100% the
**target forward** running sequentially per-chunk because `_try_prefill_pipeline`
returns `False` when `generator.mtp_draft` is set, so MTP never uses the F7
wavefront chunk-overlap (worth ~2.3x: 27.66s -> 12.14s).

`model.forward(last_tokens_only=1)` is NOT slower than `model.prefill()` per
chunk: MTP sequential (26.18s) <= baseline sequential (27.66s). `last_tokens_only`
only trims the lm_head to the last token; all tokens still run the full stack +
final norm (carry hidden captured via `export_state_norm_keys`).

## Why MTP was blocked from the pipeline

The F7 pipeline (`prefill_segmented_pipeline`) is pure cache prefill:

- Non-final LS segments run `forward_ls` (full forward, return boundary hidden).
- The **final** LS segment runs `prefill_ls`, which early-stops at the last KV
  module (`params["prefill"]=True` -> the block skips its MLP and returns after
  attention; then `break`). It returns `None` and never runs the epilog (final
  norm + lm_head). So it cannot produce the MTP carry hidden.

MTP needs the post-final-norm hidden for every prompt token (to seed the draft
head's prompt KV cache). That is why `_try_prefill_pipeline` bails for MTP.

## The fix (opt-in: `GLM_MTP_PREFILL_PIPELINE=1`)

Let the MTP target prefill use the F7 wavefront pipeline, with the final segment
running the full epilog so the carry hidden is captured. The cheap draft-head
prefill (0.8%) runs after the pipeline, sequentially, exactly like the existing
sequential path's carry-chaining loop.

### Changes

1. **`exllamav3/generator/job.py` `_try_prefill_pipeline`**
   - New gate `mtp_capture = GLM_MTP_PREFILL_PIPELINE=1 and generator.mtp_draft
     and not generator.mtp_force_reject`. When `mtp_capture` is False, the
     existing `draft_model`/`mtp_draft`/`dflash` bail-outs are unchanged.
   - Build each chunk's params with `params.update(draft_model.draft_verifier_params)`
     (provides `export_state_norm_keys`) and `params["last_tokens_only"] = 1`.
   - Call `model.prefill_pipeline(chunk_input_ids, chunk_params, mtp_capture=True)`.
   - After the pipeline: sync the final segment device, then loop chunks in order,
     mirror the sequential carry-chaining (`target_hidden = chunk_params[c]["export_states"][-1]`,
     `shifted_hidden = cat(carry, target_hidden[:, :-1, :])`,
     `seq.mtp_carry_hidden = capture_mtp_target_hidden(...)`,
     `self.mtp_last_hidden = ...`), and run `draft_model.prefill(...)` per chunk.

2. **`exllamav3/model/model.py` `prefill_pipeline`**
   - Pass-through `mtp_capture=False` to `prefill_segmented_pipeline`.

3. **`exllamav3/model/model_segmented.py` `prefill_segmented_pipeline`**
   - When `mtp_capture`, seed `graph_disabled` with the final segment's name so
     the final segment runs eager (CUDA graph cannot capture the `export_states`
     Python list-append side-effect). Non-final segments keep their graphs.
   - Pass `mtp_capture` to `_pipeline_run_ls_segment`.

4. **`exllamav3/model/model_segmented.py` `_pipeline_run_ls_segment`**
   - When `seg.is_last and mtp_capture`, run `forward_ls` (full epilog: final
     norm captures `export_states`, lm_head sliced by `last_tokens_only=1`) and
     return the output, instead of `prefill_ls` (early-stop, return None).
   - Correctness: `forward_ls` does not set `params["prefill"]`, so the last KV
     module runs its MLP (the residual that feeds the final norm for the carry
     hidden). `params["prefill"]` is ONLY used for the MLP-skip optimization in
     `transformer.py` (lines ~375, ~562); it is not consumed by MLA/indexer cache
     finalization, so cache writes are unchanged.

### Result (validated 2026-07-09)

16k D2 natural-text gate, `GLM_MTP_PREFILL_PIPELINE=1`:

| config | prefill tok/s | TTFT | decode tok/s | acc | gen |
|---|---:|---:|---:|---:|---|
| baseline pipeline (no MTP) | 1374.0 | 11.924s | 23.54 | - | unique=37 coherent |
| MTP pipeline | 1501.2 | 10.914s | 30.00 | 0.628 | unique=34 coherent |

All gates passed: prefill 1501.2 (>=1200), TTFT 10.914s (<=14s), decode 30.00
(>= same-run baseline 23.54), coherent. MTP prefill went 625.8 -> 1501.2 tok/s
(+140%), TTFT 26.18s -> 10.91s (-58%), and is now faster than the non-MTP
baseline. 2k smoke also coherent, no OOB. Commit `693ba26`.

The fix only changes prompt-prefill scheduling; decode/acceptance are unchanged
code and need a dedicated measurement vs the production draft-only-verify
baseline before promoting the TV-graph verify path. Re-gate at 32k/64k before
promoting `GLM_MTP_PREFILL_PIPELINE=1` into the fast-iterate env (those use
lower reserve and `GLM_PREFILL_PIPELINE_GRAPH=0`).

### Correctness gate (mandatory)

- 2k semantic smoke (`--lengths 2048`, D2, natural_text): window argmax rows +
  accepted/rejected + coherent text, compared against the eager sequential MTP
  path (GLM target prefill nondeterminism is accepted; gate on coherent,
  non-degenerate generation + bounded acceptance, NOT exact first-token match).
- 16k D2 natural-text gate: prefill >= 1200 tok/s, TTFT <= 14s, decode >=
  same-run baseline, `unique` coherent, no OOB/repeats/NULs.

### Out of scope / do NOT do

- Do not try to overlap/defer the draft-head prompt prefill — it is capped at
  0.8%.
- Do not re-enable the draft-head decode segment graph here (separate task).
- Do not change non-final segment handling; only the final segment's epilog run
  is added.
