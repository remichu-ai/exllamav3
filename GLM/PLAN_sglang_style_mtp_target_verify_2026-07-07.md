# Plan — SGLang-Style GLM MTP Target Verify in ExLlamaV3

**Date:** 2026-07-07 +08  
**Scope:** GLM-5.2 MTP / NextN only. Do not mix with MiniMax-M3 work.  
**Current code baseline:** `013d8b2 Profile GLM draft-only MTP overhead`

## Handover Snapshot — 2026-07-08 +08

This plan has advanced beyond the original Milestone 0/1 setup. The important
state for the next session is:

- **Production/default behavior:** keep GLM MTP on the safe
  **draft-only-verify** path. Do **not** promote generic `[current, draft...]`
  verifier windows. Do **not** use exact token/logit identity as a correctness
  gate; GLM target prefill/decode comparisons can be nondeterministic as
  documented in `AGENTS.md`. Use coherent generation, bounded metrics, and
  speed gates.
- **Generic seqlen>1 verifier:** structurally split into a target-verify MLA
  entry point, but it is still the wrong runtime shape. Latest 2k profile:
  `tv_model_forward=418.8 ms/window`, with `tv_idx=79.2 ms`,
  `tv_attn=72.2 ms`, `tv_lat_proj=57.1 ms`, `tb_mlp=65.9 ms`.
  This fails the `100 ms/window` kill gate. Do not spend more time on Milestone
  3 cache-commit work for this seqlen>1 shape.
- **Sequential single-token lower bound:** D2 draft-only verify is viable as a
  body shape. At 2k, `target_verify_single_token ~= 36 ms`, so two sequential
  verifier calls are about `72 ms`; draft head + argmax is about `2.1 ms`.
  Generator loop overhead is small: `verify_loop_total=38.1 ms` vs
  `target_verify_forward=35.5 ms` per accepted draft, so only about `2.6 ms`
  overhead.
- **Benchmark timing fix:** both `GLM/bench_mtp_component_costs.py` and
  `GLM/bench_step3_decode_vs_ctx.py` now correctly divide one
  `Generator.iterate()` wall time across all streaming tokens emitted by that
  iteration. Older MTP decode numbers that used those scripts before
  `013d8b2` may undercount MTP speed when an iteration emits multiple accepted
  tokens.
- **Corrected 16k fast-iterate D2 result:** coherent but still a decode
  slowdown. Baseline sparse: `1389.2 prefill tok/s`, `25.48 decode tok/s`.
  MTP D2 draft-only: `633.8 prefill tok/s`, `24.17 decode tok/s`,
  `accepted=32`, `rejected=0`, `acc_rate=1.000`, coherent generation. Net:
  `-5.2%` decode. Do **not** promote D2 MTP for speed.

Recent commits:

- `79b8f78 Add GLM target verify MLA backend hook`
- `ba7a834 Log GLM D2 verifier lower bound`
- `013d8b2 Profile GLM draft-only MTP overhead`

Key logs:

- `/home/remichu/logs/glm_mtp_m2_tv_profile_2k_20260708.log`
- `/home/remichu/logs/glm_mtp_d2_single_verify_lowerbound_20260708.log`
- `/home/remichu/logs/glm_mtp_d2_loop_overhead_profile_r2_20260708.log`
- `/home/remichu/logs/glm_mtp_d2_16k_corrected_20260708.log`

Next-session recommendation:

1. Do **not** continue with the generic seqlen>1 target-verify window.
2. If continuing MTP speed work, focus on reducing the single-token verifier
   cost itself or avoiding one full target verify per accepted draft. The Python
   loop/cache bookkeeping is already too small to explain the remaining gap.
3. A practical near-term experiment is a depth-1 or depth-2 **natural-text**
   16k run with the corrected benchmark timing, because the padded prompt gives
   `acc_rate=1.000` and overstates acceptance. Require both prefill and decode
   timing plus coherent generation.
4. Do not update `AGENTS.md` best tables unless a corrected 16k run beats the
   sparse baseline with coherent generation.

## Executive Decision

Do not continue optimizing the current generic verifier as-is. It is the wrong
runtime shape.

The existing ExLlama GLM generic MTP path passes `[current, draft...]` through a
normal target forward with `seqlen > 1`. For GLM MLA + DSA this triggers
prefill-shaped work: indexer scoring, multi-token latent attention, V decode,
MoE block work, and non-graph overhead. The corrected 2k smoke result is still
bad:

| path | decode tok/s | note |
|---|---:|---|
| sparse baseline | 26.90 | 2k, coherent |
| generic MTP D2 + paged fused verify | 3.84 | coherent but -85.7% |

The target-verify profile shows why:

| target-verify D2 window region | ms/window |
|---|---:|
| full target verifier forward | 317.1 |
| `pf_attn_tv_paged` | 70.8 |
| `tb_mlp` | 46.0 |
| `lat_proj` | 44.1 |
| `pf_idx` | 41.7 |

Attention fusion alone cannot save this. We need a real `TARGET_VERIFY` runtime
mode like SGLang, and we should prove the speed ceiling before implementing the
full speculative scheduler.

## SGLang Pattern to Copy

Relevant local references:

- SGLang target verify pipeline:
  `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py`
  - `draft() -> verify() -> _draft_extend_for_decode()`
  - `verify()` prepares target-verify metadata and calls
    `forward_batch_generation(..., is_verify=True)`.
- SGLang DFlash verify input:
  `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/dflash_info.py`
  - `DFlashVerifyInput.prepare_for_verify()` sets `ForwardMode.TARGET_VERIFY`.
  - It initializes attention metadata before the target forward.
- SGLang GLM NextN draft head:
  `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/models/glm4_moe_nextn.py`
  - MTP layer consumes token embedding + target hidden state.
  - It is a native NextN model, not a generic second full model.
- SGLang Qwen3.5 MTP:
  `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/models/qwen3_5_mtp.py`
  - MTP is unquantized/architecture-specific where needed.
  - Embed/head sharing and target hidden state are first-class.

The important part is not the exact class layout. The important part is that
SGLang target verify is a separate forward mode with prepared verify buffers and
commit semantics. It is not treated as normal prefill.

## Speed-First Rule

Before building the full speculative runtime, prove a fast target-verify shape.
If the speed gate fails, stop. Do not spend days on acceptance plumbing.

Baseline math:

- At 2k, sparse baseline is `26.90 tok/s`, or `37.2 ms/token`.
- A depth-2 MTP cycle can emit up to 3 tokens: current token + 2 accepted drafts.
- Break-even full-cycle budget is therefore about `111 ms` for 3 tokens.
- To be worth the complexity, target a 20% speedup: full-cycle budget <= `89 ms`.

This budget includes:

- target verifier forward
- MTP draft head work
- lm_head/argmax
- cache commit/rewind
- Python/scheduler overhead

Therefore a standalone target-verify body should be much lower than `89 ms`.
Practical gates:

| gate | D2 target at 2k | decision |
|---|---:|---|
| target verifier only | <= 60 ms/window | continue |
| draft head for 2 tokens | <= 25 ms total | continue |
| full MTP D2 cycle | <= 90 ms / 3 emitted tokens | continue |
| corrected end-to-end MTP | >= 32 tok/s vs 26.9 baseline | promote to 16k test |

If target verifier remains above `100 ms/window`, do not implement the full
runtime. It cannot win at D2 unless acceptance and draft cost are unrealistically
perfect.

## Milestone 0 — Component Speed Gate

Goal: determine whether an SGLang-style verifier is even worth implementing.

Create a new diagnostic script:

```text
GLM/bench_mtp_component_costs.py
```

It should run in tmux and log to `/home/remichu/logs/`.

Measure on the full model at 2k first:

1. **Baseline single-token target decode**
   - normal sparse decode path
   - report ms/token and tok/s
2. **MTP draft head cost**
   - `iterate_draftmodel_mtp_gen()` or direct draft-model forward
   - measure per drafted token and total D2 cost
   - separate lm_head argmax cost if possible
3. **Current generic target verify**
   - use `GLM/profile_mtp_target_verify.py`
   - already measured: `~317 ms/window`
4. **Verifier lower-bound prototype**
   - bypass generator
   - prefill a 2k prompt
   - call a target verify harness with fixed draft tokens and explicit cache positions
   - initially allowed to be correctness-limited; the first question is speed

Success criteria:

- If no verifier lower-bound can get below `100 ms/window`, stop this track.
- If the lower-bound gets below `60 ms/window`, proceed to Milestone 1.

Record every run in `GLM/experiment_result.md`, including both prefill and
decode-like timings.

## Milestone 1 — Add an Explicit Target Verify Mode

Goal: add a separate runtime mode without changing normal decode or prefill.

Introduce a narrow parameter contract:

```python
params["glm_forward_mode"] = "target_verify"
params["glm_verify_num_tokens"] = D + 1
params["glm_verify_cache_locs"] = ...
params["glm_verify_positions"] = ...
params["glm_verify_allow_mask"] = ...
params["glm_capture_hidden"] = True
```

This should be separate from today’s loose `params["glm_target_verify"]` flag.
The current flag can remain as a compatibility shim, but all new code should
key off `glm_forward_mode == "target_verify"`.

Implementation constraints:

- Normal `seqlen > 1` prefill must remain unchanged.
- Normal `seqlen == 1` decode must remain unchanged.
- `target_verify` must never silently fall into the generic prefill path.
- If a target-verify backend is unavailable, fail loudly or force the old
  experimental path behind `GLM_MTP_GENERIC_VERIFY=1`.

Validation:

- `python -m py_compile` for touched files.
- Unit-style smoke on a tiny prompt: verify mode produces finite logits and
  hidden states.
- Compare greedy/top-k against sequential decode using margins, not exact
  first-token identity.

Speed gate:

- The new mode must beat current generic verifier by at least 3x before any
  scheduler integration.
- At 2k D2, `target_verify` should be <= `100 ms/window`; target <= `60 ms`.

## Milestone 2 — MLA/DSA Verify Backend

Goal: make GLM MLA target verify decode-shaped instead of prefill-shaped.

Current bad behavior:

- `seqlen > 1` in `MLA.forward_cache_latent()` enters prefill/gather logic.
- It computes DSA top-k for verifier rows.
- It does per-window indexer work and per-query attention over selected keys.
- It is not decode-graph shaped.

Target behavior:

- Use explicit verify positions and cache locations.
- Treat each verify row as a small batch of decode queries over an existing
  cache, not as a prefill chunk.
- Reuse DSA/indexer cache where possible.
- Build or reuse verify top-k metadata once per window.
- Support a fixed D2/D3 shape that can later be CUDA-graphed.

Initial implementation choices:

1. Add a dedicated `forward_cache_latent_target_verify()` in `MLA`.
2. Use the existing paged fused attention kernel as the first attention backend.
3. Keep DSA selection path simple and measured; do not add another attention
   kernel until `pf_idx` and non-attention costs are understood.
4. Preserve hidden-state capture for accepted token draft extension.

Speed instrumentation:

- Keep `_region("tv_*")` regions separate from `pf_*`.
- Required buckets:
  - `tv_lat_proj`
  - `tv_idx`
  - `tv_attn`
  - `tv_vdec`
  - `tv_oproj`
  - `tb_mlp`
  - `tb_forward`

Kill gate:

- If `tv_idx + tv_lat_proj + tb_mlp` still dominates and total target verify is
  > `100 ms/window`, stop. The bottleneck is the full block, not attention.

## Milestone 3 — Verify Cache Commit/Rewind

Goal: manage target and draft caches like SGLang instead of relying on generic
generator side effects.

Needed pieces:

- Verify input token IDs laid out as a block: `[current, draft_0, draft_1, ...]`.
- Explicit output cache slots for verify rows.
- Accept-length computation.
- Commit accepted rows to the target cache.
- Rewind target side state for rejected rows.
- Materialize accepted target hidden states into the draft cache so the next
  draft starts from the accepted target state.

This should initially support:

- batch size 1 only
- top-k 1 / linear draft chain only
- D2 only
- greedy only

Do not implement tree speculation, rejection sampling, multi-user batching, CFG,
or tool-call-specific behavior until D2 speed is proven.

Correctness gate:

- Coherent generation.
- No NUL/repetition collapse.
- Bounded logit metrics/top-k overlap against sequential decode.
- Acceptance accounting correct: accepted + rejected matches drafted tokens.
- Cache state remains valid after both accept and reject cases.

Speed gate:

- Full D2 speculative cycle at 2k must beat sparse baseline by at least 10%.
- If it only matches baseline, stop and reassess. It is not worth the runtime
  complexity yet.

## Milestone 4 — End-to-End Benchmark Gate

Only after Milestones 0-3 pass:

Run the corrected benchmark:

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
GLM_MTP_SGLANG_VERIFY=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 2048 --n_warm 3 --n_meas 24 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2
```

Promotion gate at 2k:

- baseline sparse decode: measured in same process
- MTP D2 decode: >= 1.10x baseline
- acceptance: >= 0.75 on natural text, not padded-only text
- generation: coherent, non-degenerate

Only then run 16k fast-iterate:

- same production fast-iterate env from `AGENTS.md`
- `--lengths 16384 --n_warm 4 --n_meas 48`
- must record prefill and decode
- must check `gen:` line

Promotion gate at 16k:

- decode speedup >= 15% over current baseline
- prefill not materially worse
- coherent generation
- no exact-token identity requirement

## Milestone 5 — Optional Depth/Graph Work

Only after D2 wins:

- test D3
- add CUDA graph replay for fixed verify shapes
- add batch support
- add more aggressive fused kernels if the profiler still shows a specific
  kernel as dominant

Do not test D4+ until D2/D3 are stable and faster.

## Files Likely to Change

Expected ExLlama files:

- `exllamav3/generator/generator.py`
  - add SGLang-style GLM MTP path behind `GLM_MTP_SGLANG_VERIFY=1`
  - keep draft-only-verify as production default until promotion
- `exllamav3/modules/mla.py`
  - add explicit `target_verify` MLA backend
  - keep normal prefill/decode paths unchanged
- `exllamav3/modules/transformer.py`
  - possibly add verify-specific profiling or hidden capture hooks
- `exllamav3/architecture/glm5_moe_dsa_mtp.py`
  - verify draft hidden-state and lm_head sharing semantics
- `GLM/bench_mtp_component_costs.py`
  - new speed-first component benchmark
- `GLM/profile_mtp_target_verify.py`
  - extend region reporting for new `tv_*` buckets
- `GLM/bench_step3_decode_vs_ctx.py`
  - only small benchmark plumbing; avoid turning it into the runtime

## Non-Goals

- Do not change placement.
- Do not chase exact final-logit equality.
- Do not optimize more target-verify attention kernels before the speed gate.
- Do not promote generic `[current, draft...]` verifier.
- Do not make MTP default until 16k fast-iterate is faster and coherent.
- Do not implement tree speculation or multi-user batching before D2 speed is
  proven.

## Expected Failure Modes

1. **Verifier block remains too expensive**
   - If full target block cost cannot get below `100 ms/window` at 2k D2, MTP
     will not beat baseline.
2. **Draft head too expensive**
   - GLM layer 78 is full MLA + MoE. If D2 draft cost is already > `40 ms`,
     target verify must be extremely fast to compensate.
3. **DSA/indexer verify metadata dominates**
   - If `tv_idx` remains near current `~42 ms/window`, reuse or amortization is
     required before full runtime work.
4. **Cache commit correctness gets complex**
   - Keep D2, batch-1, greedy-only until the cache story is proven.
5. **SGLang speed depends on homogeneous TP/SM120 assumptions**
   - ExLlama’s mixed 6000Pro/5090/4090/3090 placement is different. A design
     that wins in SGLang may not win here unless it respects our segmented
     placement.

## Immediate Next Task

Milestone 0/1 and the first Milestone 2 speed gates are complete. The next
session should **not** restart component-cost benchmarking or generic verifier
work.

Recommended next task:

1. Run a corrected 16k natural-text MTP check using
   `GLM/bench_step3_decode_vs_ctx.py` after `013d8b2` so timing attribution is
   valid for multi-token MTP streaming results.
2. Compare against the same-process sparse baseline, recording both prefill and
   decode plus `gen:` quality. Treat exact token identity as diagnostic only.
3. If natural-text acceptance is low or decode does not beat baseline, stop MTP
   speed work for this full-MoE draft head. The likely real speed path would
   need a cheaper draft head or a verifier design that does not pay a full
   target forward per accepted draft token.
4. If natural-text acceptance is high but speed is still close, profile
   `target_verify_single_token` itself by region; do not profile Python loop
   overhead again unless the code shape changes.

**RESULT (2026-07-08):** The natural-text 16k D2 run is complete and triggers
stop condition #3. `acc_rate=0.500` on WikiText-2 test prose, decode `23.92`
tok/s vs `24.32` baseline = `-1.6%`. Both branches coherent. The padded prompt
(`PADDING_TEXT` repeat) inflated acceptance to `1.000`; natural text reveals
realistic `0.500` acceptance, which is too low to amortize the full-MoE draft
head + full-target-forward-per-accepted-draft cost. **MTP speed work is
stopped for this full-MoE draft head.** A real speedup needs a safe seqlen>1
GLM decode verifier, a cheaper (non-MoE/distilled) draft head, or a
CUDA-graphed fixed-shape verify. See the 2026-07-08 natural-text entry in
`GLM/experiment_result.md` and `GLM/logs/glm_mtp_natural_16k_20260708.log`.
Draft-only-verify remains the production-safe correctness default; it just
does not buy speed.
