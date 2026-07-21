# Handover — Implement the GLM `TARGET_VERIFY` decode-time attention path (MTP speedup enabler)

**Date:** 2026-07-07 +08
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Branch:** `glm5.2-mtp-allocator-fix`
**Latest relevant commits:**
- `4676086 Add guarded GLM MTP generic target verify path`
- `a8af562 Add handover: GLM MTP TARGET_VERIFY decode attention path (Option A)`
- `70833c5 GLM MTP depth sweep 2/3/4 at 16k: strictly worse, not a speedup`
- `3f8aee9 GLM MTP: promote draft-only-verify to production default`

**Goal of the next agent:** implement the fused/tiled multi-token
**`TARGET_VERIFY` decode-time attention kernel** for GLM MLA so the generic
speculative verifier window (`iterate_gen` with draft tokens) becomes fast. The
Python/Torch gather prototype in `4676086` proves the control plumbing works,
but it is not performant and is intentionally env-gated.

---

## 2026-07-07 late update — what is already done and what remains

Commit `4676086` implemented a correctness/scaffolding prototype:

- `GLM_MTP_GENERIC_VERIFY=1` now routes GLM MTP through the generic
  `[current, draft...]` verifier window. Production default remains
  draft-only-verify unless this env is set.
- Generic MTP target forwards set `glm_target_verify=True` and
  `glm_target_verify_num_tokens=N+1`.
- Rejection now rewinds the MTP draft-side module state via
  `rewind_mtp_draft_model(rejected)`.
- `MLA.forward_cache_latent()` treats `glm_target_verify && seqlen > 1` as a
  target-verify path by forcing DSA top-k and the existing per-query BF16 gather
  attention path.
- `GLM/bench_step3_decode_vs_ctx.py` labels generic vs draft-only MTP correctly.

Validation from `GLM/experiment_result.md` entry
`2026-07-07 22:46 +08 — Env-gated GLM MTP generic target-verify prototype`:

- Strict target-verifier probe:
  `/home/remichu/logs/glm-mtp-targetverify-smoke.log`
  - command: `GLM/probe_mtp_target_verifier.py --target_verify_window --tensor_p --max_chunk 2048 --reserve 16,16,5,2,2`
  - greedy/top-k matched for the tested 2-token window:
    oracle top0 `[565, 14364, 13865, 15680, 334]`;
    verifier top0 `[565, 14364, 13865, 334, 15680]`;
    oracle/verifier next top1 both started `[26582, 10864, 86748, 12098, 9604]`
  - strict logit equality still failed:
    `diff_current=4.7373`, `diff_next=2.20898`;
    first traced hidden drift above `1e-3` at layer 27.
- Generic MTP smoke:
  `/home/remichu/logs/glm-mtp-generic-2k-smoke.log`
  - command: `GLM_MTP_GENERIC_VERIFY=1 GLM/bench_step3_decode_vs_ctx.py ... --lengths 2048 --n_warm 1 --n_meas 6 --sparse_only --mtp --num_draft_tokens 2`
  - baseline sparse at 2k: prefill `345.9 tok/s`, TTFT `5921 ms`,
    decode `25.44 tok/s`, coherent text
    `' water as the sun climbs above'`
  - generic MTP depth-2: prefill `434.4 tok/s`, TTFT `4715 ms`,
    decode `0.11 tok/s`, accepted `2`, rejected `0`, acc_rate `1.000`,
    coherent text `' water as the sun'`

**Conclusion:** do not rerun or tune the Python/Torch gather prototype hoping
for speed. It is a functional scaffold only. The next implementation step is a
custom fused/tiled target-verify attention/indexer path in `exllamav3_ext`, like
SGLang's DG-native `target_verify` path. Keep all generic verifier use behind
`GLM_MTP_GENERIC_VERIFY=1` until it beats the 16k baseline with coherent
generation.

---

## TL;DR — why this work is needed

GLM MTP was promoted to production (commit `3f8aee9`) via the **draft-only-verify**
path (`iterate_mtp_draft_only_verify_gen`), which verifies each drafted token
with a sequential single-token target forward. That path is **correct** but
**structurally cannot beat the non-MTP baseline** at any draft depth:

| depth | decode tok/s | vs baseline 24.36 | acc_rate |
|---|---:|---:|---:|
| baseline | 24.36 | — | — |
| 1 | 12.93 | −44% | 1.000 |
| 2 | 8.59 | −65% | 1.000 |
| 3 | 6.22 | −75% | 1.000 |
| 4 | 3.71 | −85% | 1.000 |

Reason: draft-only-verify does one full draft-MoE forward + one full target
verify forward **per accepted draft token** — no multi-draft-per-forward
amortization. Classic speculative decoding only wins by verifying N drafted
tokens in **one** target forward. The generic `[current, draft...]` seqlen>1
verifier window would give that, but it is currently **unsafe/slow for GLM**
because MLA conflates `seqlen>1` with prefill. **The fix is to give MLA a
real decode-time `seqlen>1` attention path** — exactly what SGLang did.

---

## What SGLang does (the reference implementation to follow)

SGLang source is checked out locally at `/mnt/nvme2n1/gallama2/minimaxm3/sglang`.
Read these files in this order:

1. `python/sglang/srt/speculative/frozen_kv_mtp_worker_v2.py` — the GLM/DeepSeek
   NextN draft worker ("Frozen-KV MTP" = draft head reads target KV read-only,
   owns no KV; same as our `attach_to`/borrowed-lm_head design).
2. `python/sglang/srt/speculative/eagle_worker_v2.py:1447` — `def verify`:
   the verify step runs **ONE** target forward over `[bonus_token, draft_1 … draft_N]`:
   ```python
   verify_input.num_tokens_per_req = self.speculative_num_steps + 1   # bonus + N drafts
   forward_batch_output = self.target_worker.forward_batch_generation(
       batch=None, forward_batch=verify_forward_batch, is_verify=True)
   ```
   Then reject-samples all positions in one pass. This is the multi-draft-per-forward
   amortization we lack.
3. `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` — **`is_target_verify()`
   is a first-class forward mode** with dedicated branches at lines 136, 809, 834,
   1856, 1952, 2138. Critically, lines 824–834 implement a **"DG-native"
   `q=[B,next_n,H,D]` path for target_verify with next_n≥2** ("bigger MMA tile,
   fewer atoms") — a tiled MMA kernel tuned for the multi-token verify shape.
4. `python/sglang/srt/layers/attention/dsa/dsa_backend_mtp_precompute.py` —
   `_precompute_target_verify_mode` (line 236) + the fused
   `fused_dsa_target_verify_metadata` CUDA kernel. Target_verify has its own
   page-table / seqlen / cu_seqlens layout (NOT the prefill layout).
5. `python/sglang/srt/layers/attention/dsa/dsa_mtp_verification.py` — confirms
   three distinct modes (`decode`, `target_verify`, `draft_extend`) each with
   different metadata handling.

**Key architectural lesson:** SGLang did NOT make `seqlen>1` "just work" in the
existing decode kernel. It added a **third attention mode** with its own
metadata precompute and a purpose-built tiled kernel, so the verifier window
pays roughly N× the decode cost (tiled MMA over the paged/sparse cache), NOT
the prefill cost (full `[s,nH,T]` dense scoring). That distinction is the whole
game.

---

## The GLM MLA problem (concrete, with line refs)

File: `exllamav3/modules/mla.py`. The cached latent decode path is
`forward_cache_latent` (entry ~line 2974). It treats `seqlen` as a binary:

- **`seqlen == 1` → "decode"**: the fused b12x FP8 decode kernel
  (`forward_cache_latent_b12x`, returns at line 3047) or the dense BF16 latent
  SDPA loop, both tuned for a single query. These are the fast paths with CUDA
  graphs gated on `seqlen == 1`.
- **`seqlen > 1` → "prefill"**: `forward_cache_latent_b12x_extend` (sparse
  prefill, returns at line 3053, gated `not target_verify`) OR the dense causal
  SDPA loop (~line 3230, applies a causal mask at ~line 3276) with the full
  indexer scoring path.

Concretely, a decode-time `seqlen = 1+N` verifier window today:
- skips the b12x decode kernel (line 3046 is `seqlen == 1`),
- skips b12x extend (line 3049 is `not target_verify` — currently disabled for
  safety),
- skips the sparse/gather decode selection (`prefill_gather` line 3082 is
  `not target_verify`),
- falls into the dense causal prefill loop: materializes the full
  `[s, nH, T]` indexer scoring tensor (the OOM-prone path warned at lines
  3085–3086), pays prefill matmul cost, and bypasses every `seqlen == 1`-only
  CUDA-graph decode fast path.

The param `glm_target_verify` / `glm_target_verify_num_tokens` already exists
(generator sets them at `exllamav3/generator/generator.py:743-744` for the
draft-only-verify path) and is read in MLA (`target_verify` at
`mla.py:2992`, used at 3049, 3082, 3225). But MLA only uses it to **suppress**
the broken prefill paths — it has no actual efficient target-verify attention.
The existing generic-verifier `iterate_gen` accept/reject loop
(`generator.py:1087-1118`) and the MTP hidden-capture block (`generator.py:1155-1182`)
are already wired and would work once the attention path is correct.

---

## MoE determinism note (do NOT re-litigate)

The bsz>1 verifier window takes the fused `ext.exl3_moe` atomicAdd path only
when `bsz >= f_threshold`. For GLM `f_threshold = min(num_experts //
num_experts_per_tok, 4) = min(256//8, 4) = 4`
(`exllamav3/modules/block_sparse_mlp.py:345,899`). A depth-N verifier window
fed as `bsz=1, seqlen=1+N` keeps `bsz < 4` → stays on the deterministic bsz=1
GEMV reduce. The prefill MoE atomicAdd nondeterminism is ACCEPTED for
production (AGENTS.md); decode is bit-exact. Do not gate this work on MoE
determinism — that decision is already made and logged.

---

## Implementation plan (proposed)

### Phase 0 — start from the committed guarded scaffold

Do **not** add another temporary generator bypass. Use the existing env:

```bash
GLM_MTP_GENERIC_VERIFY=1
```

This activates the generic `[current, draft...]` verifier window and the
current Torch/BF16 gather target-verify path. Use it only for correctness and
kernel integration tests. Production default remains draft-only-verify.

### Phase 1 — replace the Torch gather prototype with a fused target-verify kernel

In `forward_cache_latent`, the current `target_verify_window` branch is only a
placeholder: it forces `prefill_gather=True`, then loops through per-query
Torch `bmm`/softmax work. Replace that with a custom fused/tiled target-verify
path. Mirror SGLang's three-way split: this should be a third mode alongside
decode and prefill, NOT a special case of either. Concretely:

- **Input shape:** `bsz=1, seqlen = 1 + N` (bonus + N drafts). Keep `bsz=1` so
  MoE stays on the deterministic GEMV path (see note above).
- **Selection/indexer:** do not materialize `[s,nH,T]`. Either reuse the
  existing streamed top-k helper as a first kernel-feeding path, or add a fused
  multi-query indexer score/top-k kernel. The final target is SGLang-style
  tiled scoring over `q=[B,next_n,H,D]`, not the current Python/Torch loops.
- **Attention math:** causal/tree mask over `[1+N, top_k_keys]`: token `i`
  attends to keys `[0 .. cs+i]` (causal) or the draft-tree mask. Use the BF16
  latent gather path as the numerical reference, but run the actual score,
  softmax, and PV accumulation in a fused/tiled kernel.
- **KV write:** write the N+1 new latent rows into the paged cache the same way
  decode writes one row (`_latent_write_paged`), just looped/seqlen>1.
- **V-decompress:** initially keep the existing `out_pv @ wv_b` path after the
  kernel returns `[H,seqlen,512]`. Only fuse V-decompress later if profiling
  says it is the next bottleneck.
- Gate the fused path on `params.get("glm_target_verify")`, `seqlen > 1`, and a
  new env such as `GLM_TARGET_VERIFY_FUSED=1`; keep the Torch gather fallback
  for comparison.

The SGLang `dsa_indexer.py:824-834` "DG-native q=[B,next_n,H,D]" path is the
template for the tiled multi-query attention. The SGLang
`fused_dsa_target_verify_metadata` kernel is the template for the metadata
precompute.

### Phase 2 — validate the fused kernel against the Torch fallback

Correctness should compare fused target-verify against the committed Torch
target-verify fallback first, then against sequential decode:

- same greedy token and strong top-k overlap for the verifier window;
- bounded logit metrics and margins;
- coherent generation with sane accept/reject accounting;
- no exact first-token identity gate.

### Phase 3 — validate + benchmark
- **Correctness gate (per AGENTS.md accepted-nondeterminism policy):** coherent,
  non-degenerate generation + bounded logit metrics + top-k overlap. Do NOT gate
  on exact first-token identity (the 334/14364 flip is accepted prefill drift).
  The meaningful correctness check is: MTP greedy output is a coherent
  continuation, and the verifier accepts/rejects sanely (acceptance 0.4–0.9 on
  natural text, not a degenerate 1.0 echo).
- **Speed:** `GLM/bench_step3_decode_vs_ctx.py --mtp --num_draft_tokens 2,3,4`
  (already supports comma-separated depth sweep). Target: beat the 24.36 tok/s
  16k baseline. The generic window should amortize, so depth 2–4 should now be
  *faster* than baseline if acceptance is reasonable (the theoretical ceiling is
  roughly `(1+N*acc) / (1 + N*draft_cost/target_cost)`).
- Run at 16k first (the fast-iterate target), then 32k/64k if 16k wins.

### Phase 4 — log + commit
- `GLM/experiment_result.md`: record command/env/GPUs/placement, prefill+decode
  tok/s (BOTH columns, mandatory), acceptance rate, quality, conclusion.
- `AGENTS.md`: update the "GLM MTP status" section from "draft-only-verify,
  net slowdown" to the new status once it's a verified speedup.
- Commit policy: incremental commits are fine (active working mode).

---

## Files you will touch

- `exllamav3/modules/mla.py` — route `target_verify_window` to the fused kernel
  when enabled, keep the current Torch gather path as fallback/reference.
- `exllamav3/exllamav3_ext/` — add the fused/tiled target-verify attention
  kernel and Python binding. Inspect existing GLM fused MLA/indexer kernels
  before adding a new API.
- `exllamav3/modules/mla.py` indexer helpers (`_glm_indexer_forward`,
  `_glm_dsa_topk`) if you add a fused multi-query indexer score/top-k kernel.
- `GLM/probe_mtp_target_verifier.py` — useful for comparing sequential decode,
  Torch target-verify fallback, and fused target-verify. Add a path toggle if
  needed.
- `GLM/bench_step3_decode_vs_ctx.py` — already has `--mtp` and
  `--num_draft_tokens`; labels generic mode correctly after `4676086`.

## Reference files (read-only)

- SGLang: `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/frozen_kv_mtp_worker_v2.py`,
  `.../eagle_worker_v2.py` (`verify` at line 1447),
  `.../layers/attention/dsa/dsa_indexer.py` (target_verify branches),
  `.../layers/attention/dsa/dsa_backend_mtp_precompute.py`,
  `.../layers/attention/dsa/dsa_mtp_verification.py`.
- vLLM (alternate reference): `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/model_executor/models/glm4_moe_lite_mtp.py`,
  `.../glm4_moe_mtp.py`.

## Reproduction environment

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
# full sparse stack (the production 16k config from AGENTS.md fast-iterate):
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
GLM_IDX_RECONSTRUCT=wq_b
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
```
Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`
Placement: `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`, `--tensor_p`, reserve
`16,16,5,2,2`. GPUs (logical cuda): 0=RTX PRO 6000, 1=RTX PRO 6000, 2=RTX 5090,
3=RTX 4090, 4=RTX 3090.

Benchmark command (one run = baseline + depth sweep, both prefill+decode + quality):
```bash
... GLM/bench_step3_decode_vs_ctx.py -m <model> \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2,3,4
```
**Always check the `gen:` line** — a speed number without coherent generation
does not count (mandatory per AGENTS.md).

## Non-goals / guardrails

- Do NOT re-enable the generic verifier window for GLM until Phase 1's MLA path
  is correct and validated. The current force-reject/draft-only-verify default
  is correct and must stay the production default until then.
- Do NOT gate correctness on exact first-token identity (accepted prefill
  nondeterminism — see AGENTS.md "GLM target prefill MoE nondeterminism is
  ACCEPTED for production").
- Do NOT change layer placement (PAUSED per AGENTS.md).
- Do NOT pursue depth tuning on the current draft-only-verify path — it is
  conclusively a monotonic slowdown (the table above). Depth only helps once
  the generic batched verify works.
- The draft head is a full MoE block, so even with batched verify the draft
  loop is expensive — but the *target* side amortization (one forward for N
  drafts) is the dominant term and is what this work unlocks.
