# RECOMMENDATION — Can GLM-5.2 DFlash be made to give a speed win? (2026-07-11)

**Scope:** the GLM-5.2 DFlash path in this repo (`UCloud-org/GLM-5.2-FP8-DFlash`
drafter, EXL3 4.0bpw MUL1 quant, against the production GLM-5.2 3.0bpw MUL1
target at 32k sparse), reviewed against the reference implementations in
`../sglang/python/sglang/srt/speculative/dflash_worker_v2.py` +
`srt/models/dflash.py` and `../../minimaxm3/vllm/vllm/v1/spec_decode/dflash.py` +
`model_executor/models/qwen3_dflash.py`.

**TL;DR:** Not from the verifier or runtime side. The implementation is
structurally faithful to the SGLang/vLLM design; the loss is pure
acceptance economics. At the measured acceptance
(`a1/a2/a3 = 0.593/0.148/0.037`, T=1.778) **every window size loses even if
the draft forward and all bookkeeping were free**, because the cheapest
possible verify window (S=2, 83.4 ms production / 72.2 ms matched) already
exceeds the break-even budget (T(S2)=1.593 × 46.4 ms = 73.9 ms). No kernel,
graph, or MoE work changes that inequality. The only paths to a win raise
acceptance first; two of them are cheap probes worth running, one of them
(code-workload gate) could flip the decision this week.

---

## 1. The arithmetic that closes the runtime-engineering door

Measured on the corrected export IDs (commit `a488e52`), production stack,
32k natural text (entries 14:17–14:46 in `GLM/experiment_result.md`):

| Quantity | Value |
|---|---|
| Baseline decode | 21.56 tok/s = **46.4 ms/token** |
| Verify window cost, production eager | S2 **83.4**, S4 **131.5–144.2**, S8 **165.3**, S16 **209.9 ms** |
| Acceptance (D3 gate) | a1=0.593, a2=0.148, a3=0.037 → **T=1.778** |
| DFlash decode | 11.07 tok/s (−48.7%) |

Break-even condition: `verify(S) + draft + bookkeeping < T(S) × 46.4 ms`.

- S=2: T=1.593 → budget **73.9 ms**; verify alone is 83.4 ms. Loses.
- S=4: T=1.778 → budget **82.5 ms**; verify alone is 131.5 ms. Loses.
- S=8/16: T saturates at ~1.78 (a4+ ≈ 0); budgets stay ≤83 ms vs 165–210 ms.

Two consequences:

1. **There is no window size that wins at this acceptance**, even assuming a
   zero-cost draft forward and free acceptance bookkeeping.
2. The theoretical floor for any S≥2 window through 78 sparse-MoE layers on
   8 GPUs is one decode-step-equivalent (~46 ms — never achievable; measured
   floor is 72 ms matched-stack S2). Even at that impossible floor,
   T=1.778 gives at most ~1.4×; at the real S2 floor it gives ~1.0×.

So the question "can the verifier/dflash implementation be optimized into a
win" has a definite answer: **no**. Acceptance must roughly double first.
For reference, with geometric per-position acceptance ρ: winning at the
current S8 cost needs T>3.56 → ρ≈0.75; with grouped-MoE bringing S8 to
~120 ms, T>2.59 → ρ≈0.62. Our measured conditional acceptance after
position 1 is **0.25**. That is a checkpoint/target-alignment gap, not a
tuning gap.

## 2. Cross-check vs SGLang/vLLM: no missing acceptance-side mechanism

I diffed our draft path against both references. Every acceptance-relevant
design point matches; the reference deltas are all speed-side.

Matches (acceptance-relevant):

- Block input = `[bonus_token, mask×15]` through the **target embedding**
  (`dflash_worker_v2.py:1394-1449` ↔ `modules/arch_specific/dflash.py:84-99`);
  mask_token_id 154821 is in-vocab.
- Draft positions = `prefix_len + [0..15]`: sglang `_prepare_dflash_draft_block`
  ↔ our `prepare_flash_attn` deriving `positions = cache_seqlens`
  (`modules/attn.py:100,112`), applied per-row in RoPE.
- Non-causal (bidirectional) draft attention on all 5 layers: sglang
  `AttentionType.ENCODER_ONLY` ↔ our `flash_attn_with_kvcache(causal=False)`
  (`modules/arch_specific/dflash.py:346-356`). Checkpoint has no sliding
  layers (`layer_types` all `full_attention`).
- ctx-feature projection order `fc → hidden_norm` (sglang
  `models/dflash.py:355-367` ↔ `architecture/dflash.py:230-232`), final
  `norm` → target `lm_head`, and row-0 crop before drafting
  (`generator.py:1003` ↔ sglang `hidden_states[:, 1:, :]`).
- Draft KV materialized from target hidden states with k-norm + RoPE at
  committed positions, overwriting the block rows after acceptance
  (`architecture/dflash.py:200-274` ↔ sglang
  `_append_target_hidden_to_draft_kv_by_loc`); rows past the accepted prefix
  are dead and rewound identically.
- Greedy accept = draft token vs target argmax, bonus token seeds the next
  block — identical semantics.
- RoPE theta 8e6 is read from the nested `rope_parameters` key
  (`model/config.py:217`), so no silent-default theta bug.
- Target-state taps `[1,20,38,56,75]` post-block: the HF `+1` tuple offset
  was the one real divergence and is already fixed (`a488e52`), lifting T
  from 1.455 → 1.778.

Reference deltas (speed-side only, irrelevant until acceptance recovers):
draft forward + folded greedy lm_head inside one CUDA graph
(`_DflashDraftSampler`), target verify inside the decode graph
(TARGET_VERIFY), Triton fused ctx-KV materialization
(`FusedKVMaterializeHelper`), Triton accept/bonus kernel, overlap
scheduling, and the optional compact draft window
(`speculative_draft_window_size`, an approximation that clamps draft
context — also the fix for the 5 GiB draft KV at 64k).

Conclusion: the low acceptance is **not** an implementation trick we
missed. It comes from feeding an FP8-trained drafter with EXL3-3.0bpw
target states and verifying against the 3.0bpw target's argmax, and/or from
the workload (WikiText prose vs the model card's code/math-heavy 3–8
accepted lengths).

## 3. Recommended actions, in order

### 3.1 One code-workload gate (cheap, could flip the decision)

The model card's accepted lengths (3–8) are workload-dependent and
code/math-heavy; all our gates used WikiText-2 prose, plausibly the worst
case. Rerun the exact corrected D3/D15 gate
(`bench_step3_decode_vs_ctx.py --dflash_model_dir ... --natural_text` →
swap in a 32k code-continuation prompt) and record the a-profile.
- If T ≥ 3 on code: DFlash is a **workload-conditional win** — proceed to
  the §3.3 speed list and promote it for code-style serving only.
- If T < 2 on code too: the checkpoint/target alignment is broken globally;
  go to §3.2.

### 3.2 One reference-state probe (settles blame: quant drift vs residual bug)

Run the HF reference GLM-5.2 (BF16, CPU offload, one forward on the
existing 4k fixture prompt) and capture the five post-block states plus
final logits. Then, using `probe_dflash_quant_acceptance.py` infrastructure:
1. **Cosine-compare** reference states vs our exported states per tap layer.
   Validates the export convention end-to-end and quantifies 3.0bpw drift
   (expect drift to grow sharply by layer 75).
2. **Feed reference states into our drafter** and score acceptance against
   the *reference* argmax. If a1 recovers to ~0.8, our draft implementation
   is fully exonerated and the loss is 3.0bpw target drift; if a1 stays ~0,
   there is still a draft-side bug worth bisecting against the HF drafter
   module on identical inputs.
3. **Top-1 agreement** of our target vs reference on the same 16 steps —
   this number is a hard ceiling on a1 for any drafter.

### 3.3 Only if acceptance recovers (T ≥ 3): ranked speed work

1. **Grouped small-S MoE, 32 → 128 expert slots, for S=4–16.** The S4
   profile ranks transformer MLP 62.1 ms and MoE experts 52.7 ms far above
   b12x attention (22.8) and indexer (17.1); the +56 ms S2→S4 cost cliff is
   the grouped-path cutoff. Target: S8 ≤ ~120 ms.
2. **DFlash prompt prefill through the F7 wavefront pipeline** (plan Phase
   6). Sequential ingestion is 4.24× TTFT (94.3 s vs 22.2 s) and blocks any
   promotion regardless of decode.
3. **Draft-side trims** (~10–20 ms/window): compute lm_head only for rows
   1..15 instead of all 16 then cropping (`generator.py:1000-1003`); keep
   embedding/lm_head hops off the all-LS device path; port sglang's fused
   ctx-KV materialization (one batched KV GEMM + single kernel instead of
   the per-layer loop in `update_kv_from_target`).
4. **Compact draft window** (sglang `speculative_draft_window_size`
   equivalent) before any 64k gate: bounds the 5 GiB FP16 draft KV and the
   draft attention cost; needs its own acceptance A/B since it is an
   approximation.
5. **Verify-window CUDA graph last**, per plan §13, given the outer-graph
   quality history.

### 3.4 If §3.1 and §3.2 both fail: the two "materially new levers"

Per the plan's stop condition, do not resume without one of these:

- **Re-align the drafter to the EXL3 target.** Harvest (five-state, next
  token) pairs from the production 3.0bpw target offline and fine-tune the
  1.8B drafter (BF16, fits one PRO 6000). This directly fixes the training/
  serving state mismatch and is the highest-leverage acceptance fix
  available locally. Multi-day effort; only justified if §3.2 shows drift
  is the cause and §3.1 shows no workload rescue.
- **Gate against a 4.0bpw target** when the 4.0bpw idx-mul1-hq8 build is
  usable: higher-fidelity states and argmax raise both the drafter input
  quality and the a1 ceiling. One fixture-level a1 measurement quantifies
  what 3.0bpw costs before committing to placement work.

## 4. Bottom line

Keep the STOP for the current 3.0bpw + WikiText configuration — the
measured numbers close every runtime-optimization route. Before archiving
DFlash, spend the two cheap probes: **one code-workload gate (§3.1)** and
**one reference-state probe (§3.2)**. They are hours each, they attribute
the acceptance loss decisively (workload vs quant drift vs residual bug),
and §3.1 alone could turn DFlash into a legitimate workload-conditional
speed win with the verifier we already have.
