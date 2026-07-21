# GLM-5.2 MTP Conclusion — Stop Here

**Date:** 2026-07-08 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-mtp-allocator-fix`  
**Decision:** stop GLM-5.2 MTP speed work for now; continue with other higher-ROI serving/runtime work.

---

## TL;DR

GLM-5.2 MTP is correct enough to keep as experimental infrastructure, but it is **not a practical speed path** with the current verifier and draft-head setup.

The project should stop spending time on incremental MTP optimization. The current production recommendation remains the normal sparse/hybrid GLM decode baseline, plus serving-level work such as prompt-cache auditing, stable conversation prefixes, and runtime reliability.

---

## What we proved

### 1. Draft-only-verify is correctness-safe but not a speedup

Draft-only-verify uses sequential `seqlen == 1` target forwards. This avoids the unsafe generic GLM verifier window, but it does not amortize target forwards.

16k natural-text result:

| path | prefill tok/s | TTFT | decode tok/s | acc_rate | result |
|---|---:|---:|---:|---:|---|
| sparse baseline | 1335.5 | 12.268s | **24.32** | — | coherent |
| D2 draft-only-verify | 617.2 | 26.544s | **23.92** | 0.500 | coherent, **-1.6%** |

Conclusion: draft-only MTP is safe as a diagnostic/correctness path, but not worth promoting for speed.

### 2. Generic seqlen>1 target verify is far too slow

16k natural-text end-to-end result with graphed generic verify:

| path | prefill tok/s | TTFT | decode tok/s | acc_rate | result |
|---|---:|---:|---:|---:|---|
| sparse baseline | 1339.2 | 12.234s | **24.22** | — | coherent |
| D2 generic graphed verify | 618.5 | 26.491s | **9.28** | 0.700 | coherent, **-61.7%** |

16k D2 verifier profile:

| region | ms/window |
|---|---:|
| `tv_model_forward` | **290.5** |
| `tb_forward` | 267.9 |
| `tv_attn` | 72.6 |
| `tb_mlp` | 52.0 |
| `tv_idx` | 37.2 |
| `tv_lat_proj` | 22.7 |
| `tv_vdec` | 8.1 |
| `tv_oproj` | 2.4 |

The verifier needs roughly **≤90–100 ms/window** at 16k D2 to be competitive. Current generic verify is about **3× too slow** before draft cost is considered.

### 3. BMM target-verify attention helps only modestly

We implemented experimental `GLM_MTP_TV_BMM_ATTN=1` as diagnostic infrastructure:

- direct paged latent-cache gather;
- batched fp16 `torch.bmm` for QK/PV;
- fp32 mask/softmax;
- explicit opt-in only, no default/runtime promotion.

2k natural-text microbench:

| backend | depth | mean ms/window | gate | ideal emit tok/s | acc_rate | generation |
|---|---:|---:|---|---:|---:|---|
| BMM | D2 | **70.55** | PASS | 42.52 | 0.600 | coherent short output |
| scalar fused | D2 | 79.45 | PASS | 37.76 | 0.600 | same coherent short output |
| BMM | D3 | 113.43 | FAIL | 35.26 | 0.444 | coherent short output |
| scalar fused | D3 | 114.53 | FAIL | 34.93 | 0.444 | same coherent short output |

BMM is useful diagnostic infrastructure, but the improvement is too small to change the 16k conclusion. Attention alone is not the whole blocker.

### 4. Draft head replacement alone would not fix the issue

DFlash or another distilled/cheap draft head may be a good future draft-side direction, but it cannot compensate for a ~290 ms target verifier.

At 16k baseline ~24 tok/s, one token is ~41 ms. With D2 acceptance around 0.7, a verifier window emits around 2.4 tokens on average, so the rough break-even budget is:

```text
C_draft + C_verify < 2.4 * 41 ms ~= 99 ms/window
```

Even if DFlash made the draft side almost free, the current verifier alone is ~290 ms/window, so MTP would still lose badly.

---

## Why SGLang/vLLM can be faster, and why copying them is non-trivial

SGLang and vLLM do not make verifier cost disappear. They make target verification use the same highly optimized target-model serving path:

```text
scheduler -> fixed verify batch -> optimized target forward -> GPU rejection sampler
```

They rely on:

- fixed-shape target-verify batches;
- full CUDA graph replay;
- optimized FlashAttention/FlashInfer/MLA attention backends;
- GPU-side accept/reject logic;
- TP/EP integrated into the target model path;
- cheap EAGLE/DFlash-style draft models.

We copied parts of this architecture, but GLM-5.2 in ExLlama still has hard verifier costs around MLA + DSA:

- DSA/indexer work is expensive in the verifier window;
- MLA target verify still behaves too much like prefill/extend work;
- sparse MLA verifier kernels are not at vLLM/SGLang serving-engine maturity;
- mixed 6000Pro/5090/4090/3090 placement complicates graph/TP behavior;
- the shipped GLM MTP head is not a cheap draft model.

Copying SGLang/vLLM fully would be a larger serving-engine project, not a small optimization patch.

---

## Final decision

Stop MTP speed work here.

Keep the following as experimental/diagnostic infrastructure:

- `GLM/bench_mtp_verify_window.py`
- `GLM/profile_mtp_target_verify.py`
- `GLM/bench_mtp_component_costs.py`
- `GLM_MTP_TV_BMM_ATTN=1`
- `GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_GRAPH=1 GLM_TARGET_VERIFY_FUSED=1`

Do **not** promote:

- generic seqlen>1 target verify;
- BMM verifier attention;
- MTP as a speed default.

Production/default behavior should remain normal GLM sparse/hybrid decode. Draft-only-verify may remain available for correctness diagnostics, but it is not a speed feature.

---

## If MTP is ever reopened

Only reopen MTP if we commit to the full stack, not incremental tweaks:

1. Build a true GLM fast target-verify backend, closer to SGLang/vLLM:
   - fixed-shape batched verifier;
   - optimized sparse MLA/DSA kernels;
   - graph-safe metadata;
   - GPU-side accept/reject.
2. Use or train a cheap draft model:
   - DFlash/EAGLE-style;
   - distilled dense/non-MoE head;
   - acceptance validated on natural text, not padded prompts.
3. Gate on 16k natural-text end-to-end speed, not isolated kernel speed:
   - must beat sparse baseline decode with coherent generation;
   - must report both prefill and decode;
   - no exact-token determinism requirement.

Until then, do not spend more time on BMM/indexer-only/attention-only verifier tuning. The measured economics do not support a speed win.

---

## Recommended next work

Move to higher-ROI GLM serving/runtime work:

1. Audit current GLM serving prompt-cache behavior:
   - `use_prompt_cache: true`;
   - `use_partial_prompt_cache: false` for GLM correctness;
   - verify actual `cache_tok` and TTFT on repeated long-prefix calls.
2. Stabilize Jarvis conversation prompt structure:
   - stable system prefix;
   - dynamic suffix separated from reusable prefix;
   - avoid timestamps/random IDs inside cached prefix.
3. Continue production serving validation:
   - coherent multi-turn behavior;
   - stable long-context cache reuse;
   - reliable API latency and streaming.

This should produce practical user-visible speed/latency gains sooner than continuing MTP.
