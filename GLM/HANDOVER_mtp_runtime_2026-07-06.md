# Handover — GLM-5.2 MTP runtime bring-up

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit:** `baf5199 Guard GLM MTP runtime`  
**Continuation of:** `GLM/Fable_handover.md` F5 and `GLM/MTP_Quant.md`

## TL;DR

The MTP weight shard is present and loadable, but active GLM MTP speculative
decode is not correctness-safe yet. The current committed runtime guard makes
GLM MTP a hard no-op when passed as a draft model, so `--mtp` cannot silently
diverge while the verifier path is still under investigation.

Do not promote any MTP speed number yet. The next session should build an
isolated target-only verifier correctness test before trying to re-enable active
drafting.

## Current committed state

Commit `baf5199` includes:

- `GLM/probe_mtp_spec_decode.py`
  - focused load/spec-decode probe for the patched `model.layers.78` MTP shard
  - loads target with F7 tensor_p placement and loads MTP component from the
    same quant directory
  - compares baseline greedy output against MTP greedy output
- `exllamav3/architecture/glm5_moe_dsa_mtp.py`
  - adds `mtp_force_reject=True` to GLM MTP caps
  - fixes `sample_from_state()` to use direct target lm_head when the attached
    target has `loaded_tp=True` from segmented placement but no actual
    `tp_producer`
- `exllamav3/modules/arch_specific/glm5_moe_dsa_mtp.py`
  - fixes token embedding dispatch the same way: segmented LS target without an
    actual TP producer uses the target embedding module directly
- `exllamav3/modules/mla.py`
  - adds `MLA.rewind_speculative(num_tokens)` to rewind GLM DSA side caches
    after rejected speculative tokens
  - currently rewinds `_glm_idx_kcache_len`, clears cached top-k state, and
    clears the DSA gather cache
- `exllamav3/generator/generator.py`
  - treats GLM MTP with `mtp_force_reject` as no draft model at construction
    time
  - keeps speculative rewind hooks in the reject path for the future active-MTP
    fix
- `exllamav3/generator/job.py`
  - skips the MTP full-forward hidden-export prompt path when MTP is force
    disabled
- `GLM/experiment_result.md`
  - logs the MTP runtime bring-up result and conclusion

Untracked local artifacts after the commit:

```text
GLM/logs/glm_mtp_probe_20260706.log
GLM/logs/nsys_f8_32k_gather_current.nsys-rep
GLM/logs/nsys_f8_32k_gather_current.sqlite
```

Leave the nsys artifacts alone unless the next session explicitly needs them.

## What was verified

Syntax and whitespace gates passed:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_spec_decode.py \
  exllamav3/modules/arch_specific/glm5_moe_dsa_mtp.py \
  exllamav3/architecture/glm5_moe_dsa_mtp.py \
  exllamav3/generator/generator.py \
  exllamav3/generator/job.py \
  exllamav3/modules/mla.py

git diff --check
```

MTP load probe was run in tmux:

```text
session: glm-mtp-probe-20260706
log: GLM/logs/glm_mtp_probe_20260706.log
```

Representative command:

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
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_spec_decode.py --tensor_p --max_new_tokens 8 --max_chunk 512
```

Runtime/model:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
MTP shard: model-00030-of-00030.safetensors, model.layers.78.*
placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
reserve: 16,16,5,2,2
cache: 512 tokens for probe
prompt: 29 tokens in probe
GPU mask: CUDA_VISIBLE_DEVICES=0,6,7,2,1
```

Observed:

- MTP component loads successfully on `cuda:0` after target segmented load.
- Draft load time was about 1.8-1.9 seconds in the probe.
- The first failure was dispatch-related: GLM MTP assumed `loaded_tp=True`
  meant a TP producer existed. That is false for segmented LS target placement.
  This is fixed in the committed code.
- After dispatch was fixed, active MTP verifier output could still diverge from
  baseline greedy output.
- Target paged KV rewind alone is not enough for GLM sparse decode because MLA
  keeps DSA indexer/gather side state. `rewind_speculative()` was added for that
  future active-MTP path.

## Current correctness status

Safe:

- Loading the patched MTP component.
- Passing the GLM MTP component into `Generator` without changing generation,
  because `mtp_force_reject` makes it a no-op.
- Reusing the segmented target embedding/lm_head dispatch fixes.
- Keeping the DSA side-cache rewind hook for future speculative reject support.

Unsafe / not promoted:

- Active GLM MTP drafting.
- Any MTP acceptance-rate or speed result.
- The generic multi-token target verifier path under the current sparse/DSA
  latent stack.

Important nuance: the back-to-back in-process probe is useful for load/failure
probing, but it is not yet a final correctness gate. Reusing the target model
and module side state across baseline and MTP generations can itself confuse the
comparison. Build the next verifier test in isolation.

## Why active MTP is disabled

Speculative decode must preserve greedy target output exactly. In this bring-up,
active MTP produced false accepts/divergent output after the dispatch issue was
fixed. Forcing rejection also exposed that GLM DSA maintains side caches outside
the normal paged KV cache.

Until the verifier window is proven token-identical against sequential target
decode, MTP is too risky to leave active. A speed number without token identity
would be misleading, the same class of issue that previously hid behind fast but
corrupted chunked sparse prefill.

## Next session plan

1. Build an isolated target-only verifier test.
   - No draft model at first.
   - Same prompt/state, same target model.
   - Compare one verifier forward over `[current_token, proposed_token]` against
     two sequential single-token target forwards.
   - Check logits and sampled greedy IDs at each position.
   - Run with the same sparse/DSA/b12x env as the fast-iterate stack.

2. Include explicit side-state rewind checks.
   - After a simulated reject, verify paged KV position and each MLA
     `_glm_idx_kcache_len` return to the expected value.
   - Verify cached top-k/gather state is cleared.
   - Then run the next token and compare with a clean sequential target decode.

3. Only after the target verifier is token-identical, re-enable active MTP behind
   a separate env/cap gate.
   - Start with `num_draft_tokens=1`.
   - Use a tiny prompt and 8 generated tokens first.
   - Then run a 16k quality-gated fast-iterate benchmark.

4. If verifier mismatch appears, inspect these first:
   - `last_tokens_only` handling during the verifier forward
   - cache seqlens for the two-token target window
   - RoPE positions for current token vs proposed draft token
   - DSA indexer K-cache append length and positions
   - b12x extend/decode state mutation during rejected tokens
   - whether final norm/exported hidden state for MTP carry is aligned with the
     target token position

## Suggested first command for the next session

Start by reading the relevant docs and committed diff:

```bash
sed -n '1,220p' GLM/HANDOVER_mtp_runtime_2026-07-06.md
sed -n '1,220p' GLM/MTP_Quant.md
git show --stat --oneline baf5199
git show -- GLM/probe_mtp_spec_decode.py \
  exllamav3/architecture/glm5_moe_dsa_mtp.py \
  exllamav3/modules/arch_specific/glm5_moe_dsa_mtp.py \
  exllamav3/generator/generator.py \
  exllamav3/generator/job.py \
  exllamav3/modules/mla.py
```

If running any model probe, use tmux and log output.

## Non-goals for the next session

- Do not tune MTP speed until token identity is proven.
- Do not update the fast-iterate target table for MTP.
- Do not mix MTP work with placement/EP work.
- Do not rerun broad benchmark sweeps; use one focused correctness probe at a
  time.
