# Handover - GLM-5.2 MTP target-verify implementation

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commit at handover:** `1dd7102 Add GLM sequential MTP verifier probe`
**Primary prior handovers:**

- `GLM/HANDOVER_mtp_runtime_2026-07-06.md`
- `GLM/HANDOVER_mtp_verifier_correctness_2026-07-06.md`
- `GLM/HANDOVER_mtp_verifier_trace_2026-07-06.md`

## Goal

Implement GLM-5.2 MTP target verification safely in ExLlamaV3.

Do **not** remove the current MTP guard immediately. Active GLM MTP remains
disabled by `mtp_force_reject=True` in
`exllamav3/architecture/glm5_moe_dsa_mtp.py` until a target-only verifier probe
proves that the verifier path is target-identical to normal greedy target
decode.

The next implementation should follow the SGLang idea: add a dedicated
target-verify mode. Do not try to reuse a normal `seqlen > 1` forward as the
verifier.

## Current status

The MTP draft head can load. Active GLM MTP is still guarded by
`mtp_force_reject=True`; do not remove that guard yet.

### Completed first milestone: sequential verifier oracle

Commit `1dd7102` added `--sequential_verifier --num_draft_tokens 1` to
`GLM/probe_mtp_target_verifier.py`.

Passing run:

- tmux session: `glm-mtp-seqver-20260706`
- log: `GLM/logs/glm_mtp_sequential_verifier_20260706d.log`
- command mode: `--tensor_p --max_chunk 512 --sequential_verifier --num_draft_tokens 1`
- result: oracle draft token `565`, verifier target token `565`, next token
  `26582`
- logits: `diff_current=0`, `diff_next=0`
- traced layers `0,27,58,59,68,76,77`: exact hidden-state match, no first bad
  layer
- both verifier calls stayed decode-style: `_glm_dsa_topk=False`

Important implementation detail: the passing sequential verifier does **not**
compare two independently prefilling caches and does **not** branch by changing
the block-table page. Both of those were tried and failed:

- independent short prefills diverged after layer 27 under the segmented
  pipeline state
- page-1 branch cloning failed from layer 0 and produced nonsense top logits

The passing version prefills once, snapshots the actual cache tensors plus GLM
MLA side state (`_glm_idx_kcache`, cached top-k/gather state, b12x cache), runs
the oracle, restores the prefix state, then runs the sequential verifier on the
same cache positions.

### Still unsafe: normal multi-token verifier window

The older target-only probes showed:

1. With `GLM_DSA_PREFILL_GATHER=1`, a normal two-token verifier window enters a
   different path from sequential decode. Sequential `seqlen == 1` decode has
   `_glm_dsa_topk=False`; the two-token verifier has `_glm_dsa_topk=True`.
2. With `GLM_DSA_PREFILL_GATHER=0`, the obvious top-k mismatch is removed, but
   logits still diverge.
3. Inside-block traces show the mismatch is not local to layer 24. Tiny drift is
   visible from the earliest sampled layers and is amplified by norms/residual
   depth. This points to a generic path/metadata/mask/cache-order mismatch, not
   a single bad MoE or MLA layer.

Conclusion: a normal ExLlama `forward([current, draft])` is not equivalent to
two sequential target decode calls. It is the wrong verifier primitive.

Next work should start from the passing sequential verifier and implement a real
multi-token target-verify mode. Do not treat the old two-token window as fixed
just because the sequential fallback now passes.

## Why SGLang works

SGLang does not just run the target on a plain multi-token chunk.

Relevant local source:

- `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/model_executor/forward_batch_info.py`
  - `ForwardMode.TARGET_VERIFY` is a distinct forward mode.
  - Target verify is treated as decode/cuda-graph capable, while still using
    spec-provided positions when present.
- `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/layers/attention/dsa/dsa_backend_mtp_precompute.py`
  - `_precompute_target_verify_mode()` builds special DSA target-verify
    metadata.
  - It expands verify rows to `bs * speculative_num_draft_tokens`.
  - It computes FlashMLA/DSA metadata with `seq_len_q=1`, i.e. draft tokens are
    verified as decode-style queries, not as ordinary prefill.
- `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/eagle_utils.py`
  - `eagle_prepare_for_verify()` sets `ForwardMode.TARGET_VERIFY`, assigns
    output cache locations for draft tokens, and builds the verify forward
    batch.
- `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/speculative/eagle_worker_v2.py`
  - `verify()` prepares target verify, updates verify buffers after draft, then
    runs target with `is_verify=True`.

This means SGLang has explicit verifier semantics: positions, masks, cache
locations, and sparse-attention metadata are built for verification. Our current
probe lacks that mode.

## Quantization interpretation

Do not assume EXL3 quantization is the root cause.

Quantization can amplify tiny shape/path differences and flip close top logits,
but the observed mismatch starts before quantization can be isolated as the main
cause: the verifier is using a different execution mode. A correct target
verifier should match the quantized target model's own sequential greedy decode,
not the BF16 source model.

Use sequential target decode as the oracle:

```text
target_verify(prompt, draft_tokens) must accept exactly the same tokens as:
  forward(prompt_last_token, seqlen=1)
  forward(draft_token_0, seqlen=1)
  forward(draft_token_1, seqlen=1)
  ...
```

## Implementation strategy

Implement this in stages. Do not jump straight into active generation.

### Stage 1 - Sequential verifier oracle (**DONE**)

Done in commit `1dd7102`.

The current probe has:

```bash
GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
  --sequential_verifier --num_draft_tokens 1
```

This proves the safe fallback/oracle for depth 1. It is slower than the desired
batched verifier but correctness-identical to normal target greedy decode.

### Stage 2 - Add an explicit batched target-verify mode to the probe

Add a param such as:

```python
params["glm_target_verify"] = True
params["glm_target_verify_num_tokens"] = n
```

or an equivalent explicit mode field. The important part is that MLA/DSA should
not infer verifier behavior from `seqlen > 1`.

First batched target:

- `num_draft_tokens=1`
- one request
- no tree/topk branching
- compare batched target-verify logits/greedy against the passing sequential
  verifier oracle

Useful starting file:

- `GLM/probe_mtp_target_verifier.py`

Add a CLI flag such as `--target_verify_mode` so the same probe can compare:

1. sequential target decode
2. current normal two-token window
3. new explicit batched target-verify mode

For a fresh session, start by adding a path that runs:

```text
prefix snapshot -> sequential verifier oracle -> restore prefix snapshot ->
explicit target-verify mode -> compare current-token and next-token logits
```

Success for depth 1 means exact greedy match and bounded/explained logit diff.
If logits are not exact, keep the guard on and characterize the first divergent
layer/path.

### Stage 3 - Make MLA/DSA target-verify decode-style

In target-verify mode, each draft token should behave like a decode query with
its own position and cache length. Do not run the normal prefill-gather path.

Likely areas:

- `exllamav3/modules/mla.py`
- `exllamav3/model/model_segmented.py`
- `exllamav3/model/model_tp_fn.py`
- `exllamav3/generator/job.py`

Key rules:

- target-verify mode must not set/use `_glm_dsa_topk` like sparse prefill does
  for short verifier windows below `GLM_DSA_GATHER_MIN_CTX`.
- target-verify should use explicit positions equivalent to sequential decode:
  `cache_pos`, `cache_pos + 1`, ...
- each verifier query must see the accepted prefix plus earlier draft tokens
  only, never future draft tokens.
- cache writes for draft tokens must be reversible on rejection.
- MLA side caches (`_glm_idx_kcache_len`, cached top-k/gather state) must rewind
  exactly like sequential speculative decode.
- For the probe, reuse the cache/side-state snapshot-restore helpers added in
  `GLM/probe_mtp_target_verifier.py` so the comparison starts from one identical
  prefix state.

Do not treat "logits close" as success. Greedy must match exactly, and logit
diff should be characterized and bounded. If logits differ but greedy matches,
keep the guard on.

### Stage 4 - Keep sequential verifier fallback as the oracle

Even if the final runtime path is batched target-verify, keep a sequential
`seqlen == 1` verifier fallback for debugging and for a safe env-gated path.

This fallback is slower but valuable because it defines correctness for the
quantized target model. It should be possible to compare:

- target-only normal greedy generation
- MTP with sequential verifier
- MTP with batched target-verify

### Stage 5 - Wire into generator only after the probe passes

Only after target-only verifier identity is proven:

1. Gate active GLM MTP behind an explicit env flag.
2. Keep `mtp_force_reject=True` by default until manual validation passes.
3. Start with `num_draft_tokens=1`.
4. Generate 8 tokens on a tiny prompt.
5. Compare token IDs against target-only greedy.
6. Then test `num_draft_tokens=2`.
7. Only then run one 16k fast-iterate benchmark.

Do not report MTP speed or acceptance rate before target greedy identity is
proven.

## Validation commands

Static checks after every edit:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  GLM/probe_mtp_target_verifier.py \
  exllamav3/modules/mla.py \
  exllamav3/modules/transformer.py
git diff --check
```

Target-only verifier probe baseline environment:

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
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=0 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
  --trace_layers 0,4,8,12,16,20,24,27
```

Sequential verifier oracle command that passed:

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
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=0 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
  --sequential_verifier --num_draft_tokens 1
```

Run full-model probes in tmux and log output. Example:

```bash
mkdir -p GLM/logs
tmux new-session -d -s glm-mtp-target-verify-next 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=0 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_target_verifier.py --tensor_p --max_chunk 512 \
2>&1 | tee GLM/logs/glm_mtp_target_verify_next_20260706.log'
```

## GPU/session notes

The temporary gallama correctness server may be running:

```text
tmux session: gallama-glm52-correctness
frontend: 127.0.0.1:8000
worker/model port: 8001
profile: glm-5.2-correctness-16k
```

If a full-model probe needs the five GLM GPUs, stop it first:

```bash
tmux kill-session -t gallama-glm52-correctness
```

Restart it afterward:

```bash
mkdir -p /home/remichu/logs
tmux new-session -d -s gallama-glm52-correctness 'cd /home/remichu/work/ML/gallama && \
PYTHONPATH=/home/remichu/work/ML/gallama/src \
/home/remichu/miniconda3/envs/exl_glm/bin/python -m gallama.cli run glm-5.2-correctness-16k \
  --host 127.0.0.1 --port 8000 \
  --log-file /home/remichu/logs/gallama-glm52-correctness-app.log \
2>&1 | tee /home/remichu/logs/gallama-glm52-correctness-launch.log'
```

Check:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

## Non-goals

- Do not change placement YAML.
- Do not run broad context sweeps.
- Do not optimize speed before target verification is correct.
- Do not remove `mtp_force_reject` until target-only verifier identity passes.
- Do not claim SGLang parity until ExLlama has an explicit verifier mode, not
  just normal `seqlen > 1` forward.

## Success criteria

Minimum success:

- **Done:** `GLM/probe_mtp_target_verifier.py` can run a sequential verifier
  oracle for `num_draft_tokens=1`.
- **Done:** sequential verifier greedy and logits match normal target sequential
  decode exactly (`diff_current=0`, `diff_next=0`).
- **Done:** `GLM/experiment_result.md` updated with the passing run and failed
  branch attempts.
- **Done:** code changes committed in `1dd7102`.

Next minimum success:

- Add a new explicit batched target-verify mode to the probe.
- For `num_draft_tokens=1`, batched target-verify greedy matches the sequential
  verifier oracle.
- Logit difference is recorded and understood.
- `GLM/experiment_result.md` is updated.
- Code changes are committed.

Promotion criteria for active MTP:

- `num_draft_tokens=1` exact greedy match on probe and tiny generation.
- `num_draft_tokens=2+` exact greedy match or documented reason for limiting to
  1.
- Rejection/rewind restores MLA DSA side state.
- One 16k fast-iterate benchmark includes both prefill and decode throughput and
  coherent generation.
