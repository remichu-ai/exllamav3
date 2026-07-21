# GLM per-token indexer top-k oracle

This diagnostic attributes GLM sparse-decode selection correctness independently
of generated-text quality. It copies the fixed-address score and selection
buffers only after eager execution or the outer segment CUDA graph has replayed.
It does not change the selector or serving defaults.

## Enable and verify

Add a fresh output directory to a normal sparse decode command:

```bash
GLM_IDX_TOPK_ORACLE_DIR=/home/remichu/logs/<run>-oracle \
GLM_IDX_TOPK_ORACLE_FULL_SCORE_EVERY=1 \
... GLM/bench_step3_decode_vs_ctx.py ...
```

Then verify it offline:

```bash
python GLM/verify_idx_topk_oracle.py \
  /home/remichu/logs/<run>-oracle \
  --expected-layers 21 \
  --json /home/remichu/logs/<run>-oracle-summary.json
```

The default full-score interval is `1`. Strict verification requires a full
score row in every record and independently recomputes `torch.topk` for every
token and full-indexer layer. A larger interval reduces disk traffic, but the
trace then fails the strict gate unless the verifier is explicitly given
`--allow-online-reference-only`.

## Evidence captured

Each `token_<position>_layer_<layer>.pt` record contains:

- host and graph-owned device live lengths;
- candidate indices copied from the selector's graph-owned output;
- candidate values gathered from the completed score buffer;
- an online `torch.topk` index/value reference from the same score buffer;
- the full score row at the configured interval;
- layer, device, fixed score width, `k`, backend policy, and execution kind.

The verifier requires candidate bounds and uniqueness, exact selected-index set,
exact selected-value multiset, no candidate value below the reference threshold,
matching host/device live lengths, independently recomputed periodic reference
indices/values, and complete per-token layer coverage.

## Operational constraints

- Use a new directory for each process; collisions fail instead of mixing runs.
- This is a rows=1 decode diagnostic for full-indexer layers. Shared-indexer
  layers are intentionally excluded because they reuse the same token's full
  selection.
- Online reference selection, device-to-host copies, and per-record writes make
  oracle decode timing invalid. Measure performance separately with the oracle
  disabled.
- Keep the production selector (`exl`) and `auto` routing unchanged while the
  background generation flake is being attributed.
