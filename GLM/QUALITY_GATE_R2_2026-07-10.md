# R2 objective quality gate for GLM sparse decode

This gate replaces short-generation “looks coherent” decisions with fixed,
machine-checkable evidence before any selector or decode optimization can be
promoted. It complements, rather than replaces, the R1 per-token indexer oracle.

## Fixed fixture

- Corpus: locally cached `wikitext-2-raw-v1` test split, non-empty rows joined
  with two newlines.
- Context: first 32768 tokenizer IDs by default.
- Greedy continuation: 256 emitted tokens from that context.
- Teacher-forced slice: the next 256 corpus IDs after the context.
- Sparse mode: production DSA prefill/gather decode stack and pinned placement.
- Faithful reference: `GLM_IDX_TOPK_BACKEND=exl` with
  `GLM_DECODE_SEGMENT_GRAPH=0`. Candidate captures use the same model, tokens,
  placement, and sparse settings with only the intended experimental change.

Artifacts record SHA256 hashes of the prompt and target IDs. The comparator
rejects mismatched fixtures or model paths.

## Predeclared thresholds

The candidate generation must satisfy all of:

- at least 256 emitted tokens;
- unique-token ratio >= 0.25;
- most-common-token fraction <= 0.15;
- longest identical-token run <= 4;
- distinct-4 ratio >= 0.85;
- distinct-8 ratio >= 0.90;
- no NUL, Unicode replacement, or non-whitespace control characters.

Against the faithful eager reference over all 256 teacher-forced targets:

- every target log probability must be finite;
- candidate mean NLL regression <= 0.10 nat/token;
- median absolute per-token NLL delta <= 0.25 nat;
- p95 absolute per-token NLL delta <= 1.50 nat;
- fraction with candidate NLL worse by >2.0 nat <= 0.02.

Exact generated-token or top-1 identity is diagnostic only because accepted GLM
prefill MoE nondeterminism can legitimately choose a different coherent branch.
Thresholds must not be relaxed after seeing a candidate result; a failure needs
localization or a separately documented gate revision.

## Commands

Capture the eager reference with the production sparse environment except for
the outer graph rollback:

```bash
GLM_IDX_TOPK_BACKEND=exl GLM_DECODE_SEGMENT_GRAPH=0 \
python GLM/quality_gate_r2.py capture --role reference \
  --output /home/remichu/logs/glm-r2-reference.json ...
```

Capture a candidate, then compare:

```bash
python GLM/quality_gate_r2.py capture --role candidate \
  --output /home/remichu/logs/glm-r2-candidate.json ...
python GLM/quality_gate_r2.py compare \
  /home/remichu/logs/glm-r2-reference.json \
  /home/remichu/logs/glm-r2-candidate.json
```

Both capture modes report prefill and decode throughput, but teacher forcing and
quality metrics are correctness work. Performance promotion still requires a
separate oracle-disabled benchmark with both prefill and decode measurements.
When `GLM_IDX_TOPK_ORACLE_DIR` is set, capture records the R1 oracle during the
256-token generation, then switches teacher forcing to the
`<oracle-dir>/teacher_forced` subdirectory so identical absolute token/layer
filenames cannot collide. The artifact records both directories for independent
offline verification.
