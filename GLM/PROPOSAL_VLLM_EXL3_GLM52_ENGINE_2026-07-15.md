# Proposal: vLLM engine with native EXL3 and GLM-5.2 support

**Date:** 2026-07-15

**Status:** Proposed investigation and gated proof of concept

**Revision 2 (2026-07-15):** post-review update. Verified the load-bearing vLLM
claims against clone commit `bec0a4ede6` with exact file/line anchors; expanded
Section 6 with the local verifier post-mortem, the spec-as-decode hardware
coverage gap, and break-even economics for the MTP gate; added the pipeline
"free vs. not free" boundary and the cuda:0 second-ceiling carryover to
Section 5.7. Review decision: GO on the phased plan as written.

**Repositories:**

- Current ExLlamaV3/GLM worktree: `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
- Candidate vLLM clone: `/mnt/nvme2n1/gallama2/minimaxm3/vllm`
- ExLlamaV3 code state reviewed for this proposal: `1d4d99d5c5` plus an existing dirty worktree
- vLLM code state reviewed for this proposal: `bec0a4ede6`
- Production model: `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8`

This document proposes a parallel investigation. It does not authorize replacing,
destabilizing, or refactoring the current production ExLlamaV3 path. No model run
or benchmark was performed while preparing this proposal.

## 1. Executive proposal

Build an out-of-tree vLLM extension that makes EXL3 a first-class quantization
backend, reuses vLLM's existing GLM-5.2 model implementation, and adds only the
model-specific kernels that vLLM lacks.

The intended division of responsibility is:

- **We own:** EXL3 checkpoint loading, EXL3 linear and MoE execution, mixed-GPU
  sparse MLA where stock vLLM has no backend, and GLM-specific correctness and
  performance gates.
- **vLLM owns:** continuous batching, request scheduling, process-per-stage
  execution, pipeline orchestration, paged KV allocation, prefix caching,
  cancellation, speculative decoding control flow, API serving, and metrics.

The strategic goal is not merely to reproduce the current single-request
benchmark. The goal is to preserve most of the tuned B1 performance while
substantially improving aggregate multi-request throughput and reducing the
amount of custom engine infrastructure we must maintain.

Approve only the investigation and small operator/minimodel proof of concept at
first. A full-model port should begin only after the early gates in this document
pass.

## 2. Decision statement

**Recommendation:** GO for a bounded, parallel proof of concept. NO-GO for an
immediate engine rewrite or production migration.

Reasons to investigate:

1. The local vLLM clone already supports `GlmMoeDsaForCausalLM`, DSA indexers,
   shared index selections, sparse MLA, pipeline parallelism, speculative
   decoding, and CPU KV offload.
2. Our current inter-request pipeline design is beginning to reproduce request
   lifecycle and pipeline scheduling facilities already present in vLLM.
3. Separate vLLM worker processes avoid the shared Python GIL ceiling identified
   in the current in-process pipeline proposal. This is not hypothetical: the
   inter-request pipeline Phase 0 gate (commit `1d4d99d`) measured 15.6-16.1 ms
   of GIL-bound host service per step and returned NO-GO with projections of
   40.45/39.11 aggregate tok/s against a >=45 gate. The recent structural dead
   ends — that NO-GO, the B4 per-row Python MLA loop attribution, and the killed
   verifier graph route (Section 6.1) — are all engine-shaped problems that
   vLLM's architecture removes, while the kernel-shaped work we would keep
   (EXL3 execution, portable sparse MLA) transfers between engines.
4. vLLM already maps `glm_moe_dsa` to a DeepSeek-family native MTP model whose
   structure matches the GLM-5.2 MTP head.
5. EXL3 and vLLM have compatible open-source licenses: EXLlamaV3 is MIT and vLLM
   is Apache-2.0. Required notices must still be preserved.

Reasons not to promise a migration yet:

1. vLLM does not currently understand EXL3 trellis checkpoints.
2. EXL3 support requires more than one quantized linear loader. It also requires
   merged-linears handling, routed MoE integration, efficient weight loading,
   graph-compatible custom operations, and quantized LM-head/indexer support.
3. Stock vLLM lacks the sparse MLA path required by the SM86/SM89 GPUs in this
   heterogeneous rig.
4. The existing ExLlamaV3 implementation is highly specialized and may remain
   faster for an isolated B1 request.
5. Native MTP control flow does not remove the cost of GLM's full-MoE draft head.

## 3. Current production reference

The protected reference is the GLM-5.2 3.1-bpw HQ8 MUL1 model, not the older
plain-3.0 quant.

Relevant anchors:

| Context | Prefill | TTFT | Decode | Notes |
|---|---:|---:|---:|---|
| 64k | 1613.2 tok/s | 40.62 s | 25.67 tok/s | Current 3.1-bpw production-style gate, coherent |
| 256k | 966.8 tok/s | 264.79 s | 23.39 tok/s | Exact Q8 performance placement, coherent |

The historical 1696.8 prefill / 29.50 decode 64k result belongs to the smaller
plain-3.0 quant and must not be used as a matched 3.1-bpw comparison.

The current inter-request work reports a distinct-row batched B4 diagnostic near
27.91-28.50 aggregate tok/s and proposes a pipeline promotion target of at least
70 aggregate tok/s. Those numbers are useful comparison points, but the matched
vLLM benchmark must use the same model, placement class, context, prompt fixtures,
cache dtype, and number of active requests.

References:

- `GLM/README.md`
- `GLM/experiment_result.md`
- `GLM/PLAN_INTER_REQUEST_PIPELINE_DECODE_2026-07-15.md`
- `GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml`

## 4. Facts established by static inspection

### 4.1 GLM-5.2 is already present in vLLM

The candidate vLLM clone registers `GlmMoeDsaForCausalLM` and implements it as
a DeepSeek-V2/DeepSeek-V3.2-family model specialization:

- `vllm/model_executor/models/registry.py:116` —
  `"GlmMoeDsaForCausalLM": ("deepseek_v2", "GlmMoeDsaForCausalLM")`
  (verified at `bec0a4ede6`)
- `vllm/model_executor/models/deepseek_v2.py`
- `docs/models/supported_models.md`

Therefore the primary task is not "port GLM into vLLM." It is:

1. integrate the EXL3 representation with the existing vLLM model layers;
2. prove GLM-specific numerical and cache correctness;
3. provide a sparse MLA backend for GPUs unsupported by stock vLLM;
4. tune the heterogeneous pipeline without regressing the protected reference.

### 4.2 EXL3 is not currently supported by vLLM

The vLLM quantization registry has no `exl3` quantization config. vLLM's existing
"Exllama" linear kernel is for GPTQ/ExLlama-v2-style packed formats and is not
compatible with EXL3 trellis tensors.

The production checkpoint declares:

```json
{
  "quant_method": "exl3",
  "version": "0.0.43",
  "bits": 3.12,
  "head_bits": 8,
  "out_scales": "always",
  "codebook": "mul1"
}
```

An EXL3 quantized matrix stores tensors such as `suh`, `svh`, `trellis`, and
`mul1`, rather than a GPTQ-style `qweight/qzeros/scales` tuple. The inspected
production checkpoint contains approximately 58,288 quantized matrices, making
streaming loader efficiency and avoidance of FP16 reconstruction mandatory.

The present production quant uses a useful regularity:

- Routed expert matrices: K=3 EXL3 trellis width
- Indexer matrices: K=6
- HQ8 attention, dense, shared-expert, and LM-head matrices: K=8

### 4.3 vLLM supports out-of-tree quantization registration

The candidate clone exposes `register_quantization_config` and a plugin system
loaded in the engine core and worker processes. This makes an out-of-tree package
the preferred first architecture.

Relevant vLLM sources:

- `vllm/model_executor/layers/quantization/__init__.py`
- `docs/features/quantization/README.md`
- `docs/design/plugin_system.md`

The proposed package name is `vllm-exl3`. Pin it to an exact vLLM commit while
the interface is under development. Use a small temporary fork only when a
specific missing hook is demonstrated; record every fork patch and the upstream
extension point it should eventually become.

### 4.4 Engine facilities are already present

The local vLLM clone already provides:

- continuous batching and request cancellation;
- paged KV and prefix caching;
- a pipeline-parallel batch queue for multiple in-flight batches;
- process-based stage workers;
- exact layer counts through `VLLM_PP_LAYER_PARTITION`;
- single-node pipeline parallelism through native multiprocessing;
- CPU KV offloading through a KV connector.

These features must be validated with GLM's latent and indexer cache groups. They
should not be reimplemented in the plugin unless a concrete incompatibility is
proven.

### 4.5 The largest architecture gap is sparse MLA on older GPUs

The mixed rig includes SM120 RTX PRO 6000 GPUs and SM89/SM86 consumer GPUs.
vLLM's sparse MLA choices do not cover the entire rig:

- FlashInfer sparse MLA covers SM120 (there is a dedicated
  `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py`).
- FlashMLA/FlashAttention sparse implementations cover newer data-center
  architectures, not the 3090/4090 stages required here.
- Generic Triton MLA is available more broadly but is dense, not a viable 256k
  production substitute.

A consequence that matters for MTP (Section 6): every backend that declares
`supports_spec_as_decode=True` — `flashinfer_mla_sparse.py:292`,
`flashmla_sparse.py:252`, `flashattn_mla_sparse.py:150`,
`rocm_aiter_mla_sparse.py:367` (verified at `bec0a4ede6`) — targets hardware
this rig does not use in the pipeline middle. The portable SM86/SM89 backend we
must write is also the backend that has to implement speculative-query-as-decode
semantics; vLLM provides the pattern, not the kernels.

The existing ExLlamaV3 generic sparse-gather path is therefore a candidate for
adaptation into a vLLM attention backend using vLLM's paged block tables and
attention metadata. Per-rank backend selection appears architecturally possible,
but must be proven on one SM120 and one SM86/SM89 worker before a full-rig run.

## 5. Proposed technical architecture

### 5.1 Package and fork boundary

Start with an out-of-tree package containing:

```text
vllm-exl3/
  pyproject.toml
  vllm_exl3/
    plugin.py
    quant_config.py
    linear.py
    fused_moe.py
    loader.py
    ops.py
    attention/
      portable_sparse_mla.py
  tests/
```

The exact layout may change after the Phase 0 audit. The architectural boundary
matters more than these filenames.

### 5.2 EXL3 quantization config

Implement `Exl3QuantConfig` with the minimum fields needed to load the existing
checkpoint:

- `quant_method=exl3`
- EXL3 version
- nominal bits and per-module effective K
- `head_bits`
- output-scale policy
- `mul1` codebook selection

Do not add speculative configurability. Read the actual per-matrix tensor shapes
as the source of truth because the production quant deliberately mixes K=3,
K=6, and K=8.

### 5.3 Quantized linear method

The first linear implementation must:

- retain `suh`, `svh`, `trellis`, and `mul1` without FP16 materialization;
- call the existing EXL3 GEMM/GEMV kernels;
- support the relevant vLLM row/column/replicated linear layer interfaces;
- support quantized LM-head and indexer layers;
- force FP16 activations initially because current EXL3 kernels expect FP16;
- provide deterministic fixed-input parity tests against ExLlamaV3.

Do not begin with tensor parallelism. Use TP=1 plus pipeline layer splitting.
EXL3's existing TP import/slicing code is evidence that future TP may be
possible, but it is not needed for the feasibility decision.

### 5.4 Merged and fused linears

GLM's vLLM model uses merged layers such as dense/shared `gate_up_proj`, indexer
`wk_weights_proj`, and optional fused q-a/kv-a projection.

Independent EXL3 matrices have independent Hadamard metadata. They cannot be
assumed safe to concatenate into one EXL3 tensor. The custom quant method must
either:

1. retain a bank of independent EXL3 shards, call each shard's kernel, and
   concatenate the outputs; or
2. keep the source linears separate through a small GLM model adaptation.

Prefer the first option if it fits vLLM's loader interfaces cleanly. Disable the
optional q-a/kv-a fusion for the first model proof of concept.

The operator PoC must include a real two-shard merged linear because a single
standalone projection would not test this central constraint.

### 5.5 Routed MoE method

Implement a vLLM `FusedMoE` quantization method that wraps the existing EXL3 MoE
execution rather than reconstructing expert weights.

Required elements include:

- expert pointer-bank construction;
- vLLM expert-id and shard-id weight mapping;
- routing sort/count preparation expected by `exl3_moe`;
- graph-stable temporary buffers;
- shared-expert handling;
- router FP32 behavior retained for GLM;
- efficient small-row execution for decode and multi-row execution for prefill
  and speculative verification.

The current quant has uniform K=3 routed experts, which should simplify pointer
banking. The loader must prove it does not duplicate or reconstruct the 57,600
routed expert matrices.

### 5.6 Custom operation integration

The fastest PoC may import the existing `exllamav3_ext` PyTorch extension and
run with compilation and CUDA graphs disabled.

That is not the production endpoint. Production integration should expose EXL3
operations through vLLM-compatible `torch.library` or `CustomOp` wrappers with
fake implementations and stable mutation/alias declarations so that graph
capture and compilation understand them.

Do not copy large CUDA sources into the vLLM fork during the first phase. Reuse
the extension as a dependency until operator feasibility and ownership are clear.

### 5.7 Pipeline placement

vLLM normally owns embedding on the first PP rank and final norm/LM-head on the
last rank. Our current 256k layout puts the epilogue back on cuda:0 because the
tail consumer GPU has almost no headroom.

A likely vLLM topology places the two RTX PRO GPUs at the physical pipeline
endpoints. A starting hypothesis using the same broad layer counts is:

```text
25 / 7 / 5 / 5 / 5 / 5 / 3 / 23
```

This is not an approved placement and must not be treated as one. It merely
shows that the large first and last partitions can reside on the two 96-GiB
GPUs while the smaller middle partitions occupy the consumer GPUs. Exact layer
boundaries, indexer schedule, fixed-cost memory, and communication topology must
be measured.

Be precise about what vLLM pipeline parallelism does and does not buy:

- **Free:** process-per-stage workers (removes the 15.6-16.1 ms GIL host-service
  ceiling that NO-GO'd the local pipeline), the multi-batch in-flight queue,
  continuous batching across stages, exact layer partitioning, cancellation,
  and paged KV plumbing.
- **Not free:** the kernels inside each stage (EXL3 linears/MoE and the portable
  sparse MLA — without Phase 4 the pipeline runs dense and is useless at
  64k-256k), endpoint reordering and 256k memory fit, and NCCL/SHM across the
  known bad-peer boundary.
- **Carries over:** the local Phase 0 review found the cuda:0 front+epilogue
  cost of 14.4-15.0 ms per step is a second ceiling roughly 1 ms behind the
  GIL. That is a placement problem, not a GIL problem; it follows this design
  into vLLM and must be addressed by the endpoint re-split above.
- **B1 does not speed up from PP.** A single request still traverses stages
  serially. The PP win is aggregate throughput under concurrency, which is why
  the Section 8 gates are stated at B4/B8.

### 5.8 CPU KV offload

Investigate whether vLLM's `OffloadingConnector` can replace the custom 48-GiB
RAM-L2 page store. Required validation:

- latent MLA cache group behavior;
- indexer cache behavior;
- more than one KV cache group per request;
- prefix-cache compatibility;
- PP worker ownership and transfer ordering;
- no stale page after cancellation or block reuse;
- 256k capacity and startup headroom.

Do not port the current host ticket/store implementation until this audit proves
stock vLLM insufficient.

## 6. MTP workstream

MTP is a secondary workstream and not the justification for the base port.

### 6.1 Current ExLlamaV3 result

GLM MTP is functionally safe through the draft-only-verify path, but it is not a
production speed win. The main problems were:

- the safe draft-only path performs a target forward for every draft token;
- the fast generic multi-token verifier was unsafe or graph-corrupt in the
  ExLlamaV3 execution path;
- the draft head is one full MLA + full MoE block and is intrinsically expensive;
- the best accepted-token depth was not enough to cover draft and verifier cost;
- exact production-contiguous target plus matched draft memory could OOM.

The FP16 `eh_proj`/BF16 norm overlay raised acceptance to approximately 2.4-2.6
tokens per window in later tests, so a cheaper correct verifier remains a
plausible materially new lever.

**Why the local verifier route is closed, and what transfers.** The route died
in two layers, and the distinction determines what vLLM can and cannot fix:

1. *Correctness kept collapsing because S-row execution was retrofitted, not
   designed.* The ExLlamaV3 decode path is architected around one query row.
   Multi-token verification repeatedly broke machinery around that assumption:
   sparse graph replay corrupted the KV cache (the device-scalar indexing
   protocol was never completed), grouped-verify MoE graph temporaries were
   hard-capped at 32 slots (exactly S=4), the fused indexer scorer was capped
   at S<=5, and an idx-prefix-graph aliasing bug misattributed a whole line of
   batching experiments. Each fix surfaced the next because S rows are not a
   first-class shape anywhere in that path.
2. *Once made correct, there was nothing left to save on the host side.* A
   bit-exact graph-based verifier route was eventually achieved, and nsys showed
   the verify window ~93% device-busy. The remaining ~80 ms window floor at S=4
   (versus a ~39 ms plain decode step) is kernel time spent per-row-inefficiently:
   a per-row Python MLA loop, ~17.3 ms/window of indexer scoring where ~2.5 ms
   is achievable, and non-batched attention on the consumer GPUs.

The remaining fix is therefore not a bug fix but making S-row execution native
across attention, indexer, and MoE — the same kernel work in either engine, with
an estimated ceiling around +40%. What vLLM contributes is that the control-flow
layer (propose/verify/rollback, cache bookkeeping) — where the local effort lost
most of its time to correctness failures — arrives already correct and
battle-tested, leaving only the kernel layer to fight.

### 6.2 Why vLLM improves the odds

The candidate clone explicitly maps `glm_moe_dsa` to `DeepSeekMTPModel`: the
`hf_config_override` at `vllm/config/speculative.py:331` rewrites
`model_type glm_moe_dsa -> deepseek_mtp` and sets
`architectures=["DeepSeekMTPModel"]` (verified at `bec0a4ede6`). Its MTP
layer contains the expected:

- `enorm` and `hnorm`;
- `eh_proj` over embedding plus target hidden state;
- one normal MLA/MoE decoder block;
- final shared-head norm and shared target LM-head;
- `index_share_for_mtp_iteration` support;
- native proposal, acceptance, cache rollback, and multi-token target
  verification infrastructure.

Several vLLM sparse MLA metadata builders explicitly classify speculative
query lengths as decode-like work (`supports_spec_as_decode=True`; anchors in
Section 4.5). This directly addresses a major semantic gap in our generic
verifier route — but note the coverage caveat in Section 4.5: none of those
backends run on the SM86/SM89 pipeline middle, so the semantics must be
implemented in our portable backend.

Relevant vLLM sources:

- `vllm/config/speculative.py`
- `vllm/model_executor/models/deepseek_mtp.py`
- `vllm/v1/spec_decode/llm_base_proposer.py`
- `vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py`
- `vllm/v1/attention/backends/mla/flashmla_sparse.py`

### 6.3 What remains unproven

- There is no discovered GLM-5.2 end-to-end MTP test in the clone.
- The EXL3 quant method must also load and execute layer 78 and the mixed-precision
  overlay without silently quantizing the FP16/BF16 tensors. This overlay is
  load-bearing, not cosmetic: the FP16 `eh_proj`/BF16 norm overlay is what
  raised acceptance to ~2.4-2.6 tokens/window, and the break-even arithmetic in
  Section 6.4 fails at lower acceptance. Losing the overlay in the loader kills
  the MTP economics silently while generation stays coherent.
- PP=8 MTP model placement, embedding/head sharing, hidden-state transfer, and
  draft cache ownership require explicit validation.
- The portable SM86/SM89 sparse MLA backend must support speculative query
  lengths and cache rollback. This is where the MTP odds are concentrated:
  vLLM supplies correct control flow, but whether verify-at-S-rows is cheap is
  decided entirely by our Phase 4 kernels (the same S-row work as the local
  win-path estimate with its ~+40% ceiling). MTP is a conditional bonus on
  Phase 4 quality, not an independent reason to do the port.
- Native MTP could improve B1 latency while harming throughput under saturation.
  Speculative decoding competes with batching for the same weight-bound
  headroom, so at the Section 8 concurrency targets MTP will likely be disabled;
  its value is B1 and light-concurrency latency.

### 6.4 MTP promotion gate

Break-even arithmetic to calibrate expectations before running the gate. At the
matched 64k reference (25.67 tok/s, ~39 ms/step) with acceptance ~2.4-2.6
tokens/window, an MTP window must complete in under ~94-101 ms to break even
and under ~89-96 ms to clear the 5% gate. The local S=4 verifier floor was
~80 ms — which is why the local result hovered near break-even. If the Phase 4
backend makes verify-at-S-rows cost ~1.3x a single decode step (plausible in a
weight-bound MoE regime), the window lands near 60-70 ms, or roughly +35-50%
B1 decode — consistent with the local ~+40% ceiling estimate. Results far
below that ceiling indicate per-row-inefficient kernels, not a control-flow
problem; profile the backend before touching the MTP layer.

Do not enable MTP by default merely because it generates coherently.

At both 32k and 64k, compare in the same process and configuration:

1. matched non-MTP vLLM control;
2. vLLM MTP depth 1;
3. vLLM MTP depth 2 only if depth 1 is correct and memory-stable.

Record:

- prefill tok/s and TTFT;
- output-token decode tok/s and timed wall;
- accepted tokens per proposal window and acceptance distribution;
- proposal, target verification, rejection/rollback, and host bookkeeping time;
- cache memory and startup headroom;
- coherent natural-language and code generation quality.

Promotion requires all of:

- at least 5% matched B1 decode improvement across three fresh runs;
- no material prefill regression;
- coherent generation on both required fixture classes;
- memory fit with the production cache shape;
- no worse aggregate throughput at the intended concurrency profile.

If it misses the speed gate, retain normal vLLM inference and close the MTP
workstream. Do not resume graph tuning without a newly identified dominant cost.

## 7. Staged execution plan

### Phase 0 — Read-only feasibility audit

The first reviewing agent should not begin a full port. It should produce a
short evidence-backed audit answering the questions in Section 10.

Deliverables:

- precise vLLM extension points and minimal files to add/change;
- a weight-name and layer-type mapping for the production GLM checkpoint;
- a call-shape mapping from vLLM linears/MoE to EXL3 kernels;
- a decision on plugin-only versus the minimum fork patches;
- a mixed-GPU sparse-attention backend assessment;
- a PP=8 and MTP compatibility assessment;
- revised effort estimate and GO/NO-GO recommendation for Phase 1.

No GPU run is required for this phase.

### Phase 1 — Real operator proof of concept

Implement only enough integration to load and execute:

1. one real K=8 q-a or output projection;
2. one real K=6 indexer projection;
3. one real K=3 expert projection;
4. one two-shard merged linear;
5. a small routed-MoE call with real expert tensors.

Run on one RTX PRO 6000 with compilation and CUDA graphs disabled. Compare fixed
FP16 inputs against the current ExLlamaV3 kernels. Include output error metrics,
memory consumption, and warm/steady timing. Do not claim model throughput.

Gate:

- no FP16 weight reconstruction;
- bounded expected numerical error or exact parity where meaningful;
- no per-call pointer-table rebuild or unbounded allocation;
- loader can select K from tensor shapes;
- merged-linears semantics are resolved cleanly.

Estimated effort after the audit: 2-5 engineering days.

### Phase 2 — Single-GPU GLM minimodel

Create a small GLM-5.2-compatible fixture containing representative dense,
indexer, sparse attention, shared expert, routed MoE, final norm, and LM-head
weights in EXL3 format.

Validate:

- fixed-token logits/top-k against a saved reference;
- cached versus recompute behavior using the existing bounded-drift policy;
- coherent greedy generation;
- paged cache write/read correctness;
- MTP layer structural load and one draft step, without a speed claim, including
  a dtype/identity check that the FP16 `eh_proj`/BF16 norm overlay tensors load
  unquantized (Section 6.3 explains why this is load-bearing).

Gate on same generated tokens or strong top-k overlap and bounded logit metrics,
not exact final-logit equality.

Target: a useful minimodel decision within approximately 1-2 weeks from project
start.

### Phase 3 — Two-GPU heterogeneous PP smoke

Use one SM120 RTX PRO and one SM86/SM89 consumer GPU. Prove:

- each worker selects kernels based on its local physical device;
- exact PP partitioning and checkpoint shard loading;
- NCCL/SHM behavior over the actual topology;
- no invalid P2P assumption on the known bad peer boundary;
- multiple independent B1 batches in flight;
- cancellation and B2 -> B1 drain;
- target hidden-state and MTP placement assumptions.

Short-context dense attention is acceptable only as an engine smoke test and
must be labeled non-production. It cannot satisfy the sparse production gate.

### Phase 4 — Portable sparse MLA backend

Adapt or reimplement the existing generic sparse gather against vLLM's block
tables, slot mapping, index selections, and cache metadata.

Validate one fastest configuration only:

1. 8k smoke;
2. 32k sparse correctness and performance;
3. 64k sparse correctness, capacity, prefill, and decode;
4. speculative query length/rollback only after normal sparse decode passes —
   implementing the `supports_spec_as_decode` metadata-builder semantics used by
   the backends anchored in Section 4.5, with S-row efficiency as a first-class
   design goal (Section 6.4's economics are decided here).

Do not run broad backend sweeps. Compare the single best candidate to the
current fastest matched result.

Expected uncertainty: 2-4 weeks. This phase is the largest technical risk.

### Phase 5 — Full eight-GPU production candidate

Only after Phases 1-4 pass:

- retune exact endpoint-aware placement;
- enable graph-compatible EXL3 custom operations;
- validate vLLM CPU KV offload or document the missing capability;
- integrate the Gallama/OpenAI-compatible serving profile;
- run 64k and 256k B1 gates;
- run matched B4 and later B8 aggregate-throughput gates;
- run load, cancellation, drain, and prefix-reuse stability tests.

A realistic total production-candidate estimate is 6-12 engineering weeks. The
portable sparse backend and graph integration dominate the uncertainty.

### Phase 6 — MTP performance decision

Run the MTP gate in Section 6 only after matched non-MTP vLLM is correct and
stable. This ordering prevents MTP failures from being confused with base EXL3,
attention, cache, or PP failures.

## 8. Success criteria

### 8.1 Base inference feasibility

- Production EXL3 tensors load directly without reconstructing or duplicating
  the model in FP16.
- Routed MoE uses EXL3 expert tensors directly.
- GLM logits and generation pass the project's correctness policy.
- The heterogeneous pipeline runs sparse attention on every rank at 32k+.
- Cancellation, block reuse, and prefix reuse do not corrupt latent or indexer
  cache state.

### 8.2 Production performance

The initial production candidate should achieve:

- B1 prefill and decode at least 90% of the matched ExLlamaV3 3.1-bpw result;
- B1 256k capacity with coherent generation;
- B1 drain after concurrency at least 90% of matched idle B1;
- B4 pooled aggregate decode at least 70 tok/s on the required natural-language
  and code fixtures;
- neither required B4 fixture below 60 aggregate tok/s;
- stable memory over admission, cancellation, compaction, and B4 -> B1 drain.

A coherent 50-70 tok/s B4 result may justify one targeted follow-up if profiling
identifies a concrete removable bottleneck. Below 50 tok/s, stop before adding
more engine complexity.

### 8.3 Strategic success

Even if isolated B1 is slightly slower, the migration may still be worthwhile
if it:

- delivers materially higher aggregate throughput under realistic concurrency;
- improves tail latency under load;
- supplies robust cancellation and prefix reuse;
- removes more custom scheduler/cache code than it adds in model plugins;
- remains maintainable against pinned and later upstream vLLM revisions.

## 9. Stop conditions

Stop or redesign the effort if any of these occurs:

1. The linear integration requires routine FP16 reconstruction.
2. Merged linears cannot retain independent EXL3 metadata without invasive core
   changes or excessive launches.
3. MoE loading duplicates or materializes the expert bank at full precision.
4. EXL3 operations cannot be made graph-safe without rewriting most kernels.
5. Mixed ranks select the wrong backend or vLLM assumes one uniform compute
   capability for all PP workers.
6. The actual bad-peer topology cannot sustain pipeline transfers through
   NCCL/SHM and needs an invasive communication fork.
7. A portable SM86/SM89 sparse MLA backend cannot fit or approach the existing
   gather path closely enough at 64k.
8. vLLM PP ownership of embedding/head or fixed cache memory makes 256k
   impossible after reasonable endpoint reordering.
9. B4 aggregate throughput fails the thresholds in Section 8 after profiling
   the single dominant bottleneck.
10. MTP fails its separate 5% matched speed gate.

An MTP stop does not imply stopping the base vLLM engine project.

## 10. Questions for the reviewing agent

The requested review should answer these with file/line evidence where possible:

1. Which exact vLLM interfaces must `Exl3QuantConfig` and its linear method
   implement for every GLM layer type?
2. Can a plugin quant method support `MergedColumnParallelLinear` while retaining
   separate `suh/svh/trellis/mul1` banks, or is a small model patch cleaner?
3. Can q-a/kv-a fusion be disabled through existing config/model logic without
   forking the GLM model?
4. What is the minimum correct `FusedMoEMethodBase` implementation for EXL3, and
   where should expert pointer tables live?
5. Does vLLM's loader expose expert and shard IDs in a way that maps directly to
   the existing EXL3 checkpoint names?
6. Can the existing pybind extension be registered as graph-compatible custom
   ops without moving CUDA sources into vLLM?
7. Are mixed per-rank attention backends supported when PP ranks have SM120,
   SM89, and SM86 devices in one engine?
8. Which vLLM sparse MLA backend semantics should the portable gather backend
   implement, including speculative query lengths and cache rollback?
9. Does `OffloadingConnector` support every GLM latent/indexer cache group and
   PP ownership pattern used here?
10. Does native MTP work with PP=8 for `GlmMoeDsaForCausalLM`, including
    embedding/LM-head sharing and the layer-78 draft cache? Identify tests or
    missing coverage.
11. Can PP endpoints be reordered safely to put the RTX PRO devices first and
    last while preserving the checkpoint layer order?
12. Which parts can remain fully out-of-tree, and what is the smallest justified
    vLLM fork diff?
13. What is the smallest representative minimodel/fixture that exercises all
    integration boundaries without loading 744B parameters?
14. Based on the answers, what should be the Phase 1 file list, test list, effort
    estimate, and GO/NO-GO decision?

## 11. Experiment and repository discipline

All implementation work must obey the repository rules:

- Keep all GLM plans, scripts, findings, and results under `GLM/`.
- Run model serving, evaluation, profiling, and other long tasks in named tmux
  sessions with logs under `/home/remichu/logs` or the established GLM log path.
- After every experiment, benchmark, or correctness run, append a complete entry
  to `GLM/experiment_result.md`.
- Every performance result must report both prefill tok/s plus TTFT and decode
  tok/s plus timed wall.
- Every speed result must include generation quality.
- Use exact-placement configuration for comparison baselines.
- Benchmark only the single fastest relevant sparse/high-context candidate
  during iteration.
- Preserve the current production launcher and placement until a complete
  replacement passes all gates.
- Commit completed, validated code/test/document changes in small traceable
  commits without absorbing unrelated dirty-worktree changes.

## 12. Expected outcome

The most likely favorable outcome is:

- an EXL3 vLLM plugin that reaches near-parity B1 speed;
- vLLM's process-based PP scheduler producing substantially higher aggregate
  throughput with multiple independent requests;
- stock vLLM engine facilities replacing custom request scheduling, cancellation,
  paged allocation, and possibly host KV offload;
- the existing ExLlamaV3 service retained as a B1 performance reference and
  fallback until the new path proves stable;
- MTP becoming a correct native-verifier experiment, with promotion dependent on
  a measured speed win rather than assumed from framework support.

The most likely unfavorable outcome is that EXL3 operators work, but the mixed
SM86/SM89 sparse backend or endpoint memory layout prevents full 256k parity. The
phased gates are designed to discover that before committing to a complete
engine migration.
