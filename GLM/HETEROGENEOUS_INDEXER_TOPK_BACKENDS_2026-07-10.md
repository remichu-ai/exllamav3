# Heterogeneous GLM DSA indexer top-k backends

**Date:** 2026-07-10 +08
**Status:** implementation design; no backend has been promoted by this document.
Reviewed 2026-07-10: source-level claims verified against local checkouts —
`run_row_topk` contract (`tiled_topk.py:1272`), b12x persistent CTA-0 init race
(`persistent_topk.py:374`, intra-CTA sync only), vLLM static device-property
cache (`csrc/libtorch_stable/topk.cu:28`) and graph-safety memset (`topk.cu:163`),
and the mla.py state names in section 4 all confirmed as described.
**Primary goal:** maximize faithful per-token GLM-5.2 decode speed by using the
best top-k kernel for each GPU architecture and length bucket in Meo's mixed
SM120/SM89/SM86 rig.
**Companion handover:**
`GLM/HANDOVER_HETEROGENEOUS_INDEXER_TOPK_2026-07-10.md`
**Profile that motivated this work:**
`GLM/DECODE_SPEED_NATIVE_IDX_PROFILE_2026-07-10.md`

## 1. Decision summary

Use a **per-device, per-length-bucket top-k backend**, selected before CUDA graph
capture:

| execution | initial backend to test | reason |
|---|---|---|
| eager, any GPU | `torch.topk` | already fast and correct; no graph-safety constraint |
| graphed SM120 | b12x `run_row_topk` | installed now; exact float32 row top-k; caller-owned outputs; capture-oriented CuTe launcher |
| graphed SM89/SM86 | current `ext.glm_idx_topk` initially | zero-risk fallback while the SM120 path is isolated |
| graphed SM89/SM86, second phase | ported vLLM `persistent_topk` or SGLang `fast_topk_v2`, whichever wins on that exact GPU | both are production DSA kernels; vLLM is designed for long rows |
| graphed SM120, optional long-row phase | fastest of b12x row, corrected b12x persistent, and ported vLLM persistent | do not assume the persistent kernel wins without measuring |

The first implementation should be intentionally narrow:

1. Add b12x `run_row_topk` only for SM120 segment graphs.
2. Keep the current extension kernel everywhere else.
3. Gate it at 32k sparse decode with real generation.
4. Try b12x row at 64k/128k on SM120 before any portable port. The SM89/SM86
   replacement (section 6) is justified only if b12x row fails at long rows or
   a placement change moves full-indexer layers off SM120 — the two SM89 calls
   cap at roughly 0.5 ms/token, which does not pay for a kernel port on its own.

This preserves the native GLM schedule: every `full` indexer layer computes a
fresh selection for every generated token, and only following `shared` layers
reuse that selection within the same forward. Cross-token reuse remains removed.

## 2. Why heterogeneous dispatch is the right shape

CUDA segment graphs are captured separately for each layer-split segment on its
own device. The top-k backend can therefore be chosen from the score tensor's
actual CUDA device capability before capture. Replay contains only the selected
kernel launch; it does not need a Python branch or a runtime architecture test.

Current production mask and logical-device map:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,6,7,2,1

cuda:0  RTX PRO 6000 Blackwell  SM120  188 SMs  95.0 GiB
cuda:1  RTX PRO 6000 Blackwell  SM120  188 SMs  95.0 GiB
cuda:2  RTX 5090                SM120  170 SMs  31.4 GiB
cuda:3  RTX 4090                SM89   128 SMs  23.5 GiB
cuda:4  RTX 3090                SM86    82 SMs  23.6 GiB
```

All five devices expose about 100 KiB shared memory per SM / 99 KiB opt-in per
block. This matters for FlashInfer's 128 KiB FilteredTopK path (section 7).

Pinned F7 placement:

| logical GPU | layers | full-indexer layers | full top-k calls/token |
|---|---|---|---:|
| cuda:0 SM120 | `[0, 27)` | `0,1,2,6,10,14,18,22,26` | 9 |
| cuda:1 SM120 | `[27, 59)` | `30,34,38,42,46,50,54,58` | 8 |
| cuda:2 SM120 | `[59, 68)` | `62,66` | 2 |
| cuda:3 SM89 | `[68, 76)` | `70,74` | 2 |
| cuda:4 SM86 | `[76, 78)` | none | 0 |

Thus **19/21 = 90.5%** of current target-decode top-k calls are on SM120. An
SM120-only optimization captures most of the available top-k win while leaving a
safe fallback for the tail. The backend must still be device-driven rather than
layer-hardcoded because future placements, larger caches, or different GPU masks
can move these boundaries.

Authoritative 78-layer full-indexer schedule:

```text
[0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54,
 58, 62, 66, 70, 74]
```

`index_topk_freq=4` describes this layer pattern. It is not permission to reuse
one selection across generated tokens.

## 3. Current bottleneck and opportunity

The faithful 32k eager profile measured 21 full-indexer calls per token:

| indexer region | measured cost |
|---|---:|
| complete `pf_idx` | 14.55 ms/token |
| `idx.topk` alone | 4.90 ms/token |
| `idx.topk` average | 232 us/call under region profiling |

The old graph-safe `ext.glm_idx_topk` uses one 256-thread block per row and a
32-bit-serial selection. Isolated measurements on the 3090 were:

| score width | old extension | `torch.topk` |
|---:|---:|---:|
| 16,384 | 141 us | 98 us |
| 32,768 | 611 us | 69 us |
| 65,536 | 1,369 us | 68 us |

A rejected experimental four-pass radix kernel proved that serialization is not
necessary: it reached 39 us at width 32,768 and 36 us at width 65,536. Its full
model quality gate failed, so those numbers are evidence of headroom, not a
kernel to restore.

The outer segment graph and the selector must be evaluated together. A faster
selector is most valuable inside the graph because eager `torch.topk` is already
fast and the outer graph removes the rest of the per-layer host dispatch.

**Expected ceiling.** `idx.topk` is 4.90 ms of a ~57 ms/token graphed decode
floor. An infinitely fast selector therefore caps the win at roughly 8-9%
decode; a realistic 232 -> ~50 us/call outcome is ~6-7%. Worthwhile, but this
bounds how far down the backend table it is rational to go — do not spend
multiple sessions chasing the last microseconds of a 5 ms budget.

## 4. Length-bucket behavior in the existing graph

The production segment graph is cached by power-of-two width `W`:

```text
T <= 16384       -> W=16384
16384 < T <=32768 -> W=32768
32768 < T <=65536 -> W=65536
...
```

Before each replay, a fixed-address device int32 tensor is updated with live
length `T`. `_glm_indexer_cache_update()` returns the fixed `[W, head_dim]` cache
view during segment capture. `glm_idx_score` launches over the stable backing
buffer and writes `-inf` for positions `t >= T`.

Consequences for a new selector:

- Select the backend using **device capability and graph width `W`**, not a live
  host read of `T` during replay.
- Pass the existing live device length tensor to kernels that accept lengths.
- Keep the input/output/scratch addresses fixed for the lifetime of the graph.
- Crossing 32,768 naturally captures a new `W=65,536` graph. It is legal for
  that graph to use a different selector than the `W=32,768` graph.
- Never rely only on stale slots being `-inf`; also provide live lengths when the
  backend supports them. This prevents a future score-kernel change from silently
  exposing stale rows.

The useful length tensor is already present as `_idx_score_tdev`, normally bound
to the per-layer or per-segment `_segment_graph_state_T` during outer capture.

## 5. Candidate A: b12x `run_row_topk` on SM120

Local source:

```text
/mnt/nvme2n1/gallama2/minimaxm3/b12x/
  b12x/attention/indexer/tiled_topk.py::run_row_topk
```

Properties:

- faithful CuTe DSL port of SGLang's DSA radix selector;
- float32 contiguous row scores;
- int32 per-row live lengths;
- supports `k in {512, 1024, 2048}`;
- 1,024 threads per CTA, radix 256;
- accepts caller-owned float32 output values and int32 output indices;
- also accepts an optional int32 `output_gather_table` remap (irrelevant for the
  first phase; potentially useful later for fusing the selection remap);
- no inter-CTA scratch or global synchronization in the row kernel;
- b12x is already importable from `exl_glm` and intentionally SM120-only;
- the compile key marks row width dynamic, while each CUDA graph still captures
  concrete launch arguments for its width bucket;
- output order is unspecified. This is not a new semantic: the production
  `_glm_indexer_topk_kernel` docstring already states that order is unspecified
  and sparse attention only consumes membership, which largely pre-answers the
  Gate 3 ordering concern (keep the gate anyway).

**Dependency note.** The first phase makes production decode depend at runtime
on the external editable b12x checkout. Record the b12x commit at backend
resolution time and log it once at capture alongside the selected backend
(Gate 4 already logs the backend). If the row kernel is promoted, vendor it
into this repository with Apache-2.0 attribution rather than shipping against
an untracked checkout.

Why this should be the first candidate:

1. It is available now without building all of SGLang or vLLM.
2. It avoids the rejected prototype's new custom CUDA implementation.
3. It has preallocated-output support required by the outer graph.
4. It covers 19 of 21 top-k calls under the current pinned placement.
5. It can be tried at all widths, including 64k/128k, before adding a more
   complicated persistent selector.

Do not confuse it with b12x `run_persistent_topk2048`. The persistent wrapper
explicitly falls back to `torch.topk` when its score width is `<=32768`; the row
kernel is the relevant b12x candidate for `W=16384` and `W=32768`.

### Required integration state per full-indexer layer

Add persistent tensors alongside the existing `_idx_topk_out` state:

```text
_idx_topk_values    float32 [rows, k]
_idx_topk_out       int32   [rows, k]   (already exists)
_idx_topk_lengths   alias the existing live int32 T state where possible
```

Do not allocate these inside capture. The b12x call should always receive
`output_values=` and `output_indices=`.

### Warmup rule

CuTe DSL compilation must finish before outer graph capture. Warm the exact
backend on every SM120 device and relevant width bucket on a side stream, then
capture. A first JIT compile inside `torch.cuda.graph(...)` is not allowed.

Warm with the **exact persistent tensors** capture will use — same score
buffer, same caller-owned outputs, same live length tensor, same stream
ordering — so any lazy wrapper-side allocation or metadata caching happens
outside the graph, not just the JIT compile.

Importing b12x is safe on other architectures; launching its kernels is not.
The device gate must be based on the actual score tensor device:

```python
major, minor = torch.cuda.get_device_capability(index_scores.device)
is_sm120 = (major, minor) == (12, 0)
```

Do not infer architecture from logical or physical ordinal.

## 6. Candidate B: persistent selectors for long rows and non-SM120 GPUs

### vLLM persistent top-k — preferred portable source

Local source:

```text
/mnt/nvme2n1/gallama2/minimaxm3/vllm/
  csrc/libtorch_stable/persistent_topk.cuh
  csrc/libtorch_stable/topk.cu
  tests/kernels/test_top_k_per_row.py
```

Properties:

- built for the DSA indexer;
- float32 input, int32 lengths/output;
- supports `k in {512, 1024, 2048}`;
- preallocated output and 1 MiB uint8 workspace;
- specialized short/medium paths and cooperative multi-CTA radix for rows over
  32k;
- CUDA-graph-specific state handling: its launcher unconditionally records a
  `cudaMemsetAsync` of row state before every kernel launch;
- tests compare against `torch.topk`, including low-bit score patterns;
- generic CUDA implementation suitable for SM86, SM89, and SM120 when compiled
  into the ExLlama extension.

Required adaptation before porting:

- vLLM's launcher caches `num_sms` and maximum shared memory in function-static
  variables. That assumes a homogeneous/single-device process. ExLlama runs all
  five heterogeneous devices in one process, so cache properties by CUDA device
  ID or query them per capture. A process-wide first-device value is unsafe.
- Preserve the unconditional, stream-ordered workspace memset. The vLLM source
  explicitly documents an earlier graph-replay correctness bug when state was
  not reset.
- Retain Apache-2.0 attribution and notices for copied code.

This is the leading portable replacement for `ext.glm_idx_topk`, **but it is
conditional, not scheduled**. The two SM89 full-indexer calls cap the port's
standalone win at roughly 0.5 ms/token, which does not justify the work. Port
it only if (a) b12x row proves inadequate at 64k/128k rows on SM120, or (b) a
placement/topology change moves a meaningful number of full-indexer layers off
SM120.

### SGLang `fast_topk_v2` — simpler portable alternative

Local source:

```text
/mnt/nvme2n1/gallama2/minimaxm3/sglang/
  sgl-kernel/csrc/elementwise/topk.cu
  sgl-kernel/python/sgl_kernel/top_k.py::fast_topk_v2
```

Properties:

- SGLang's default DSA top-k backend;
- exactly optimized for `k=2048`;
- preallocated int32 output at the native operator level;
- 1,024-thread radix-256 selector;
- build targets cover the architectures in this rig;
- Apache-2.0.

`sgl_kernel` is not installed in `exl_glm`. Installing the entire package is not
the preferred integration; either vendor the isolated kernel with attribution or
use it as a reference. Benchmark it against the vLLM persistent implementation
on the actual 4090 and 3090 before choosing.

### b12x persistent top-k — do not enable unchanged

Local source:

```text
/mnt/nvme2n1/gallama2/minimaxm3/b12x/
  b12x/attention/indexer/persistent_topk.py
```

It is attractive for SM120 long rows, but the current local implementation
initializes shared global row state from CTA 0 inside the kernel before a
cooperative inter-CTA barrier. There is no cross-CTA synchronization between
that initialization and another CTA's first global atomic increment. This is the
same class of race that the newer vLLM launcher avoids with a stream-ordered
pre-launch memset.

Therefore:

- do not promote the current b12x persistent path merely because an isolated
  random-input test passes;
- first make state initialization unambiguous: pre-launch memset captured as a
  graph node, and remove or correctly synchronize the redundant in-kernel reset;
- replay a changing-input graph hundreds of times at 32k-boundary, 64k, and 128k
  lengths;
- compare it against b12x row and vLLM persistent on SM120. Keep it only if it is
  measurably faster and passes the full gate.

Avoid editing the external b12x checkout as an untracked production dependency.
Prefer an upstreamed fix or a locally vendored, attributed adapter/kernel if the
persistent implementation wins.

## 7. Candidate C: FlashInfer — currently blocked on this rig

The newer local FlashInfer checkout contains a strong API:

```text
/mnt/nvme2n1/gallama2/minimaxm3/flashinfer/
  flashinfer/topk.py::top_k
  include/flashinfer/topk.cuh
```

It supports deterministic output, explicit smaller/larger-index tie breaking,
`k=2048`, and `dsa_graph_safe=True`. SGLang exposes it as a production DSA
backend.

It is not currently usable for our graph-safe path:

1. Installed FlashInfer is `0.5.3` and has no `flashinfer.top_k` symbol.
2. The local graph-safe/tie-break path forces FilteredTopK.
3. FilteredTopK requires 128 KiB dynamic shared memory.
4. Every GPU in the current rig reports only about 100 KiB shared memory per SM
   and 99 KiB opt-in per block.
5. The dispatcher returns `cudaErrorNotSupported` when graph-safe mode is
   requested without the required shared memory.

Do not spend the next session building FlashInfer unless first redesigning its
FilteredTopK shared-memory footprint. It is a useful correctness/API reference,
not the fastest path to a result on this hardware.

## 8. Proposed ExLlama backend API

Prefer one explicit selector policy over accumulating more Boolean flags:

```text
GLM_IDX_TOPK_BACKEND=auto        # production candidate after promotion
GLM_IDX_TOPK_BACKEND=exl         # current extension, rollback
GLM_IDX_TOPK_BACKEND=b12x_row    # diagnostic; errors on non-SM120 graph call
GLM_IDX_TOPK_BACKEND=vllm        # future portable port
GLM_IDX_TOPK_BACKEND=sgl         # optional diagnostic port
```

Until the new path passes all gates, keep the default behavior unchanged and
require an experimental flag. After promotion, `auto` should resolve roughly as:

```text
eager                         -> torch.topk
captured + SM120              -> measured SM120 winner for W
captured + SM89               -> measured SM89 winner for W
captured + SM86               -> measured SM86 winner for W
unknown/unsupported condition -> current ext.glm_idx_topk
```

The resolution should be stored per MLA module/graph bucket. Avoid checking an
environment variable or device property on every replay; replay bypasses Python
anyway.

Potential helper boundary in `exllamav3/modules/mla.py`:

```python
_glm_indexer_topk_graph(index_scores, k_sel, lengths, bucket_width)
```

Responsibilities:

- resolve backend before warmup/capture;
- allocate/reuse output and scratch;
- warm any JIT kernel;
- launch only graph-safe operations;
- return int32 `[rows, k]`;
- stay row-count generic — the current helper already takes `rows` from the
  score shape, and the planned MTP verify-like-decode path will call it with
  rows>1;
- preserve the current eager `torch.topk` path outside graph capture.

Do not route prefill streaming top-k through this helper. The production 64k+
prefill selector is a separate bounded-memory tiled algorithm and is not the
bottleneck addressed here.

## 9. Correctness gates — mandatory before speed claims

The rejected radix experiment showed that random set parity alone is
insufficient. Use the following staged gate.

### Gate 0 — static contract

For every backend/device/width under test:

- dtype and layout accepted;
- output is int32 `[rows, 2048]`;
- every valid index satisfies `0 <= idx < live_T`;
- exactly `min(live_T, 2048)` valid indices;
- no duplicate valid indices;
- unused slots are `-1` when `live_T < 2048`;
- caller-owned output pointer is unchanged across calls/replays;
- scratch pointer and capacity remain unchanged.

Test widths around boundaries, not only powers of two:

```text
2047, 2048, 2049
16383, 16384, 16385
32767, 32768, 32769
65535, 65536, 65537
131071, 131072
```

### Gate 1 — selected values against `torch.topk`

Use random, real captured, negative, `-inf` padded, low-bit, and tied scores.

- For distinct scores: exact selected index-set equality.
- For ties: selected-score multiset equality and valid boundary membership;
  PyTorch does not guarantee a universal tie-index convention.
- Compare the minimum selected score and maximum rejected score.
- Run repeated eager calls to detect stale counters or nondeterministic missing
  entries.

### Gate 2 — changing-input CUDA graph replay

Capture once with fixed buffers, then for at least several hundred replays:

- mutate input scores each replay;
- vary live length within the captured width bucket;
- include lengths immediately below/above 32k;
- verify every output against an eager reference after replay;
- test simultaneously on all devices that will own full indexer layers;
- ensure no hang, illegal access, duplicate, stale index, or old-input output.

This gate is specifically designed to catch cooperative state-reset races.

### Gate 3 — real attention-boundary comparison

Capture real GLM index scores and latent cache state at representative full
indexer layers on SM120 and SM89. For candidate and reference selections:

1. compare selected score sets;
2. run the actual gather attention consumer;
3. compare attention output cosine, max/mean absolute delta, and finiteness;
4. run downstream `o_proj` or at least the layer output boundary;
5. distinguish set differences from ordering-only reduction differences.

If an unsorted selector produces unacceptable boundary drift, A/B one explicit
post-ordering policy rather than guessing:

- score-descending order (closest to default `torch.topk(sorted=True)`), or
- index-ascending order (stable and gather-friendly).

Ordering costs must be included in the selector benchmark.

### Gate 4 — full 32k sparse model

**This gate is confounded by a known pre-existing flake.** The production
config already produces corrupted `!!!!` output in roughly 1 of 4 runs
(open item from the gather work). A single run therefore cannot attribute a
coherence pass or fail to the new selector: a pass could be luck, a fail could
be the background flake. Run the gate **3-4 times**, record the observed
corruption rate next to the known baseline rate, and only attribute corruption
to the selector if its rate is clearly worse. Root-causing the flake first
would make this gate far cheaper and is preferred if practical.

The production decision gate is a full-model 32k sparse run (repeated per the
above) using the pinned placement and segment graph:

- record prefill tok/s and TTFT;
- record decode tok/s with JIT excluded by warmup;
- inspect generated text;
- require coherent, non-degenerate output (`max_run=1`, reasonable uniqueness,
  no phrase collapse/NUL/repeated newline failure);
- confirm fresh top-k execution on all 21 full layers per token;
- log exact backend selected per device and width bucket once at capture.

GLM target prefill is inherently nondeterministic due atomic MoE accumulation.
Do not require the first generated token to match another run exactly. Do require
bounded metrics and coherent generation.

### Gate 5 — 64k/128k continuation

Only after 32k promotion:

- test the single fastest long-row backend at 64k;
- then test 128k if placement/cache capacity permits;
- do not run a broad backend sweep in the full model;
- always report both prefill and decode even though only decode top-k changed.

## 10. Performance methodology

### Isolated microbenchmark

Create `GLM/bench_idx_topk_backends.py` in the next session. It should:

- run inside tmux with a persistent log;
- benchmark one physical GPU at a time;
- support `exl`, `torch`, `b12x_row`, and later `vllm`/`sgl`;
- use rows=1, float32, k=2048 as the primary case, plus a rows=2..4 case: the
  planned MTP verify-like-decode path produces multi-row selections per call,
  and qualifying rows>1 now avoids a second qualification round later
  (`run_row_topk` is per-row-CTA, so it scales naturally, but measure it);
- use preallocated inputs/outputs/scratch;
- report eager and CUDA-graph replay median/p10/p90 microseconds;
- verify correctness before printing a speed result;
- test the production bucket widths 16k, 32k, 64k, and optionally 128k;
- include changing-input replay, not only repeated identical inputs;
- log GPU name, capability, SM count, source commit, and backend.

Do not infer full-model speedup by multiplying the best isolated number alone.
The full graph can expose launch ordering, scratch, and cross-device effects.

### Full-model fast iteration

This change targets sparse high-context decode, so the meaningful full gate is
32k, even though ordinary fast iteration often uses 16k. Use the current pinned
F7 placement, low reserve needed at 32k, and the production segment graph. Compare
one candidate against the current faithful native baseline; do not sweep all
backends in the full model.

Use tmux and log output. After every benchmark/test experiment, append a complete
entry to `GLM/experiment_result.md` per repository policy.

## 11. Expected implementation files

First SM120 phase:

```text
exllamav3/modules/mla.py
GLM/bench_idx_topk_backends.py              # new isolated gate/bench
GLM/experiment_result.md                    # after every run
```

Portable persistent phase, if justified:

```text
exllamav3/exllamav3_ext/glm_idx.cu/.cuh     # or isolated new topk CU/CUH
exllamav3/exllamav3_ext/bindings.cpp
exllamav3/ext.py / extension exports as required
tests or GLM-specific top-k correctness probe
```

Keep the change surgical. Do not refactor the prefill indexer, DSA gather, or
cross-device selection handoff as part of this backend swap.

## 12. Rollback and promotion policy

- Every new backend must have an explicit rollback to the current extension.
- Unsupported architectures or shapes fall back; they must never silently call
  an SM120-only kernel.
- A backend that wins isolated speed but fails attention-boundary or generation
  quality is rejected.
- A backend that is coherent but slower is not promoted.
- Do not update the AGENTS.md production environment until a full sparse run
  passes both speed and quality.
- Once promoted, update this document, the native-indexer profile, GLM README,
  AGENTS.md best-results section, and experiment log, then commit.

## 13. Local source versions inspected

```text
b12x       commit 97b3d64 (2026-07-07), editable/importable in exl_glm
SGLang     commit 13dc5f2dc7 (2026-07-01), sgl_kernel not installed
vLLM       commit 4e5ca89cf; persistent top-k history includes 855cd4d78
FlashInfer commit 5197858b (2026-06-23); installed package is older 0.5.3
```

All candidate source repositories declare Apache-2.0. Preserve required notices
when copying or adapting code.

## 14. Final recommendation

Start with b12x `run_row_topk` on SM120 because it is the smallest integration
and covers 90.5% of current top-k calls. Keep the existing extension on the two
SM89 full-indexer layers. If the 32k full-model gate passes, extend b12x row to
the 64k/128k buckets next. Port vLLM's persistent selector (fixing its
device-property cache for heterogeneous execution) only if b12x row fails at
long rows or placement moves full-indexer layers off SM120 — its standalone
SM89 win is ~0.5 ms/token and does not justify the port. Evaluate b12x
persistent only after its inter-CTA state initialization is made graph-safe.

The target is not one universal kernel. The target is the fastest validated
backend table for each SM family and graph width while preserving fresh native
selection semantics.
