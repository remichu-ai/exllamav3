# Proposal: Host-RAM L2 for ExLlamaV3's paged KV cache

**Date:** 2026-07-14

**Status:** PHASE 0-6 COMPLETE 2026-07-14 — the funding, byte-exact page
round-trip, synchronous forced-hit, GLM sparse canonical/derived-state,
bounded background-spill, exact production multi-GPU, and corrected strict-
quality production-shaped agentic gates passed (section 20). The host tier
remains programmatic and disabled by default, with no true-TP fanout, Gallama
setting, MTP resume, or production routing.

**Primary target:** GLM-5.2 sparse/high-context agentic serving in Gallama/ExLlamaV3

**Decision requested:** Treat the native RAM-L2 implementation and Phase 6
agentic gate as complete. Gallama integration, MTP resume, production
routing/defaults, and optional NVMe L3 remain separate authorizations.

---

## 1. Executive summary

ExLlamaV3 already has a GPU-resident paged prompt cache. The cache is divided
into 256-token physical pages. Completed pages are keyed by a chained hash of
their token IDs and the previous page hash, shared across jobs by reference
count, retained after becoming unreferenced, and evicted by age when GPU pages
are needed.

This proposal adds a host-RAM L2 behind that existing GPU L1:

```text
incoming token-prefix hashes
          |
          v
  GPU page-table lookup ---- hit ----> reuse GPU page
          |
         miss
          v
    host-page lookup -------- hit ----> allocate GPU page, restore, reuse
          |
         miss
          v
       recompute suffix normally
```

The unit of storage remains one immutable, complete 256-token page. The host
cache is not a llama.cpp-style whole-slot snapshot, is not OS swap, and is not a
HiSparse-style attention backend that reads CPU KV during every decode token.
All pages needed by an active sequence remain in GPU memory while that sequence
is running.

For GLM-5.2, a page is valid only when every canonical cache component moves
together. At minimum this means the latent MLA cache and the DSA indexer-K
sidecar for every relevant layer. Cache-format tensors such as Q8 scales and
raw RoPE rows are part of the same payload. Derived mirrors such as b12x packed
state, contiguous latent views, cached selections, and graph staging are not
independent sources of truth; they must be rebuilt or invalidated before a
restored page is used.

The intended benefit is retention of many paused agent conversations and shared
system/repository prefixes after GPU eviction. It is not intended to increase
the maximum length of one continuously active sequence.

### Recommended decision

Proceed to a small correctness and transfer-bandwidth prototype only after
expert review. Use:

- the current ExLlamaV3 chained page hashes and page reference accounting;
- SGLang/vLLM-style hierarchical page residency and host transfer concepts;
- llama.cpp's agent lifecycle, hard byte limit, and forced-eviction tests as
  behavioral references;
- a page-granular host layout and no whole-session blobs;
- full pages only for the first version;
- RAM only, process-local, disabled by default;
- target-model cache only for the first production gate, with MTP/draft cache
  support deferred until it has an explicit state contract.

The 2026-07-14 review (section 18) confirmed every structural claim against the
current tree, answered the section 14 questions, and identified three binding
conditions: the paged DSA indexer sidecar must become a hard precondition of
enabling L2 at every batch size; restore transfers must be batched per (layer,
tensor) across all restored pages rather than issued per page; and admission
must preflight the whole prompt, pin every reusable L1 page, and atomically
reserve all L2 destinations plus suffix/output capacity before transfer begins.

The subsequent LMCache `dev` review (section 19) found useful, production-
relevant cache semantics and explicit GLM-5.2/MiniMax-M3 support, but also three
first-rollout blockers: its CUDA path is single-device per registered context,
its multi-rank layout assumes homogeneous TP-style shards rather than this
server's irregular layer split, and its CPU L1 is durable pinned memory rather
than a pageable slab behind bounded pinned staging. Adopt its design lessons;
do not add or fork the LMCache runtime in Phases 0-6.

---

## 2. Problem and workload

Meo's agentic workloads repeatedly submit long prefixes containing a stable
system prompt, tool definitions, repository context, and conversation history.
Tool execution or another request can leave a conversation inactive long enough
for its GPU prompt pages to be evicted. When the conversation resumes, the
server has to recompute the evicted prefix even though the exact token prefix
was seen before.

The current GPU prompt cache already gives a very large win when the pages are
still resident. A validated 35.9k concurrent GLM run reused 35,840 tokens / 140
pages and reached first token in about 0.50 seconds, while the cold peer took
about 28.75 seconds. A host hit will be slower than a GPU hit but should be much
faster than repeating 78 layers of sparse prefill.

The target workload has these properties:

- low to moderate active concurrency;
- many paused conversations;
- exact reuse of long serialized prefixes across turns;
- branches that share a large common prefix;
- expensive 32k-128k sparse prefill;
- enough aggregate GPU KV capacity for active requests, but not for every idle
  conversation indefinitely.

The cache will not help past the first token-page mismatch. Dynamic timestamps,
non-deterministic tool ordering, changed templates, changed adapters, or changed
tokenization can shorten the reusable prefix. A partial final page is expected
to be recomputed in the first version, bounding the extra work to at most 255
old tokens plus the new suffix.

---

## 3. Current ExLlamaV3 cache model

### 3.1 Physical pages and hashes

`exllamav3/generator/pagetable.py` currently provides:

- `PAGE_SIZE = 256` physical pages;
- one `CachePage` metadata object per physical GPU page;
- a 128-bit BLAKE2b hash over the page's token IDs and previous page hash;
- `referenced_pages` for pages used by live jobs;
- `unreferenced_pages` for reusable/evictable prompt pages;
- reference sharing for identical prefixes;
- age/access-serial victim selection;
- copy/revert behavior for unique tails;
- page-table validation and defragmentation.

The chained hash already distinguishes the same 256 token IDs reached through
different earlier prefixes. Full decode-produced pages are hashed when they
become complete, so agent-generated history is naturally eligible for later
reuse. This is preferable to a policy that stores prompt-only blocks.

### 3.2 Cache-layer ownership

`exllamav3/cache/cache.py` owns one concrete `CacheLayer` per attention-layer
instance. Existing concrete layers expose page copying and enumerate their
backing tensors through `get_tensors()`.

For GLM latent MLA:

- FP16 cache layers own `k` and, when required, `v`;
- compressed layers can own `qk`, `k_fp16`, `k_raw`, `qv`, `sk`, and `sv`,
  depending on the selected layout;
- concurrent GLM caches can own `indexer_k`, an FP32 DSA sidecar using the same
  physical page IDs as latent KV;
- `copy_page()` and defragmentation already move `indexer_k` with the latent
  cache when it is page-owned.

The 2026-07-11 prompt-cache repair proved that arbitrary shared-prefix reuse is
safe only when the DSA indexer state follows the same physical pages as latent
KV. A host tier must preserve that invariant. It must not restore latent KV
while leaving module-global indexer rows from a different sequence.

### 3.3 Paged versus unified

ExLlamaV3 does not use llama.cpp's monolithic unified KV-cell representation.
It uses a shared physical page pool. Paged and unified are not opposites:
ExLlamaV3's page pool is already globally reusable across jobs, which provides
the property that llama.cpp gains from unified KV without sharing its storage
format.

Consequently, the correct insertion point is page eviction and page lookup,
not save/restore of a server slot.

### 3.4 State that is not automatically portable

The fastest single-sequence GLM paths maintain derived or address-stable state
outside the canonical paged cache, including some combination of:

- b12x packed latent mirrors;
- a contiguous latent mirror;
- module-contiguous DSA indexer workspace in single-sequence modes;
- cached top-k/gather selections;
- CUDA-graph static pointers, lengths, and block tables.

These structures cannot be silently assumed correct after a physical page is
restored at a new page index. The design needs a defined hydration/invalidation
hook. The first correctness prototype should use the canonical paged path and
must not claim success merely because raw latent tensors round-trip.

---

## 4. Reference implementations inspected

The references below are local checkouts under
`/mnt/nvme2n1/gallama2/minimaxm3`.

### 4.1 vLLM

Revision inspected: `bec0a4ede621bc9f1ec7be39b79ed2e286da4ca1`
(2026-07-11).

vLLM provides native KV offloading with GPU blocks copied into a CPU tier. Its
default CPU spec uses pinned host memory, promotes host hits back to GPU, has
byte-sized capacity configuration and metrics, and can be extended to multiple
tiers. Its default `offload_prompt_only=true` is not suitable for our agent
history unless changed, because completed decode pages are valuable on the next
turn.

Useful references:

- `vllm/docs/features/kv_offloading_usage.md`
- `vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`
- `vllm/vllm/v1/kv_offload/cpu/`

### 4.2 SGLang HiCache

Revision inspected: `65abb2384271d897def9d8aaf529b578bd22e63c`
(2026-07-11).

SGLang HiCache models GPU as L1, host RAM as L2, and optional external storage
as L3. It retains prefix-tree metadata across tiers, supports local matching,
write-back and promotion, and documents page-oriented host layouts and
layer-overlapped transfers.

The local branch contains explicit strategies for:

- DSA latent KV plus indexer sidecar;
- MiniMax sparse KV plus index-K sidecar.

This is the closest architectural reference for GLM ownership and transfer
layout.

Useful references:

- `sglang/docs/advanced_features/hicache_design.md`
- `sglang/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`
- `_DsaStrategy`
- `build_minimax_sparse_hicache_stack`

### 4.3 llama.cpp host-memory prompt cache

Checked-out branch revision:
`87e767e5c35a78ee36c3902d668a35876ab5fe71` (2026-06-15). The local
`origin/master` also contains the later strict-size fix `6c487e2f7`.

llama.cpp's `--cache-ram` feature saves idle sequence state to ordinary host
memory, clears idle unified-KV slots, finds the best later state by longest
common prefix, restores target and draft state, and enforces a byte limit. Its
DSA state serialization writes the MLA cache and lightning-indexer cache
together.

It is a strong behavioral and testing reference but not the desired physical
layout for ExLlamaV3. A llama.cpp entry is a whole-sequence byte vector. That
duplicates shared prefixes between branches and makes eviction/restore scale
with the complete session rather than with individual missing pages.

Useful references:

- `llama.cpp/tools/server/server-context.cpp`
- `llama.cpp/tools/server/server-task.cpp`, `server_prompt_cache`
- `llama.cpp/src/llama-kv-cache-dsa.cpp`, `state_write/state_read`
- `llama.cpp/tools/server/tests/unit/test_kv_keep_only_active.py`

### 4.4 LMCache

Revision inspected: `d80bacf902f5d831d84e38e8ccc2038e8c3498d9`
(`dev`, 2026-07-13), in
`/mnt/nvme2n1/gallama2/minimaxm3/LMCache`.

LMCache is an Apache-2.0 hierarchical KV-cache service with CPU, disk, and
remote backends. Its multiprocess mode runs a separate server and exposes
lookup, store, and retrieve operations to serving-engine connectors. The
current code has several directly relevant properties:

- token-chunk hashing and longest continuous-prefix lookup;
- atomic host-object read/write reservations, LRU eviction, backpressure,
  metrics, and fail-closed stores;
- paged GPU block-ID transfers over CUDA IPC;
- multiple cache/object groups with independent block geometry;
- documented, validated vLLM recipes for GLM-5.2 DSA and MiniMax-M3's main KV
  plus non-reconstructable indexer sidecar.

These are strong external confirmation that a page/chunk-granular RAM tier can
handle sparse models without falling back to whole-session snapshots. In
particular, LMCache looks up and locks the continuous host prefix before the
engine submits destination block IDs; it does not discover and restore one
page at a time. This supports section 5.2's whole-prefix planning requirement.

It is not directly compatible with the current ExLlamaV3 production runtime:

- its public engine enum and worker adapter support vLLM/SGLang/TRT-LLM, not
  ExLlamaV3; the CUDA worker path currently imports vLLM cache wrapping and
  registers `EngineType.VLLM`;
- one GPU cache context chooses one device/stream and assumes its registered
  tensors live on that device;
- multi-rank lookup assumes one shared per-chunk layout across ranks. The
  production ExLlamaV3 layer split (`26/23/6/5/4/5/4/5`) gives every GPU a
  different layer payload, unlike homogeneous TP ranks;
- ExLlamaV3's FP16/Q8 page schema and derived-state hydration are not LMCache
  engine formats and would still need an ExLlama-specific exporter/importer;
- its CPU multiprocess L1 allocators pin the durable cache arena (eagerly or in
  64-MiB lazy increments). That does not satisfy this host's 15.6-GiB memlock
  constraint or section 7.2's 32-GiB pageable-slab design;
- its native retrieve staging batches at most four chunks, while store is
  intentionally batch size one. This may be adequate for vLLM but does not
  establish Condition 2's production restore-bandwidth target here;
- the package is marked Alpha and brings a large serving/storage dependency
  surface. Installing it in the ExLlama environment would add churn without
  removing the engine-owned correctness work.

Useful references:

- `docs/source/mp/index.rst`
- `docs/source/mp/hybrid_models.rst`
- `docs/source/recipes/glm5_2.rst`
- `docs/source/recipes/minimax_m3.rst`
- `lmcache/v1/multiprocess/modules/lookup.py`
- `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py`
- `lmcache/v1/platform/cuda/cache_context.py`
- `lmcache/v1/distributed/memory_manager/l1_memory_manager.py`
- `lmcache/v1/memory_allocators/lazy_memory_allocator.py`

### 4.5 Reference synthesis

| Concern | Reference to follow |
|---|---|
| Agent idle/resume behavior | llama.cpp |
| Physical storage unit | current ExLlamaV3 pages |
| Prefix deduplication | current ExLlamaV3 chained hashes |
| DSA/MLA sidecar ownership | SGLang HiCache and current paged GLM fix |
| CPU-tier capacity and metrics | vLLM and llama.cpp |
| Async/page-layer transfer layout | SGLang HiCache |
| External service, locks, and future L3 | LMCache |
| Live CPU-backed sparse attention | explicitly out of scope |

---

## 5. Proposed semantics

### 5.1 Residency tiers

Each immutable full-page hash may be in one or both tiers:

```text
L1_ONLY     GPU page is valid; no ready host copy
L1_AND_L2   GPU page and ready host copy both exist
L2_ONLY     host copy exists; no GPU page currently has the hash
ABSENT      recomputation is required
```

Referenced pages must always be in L1. An active forward must never directly
read L2. An unreferenced L1 page can be copied to L2 and can later be reused
from either tier.

### 5.2 Lookup and atomic admission

`Sequence.prepare()` already supplies the complete chained full-page hash list
and the unique-page requirement for the prompt tail and requested output before
physical allocation begins. L2 admission must use that whole-request view in a
two-phase plan/commit operation rather than extending the current per-page loop
with an immediate restore on each miss.

**Phase A — non-mutating preflight:**

1. Scan the requested full-page hash chain in logical order and classify every
   page as a referenced/unreferenced L1 hit, an L2 hit, or absent.
2. Define the reusable prefix as the longest continuous run available from
   either L1 or L2. Stop useful reuse at the first page absent from both tiers;
   later non-contiguous hits would be overwritten during suffix recomputation.
3. Record every L1 page in that prefix and every L2 page requiring a GPU
   destination. Account for the cold suffix, partial tail, and all pages needed
   by the requested maximum output.
4. Verify that the complete request can be admitted without evicting a page
   referenced by another live request. If it cannot, wait/apply normal
   backpressure; do not begin a partial restore.

**Phase B — atomic reservation and commit:**

1. Pin all L1-hit pages in the reusable prefix before choosing any victim. This
   prevents restoration of an earlier L2 page from evicting a later L1 page
   needed by the same prompt.
2. Select a disjoint victim/destination set for all L2 hits and reserve all
   cold-suffix/output pages in the same coordinator transaction. Exclude
   referenced, transfer-pinned, and already reserved pages.
3. Mark L2 destinations `RESTORING` before any H2D transfer. A reserved or
   restoring page is not eligible for victim selection by this or another job.
4. Import the entire planned `(gpu_page, host_slot)` set using the batched
   per-(layer, tensor) transfer contract from section 18.3.
5. Mark restored pages fully valid, count them as cached prefill, and publish
   the request block table only after every layer/rank transfer completes.
6. If planning or reservation fails, roll back the whole reservation and apply
   admission backpressure. If import fails, invalidate the affected
   destinations and safely recompute after capacity is reserved; never expose a
   partially committed block table.

This order prevents same-request victim chasing. Host entries remain valid
after promotion, so an L2 hit may become `L1_AND_L2` rather than consuming its
host source. The initial implementation may keep the committed restore
synchronous at job admission. A later version may coalesce concurrent lookups
of the same in-flight hash behind one completion event.

### 5.3 Admission and write policy

Only immutable pages satisfying all of the following are eligible for the
proposed background-spill policy:

- `ref_count == 0`;
- `kv_position == PAGE_SIZE`;
- stable chained hash rather than a random/unique-tail hash;
- canonical GLM page state is complete;
- no incompatible multimodal/adapter/runtime state;
- no existing ready L2 copy of the same key.

Three policies are possible:

1. **Synchronous write-back at victim reuse.** Minimal work but adds eviction
   latency directly to allocation and cannot overwrite the victim until D2H
   completes.
2. **Write-through when each page becomes full.** Makes future eviction cheap
   but copies pages that may never be evicted and adds traffic during prefill.
3. **Background spill after the last reference is released.** Keeps the GPU
   copy usable, normally finishes before eviction, and targets completed idle
   agent history.

The proposed production policy is option 3. A correctness prototype may begin
with synchronous copies, but its latency must not be presented as the final
design. If a GPU victim is needed while its spill is in flight, allocation must
either select a different victim or wait for that page's completion before
overwriting it.

If the spill queue or host cache is full, offload should be skipped rather than
stalling active inference. L2 is an optimization, not a correctness dependency.

### 5.4 Host eviction

The host tier has a strict byte limit. The first policy can be LRU by last L2
lookup or completed write, with these constraints:

- never evict an entry being copied in or out;
- never exceed the configured hard limit, including pending allocation;
- drop superseded/incomplete transfers cleanly;
- prefer already duplicated L1+L2 entries over L2-only entries when other
  value signals are equal;
- expose enough metrics to evaluate whether prefix-tree-aware eviction is
  needed later.

Pure page LRU may retain a later page after evicting an earlier ancestor, making
the later page unusable as a continuous cached prefix. A prefix-aware policy
could instead value root/shared pages or complete chains. This is an expert
review question; the first version can retain LRU if it records orphaned L2
hits and effective reusable-prefix length.

### 5.5 Full pages only

Partial host pages are excluded initially because:

- they do not have the stable completed-page hash contract;
- ExLlamaV3 partial prompt reuse has had independent correctness failures;
- copy-on-write and mutation make their lifetime more complex;
- recomputing fewer than 256 old tokens is small compared with restoring a long
  agent prefix.

Production GLM should continue using `use_partial_prompt_cache=false` while this
proposal is evaluated.

---

## 6. Host payload contract

### 6.1 Metadata

A conceptual host record is:

```text
HostPageRecord
    namespace/fingerprint
    phash
    prev_hash
    256 token IDs or a compact verification copy
    host slot ID
    payload bytes
    last-access serial
    state: COPYING_OUT | READY | COPYING_IN
    per-worker/per-device completion status
```

The token copy is cheap and allows collision/corruption validation before a
host hit is trusted. The in-process namespace should at least bind the record
to the exact `Cache` instance and tensor schema. If persistence or cross-process
sharing is added later, the fingerprint must also include the exact model,
weight/quant identity, cache format, page size, RoPE/runtime configuration,
adapter identity, and any other input not represented by token IDs.

Disk persistence and cross-server sharing are not part of phase 1.

### 6.2 Canonical per-layer tensors

The host page must preserve the concrete cache representation byte-for-byte,
not dequantize and requantize it. Depending on `CacheLayer`, this includes the
page slice of every non-null canonical tensor:

```text
FP16: k, optional v, page-owned indexer_k
Q8/FP8 layouts: qk or k_fp16, optional k_raw, sk, qv, sv, indexer_k
```

An explicit cache-layer API is preferable to assuming that every tensor from
`get_tensors()` can always be indexed identically:

```text
CacheLayer.page_schema()
CacheLayer.export_page(page_index, host_destination, stream)
CacheLayer.import_page(page_index, host_source, stream)
```

The exact names are not prescribed. The required properties are:

- concrete layers define their own complete payload;
- schema, dtype, shape and byte count are inspectable;
- import/export operate on one physical page;
- partial-page support is not implied;
- TP workers can execute the same operations locally;
- new cache tensors cannot be silently omitted.

Tests should fail when a cache layer adds a tensor without updating its page
schema.

### 6.3 GLM DSA requirement

Host caching must require page-addressable canonical DSA indexer state even in
a batch-1 configuration. If the active fast path uses only a module-global
contiguous indexer cache, one of these must happen before host hits are enabled:

1. promote the page-owned `indexer_k` sidecar to the canonical backing state and
   hydrate the fast contiguous view from it; or
2. explicitly export logical indexer rows into each host page and restore them
   to the new physical page plus the contiguous view.

Option 1 is structurally cleaner and matches the validated concurrent cache
ownership model. The memory and speed effect of removing or duplicating the
single-sequence indexer workspace must be measured; it cannot be assumed free.

Review note (2026-07-14): option 1's hydration mechanism already exists. The
concurrent path passes `hydrate_from_paged` into `_glm_indexer_cache_update`
(`exllamav3/modules/mla.py`, the `paged_cache is not None` branch), which
rewrites the module-global score workspace from the paged `indexer_k` pages via
`_indexer_read_paged` and invalidates cached top-k and gather state. L2 restore
should trigger this same path on the resumed row's first forward instead of
introducing a parallel indexer-hydration mechanism. Today the generator enables
`glm_paged_indexer_cache` only when `max_batch_size > 1`
(`exllamav3/generator/generator.py:236`); at batch 1 the only indexer state is
the module-global workspace of the previous sequence, and indexer keys cannot
be recomputed from latent KV because they derive from layer hidden states that
are no longer available. A latent-only host page is therefore unusable for
sparse decode. Enabling the host tier must force the paged sidecar on at every
batch size.

### 6.4 Derived GLM state

After host restoration, the system must explicitly handle:

- b12x packed cache rows;
- any contiguous latent cache;
- module-global indexer views;
- cached top-k selections;
- gathered latent workspaces;
- CUDA-graph pointer/block-table state.

Recommended contract:

```text
cache.import_page(...)
model.on_cache_pages_restored(cache_id, physical_pages, logical_positions)
```

The hook may hydrate mirrors from canonical pages or invalidate them and route
the first resumed forward through a canonical paged fallback. It must complete
before suffix prefill/decode and must not introduce per-token work after resume.

The production graph path must stage the new block table and cache pointers
before graph replay, following the existing cross-request Q8 graph fixes.

### 6.5 Draft/MTP state

The target cache and an MTP/draft cache are separate state machines. A target
host hit must not be advertised as a complete MTP hit while the draft cache is
stale. The first production gate should run without MTP. Later support should
either:

- give the draft cache its own L2 keyed by the same prefix hashes; or
- rebuild draft-only state while reusing target state and account for that TTFT.

llama.cpp correctly snapshots target and draft together; this is a useful
correctness precedent even though its whole-session layout is not adopted.

---

## 7. Host-memory and transfer layout

### 7.1 Estimated payload size

These are planning estimates, not measured transfer sizes. They assume all 78
GLM layers of latent cache and use the previously measured full-indexer-sidecar
total of about 2.625 GB decimal at 256k tokens, or about 10.25 KB/token. They
exclude draft cache and derived mirrors.

Review verification (2026-07-14): the sidecar figure is consistent with the
implementation. GLM-5.2's `indexer_types` config marks 21 of 78 layers "full"
(the rest "shared" carry no `indexer_k`), and the paged sidecar is FP32 x 128
dims = 512 B/token per full layer, about 10.5 KB/token — matching the measured
2.625 GB at 256k. The FP16 latent figure (1152 B/layer/token = 512 latent + 64
RoPE dims at 2 bytes) also checks out against `exllamav3/cache/fp16.py`.

| Canonical layout | Latent bytes/token | With estimated DSA sidecars | Approx. 64k payload |
|---|---:|---:|---:|
| FP16 latent, 1152 B/layer | 89,856 | about 100 KB/token | about 6.1 GiB |
| all-layer Q8, 672 B/layer | 52,416 | about 62.7 KB/token | about 3.8 GiB |

One complete page is therefore roughly 15-24 MiB across the full model,
depending on cache representation. Exact `CacheLayer.page_schema()` accounting
must replace these estimates before capacity is configured.

At the estimated all-layer Q8 size:

- 32 GiB L2 holds about 548k unique tokens;
- 48 GiB holds about 823k unique tokens, roughly twelve unique 64k histories;
- shared prefixes increase effective session capacity through hash-page
  deduplication.

The host has 125 GiB physical RAM and no swap at the time of this proposal. A
32 GiB first target leaves safer headroom than immediately reserving 48-64 GiB.

### 7.2 Pinned versus pageable memory

The measured memlock limit is about 15.6 GiB, smaller than the useful L2 size.
The design should not assume the entire L2 can be pinned.

Recommended scalable layout:

- preallocated pageable host slabs for durable L2 capacity;
- bounded, reusable pinned staging buffers per active device/worker;
- GPU -> pinned staging -> pageable slab for eviction;
- pageable slab -> pinned staging -> GPU for restore;
- asynchronous CUDA copies with explicit completion events;
- background CPU memcpy where it provides a real benefit.

A smaller all-pinned prototype is acceptable for measuring an upper bound, but
the result must record the pinned size and memlock configuration. Raising
memlock is an operational alternative, not a design assumption.

### 7.3 Slab organization

Allocating dozens of CPU tensors per page will create excessive allocation and
Python bookkeeping overhead. Prefer fixed-capacity slabs with one host tensor
per cache tensor/schema and a reusable host-slot index:

```text
host_tensor[layer/tensor][host_slot, token_in_page, ...]
```

This is layer-first storage with page-addressable slots. An alternative is
SGLang's page-first-direct layout, which groups all tokens for one layer/page
for larger transfers. The expert should review which organization best fits:

- ExLlamaV3's existing layer-first GPU tensors;
- multi-device layer split;
- mixed TP/LS worker ownership;
- Python launch overhead across 78 layers;
- future disk/L3 support, which is not currently planned.

The first bandwidth probe should compare at least:

1. per-layer `copy_` into pinned host slabs;
2. grouped/page-first staging if the per-layer launch overhead is material.

Do not build a custom CUDA I/O kernel before the baseline is measured.

---

## 8. Multi-GPU and TP ownership

Layer-split cache tensors may be directly reachable in the main process, but
native TP cache layers live in worker contexts. Existing TP page copy and
defragmentation already fan commands to each worker using `cache_id` and local
cache lookup.

The proposed TP model is:

- a parent/coordinator owns the hash metadata and host-slot allocation;
- each TP worker owns the host payload shard for its local cache layers;
- export/import commands carry `cache_id`, physical GPU page, and host slot;
- a page becomes L2-ready only after every required worker/segment completes;
- a page becomes L1-ready only after every required import completes;
- mixed segmented TP contexts receive the command using the same fanout pattern
  as `tp_cache_page_copy()` and `tp_rotate_cache_pages()`;
- large payloads never travel through Python multiprocessing pipes or the
  existing small shared-tensor control arena.

Likely model APIs are conceptually:

```text
model.tp_cache_page_export(cache_id, gpu_page, host_slot)
model.tp_cache_page_import(cache_id, host_slot, gpu_page)
```

This is only a proposed ownership boundary. Expert review is needed on whether
host slabs should be worker-local, parent shared-memory mappings registered by
each worker, or another arrangement. The design must preserve process cleanup
and avoid pinning the same physical pages multiple times.

---

## 9. Integration points

Expected files or abstractions, subject to review:

```text
exllamav3/generator/pagetable.py
    L1/L2 lookup and victim lifecycle

exllamav3/cache/cache.py
    cache-wide page schema/export/import API

exllamav3/cache/fp16.py
exllamav3/cache/quant.py
    concrete canonical page payloads

exllamav3/model/model_tp.py
exllamav3/model/model_tp_fn.py
exllamav3/model/model_segmented.py
    TP/mixed-segment export/import fanout

exllamav3/modules/mla.py
    GLM hydration/invalidation of derived state

exllamav3/generator/generator.py
    configuration, transfer resources, and metrics

Gallama ExLlamaV3 backend/config
    expose a disabled-by-default host cache size
```

A possible new module is:

```text
exllamav3/cache/host_page_store.py
```

The proposal does not require that filename or class boundary.

### Minimal public configuration

Avoid a large policy surface in phase 1. A single disabled-by-default capacity
setting is sufficient:

```text
host_kv_cache_size_gb: 0
```

Pinned staging size and debug policy may remain internal or experimental until
measured. Do not overload llama.cpp's `--kv-offload`, which often means keeping
the active KV cache on CPU; this proposal is specifically a host prefix-cache
tier.

### Required observability

At minimum expose:

- L1 hit pages/tokens;
- L2 hit pages/tokens;
- cold/recomputed pages/tokens;
- L1 victim count;
- pages admitted to and evicted from L2;
- host bytes used and hard limit;
- D2H/H2D bytes, wall time, and effective bandwidth per device;
- restore wait added to TTFT;
- spill queue depth and skipped admissions;
- failed/cancelled transfers;
- effective reusable prefix after ancestor gaps;
- time spent hydrating GLM derived state.

These metrics are necessary to decide whether the feature helps real Pi traces,
not merely a synthetic repeated prompt.

---

## 10. Concurrency and correctness invariants

1. Admission classifies the complete full-page hash chain across L1 and L2
   before selecting a GPU victim.
2. Every L1 page in the continuous reusable prefix is pinned before any L2
   destination or cold page is selected.
3. L2 destinations and cold-suffix/output capacity are reserved atomically for
   the whole request. No transfer begins until that reservation succeeds.
4. Insufficient capacity causes rollback and admission backpressure, never a
   partial restore or repeated eviction of pages needed by the same request.
5. A referenced, reserved, restoring, or transfer-pinned GPU page is never
   selected as an eviction source.
6. A GPU page is never overwritten before any D2H read from it completes.
7. A restored page is not marked `kv_position == PAGE_SIZE` until all canonical
   tensors on all workers are ready.
8. Two requests for the same in-flight host hash either share one restored GPU
   page after completion or perform independent safe restores; neither sees
   partial data.
9. Host LRU eviction never frees a slot used by an in-flight transfer.
10. Host metadata and worker payload slots commit atomically from the
   coordinator's perspective.
11. A failed export leaves the L1 page valid and simply creates no L2 entry.
12. A failed import invalidates/drops the destination page and falls back to
   recomputation; it never continues with partial state.
13. Defragmentation cannot rotate a physical page while it is being exported or
   imported. It must drain transfers or exclude pinned pages.
14. `reset_page_table()`, model unload, cache detach, and process shutdown drain
    or cancel transfers before freeing GPU/host tensors.
15. The chained hash and stored token page must agree before reuse.
16. GLM latent and DSA indexer state have one readiness result; they cannot
    succeed independently.
17. Derived graph/indexer/gather state is invalidated or hydrated before the
    next forward.
18. Disabling the host tier preserves current GPU-only behavior and performance.

---

## 11. Failure handling and rollback

The host tier is opportunistic. Safe fallback is always recomputation.

- Admission reservation failure: roll back the whole uncommitted plan and wait
  or apply normal scheduler backpressure; do not start a smaller partial plan.
- Host allocation failure: lower/disable L2 capacity and continue GPU-only.
- Host entry larger than total L2: do not admit it; enforce a hard limit.
- Checksum/schema mismatch: drop the entry and recompute.
- Transfer exception: synchronize the affected stream, invalidate destination,
  drop the host entry if uncertain, and recompute.
- OOM reserving a GPU restore page: use normal job admission/backpressure; do
  not evict active pages.
- Quality failure: set `host_kv_cache_size_gb=0`; no model/cache-format rollback
  should be required.
- Persistent process restart: L2 is empty by design in phase 1.

No disk files, cross-model reuse, external cache service, or shared multi-server
state should be introduced in the first version.

---

## 12. Alternatives considered

### A. Whole-session host snapshots

This follows llama.cpp closely and is the smallest conceptual server feature.
It was not selected as the primary design because it:

- duplicates shared prefixes across agent branches;
- copies the whole sequence when only some pages face eviction;
- does not naturally integrate with current page hashes/reference counts;
- makes a 64k GLM snapshot several GiB;
- requires a separate sequence-state serialization abstraction.

It remains a useful diagnostic prototype if page integration proves much harder
than expected, but it should not be mistaken for the desired long-term layout.

### B. Page-granular host L2

Recommended. It preserves current deduplication, makes eviction incremental,
and matches the existing `CacheLayer` ownership model.

### C. Live host-backed sparse attention / HiSparse

Not recommended now. It keeps active KV in CPU memory and swaps selected rows
to GPU during each decode token. That is a different execution model targeted
at very high concurrency, introduces decode-path latency and substantial kernel
work, and generally expects much more host memory. It should be reconsidered
only if active-context capacity, rather than idle-session retention, becomes
the measured bottleneck.

### D. Disk or remote L3

Deferred to the explicit Phase 7 follow-up. RAM capacity, hit rate, restore
latency, and operational value must be proven first. A large exact NVMe hit can
beat cold prefill, but disk adds persistence/versioning/privacy requirements,
SSD-write cost, and a second admission decision. It is unlikely to beat
recomputation for small or cold prefixes without a measured cost model.

### E. Larger GPU cache only

The project already has 512k-768k capacity-oriented Q8 profiles, but they trade
away production speed and still cannot retain an unbounded number of idle agent
sessions. RAM L2 complements rather than replaces an appropriately sized GPU
L1.

### F. LMCache as the first RAM tier

Not recommended for Phases 0-6. LMCache already supplies mature host-object
locking, eviction, observability, and optional external tiers, but an
ExLlamaV3 integration would still have to implement the difficult parts of
this proposal: canonical page export/import, derived-state hydration,
whole-request GPU admission, and eight-device layer-split coordination. It
would additionally require changes to LMCache's engine formats, heterogeneous
rank-layout assumptions, and pinned-memory allocator.

Running eight independent single-rank LMCache identities (one per GPU) could
work around the homogeneous-rank restriction, but the ExLlama coordinator
would then have to take the minimum prefix hit across all eight, hold every
rank's host locks, allocate every GPU destination, and commit only after all
eight restores complete. That is more machinery than the native worker-local
slabs in section 8 and still needs the same atomic admission algorithm.

LMCache remains the leading candidate for a future cross-process/disk/remote
tier after the native L2 proves value. Prefer an upstream adapter over a local
fork when the compatibility gates in section 19.4 are met.

---

## 13. Staged implementation and validation plan

Every GPU/model experiment must run in a logged tmux session and be recorded in
`GLM/experiment_result.md` with both prefill and decode throughput plus quality.
Reference benchmarks must use exact placement YAML.

### Phase 0: workload evidence and byte accounting

No transfer implementation yet.

1. Add or use temporary metrics to measure real Pi/Gallama:
   - GPU cache hit length;
   - page eviction count;
   - reuse distance between turns;
   - number of distinct/shared page hashes;
   - exact cold-prefill time avoided by hypothetical L2 hits.
2. Produce exact `page_schema()` byte counts for FP16 and production Q8 caches,
   including the DSA sidecar and excluding derived duplicates.
3. Confirm which current production profiles use page-owned versus
   module-global indexer state.

**Funding gate:** continue only if real traces show reusable pages being evicted
or if the desired number of paused sessions materially exceeds GPU L1 capacity.

### Phase 1: cache-layer page round-trip API

1. Implement schema/export/import for FP16 and Q8 cache layers.
2. Use a small pinned host buffer; no LRU or scheduler integration.
3. Round-trip one and multiple non-contiguous pages.
4. Verify byte-exact equality for all canonical tensors.
5. Include paged `indexer_k` and deliberately fail a test when it is omitted.
6. Test cache reset/unload cleanup.

Keep this API native and explicit; do not route the Phase 1 buffers through
LMCache. The schema/export/import and hydration contract is required under
either backend, while a service dependency would obscure the narrow
correctness gate.

**Gate:** all payload tensors are byte-exact after GPU -> host -> different GPU
physical page, and the original page can be overwritten without affecting the
host copy.

### Phase 2: single-device forced L2 hit

1. Add a small `HostPageStore` and synchronous admission/restore.
2. Use a minimodel and a GPU cache too small to retain two prompt chains.
3. Run prompt A, prompt B to force A eviction, then A plus a suffix.
4. Prove the third request reports L2 hits rather than L1 hits or recompute.
5. Compare logits/top-k and coherent generation with a GPU-resident control.
6. Force host-capacity eviction and verify safe cold recomputation.
7. Test two requests sharing the same restored prefix with independent tails.
8. Construct an interleaved-residency case where an early required page is
   L2-only and later pages in the same continuous prefix are unreferenced L1
   hits. Prove preflight pins the later L1 pages before selecting destinations,
   so only the actual L2 pages transfer and no same-request page is chased.
9. Make whole-request reservation fail by one page. Prove zero H2D transfers
   start, all tentative references/reservations roll back, and the request
   waits instead of partially restoring.

**Gate:** no stale-page, refcount, COW, partial-state, or same-request eviction
failure; reservation is all-or-nothing; L2 disable restores identical current
behavior.

### Phase 3: GLM canonical and derived-state gate

1. Enable page-owned DSA indexer state for the tested mode.
2. Restore latent plus indexer pages at non-identity physical page indices.
3. Hydrate/invalidate b12x, contiguous, selection, and graph state.
4. Test above `GLM_DSA_GATHER_MIN_CTX` so sparse selection is actually consumed.
5. Keep partial prompt cache off and MTP off.
6. Use substantive natural-text/code generation, not `Say Ok`.

**Gate:** host hit and GPU L1 control have byte-identical canonical pages;
generated output is finite, coherent, non-degenerate, and satisfies the
project's bounded GLM drift policy.

### Phase 4: background spill and bounded staging

1. Move admission to background spill after `ref_count` reaches zero.
2. Add pageable slabs plus bounded pinned staging.
3. Handle eviction during in-flight spill.
4. Add transfer cancellation, unload, and defrag interlocks.
5. Exercise concurrent admissions whose L1/L2 plans overlap and verify that
   coordinator reservations cannot steal each other's pinned destinations.
6. Measure per-device and aggregate transfer bandwidth.

**Gate:** GPU-only hot-cache paths regress by less than 1%; active decode is not
blocked by background spill under normal load; the hard host limit is never
exceeded.

### Phase 5: exact production multi-GPU gate

Use the current production model, exact production placement, sparse stack, and
one fast-iterate context first. Then run a 64k agent-like sequence only if the
first gate passes.

Required three-arm comparison in the same code state:

1. cold recompute;
2. GPU L1 hit;
3. forced RAM L2 hit after GPU eviction.

Record:

- prompt/cache/chunk lengths and exact cached pages;
- preflight classification totals for L1, L2, and cold pages, plus requested and
  successfully reserved suffix/output pages;
- cold TTFT and prefill tok/s;
- L1 TTFT;
- L2 restore time, TTFT, and effective H2D bandwidth;
- decode tok/s after each arm with normal warmup exclusion;
- D2H spill time and whether it overlapped useful work;
- host bytes used;
- coherent generated text and quality statistics;
- GPU names, placement, reserve, cache format, sparse knobs, and graph state.

**Initial value gate:** a 64k L2 hit should be at least 2x faster than cold
prefill, with a preferred target of 5x or better, and should preserve decode
throughput within 5% after hydration. If it cannot beat cold prefill by 2x, the
Python/transfer layout needs redesign before any serving promotion.

### Phase 6: agentic serving gate

1. Run two or more long conversations with a shared system/repository prefix.
2. Pause one conversation while enough other work forces its pages from L1.
3. Resume it with a real tool-result/user suffix.
4. Branch one conversation and verify shared host pages are stored once.
5. Repeat across at least three turns, including completed decode pages.
6. Restart the server and confirm RAM cache is empty and recomputation is safe.

**Promotion gate:** lower median resumed-turn TTFT on the measured agent trace,
no coherence failure, no active-decode regression, stable memory below the hard
limit, and a one-setting rollback to GPU-only behavior.

### Phase 7 follow-up: optional NVMe L3

This phase is not part of the initial RAM-L2 promotion. Fund it only after
Phase 6 proves useful RAM hits **and** traces show pages evicted from L2 being
reused later. If the configured RAM tier already retains the useful working
set, disk L3 has no customer.

The target hierarchy is GPU L1 -> RAM L2 -> NVMe L3 -> cold prefill. L3 stores
the same immutable, complete canonical pages and never serves active attention
directly. A disk hit must restore to GPU before prefill/decode continues.

1. Re-evaluate a tagged LMCache release versus a native file/slab backend using
   the compatibility gates in section 19.4. Do not base production on a
   permanent LMCache `dev` fork.
2. Benchmark the actual candidate device and filesystem with the intended
   large-read, staging, and eight-GPU transfer pattern. The current candidate
   is a Lexar NM790 4-TB NVMe mounted from `/dev/nvme3n1p2` as exFAT at
   `/mnt/nvme2n1`; do not infer end-to-end performance from its advertised
   sequential bandwidth. Compare a preallocated slab on the current mount with
   a suitable Linux filesystem before choosing the production layout.
3. Add an admission cost model rather than a fixed hit-length rule:

   ```text
   T_l3 = lookup + disk_read + staging + H2D + hydration
   choose L3 only when T_l3 has a measured margin below T_cold_prefill
   ```

   Seed the first measurements at 4k/8k and 64k; do not assume short-prefix
   disk hits are wins.
4. Extend whole-request preflight across all three tiers. Lock the complete
   continuous L3 prefix, pin later L1/L2 hits, reserve every GPU destination
   plus suffix/output capacity, and start zero I/O if reservation fails.
5. Use preallocated large slabs or an append/index design with batched
   chunk-major reads. Do not create one file per 256-token page. Pipeline disk
   read -> bounded pinned staging -> per-device H2D, and promote successful L3
   hits into RAM L2 when capacity permits.
6. Spill to L3 asynchronously from L2 eviction, not synchronously from every
   completed GPU page. Add an idle/reuse admission threshold, write-rate and
   bytes-written counters, and daily/total SSD-write budgets. Pause or throttle
   disk traffic during production prefill, decode, and MTP verification when it
   contends with model or boundary I/O.
7. Namespace records by model/weight identity, native page hash, page size,
   complete cache schema/format, and cache salt. Treat short reads, checksum
   failures, stale schemas, interrupted writes, and missing device shards as
   ordinary misses followed by safe recomputation. Publication is atomic only
   after every page component is durable.
8. Run the same cold/L1/L2 comparison from Phase 5 with a fourth forced-L3 arm,
   recording disk lookup/read time, staging and H2D time, hydration, effective
   end-to-end GB/s, TTFT, both prefill and decode throughput, quality, L2
   promotion, and SSD bytes written.

**Funding gate:** real traces must show useful prefixes reused after RAM-L2
eviction. **Performance gate:** at 64k, an exact L3 hit must be at least 3x
faster than cold prefill, preserve post-hydration decode throughput within 5%,
and leave the GPU/RAM hot paths below their existing regression limits. The
feature must fall back to L2 or cold prefill on any prediction, I/O, integrity,
or capacity failure.

---

## 14. Questions for expert review

Answered in section 18.5 (2026-07-14 review).

1. Is page-granular L2 at the current `PageTable` boundary the correct long-term
   abstraction, or is there a reason to serialize sequence state instead?
2. Should host admission occur on last-reference release, at victim selection,
   or through a separate hotness/admission policy?
3. Should the host layout be layer-first slabs, page-first-direct, or a hybrid
   grouped by device and cache schema?
4. Is an explicit `CacheLayer.export_page/import_page` interface preferable to
   schema-driven generic copies over `get_tensors()`?
5. What is the cleanest way to make page-owned DSA indexer state canonical for
   batch-1 without duplicating the current fast workspace or regressing decode?
6. Should restored b12x/contiguous state be eagerly hydrated, lazily hydrated
   once per resumed job, or bypassed through the canonical paged path?
7. For native TP workers, should host slabs live privately in each worker or in
   shared mappings registered by all relevant processes?
8. How should the coordinator atomically commit readiness across mixed TP and
   LS segments without serializing all transfers?
9. Is strict LRU sufficient, or should host eviction preserve continuous hash
   chains and prioritize highly shared ancestor pages?
10. Should concurrent requests for the same L2 hash share an in-flight GPU page
    restore, or is independent restore simpler and safe enough initially?
11. Which cache/runtime attributes beyond the chained token hash must enter the
    compatibility namespace for text-only, LoRA, CFG, and multimodal jobs?
12. Should background D2H be bandwidth-limited or paused during prefill/decode
    on PCIe-root-complexes where it may contend with boundary traffic?
13. Are pageable slabs plus bounded pinned staging preferable on this host, or
    should the service raise memlock and pin the full L2?
14. What minimum transfer-bandwidth and TTFT gain should fund production work?
15. Is target-only L2 with MTP disabled an acceptable first promotion boundary,
    or must target and draft tiers land together?

---

## 15. Explicit non-goals

- CPU attention over non-resident active KV.
- Increasing one active sequence beyond GPU cache capacity.
- Partial-page host caching.
- Disk persistence or remote/distributed cache.
- Cross-model or cross-process cache sharing.
- Automatic compression or format conversion in host RAM.
- Changing GLM sparse top-k semantics.
- Dense-only optimization as the validation target.
- MTP/draft host state in the first production gate.
- Refactoring unrelated cache, generator, or scheduler code.

---

## 16. Proposed success definition

The proposal is successful only when the following statement is supported by
tests and logged production measurements:

> An immutable GLM full prompt page evicted from ExLlamaV3's shared GPU page
> pool can be stored once in bounded host RAM, including byte-exact latent-cache
> representation and DSA indexer sidecar, restored to a different physical GPU
> page across the production multi-GPU topology, and reused as a continuous
> cached prefix with coherent sparse generation. On real paused-agent turns,
> RAM hits materially reduce TTFT versus cold prefill without slowing normal GPU
> hits or active decode.

Anything less is a transfer prototype or diagnostic, not a production host KV
cache.

---

## 17. Local evidence and source map

Current implementation and GLM ownership:

- `exllamav3/generator/pagetable.py`
- `exllamav3/cache/cache.py`
- `exllamav3/cache/fp16.py`
- `exllamav3/cache/quant.py`
- `exllamav3/model/model_tp.py`
- `exllamav3/model/model_tp_fn.py`
- `exllamav3/model/model_segmented.py`
- `GLM/HANDOVER_DSA_PROMPT_CACHE_STATE_FIX_2026-07-11.md`
- `GLM/experiment_result.md`, 2026-07-11 concurrent prompt-cache entries and
  2026-07-12 onward Q8 cache entries

Local external references:

- `/mnt/nvme2n1/gallama2/minimaxm3/vllm/docs/features/kv_offloading_usage.md`
- `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/v1/kv_offload/`
- `/mnt/nvme2n1/gallama2/minimaxm3/sglang/docs/advanced_features/hicache_design.md`
- `/mnt/nvme2n1/gallama2/minimaxm3/sglang/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`
- `/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/tools/server/server-context.cpp`
- `/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/tools/server/server-task.cpp`
- `/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/src/llama-kv-cache-dsa.cpp`
- `/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp/tools/server/tests/unit/test_kv_keep_only_active.py`

---

## 18. Review findings and recommendation (2026-07-14)

### 18.1 Verdict

**GO for Phase 0 (trace instrumentation) and Phase 1 (page round-trip API)
immediately. Conditional GO for Phases 2-6, gated on Phase 0 showing real
eviction of reusable pages.** The architecture is correct as proposed:
page-granular L2 at the `PageTable` boundary, chained hashes as keys, explicit
per-layer export/import, background spill, pageable slabs with bounded pinned
staging. Three conditions are binding (18.3). The single largest risk to the
whole effort is not technical but economic: if production traces on the
promoted large-cache profiles show idle sessions surviving in GPU L1, the
feature has no customer. Phase 0 is a hard gate, not a formality.

### 18.2 Structural claims verified against the tree

Every load-bearing claim in sections 3, 6, 7, and 8 was checked against the
current branch (`glm5.2-mtp-allocator-fix`):

- **Page table.** `PAGE_SIZE=256`, chained 128-bit BLAKE2b
  (`_tensor_blake2b_checksum`, `exllamav3/generator/pagetable.py:21`),
  `referenced_pages`/`unreferenced_pages` dicts, and age-ordered victim
  selection all exist as described. `Sequence.prepare()` computes the complete
  chained full-page hash list and output-page requirement before
  `allocate_pages`, so section 5.2's whole-request preflight has the required
  inputs. The existing allocator mutates one page at a time; therefore L2
  lookup cannot be added only at the `unreferenced_pages.get(h)` miss inside
  `allocate_pages` (`pagetable.py:375-395`). It needs the plan/reservation step
  before victim mutation. The D2H interlock still belongs at `add_ref_clear` —
  the precise moment a victim's hash identity is destroyed.
- **Cache ownership.** `indexer_k` is a page-owned FP32 `[pages, 256, 128]`
  sidecar in both `fp16.py` and `quant.py`; `copy_page()` moves it with latent
  KV; `get_tensors()` on the Q8 layer enumerates
  `qk, k_fp16, k_raw, qv, sk, sv, indexer_k` (`quant.py:416`), matching the
  section 6.2 payload inventory.
- **TP fanout precedent.** `tp_cache_page_copy` (`model_tp.py:341`) and
  `tp_rotate_cache_pages` (`model_tp.py:720`) exist and use the
  `cache_id`-based worker fanout the proposal wants to mirror.
- **Byte estimates.** Verified in section 7.1's review note: 21 full-indexer
  layers x 512 B/token matches the measured 2.625 GB at 256k; FP16 latent is
  1152 B/layer/token as stated.
- **Host facts.** Re-measured 2026-07-14: 125 GiB RAM, no swap, memlock limit
  about 15.6 GiB. The pageable-slab + bounded-pinned-staging layout stands.

### 18.3 Binding conditions

**Condition 1 — paged indexer sidecar becomes a precondition of L2.**
`glm_paged_indexer_cache` is enabled only when `max_batch_size > 1`
(`generator.py:236`). At batch 1 the sole indexer state is the module-global
`_glm_idx_kcache` belonging to the previous sequence, and indexer keys cannot
be reconstructed from latent KV (they are projections of hidden states that no
longer exist). A host tier that restores latent-only pages therefore produces
silently wrong sparse selection at batch 1. When `host_kv_cache_size_gb > 0`,
force the paged sidecar on at every batch size and hydrate the module-global
workspace through the existing `hydrate_from_paged` path (section 6.3 review
note). GPU cost is the measured, capacity-fixed ~10.25 KB/token; it must still
be re-benchmarked at batch 1 per section 6.3, but the mechanism requires no new
code path.

**Condition 2 — restore transfers are batched per (layer, tensor), not per
page.** A 64k restore is 256 pages; per-page-per-tensor copies would issue on
the order of 256 x 78 x several = tens of thousands of Python-dispatched
copies, and prior GLM work has repeatedly shown host dispatch, not bandwidth,
to be the binding constraint on this box (island NO-GO, boundary-copy stall).
The export/import API should accept a *list* of (gpu_page, host_slot) pairs and
move all restored pages for one (layer, tensor) in a bounded number of calls
(staged gather/scatter through pinned buffers). With that layout the Phase 5
bar is generous: cold 64k prefill costs roughly 50 s at the measured 1.25k
tok/s, while a 3.8 GiB Q8 payload restores in ~2 s even at a conservative
2 GB/s effective H2D — 25x headroom. Treat anything under 10x as a transfer
layout bug, not as PCIe saturation.

**Condition 3 — whole-request preflight and atomic GPU-page reservation.** A
naive per-page extension can restore an early L2-only page into an unreferenced
GPU page whose hash is needed as a later L1 hit in the same prompt. Each newly
allocated page becomes referenced, so this eventually terminates, but it can
chase the reusable prefix through avoidable H2D transfers and create unclear
failure behavior when active requests leave insufficient capacity. Before any
victim mutation, scan the full hash chain across both tiers, stop at the first
total miss, pin every L1 page in that continuous prefix, and atomically reserve
all L2 destinations plus cold-suffix/output capacity. A failed reservation
must roll back and apply admission backpressure with zero transfers started.
The Phase 2 interleaved-residency and one-page-short tests are mandatory gates.

### 18.4 Secondary recommendations

- **Spill hygiene on this PCIe topology.** Background D2H must pause or
  throttle during active prefill and MTP verify windows. The 2026-07-13 30tps
  work proved boundary copies parking the host measurably cost decode
  throughput; unconditioned spill traffic will re-create that regression and
  fail the Phase 4 <1% gate.
- **Wasted-spill control.** Spill-on-last-reference will copy pages for
  sessions that resume seconds later. Keep it (it is harmless bandwidth when
  gated per the previous point), but record a wasted-spill counter (spilled
  pages re-referenced from L1 before any L2 hit) so Phase 5 can decide whether
  an idle-delay or free-page low-watermark trigger is worth adding.
- **MTP and promotion.** Production runs MTP (+9.5% on code). A Phase 6
  promotion measured with MTP off would misstate production value. Keep MTP
  out of Phases 2-5 as proposed, but before Phase 6, implement and cost the
  simple draft story: rebuild draft state on resume, reuse target state, and
  charge the rebuild to TTFT. Joint target+draft snapshots (llama.cpp-style)
  are not needed.
- **Phase 0 must test the promoted profile.** The 3.1bpw HQ8 688k profile was
  promoted specifically to hold more context. Instrument eviction on the
  configuration production will actually run; a 256k-cache trace can show
  eviction pressure that the 688k profile has already eliminated.

### 18.5 Answers to the section 14 questions

1. **Page-granular at `PageTable` — yes.** Whole-session serialization
   (alternative A) duplicates shared prefixes and fights the existing hash and
   refcount machinery; keep it only as a diagnostic fallback.
2. **Admission on last-reference release** (policy 3), with the wasted-spill
   counter and prefill/verify throttle from 18.4 rather than a hotness policy
   in v1.
3. **Layer-first slabs**, one host tensor per (layer, cache tensor) with a
   host-slot index. It matches the GPU layout, keeps TP worker ownership
   trivial, and — with Condition 2's batched transfers — the page-first-direct
   advantage disappears. Revisit only if an L3 tier is ever funded.
4. **Explicit `page_schema()/export_page()/import_page()` — yes**, with the
   proposed failing test when a layer adds a tensor without updating its
   schema. Generic `get_tensors()` iteration cannot express per-tensor page
   indexing differences and silently misses `None`-until-ensured sidecars.
5. **Make the paged sidecar canonical by forcing `glm_paged_indexer_cache` on
   whenever L2 is enabled** and keeping the module-global workspace as a
   hydrated view (Condition 1). Do not remove the contiguous workspace; the
   score/top-k kernels depend on its stable address.
6. **Lazy hydration, once per resumed job**, through the existing
   `hydrate_from_paged` path for indexer state plus a model-level
   `on_cache_pages_restored` hook that invalidates b12x/contiguous/graph
   mirrors. Eager hydration wastes work when the resumed job immediately
   prefills a long suffix; a canonical-paged fallback forward is unnecessary.
7. **Worker-local host slabs.** The coordinator owns only hash metadata and
   host-slot allocation. Shared mappings add pinning and cleanup hazards for
   no phase-1 benefit.
8. **Two-phase readiness**: each worker records a CUDA completion event per
   (page, transfer) and reports; the coordinator marks the record READY only
   when all required workers have reported. No global transfer serialization.
9. **Strict LRU is sufficient for v1** provided orphaned-hit and effective
   reusable-prefix metrics land with it (as section 5.4 already requires).
   Chain-aware eviction is a measured follow-up, not a launch requirement.
10. **Independent restores initially.** Production concurrency is 2; the
    duplicate-restore window is negligible. Add in-flight coalescing only if
    metrics show duplicate restores. Independence applies after each request's
    Condition 3 whole-request reservation succeeds; it does not permit
    page-at-a-time admission.
11. **Namespace for phase 1**: cache instance identity, model/weight identity,
    cache-layer schema (tensor names, dtypes, dims), and `PAGE_SIZE`. All
    other attributes (RoPE config, adapters, multimodal state) cannot change
    within one process lifetime and belong to the persistence design, not
    phase 1.
12. **Yes — pause/throttle D2H during prefill and MTP verify** (18.4). This
    host's PCIe contention is proven, not hypothetical.
13. **Pageable slabs + bounded pinned staging.** Raising memlock is an
    operational escape hatch to measure against, never a design assumption.
14. **Keep the Phase 5 bar at 2x minimum / 5x preferred, but per 18.3 expect
    >10x**; failing to clear 10x indicates a dispatch-layout defect that must
    be fixed before promotion regardless of the formal gate.
15. **Target-only L2 with MTP off is acceptable through Phase 5 but not as the
    production promotion boundary** (18.4); Phase 6 requires the
    draft-rebuild-on-resume path measured in TTFT.

---

## 19. LMCache build-versus-adopt decision (2026-07-14)

### 19.1 Verdict

**Build the first RAM L2 as a thin native ExLlamaV3 feature. Do not vendor,
fork, install, or run LMCache on the Phase 0-6 production path.** This is not a
rejection of LMCache's architecture. Its current GLM-5.2 and MiniMax-M3 support
validates the page/group/sidecar model, and its standalone service is attractive
for later persistence and sharing. The decision is based on which work it can
actually remove from this rollout.

LMCache cannot own ExLlamaV3's GPU page lifecycle. The native implementation is
still required to:

1. compute the whole continuous prefix across GPU L1 and host L2;
2. pin all later GPU hits and atomically reserve L2 destinations plus
   suffix/output capacity;
3. export/import every FP16/Q8 canonical tensor, including `indexer_k`;
4. coordinate the irregular eight-GPU layer split;
5. invalidate or hydrate contiguous, b12x, indexer, selection, and graph state;
6. withhold PageTable visibility until every worker transfer completes.

Once those items exist, the remaining first-version host store is deliberately
small: a hard-sized pageable slab, hash-to-slot metadata, strict LRU, state and
reference accounting, and bounded pinned staging. Pulling in LMCache would
replace that small portion while requiring adapters around every item above.

### 19.2 What to reuse from LMCache

Reuse the following semantics and test ideas, without coupling the first
implementation to its process protocol:

- chunk-major completeness: one hit is valid only when every object group and
  worker payload exists;
- lookup-time host read locks held until retrieve or explicit cancellation;
- fail-closed, all-or-nothing publication after every D2H component succeeds;
- exact continuous-prefix result (stop at the first incomplete chunk);
- hard byte accounting, LRU/watermark eviction, TTL cleanup, health metrics,
  and recompute-on-failure behavior;
- separate object identities for cache components with different physical
  layouts, while committing them as one logical page.

Do not replace the current ExLlamaV3 chained BLAKE2b page identity with
LMCache's independently computed token hashes. If an external backend is added
later, either give it the native page key directly or formally namespace its
key by model weights, page schema, page size, cache format, and cache salt.

### 19.3 Why LMCache does not solve the page-chasing risk

LMCache's scheduler connector first asks for the full chunk-aligned token
prefix, receives one continuous hit length, and only then submits store or
retrieve block IDs. Its host tier therefore does not chase the last host
object. That is the right pattern.

The previously identified chase occurs one level higher: ExLlamaV3 may evict a
later *GPU L1 hit* while allocating an earlier host-hit destination. No
external store can prevent that because it does not own ExLlamaV3's
`referenced_pages`, `unreferenced_pages`, suffix requirement, or output-page
reserve. Condition 3 remains mandatory regardless of whether bytes live in a
native slab or LMCache.

### 19.4 Conditions for reconsidering LMCache

Re-evaluate LMCache only after the native Phase 5/6 gates prove host caching is
valuable, or earlier if upstream gains all of these capabilities:

1. a supported `EngineType.EXLLAMAV3`/raw paged-object adapter, with no vLLM
   import in the transfer path;
2. heterogeneous per-rank layouts or a documented one-process/multi-device
   registration model suitable for layer split;
3. direct representation of latent, indexer, and Q8 multi-tensor page schemas;
4. a pageable durable RAM arena with a configurable bounded pinned staging
   pool, proven above this host's memlock limit;
5. a byte-exact eight-GPU non-identity page round trip plus a 64k effective-
   bandwidth result that clears the same correctness and TTFT gates as Phase 5;
6. an upstreamable integration small enough to track a tagged LMCache release,
   not a permanent fork of `dev`.

If those conditions are met, use LMCache as a separate process/container so
its dependencies and failure domain remain outside ExLlamaV3. The native
PageTable admission and hydration layer still stays authoritative; LMCache
would replace only `HostPageStore` and could then add restart survival, disk,
or remote sharing.

---

## 20. Phase 0-2 implementation result (2026-07-14)

### 20.1 Phase 0 funding gate: PASS

The opt-in `EXL3_PAGED_CACHE_TRACE=1` observer now classifies full-page prompt
hashes before allocation mutates L1, records real stable-page evictions and
reuse distance, respects ancestor gaps when calculating the reusable L1+L2
prefix, and emits per-request exact or explicitly proportional avoided-prefill
estimates. It does not retain KV payloads or alter allocation when disabled.

`GLM/probe_host_l2_phase0.py` produced exact schema accounting for the
production model:

| canonical cache | bytes/page | bytes/token | 64k payload | tokens/32 GiB |
|---|---:|---:|---:|---:|
| FP16 latent + DSA sidecar | 25,755,648 | 100,608 | 6.140625 GiB | 341,504 |
| Q8 MLA + DSA sidecar | 16,171,008 | 63,168 | 3.855469 GiB | 543,744 |

The Q8 page contains `qk`, `k_raw`, `sk`, and the 21 full-indexer layers'
`indexer_k`; the sidecars contribute 2,752,512 bytes/page. The current
`glm-5.2` Gallama profile has 256,256 Q8 slots, prompt caching enabled, batch
size one, and no page-owned indexer sidecar. Enabling L2 must therefore still
satisfy Condition 1 and adds 2.566 GiB of GPU sidecar storage at that capacity.
The separate 704,512-slot profile also lacks the sidecar and currently has
prompt caching disabled, so it is not a usable L2 trace target as configured.

Historical Pi metadata for exact `glm-5.2` usage contained 6,031 positive-usage
requests across 97 sessions. Seventy sessions exceeded 64k and 22 exceeded
128k. The conservative peak one-hour paused working set was 453,853 tokens
even after treating the first 32k of every active session as perfectly shared;
994 request points exceeded the 256,256-token production capacity under that
assumption. There were 101 resumes after at least five minutes, including a
217,293-token resumed prompt. This satisfies the proposal's alternative
funding criterion: desired paused-session demand materially exceeds L1.
Thirty-one malformed session files were skipped and are reported by the probe.

A forced one-page-table minimodel run independently validated observer wiring:
prompt B evicted all 16 full pages of prompt A, the next A request reported 16
shadow-L2 pages/4,096 tokens with zero L1-cached tokens, and the following A
control reused all 4,096 tokens from L1. The empirical replay-versus-L1 TTFT
difference was 0.272451 seconds. This is an instrumentation check, not a
production transfer or value benchmark.

### 20.2 Phase 1 page round-trip gate: PASS

`CacheLayer_fp16` and `CacheLayer_quant` now expose a complete inspectable page
schema plus batched `export_pages()`/`import_pages()` operations. One call
accepts multiple non-contiguous physical pages and performs one gather/copy or
copy/scatter sequence per layer tensor, satisfying Condition 2 without a
per-page Python loop. The returned `CachePagePayload` owns its host tensors,
supports pinned storage, validates schema/dtype/shape/page count on import, and
remains valid after the source page is overwritten or the cache layer is
freed. No host store or eviction policy was added.

CPU and RTX PRO 6000 CUDA tests passed for one-page FP16 and multi-page FP16/Q8
round trips into different physical slots. Every canonical tensor, including
`indexer_k`, was byte-exact; CUDA payloads were pinned; a dedicated transfer
stream was exercised; and a deliberate omitted-canonical-tensor test failed as
required. The final focused regression result was 28 passed, 2 skipped (the
skips require a pre-SM120 GPU hidden by the one-GPU test mask).

### 20.3 Phase 2 synchronous single-device forced-hit gate: PASS

The opt-in `HostPageStore` is bound to one cache instance and one device. It
stores complete immutable pages under the existing chained hash, owns copied
token and canonical cache payloads, enforces a hard page/byte limit with LRU,
locks all sources for a planned restore, and batches restored pages once per
layer tensor. `PageTable` uses a separate opt-in allocator branch: it scans the
continuous L1+L2 prefix before mutation, pins every L1 page before selecting
victims, reserves every L2/cold/output destination at once, synchronously
spills eligible victims, restores locked L2 pages, and publishes full-page
metadata only after import succeeds. Import failure invalidates every planned
L2 destination and falls back to cold recomputation. The GPU-only allocator is
unchanged.

Six focused unit tests cover owning payloads and host LRU, early-L2/later-L1
interleaving, one-page-short zero-transfer rollback, cold recomputation after
host eviction, two active requests sharing one restored prefix with independent
tails, and injected import failure. The decisive reservation test left all GPU
metadata and host keys unchanged and started zero H2D batches. The final cache
regression suite passed 32 tests with one expected pre-SM120 skip.

The logged four-layer minimodel gate used an RTX PRO 6000, 4,352 FP16 cache
slots, a 4,097-token prompt, chunk 512, 4 warm and 16 measured decode tokens,
and a 16-page/18-MiB pinned host store. It was deliberately dense with MTP off;
GLM sparse/indexer and derived-state correctness belongs to Phase 3.

| request | cached source | effective prefill tok/s | user-visible TTFT | decode tok/s | quality |
|---|---|---:|---:|---:|---|
| A cold | 0 | 8,653.5 | 473.452 ms | 399.95 | unique=19/19, max_run=1 |
| B evicts A | 0; synchronously spills 16 A pages | 10,917.8 | 375.260 ms | 406.35 | unique=19/19, max_run=1 |
| A RAM L2 | 4,096 tokens / 16 pages | 242,510.7 | 16.894 ms | 407.46 | identical to L1; top-16 IDs exact, probability max-abs 0 |
| A GPU L1 | 4,096 tokens / 16 pages | 27,276,291.3 | 0.150 ms | 406.23 | unique=19/19, max_run=1 |

The L2 admission spent 16.280 ms restoring exactly 18 MiB, about 1.08 GiB/s
effective including Python/CPU assembly, with one logical H2D batch and no
export/import failure. User-visible L2 TTFT was 28.0x faster than cold prefill;
post-restore decode was 0.30% above the matched L1 control. Synchronous D2H
spill cost 112.160 ms on B and is not a production policy; Phase 4 must move it
off the admission path and gate it around active inference.

### 20.4 Phase 3 GLM canonical and derived-state gate: PASS

`Generator.enable_host_page_store()` is the only Phase 3 entry point. It is
programmatic, batch-one, single-device, GLM-only, and rejects draft models. It
forces `indexer_k` allocation on every full-indexer cache layer before the host
page schema is frozen; any latent-only prompt-cache metadata created before the
sidecar existed is discarded. Normal generators remain unchanged. A completed
restore calls `Model.on_cache_pages_restored()` with the cache identity, shifted
physical pages, and logical positions. The hook invalidates contiguous latent,
b12x, cached selection/gather, indexer, and graph-derived state. The first
resumed forward is forced eager; the existing paged-indexer hydration rebuilds
the stable score workspace, while contiguous/b12x mirrors are rebuilt lazily
from canonical paged latent state if those optional paths are active.

Focused tests cover sidecar forcing, one-forward notification lifetime, outer
and per-layer graph invalidation, non-identity contiguous hydration, and the
existing paged-indexer shared-prefix/tail isolation. The final combined cache,
host, GLM-derived-state, generator, and rewind suite passed **84 tests with one
expected pre-SM120 skip**. Python compilation and `git diff --check` also
passed.

The decisive logged gate used the indexer-bearing four-layer EXL3 minimodel on
one RTX PRO 6000, FP16 latent cache, 33,280 slots, batch one, 32,769 prompt
tokens, chunk 512, four warm tokens, and 12 measured decode tokens. Sparse
prefill and decode gather were enabled with `GLM_DSA_GATHER_MIN_CTX=32768`;
partial prompt reuse, MTP, b12x, contiguous latent, and decode graphs were off.
The natural/code prompt described a Python task scheduler rather than using a
trivial smoke prompt.

| request | cached source | effective prefill tok/s | user-visible TTFT | decode tok/s | quality |
|---|---|---:|---:|---:|---|
| A cold sparse | 0 | 8,129.4 | 4.030947 s | 230.51 | unique=16/16, max_run=1 |
| B evicts A sparse | 0; synchronously spills 128 A pages | 8,573.9 | 3.821959 s | 225.45 | unique=16/16, max_run=1 |
| A RAM L2 sparse | 32,768 tokens / 128 pages | 1,926,890.2 | 17.006 ms | 271.90 | exact L1 token/top-16 stream; probability max-abs 0 |
| A GPU L1 sparse | 32,768 tokens / 128 pages | 79,908,806.8 | 0.410 ms | 281.33 | unique=16/16, max_run=1 |

All 128 restored pages changed physical index. The host payload, restored GPU
state, and L1 control had identical SHA-256 digests for all seven canonical
streams: four latent-K tensors and three FP32 indexer sidecars. The restore
moved exactly 192 MiB in one logical H2D batch in 15.608 ms, about 12.01 GiB/s
including host assembly, with zero export/import failures. The cached A arms
generated the same finite, non-repeating 16-token continuation and identical
top-16 candidates/probabilities at every step. This passes the GLM bounded-drift
policy and proves sparse selection consumed the restored sidecar rather than
stale module-global state.

### 20.5 Phase 4 background spill and bounded staging: PASS

Last-reference release now submits immutable completed pages to a bounded
metadata queue and returns without waiting for D2H. One daemon worker moves at
most 16 pages per batch on a dedicated CUDA stream. Durable records occupy
lazy, layer-first pageable slab chunks; only the active batch uses pinned
staging. Queue admission does not evict a useful host record: an LRU slot is
claimed only when the worker starts a transfer. The generator prevents new
D2H batches while any request is pending or active, so prefill, decode, and MTP
verify retain PCIe priority.

Queued transfers cancel when their GPU page is reused. A physical page already
being copied is excluded from victim selection; allocation chooses another
page or waits for that bounded batch before overwrite. Host read locks protect
overlapping restore plans. Reset and defrag cancel queued work and drain issued
copies, while cache detach and model unload close the worker before freeing
cache tensors. Metrics now include queue depth, skipped/cancelled/wasted
admissions, strict used/reserved bytes, D2H/H2D batches/bytes/wall/bandwidth,
per-device D2H totals, and peak staging bytes.

For batch-one host mode, the paged FP32 indexer sidecar remains canonical but
is copied from the fast contiguous indexer workspace only when a 256-token page
becomes complete. This removed the first gate's 5.17% per-token decode loss.
L2 restore and a switch between two resident L1 prefixes both force one eager
forward and hydrate the contiguous workspace from the selected canonical page
chain. Multi-request paged-indexer behavior and graph-active paths retain their
existing immediate writes.

The final focused plus cache/generator regression sets passed **97 tests with
one expected pre-SM120 skip**. Tests cover nonblocking release, queued and
in-flight victim races, active-inference throttling, strict queue/slab/staging
bounds, failed-export non-publication, nested host locks, cancellation/close,
wasted-spill accounting, cache-close and defrag interlocks, deferred indexer
page completion, and pure-L1 prefix switch hydration.

The final logged r3 gate used the same indexer-bearing four-layer EXL3 model,
one RTX PRO 6000, 32,769 prompt tokens, sparse gather at 32k, chunk 512, eight
warm and 64 measured decode tokens, FP16 latent plus FP32 indexer pages, and no
MTP/b12x/contiguous/decode graphs. Host capacity was 256 pages / 384 MiB, the
pending queue was 256 pages, and pinned staging was bounded to 16 pages.

| request | cached source | effective prefill tok/s | user-visible TTFT | decode tok/s | quality |
|---|---|---:|---:|---:|---|
| GPU-only cold control | 0 | 8,286.2 | 3.954664 s | 266.14 | unique=24/72, max_run=1 |
| GPU-only L1 median (3) | 32,768 tokens | 164,405,679.2 | 0.199 ms | 269.27 | exact repeated stream |
| host-enabled cold | 0 | 8,943.3 | 3.664087 s | 276.82 | unique=24/72, max_run=1 |
| host-enabled L1 median (3), spill paused | 32,768 tokens | 38,683,689.2 | 0.847 ms | 275.88 | exact repeated stream |
| B evicts A sparse | 0 | 8,981.6 | 3.648472 s | 270.89 | unique=41/72, max_run=1 |
| A background RAM L2 | 32,768 tokens / 128 pages | 1,650,711.0 | 19.851 ms | 275.16 | exact L1 IDs/top-16/probs |
| A L1 after restore | 32,768 tokens / 128 pages | 37,894,443.8 | 0.865 ms | 272.07 | unique=24/72, max_run=1 |

The median host-enabled hot decode result was **+2.45%**, clearing the <1%
regression gate with zero D2H batches during active work. Correctness hydration
added 0.648 ms absolute to the synthetic 32k L1 admission, while the complete
64-token cached request still finished faster; Phase 5 must retain this TTFT
line item on the production model.

Two 128-page prefixes moved 384 MiB D2H in 16 batches / 74.652 ms aggregate,
**5.02 GiB/s** on cuda:0. The A drain observed by the caller was 42.405 ms.
Peak pinned staging was only 6,815,744 bytes. The 128-page L2 restore moved
192 MiB H2D in eight bounded batches / 17.757 ms, **10.56 GiB/s**; end-to-end
restore was 18.773 ms. All 128 physical page indices changed, all seven latent
and indexer canonical streams matched host/L2/L1 byte-for-byte, generated IDs
and top-16 candidates were identical, and probability max-abs was zero. The
store reached exactly 384 MiB without exceeding it: queue peak 128, 384 queued
re-reference cancellations, zero skipped pages, zero host evictions, and zero
export/import failures.

The initial r1 correctly failed the hot gate at `-5.17%`, localizing the
per-token paged-indexer scatter. The deferred page-completion change produced
`+2.02%` in r2. Final r3 added the pure-L1 activation hydration and retained a
`+2.45%` pass; r3 is the reported result.

### 20.6 Phase 5 exact production multi-GPU gate: PASS

The host store now groups canonical cache layers by their actual tensor device
and owns one transfer stream per device. A persistent executor launches one
task per device for each bounded D2H or H2D batch, allowing the irregular layer
split to fan out concurrently. The coordinator waits for every device even
when one task fails; host publication and GPU restore success are recorded only
after every required device is ready. Executor workers explicitly enter
`torch.inference_mode()` because PyTorch's thread-local inference state is not
inherited. This fixed the first production H2D failure without weakening the
all-or-nothing admission contract.

Pure parent-owned segmented layer splits are accepted. True TP-worker and
hybrid caches remain rejected because their ownership contract is still out of
scope. Metrics now expose the device list, per-device page bytes, per-device
D2H/H2D bytes, wall time, batches, and bandwidth. Admission records the full
L1/L2/cold preflight classification, requested and reserved suffix/output
pages, reserved destinations, and restore errors. Focused tests exercise a
two-CUDA-device non-identity round trip, inference-tensor H2D from executor
threads, per-device accounting, and an injected cuda:0 failure whose
coordinator still waits for a slow cuda:1 task and publishes no partial
restore. The final cache/GLM/generator regression command passed **101 tests**;
Python compilation, shell syntax, and `git diff --check` also passed.

The production probe and launcher are
`GLM/probe_host_l2_phase5_production.py` and
`GLM/run_host_l2_phase5_production.sh`. They use the 3.1-bpw HQ8 MUL1 model,
Q8 cache, exact
`glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml` placement
`25/23/7/5/5/5/5/3 + epilog cuda:0`, physical GPU mask
`0,6,7,2,1,3,4,5`, reserve 0.25 GiB on every logical device, batch one, chunk
2048, four warm and 48 measured decode tokens, sparse prefill/decode gather,
the corrected prefill pipeline, and the production 64k captured-top-k outer
graph. MTP, partial prompt reuse, and the contiguous latent duplicate are off.
The cache has 33,280 slots at 32k and 66,048 at 64k; host capacity is two full
prefixes with 16-page pinned staging.

| context / arm | full-page source | preflight L1/L2/cold | prefill tok/s | TTFT | decode tok/s | timed decode wall | quality |
|---|---|---|---:|---:|---:|---:|---|
| 32k cold | 0 | 0/0/128 | 1,518.1 | 21.586243 s | 18.78 | 48 / 2.555357 s | unique=43/52, max_run=1 |
| 32k GPU L1 after restore | 128 pages / 32,768 tokens | 128/0/0 | 1,416,852.0 | 23.128 ms | 18.85 | 48 / 2.545943 s | same coherent stream |
| 32k RAM L2 | 128 pages / 32,768 tokens | 0/128/0 | 95,098.8 | 344.579 ms | 18.31 | 48 / 2.621842 s | exact IDs/top-16/probs |
| 64k cold | 0 | 0/0/256 | 1,609.4 | 40.720458 s | 24.77 | 48 / 1.938157 s | unique=47/52, max_run=1 |
| 64k GPU L1 after restore | 256 pages / 65,536 tokens | 256/0/0 | 1,959,356.9 | 33.448 ms | 24.86 | 48 / 1.931164 s | same coherent stream |
| 64k RAM L2 | 256 pages / 65,536 tokens | 0/256/0 | 96,406.2 | 679.801 ms | 24.83 | 48 / 1.933001 s | exact IDs/top-16/probs |

The 32k L2 arm spent 321.481 ms in restore and moved 2,069,889,024 bytes
H2D at **6.015 GiB/s**. Its user-visible TTFT was **62.645x** faster than cold
prefill; decode was 2.895% below the matched L1 control. The gate requested and
reserved one suffix/output page and all 129 destinations. Its two-prefix D2H
total was 4,139,778,048 bytes in 837.944 ms (**4.601 GiB/s**); the measured A
drain took 464.832 ms and intentionally did not overlap useful work.

The decisive 64k r4 arm spent 646.682 ms in complete restore; the transfer
metric was 4,139,778,048 bytes in 644.964 ms, **5.978 GiB/s H2D**. TTFT was
**59.901x** faster than cold and post-hydration decode was only 0.095% below
the matched L1 control. It requested/reserved one suffix/output page and all
257 destinations. D2H moved the same payload in 798.824 ms
(**4.826 GiB/s**); caller drain was 862.162 ms and intentionally did not
overlap useful work. Host use was exactly 256 pages / 4,139,778,048 bytes out
of the configured 512-page limit, with 36,700,160-byte peak pinned staging and
zero skipped pages, host evictions, wasted spills, or transfer failures.

At both lengths every restored page changed physical index and all 255
canonical latent, quantization-format, raw-RoPE, and FP32 indexer tensor streams
matched the pageable host slabs byte-for-byte after restore. Generated IDs and
top-16 candidate IDs matched the following L1 control at every measured step;
probability max-absolute difference was zero. The 64k gate uses explicit
page-table eviction after durable A spill because a second 64k model prefill is
not one of the required cold/L1/L2 arms and twice OOMed on the tightly packed
RTX 5090 after otherwise valid cold/L1 results. The first direct-eviction
process drew the documented nondeterministic repeated-`!` prefill branch and
was rejected on quality; fresh r4 was coherent and is the reported result.

The 32k bring-up also exposed one real implementation defect: executor threads
attempted H2D into inference tensors outside inference mode. The diagnostic r2
reported the exact error, the worker wrapper fixed it, and r3 passed. These
failed attempts are retained in `GLM/experiment_result.md`; none is promoted
as a speed result.

### 20.7 Phase 6 authorization (completed)

Phase 5 authorized the prescribed multi-conversation agentic-serving gate,
including shared-prefix deduplication, pause/evict/resume behavior, branching,
completed decode pages, repeated turns, memory stability, and the GPU-only
rollback. Section 20.8 records the completed gate. Gallama configuration, MTP
resume, production routing/defaults, and NVMe L3 remained out of scope.

### 20.8 Phase 6 production-shaped agentic gate (PASS)

The final r8 process used the production 3.1-bpw HQ8 MUL1 model, exact
`25/23/7/5/5/5/5/3 + epilog cuda:0` placement, physical mask
`0,6,7,2,1,3,4,5`, Q8 latent cache, 32,768-token sparse prompts, page size
256, chunk 2,048, and a 512-page / 8,279,556,096-byte host limit with 16-page
pinned staging. MTP, partial prompt-cache reuse, contiguous latent duplication,
and the outer graph were off. The detached tmux log is
`/home/remichu/logs/glm-host-l2-phase6-20260714-r8.log`.

Conversation A generated a full completed decode page on turn 1. Conversation
B branched from 96 shared pages / 24,576 tokens; A's 129 pages plus B's 128
pages occupied exactly 161 unique host records, proving shared pages were stored
once. Two independent 33,727-token pressure requests naturally consumed the
132-page GPU cache and forced A from L1 before its real tool-result/user suffix
resumes.

| resumed turn | source | cached pages/tokens | prefill tok/s | TTFT | decode tok/s | timed decode wall | quality |
|---|---|---:|---:|---:|---:|---:|---|
| A turn 2 | RAM L2 | 129 / 33,024 | 28,077.4 | 1.180773 s | 20.03 | 56 / 2.796223 s | top-16 overlap 16/16, prob max-abs 0 |
| A turn 2 | GPU L1 | 129 / 33,024 | 40,905.4 | 0.810480 s | 20.01 | 56 / 2.799117 s | coherent |
| A turn 2 | cold | 0 | 1,547.7 | 21.420578 s | 19.93 | 56 / 2.810173 s | coherent |
| A turn 3 | RAM L2 | 129 / 33,024 | 20,633.1 | 1.616091 s | 19.50 | 56 / 2.871509 s | top-16 overlap 16/16, prob max-abs 0 |
| A turn 3 | GPU L1 | 130 / 33,280 | 60,234.3 | 0.553588 s | 20.01 | 56 / 2.798185 s | coherent |
| A turn 3 | cold | 0 | 1,538.7 | 21.671144 s | 20.06 | 56 / 2.791387 s | coherent |

Median RAM-L2 resumed TTFT was **1.398432 s** versus **21.545861 s** cold,
a **15.407x** speedup. Median decode delta versus matched GPU L1 was
**-1.225%**, inside the 5% gate. Both resumes restored 129 host pages, including
the completed decode page. Host usage remained bounded at 424/512 pages and
6,856,507,392/8,279,556,096 bytes; peak pinned staging was 36,700,160 bytes.
There were no export/import failures or cancelled transfers. The one-call
rollback cleared and closed the store.

A fresh Python process then proved process-local restart semantics: initial
host pages/bytes were zero, one-call rollback disabled the empty store, and a
GPU-only cold request remained coherent at 1,448.9 prefill tok/s, 22.615790 s
TTFT, and 19.88 decode tok/s (56 / 2.816566 s). The complete regression set
passed 104 tests in 6.17 s.

This r8 trace is retained as valid functional/performance/memory/restart
evidence but is **not** a Phase 6 promotion result. Its separate sparse-shape
warmup produced a periodic `1, 1, 1, ...` continuation (`unique=3/64`), and the
turn-3 L2 suffix fell into repeated `<file>` markup (`unique=5/64`). The first
gate only rejected single-token collapse; review correctly found that too weak.
The corrected gate now also requires at least 1/8 unique tokens (minimum 8),
maximum identical-token run four, distinct-4 at least 0.25, and no NUL output.
It also uses a diverse real code snapshot instead of repeating a short
tool-result template to fill 128 tokens.

The first corrected rerun r9 did not reach quality validation: with desktop
Chrome allocation on the RTX 5090 increased from about 0.8 GiB during r8 to
1.38 GiB, the exact production placement missed a 288-MiB attention allocation
by 71 MiB. This is a capacity/environment failure, not a RAM-L2 result. Phase 6
therefore moved to the already validated production cache-balanced
`26/23/6/5/4/5/4/5` placement, which gives the display RTX 5090 six layers
instead of seven and left about 7.8 GiB free during r10 load while Chrome stayed
active.

Final r10 used that committed placement with every other model, cache, sparse,
chunk, host-limit, and generation setting unchanged. Its detached log is
`/home/remichu/logs/glm-host-l2-phase6-20260714-r10.log`.

| resumed turn | source | cached pages/tokens | prefill tok/s | TTFT | decode tok/s | timed decode wall | strict quality |
|---|---|---:|---:|---:|---:|---:|---|
| A turn 2 | RAM L2 | 129 / 33,024 | 29,821.9 | 1.111699 s | 19.96 | 56 / 2.805391 s | unique=23/64, max_run=1, top-16=16/16 |
| A turn 2 | GPU L1 | 129 / 33,024 | 40,527.5 | 0.818037 s | 19.96 | 56 / 2.804997 s | unique=32/64, max_run=1 |
| A turn 2 | cold | 0 | 1,576.1 | 21.034544 s | 19.94 | 56 / 2.807786 s | unique=46/64, max_run=1 |
| A turn 3 | RAM L2 | 129 / 33,024 | 19,372.6 | 1.721247 s | 19.67 | 56 / 2.846893 s | unique=45/64, max_run=1, top-16=16/16 |
| A turn 3 | GPU L1 | 130 / 33,280 | 61,263.6 | 0.544287 s | 19.94 | 56 / 2.808296 s | unique=38/64, max_run=1 |
| A turn 3 | cold | 0 | 1,568.1 | 21.264305 s | 20.01 | 56 / 2.798981 s | unique=29/64, max_run=1 |

Every reported stream also passed distinct-4 >=0.25 and contained no NUL.
Median RAM-L2 resumed TTFT was **1.416473 s** versus **21.149424 s** cold,
a **14.931x** speedup. Median decode delta versus matched L1 was **-0.685%**;
individual deltas were -0.014% and -1.356%. Both resumed first-step top-16
sets overlapped 16/16 with shared probability max-absolute difference zero.

Turn 1 generated and later restored the required completed decode page. The
96-page A/B branch still deduplicated to exactly 161 host records. The store
ended at 424/512 pages and 6,856,507,392/8,279,556,096 bytes, with 38,797,312
bytes peak staging, no transfer failures/cancellations, 6.680 GiB/s aggregate
H2D, and 5.868 GiB/s aggregate D2H. One-call rollback cleared and closed it.
The fresh process began empty and completed coherent GPU-only recompute at
1,450.1 prefill tok/s, 22.597404 s TTFT, and 20.09 decode tok/s. The final
regression suite passed 104 tests in 5.64 s.

Phase 6 is complete. It does not itself enable a Gallama setting or production
default. The final trace retained 424/512 host pages and recorded zero host
evictions, so it provides no evidence that NVMe L3 would serve this working
set; Phase 7 remains unfunded.
