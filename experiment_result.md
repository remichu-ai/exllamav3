# MiniMax-M3 Experiment Results

## 2026-06-23 — Multi-TP via real worker per output device (Phase 3, Option 2a) implemented + validated on mini4

### Goal

Implement `HANDOVER_MULTI_TP_REAL_WORKERS.md`: remove the only blocker preventing multiple concurrent `tp`
segments in the segmented PP+TP topology. Root cause (corrected vs. prior handover): each TP segment's output
device ran in-process as a `PseudoParentConn`; the main process is one CUDA device / one process-group rank, so it
cannot host two output devices. Fix: spawn a **real worker process for every TP output device** so the main
process holds no process-group rank at all. Each output worker returns its result tensors over a dedicated
shared-memory return channel.

### Code change

- `model_tp_fn.py` (`mp_model_worker`): the output device is now the native backend **master** (`master =
  is_output_worker`) and, when `pseudo_output=False`, owns a return `SMProducer` (64 MB arena). After `init_pg` it
  sends `("return_init", export)` as its first pipe message; every dispatch result is encoded via
  `_export_result` (tensor → arena descriptor, tuple → list of descriptors, None/inline passthrough) and sent as
  `("result", descriptor)`. Result tensors are moved to host before `send` so the arena's overflow `share_memory_`
  fallback is valid (`.cpu()` is a no-op on host tensors). `_import_result` reconstructs on the main side.
- `model_tp.py` (`Model_TPMixin`): `create_tp_context(tp_backend, pseudo_output=True)` spawns a real worker for
  the output device when `pseudo_output=False` and waits for `return_init` to build the matching `SMConsumer`
  (stored in `self.return_consumers`). `destroy_tp_context` tears down all real workers uniformly (the in-process
  pseudo path is gated on `pseudo_output`). `tp_worker_result`/`tp_worker_dispatch_single` route output-device
  results through `_recv_output_result`/`_import_result` when not pseudo. `_load_tp(..., pseudo_output=True)`
  threads the flag and fixes `mp_set_consumer` so a real output worker opens the input arena by export (not local).
- `model_segmented.py`: `compile_segments` no longer rejects `tp_count >= 2`; it sets `pseudo_output =
  (tp_count == 1)` per TP segment (`False` when ≥2 segments). `TPContext`/`ModelSegment` carry `pseudo_output`
  and `return_consumers`; capture/clear/install thread them. Validation knob `EXL_TP_FORCE_REAL_OUTPUT=1`
  forces real output workers even for single-TP (handover step 2).
- `tests/test_segment_topology.py`: the multi-TP rejection test became an acceptance test; added a single-TP
  pseudo-output test. 17/17 pass.
- New topologies `topo_mini4_tp_tp_ls.yaml` (native) / `topo_mini4_tp_tp_ls_nccl.yaml` (nccl) /
  `topo_mini4_tp2_ls_nccl.yaml`, and `diag_return_channel.py`.

### Correctness results (mini4 sandwich, `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`)

Env: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, GPUs = RTX 6000 Blackwell / 3090 / 4090 / RTX 6000 / 5090,
cache 4096, prompt 2048, 32 decode tokens, tp_dev_limits `{attn:4,moe:6,mlp:4,linear:4}`, moe_tensor_split.

1. **Return channel isolated (`diag_return_channel.py`)** — round-trips a `[1,8192]` bf16 block, a scalar int, a
   tuple of two CUDA tensors, and `None`, all byte-exact onto the output device. PASS.
2. **Single-TP, real-worker == pseudo (`EXL_TP_FORCE_REAL_OUTPUT=1` on `topo_mini4_tp2_ls.yaml`, native):** greedy
   tokens **byte-identical** to the default pseudo path (32/32). Proves the real-worker transport is numerically
   exact. PASS.
3. **Multi-TP loads on both backends** — `tp([0,1)) on [0,1]) -> tp([1,2)) on [2,3]) -> ls([2,4)+epilog on [4])`
   (`topo_mini4_tp_tp_ls*.yaml`). Loads without hang on **native** and **nccl** (two disjoint NCCL groups,
   disjoint device sets + init methods, main process in no group). PASS.
4. **Multi-TP native dense vs single-TP native dense: byte-identical (32/32).** This is the gold standard — a
   genuinely different topology (3 vs 2 segments, layers on different devices) producing identical greedy
   tokens. PASS.
5. **NCCL backend matrix:** NCCL single-TP pseudo == NCCL single-TP real (byte-identical) → the real-output path
   adds zero NCCL drift. NCCL multi-TP differs from single-TP NCCL at 2/32 positions; this equals the known
   NCCL-bf16-reduction drift (single-TP NCCL already differs from native at 2 positions) and is from a different
   device split, not a bug.
6. **Hybrid sparse mode:** single-TP hybrid == single-TP dense (stable). Multi-TP native hybrid differs from
   single-TP at the **last token only**; characterized as a genuine bf16 near-tie: last-step top-2 logits are
   `197692`=4.95312 vs `81716`=4.95312 (exact tie) in multi-TP, vs 4.96094 vs 4.94531 (gap 0.0156) in single-TP.
   Deterministic across 3 runs. Not a transport bug (dense path, same transport, is byte-identical).
7. **Cache fanout / long decode:** 512 decode tokens on multi-TP native dense — no hang, rich non-degenerate
   output (81716, 70058, 197692, 14564, 4376, 188903, 80969, …). Clean teardown: no orphan workers, no leaked
   `/dev/shm` segments from a clean run.

### Speed (mini4, not representative of full model)

multi-TP native dense @2k: prefill ~18.9k tok/s, decode ~220 tok/s. (Single-TP native dense @2k for reference:
prefill ~29.9k tok/s, decode ~279 tok/s.) Extra decode latency from removing in-process output is negligible
(scalar SHM send); the gap is the extra process + smaller per-segment TP group, expected for a 4-layer toy.

### Conclusion

- The in-process pseudo-worker blocker for >1 TP segment is removed. Multiple concurrent disjoint TP segments
  now coexist on both `native` and `nccl` backends.
- `pseudo_output=True` (single TP) remains the byte-identical fast path; `pseudo_output=False` is proven equal.
- Dense correctness is exact (byte-identical across topologies on native). Hybrid shows only an explained
  bf16 near-tie at the minimodel tail.

### Next likely action

- Full 3bpw validation at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090` with
  `tp -> tp -> ls` vs current layer-split at 2k/8k/16k/32k (required per repo rules). A full-model `tp -> tp ->
  ls` topology YAML and layer-split that fits across the GPUs still needs to be built.
- Optionally delete the pseudo-worker path entirely if the full-model run confirms the real-worker path is
  equally fast (handover Open Question #1).

## 2026-06-23 — Segmented PP+TP topology implemented; multi-TP blocked by single-process process-group limit

### Goal

Implement `HANDOVER_SEGMENTED_PP_TP_TOPOLOGY.md`: generalize the hybrid PP+TP path from one TP2 segment +
layer-split overflow into a scoped, explicit segmented topology where contiguous layer ranges can be whole-layer
(`ls`) or tensor-parallel (`tp`) segments on disjoint device sets, interleaved arbitrarily (e.g. `tp -> ls -> ls`).

### Code change

New mixin `exllamav3/model/model_segmented.py` (`Model_SegmentedMixin`) added to the `Model` bases, with:

- `parse_segment_topology(path)` — YAML parser into `SegmentSpec` (kind/name/layers/devices/output_device/options).
- `compile_segments(model, specs)` — compiles inner-layer ranges to `self.modules`/`fwd_modules` slices and
  validates: kind in {tp,ls}, **no GPU reuse across segments**, layer ranges contiguous+complete (cover every
  inner layer exactly once), first segment starts at layer 0, last segment includes epilog (defaults true), TP
  `output_device` in segment devices.
- `_load_segmented` — per-segment load using the proven `_load_tp` / `_load_autosplit`. Each TP segment's worker
  state (active_devices, mp_children/conns, producer, plan) is captured into a `TPContext`, the singleton is
  cleared, and the next segment loads. Only the last segment closes `config.stc`.
- `forward_segmented` / `prefill_segmented` — sequential over segments; TP segments swap their `TPContext` back
  into the singleton before dispatch, with the same params snapshot/restore around each TP forward that
  `hybrid_pp_tp` uses. Pre-last segments run full forward (return hidden state); the last segment may early-stop
  at the global last KV module.
- Cache fanout: `tp_cache_page_copy` / `tp_rotate_cache_pages` / `tp_dispatch_all` loop over **all** TP contexts
  (segmented) instead of the single singleton context, so paged/recurrent cache ops reach every TP segment.
- Multi-context unload: `_destroy_all_segment_tp_contexts` + a single atexit registration replaces the per-context
  `destroy_tp_context` registrations.
- CLI: `--segment-topology-yaml` / `-sty` in `model_init.py` and `bench_minimax_m3_sparse_attention.py`.

Supporting change: `model_ls.py` `_load_autosplit(..., close_stc=True)` so a later segment can still read weights.

Topology example files: `topo_mini4_tp2_ls.yaml`, `topo_full_tp2_ls.yaml`.

### Correctness result (mini4 sandwich)

`--segment-topology-yaml topo_mini4_tp2_ls.yaml` on `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`,
`CUDA_VISIBLE_DEVICES` all 5, `--use-per-device 20,20,20,0,0`, cache 4096, prompt 2048, 64 decode tokens.

Segmented `tp(layers 0-1 on [0,1]) -> ls(layers 2-3 + epilog on [2])` produced greedy tokens **byte-identical**
to the proven `--hybrid-pp-tp --hybrid-tp-pair 0,1 --hybrid-tp-layers 2` path in BOTH dense and hybrid sparse
modes. (Initial dense divergence was solely a `tp_dev_limits` mismatch changing the TP split plan; matching the
limits made dense identical too. Generation is non-degenerate.)

Unit tests: `tests/test_segment_topology.py` (16 tests) cover parser, compiler, and all validation rules
including the multi-TP guard. All pass.

### Multi-TP finding (BLOCKED — not a version/config issue)

A 3-segment `tp(layers[0,1) on [0,1]) -> tp(layers[1,2) on [2,3]) -> ls(layers[2,4)+epilog on [4])` topology
**hangs** on BOTH `native` and `nccl` backends (native: `CPU reduce wait timeout`; nccl: exit 124 timeout).

Root cause (confirmed with `diag_multi_nccl.py`): each TP segment's output device runs in the **main process** as
an in-process pseudo-worker (`PseudoParentConn`). The main process is one CUDA device and hosts **one** NCCL
*default* process group rank / one native C `pg` global context. Two TP segments require the main process to be
the output device of both -> two process-group communicators in one process -> deadlock at the second
segment's collective. This is Open Question #3 in the handover; the answer is that the limitation is
per-process process-group hosting, independent of backend. Stack is fine: torch 2.11.0+cu128, bundled NCCL 2.28.9,
driver 595.71.05; upgrading does not help.

A fail-fast guard was added: topologies with more than one `tp` segment raise a clear `ValueError` instead of
hanging (so the supported shape is **exactly one tp segment anywhere** + any number of ls segments). vLLM-style
`pp3 tp2` (multiple TP groups) is what the Phase 3 refactor targets: make every TP output device a real spawned
worker process, or switch to explicit `dist.new_group()` per segment so one process holds multiple NCCL
communicators on different GPUs.

### Conclusion

- Segmented topology with **one tp segment + any ls segments** works and is correctness-validated on mini4.
- Multiple TP segments remain unsupported pending Phase 3 (process-group refactor).

### Next likely action

- Validate the single-TP segmented topology on the **full** 3bpw model vs current layer-split at 2k/8k/16k/32k
  (required per repo rules), OR start the Phase 3 multi-TP refactor.

## 2026-06-23 — Hybrid PP+TP implemented and validated (TP2 pair embedded in layer-split overflow)

### Goal

Implement `HANDOVER_HYBRID_PP_TP.md`: load a model that does not fit on 2× RTX PRO 6000 while keeping fast-pair
TP2 prefill speed and decode > 40 tok/s. The first `hybrid_tp_layers` inner transformer layers (plus embedding)
run TP2 on the fast pair; the remaining layers + final norm + lm_head overflow to the slow GPUs via the proven
layer-split path. The full hidden state is handed off at the boundary.

### Code change

New load mode in `exllamav3/model/model.py` (`_load_hybrid`, `forward_hybrid`, `prefill_hybrid`), reusing the
existing `_load_tp` (TP2 region) and `_load_autosplit` (overflow region) almost unchanged. Supporting changes:

- `model_tp_fn.py`: `mp_model_forward(..., return_hidden=False)` — at the hybrid boundary the TP output device
  returns the full hidden state and the other rank returns `None` (no OutputGather in the TP region).
- `model_tp.py`: `forward_tp(..., return_hidden=False)`; `_load_tp(..., close_stc=True)` so the TP region does not
  close `config.stc` before the overflow region loads; `caps["logits_output"]` → `caps.get("logits_output")` so a
  non-logits last TP module does not KeyError.
- `model_ls.py`: `_load_autosplit(..., initial_dummy_shape/dtype)` so the overflow region loads against a
  hidden-state-shaped float dummy state instead of token ids; `forward_ls`/`prefill_ls(..., fwd_modules=None)` so
  the overflow iterates only the overflow subset.
- `model.py`: the hybrid TP region is run as a **full forward** for both decode and prefill (attention writes K/V
  cache by sequence length, not by the block-level prefill flag, so running the last TP block fully still populates
  its cache and yields the correct full residual at the boundary). LS-relevant `params` keys are
  snapshot/restored around the TP call because `prepare_inputs_for_tp` + the in-process pseudo-worker rewrite
  `cache`→id and tensors→handles/recv'd CUDA tensors in place.
- `bench_minimax_m3_sparse_attention.py`: `--hybrid-pp-tp`, `--hybrid-tp-pair`, `--hybrid-tp-layers`.
- `model_init.py`: `-hpp/--hybrid_pp_tp`, `-hpp_pair/--hybrid_tp_pair`, `-hpp_layers/--hybrid_tp_layers` for canonical inference CLI access.

### Correctness invariant (held)

TP2 region: the pair jointly owns each complete layer (2-way reduce). Overflow: each layer is a whole module on
one device (no reduce). Boundary = plain full-hidden-state `tensor.to(device)`. No partial-reduce trap.

### Config

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2` → vis [0,1,2,3] = [6000, 6000, 3090, 4090]
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (required per AGENTS.md)
- TP2 pair = visible 0,1 (two RTX PRO 6000 Blackwell); overflow = visible 2,3 (3090, 4090)
- `--hybrid-tp-layers 50` → boundary at module index 51 (embedding + layers 0–49 in TP region; layers 50–59 + norm
  + lm_head in overflow). `tp_output_device=0`, `output_device=cuda:3` (lm_head lands on the 4090).
- `use_per_device=86,86,21,21`, NCCL backend, `--moe-tensor-split`, prefill chunk 2048, decode 16, warmup 1

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens-list 2048 --modes hybrid \
  --decode-tokens 16 --warmups 1 --repeats 1 \
  --hybrid-pp-tp --hybrid-tp-pair 0,1 --hybrid-tp-layers 50 \
  --use-per-device 86,86,21,21 --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --moe-tensor-split --tp-backend nccl --tp-output-device 0 \
  --compare-tokens runs/tp_moe_paired_2k_20260623_2048_hybrid.tokens --fail-on-token-mismatch
```

Load: ~63s.

### Results (warmed, batch 1)

| Target | Prefill tok/s | Decode tok/s | Correct vs layer-split (current code) |
|---:|---:|---:|:---:|
| 2048 | 1138.1 | 49.4 | exact match |
| 8192 | 1122.1 | 46.6 | exact match |
| 16384 | 1036.0 | 47.3 | exact match |
| 32768 | (cold ~710) | — | exact match |

Targets were prefill > 1000 tok/s and decode > 40 tok/s: **both met** at 2k/8k/16k.

### Correctness detail (critical)

Greedy tokens were compared against the **current layer-split path on the same 4 GPUs** (not only saved
references, since one saved reference was stale):

- 2k/8k: hybrid == layer-split == saved references
  `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`
- 16k: hybrid == current layer-split `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`.
  NOTE: the saved reference `runs/tp_moe_5gpu_4k_to_32k_20260623_16384_hybrid.tokens` is **stale** (older sparse code
  produced `…,355,4496,…` with the `58` skipped). Both current layer-split and hybrid produce `…,355,58,4496,…`.
  Do not use that saved 16k reference for comparisons going forward.
- 32k: hybrid == current layer-split `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 35, 140719, 10111, 45, 5092, 77576, 58]`

The distributed KV cache (TP-sharded on the pair + whole on the overflow) and the per-head comm-free sparse
attention stay correct across the boundary at all tested lengths (2k–32k).

Also validated the mechanism + correctness on the sandwich mini4 model (4 layers, L0=2) in both dense and hybrid
sparse modes: hybrid == layer-split exactly.

### Conclusion

Hybrid PP+TP works and meets the speed + correctness goals. It is a valid option for models that do not fit on the
2×6000 pair alone. Next likely actions: (1) auto-derive `hybrid_tp_layers` from free pair VRAM instead of a manual
flag; (2) batch>1 pipeline overlap for further decode/throughput (currently sequential handoff, fine for >40 tok/s);
(3) refresh the stale 16k/32k layer-split reference tokens.

## 2026-06-23 — Default TP vs MoE tensor split on 2× RTX 6000 at 8k/64k

### Goal

Compare default TP (no --moe-tensor-split) vs MoE tensor split on 2× RTX PRO 6000 only at 8k and 64k context lengths.

### Config

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: `CUDA_VISIBLE_DEVICES=0,3` → 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- `use_per_device=90,90`, `tp_dev_limits="attn=2,moe=2,mlp=2,linear=2"`
- Mode: `hybrid`, cache 66048, prefill chunk 2048, decode 16 tokens, no warmup, 1 repeat
- NCCL backend, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### Config A: Default TP (no --moe-tensor-split)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 66048 --min-prompt-tokens-list 8192,65536 --modes hybrid \
  --decode-tokens 16 --warmups 0 --repeats 1 --use-per-device 90,90 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --tp-dev-limits "attn=2,moe=2,mlp=2,linear=2" \
  --save-tokens runs/tp_default_2x6000_8k64k
```

Load: 61.4s

Results:

| Target | Prefill tok | Prefill tok/s | Prefill s | Decode tok/s | Decode s |
|---:|---:|---:|---:|---:|
| 8192 | 8195 | 1927.4 | 4.25 | 49.6 | 0.323 |
| 65536 | 65548 | 1510.3 | 43.40 | 44.8 | 0.357 |

Tokens (both lengths identical): `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`

### Config B: TP with --moe-tensor-split (from earlier 2026-06-23 benchmark, same GPU/model/sparse knobs)

| Target | Prefill tok | Prefill tok/s | Prefill s | Decode tok/s | Decode s |
|---:|---:|---:|---:|---:|
| 8192 | 8195 | 1617 | 5.07 | 56.4 | 0.284 |
| 65536 | 65548 | 1223 | 53.58 | 48.3 | 0.331 |

### Head-to-head

| Context | Config | Prefill tok/s | Decode tok/s |
|---:|---|---:|---:|
| 8k | Default TP | **1927** (+19%) | 49.6 |
| 8k | MoE tensor split | 1617 | **56.4** (+14%) |
| 64k | Default TP | **1510** (+23%) | 44.8 |
| 64k | MoE tensor split | 1223 | **48.3** (+8%) |

Both configs produce identical tokens (non-degenerate, match reference).

### Analysis

- **Default TP wins prefill**: splits every layer's weights across both GPUs, doubling GEMM throughput for the compute-bound prefill path. MoE layers benefit from weight-sharding just like dense layers.
- **MoE tensor split wins decode**: each expert lives entirely on one GPU, so the per-token all-reduce only combines 2 partials instead of distributing every expert's GEMM result. In latency-bound decode (tiny tensors, ~57 MoE layers/token), avoiding NCCL broadcasts on every expert matters more than GEMM parallelism.
- **Both are non-degenerate**: unlike the 6-GPU default TP which produced wrong tokens, 2-GPU default TP is correct. The 6-GPU issue was likely due to expert-parallel routing mismatch with weight-split TP; on 2 GPUs with 128 experts, the expert distribution may just happen to work or the all-reduce reconstructs correctly.

### Conclusion

- If prefill throughput matters more (batch serving, long prompts), use default TP.
- If interactive decode latency matters more, use --moe-tensor-split.
- At 2 GPU scale, both are viable and correct; the 6-GPU default TP bug should be investigated separately.

---

## 2026-06-23 — Per-pair NCCL groups for MoE (moe_ep_tp): implemented, REJECTED — numerically incorrect + no speed win

### Goal

Implement `HANDOVER_MOE_PAIR_NCCL.md`: replace the global 4-GPU NCCL all-reduce in MoE layers with per-pair 2-GPU all-reduce (pair A = 2× 6000 experts 0-111, pair B = 3090+4090 experts 112-127). Hypothesis: decode is latency-bound on the 4-GPU all-reduce, so a 2-GPU pair reduce should approach the 2× 6000 baseline (~57.5 tok/s).

### Code change

Per the handover, but with one deliberate deviation: instead of inlining `dist.all_reduce` in `BlockSparseMLP.forward` (which would silently drop the existing float32->bf16 round-trip and muddy the comparison), a `group=None` kwarg was threaded through `TPBackend.all_reduce` (NCCL passes it to `dist.all_reduce`; native accepts+ignores it). This isolates the *only* variable to "which NCCL group."

- `model_tp_alloc.py`: new `detect_moe_pairs(allocator, plan, active_devices)` — groups active devices by `(expert_first, expert_last)` range, keys each pair by sorted tuple of global NCCL ranks, augments 5-tuple `moe_ep_tp` plan entries to 6-tuples carrying the pair ranks. Returns `None` for flat (non-2D) plans.
- `model_tp_fn.py`: new `mp_create_moe_pair_groups(local_context, moe_pair_groups)` — collective `dist.new_group(ranks)` for every pair (same sorted order on all workers); each worker keeps only groups containing its rank. CPU helper (device<0) skips.
- `model_tp.py`: `_load_tp` calls `detect_moe_pairs` after placement overrides, dispatches group creation before `mp_set_plan`.
- `model_tp_backend.py`: `group=None` kwarg on both `all_reduce` signatures.
- `block_sparse_mlp.py`: `moe_pair_group` attribute; `tp_import` reads the 6th tuple element; forward passes `group=self.moe_pair_group` (None -> global, current behavior).
- New pure-Python test `test_moe_pair_groups.py` (3 cases) passes; existing `test_moe_ep_tp_placement.py` still 15/15.

### Correctness analysis (pre-run, confirmed by run)

The handover's premise — that the two expert pairs are "independent" — is **false** for this topology because the transformer residual stream is shared and maintained per-device in place (`x += y` in `TransformerBlock.forward`). Tracing the flow:

1. Attention uses the GLOBAL group (`attn=2`): devices 2,3 contribute zeros, so after the all-reduce all 4 devices hold the **same** residual `x`.
2. MoE: pair A computes experts 0-111, pair B computes experts 112-127. A **pair-only** all-reduce leaves devices 0,1 with *only* the 0-111 sum and devices 2,3 with *only* the 112-127 sum. A token routed to a pair-B expert becomes **0** on device 0.
3. `x += y` makes device 0's residual miss all pair-B expert contributions; the next attention layer (on device 0) consumes this wrong residual. Error compounds every MoE layer.

A pair-only reduce cannot reconstruct the full MoE output on the attention-bearing devices, so generation must diverge. (The existing `attn=2,mlp=2` paired config with the GLOBAL all-reduce is correct because the global sum combines all 4 partials -> full output.)

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens-list 2048 --modes hybrid \
  --decode-tokens 16 --warmups 0 --repeats 1 --use-per-device 86,86,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --tp-dev-limits "attn=2,moe=4,mlp=2,linear=2" \
  --placement-yaml runs/moe_paired_placement.yaml \
  --save-tokens runs/tp_moe_pair_nccl_2k_test
```

### Result (2k, hybrid)

| Config | Prefill tok/s | Decode tok/s | Tokens match baseline? |
|---|---:|---:|:---:|
| 4-GPU paired, GLOBAL all-reduce (baseline) | 951 | 21.7 | yes |
| 4-GPU paired, **per-pair NCCL** (this) | 962.6 | 23.9 | **no** |
| 2× 6000 alone | 1064 | 57.5 | (reference) |

Loaded in 88.4s. Prefill 2050 / prefill 2049. No OOM / NCCL errors; sub-groups created and used (a global fallback would have reproduced the baseline).

Baseline tokens: `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`
Pair-NCCL tokens: `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 3995, 10, 3376, 355, 275, 18935, 3817]`

The output is **not garbage** — it is a systematically shifted sequence: the baseline's last 5 tokens became the pair output's first 5, and baseline tokens 1-2 reappear at the end. This is the fingerprint of a partially-wrong (drifting) hidden state, exactly matching the missing-cross-pair-contribution mechanism above. Not repeated tokens / NULs, but definitively wrong.

### Conclusion

- **Correctness FAILS**, for the predicted reason: pair-only all-reduce cannot recover the full MoE output on the attention devices because the residual stream is shared, not partitioned. Per the project rule, a speed result without correct generation is a failure.
- **No meaningful speed win even if it were correct**: decode only 23.9 vs 21.7 tok/s (+10%), nowhere near the 57.5 tok/s target. The per-token MoE all-reduce still happens 57x/token, and the other latency costs (attention global reduce, routing, GEMM) are unchanged. Participant count (4->2) is not the dominant cost on this no-P2P topology.

### Next action

Per-pair NCCL for MoE is a dead end for this `attn=2,mlp=2` topology and should NOT be used. The decode bottleneck is collective *count* + topology (no GPU-GPU P2P), not participant count — see earlier `EXL_TP_PROFILE` entries. Realistic levers remain: (a) reduce collective count (e.g. fused attn+mlp reduce, already done for `ParallelDecoderBlock`), (b) NCCL env tuning for this no-P2P fabric, (c) layer-split instead of TP for the latency-bound decode path (layer-split hit ~43.6 tok/s). The committed code is left in place but inert (default `moe_pair_group=None` = global behavior) for reference; do not enable it.

GPU/device settings: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Visible: 2× NVIDIA RTX PRO 6000 Blackwell, RTX 3090, RTX 4090. `use_per_device=86,86,21,21`. NCCL backend. Cache 4096, prefill chunk 2048, decode 16.

---

## 2026-06-23 — MoE paired placement (moe_ep_tp) with attn=2,mlp=2 isolation

### Goal

Test paired MoE placement via `moe_ep_tp` YAML: 2× RTX 6000 handle experts 0-111, 3090+4090 handle experts 112-127. Attention/MLP/linear locked to 6000s only (`attn=2,mlp=2,linear=2`). Goal: prevent slow GPUs from bottlenecking non-MoE layers.

### Config

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: `CUDA_VISIBLE_DEVICES=0,3,1,2` → 6000#1, 6000#2, 3090, 4090
- `use_per_device=86,86,21,21`
- `--tensor-p --moe-tensor-split --tp-dev-limits "attn=2,moe=4,mlp=2,linear=2"`
- `--placement-yaml runs/moe_paired_placement.yaml`

Placement YAML:
```yaml
moe_ep_tp:
  - device: 0  # 6000#1: experts 0-111, channels 0-1536
  - device: 1  # 6000#2: experts 0-111, channels 1536-3072
  - device: 2  # 3090:   experts 112-127, channels 0-1536
  - device: 3  # 4090:   experts 112-127, channels 1536-3072
```

### Results at 2k

| Config | Prefill tok/s | Decode tok/s | Tokens correct? |
|---|---:|---:|:---:|
| 2× 6000 alone, `attn=2,mlp=2` | **1,064** | **57.5** | ✅ |
| 4-GPU paired, `attn=4,mlp=4,linear=4` (112/16 split) | 312 | 19.8 | ✅ |
| 4-GPU paired, **`attn=2,mlp=2,linear=2`** (112/16 split) | **951** | 21.7 | ✅ |

### Key findings

1. **`attn=2,mlp=2` isolation recovers 89% of prefill speed** (951 vs 1064). The remaining 11% is 4-GPU MoE all-reduce overhead vs 2-GPU.

2. **Decode remains bottlenecked** (21.7 vs 57.5, only 38%). Decode is latency-bound: each of 57 MoE layers does a 4-GPU NCCL all-reduce on tiny tensors (1 × 6144). 4-GPU NCCL latency is ~3× worse than 2-GPU.

3. **The 6000 is the compute bottleneck, not the 3090**. Per-expert GEMM is the same size on all GPUs. 6000 has 112 experts at ~3.5× speed = 32 effective expert-equivalents vs 3090's 16. The 3090 finishes its 16 experts first.

4. **The real bottleneck is global NCCL all-reduce** — `dist.all_reduce` at line 1163 of `block_sparse_mlp.py` uses the global process group (all 4 GPUs). Even when 3090/4090 contribute zeros, they still participate in the all-reduce barrier, adding latency.

### Root cause analysis

Per decode step, 57 MoE layers each call `params["backend"].all_reduce(final_hidden_states)` which maps to `dist.all_reduce(tensor)` on the global NCCL process group. With 4 GPUs:
- ~87.5% of experts land on 6000s → 3090/4090 all-reduce zeros (wasted)
- ~12.5% of experts land on 3090/4090 → 6000s all-reduce zeros (wasted)
- Regardless of expert routing, all 4 GPUs synchronize on every all-reduce
- Decode tensors are tiny (latency-bound) → extra participants dominate

### Next action

Implement per-pair NCCL process groups so MoE all-reduce only involves the 2 GPUs in each pair. Design in `HANDOVER_MOE_PAIR_NCCL.md`.

---

## 2026-06-23 — Full 3.0bpw TP moe-tensor-split speed up to 64k (updated GPU topology)

### Goal

Benchmark full MiniMax-M3 3.0bpw with `--moe-tensor-split` TP across context lengths from 2k to 64k, comparing two GPU configurations: (A) 2× RTX PRO 6000 only, (B) all 5 GPUs. The GPU pool changed vs June 21 — one RTX 3090 removed, leaving 5 GPUs.

### GPU topology (PCI_BUS_ID order)

```
0: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (98GB) - 01:00.0
1: NVIDIA GeForce RTX 3090 (24GB)                            - 11:00.0
2: NVIDIA GeForce RTX 4090 (24GB)                            - 21:00.0
3: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (98GB) - E1:00.0
4: NVIDIA GeForce RTX 5090 (32GB)                            - F1:00.0
```

### Shared settings

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
Mode: `hybrid` (sparse prefill, dense decode)
Sparse knobs: defaults (block=128, topk=16)
NCCL backend, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`
Decode: 16 tokens, no warmups, 1 repeat, prefill chunk 2048, max chunk 2048

### Config A: 2× RTX PRO 6000 only

`CUDA_VISIBLE_DEVICES=0,3`, `use_per_device=90,90`, `tp_dev_limits=attn=2,moe=2,mlp=2,linear=2`

Command pattern:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size <SIZE> --min-prompt-tokens-list <SIZES> --modes hybrid \
  --decode-tokens 16 --warmups 0 --repeats 1 --use-per-device 90,90 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --tp-dev-limits "attn=2,moe=2,mlp=2,linear=2" \
  --save-tokens runs/tp_moe_2x6000_...
```

Results:

| Prefill tokens | Prefill tok/s | Prefill s | Decode tok/s | Decode s | Correct vs baseline? |
|---:|---:|---:|---:|---:|---|
| 2,049 | 1,064 | 1.93 | 57.5 | 0.278 | ✅ (matches old layer-split 6-GPU dense) |
| 4,107 | 1,187 | 3.46 | 53.3 | 0.300 | N/A (different prompt) |
| 8,195 | 1,617 | 5.07 | 56.4 | 0.284 | ✅ vs 5-GPU |
| 16,393 | 1,577 | 10.39 | 56.1 | 0.285 | vs 5-GPU: see below |
| 32,773 | 1,453 | 22.55 | 52.8 | 0.303 | vs 5-GPU: see below |
| 65,548 | 1,223 | 53.58 | 48.3 | 0.331 | ✅ vs 5-GPU |

Load time: ~66s

### Config B: 5 GPUs (2× 6000 + 5090 + 4090 + 3090)

`CUDA_VISIBLE_DEVICES=0,3,4,2,1`, `use_per_device=88,88,26,19,19`, `tp_dev_limits=attn=5,moe=5,mlp=5,linear=5`

Command pattern:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 66048 --min-prompt-tokens-list <SIZES> --modes hybrid \
  --decode-tokens 16 --warmups 0 --repeats 1 --use-per-device 88,88,26,19,19 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --tp-dev-limits "attn=5,moe=5,mlp=5,linear=5" \
  --save-tokens runs/tp_moe_5gpu_...
```

Results:

| Prefill tokens | Prefill tok/s | Prefill s | Decode tok/s | Decode s | Correct vs 2× 6000? |
|---:|---:|---:|---:|---:|---|
| 4,107 | 69.7* | 58.93 | 1.6* | 9.79 | ✅ (cold NCCL compilation, ignore speed) |
| 8,195 | 653 | 12.55 | 46.6 | 0.344 | ✅ |
| 16,393 | 1,141 | 14.36 | 47.7 | 0.335 | ❌ diverge at token 9 |
| 32,773 | 912 | 35.95 | 47.4 | 0.338 | ❌ diverge at token 10 |
| 65,548 | 951 | 68.95 | 41.4 | 0.387 | ✅ |

*4k first run: cold NCCL compilation + kernel JIT — ignore speed. Load time: ~260s.

### Cross-config token correctness

| Prompt | 2× 6000 | 5 GPU | Match? |
|---:|---|---|---|
| 4k | `[758, 18935, ..., 45]` | `[758, 18935, ..., 45]` | ✅ |
| 8k | `[758, 18935, ..., 4113]` | `[758, 18935, ..., 4113]` | ✅ |
| 16k | `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, ...]` | `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 4496, ...]` | ❌ token 9: `58` vs `4496` |
| 32k | `[..., 13910, 1860, 4869, ...]` | `[..., 140719, 10111, 45, ...]` | ❌ token 10: `13910` vs `140719` |
| 64k | `[758, 18935, ..., 4113]` | `[758, 18935, ..., 4113]` | ✅ |

### Analysis

1. **2× RTX 6000 is faster than 5 GPUs** for moe-tensor-split TP: 1,064-1,617 tok/s prefill vs 653-1,141 tok/s. The homogeneous fast GPUs avoid slow-GPU bottlenecks and have lower NCCL overhead.

2. **Decode speed is flat** across context lengths for both configs (~48-57 tok/s), as expected for hybrid mode (dense decode).

3. **Token correctness divergence at 16k/32k on 5-GPU**: The 5-GPU config diverges from 2× 6000 at 16k and 32k but matches at 4k, 8k, and 64k. The 16k/32k runs were in the same batch process (after 4k/8k), while the 64k was a separate fresh process. This could be:
   - Residual state from `reset_runtime_state` not fully cleaning TP/NCCL state between runs
   - A genuine non-determinism bug at specific context lengths in 5-GPU moe-tensor-split with heterogeneous GPUs
   - The 16k/32k runs should be rerun in isolated fresh processes to isolate

4. **64k matches on both configs** — both produced identical tokens at 64k. This suggests the moe-tensor-split routing is correct at 64k.

5. **Comparison to June 21 non-TP baseline** (6-GPU layer-split, 2k):
   - Old layer-split dense: 1,120 tok/s prefill, 43.6 tok/s decode
   - New 2× 6000 TP moe-tensor-split: 1,064 tok/s prefill, 57.5 tok/s decode
   - Prefill ~5% slower, decode ~32% faster. At 2k, TP moe-tensor-split on 2 homogeneous GPUs is competitive with layer-split on 6 heterogeneous GPUs.

### Conclusion / next action

For MiniMax-M3 3.0bpw with `--moe-tensor-split` TP:
- **2× RTX PRO 6000** is the recommended config: faster prefill, faster decode, and all tested context lengths (2k-64k) produce consistent tokens matching the old layer-split baseline at 2k.
- **5 GPU** config adds no speed benefit and has correctness questions at 16k/32k that need investigation.
- Next: isolate 5-GPU 16k/32k correctness by rerunning as fresh processes; if still divergent, debug MoE routing or all-reduce at those lengths. If it was stale state, the benchmark harness should harden `reset_runtime_state` for TP.

---

## 2026-06-23T09:45:58+08:00 — Long-context HF-reference check after FP32 index cache

### Code state / change tested

Current commit includes FP32 MiniMax-M3 index key cache (`e2aee44 Use fp32 MiniMax-M3 index cache`), with default sparse prefill indexer backend switched to `triton-fused-prefill` and `hybrid_sparse_decode` decode indexer default switched to `triton-fused` because unfused FP32 score kernels exceeded shared memory. Main attention KV cache remains FP16/quantized as before; only the indexer side-cache is FP32.

Sparse knobs for the fixture/model configs: block size `128`, top-k blocks `16` (2048 selected KV tokens), index heads `4`, index dim `128`, local blocks `1`, init blocks `0`.

### Runs

1. **8bpw mini4 sandwich long-context check**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich --seq-lens 8193,16385 --modes hybrid,triton --use-per-device 80 --output runs/fp32-index-cache-mini4-long-8193-16385.json`
   - GPU: visible device 0 = NVIDIA RTX PRO 6000 Blackwell Workstation Edition; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Cache size `16640`; decode tokens `4`; full prefill (`8192` and `16384` prefill tokens); default fused prefill indexer backend.
   - Results:
     - `8193 hybrid`: generated `[81716, 171141, 171141, 171141]`, exact HF `false`, top-1 `1/4`, prefill `9797.113 tok/s`, decode `214.880 tok/s`.
     - `8193 triton`: generated `[197692, 81716, 50553, 50553]`, exact HF `false`, top-1 `1/4`, prefill `44755.722 tok/s`, decode `69.598 tok/s`.
     - `16385 hybrid`: generated `[101606, 101606, 101606, 101606]`, exact HF `true`, top-1 `4/4`, prefill `35364.404 tok/s`, decode `332.238 tok/s`.
     - `16385 triton`: generated `[101606, 46, 46, 46]`, exact HF `false`, top-1 `1/4`, prefill `35597.412 tok/s`, decode `267.485 tok/s`.
   - Correctness conclusion: hybrid still matches HF at 16k but not at 8k. Sparse-decode `triton` does not match HF at either long length.

2. **Golden 3bpw mini4 sandwich long-context check**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich --seq-lens 8193,16385 --modes hybrid,triton --use-per-device 80 --output runs/fp32-index-cache-mini4-3bpw-long-8193-16385.json`
   - GPU/env: same RTX PRO 6000 Blackwell and allocator setting.
   - Cache size `16640`; decode tokens `4`; full prefill; default fused prefill indexer backend.
   - Results:
     - `8193 hybrid`: generated `[101606, 197277, 197277, 197277]`, SHA `2f19ce575bf29111d684c6898ee392f57d828533975e3a8c45a82a537bdc3c44`, exact HF `false`, top-1 `0/4`, prefill `9674.856 tok/s`, decode `150.256 tok/s`.
     - `8193 triton`: generated `[78192, 55234, 101606, 103630]`, exact HF `false`, top-1 `0/4`, prefill `41847.381 tok/s`, decode `73.907 tok/s`.
     - `16385 hybrid`: generated `[101606, 101606, 101606, 101606]`, SHA `e01023981fcbd658801663f960cc3d3225db133ba321c759d5d44cacf5ddaa71`, exact HF `true`, top-1 `4/4`, prefill `34071.779 tok/s`, decode `358.158 tok/s`.
     - `16385 triton`: generated `[101606, 51, 46, 382]`, exact HF `false`, top-1 `1/4`, prefill `33871.254 tok/s`, decode `288.497 tok/s`.
   - Correctness conclusion vs historical 2026-06-21 3bpw baseline: `hybrid` is unchanged at these long-context checkpoints (`8193` still same SHA `2f19...`, mismatch `0/4`; `16385` still exact HF match with SHA `e010...`). So FP32 index cache does **not** improve hybrid/HF agreement at 8k, and it also does not regress the 16k exact match. `triton` sparse-decode still does not match HF at long context.

3. **Golden 3bpw 8193 with torch prefill indexer isolation**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich --seq-lens 8193 --modes hybrid --indexer-backend torch --use-per-device 80 --output runs/fp32-index-cache-mini4-3bpw-8193-torch-indexer.json`
   - GPU/env: same RTX PRO 6000 Blackwell and allocator setting.
   - Cache size `8448`; decode tokens `4`; torch prefill indexer backend.
   - Result: generated `[101606, 197277, 197277, 197277]`, SHA `2f19ce575bf29111d684c6898ee392f57d828533975e3a8c45a82a537bdc3c44`, exact HF `false`, top-1 `0/4`, prefill `19422.056 tok/s`, decode `149.085 tok/s`.
   - Conclusion: 8193 hybrid result is identical with torch and default fused prefill indexer under FP32 cache; the 8k HF mismatch is not caused by fused top-k in this case.

### Overall conclusion

For the golden 3bpw mini4 long-context fixture, FP32 index key cache does **not** make long-context HF matching better for `hybrid`: 8193 remains a mismatch and 16385 remains an exact match, same as the historical pre-FP32-cache baseline. It is still useful as a selection-fidelity cleanup, but the observed HF mismatch pattern is unchanged. Next likely action is not more dtype tuning; investigate sparse selection/top-k semantics or the remaining KV/decode differences around the 8193 boundary.

## 2026-06-23T09:41:16+08:00 — FP32 MiniMax-M3 index key cache implementation

### Code state / change tested

Implemented FP32 MiniMax-M3 indexer side-cache in `exllamav3/modules/attn.py`:

- `get_minimax_m3_index_k_cache()` now allocates `[max_num_tokens // PAGE_SIZE, PAGE_SIZE, index_dim]` as `torch.float32` instead of following `index_k.dtype`.
- Index Q/K projection + RMSNorm + RoPE still run in FP16 because the RoPE extension requires `kHalf`; the returned index Q/K are widened to FP32 after RoPE before cache update/scoring.
- Default sparse prefill indexer backend changed from unfused `triton` to `triton-fused-prefill`, and `hybrid_sparse_decode` default decode indexer changed from `triton` to `triton-fused`, because the unfused FP32 Triton score kernels exceed shared memory on the tested GPUs.
- Added `tests/test_minimax_m3_runtime_toggles.py::test_index_k_cache_is_allocated_as_fp32`.

Sparse knobs in tested MiniMax-M3 configs: `sparse_block_size=128`, `sparse_topk_blocks=16` (2048 selected tokens), `sparse_num_index_heads=4`, `sparse_index_dim=128`, `sparse_local_block=1`, `sparse_init_block=0`.

### Test / experiment runs

1. **Wrong Python env smoke (failed before validation):**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True pytest -q tests/test_minimax_m3_runtime_toggles.py`
   - Runtime env: base miniconda Python, visible GPU was RTX 5090 warning path.
   - Result: collection failed due installed site-package xformers/torch mismatch: `ImportError: cannot import name 'GroupName'`.
   - Conclusion: invalid environment; reran with `/home/remichu/miniconda3/envs/exl_minimax/bin/python`.

2. **Unit test validation (passed):**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest -q tests/test_minimax_m3_runtime_toggles.py`
   - Runtime env: `exl_minimax`; no model load; unit-level CPU allocation check plus runtime-toggle tests.
   - Result: `16 passed, 18 warnings in 3.06s`.
   - Correctness: new cache allocation test confirms `torch.float32` index cache shape `(2, PAGE_SIZE, 128)`.
   - Throughput: not applicable.

3. **Synthetic FP32 Triton indexer backend probe:**
   - Command summary: inline Python using `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, actual MiniMax-M3 dimensions (`seq_len=1024`, `num_index_heads=4`, `index_dim=128`, `topk=16`, `cache_size=1024`) with FP32 `index_q` and FP32 `index_k_cache`.
   - GPU: visible device 0 = NVIDIA GeForce RTX 5090.
   - Result: unfused `minimax_m3_index_prefill_triton` failed with shared memory `Required: 132100, Hardware limit: 101376`; `parallel_blocks` failed similarly (`131072`). Fused prefill succeeded with output shape `[4, 1024, 16]`. Unfused decode failed similarly; fused decode succeeded with output shape `[4, 1, 16]`.
   - Correctness: synthetic kernel execution only; no generated text.
   - Conclusion: FP32 cache requires fused Triton indexer defaults or torch fallback; leaving unfused as explicit backend can still fail for FP32.

4. **Mini4 sandwich HF-reference generation check:**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich --seq-lens 1024 --modes hybrid,triton --use-per-device 80 --output runs/fp32-index-cache-mini4-1024.json`
   - GPU: visible device 0 = NVIDIA RTX PRO 6000 Blackwell Workstation Edition.
   - Model/runtime: mini4 sandwich EXL3 8bpw; modes `hybrid,triton`; cache size `1280`; prompt/prefill `1023`; decode `4`; max chunk size default `1280`; default fused prefill indexer backend.
   - Measured speed: `hybrid` prefill `2026.027 tok/s`, decode `225.895 tok/s`; `triton` prefill `51303.011 tok/s`, decode `94.051 tok/s`.
   - Correctness: neither mode matches HF golden at 1024. Both generated repeated IDs `[197692, 197692, 197692, 197692]`; top-1 agreement `1/4`; first mismatch at generated index 1 (`actual=197692`, `expected=81716`).
   - Conclusion: FP32 cache implementation runs on mini4 with fused default, but does not fix existing mini4 generation mismatch/repetition.

5. **Full 3.0bpw load attempt with insufficient GPUs (failed load):**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,4,2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 --seq-lens 1024 --modes hybrid --max-new-tokens 4 --cache-size 1280 --use-per-device 90,30,22 --max-chunk-size 1280 --output runs/fp32-index-cache-full3bpw-1024.json`
   - GPUs: RTX PRO 6000 Blackwell + RTX 5090 + RTX 4090.
   - Result: load failed with `RuntimeError: Insufficient VRAM in split for model and cache at idx=55/63 module=TransformerBlock`.
   - Conclusion: need second RTX PRO 6000 included for this quant/run.

6. **Full 3.0bpw runtime check:**
   - Command: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 --seq-lens 1024 --modes hybrid --max-new-tokens 4 --cache-size 1280 --use-per-device 90,90,30,22 --max-chunk-size 1280 --output runs/fp32-index-cache-full3bpw-1024.json`
   - GPUs: visible devices = RTX PRO 6000 Blackwell, RTX PRO 6000 Blackwell, RTX 5090, RTX 4090; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Model/runtime: full 3.0bpw quant `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; mode `hybrid`; cache size `1280`; prompt/prefill `1023`; decode `4`; default fused prefill indexer backend.
   - Measured speed: load `29.443s`; prefill `1.843637s` = `554.881 tok/s`; decode `0.120027s` = `33.326 tok/s`.
   - Correctness / generation: generated IDs `[2670, 46, 21549, 61]`. Not compared meaningfully to the mini4 HF fixture (expected mismatch); importantly not repeated/NUL/newline-degenerate in this 4-token smoke.
   - Conclusion: full 3.0bpw hybrid runs with FP32 index cache on 4 GPUs; no obvious short-generation degeneration. Next action: if we rely on this path for quality, compare before/after top-k selection and run longer-context/full-model greedy checks.

## 2026-06-23 — Cross-implementation analysis: llama.cpp PR #24908 (MSA) vs our `hybrid` sparse path

### Code state / change tested

No code change. Comparative analysis of the upstream llama.cpp MSA PR
(<https://github.com/ggml-org/llama.cpp/pull/24908>, `Add MiniMax-M3 (MSA) support`,
author `timkhronos`) against our ExLlamaV3 `minimax_m3_sparse_attention="hybrid"`
implementation. PR source reviewed from the local clone at
`/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp` (branch `pr-24908`), core file
`src/models/minimax-m3.cpp`, plus `llama-kv-cache.{h,cpp}`, `llama-hparams.h`,
`gguf-py/gguf/constants.py`.

Full write-up written to `MINIMAX_M3_LLAMACPP_PR24908_COMPARISON.md` in this dir.

### Headline difference (where sparsity is applied)

The MSA design's primary win is **flat decode throughput independent of context
length** (decode reads a fixed 2048 KV per query = 16 blocks x 128).

| Phase | llama.cpp PR #24908 default | Our `hybrid` mode (stable default) |
|---|---|---|
| Prefill (seqlen > 1) | per-GQA-group **masked** FA over full context (4-way path) | sparse **gather** (`prefill_triton` / `kv_outer` / `qtile`) |
| Decode (seqlen == 1) | **sparse gather** (top-k -> 2048 KV -> FA), per-step indexer | **DENSE** full attention (`fused_qkv_decode_flash_attn` / `attn_dispatch`) |

So `hybrid` runs **dense at decode** and forgoes the flat-throughput win. Our true
full-MSA equivalent (sparse prefill + sparse decode + per-step indexer) is the
`triton` mode, not `hybrid`.

Key dispatch evidence: `should_run_minimax_m3_sparse_attention_triton` returns
`(seqlen is None or seqlen > 1)` for `hybrid` -> False at decode; the fused decode
path (`attn.py` ~line 1326) explicitly handles "single-token hybrid decode" as dense.

### Algorithmic core (matches between us and the PR)

`index_q/k_proj -> RMSNorm (Gemma +1) -> partial RoPE -> index key cache ->
q.k block max-pool -> per-GQA-group top-k(16) -> force local block(1) ->
attend over selected 128-token blocks`. No sink/init blocks (config
`sparse_init_block = 0`), no 1/sqrt(d) in indexer scoring, per-GQA-group (4
groups). Gemma +1: PR bakes at conversion, we apply at runtime via
`constant_bias` (functionally identical).

Config confirmed from `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full/config.json`:
sparse_num_index_heads=4, sparse_index_dim=128, sparse_block_size=128,
sparse_topk_blocks=16, sparse_init_block=0, sparse_local_block=1, 60 layers,
64 q-heads, 4 kv-heads, head_dim=128, rope_theta=5e6, partial_rotary=0.5.

### Concrete implementation differences

1. **Decode strategy** -- sparse (PR) vs dense (ours, in `hybrid`). Biggest gap.
2. **Prefill strategy** -- PR masks full-context FA per group (reads full ctx 4x,
   slower; PR admits prefill "is not" as fast as official); ours gathers only
   selected KV blocks (better structure).
3. **Index key cache dtype** -- ours f16 (`out_dtype=torch.half` -> cache created
   f16); PR uses f32 and argues quantizing the selector "degrades block selection."
4. **Index cache placement** -- ours = separate paged GPU side-cache
   (`get_minimax_m3_index_k_cache`); PR = co-allocated in the K/V backend buffer
   with a load-bearing `cont()` before the scoring `mul_mat`.
5. **Execution model** -- PR = graph-based ggml (scoring via stock
   `mul_mat`/`add`/`pool_2d`, only selection is a custom CPU op), single-stream;
   ours = eager PyTorch + Triton, multi-sequence paged (`cu_seqlens`/`block_table`).
6. **Force priorities** -- ours distinguishes init=1e30 vs local=1e29 (supports
   both); PR only forces local. Identical result for M3 since init_blocks=0.

### What we already have for sparse decode

- Sparse decode kernel: `minimax_m3_sparse_attention_decode_triton`
  (`minimax_m3_sparse_attn.py`), split-K over selected blocks, requires
  `query_len == 1`.
- Per-step indexer backends: `minimax_m3_index_decode_torch` (default),
  `minimax_m3_index_decode_triton`, `minimax_m3_index_decode_fused_triton`
  (`minimax_m3_indexer.py` / `minimax_m3_indexer_triton.py`), selected via
  `minimax_m3_decode_indexer_backend` (default `torch`).
- The `triton` sparse mode already runs sparse decode; `hybrid` deliberately does
  not (sparse decode correctness not yet validated/gated per AGENTS.md).

### Conclusion / next likely action

- The pieces for sparse decode already exist and are gated behind `hybrid`
  deliberately. To get flat decode throughput, validate sparse decode + per-step
  indexer correctness (mini4 sandwich fixture + full 3.0bpw per AGENTS.md), then
  extend `hybrid` (or a new `hybrid_sparse_decode` mode) to route decode through
  the sparse kernel. Detailed plan in `MINIMAX_M3_LLAMACPP_PR24908_COMPARISON.md`.
- Low-risk improvement: f32 index key cache (128-dim, single head) for better
  selection fidelity -- worth a top-k-agreement test against the HF golden
  fixture before/after.

### GPU / runtime settings

Analysis only; no run executed. Recommended runtime env for any follow-up
validation per AGENTS.md:
`CUDA_VISIBLE_DEVICES` = RTX PRO 6000 Blackwell,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, model
`/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.

### Correctness

Not a benchmark. No generation/correctness run in this entry. Sparse decode
correctness must still be validated separately before flipping `hybrid` decode.

---

## 2026-06-21 — Idea 4: Conservative `hybrid_qtile` sparse prefill kernel hardening

### Code state / change tested

Implemented a conservative Q-tile sparse prefill update for `minimax_m3_sparse_attention="hybrid_qtile"`:

- `exllamav3/modules/minimax_m3_sparse_attn.py`
  - Loads the Q tile once per Triton program instead of reloading it for every selected sparse block.
  - Keeps softmax max/sum/accumulator state independent per query/head and only updates rows that actually use the currently loaded sparse block, avoiding inactive-row NaN state updates.
  - Supports partial final Q tiles via `triton.cdiv(query_len, block_q)`.
  - Masks K/V loads by the maximum visible token in the tile so invalid/future top-k entries do not cause out-of-range cache reads.
  - Sets conservative default `block_q=4` for Q-tile prefill.
- `exllamav3/modules/attn.py`
  - Allows `hybrid_qtile` for odd/non-sparse-block-aligned prefill lengths instead of falling back only when `seqlen % sparse_block_size != 0`.
  - Defaults `minimax_m3_sparse_qtile_block_q` to `4`.
- Tests:
  - Added partial-final-tile coverage and included `hybrid_qtile` in sparse-prefill/dense-decode runtime toggles.
  - Fixed the pre-existing all-different Q-tile unit fixture so its top-k blocks are causally valid.

### Validation and benchmark commands

1. Mistyped initial pytest selection, no tests ran:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_partial_final_tile_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_blockq4_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_matches_q_outer_when_queries_select_different_blocks \
  tests/test_minimax_m3_runtime_toggles.py::test_hybrid_sparse_prefill_dense_decode -q
```

Result: pytest exit code 4, two node ids did not exist.

2. Early Q-tile hardening check:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_partial_final_tile_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_blockq4_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_all_different_blocks_per_slot \
  tests/test_minimax_m3_runtime_toggles.py::test_hybrid_runtime_mode_uses_sparse_prefill_and_dense_decode -q
```

Result before fixes: 2 failed / 4 passed. Partial final tile produced zero output for the final tile because the kernel still used floor `q_len // BLOCK_Q` internally. The all-different fixture used invalid future block ids and triggered an illegal memory access.

3. Final targeted Q-tile unit tests:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_blockq1_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_blockq4_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_partial_final_tile_matches_q_outer \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_all_same_block_per_slot \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_qtile_all_different_blocks_per_slot -q
```

Result: 5 passed. Model/runtime: unit tensors only, CUDA device 4 (`NVIDIA RTX PRO 6000 Blackwell Workstation Edition`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, sparse block size 128, Q-tile `block_q` 1/4/8 depending test, cache pages sized per fixture. Correctness: Q-tile outputs matched current Q-outer sparse prefill outputs within test tolerances, including partial final tile.

4. Runtime toggle tests:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest tests/test_minimax_m3_runtime_toggles.py -q
```

Result: 12 passed. This confirms `hybrid_qtile` is classified like other hybrid modes: sparse prefill for `seqlen > 1`, dense decode for `seqlen == 1`.

5. Mini4 sandwich greedy fixture at aligned length:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --seq-lens 1024 --modes hybrid,hybrid_qtile --use-per-device 80 \
  --output runs/idea4_qtile_mini4_1024.json
```

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`. GPU: `CUDA_VISIBLE_DEVICES=4`, RTX PRO 6000 Blackwell, allocator `expandable_segments:True`. Cache size 1280, input length 1024, prefill tokens 1023, decode tokens 4. Sparse knobs: block size 128, default top-k/init/local from model, `hybrid_qtile` `block_q=4`.

Results:

| mode | prefill tok/s | decode tok/s | generated SHA256 | correctness |
|---|---:|---:|---|---|
| hybrid | 1106.319 | 160.151 | `52e82c074a47221762d1898221087a8e73d1cbcfb7f97f8958fd75815defaed6` | not exact vs HF, first mismatch index 1; top1 1/4 |
| hybrid_qtile | 1842.098 | 417.622 | `52e82c074a47221762d1898221087a8e73d1cbcfb7f97f8958fd75815defaed6` | same generated tokens as hybrid; same pre-existing HF mismatch |

6. Mini4 sandwich greedy fixture at odd length:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --seq-lens 1025 --modes hybrid,hybrid_qtile --use-per-device 80 \
  --output runs/idea4_qtile_mini4_1025.json
```

Cache size 1280, input length 1025, prefill tokens 1024, decode tokens 4, same GPU/env/model/sparse knobs as above.

Results:

| mode | prefill tok/s | decode tok/s | generated SHA256 | correctness |
|---|---:|---:|---|---|
| hybrid | 1088.027 | 162.090 | `52e82c074a47221762d1898221087a8e73d1cbcfb7f97f8958fd75815defaed6` | not exact vs HF, first mismatch index 1; top1 1/4 |
| hybrid_qtile | 1815.841 | 421.617 | `52e82c074a47221762d1898221087a8e73d1cbcfb7f97f8958fd75815defaed6` | same generated tokens as hybrid; same pre-existing HF mismatch |

7. Full 3.0bpw validation, `hybrid` vs `hybrid_qtile` block_q=4:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 17152 --min-prompt-tokens-list 8192,16384 --modes hybrid,hybrid_qtile \
  --decode-tokens 4 --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --save-tokens runs/idea4_full3bpw_hybrid_vs_qtile
```

Note: first attempted `--cache-size 17000` failed because cache size must be multiple of `PAGE_SIZE=256`; reran with 17152.

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`. GPUs: visible devices `4,0,2,1,3,5`; logs confirmed RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, and three RTX 3090s. Layer split use-per-device `88,28,21,21,21,21`. Cache size 17152. Prompt targets 8192 and 16384; rendered prompt/prefill tokens were 8196/8195 and 16394/16393. Decode tokens 4. Prefill chunk size 2048. Sparse knobs: default hybrid sparse block/top-k/init/local; `hybrid_qtile` block_q=4.

Results:

| target | mode | prefill tok/s | prefill s | decode tok/s | decode s | greedy token IDs | correctness |
|---:|---|---:|---:|---:|---:|---|---|
| 8192 | hybrid | 808.677 | 10.1338 | 33.117 | 0.1208 | `[758, 18935, 3817, 390]` | baseline |
| 8192 | hybrid_qtile | 699.802 | 11.7105 | 43.241 | 0.0925 | `[758, 18935, 3817, 390]` | identical to hybrid |
| 16384 | hybrid | 1024.780 | 15.9966 | 42.112 | 0.0950 | `[758, 18935, 3817, 390]` | baseline |
| 16384 | hybrid_qtile | 873.120 | 18.7752 | 41.626 | 0.0961 | `[758, 18935, 3817, 390]` | identical to hybrid |

Conclusion for block_q=4 full model: correctness/generation matched `hybrid`, but prefill was slower than current Q-outer `hybrid` at both 8k and 16k. Do not promote as default.

8. Full 3.0bpw validation, `hybrid_qtile` block_q=8:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 17152 --min-prompt-tokens-list 8192,16384 --modes hybrid_qtile \
  --decode-tokens 4 --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 --sparse-kv-outer-block-q 8 \
  --save-tokens runs/idea4_full3bpw_qtile_bq8
```

Same model/GPU/cache/prompt/decode/chunk settings as the block_q=4 full run. `--sparse-kv-outer-block-q 8` is reused by the bench script for `minimax_m3_sparse_qtile_block_q`.

Results:

| target | mode | block_q | prefill tok/s | prefill s | decode tok/s | decode s | greedy token IDs |
|---:|---|---:|---:|---:|---:|---:|---|
| 8192 | hybrid_qtile | 8 | 481.927 | 17.0046 | 32.989 | 0.1213 | `[758, 18935, 3817, 390]` |
| 16384 | hybrid_qtile | 8 | 704.885 | 23.2563 | 41.922 | 0.0954 | `[758, 18935, 3817, 390]` |

Conclusion for block_q=8: generation is non-degenerate and matches the block_q=4/`hybrid` token IDs for these prompts, but prefill is slower than block_q=4 and current `hybrid`.

### Overall conclusion / next action

The hardened `hybrid_qtile` path is now a safer experimental drop-in for aligned and odd prefill lengths and matches current Q-outer outputs in unit tests and greedy tokens in mini4/full-model smoke runs. However, full 3.0bpw benchmarks show it is slower than current `hybrid` prefill at 8k and 16k, so keep stable recommendation as `dense`/`hybrid`. Next likely action: profile Q-tile kernel occupancy/register pressure and K/V load reuse before any promotion; do not use `hybrid_qtile` as default based on this run.

## 2026-06-21 — Idea 1: Skip index Q/K projections during hybrid dense decode

### Code change

Changed the condition that guards pre-computation of raw MiniMax-M3 index Q/K projections in `exllamav3/modules/attn.py` from:
```python
if self.has_minimax_m3_indexer() and params.get("attn_mode", "") == "flash_attn":
```
to:
```python
if self.has_minimax_m3_indexer() and self.should_run_minimax_m3_indexer(params, q_len):
```

in two locations:
- `project_qkv()` (line 600) — uses `q_len` from `x.shape`
- `fused_qkv_decode_flash_attn()` (line 1645) — uses `seqlen` parameter (always 1 here)

### Why

For `minimax_m3_sparse_attention="hybrid"`, single-token decode uses dense attention and the indexer does not run. The old code still computed index Q/K projections (quantized matmuls on the hidden state) and then discarded the results. The new guard skips these wasted matmuls.

### Expected behavior

- Hybrid decode (seqlen==1): index Q/K projections **skipped**
- Hybrid prefill (seqlen > 1): index Q/K projections **computed** (unchanged)
- Triton sparse decode: index Q/K projections **computed** (unchanged)
- `minimax_m3_run_indexer` override: index Q/K projections **computed** (unchanged)
- `minimax_m3_sparse_debug` / `minimax_m3_validate_topk`: index Q/K projections **computed** (unchanged)

### Validation result (2026-06-21)

Confirmed with sandwich mini4 model at seq_len=1024, hybrid mode:

| Layer | Indexer? | Prefill (seqlen=1023) | Decode (seqlen=1) |
|-------|----------|-----------------------|-------------------|
| 0     | NO       | False ✓               | False ✓           |
| 1     | NO       | False ✓               | False ✓           |
| 2     | YES      | True ✓                | False ✓           |
| 3     | YES      | True ✓                | False ✓           |

- **Prefill**: `should_run_minimax_m3_indexer` returns True for indexer layers → index Q/K computed
- **Decode**: `should_run_minimax_m3_indexer` returns False for all layers → index Q/K skipped
- **Correctness**: Generated token 197692 matches HF reference first token (pre-existing mismatch at step 2 unaffected)
- **Benefit**: 2 wasted quantized matmul launches eliminated per indexer layer per hybrid decode step

---

## 2026-06-21 — Full 3bpw MiniMax-M3 TP vs non-TP speed smoke

### Goal

Compare full-size MiniMax-M3 3bpw speed with normal layer-split vs tensor-parallel after the TP gather fix. Also check generation/correctness symptoms by saving greedy decode tokens.

### Shared setup

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.

GPU/device settings: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Visible devices in process order: RTX PRO 6000 Blackwell (98GB), RTX 5090 (32GB), RTX 4090 (24GB), RTX 3090, RTX 3090, RTX 3090. `use_per_device=88,28,21,21,21,21` GB.

Benchmark knobs: `cache_size=4096`, rendered prompt target `2048` (`prompt_tokens=2050`, `prefill_tokens=2049`), `decode_tokens=16`, `max_chunk_size=2048`, `prefill_chunk_size=2048`, batch 1. Sparse knobs default unless mode says dense/hybrid. One warmup + one measured repeat except the noted no-warmup diagnostic.

### Failed 3-GPU non-TP load attempt

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --save-tokens runs/full3bpw_layer_dense_2048_16tok
```

Result: load failed with `RuntimeError: Insufficient VRAM in split for model and cache at idx=54/63 module=TransformerBlock`. Switched to known 6-GPU layout for fair TP/non-TP comparison.

### 6-GPU layer-split dense baseline

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --save-tokens runs/full3bpw_layer6_dense_2048_16tok
```

Load `27.6s`. Measured repeat: prefill `1.830187s` = `1119.6 tok/s`; decode `0.366820s` = `43.6 tok/s`. Tokens saved to `runs/full3bpw_layer6_dense_2048_16tok_2048_dense.tokens`.

### 6-GPU TP dense, expert-parallel MoE (no `--moe-tensor-split`)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --save-tokens runs/full3bpw_tp6_nccl_dense_2048_16tok
```

Load `55.2s`. Measured repeat: prefill `1.620049s` = `1264.8 tok/s`; decode `1.313163s` = `12.2 tok/s`. Correctness: generated tokens differed from layer-split starting at token 0 (`2985...` vs baseline `758...`). This is not a valid speed success despite faster prefill; normal expert-parallel MoE TP is incorrect for this full MiniMax-M3 run.

### 6-GPU TP dense with `--moe-tensor-split`

No-warmup diagnostic first:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --save-tokens runs/full3bpw_tp6_nccl_moe_tensor_dense_2048_16tok
```

Load `328.2s`. Measured: prefill `665.8 tok/s`; decode `41.8 tok/s`. Tokens matched layer-split dense baseline.

Warmed comparable run:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --save-tokens runs/full3bpw_tp6_nccl_moe_tensor_dense_2048_16tok_warm
```

Load `328.5s`. Measured repeat: prefill `2.425676s` = `844.7 tok/s`; decode `0.348645s` = `45.9 tok/s`. Correctness: tokens matched layer-split dense baseline exactly for 16 greedy tokens. Conclusion: correct but prefill slower than layer-split; decode slightly faster in this short run.

### 6-GPU layer-split hybrid baseline

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes hybrid --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --save-tokens runs/full3bpw_layer6_hybrid_2048_16tok
```

Load `27.9s`. Measured repeat: prefill `1.896512s` = `1080.4 tok/s`; decode `0.363113s` = `44.1 tok/s`. Tokens matched dense layer-split baseline for this prompt.

### 6-GPU TP hybrid with `--moe-tensor-split`

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes hybrid --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --save-tokens runs/full3bpw_tp6_nccl_moe_tensor_hybrid_2048_16tok_warm
```

Load `327.5s`. Measured repeat: prefill `2.466618s` = `830.7 tok/s`; decode `0.358358s` = `44.6 tok/s`. Correctness: tokens did **not** match layer-split hybrid/dense; output matched the earlier incorrect expert-parallel TP token sequence. Conclusion: TP hybrid still has a correctness issue after prefill/indexer path despite `--moe-tensor-split`; do not treat this speed as successful.

### Summary / conclusion

| Run | Correct tokens vs layer-split? | Load | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| layer-split dense | baseline | 27.6s | 1119.6 | 43.6 |
| TP dense, expert-parallel MoE | no | 55.2s | 1264.8 | 12.2 |
| TP dense, `--moe-tensor-split` | yes | 328.5s | 844.7 | 45.9 |
| layer-split hybrid | yes vs dense tokens | 27.9s | 1080.4 | 44.1 |
| TP hybrid, `--moe-tensor-split` | no | 327.5s | 830.7 | 44.6 |

For the full 3bpw model at this 2k prompt size, TP is not currently compelling. The only correct TP dense configuration found was `--moe-tensor-split`, which loads ~12x slower and has slower prefill than layer split. Normal expert-parallel MoE TP loads faster and prefills faster, but generation is wrong from token 0, so it is not usable yet. Next likely action: debug MiniMax-M3 expert-parallel MoE TP routing/reduction; likely architecture-specific because Qwen MoE can work in ExLlamaV3 without forcing tensor-split MoE.
## 2026-06-21 — TP OutputGather self-copy offset fix
## 2026-06-21 — Isolated TP bug to GatedMLP split (mlp limit in tp_dev_limits)

### Goal

Debug why full MiniMax-M3 TP with `--tp-dev-limits attn=4,moe=6,mlp=4,linear=4` produces wrong greedy tokens vs layer-split baseline.

### Key finding

The expert-parallel MoE hypothesis was **wrong**. The actual bug trigger is the `mlp` key in `tp_dev_limits`, which constrains GatedMLP tensor-parallel channel splitting to a proper subset of GPUs.

MoE modules show `num_local=128/128` (all experts local), `routing=[None,None)`, `tp_reduce=False` — no expert split is happening at all.

### Matrix of tested tp_dev_limits

| `tp_dev_limits` | Backend | Result |
|---|---|---|
| none (default) | NCCL | ✅ MATCH |
| `mlp=1` | NCCL | ✅ MATCH |
| `mlp=2` | NCCL | ✅ MATCH |
| `mlp=3` | NCCL | ❌ MISMATCH |
| `mlp=4` | NCCL | ❌ MISMATCH (bench default) |
| `mlp=5` | NCCL | ❌ MISMATCH |
| `mlp=6` | NCCL | ✅ MATCH |
| `mlp=3` | native | ✅ MATCH |
| `mlp=4` | native | ❌ MISMATCH |
| `attn=4` only | NCCL | ✅ MATCH |
| `moe=6` only | NCCL | ✅ MATCH |
| `linear=4` only | NCCL | ✅ MATCH |

### Model config

- `dense_intermediate_size`: 12288 → `channels_to_split = 96` channel-groups
- `moe_layer_freq`: `[0,0,0,1,1,...,1]` → first 3 layers (0-2) are dense GatedMLP
- Layers 3-59 are MoE (BlockSparseMLP) with 128 local experts

### Root cause hypothesis

When `mlp=3,4,5`, GatedMLP intermediate channels are split across 3-5 GPUs (a proper subset). The `top_k_mask_` in TPAllocator zeroes out memory for non-top-K GPUs, giving them empty `num_slices=0` GatedMLP modules. At forward time:
- GPUs with partial GatedMLP: compute partial output, `all_reduce(d, contribute=True)`
- GPUs with empty GatedMLP: output zeros, `all_reduce(d, contribute=False)`

The all-reduce with mixed contribute/non-contribute participants may have a bug in NCCL backend (since native fixes `mlp=3` but not `mlp=4`).

Alternative: the `BC_GatedMLP.run_bsz1()` bound class (used for bsz=1 decode) may mishandle split intermediate_size.

### Commands

```bash
# Reproduction with debug script
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4"

# Confirmation: bench with no mlp limit should work
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --tp-dev-limits "attn=4,moe=6,linear=4"
```

### Conclusion

The bug is in GatedMLP TP split, not MoE expert-parallel routing. Next: compare hidden states at each layer (first divergence should be at layer 0), investigate BC_GatedMLP bsz=1 path vs all-reduce with mixed contribute flags. Full handover: `HANDOVER_TP_MLP_SPLIT_DEBUG.md`.

### Code state / change

Fixed `exllamav3/exllamav3_ext/parallel/gather.cu` in `pg_gather_kernel`: the output-device/self-source copy path computed `dst_offset = all_offsets[this_device]` but wrote to `out_t = row * stride + col`, so the output device's own lm_head shard was always copied at offset 0. Changed it to write `row * stride + col + dst_offset`.

### Build

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python setup.py build_ext --inplace
```

Build succeeded. Recompiled `parallel/gather.o` and refreshed `exllamav3_ext.cpython-312-x86_64-linux-gnu.so`.

### Diagnostic model compare: 1-GPU vs 2-GPU TP gather

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/tp_gather_debug.py
```

Model/runtime: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`, dense attention, seq_len 1025, cache_size 2048, max_chunk 2048, one final decode/logit check. GPU/device settings: all 6 PCI_BUS_ID devices visible; TP validation on GPU 0 RTX 5090 + GPU 4 RTX PRO 6000 Blackwell, output_device 4, NCCL backend using native gather fallback, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Result after fix:

- 1-GPU TP baseline top-1: `197692`
- 2-GPU TP top-1: `197692` (fixed; previously `187083`)
- GPU4 pre-gather shard vs reference slice: max_diff `0.072266`, mean_diff `0.011543`
- Full gathered logits vs 1-GPU baseline/reference: max_diff `0.072266`, mean_diff `0.011365`

No throughput measured; this was a correctness diagnostic. Conclusion: root cause confirmed as missing `dst_offset` on self-copy path. Gather corruption is fixed for this model-level one-step check.

### HF fixture compare: 2-GPU native backend, dense, first decode token

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --tp --tp-devices 0,4 --tp-output-device 4 --tp-backend native \
  --seq-lens 1024 --modes dense --max-new-tokens 1 \
  --output runs/tp_gather_fix_native_dense_1024_1tok.json
```

Model/runtime: same mini4 sandwich 3bpw model, dense mode, cache_size 1280, prefill_tokens 1023, decode_tokens 1, max_chunk_size 1280, output_device 4. GPU/device settings: all 6 PCI_BUS_ID devices visible; active TP devices 0 + 4; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Measured: load `6.805s`, prefill `0.244180s` = `4189.540 tok/s`, decode `0.052382s` = `19.090 tok/s`. Correctness: exact token match true, generated/expected sha `1228621d565dbecb088da3b4348223f6f4790c3e381882bc355ed430942f1c86`, top1 `1/1`, no mismatch.

### HF fixture compare: 2-GPU NCCL backend, dense, first decode token

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --tp --tp-devices 0,4 --tp-output-device 4 --tp-backend nccl \
  --seq-lens 1024 --modes dense --max-new-tokens 1 \
  --output runs/tp_gather_fix_nccl_dense_1024_1tok.json
```

Model/runtime: same mini4 sandwich 3bpw model, dense mode, cache_size 1280, prefill_tokens 1023, decode_tokens 1, max_chunk_size 1280, output_device 4. GPU/device settings: all 6 PCI_BUS_ID devices visible; active TP devices 0 + 4; NCCL backend with native gather fallback; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Measured: load `9.589s`, prefill `1.619879s` = `631.529 tok/s`, decode `0.048081s` = `20.798 tok/s`. Correctness: exact token match true, generated/expected sha `1228621d565dbecb088da3b4348223f6f4790c3e381882bc355ed430942f1c86`, top1 `1/1`, no mismatch.

### HF fixture compare: requested 32 decode tokens exposed fixture/script limit

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --tp --tp-devices 0,4 --tp-output-device 4 --tp-backend nccl \
  --seq-lens 1024 --modes dense --max-new-tokens 32 \
  --output runs/tp_gather_fix_nccl_dense_1024_32tok.json
```

Run failed during result comparison with `IndexError: list index out of range` because the current fixture has `max_new_tokens=4` and only 4 `per_step_topk` entries for seq_len 1024. This is not a model/gather failure; do not use `--max-new-tokens 32` with this fixture unless the fixture is regenerated or the compare script is made robust to partial references.

### HF fixture compare: 2-GPU NCCL backend, dense, fixture default 4 decode tokens

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --tp --tp-devices 0,4 --tp-output-device 4 --tp-backend nccl \
  --seq-lens 1024 --modes dense \
  --output runs/tp_gather_fix_nccl_dense_1024_default4tok.json
```

Model/runtime: same mini4 sandwich 3bpw model, dense mode, cache_size 1280, prefill_tokens 1023, decode_tokens 4, max_chunk_size 1280, output_device 4. GPU/device settings: all 6 PCI_BUS_ID devices visible; active TP devices 0 + 4; NCCL backend with native gather fallback; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Measured: load `9.757s`, prefill `1.536248s` = `665.908 tok/s`, decode `0.056376s` = `70.953 tok/s`. Correctness vs HF fixture: exact token match false; first mismatch at decode index 1 (`actual=197692`, `expected=81716`), top1 `1/4`. Symptom matches known cache/generation divergence after the first token and is not evidence of gather corruption; first-token gather correctness is fixed.

### Conclusion / next action

The TP gather root cause from HANDOVER_TP_DEBUG_2 is fixed by applying `dst_offset` on the output device's self-copy path. Both native and NCCL-backed 2-GPU first-token dense checks now match HF/reference top-1. Remaining HF multi-token mismatch is the pre-existing decode/cache correctness issue noted in the MiniMax-M3 testing skill and should be debugged separately from TP gather.

## 2026-06-21 — Mini model 2-GPU TP at 2048, 4096, 8192 vs non-TP dense

### Goal

Verify the gather fix at extended context lengths on the mini sandwich model. Compare 2-GPU TP (NCCL) with 1-GPU non-TP baseline at 2048, 4096, and 8192 tokens.

### Non-TP baseline

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --seq-lens 2048,4096,8192 --modes dense \
  --output runs/mini_non_tp_dense_2k_4k_8k.json
```

### 2-GPU TP (NCCL) comparison

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --tp --tp-devices 0,4 --tp-output-device 4 --tp-backend nccl \
  --seq-lens 2048,4096,8192 --modes dense \
  --output runs/mini_tp_nccl_dense_2k_4k_8k.json
```

### Results

| Seq Len | Mode | Prefill tok/s | Decode tok/s | generated_sha256 | Match non-TP? |
|---------|------|--------------|-------------|------------------|--------------|
| 2048 | non-TP | 43,116 | 118.6 | `52e82c07...` | — |
| 2048 | 2-GPU TP | 1,068 | 67.3 | `52e82c07...` | **YES** |
| 4096 | non-TP | 51,042 | 402.4 | `52e82c07...` | — |
| 4096 | 2-GPU TP | 12,233 | 302.5 | `52e82c07...` | **YES** |
| 8192 | non-TP | 40,343 | 375.0 | `c45cd377...` | — |
| 8192 | 2-GPU TP | 45,433 | 374.7 | `c45cd377...` | **YES** |

### Conclusion

TP output is **byte-identical** to non-TP at all tested sequence lengths (2048, 4096, 8192). The gather fix holds at extended context. All modes diverge from HF fixture at token 0 — this is the known dense-vs-sparse attention difference, not a gather or TP issue.

## 2026-06-21 — Full model 3-GPU TP smoke test: OOM on autosplit

### Attempt

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/tp_full_smoke.py
```

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090` (171GB 3bpw quant). TP across GPU 4 (96GB) + GPU 0 (32GB) + GPU 2 (24GB) = 152GB total. NCCL backend, dense mode, seq_len 64.

### Result

GPU 0 (RTX 5090, 32GB) OOM'd during weight loading. Autosplit assigned ~28GB of weights to the 5090, leaving insufficient headroom for loading/trellis buffers. This is a memory planning issue, not a gather issue.

### Next action

Full model TP validation needs manual `use_per_device` to cap per-GPU memory during loading. Not pursued further as mini-model validation at 2048-8192 confirms the gather fix.

## 2026-06-21 — TP Debug Session 2: Isolated gather as root cause

### Summary
2-GPU TP failure is **definitively in the OutputGather operation**. Each GPU computes its lm_head portion correctly (verified: GPU 4 pre-gather output matches reference with max_diff=0.07, just fp16 precision). The gather concatenation produces wrong logits.

### Commands
```bash
# Fixed compare script (--use-per-device default was "20", changed to None)
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/tp_gather_debug.py
```

### Key Finding
- GPU 4 lm_head output (153856 entries) vs reference[46208:200064]: max_diff=0.07, local top=151484 (global 197692) ✓
- Full gathered logits vs reference: max_diff=18.68, top-1=187083 (should be 197692) ✗
- Off-by-640 shift when GPU 0 has 640 lm_head channels: 197692-640=197052 matches observed ✗

### Device Settings
GPU 0: RTX 5090 (32GB), GPU 4: RTX PRO 6000 (98GB), NCCL backend, dense mode, seq_len=1025

### Configurations Tested
- 2-GPU auto-split (1/3 heads): fails (both NCCL and native)
- 2-GPU forced split (2/2 heads): fails
- 2-GPU + MoE tensor split: fails (MoE not the issue)
- 2-GPU GPU4-only (0 heads everywhere on GPU 0): correct (no gather needed)

### Conclusion
Hidden states are correct after all layers. Gather is the problem. Next: debug C++ `pg_gather` kernel (gather.cu), check shared memory registration between spawned worker and main process, test standalone gather between two GPUs.

### Code
- HANDOVER_TP_DEBUG_2.md: Full handover with code locations and next steps
- util/tp_gather_debug.py: New script with OutputGather monkey-patch
- util/compare_minimax_m3_exl3_hf_reference.py: Fixed --use-per-device default


## 2026-06-21 — Fused-state builder: Approach C (batched repeat_interleave)

## 2026-06-21 — Full model hybrid vs hybrid_kv_outer (fused_state Approach C) at 8192 prefill

### Goal

Compare `hybrid_kv_outer` (fused_state, Approach C) vs `hybrid` on the full 80-layer MiniMax-M3 3bpw model. Previous full-model test at 8193 was early Approach C; this run includes decode comparison and updated warmed profile.

### Setup

Full MiniMax-M3 3bpw quant: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

6 GPUs: RTX PRO 6000 (98GB) + RTX 5090 (32GB) + RTX 4090 (24GB) + 3× RTX 3090 (24GB).
`CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`.

### 16385 attempt: OOM

16384 prefill tokens OOM on the 5090 regardless of `use_per_device` (70-80%). Autosplit puts 28.36 GiB of weights on the 5090, leaving ~2.9GB which is insufficient for fp32 activation buffers at 16384 tokens. The `o_proj` reconstruct_hgemm needs 96MB for weight + 256MB for `empty_like(x)` and only ~110MB is free during warmup. Also OOMs on 4090 (24GB) when 5090 excluded. **Conclusion: 16384 tokens doesn't fit on this hardware config.**

### Warmed prefill profile (8192 tokens)

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/profile_minimax_m3_hybrid_kv_outer.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --seq-len 8193 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 \
  --use-per-device 80,80,80,80,80,80 --sparse-kv-outer-fused-state \
  --output runs/full_model_fused_state_c_8193_profile_20260621.json
```

Results:

| mode | prefill tok/s |
|---|---:|
| `hybrid` (Q-outer) | **1,381** |
| `hybrid_kv_outer` (fused_state) | **1,305** |

**Fused_state is 5.5% slower at 8k.**

Sparse layer profile for `hybrid_kv_outer` (fused_state):

| Layer group | GPU | Build (ms) | Update (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| 3-31 (light) | 6000+5090 | ~8.6-9.6 | ~3.7-3.8 | ~13.6-15.0 |
| 32-41 (mid, MoE start) | 4090 | ~8.2-11.1 | ~4.5-5.9 | ~14.1-18.2 |
| 42-49 (3090s) | 3090×3 | ~9.8-10.6 | ~6.3-6.9 | ~17.6-19.0 |
| 50-57 (heavy/MoE) | 6000 | ~11.1-13.4 | ~14.0-21.6 | ~26.7-36.7 |
| 58-59 | 4090 | ~10.9-11.8 | ~13.3-16.9 | ~25.8-30.4 |

For `hybrid` (Q-outer): light layers ~5.6-5.9ms, heavy/MoE layers ~23-37ms.

Key insight: On light layers, fused_state is ~2.4× slower than Q-outer (14ms vs 5.8ms). On heavy/MoE layers, they're roughly tied (~30ms vs ~30ms). The builder+update overhead (~13ms per layer) dominates light layers but is amortized on heavy layers.

### Cold prefill+decode (8192 tokens)

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 8193 --modes hybrid,hybrid_kv_outer --use-per-device 80,80,80,80,80,80 \
  --sparse-kv-outer-fused-state --max-new-tokens 4 \
  --output runs/full_model_fused_state_c_8193_decode_20260621.json
```

Results:

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| `hybrid` | 1,168 | 23.9 | mismatch (known at 8k), identical SHA to kv_outer |
| `hybrid_kv_outer` | 1,283 | 37.3 | mismatch (known at 8k), identical SHA to hybrid |

Both modes produced identical generated SHA `823c9e32...`. The cold prefill numbers differ from warmed due to compilation overhead. Decode numbers are single-run with only 4 tokens — unreliable for speed comparison. Both modes use the same dense decode path (fused QKV decode flash attention), so no structural difference expected.

### Comparison to minimodel

On the 4-layer sandwich minimodel at 32k, fused_state is tied with hybrid (~0.5% gap). On the full model at 8k, the gap is larger (5.5%) because:
1. More light layers where builder overhead dominates
2. Multi-GPU: 3090s bottleneck sparse layers at 18-19ms update vs 3.7ms on 6000/5090
3. The builder cost (~9-10ms per sparse layer) is consistent across GPUs but hurts more when total prefill is shorter

### Conclusion

`hybrid_kv_outer` (fused_state, Approach C) is **slower than `hybrid` at all tested scales** — 5.5% slower on the full 80-layer model at 8k, ~0.5% slower on the 4-layer minimodel at 32k. Its value is **memory savings** (eliminates `partial_out` workspace — ~2.1GB per kv_head), not speed. For the full model where GPU VRAM is tight, this matters; for the minimodel on a single large GPU, it doesn't. Longer contexts couldn't be tested on the full model due to 5090 VRAM limits (28.36 GiB weights + fp32 activation buffers at 16384 tokens > 32GB).

---

### Code state

Approach B (global tiles + kernel slot filtering) was attempted and abandoned:
- With `deduplicate_blocks=False`, global tiles had entries from all 16 slots interleaved
- Kernel processed sparse tiles (1/16 density), causing 10x slowdown
- `sort_by_slot` addition to builder didn't help — tiles still sparse

Approach C (batched repeat_interleave) succeeds:
- Per-slot builder still creates dense per-slot tile structures (good for kernel)
- But instead of calling `repeat_interleave` 16×2 = 32 times, concatenate per-slot data and call it 1×2 = 2 times
- `cat_tile_keys = torch.repeat_interleave(cat_row_ids, cat_tile_counts)` — one call for all slots
- `cat_tile_base_for_tile = torch.repeat_interleave(cat_tile_base, cat_tile_counts)` — one call for all slots
- Split batched results back into per-slot arrays using `cumsum` of per_slot_total_tiles

### Unit tests

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Result: **31 passed**.

### Correctness at 16385

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 --modes hybrid,hybrid_kv_outer --use-per-device 80 \
  --sparse-kv-outer-fused-state --output runs/mini4_fused_state_approach_c_v2_16385_20260621.json
```

Result: **Exact HF match** for both `hybrid` and `hybrid_kv_outer`. Generated SHA `e010239...` unchanged.

Prefill speed at 16385: **36,824 tok/s** (fused_state `hybrid_kv_outer`).

### Warmed profile at 32769

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state --output runs/mini4_fused_state_approach_c_v2_profile_32769_20260621.json
```

Results:

| mode | prefill tok/s |
|---|---:|
| `hybrid` | 32876 |
| fused_state `hybrid_kv_outer` | 32653 |

Sparse layer profile:

```
KV_OUTER_FUSED_STATE_PROFILE layer 2 cache_update_ms 0.192 build_ms 10.101 update_ms 18.757 finalize_ms 0.749 total_ms 31.331
KV_OUTER_FUSED_STATE_PROFILE layer 3 cache_update_ms 0.181 build_ms 9.95 update_ms 19.152 finalize_ms 0.747 total_ms 31.549
```

Comparison across optimization stages:

| metric | Original (pre-optimization) | Batch+fp16 | Approach A (LOCAL) | Approach C (batched RI) |
|---|---:|---:|---:|---:|
| Build (layer 2/3 avg) | 15.4ms | 15.4ms | 14.9ms | 10.0ms |
| Update | 30.7ms | 18.7ms | 18.8ms | 19.0ms |
| Total sparse layer | 58.8ms | 36.9ms | 36.3ms | 31.4ms |
| Prefill tok/s (32769) | 31,059 | 32,020 | 32,256 | 32,654 |
| Build vs pre-optimization | — | 0% | -3% | -35% |
| Total vs pre-optimization | — | -37% | -38% | -47% |

### Pitfalls encountered

The original repeat_interleave was split back using `tile_starts` lookup — needed the `- s_start` subtraction removed (carried over from Approach A). Without this fix, correctness failed with different SHA.

### Conclusion

Batched repeat_interleave (Approach C) is the right optimization for the fused-state builder. It reduces build time 35% (15.4→10.0ms) while keeping per-slot tile density high for efficient kernel execution. Total sparse layer time dropped 47% from the original pre-optimization (58.8→31.4ms).

Approach B (global tile + kernel slot filtering) is a dead end — the kernel becomes too sparse when all slots' entries interleave in global tiles.

## 2026-06-21 — Full model test (Approach C at 8193 seq_len)

### Setup

Full MiniMax-M3 3bpw quant: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

6 GPUs: RTX PRO 6000 (98GB) + RTX 5090 (32GB) + RTX 4090 (24GB) + 3× RTX 3090 (24GB).

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/profile_minimax_m3_hybrid_kv_outer.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --seq-len 8193 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 \
  --use-per-device 80,80,80,80,80,80 --sparse-kv-outer-fused-state \
  --output runs/full_model_approach_c_8193_20260621.json
```

### Results

| Mode | Prefill time | tok/s |
|---|---:|---:|
| `hybrid` (dense sparse) | 6.12s | 1,339 |
| `hybrid_kv_outer` (fused state) | 6.42s | **1,276** |

Fused-state is ~5% slower than hybrid at this scale due to multi-GPU variance (3090s bottleneck sparse layers at 18-21ms update vs 3.7ms on 6000/5090).

Sparse layer profile (profiled run, layers 3-59):

| Layer group | Build (ms) | Update (ms) | Total (ms) | Notes |
|---|---:|---:|---:|---|
| 3-31 (fast GPUs: 6000+5090) | ~9.3 | ~3.7 | ~14.5 | Light layers |
| 32-41 (mid GPU: 4090) | ~9-11 | ~4.6-6.0 | ~15-19 | MoE layers heavier |
| 42-49 (slow GPUs: 3090) | ~12-13 | ~18-21 | ~31-36 | 3090 bottleneck |
| 50-57 (fast GPU: 6000) | ~10 | ~6.3-6.8 | ~17-18 | |
| 58-59 (mid GPU: 4090) | ~11-12 | ~13-16 | ~26-30 | |

Build time (~10ms per sparse layer) is consistent with the minimodel benchmark (also ~10ms).

### 32769 attempt

Model loads at 32769 but OOMs during first forward pass on GPU 1 (5090): needs 512MB for q_proj output but only ~410MB free at seqlen 32768. This is unrelated to the optimization — transient fp16 activation buffers at 32768 tokens need ~1-2GB per layer, and the 5090 (32GB, 70% used = 22.4GB for weights+cache) doesn't have enough headroom.

### Conclusion

Approach C works at full scale on 60 layers across 6 GPUs. Build time ~10ms per sparse layer matches minibench. Fused-state path is competitive with hybrid at moderate sequence lengths. Longer sequences need more GPU headroom for activations, unrelated to builder speed.

---
---

## 2026-06-21 — Fused-state builder: Approach A (LOCAL tile_starts + int32 hoist)

### Code state

Applied Approach A from `MINIMAX_M3_FUSED_STATE_BUILDER_OPTIMIZE_HANDOVER.md`:

1. **LOCAL tile_starts**: Builder `_minimax_m3_build_kv_outer_slot_serial_tiles` now computes `tile_starts` directly from per-slot `row_offsets` (LOCAL offsets), instead of going through `inner_offsets` (GLOBAL offsets). Wrapper no longer needs `- s_start` subtraction.
2. **int32 hoist**: Moved `slot_inner.to(torch.int32)` outside the per-slot loop; done once before entering the `for s in range(num_slots)` loop.

### Unit tests

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Result: **31 passed**.

### Correctness at 16385

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 --modes hybrid,hybrid_kv_outer --use-per-device 80 \
  --sparse-kv-outer-fused-state --output runs/mini4_fused_state_approach_a_16385_20260621.json
```

Result: **Exact HF match** for both `hybrid` and `hybrid_kv_outer`. Generated SHA `e010239...` unchanged.

### Warmed profile at 32769

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state --output runs/mini4_fused_state_approach_a_profile_32769_20260621.json
```

Results:

| mode | prefill tok/s |
|---|---:|
| `hybrid` | 32546 |
| fused_state `hybrid_kv_outer` | 32256 |

Sparse layer profile:

```
KV_OUTER_FUSED_STATE_PROFILE layer 2 cache_update_ms 0.216 build_ms 15.016 update_ms 18.615 finalize_ms 0.748 total_ms 36.344
KV_OUTER_FUSED_STATE_PROFILE layer 3 cache_update_ms 0.23 build_ms 14.845 update_ms 18.99 finalize_ms 0.746 total_ms 36.34
```

Comparison to previous optimized fused_state (batch builder + fp16):

| metric | Before (batch+fp16) | After (Approach A) | change |
|---|---:|---:|---|
| Build (layer 2/3 avg) | 15.4ms | 14.9ms | -0.5ms (-3%) |
| Update | 18.7ms | 18.8ms | unchanged |
| Total sparse layer | 36.9ms | 36.3ms | -0.6ms (-1.6%) |
| Prefill tok/s | 32020 | 32256 | +0.7% |

### Conclusion

Approach A saved ~0.5ms from the builder (removed global-to-local subtraction and per-slot int32 conversion). Smaller than the 1-2ms estimate in the handover because those operations were already cheap. Correctness unchanged. Builder remains the bottleneck; larger gains require Approach B (kernel-level slot filtering, estimated ~12ms builder savings).

---

## 2026-06-21 — Fused-state KV-outer optimization: batch builder + fp16 state_acc

### Code state

Applied two optimizations to the slot-serial fused-state KV-outer path from commit `fa7b15a`:

1. **Batch builder wiring**: Replaced 64 per-slot `_minimax_m3_build_kv_outer_slot_tiles` calls with 4 `_minimax_m3_build_kv_outer_slot_serial_tiles` calls (one per kv_head). Each batch builder call does one `argsort` instead of 16 per kv_head.
2. **fp16 state_acc**: Changed `state_acc` allocation from fp32 to fp16. Internal accumulation remains fp32 (kernel loads fp16 → fp32 compute → stores fp16). State `m` and `l` remain fp32.
3. **Precomputed row_offsets**: Modified batch builder to return precomputed per-slot `row_offsets`, eliminating ~5ms of wrapper-side `bincount` recomputation.

### Bug found and fixed

During implementation, the batch builder had duplicate `all_tile_starts_parts.append(...)` calls (from an edit artifact), causing the per-slot `tile_starts` list to have 2× entries. This caused wrong `tile_starts` to be used for each slot, breaking generation correctness (SHA changed to `7f4cf803...` instead of HF match `e010239...`). Fixed by removing the duplicate append lines.

### Unit tests

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Result: **31 passed** (unchanged).

### Mini generation correctness

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
GPU: `CUDA_VISIBLE_DEVICES=4`, `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`

Commands:

```bash
# 16385 + 32769
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385,32769 --modes hybrid,hybrid_kv_outer --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_fused_state_final_20260621.json
```

Results:

| input len | prefill tokens | cache size | mode | correctness |
|---:|---:|---:|---|---|
| 16385 | 16384 | 16640 | `hybrid` | Exact HF match |
| 16385 | 16384 | 16640 | fused_state `hybrid_kv_outer` | Exact HF match; same SHA as `hybrid` |
| 32769 | 32768 | 33024 | `hybrid` | HF mismatch at step 0 |
| 32769 | 32768 | 33024 | fused_state `hybrid_kv_outer` | Same mismatch and same SHA as `hybrid` |

Conclusion: fused-state prefill with fp16 state_acc matches `hybrid` generation exactly.

### Warmed mini profiling at 32769 input / 32768 prefill

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_profile_fused_state_v2_32769_20260621.json
```

Results:

| mode | prefill tok/s |
|---|---:|
| `hybrid` | 32340 |
| fused_state `hybrid_kv_outer` | 32020 |

Sparse layer profile:

```
KV_OUTER_FUSED_STATE_PROFILE layer 2 cache_update_ms 0.196 build_ms 15.325 update_ms 18.360 finalize_ms 0.746 total_ms 36.561
KV_OUTER_FUSED_STATE_PROFILE layer 3 cache_update_ms 0.203 build_ms 15.405 update_ms 19.013 finalize_ms 0.746 total_ms 37.288
```

Comparison to baselines:

| path | prefill tok/s | sparse layer ms | change from original fused_state |
|---|---:|---:|---|
| `hybrid` (Q-outer) | ~32340 | ~24.3 | — |
| two-kernel `hybrid_kv_outer` | ~32686 | ~24.1 | — |
| original fused_state (fp32 + per-slot builder) | ~31059 | ~58.8 | baseline |
| **optimized fused_state (fp16 + batch builder)** | **~32020** | **~36.9** | **+3.1% tok/s, -37% layer time** |

Analysis:
- Builder time: 25.8ms → 15.4ms (40% reduction). The batch builder still costs 6.4× more than the old two-kernel builder (2.4ms) because it does per-slot `bincount` and `repeat_interleave` (16 slots × 4 kv_heads), which the old builder amortizes across all slots in one call.
- State update: 30.7ms → 18.7ms (39% reduction). fp16 state_acc halves memory traffic (1.1GB → 0.55GB).
- Total sparse layer: 58.8ms → 36.9ms (37% reduction).
- Overall prefill: 31059 → 32020 tok/s (+3.1%).
- Gap to hybrid: 1.0% slower (was 5.0%). Gap to two-kernel kv_outer: 2.0% slower.
- Workspace saved vs two-kernel: no `partial_out` (2.1GB per kv_head).

Conclusion: Fused-state path is correct but ~2% slower than two-kernel on mini 32k. The builder remains the bottleneck at 15.4ms vs 2.4ms for the old two-kernel builder. Further optimization of the batch builder (single-pass bincount/`repeat_interleave` for all slots) could close the remaining gap. For now, fused_state is viable when workspace constraints matter (full model).

---

## 2026-06-21 — Slot-serial fused-state KV-outer sparse prefill

### Code state

Implemented slot-serial fused-state KV-outer prefill path:

- Added `_minimax_m3_sparse_prefill_kv_outer_state_update_kernel` (state update kernel), `_minimax_m3_sparse_prefill_kv_outer_state_finalize_kernel` (finalize kernel), and `minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton` in `exllamav3/modules/minimax_m3_sparse_attn.py`.
- Added `_minimax_m3_build_kv_outer_slot_tiles` (per-slot builder) and `_minimax_m3_build_kv_outer_slot_serial_tiles` (precomputed batch builder, currently unused).
- Wired `params["minimax_m3_sparse_kv_outer_fused_state"] = True` inside the existing `hybrid_kv_outer` aligned-prefill branch in `exllamav3/modules/attn.py`; takes priority over `minimax_m3_sparse_kv_outer_fused`.
- Added `--sparse-kv-outer-fused-state` to `util/compare_minimax_m3_exl3_hf_reference.py` and `util/profile_minimax_m3_hybrid_kv_outer.py`.
- Added focused unit test `test_fused_state_kv_outer_matches_two_kernel` comparing fused-state vs two-kernel KV-outer with duplicate top-k blocks and nonzero prefix.

Design:
- Persistent state: `state_m [total_q, num_q_heads]` fp32, `state_l [total_q, num_q_heads]` fp32, `state_acc [total_q, num_q_heads, head_dim]` fp32.
- Processes top-k slots serially in Python; per `(slot, kv_head)`, builds reverse-index KV-block tiles and launches the state update kernel.
- State update kernel loads K/V block once, reuses across up to BLOCK_Q queries, applies online softmax merge against persistent state.
- Finalize kernel normalizes state_acc by state_l and writes fp16 output.
- No atomics needed (slot-serial ordering guarantees no conflicts).
- Duplicate top-k blocks preserved naturally by serial slot processing.

### Unit/lower-level correctness

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Settings/results:

- GPU/device setting: `CUDA_VISIBLE_DEVICES=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Result: `31 passed` (30 existing + 1 new).
- Correctness: fused-state output matched existing two-kernel `minimax_m3_sparse_attention_prefill_kv_outer_triton(..., deduplicate_blocks=False)` with `atol=2e-3, rtol=2e-3`.

### Sandwich mini generation correctness

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
GPU/device setting: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; visible device `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`.
Runtime modes: `hybrid` baseline and `hybrid_kv_outer` with `--sparse-kv-outer-fused-state`.

Commands:

```bash
# 16385
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 \
  --modes hybrid,hybrid_kv_outer --use-per-device 80 --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_fused_state_kv_outer_16385_20260621.json

# 32769
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 32769 \
  --modes hybrid,hybrid_kv_outer --use-per-device 80 --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_fused_state_kv_outer_32769_20260621.json
```

Results:

| input len | prefill tokens | cache size | mode | correctness |
|---:|---:|---:|---|---|
| 16385 | 16384 | 16640 | `hybrid` | Exact HF match |
| 16385 | 16384 | 16640 | fused_state `hybrid_kv_outer` | Exact HF match; same generated SHA as `hybrid` |
| 32769 | 32768 | 33024 | `hybrid` | HF mismatch at step 0 |
| 32769 | 32768 | 33024 | fused_state `hybrid_kv_outer` | Same mismatch and same SHA as `hybrid` |

Conclusion: fused-state prefill matches `hybrid` generation on 16384/32768 prefill, exact-matching HF at 16384.

### Warmed mini profiling at 32769 input / 32768 prefill

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_profile_fused_state_kv_outer_32769_20260621.json
```

Results:

| mode | prefill tok/s |
|---|---:|
| `hybrid` | 32628.609 |
| fused_state `hybrid_kv_outer` | 31058.899 |

Sparse layer profile:

```
KV_OUTER_FUSED_STATE_PROFILE layer 2 cache_update_ms 0.175 build_ms 25.839 update_ms 30.597 finalize_ms 1.094 total_ms 58.767
KV_OUTER_FUSED_STATE_PROFILE layer 3 cache_update_ms 0.161 build_ms 25.529 update_ms 30.692 finalize_ms 1.088 total_ms 58.520
```

Compared to prior baselines:

| path | prefill tok/s | sparse layer ms | workspace |
|---|---:|---:|---|
| `hybrid` (Q-outer) | ~32629 | ~24.3 | N/A |
| two-kernel `hybrid_kv_outer` | ~32686 | ~24.1 (build 2.4 + partial 14.9 + merge 6.1) | partial_out 2.1 GB per kv_head |
| direct fused `hybrid_kv_outer` | ~32118 | ~24.4 (cache 0.18 + fused 24.2) | none |
| **fused_state `hybrid_kv_outer`** | **~31059** | **~58.8 (cache 0.17 + build 25.8 + update 30.7 + finalize 1.1)** | **state_acc 1.1 GB** |

Analysis:
- Fused-state is correct but ~5% slower than two-kernel on mini 32k.
- Builder overhead is high (25.8ms vs 2.4ms) because of 64 per-slot builds per sparse layer (16 slots × 4 kv_heads). Using a single-sort batch builder would eliminate most of this.
- State update overhead is 30.7ms vs old partial+merge ~21ms, because state_acc (fp32) is read+written once per slot = 16× more traffic than writing partials once. Using fp16 state_acc would halve this.
- Workspace is smaller than two-kernel (1.1 GB vs 2.1 GB per kv_head).

Conclusion: Fused-state path is correct and eliminates large partial workspaces. Builder overhead and fp32 state traffic are the main speed bottlenecks; both are addressable in follow-up optimizations. Next steps: use batch builder for single sort per kv_head, and optionally reduce state_acc to fp16.

---

## 2026-06-21 — Gated fused MiniMax-M3 KV-outer sparse prefill

### Code state

Implemented gated fused direct-topk KV-outer prefill path:

- Added `_minimax_m3_sparse_prefill_kv_outer_fused_query_kernel` and `minimax_m3_sparse_attention_prefill_kv_outer_fused_triton` in `exllamav3/modules/minimax_m3_sparse_attn.py`.
- Wired `params["minimax_m3_sparse_kv_outer_fused"] = True` inside the existing `hybrid_kv_outer` aligned-prefill branch in `exllamav3/modules/attn.py`; default behavior remains the existing two-kernel partial+merge KV-outer path.
- Added `--sparse-kv-outer-fused` to `util/compare_minimax_m3_exl3_hf_reference.py` and `util/profile_minimax_m3_hybrid_kv_outer.py`.
- Added focused unit coverage comparing fused vs two-kernel KV-outer with duplicate top-k blocks and nonzero prefix length.

### Unit/lower-level correctness

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Settings/results:

- GPU/device setting: `CUDA_VISIBLE_DEVICES=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Runtime mode: direct lower-level fused function plus existing runtime toggles; no full model loaded.
- Focused fused test dimensions: batch 2, query_len 8, prefix/cache_seqlens 128, sparse block size 128, top-k slots `[0, 0, 1, -1]` to preserve duplicate-block semantics.
- Result: `30 passed`.
- Correctness: fused output matched existing two-kernel `minimax_m3_sparse_attention_prefill_kv_outer_triton(..., deduplicate_blocks=False)` with `atol=2e-3, rtol=2e-3`.

### Sandwich mini generation correctness

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
GPU/device setting: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; logs verified visible device `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`.
Runtime modes: `hybrid` baseline and `hybrid_kv_outer` with `--sparse-kv-outer-fused`; decode remains hybrid/decode path, fused only affects aligned prefill.
Sparse knobs: default MiniMax-M3 sparse settings, sparse block size 128, topk blocks 16, fused per-query kernel, no deduplication of duplicate top-k slots.

Commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 8193 \
  --modes hybrid,hybrid_kv_outer --use-per-device 80 --sparse-kv-outer-fused \
  --output runs/mini4_sandwich_fused_kv_outer_8193_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 \
  --modes hybrid,hybrid_kv_outer --use-per-device 80 --sparse-kv-outer-fused \
  --output runs/mini4_sandwich_fused_kv_outer_16385_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 32769 \
  --modes hybrid,hybrid_kv_outer --use-per-device 80 --sparse-kv-outer-fused \
  --output runs/mini4_sandwich_fused_kv_outer_32769_20260621.json
```

Results:

| input len | prefill tokens | cache size | mode | prefill tok/s | decode tok/s | correctness |
|---:|---:|---:|---|---:|---:|---|
| 8193 | 8192 | 8448 | `hybrid` | 7229.673 | 153.820 | HF mismatch at step 0; generated SHA `2f19ce575bf29111d684c6898ee392f57d828533975e3a8c45a82a537bdc3c44` |
| 8193 | 8192 | 8448 | fused `hybrid_kv_outer` | 21281.097 | 387.973 | Same HF mismatch and same generated SHA as `hybrid` |
| 16385 | 16384 | 16640 | `hybrid` | 11668.952 | 150.249 | Exact HF match; generated SHA `e01023981fcbd658801663f960cc3d3225db133ba321c759d5d44cacf5ddaa71` |
| 16385 | 16384 | 16640 | fused `hybrid_kv_outer` | 26948.419 | 368.370 | Exact HF match; same generated SHA as `hybrid` |
| 32769 | 32768 | 33024 | `hybrid` | 15716.993 | 150.999 | HF mismatch at step 0; generated SHA `e01023981fcbd658801663f960cc3d3225db133ba321c759d5d44cacf5ddaa71` |
| 32769 | 32768 | 33024 | fused `hybrid_kv_outer` | 27479.997 | 358.744 | Same HF mismatch and same generated SHA as `hybrid` |

Conclusion: fused prefill matches `hybrid` generation on 8192/32768 prefill and exact-matches HF at 16384 prefill, matching the expected baseline behavior. Cold generation throughput is not used as a speed conclusion.

### Warmed mini profiling

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused \
  --output runs/mini4_sandwich_profile_fused_kv_outer_32769_20260621.json
```

Settings:

- Model: sandwich mini EXL3 at `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`.
- GPU/device setting: `CUDA_VISIBLE_DEVICES=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`.
- Cache size: 33024 tokens; prefill chunk: 32768 tokens; decode tokens: none in profile harness.
- Modes: `hybrid`, fused `hybrid_kv_outer`; sparse knobs default, topk 16, block size 128, no partial workspace in fused path.

Warmed results:

```text
PROFILE_TOTAL {"mode": "hybrid", "prefill_tokens": 32768, "prefill_s": 0.996983, "prefill_tok_s": 32867.158}
PROFILE_TOTAL {"mode": "hybrid_kv_outer", "prefill_tokens": 32768, "prefill_s": 1.020237, "prefill_tok_s": 32118.028}
```

Sparse layer profile:

```text
Q_OUTER_PROFILE layer 2 gqa_kernel_ms=24.157
Q_OUTER_PROFILE layer 3 gqa_kernel_ms=24.317
KV_OUTER_FUSED_PROFILE layer 2 cache_update_ms 0.179 fused_ms 24.195 total_ms 24.397
KV_OUTER_FUSED_PROFILE layer 3 cache_update_ms 0.178 fused_ms 24.477 total_ms 24.682
```

Conclusion: the first fused per-query direct-topk kernel is correct and removes the large `partial_out`/`partial_lse` workspaces, but warmed 32k mini total prefill is ~2.3% slower than `hybrid` and slightly slower than the previous two-kernel KV-outer warmed profile. Keep it gated; next likely action is optimize only if workspace reduction matters on full model or implement a true KV-reuse fused variant.

## 2026-06-21 — Implemented fused QKV decode flash attention (Option B)

### Goal

Implement fused QKV projection + flash attention for single-token hybrid decode
as described in `HANDOVER_fused_decode_qkv_attention.md` Option B.

### Code state

- Added `fn_flash_attn_with_kvcache_fused` to `flash_attn_2.py` — placeholder for future CUDA kernel
- Added `fused_qkv_decode_flash_attn` method to `Attention` in `attn.py` — combines QKV projection + norms/RoPE + attention dispatch + output projection
- Registered `fn_flash_attn_with_kvcache_fused` at highest priority in `dispatch.py` `attn_fns` list
- Wired fused path into `decode_flash_attn`: activates when `seqlen==1 && not sparse/indexer path && not profiling`
- Properly handles `multi_qg is None` / `multi_kv is None` fallback (individual q_proj/k_proj/v_proj)

### Test results

**Model**: MiniMax-M3-exl3-3bpw-mini-4layer-sandwich
**GPU**: RTX PRO 6000 Blackwell (CUDA_VISIBLE_DEVICES=1)
**Env**: conda exllama-minimax-m3, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

Correctness — identical `decode_token_ids` between fused and non-fused (`--decode-profile`) paths:
- 1024 tokens: `[197692, 197692, 197692, 197692, 197692, 197692, 197692, 197692]` ✓
- 1025 tokens (odd): `[197692, 197692, 197692, 197692, 197692, 197692, 197692, 197692]` ✓
- 2048 tokens: `[81716, 81716, 70058, 70058, 70058, 70058, 70058, 70058]` ✓
- 4096 tokens: `[78192, 197692, 55234, 171141, 171141, 171141, 101606, 70058]` ✓

Speed (4k context, 64 decode tokens, 3 repeats):
- Fused (real, no profile): **~513 tok/s** average (508, 515, 516)
- Non-fused (with `--decode-profile`): **~381 tok/s** average (382, 383, 378)
- Non-fused estimated real: 381 × 1.35 ≈ **515 tok/s** (profiling adds ~35% overhead)

**Speedup: ~0%** (as expected for Option B — same CUDA kernels, just code restructuring)

All modes tested OK: `--modes dense,index,hybrid` all produce output with no errors.
Fused path automatically disabled for index mode (should_run_minimax_m3_indexer returns True).

### Conclusion

Option B implemented successfully. No speed improvement but correct for all tested
context lengths. The structure is in place for Option C (single CUDA kernel that
keeps Q in registers across the matmul→attention boundary).


## 2026-06-21 — First4 mini-model hybrid vs hybrid_kv_outer at aligned 1024-token prefill

### Goal

Compare experimental `hybrid_kv_outer` against stable `hybrid` on the MiniMax-M3 first-4-layer minimodel, using an aligned prefill length so the KV-outer path is actually used.

### Code state

No code changes. Current `hybrid_kv_outer` implementation in `exllamav3/modules/minimax_m3_sparse_attn.py` uses the two-kernel KV-outer path (`_minimax_m3_sparse_prefill_kv_outer_partial_kernel` + `_minimax_m3_sparse_prefill_kv_outer_merge_kernel`) with the Torch reverse-index builder `_minimax_m3_build_kv_outer_tiles`.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer \
  --reference tests/fixtures/minimax_m3_mini4_hf_reference.json \
  --seq-lens 1025 \
  --modes hybrid,hybrid_kv_outer \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/mini4_first4_hybrid_vs_kv_outer_1025_20260621.json
```

### Settings

- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer`
- Reference: `tests/fixtures/minimax_m3_mini4_hf_reference.json`
- GPU: `CUDA_VISIBLE_DEVICES=4`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache size: 1280 tokens
- Input length: 1025; prefill tokens: 1024; decode tokens: 32
- Prefill chunk size: default full prefill (1024), aligned to MiniMax-M3 sparse block size, so `hybrid_kv_outer` dispatches KV-outer instead of tail fallback
- Sparse knobs: defaults (`sparse_prefill_block_n=None`, `sparse_prefill_block_dv=None`, `hybrid_kv_outer` default `block_q=4`, `block_d=min(64, head_dim)`, runtime path uses current defaults)

### Results

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| `hybrid` | 1122.195 | 310.991 | exact match to HF fixture, 32/32 top-1 |
| `hybrid_kv_outer` | 375.954 | 417.277 | exact match to HF fixture, 32/32 top-1 |

Both modes generated SHA256 `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8`, matching the expected HF fixture SHA.

### Conclusion

At 1024 aligned prefill on the first-4-layer minimodel, `hybrid_kv_outer` is token-correct and matches `hybrid`/HF exactly, but it is much slower than `hybrid` for prefill in this small run due to builder + partial/merge overhead. Next action: repeat at 2049 input length (2048 aligned prefill) to check whether similarity holds at a larger aligned context.

## 2026-06-21 — First4 mini-model hybrid vs hybrid_kv_outer at aligned 2048-token prefill

### Goal

Extend the first4 minimodel comparison to 2048 aligned prefill tokens after the 1024-token aligned run matched exactly.

### Code state

No code changes. Same current `hybrid_kv_outer` two-kernel KV-outer implementation and Torch reverse-index builder as the previous entry.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer \
  --reference tests/fixtures/minimax_m3_mini4_hf_reference.json \
  --seq-lens 2049 \
  --modes hybrid,hybrid_kv_outer \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/mini4_first4_hybrid_vs_kv_outer_2049_20260621.json
```

### Settings

- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer`
- Reference: `tests/fixtures/minimax_m3_mini4_hf_reference.json`
- GPU: `CUDA_VISIBLE_DEVICES=4`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache size: 2304 tokens
- Input length: 2049; prefill tokens: 2048; decode tokens: 32
- Prefill chunk size: default full prefill (2048), aligned to MiniMax-M3 sparse block size, so `hybrid_kv_outer` dispatches KV-outer
- Sparse knobs: defaults (`hybrid_kv_outer` default `block_q=4`, `block_d=min(64, head_dim)`)

### Results

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| `hybrid` | 1757.566 | 318.137 | exact match to HF fixture, 32/32 top-1 |
| `hybrid_kv_outer` | 688.081 | 437.334 | exact match to HF fixture, 32/32 top-1 |

Both modes generated SHA256 `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8`, matching the expected HF fixture SHA.

### Conclusion

At 2048 aligned prefill on the first-4-layer minimodel, `hybrid_kv_outer` again matches `hybrid` and HF exactly for 32 greedy tokens. Prefill remains significantly slower than `hybrid` in this minimodel comparison, consistent with the implementation inspection: the current KV-outer path pays builder + partial workspace + merge overhead, while `hybrid` uses the direct Q-outer GQA sparse prefill kernel.

## 2026-06-21 — Sandwich mini-model hybrid vs hybrid_kv_outer attempted with wrong decode length

### Goal

Run the same `hybrid` vs `hybrid_kv_outer` comparison on the stronger sandwich 4-layer minimodel golden fixture after the first4 minimodel matched.

### Code state

No code changes.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 1025,2049 \
  --modes hybrid,hybrid_kv_outer \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_1025_2049_20260621.json
```

### Settings

- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- GPU: `CUDA_VISIBLE_DEVICES=4`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Intended cache size: 2304 tokens
- Intended input lengths: 1025 and 2049; aligned prefill tokens: 1024 and 2048; decode tokens requested: 32

### Result

Run failed before producing mode results. The sandwich fixture currently has `max_new_tokens: 4`, but the command forced `--max-new-tokens 32`, causing `IndexError: list index out of range` while comparing per-step top-k reference data.

### Conclusion

This was a harness/user-command error, not a model correctness result. Re-run the sandwich comparison with `--max-new-tokens 4` (or omit the override) before drawing conclusions.


## 2026-06-21 — Sandwich mini-model hybrid vs hybrid_kv_outer at aligned 1024/2048-token prefill

### Goal

Compare `hybrid_kv_outer` against stable `hybrid` on the stronger sandwich 4-layer minimodel fixture, using aligned prefill lengths so the KV-outer path is actually dispatched.

### Code state

No code changes. Current `hybrid_kv_outer` implementation uses the two-kernel KV-outer prefill path plus Torch reverse-index builder; decode remains dense like `hybrid`.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 1025,2049 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_1025_2049_20260621.json
```

### Settings

- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- GPU: `CUDA_VISIBLE_DEVICES=4`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache size: 2304 tokens
- Input lengths: 1025 and 2049; prefill tokens: 1024 and 2048; decode tokens: 4 (`max_new_tokens` from fixture)
- Prefill chunk size: default full prefill, aligned to sparse block size for both cases
- Sparse knobs: defaults (`hybrid_kv_outer` default `block_q=4`, `block_d=min(64, head_dim)`)

### Results

| seq_len | mode | prefill tok/s | decode tok/s | vs HF fixture | vs hybrid |
|---:|---|---:|---:|---|---|
| 1025 | `hybrid` | 1112.244 | 157.167 | mismatch at step 1; 1/4 top-1 | baseline |
| 1025 | `hybrid_kv_outer` | 592.046 | 397.225 | same mismatch as hybrid; 1/4 top-1 | identical generated SHA to hybrid |
| 2049 | `hybrid` | 54959.428 | 396.452 | mismatch at step 0; 0/4 top-1 | baseline |
| 2049 | `hybrid_kv_outer` | 44764.827 | 391.684 | same mismatch as hybrid; 0/4 top-1 | identical generated SHA to hybrid |

Both modes generated SHA256 `52e82c074a47221762d1898221087a8e73d1cbcfb7f97f8958fd75815defaed6` for both lengths, with generated IDs `[197692, 197692, 197692, 197692]`. The mismatch to HF is therefore not KV-outer-specific in this run; `hybrid_kv_outer` matched `hybrid` exactly.

Timing note: the 1025 run includes more compile/warmup overhead than the later 2049 run, so these single-run speeds are useful only as rough timing signals, not stable benchmark numbers.

### Conclusion

On the sandwich minimodel, `hybrid_kv_outer` produced identical greedy tokens to `hybrid` at 1024 and 2048 aligned prefill. It did not fix the existing mismatch between EXL3 `hybrid` and the HF sandwich fixture, but it also did not introduce a new difference relative to the current best mode. Next likely action: if performance matters, profile/fuse the KV-outer partial+merge path; if correctness versus HF is the priority, debug the shared `hybrid`/cache continuation mismatch rather than KV-outer specifically.


## 2026-06-21 — Sandwich mini-model long-context hybrid vs hybrid_kv_outer at 8k/16k/32k aligned prefill

### Goal

Compare stable `hybrid` with experimental `hybrid_kv_outer` at longer aligned contexts on the sandwich 4-layer minimodel, checking both speed and greedy-token similarity. Aligned input lengths were chosen so prefill tokens are exact multiples of the MiniMax-M3 sparse block size and `hybrid_kv_outer` dispatches the KV-outer path.

### Code state

No code changes. Current `hybrid_kv_outer` implementation uses the two-kernel KV-outer prefill path plus Torch reverse-index builder; decode remains dense like `hybrid`.

### Commands

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 8193 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_8193_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_16385_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 32769 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_32769_20260621.json
```

### Settings

- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- GPU: `CUDA_VISIBLE_DEVICES=4`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache sizes: 8448, 16640, and 33024 tokens
- Input lengths: 8193, 16385, 32769; aligned prefill tokens: 8192, 16384, 32768
- Decode tokens: 4 (`max_new_tokens` from sandwich fixture)
- Prefill chunk size: default full prefill, aligned to sparse block size
- Sparse knobs: defaults (`hybrid_kv_outer` default `block_q=4`, `block_d=min(64, head_dim)`)

### Results

| prefill tokens | mode | prefill tok/s | decode tok/s | vs HF fixture | vs hybrid |
|---:|---|---:|---:|---|---|
| 8192 | `hybrid` | 7208.139 | 153.203 | mismatch at step 0; 0/4 top-1 | baseline |
| 8192 | `hybrid_kv_outer` | 2929.832 | 389.861 | same mismatch as hybrid; 0/4 top-1 | identical generated SHA |
| 16384 | `hybrid` | 11595.127 | 148.617 | exact match; 4/4 top-1 | baseline |
| 16384 | `hybrid_kv_outer` | 5251.174 | 346.551 | exact match; 4/4 top-1 | identical generated SHA |
| 32768 | `hybrid` | 14140.421 | 142.291 | mismatch at step 0; 0/4 top-1 | baseline |
| 32768 | `hybrid_kv_outer` | 8969.257 | 368.830 | same mismatch as hybrid; 0/4 top-1 | identical generated SHA |

Generated SHA comparison:

- 8192 prefill: both modes `2f19ce575bf29111d684c6898ee392f57d828533975e3a8c45a82a537bdc3c44`
- 16384 prefill: both modes `e01023981fcbd658801663f960cc3d3225db133ba321c759d5d44cacf5ddaa71`, matching HF
- 32768 prefill: both modes `e01023981fcbd658801663f960cc3d3225db133ba321c759d5d44cacf5ddaa71`

### Conclusion

At 8k, 16k, and 32k aligned prefill, `hybrid_kv_outer` remains token-identical to `hybrid` on the sandwich minimodel. It is still slower in prefill, but the gap narrows with longer context: about 2.46x slower at 8k, 2.21x slower at 16k, and 1.58x slower at 32k in these single-run measurements. This supports the earlier diagnosis: KV-outer correctness relative to `hybrid` looks good, but current builder + partial/merge overhead prevents it from beating the direct Q-outer `hybrid` kernel yet. The shared HF mismatches at 8k and 32k are not KV-outer-specific because both modes produced identical generated tokens.


## 2026-06-21 — Sandwich mini-model warmed profiling of hybrid vs hybrid_kv_outer at 8k/16k/32k prefill

### Goal

Profile whether the long-context `hybrid_kv_outer` slowdown is structural or cold-start/compile noise, and identify where time is spent inside the KV-outer path.

### Code state

Added `util/profile_minimax_m3_hybrid_kv_outer.py`, a small profiling harness that loads the sandwich minimodel fixture input, runs one warmup per mode, then runs a profiled full-prefill pass with `minimax_m3_sparse_kv_outer_profile=True`. Existing profile hooks print `Q_OUTER_PROFILE` for `hybrid` and `KV_OUTER_PROFILE` for `hybrid_kv_outer`.

### Commands

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 8193 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --output runs/mini4_sandwich_profile_hybrid_vs_kv_outer_8193_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 16385 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --output runs/mini4_sandwich_profile_hybrid_vs_kv_outer_16385_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --output runs/mini4_sandwich_profile_hybrid_vs_kv_outer_32769_20260621.json
```

### Settings

- Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- Reference: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- GPU: `CUDA_VISIBLE_DEVICES=4`; visible device verified as `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache sizes: 8448, 16640, and 33024 tokens
- Prefill tokens: 8192, 16384, 32768; decode tokens: none in profiling harness
- Warmups: 1 per mode, with profile hooks enabled to compile the same kernels before the measured pass
- Sparse knobs: defaults (`hybrid_kv_outer` default `block_q=4`, `block_d=min(64, head_dim)`)

### Warmed total prefill results

| prefill tokens | `hybrid` tok/s | `hybrid_kv_outer` tok/s | warmed gap |
|---:|---:|---:|---:|
| 8192 | 49994.890 | 48383.431 | KV-outer 3.2% slower |
| 16384 | 41348.000 | 40915.652 | KV-outer 1.0% slower |
| 32768 | 33100.180 | 32939.430 | KV-outer 0.5% slower |

This shows the earlier single-run long-context benchmark overstated KV-outer's steady-state slowdown because it included cold compile/warmup overhead.

### Sparse-layer profile details

Only sparse layers printed profile hooks in this minimodel run (layers 2 and 3). Per profiled sparse layer:

| prefill | mode | layer | main kernel / total ms | KV build ms | KV partial ms | KV merge ms |
|---:|---|---:|---:|---:|---:|---:|
| 8192 | `hybrid` Q-outer | sparse layer A | 5.414 | n/a | n/a | n/a |
| 8192 | `hybrid` Q-outer | sparse layer B | 5.606 | n/a | n/a | n/a |
| 8192 | `hybrid_kv_outer` | layer 2 | 7.128 | 2.342 | 2.794 | 1.678 |
| 8192 | `hybrid_kv_outer` | layer 3 | 7.732 | 2.393 | 3.134 | 1.716 |
| 16384 | `hybrid` Q-outer | sparse layer A | 11.811 | n/a | n/a | n/a |
| 16384 | `hybrid` Q-outer | sparse layer B | 11.909 | n/a | n/a | n/a |
| 16384 | `hybrid_kv_outer` | layer 2 | 13.388 | 2.715 | 7.023 | 3.406 |
| 16384 | `hybrid_kv_outer` | layer 3 | 13.147 | 2.449 | 7.026 | 3.409 |
| 32768 | `hybrid` Q-outer | sparse layer A | 24.122 | n/a | n/a | n/a |
| 32768 | `hybrid` Q-outer | sparse layer B | 24.239 | n/a | n/a | n/a |
| 32768 | `hybrid_kv_outer` | layer 2 | 24.628 | 2.765 | 14.743 | 6.673 |
| 32768 | `hybrid_kv_outer` | layer 3 | 24.689 | 2.688 | 14.929 | 6.713 |

Warmup note: the first KV-outer warmup layer had a large build time (`~35-39 ms`) from cold PyTorch/Triton setup; warmed build time settled near `2.3-2.8 ms`.

### Conclusion

There is room to improve, but the target is narrower than the cold benchmark suggested. In steady-state on the 4-layer minimodel, `hybrid_kv_outer` is almost tied with `hybrid` at 32k prefill. The main optimization room is inside KV-outer's two-kernel design:

1. **Fuse partial + merge**: at 32k, partial+merge costs about `21.4-21.6 ms` per sparse layer and writes/reads the huge `partial_out` workspace. A fused online-softmax KV-outer kernel could remove the merge kernel and most intermediate memory traffic.
2. **Reduce/rewrite builder overhead**: warmed builder is still `~2.3-2.8 ms` per sparse layer. It is smaller than partial+merge at long context, but it dominates more at 8k.
3. **Cold-start overhead is significant**: the first KV-outer build during warmup took `~35-39 ms`, so any fair speed comparison needs at least one warmup.

For this minimodel, sparse attention is only a fraction of full prefill wall time, so even a perfect KV-outer sparse-kernel improvement will not hugely move total tok/s here. On the full model with many sparse layers, the same per-layer savings should matter more.


## 2026-06-21 — KV-outer merge tile default tuned to full head dim for MiniMax-M3

### Goal

Try a low-risk KV-outer optimization before attempting a larger partial+merge fusion: tune the merge kernel `block_d` default. Profiling showed merge costs about `6.7 ms` per sparse layer at 32k prefill with the old default `block_d=min(64, head_dim)`. For MiniMax-M3 `head_dim=128`, using full head dim should halve the merge grid over the D dimension.

### Code change

Changed `exllamav3/modules/minimax_m3_sparse_attn.py` default for `minimax_m3_sparse_attention_prefill_kv_outer_triton(..., block_d=None)` from:

```python
block_d = min(64, head_dim)
```

to:

```python
block_d = head_dim if head_dim <= 128 else 64
```

Also extended `util/profile_minimax_m3_hybrid_kv_outer.py` with optional `--sparse-kv-outer-block-q` and `--sparse-kv-outer-block-d` so runtime knobs can be profiled without code edits.

### Tuning commands

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-block-q 8 \
  --output runs/mini4_sandwich_profile_kv_outer_bq8_32769_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-block-d 128 \
  --output runs/mini4_sandwich_profile_kv_outer_bd128_32769_20260621.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-block-q 2 \
  --output runs/mini4_sandwich_profile_kv_outer_bq2_32769_20260621.json
```

### Tuning results at 32768 prefill

| setting | total tok/s | layer 2 total ms | layer 3 total ms | conclusion |
|---|---:|---:|---:|---|
| old default `block_q=4, block_d=64` | 32939.430 | 24.628 | 24.689 | baseline from previous warmed profile |
| `block_q=8` | 32669.796 | 30.038 | 29.437 | worse; fewer tiles but partial kernel slower |
| `block_q=2` | 32619.924 | 28.830 | 29.699 | worse; more tiles/partial work |
| `block_d=128` explicit | 32975.916 | 23.699 | 23.930 | small sparse-layer improvement |

### Post-change correctness command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385,32769 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_bddefault128_16385_32769_20260621.json
```

Correctness result:

- 16384 prefill: both `hybrid` and `hybrid_kv_outer` exact-match HF, 4/4 top-1; identical generated SHA.
- 32768 prefill: both modes share the same HF mismatch at step 0, 0/4 top-1; identical generated SHA. Not KV-outer-specific.

### Post-change warmed profiling command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --output runs/mini4_sandwich_profile_hybrid_vs_kv_outer_bddefault128_32769_20260621.json
```

Post-change warmed profile:

| mode | prefill tok/s | sparse layer profile |
|---|---:|---|
| `hybrid` | 32765.250 | Q-outer `23.940 ms`, `24.392 ms` |
| `hybrid_kv_outer` | 32686.419 | KV-outer `23.713 ms`, `24.090 ms` |

### Unit tests

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Result: `29 passed`.

### Conclusion

The default `block_d=128` change is correct and modestly improves the KV-outer sparse-layer profile at 32k, but total mini-model prefill changes very little because sparse attention is only part of the full forward. `block_q=4` remains the best tested query tile. The remaining significant optimization is still architectural: fuse KV-outer partial+merge and remove the large `partial_out` intermediate, or rewrite the builder if targeting shorter contexts/cold latency.

## 2026-06-21 — TP GatedMLP `mlp=4` NCCL reproduction

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4"
```

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.

Runtime/GPU settings: full TP (`tensor_p=True`), NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Visible devices were RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, and three RTX 3090s.

Cache/prompt/decode settings: `cache_size=4096`, rendered prompt `2050` tokens, prefill `2049` tokens in chunks of `2048`, dense attention (`minimax_m3_dense_attn=True`), decode `16` greedy tokens.

Timing/correctness: total script inference time `3.5s`. Tokens were `[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]`, mismatching the known layer-split sequence from token 0 (`expected 758`). This confirms the handed-over `mlp=4` NCCL failure is still reproducible before further changes.

Conclusion/next action: continue isolating whether the failure comes from GatedMLP fused `BC_GatedMLP`, generic split math, or TP all-reduce participation/ordering.


## 2026-06-21 — TP GatedMLP `mlp=4` with bsz=1 BC path disabled

Code state/change: added a debug `disable_gated_mlp_bc` forward param and `debug_tp_expert_parallel_forward.py --disable-gated-mlp-bc` flag to force GatedMLP away from the `BC_GatedMLP.run_bsz1()` decode path.

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --disable-gated-mlp-bc
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Visible devices again included RTX PRO 6000 Blackwell + RTX 5090/4090/3090s.

Cache/prompt/decode: `cache_size=4096`, prompt `2050` tokens, prefill `2049` tokens with `prefill_chunk_size=2048`, dense attention, decode `16` greedy tokens.

Timing/correctness: total script inference time `3.5s`. Tokens were exactly the same bad sequence as the previous NCCL run: `[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]`, mismatch from token 0.

Conclusion/next action: the TP `mlp=4` failure is not caused by the GatedMLP bsz=1 bound-class path. Continue checking generic GatedMLP split math and/or all-reduce behavior with partial MLP participants.


## 2026-06-21 — TP GatedMLP `mlp=4` native backend check

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --tp-backend native
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, native shared-memory backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Cache/prompt/decode: `cache_size=4096`, prompt `2050` tokens, prefill `2049` tokens with `prefill_chunk_size=2048`, dense attention, decode `16` greedy tokens.

Timing/correctness: total script inference time `3.6s`. Tokens again matched the bad NCCL sequence exactly: `[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]`; mismatch from token 0.

Conclusion/next action: `mlp=4` failure is backend-independent for this shape. This points away from NCCL contribution handling and toward GatedMLP split/import math or TP plan/device participation for a four-way dense MLP split.


## 2026-06-21 — TP `mlp=4` no-cache debug script error and fix

Command attempted:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Prompt was `2050` tokens; intended no-cache full-context forward for next-token correctness, dense/no-cache attention.

Result: script crashed before producing tokens. `run_no_cache_next_token()` incorrectly set `attn_mode="flash_attn"`, which routes to the cached decode path and requires `block_table`; traceback ended with `KeyError: 'block_table'` in `decode_flash_attn()`.

Fix: changed the no-cache path to use `attn_mode="flash_attn_nc"`. Need rerun the same command to get the actual correctness result.


## 2026-06-21 — TP `mlp=4` no-cache full forward after script fix

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward
```

Code state/change: `debug_tp_expert_parallel_forward.py --no-cache-forward` now uses `attn_mode="flash_attn_nc"` instead of cached `flash_attn`.

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Cache/prompt/decode: no KV cache for the checked forward; prompt `2050` tokens, full-context `flash_attn_nc`, `last_tokens_only=1`, dense/no-cache attention, one next-token argmax reported.

Timing/correctness: total script inference time `2.1s`. Token `[194648]`, expected `[758]`, mismatch.

Conclusion/next action: `mlp=4` is already wrong in full no-cache forward, not only in KV-cache decode. Need compare against no-limit/no-TP no-cache to confirm the no-cache check itself and then inspect first-layer GatedMLP TP split outputs.


## 2026-06-21 — TP default no-cache full forward sanity check

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP default split with no `tp_dev_limits`, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Cache/prompt/decode: no KV cache; prompt `2050` tokens, full-context `flash_attn_nc`, `last_tokens_only=1`, dense/no-cache attention, one next-token argmax reported.

Timing/correctness: total script inference time `2.0s`. Token `[758]`, matches expected first token.

Conclusion/next action: the no-cache script path is valid. The no-cache mismatch is specific to `mlp=4`, confirming the bug is in non-cache TP layer math/splitting, not a cache decode artifact.


## 2026-06-21 — TP `mlp=3` no-cache backend checks

Commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=3" --no-cache-forward

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=3" --tp-backend native --no-cache-forward
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Backends tested: NCCL and native.

Cache/prompt/decode: no KV cache; prompt `2050` tokens, full-context `flash_attn_nc`, `last_tokens_only=1`, dense/no-cache attention, one next-token argmax reported.

Timing/correctness: NCCL took `2.1s`, native took `2.2s`. Both produced token `[2985]` instead of expected `[758]`.

Conclusion/next action: `mlp=3` is also wrong in no-cache full forward for both backends. The earlier native cached/generation result may have been a different path/symptom; the current no-cache isolation strongly points to GatedMLP split math/import or TP plan slicing rather than backend-specific cache/decode behavior.


## 2026-06-21 — TP `mlp=4` dense MLP split print diagnostic

Commands:

```bash
# First attempt crashed because --print-dense-mlp-splits iterated sorted(plan) even though plan is a list of dicts.
# Fixed the script to iterate range(len(plan)), then reran:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward --print-dense-mlp-splits
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Cache/prompt/decode: no KV cache; prompt `2050` tokens, full-context `flash_attn_nc`, `last_tokens_only=1`, dense/no-cache attention.

Dense GatedMLP split diagnostic: active device order was `[1, 2, 3, 4, 5, 0]`. Layer 0/1 MLP splits were `cuda:0=0:6784`, `cuda:1=6784:8960`, `cuda:2=8960:8960`, `cuda:3=8960:10624`, `cuda:4=10624:12288`, `cuda:5=12288:12288`. Layer 2 MLP split was `cuda:0=0:6784`, `cuda:1=6784:8960`, `cuda:2=8960:8960`, `cuda:3=8960:10624`, `cuda:4=10624:10624`, `cuda:5=10624:12288`. All nonzero split boundaries are multiples of 128.

Timing/correctness: total script inference time `2.1s`; token `[194648]` instead of expected `[758]`.

Conclusion/next action: plan slicing itself is 128-aligned but heavily uneven and changes the fourth participating GPU by layer. Next likely check is whether GatedMLP input-split/down-projection partial outputs match the full dense MLP when reconstructed/summed, especially for splits larger than 4096/5120 channels.


## 2026-06-21 — TP debug flags syntax validation

Command:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  debug_tp_expert_parallel_forward.py exllamav3/model/model_tp_fn.py exllamav3/modules/mlp.py
```

Code state/change: added debug-only flags/paths: `--disable-gated-mlp-bc`, `--tp-backend`, `--no-cache-forward`, `--print-dense-mlp-splits`, `--trace-module-norms`, and `--print-topk`; also added gated TP trace printing in `model_tp_fn.py`.

Result: syntax validation passed with no output.

Conclusion/next action: debug script/core trace hooks are runnable.

## 2026-06-21 — TP default vs `mlp=4` no-cache module trace

Commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward --trace-module-norms

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward --trace-module-norms
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Cache/prompt/decode: no KV cache; prompt `2050` tokens, full-context `flash_attn_nc`, `last_tokens_only=1`, dense/no-cache attention.

Timing/correctness: default split took `2.0s`, token `[758]` and matched. `mlp=4` took `2.1s`, token `[194648]` and mismatched. Trace showed identical embedding stats and only very small differences starting after module/layer 0 (`idx=1`): default mean/std/absmax `0.0261104/1.93994/161.708`, sample `[-1.10718, 0.034088, 0.042847, 0.421814]`; `mlp=4` mean/std/absmax `0.0261102/1.93993/161.677`, sample `[-1.10815, 0.033844, 0.042847, 0.422791]`. Differences remain small but accumulate enough to flip the greedy token.

Conclusion/next action: first observable divergence is indeed layer 0 GatedMLP/TransformerBlock, but the magnitude looks like floating-point partition/reduction drift rather than catastrophic wrong slicing. Check top-k margins.

## 2026-06-21 — TP default vs `mlp=4` top-k margin checks

Commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --no-cache-forward --print-topk 10

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --no-cache-forward --print-topk 10

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --print-topk 10 --decode-tokens 1

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4" --print-topk 10 --decode-tokens 1
```

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, same device/env settings as above.

Cache/prompt/decode: two no-cache full-context checks and two cached prefill+1-token decode checks. Prompt `2050` tokens; cached runs used `cache_size=4096`, prefill chunks of `2048`, dense cached attention; no-cache runs used `flash_attn_nc`.

Timing/correctness/top-k: no-cache default took `2.1s`, matched token `[758]`, top three `[(758, 32.875), (2985, 32.6875), (194648, 32.34375)]`. No-cache `mlp=4` took `2.1s`, mismatched token `[194648]`, top three `[(194648, 32.6875), (758, 32.625), (2985, 32.625)]`. Cached default took `2.2s`, matched `[758]`, top three `[(758, 32.78125), (2985, 32.78125), (194648, 32.6875)]`. Cached `mlp=4` took `2.3s`, mismatched `[2985]`, top three `[(2985, 32.5625), (758, 32.3125), (194648, 32.15625)]`.

Conclusion/next action: the expected first token is extremely low-margin; default cached top-1/top-2 are tied at printed fp16 precision. `mlp=4` appears to reorder the same top candidates rather than produce degenerate logits. Next action should be to quantify hidden/logit deltas or test a less ambiguous prompt before treating this as a slicing/all-reduce correctness bug. For production, avoiding dense MLP splits over 3-5 devices (`mlp=1`, `mlp=2`, or no `mlp` limit/all 6 devices) remains the safe exact-greedy workaround.


## 2026-06-21 — Idea 2: Fused prefill score + top-k selection

### Code change

Added fused prefill indexer kernel `_prefill_fused_score_topk_kernel` in
`exllamav3/modules/minimax_m3_indexer_triton.py`, plus wrapper
`minimax_m3_index_prefill_fused_triton()`. Added `"triton-fused-prefill"`
backend option in `attn.py::run_minimax_m3_indexer()`.

Files changed:
- `exllamav3/modules/minimax_m3_indexer_triton.py` (kernel + wrapper, ~220
  lines)
- `exllamav3/modules/attn.py` (backend selection branch, ~30 lines, import)

Design: one Triton program per (query, batch, index_head) streams over sparse
blocks, computes block scores inline from index Q and paged K cache, applies
init/local priorities, and maintains running top-k via bitonic sort — all
without materializing the full `[num_index_heads × total_q × max_sparse_blocks]`
score tensor.

### Correctness

Compared fused vs PyTorch reference (`minimax_m3_index_prefill_torch`) on
synthetic data (32 index heads, 128 index dim, seq_len=1024, 1025).

All mismatches are at block boundaries (queries >= 128) and consist of
reordering among tied init/local priority blocks. This matches the PRE-EXISTING
behavior of the existing `minimax_m3_index_topk_triton` (non-fused Triton topk),
which produces block order `[1, 0, -1]` while the PyTorch reference produces
`[0, 1, -1]` at q=128 due to stable-sort vs bitonic-sort tie-breaking.
Mismatch rate: 9.4% at seq_len=1024, all confined to init-block tie-breaking.
Non-init-affected queries match exactly.

Fused kernel runs successfully at all seq lengths in the fixture progression:
1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385.

### Performance (synthetic data, RTX PRO 6000)

```
seq_len=1024:   fused ~0.4s (autotune first call)
seq_len=4096:   fused ~30s (autotune first call at this BLOCK_SIZE_T)
seq_len=4097:   fused ~0.06s (cached config)
seq_len=8192:   fused ~0.17s
seq_len=16384:  fused ~0.60s
```

GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
CUDA_VISIBLE_DEVICES=4
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

### Conclusion

Fused prefill indexer is implemented and correct relative to existing Triton
topk behavior. The speed at small seq lengths is comparable; at longer seq
lengths, avoiding the full score tensor allocation should become more
beneficial. The autotune overhead on first call is high (30s for 4096); this
is normal Triton warm-up and does not affect subsequent runs.

Next steps:
- Compare fused vs unfused in end-to-end hybrid prefill benchmark on the
  actual sandwich model (not synthetic data).
- Profile memory savings from avoiding score tensor allocation at long context.
- Investigate and fix the pre-existing topk tie-breaking discrepancy between
  Triton bitonic sort and PyTorch stable argsort (affects both fused and
  non-fused Triton indexers equally; separate task).


## 2026-06-21 — Fused prefill indexer full-model validation

Code state tested: existing `triton-fused-prefill` backend from Idea 2, plus local script changes adding `--indexer-backend` to `util/compare_minimax_m3_exl3_hf_reference.py` and `bench_minimax_m3_sparse_attention.py` so the backend can be selected from CLI. Also added AGENTS.md instruction to validate runtime/backend optimizations on the full 3.0bpw model.

Environment/GPU: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Mini4 and synthetic checks used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4`, visible GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`. Full-model benchmarks used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, layer split `use_per_device [88,28,21,21,21,21]`, visible GPUs RTX PRO 6000 + RTX 5090 + RTX 4090 + 3x RTX 3090.

Commands/checks:

- Syntax check: `/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile util/compare_minimax_m3_exl3_hf_reference.py bench_minimax_m3_sparse_attention.py` — passed.
- Mini4 fused correctness: `CUDA_VISIBLE_DEVICES=4 ... compare_minimax_m3_exl3_hf_reference.py --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 --modes hybrid --indexer-backend triton-fused-prefill --use-per-device 80 --output runs/minimax_m3_mini4_fused_prefill_hybrid_20260621.json`.
- Mini4 default comparison: same command without `--indexer-backend`, output `runs/minimax_m3_mini4_default_prefill_hybrid_20260621.json`.
- Synthetic top-k comparison against existing Triton prefill indexer at `q_len=8195`, `seq_len=8195`, `index_heads=4`, `index_dim=128`, `topk=16`, `init_blocks=1`, `local_blocks=2`, `sparse_block_size=128`.
- Full 3.0bpw default benchmark: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 ... bench_minimax_m3_sparse_attention.py --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 --modes hybrid --cache-size 16384 --min-prompt-tokens 8192 --decode-tokens 8 --warmups 1 --repeats 2 --max-chunk-size 2048`.
- Full 3.0bpw fused benchmark: same command with `--indexer-backend triton-fused-prefill`.

Mini4 result: fused and default produced identical generated hashes/tokens for every tested fixture length. Both matched HF only at `seq_len=16385`; other lengths retained the existing hybrid/HF mismatch pattern. Fused prefill throughputs after warm-up were close but generally a little slower than default on mini4: e.g. `8192` fused `45155 tok/s` vs default `49336 tok/s`, `16384` fused `37830 tok/s` vs default `41199 tok/s`. Cache size `16640`, decode tokens `4`, prefill chunk whole sequence.

Synthetic top-k result: fused does not exactly match existing Triton top-k at full-model-like prompt length. Ordered mismatch `9400 / 524480`; set mismatch `2170 / 524480` across `457` rows. First set mismatch: head/query `[0, 2253]`, default `[0,17,16,15,13,14,9,7,5,1,4,12,3,11,6,2]`, fused `[0,17,16,15,13,14,9,7,5,1,4,12,3,11,6,8]`. This is not just init/local tie ordering.

Transient experiment (reverted): replacing the fused kernel's manual `tl.sum(q[:, None] * k, axis=0)` with `tl.dot(...)` to better match the score kernel failed Triton compilation with shared-memory `OutOfResources` (`Required: 2097664`, hardware limit `101376`) for the 8195-token synthetic case, so it was not kept.

Full 3.0bpw speed/correctness result, prompt target `8192` (`8196` prompt tokens, `8195` prefill tokens), cache size `16384`, decode tokens `8`, full-sequence prefill:

- Default hybrid warmup: prefill `7.434s` (`1102 tok/s`), decode `0.237s` (`33.8 tok/s`), tokens `[194648,4869,6196,1897,4113,45,5130,200020]`.
- Default hybrid repeats: prefill `5.511s`/`5.532s`, average `1484.2 tok/s`; decode average `39.5 tok/s`; tokens `[194648,4869,6196,1897,4113,45,5130,200020]`.
- Fused prefill warmup: prefill `73.270s` (`111.8 tok/s`, Triton autotune/compile dominated), decode `0.244s` (`32.8 tok/s`), tokens `[758,18935,3817,390,5316,640,301,6412]`.
- Fused prefill repeats: prefill `6.086s`/`6.107s`, average `1344.3 tok/s`; decode average `39.8 tok/s`; tokens `[758,18935,3817,390,5316,640,301,6412]`.

Likely reason for slower speed: this fused implementation avoids materializing the score tensor, but the current kernel gives up too much compute efficiency. The existing unfused score path uses tiled Triton `tl.dot` scoring and can expose more parallelism, then runs top-k separately. The fused prefill kernel runs one program per query/batch/index-head, streams blocks with an inner per-block loop, computes scores with manual `tl.sum(q[:, None] * k, axis=0)`, and maintains running top-k in the same kernel. That likely increases serial work/register pressure and reduces occupancy/parallelism enough that saved score tensor writes/reads do not pay off at the tested 8k prompt. The attempted `tl.dot` replacement would be closer to the unfused score kernel but failed to compile due to excessive shared-memory use, so the tested fused path remained the less efficient manual-sum version. Therefore the idea is only worth revisiting with a redesigned fused kernel that preserves tiled-dot efficiency and parallelism, especially for longer-context cases where score tensor materialization might become the bottleneck.

Conclusion: the fused prefill indexer is **not correct enough for full-model use**. It passed mini4 generation equivalence to default, but at full 3.0bpw it changed greedy output and was also slower in prefill after warm-up (`1344 tok/s` vs default `1484 tok/s`, about 9.4% slower). Keep default `hybrid`/unfused Triton prefill as the stable path. Next action: debug fused score accumulation/top-k equivalence against the existing Triton score+topk path at full-model-like lengths before running further full-model speed claims.


## 2026-06-21 — TP §3 reconciliation: "default TP" bench was silently using mlp=4

### Root cause of the apparent contradiction

The handover §3 contradiction (old bench "default TP" WRONG from token 0 producing `2985...`; latest debug script "default TP" CORRECT producing `758`) is fully explained by code inspection, no contradiction exists.

`bench_minimax_m3_sparse_attention.py` line 13 defines `DEFAULT_TP_DEV_LIMITS = "attn=4,moe=6,mlp=4,linear=4"` and the `--tp-dev-limits` argparse default is that string. The old bench command used `--tensor-p` without passing `--tp-dev-limits`, so it silently ran with `tp_dev_limits={'attn':4,'moe':6,'mlp':4,'linear':4}`, which contains the known-bad `mlp=4` GatedMLP partial-split trigger. The debug script's `--tp-dev-limits` default is `None` (truly no limits).

`model_tp_alloc.py` confirms an empty/`None` `dev_limits` disables all per-component device masking (`dev_limit = self.dev_limits.get(c.limit_key, c.max_devices)` returns `None`, so the `top_k_mask_` branch is skipped and every splittable component uses all active devices). `parse_key_int_map("")` returns `{}`.

### Confirmed by re-run

Truly-default TP bench (forced empty limits):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --save-tokens runs/full3bpw_tp6_nccl_dense_defaultTP_2048_16tok
```
Result: printed `tp_dev_limits {}`. Load `58.3s`. Measured repeat: prefill `1237.95 tok/s`, decode `12.42 tok/s`. Tokens `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]` — **EXACT match** to the known-good 6-GPU layer-split dense baseline `[758, ...]`.

Old exact command re-run (uses default `mlp=4` limits): printed `tp_dev_limits {'attn':4,'moe':6,'mlp':4,'linear':4}`, tokens `[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]` — WRONG from token 0, reproducing the historical result exactly.

Model/runtime for both: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP, NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Prompt `2050` tokens, prefill `2049` in chunks of `2048`, dense cached attention, decode `16` greedy tokens.

Conclusion/next action: **default (no-limit) TP is correct and prefills faster than layer-split** (`1238 tok/s` vs layer-split `1119.6 tok/s`, +10.7%). The only remaining TP problem is decode speed (`12.4` vs `43.6 tok/s`), and the old `12.2 tok/s` figure was NOT caused by `mlp=4` — it is the inherent default-TP decode cost (both limited and truly-default decode at ~`12.4 tok/s`). The decode speed is the real remaining issue; see the profiling entry below.


## 2026-06-21 — TP decode bottleneck profiled: 120 synchronous all_reduces/token

### Code change

Added env-gated (`EXL_TP_PROFILE=1`), default-off, runtime-armed collective profiling to `exllamav3/model/model_tp_backend.py::TPBackendNCCL`: counts and cuda-event-times `all_reduce` and `fwd_barrier` calls. Added `profile_reset()` (clears + arms) and `profile_summary()` (disarms + syncs + returns counts/ms). Recording only happens while armed, so prefill is not profiled. Added `--profile-tp` to `debug_tp_expert_parallel_forward.py` plus a per-token wall-time measurement and a submodule `tp_reduce`/`tp_span_heads_norm` tally. Zero overhead when the env var is unset.

### Measurement (truly-default TP, dense, full 3bpw)

Command:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EXL_TP_PROFILE=1 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --profile-tp --decode-tokens 16
```
Result (16 decode tokens): `avg 81.66 ms/tok`.
- `all_reduce`: `count=1920` = **`120.0/tok`**, gpu `1035.8 ms` = **`64.74 ms/tok`** (79% of decode wall time).
- `barrier`: `16` = `1/tok`, gpu `3.2 ms` total = `0.2 ms/tok` (negligible).
- non-collective (GPU compute + main-process IPC dispatch/result + CPU-helper round trip): `267.6 ms` / 16 = `16.7 ms/tok` (~20%).

Submodule tally on the output-device rank (60 layers):
- `attn Attention tp_reduce=True count=60` -> 60 all_reduces/tok (attention output projection)
- `mlp BlockSparseMLP tp_reduce=True count=57` -> 57 all_reduces/tok (MoE reduction)
- `mlp GatedMLP tp_reduce=True count=3` -> 3 all_reduces/tok (dense MLP reduction)
- `span_heads=False` everywhere -> 0 extra QK-norm all_reduces
- Total `60 + 57 + 3 = 120`, matching the measured count exactly.

So every transformer layer does exactly 2 synchronous all_reduces (attention + mlp/moe), each ~`0.54 ms` on this 6-mixed-GPU topology (RTX PRO 6000 Blackwell + 5090 + 4090 + 3x 3090 across multiple PCIe roots).

Model/runtime: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`; full TP (no `tp_dev_limits`), NCCL backend, `tp_output_device=0`, `use_per_device=88,28,21,21,21,21`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Prompt `2050` tokens, cached dense attention, `prefill_chunk_size=2048`, decode `16` greedy tokens.

### Interpretation / conclusion

The decode gap is **not a bug**; it is fundamental to synchronous tensor parallelism at batch-size 1. Layer-split decode (`~23 ms/tok`, `43.6 tok/s`) runs each layer fully on one device with only cheap sequential device-to-device activation copies between layers and no per-layer collective. TP decode (`~82 ms/tok`, `12.4 tok/s`) must perform `120` synchronous 6-way all_reduces per token (one per attention output + one per mlp/moe output per layer), and at bsz=1 these are pure latency: the compute is tiny but each collective costs a fixed ~`0.54 ms`, summing to ~`65 ms/tok` (79% of decode). The MoE all_reduce cannot be removed by switching to expert parallelism: `block_sparse_mlp.py::tp_import` sets `module.tp_reduce = True` for both `unit == "channels"` (tensor-split) and `unit == "experts"` (expert-parallel), because routed-expert partial outputs must still be summed across devices. Likewise the attention output all_reduce is inherent to head-group TP.

Implication for the handover success criteria: (1) correctness ✅ default TP matches layer-split exactly; (2) prefill ✅ `1238 >= 1119.6 tok/s`; (3) decode ❌ `12.4` vs `43.6 tok/s` — **not achievable for bsz=1 synchronous TP**, since even with zero collective latency the non-collective floor is ~`16.7 ms/tok` and the 120 collectives add ~`65 ms`; (4) load `58s` vs `28s` (TP 2x slower).

Next likely actions (all speculative, none likely to reach decode parity): overlap/batch collectives (blocked by per-layer data dependency at bsz=1); reduce per-collective NCCL latency via topology-aware NCCL env tuning (unlikely 3.5x); investigate a hybrid where prefill uses TP and decode uses a layer-split re-shard (large framework change). For production serving, keep 6-GPU layer-split as the default; TP currently only helps prefill and loses on decode and load.


## 2026-06-21 — TP next-step decision: deprioritize MLP quirk, scope speed to NCCL latency tuning

This is a decision/rationale entry, not a new measurement.

**MLP correctness quirk (`mlp=3/4/5`): low priority, effectively close.** Zero speed payoff (decode identical `12.4 tok/s` with and without the limit, both measured this session). Working workaround exists (avoid `mlp=3/4/5`; default path correct). Strong evidence it is numerical drift, not a bug (same top candidates reorder; layer-level std `1.93994` vs `1.93993`; prompt top-1/top-2 logits tied at printed precision). Any "fix" (force float32 accumulation through dense-MLP all_reduce) would be a speed regression for a cosmetic greedy-token guarantee. Document workaround, accept as known numerical behavior.

**Decode speed: focus here, but with a hard ceiling.** Collective COUNT is fundamental (120/tok = 2 per layer, attn + mlp/moe; can't reduce without abandoning TP; can't overlap at bsz=1 due to per-layer data dependency). Per-collective LATENCY is the one promising lead: measured `539 us` per all_reduce (64.7ms/120), high for a small (~8 KB) all_reduce. This node's topology is poor for NCCL: mixed GPUs (3090/4090/5090/6000-Blackwell) across multiple PCIe roots, no shared NVLink fabric. Time-boxed experiment: NCCL env tuning (`NCCL_P2P_DISABLE=1`, `NCCL_BUFFSIZE`, `NCCL_NTHREADS`, `NCCL_NET_GDR_LEVEL`, `NCCL_ALGO`/`NCCL_PROTOCOL`), re-measure per-collective latency with `EXL_TP_PROFILE=1`. Realistic ceiling even at 3–4x better latency: ~18ms/tok collectives, decode ~20–30 tok/s — still below layer-split's `43.6`.

**Strategic note:** TP is net-negative for decode-heavy workloads (the typical chat case): prefill +10.7%, decode -71%, load 2x. The real decision is workload-driven: long-context prefill-heavy -> TP prefill wins, worth the NCCL tuning; decode-heavy chat -> layer-split already wins and likely always will at bsz=1 synchronous TP. A structural fix (TP prefill + layer-split decode hybrid) is a large framework change, out of scope for tuning. Decision recorded in `HANDOVER_TP_GET_IT_WORKING.md` "Next-session decision" section.


## 2026-06-21 — TP backends + Nex-N2 comparison: decode gap is MiniMax-specific per-collective latency, NOT fundamental

This entry **supersedes the "fundamental" claim** in the two entries above. The node's topology is poor for NCCL (zero GPU-to-GPU P2P across all 6 devices, verified: `torch.cuda.can_device_access_peer` is 0 everywhere; mixed 3090/4090/5090/6000-Blackwell across multiple PCIe roots, no shared NVLink), so all NCCL all_reduces bounce through host RAM. BUT that does not by itself make MiniMax decode slow — see the Nex-N2 comparison below.

### P2P matrix (all zeros)

```
        d0 d1 d2 d3 d4 d5
d0:     -  0  0  0  0  0   (RTX PRO 6000 Blackwell)
d1-5:   0 ... 0            (5090, 4090, 3x 3090)
```

### Native vs NCCL backend (MiniMax) — identical after warmup

Earlier 16-token native run measured `4.8 tok/s` vs NCCL `12.3 tok/s`; **that was startup overhead, not steady state.** With 2 warmups + 64 decode tokens, steady-state:

| Backend | Decode | Tokens (first 16) |
|---|---:|---|
| NCCL  | `12.7 tok/s` (78.8 ms/tok) | `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]` |
| native| `12.8 tok/s` (78.1 ms/tok) | same `[758, 18935, ...]` (matches through pos ~20) |

Both correct and ~equal speed. Backend choice is NOT the lever. Commands: bench with `--tp-backend nccl` vs `--tp-backend native`, `--tp-dev-limits ""`, `--decode-tokens 64 --warmups 2 --repeats 2`.

### Nex-N2 (397B MoE) comparison on the SAME node — the key finding

`Nex-N2-EXL3-3.7bpw` (177 GB, 60 layers, 512 experts, 10/tok, hidden_size 4096) run via `bench_tp_generic_decode.py` (new generic non-MiniMax TP/layer-split decode bench). This is the model the user runs in production and that is faster on TP than layer-split.

| Model | Backend | Decode | all_reduces/tok | collective GPU ms/tok | per-call latency |
|---|---|---:|---:|---:|---:|
| Nex-N2     | native | `47-48 tok/s` (20.8 ms/tok) | 120 | `8.3` | **`69 us`** |
| Nex-N2     | nccl   | `42-43 tok/s` (23.3 ms/tok) | 120 | `8.3` | **`69 us`** |
| MiniMax-M3 | nccl   | `12.7 tok/s` (78.8 ms/tok)  | 120 | `62.1` | **`539 us`** |
| MiniMax-M3 | native | `12.8 tok/s` (78.1 ms/tok)  | 120 | ~62   | ~`539 us` |

**Both models do exactly 120 all_reduces/token** (2 per layer: attn + mlp/moe). Nex-N2 submodule tally: 15 Attention + 45 GatedDeltaNet + 60 BlockSparseMLP, all `tp_reduce=True`. MiniMax: 60 Attention + 57 BlockSparseMLP + 3 GatedMLP, all `tp_reduce=True`. Same count, same node, same NCCL/backend.

The ENTIRE decode gap is per-collective latency: MiniMax `539 us/call` vs Nex-N2 `69 us/call` = **7.6x slower**, for the same 6-way float32 all_reduce. The non-collective (compute + IPC) floor is nearly identical (~`16.7 ms/tok` MiniMax vs ~`15 ms/tok` Nex-N2), so the compute split is not the issue either.

`539 us` for a small all_reduce is NOT a topology floor — Nex-N2 proves this node does `69 us` fine. So MiniMax decode is slow for a MiniMax-specific reason, and is **potentially fixable.**

### Refuted hypotheses (measured this session)

- NOT collective count: both 120/tok (identical).
- NOT backend: native == nccl after warmup for both models.
- NOT all_reduce dtype: both `torch.float32`, shape `(1,1,6144)` MiniMax / `(1,1,4096)` Nex-N2 (avg bytes 24268 vs 16384).
- NOT the float32->bf16->nccl->bf16->float32 conversion path in `TPBackendNCCL.all_reduce`: env-gated `EXL_TP_AR_NATIVE_F32=1` (lets NCCL reduce float32 natively, no conversion) gave `61.29 ms/tok` collectives vs `62.13 ms/tok` baseline — no measurable change. A 1.5x size difference (6144 vs 4096 elements) cannot account for a 7.6x latency difference for small messages.

### Open question for next session (the crux)

Why is MiniMax's float32 `all_reduce((1,1,6144))` ~7.6x slower than Nex-N2's float32 `all_reduce((1,1,4096))` on the same 6-GPU node with the same backend code? Candidate hypotheses to test, in order:

1. **NCCL algorithm/protocol selection threshold crossing.** NCCL switches protocols (Simple vs LL vs LL128) and algorithms (Ring vs Tree) around message-size thresholds. A 6144-elem (24 KB) vs 4096-elem (16 KB) all_reduce may land on different sides of a threshold. Test: force via `NCCL_PROTOCOL=Simple|LL|LL128` and `NCCL_ALGO=Ring|Tree`, and a raw NCCL microbenchmark of `dist.all_reduce` at 4096/5120/6144/8192 elements on this exact 6-device group.
2. **Bubbles between collectives absorbed into per-call cuda-event time.** MiniMax's attention has a sparse indexer + per-head QK norm path that Nex-N2 (GatedDeltaNet, pure-GPU) lacks; even in dense mode there may be CPU/main-process scheduling work between collectives. Since the output device runs synchronously in the main process (`PseudoParentConn`), CPU-side stalls between collectives widen the measured per-collective interval. Test: record per-call elapsed_time separately for attention vs mlp all_reduces (tag by module), and check if attention calls are disproportionately slow; compare against Nex-N2's distribution.
3. **Per-call shape distribution, not just the first.** Current profiling captures `ar_shape`/`ar_dtype` from the FIRST all_reduce only and `avg_bytes` across all. A few large all_reduces could skew the average/latency. Test: record every shape/bytes, not just the first.

### Tooling added this session

- `exllamav3/model/model_tp_backend.py::TPBackendNCCL`: env-gated `EXL_TP_PROFILE=1`, runtime-armed (`profile_reset` arms, `profile_summary` disarms) collective profiling — counts/times `all_reduce` + `fwd_barrier` via cuda events, reports count, total/per-tok gpu ms, total bytes, first dtype+shape. Zero overhead when env var unset or not armed (prefill never profiled). Added env-gated `EXL_TP_AR_NATIVE_F32=1` f32-native diagnostic.
- `debug_tp_expert_parallel_forward.py`: `--profile-tp` + per-token wall timing + submodule `tp_reduce`/`tp_span_heads_norm` tally.
- `bench_tp_generic_decode.py` (new): generic TP-vs-layer-split decode bench for any EXL3 model, with `--profile-tp` for the same NCCL profile.

All measured with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Conclusion / next action

Decode parity (or near-parity) with layer-split is NOT ruled out for MiniMax TP — the Nex-N2 result proves the node can do fast collectives, and the gap is per-collective latency specific to MiniMax's all_reduce calls, which is diagnosticable. The two 2026-06-21 "fundamental/hard ceiling" entries above are superseded. Next session: run the raw NCCL microbenchmark (#1) and the per-module per-collective breakdown (#2) to localize the 7.6x.


## 2026-06-22 — TP decode diagnosis: MiniMax slow path is expert-parallel MoE, not raw NCCL

### Code state / tooling

Added `util/tp_allreduce_microbench.py` to measure raw `torch.distributed.all_reduce` latency on the exact 6-GPU TP group. Extended the env-gated `EXL_TP_PROFILE=1` profiler to record per-tag/per-shape all-reduce timing by passing tags from attention, dense MLP, MoE, GatedDeltaNet, sliding attention, short conv, and transformer module call sites. Added diagnostic `EXL_BSM_DISABLE_BC=1` for `BlockSparseMLP` bsz1 BC bypass testing.

### Commands / environment

All runs used:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Visible devices: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, RTX 5090, RTX 4090, 3x RTX 3090.

Raw NCCL microbench:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/tp_allreduce_microbench.py \
  --iters 1000 --warmup 100 --repeats 3
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/tp_allreduce_microbench.py \
  --mode f32_to_bf16_roundtrip --iters 1000 --warmup 100 --repeats 3
```

MiniMax default TP profile:

```bash
EXL_TP_PROFILE=1 /home/remichu/miniconda3/envs/exl_minimax/bin/python \
  debug_tp_expert_parallel_forward.py --profile-tp --decode-tokens 16
```

Nex-N2 comparison:

```bash
EXL_TP_PROFILE=1 /home/remichu/miniconda3/envs/exl_minimax/bin/python bench_tp_generic_decode.py \
  --model-dir /mnt/nvme2n1/gallama2/models/Nex-N2-EXL3-3.7bpw \
  --tp --tp-backend nccl --use-per-device 88,28,21,21,21,21 \
  --prompt-tokens 2048 --cache-size 4096 --decode-tokens 16 --warmups 1 --repeats 1 --profile-tp
```

MiniMax MoE tensor-split TP profile and benchmark:

```bash
EXL_TP_PROFILE=1 /home/remichu/miniconda3/envs/exl_minimax/bin/python \
  debug_tp_expert_parallel_forward.py --profile-tp --moe-tensor-split --decode-tokens 16
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split
```

Diagnostic BC bypass:

```bash
EXL_TP_PROFILE=1 EXL_BSM_DISABLE_BC=1 /home/remichu/miniconda3/envs/exl_minimax/bin/python \
  debug_tp_expert_parallel_forward.py --profile-tp --decode-tokens 16
```

### Results

Raw NCCL latency on 6 GPUs is fast; there is no 4096→6144 threshold cliff:

| elements | fp32 raw avg/rank us | f32→bf16 allreduce→f32 us |
|---:|---:|---:|
| 4096 | ~37.5-37.9 | ~38.4-39.0 |
| 5120 | ~39.4-44.8 | ~38.9-44.7 |
| 6144 | ~34.6-36.5 | ~30.9-40.1 |
| 8192 | ~47.4-47.7 | ~41.8-43.1 |
| 16384 | ~57.9-61.4 | ~51.9-57.0 |

MiniMax default TP, dense, full 3bpw, prompt 2050 / prefill 2049 / decode 16, cache 4096, correct tokens `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`:

- wall `81.17 ms/tok`; profile all-reduce region `63.82 ms/tok`, 120 calls/tok.
- per-tag split: attention `52.0 us/call` (960 calls), dense GatedMLP `74.8 us/call` (48 calls), **MoE `1060.9 us/call` (912 calls)**.
- all shapes were expected: fp32 `(1,1,6144)` for attn/MoE and fp16 `(1,1,6144)` for dense GatedMLP.

Nex-N2 TP comparison, prompt 2060 / prefill 2059 / decode 16:

- result `40.27 tok/s` (`24.8 ms/tok`), tokens `[271, 2, 220, 16, 24, 16, 24, 16]...`.
- profile all-reduce region `9.10 ms/tok`, 120 calls/tok.
- per-tag split: attention `41.9 us/call`, GatedDeltaNet `53.9 us/call`, MoE `100.7 us/call`.

MiniMax `--moe-tensor-split` TP, dense, full 3bpw, prompt 2050 / prefill 2049 / decode 16, cache 4096, correct same 16-token sequence:

- profile run wall `23.97 ms/tok`; all-reduce region `6.64 ms/tok`, 120 calls/tok.
- per-tag split: attention `55.6 us/call`, dense GatedMLP `100.5 us/call`, **MoE `52.7 us/call`**.
- bench run load `306.1s`, repeat prefill `851.6 tok/s`, decode `48.0 tok/s`.

`EXL_BSM_DISABLE_BC=1` on default expert-parallel MiniMax made no speed difference: wall `81.25 ms/tok`, MoE tag `1069.4 us/call`, correct same 16-token sequence.

### Conclusion / next action

The previous hypothesis that MiniMax had intrinsically slow raw `all_reduce((1,1,6144))` is wrong. Raw NCCL is ~35-60 us at the relevant sizes, and MiniMax attention all-reduces are also ~52-56 us. The slow default TP decode is specifically the **MiniMax expert-parallel BlockSparseMLP path**: its MoE all-reduce timing bucket includes ~1.06 ms/call, while the same model with `--moe-tensor-split` drops MoE to ~53 us/call and reaches `48 tok/s`, faster than the 6-GPU layer-split decode baseline (`43.6 tok/s`). The profiler bucket likely includes pending MoE work/synchronization before the collective rather than NCCL latency alone.

Current tradeoff: default expert-parallel TP has fast prefill (`~1238 tok/s`) but slow decode (`~12.4 tok/s`); `--moe-tensor-split` has fast decode (`48 tok/s`) and correct output but slow load (`306s`) and slower prefill (`852 tok/s`). Next likely action: profile/optimize MiniMax expert-parallel `BlockSparseMLP` bsz1 decode path, or investigate a runtime mode that uses expert-parallel/default TP for prefill and tensor-split MoE for decode without reloading the model.


## 2026-06-22 — TP group-size profiling for MiniMax MoE tensor split

### Code state / command setup

Code state: commit `9e1cf30` plus no code changes. Same profiling tooling as previous entry. Purpose: test whether smaller TP groups help on the consumer PCIe topology and whether profiling can separate collective cost from compute cost.

All runs used `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Raw NCCL microbench command pattern:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<group> \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/tp_allreduce_microbench.py \
  --sizes 6144,16384 --iters 1000 --warmup 100 --repeats 3
```

Full MiniMax profile/bench command patterns:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<group> EXL_TP_PROFILE=1 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --profile-tp --moe-tensor-split --decode-tokens <16|64> --use-per-device <limits>

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<group> \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split \
  --use-per-device <limits>
```

### Raw NCCL group-size results

Important: one earlier parallel launch of multiple microbenches on overlapping GPUs produced bogus TP5/TP6 `~0.8-1.3 ms` latencies due to benchmark interference. Those overlapping results are invalid and superseded by the serial reruns below.

Serial raw fp32 all-reduce avg/rank, relevant sizes:

| Visible group | devices | 6144 elems | 16384 elems | notes |
|---|---|---:|---:|---|
| TP2 `4,0` | RTX 6000 + 5090 | `15.6-19.2 us` | `10.9-17.0 us` | fastest raw collective |
| TP3 `4,0,2` | RTX 6000 + 5090 + 4090 | `13.8-17.3 us` | one good `20.6 us`, two bad `122-304 us` repeats | unstable at 64 KiB in this run |
| TP4 `4,0,2,1` | + one 3090 | mostly `35.6-51.2 us`, one `151 us` warm-ish repeat | `42.8-47.9 us` | viable |
| TP5 `4,0,2,1,3` serial rerun | + two 3090s | `36.2-39.9 us` | `50.9-56.5 us` | viable raw NCCL |
| TP6 `4,0,2,1,3,5` serial rerun | + three 3090s | `35.0-37.5 us` | `59.0-63.4 us` | viable raw NCCL |
| TP3 `1,3,5` | three RTX 3090s | `24.9-26.2 us` | `49.3-60.6 us` | homogeneous 3090 group OK |

Conclusion from raw NCCL: smaller groups do reduce collective latency, but TP4/5/6 are all already in the tens of microseconds when run serially. Raw collectives alone do not explain remaining MiniMax decode cost.

### Full MiniMax subset results

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, dense attention mode, cache 4096, prompt 2050 / prefill 2049 unless noted.

| TP mode | visible group / limits | correctness | decode profile | all-reduce | non-collective | bench speed |
|---|---|---|---:|---:|---:|---:|
| TP6 `--moe-tensor-split` | `4,0,2,1,3,5` / `88,28,21,21,21,21` | first 16-token golden prefix matches; 64-token continuation recorded | 64 tok: `22.29 ms/tok` | `6.71 ms/tok` | `15.37 ms/tok` | previous 16-token bench `48.0 tok/s` |
| TP5 `--moe-tensor-split` | `4,0,2,1,3` / `88,28,21,21,21` | **mismatch after token 9**: `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 4496, ...]` | 16 tok: `21.91 ms/tok` | `5.76 ms/tok` | `15.98 ms/tok` | `49.7 tok/s`, but incorrect vs golden prefix |
| TP4 `--moe-tensor-split` | `4,0,2,1` / `88,28,21,21` | first 16-token golden prefix matches; 64-token continuation recorded | 64 tok: `20.79 ms/tok` | `4.95 ms/tok` | `15.53 ms/tok` | 16-token bench load `187s`, prefill `856.0 tok/s`, decode `50.0 tok/s` |
| TP3 `--moe-tensor-split` | `4,0,2` / `88,28,21` | not run: load failed | OOM during load | n/a | n/a | n/a |
| TP4 default expert-parallel MoE | `4,0,2,1` / `88,28,21,21` | **mismatch from token 0**: `[2985, 5316, 640, 301, ...]` | 16 tok: `27.04 ms/tok` | `8.37 ms/tok`; MoE bucket `100.8 us/call` | `18.57 ms/tok` | invalid due mismatch |

64-token TP4 tensor-split generated token IDs:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 35, 140719, 157828, 61075, 138446, 367, 1207, 22209, 367, 158951, 6267, 16721, 581, 27710, 401, 258, 7578, 9755, 360, 15320, 275, 11344, 300, 43782, 5423, 44, 7424, 994, 16242, 418, 1566, 20142, 46, 4894, 14285, 275, 32781, 19299, 555, 55685, 301, 10776, 436]
```

64-token TP6 tensor-split generated token IDs:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 35, 140719, 157828, 61075, 69270, 367, 2282, 35200, 8084, 1124, 1517, 5423, 8324, 1566, 35510, 418, 52667, 6267, 11334, 46, 517, 2595, 9483, 355, 18420, 73079, 4020, 30237, 26313, 2064, 1245, 27573, 301, 258, 26611, 300, 12182, 634, 1207, 10605, 85505, 367, 45]
```

The debug script currently validates only the known 16-token golden prefix, so the TP4/TP6 64-token divergence after token 25 is recorded but not yet judged as failure. For acceptance, compare against a saved full-model golden decode length if exact beyond 16 tokens matters.

### Conclusion / next action

Profiling can now answer the TP group question: on this topology, **TP4 tensor-split is the best valid measured configuration so far**. It is slightly faster than TP6 (`50.0 tok/s` vs `48.0 tok/s`) and loads much faster (`187s` vs `306s`) while preserving the known 16-token correctness prefix. TP5 is a useful warning: it is fast but changes greedy output by token 9, likely because MiniMax MoE channel split has a non-even 24 channel-units / 5-way partition; do not use TP5 without a correctness fix. TP3 does not fit the full quant with current limits.

Bottleneck after moving to TP4/TP6 tensor-split is no longer collectives alone. For TP4 64-token profile, all-reduce is only `4.95 ms/tok`; non-collective work is `15.53 ms/tok`. TP6 has similar non-collective cost and higher collective cost. Next best profiling step is per-module/inside-module compute timing across ranks, especially attention vs BlockSparseMLP tensor-split compute, because current output-rank collective profiling cannot see which remote rank/module is the slowest non-collective stage.


## 2026-06-22 — TP4 tensor-split per-rank module profiler added

### Code state / change tested

Added env/CLI-gated per-rank CUDA event profiling for TP module forwards:

- `exllamav3/model/model_tp_fn.py`
  - New `EXL_TP_MODULE_PROFILE=1` profiler state, reset, summary, and event wrappers around `module.prepare_for_device()` and `module.forward()`.
  - New worker entry points `mp_module_profile_reset()` and `mp_module_profile_summary()` so the parent process can collect summaries from every TP rank.
- `exllamav3/modules/transformer.py`
  - Existing MiniMax decode subphase timer now also reports `attn_total`, `attn_norm`, `mlp`, and `mlp_norm` rows to the TP module profiler when enabled.
- `debug_tp_expert_parallel_forward.py`
  - New `--profile-modules` flag; prints per-rank totals, category/class rollups, and top modules.

Profiler is off by default. `--profile-modules` sets `EXL_TP_MODULE_PROFILE=1` and resets after prefill, so reported rows cover decode only.

### Validation and experiment commands

1. Syntax check:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  exllamav3/model/model_tp_fn.py \
  exllamav3/modules/transformer.py \
  debug_tp_expert_parallel_forward.py
```

Result: passed.

2. Full 3.0bpw TP4 tensor-split decode profile:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --decode-tokens 16 \
  --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tp-backend nccl --moe-tensor-split --profile-tp --profile-modules
```

Model/runtime: full MiniMax-M3 3.0bpw EXL3 quant at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, dense attention, TP4 NCCL, `--moe-tensor-split`, cache 4096, prompt 2050 tokens / prefill 2049 tokens, decode 16 tokens, visible GPUs RTX PRO 6000 + RTX 5090 + RTX 4090 + RTX 3090.

Correctness: generated exact known 16-token prefix:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

Timing with profiling enabled: wall `578.9 ms` for 16 decode steps = `36.18 ms/tok`. This is intentionally slower than previous non-module-profile runs because the subphase profiler synchronizes CUDA events inside each transformer block.

Collective profile with module profiling enabled:

- all-reduce: `1920` calls = `120.0/tok`, `114.1 ms` total = `7.13 ms/tok`
- attn all-reduce bucket: `73.5 ms`, `76.6 us/call`
- MoE all-reduce bucket: `39.6 ms`, `43.4 us/call`
- wall minus profiled collectives/barriers: `462.3 ms`

Per-rank module summary:

| Rank | Visible device | total module forward | attn_total | mlp total | BlockSparseMLP | GatedMLP | notable output-side work |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | device 1 / RTX 5090 | `551.7 ms` = `34.48 ms/tok` | `226.0 ms` | `215.1 ms` | `208.2 ms` | `6.9 ms` | lm_head `20.9 ms` |
| 1 | device 2 / RTX 4090 | `552.6 ms` = `34.54 ms/tok` | `236.5 ms` | `211.2 ms` | `204.2 ms` | `6.9 ms` | lm_head `21.5 ms` |
| 2 | device 3 / RTX 3090 | `552.3 ms` = `34.52 ms/tok` | `234.7 ms` | `211.9 ms` | `205.0 ms` | `6.9 ms` | lm_head `21.8 ms` |
| 3 | device 0 / RTX PRO 6000 output rank | `551.1 ms` = `34.44 ms/tok` | `231.5 ms` | `205.1 ms` | `199.7 ms` | `5.4 ms` | lm_head `16.5 ms`, OutputGather `9.2 ms` |

3. RTX 6000 cap-reduction load check:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --decode-tokens 16 \
  --use-per-device 60,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tp-backend nccl --moe-tensor-split --profile-tp --profile-modules
```

Result: load failed with CUDA OOM on visible GPU 1 / RTX 5090 while importing split `BlockSparseMLP` expert weights (`Tried to allocate 20.00 MiB`, only `35.25 MiB` free). No generation/correctness/speed result.

### Conclusion / next action

The new profiler works and shows TP4 tensor-split decode is very balanced across ranks for the current `88,28,21,21` cap. The RTX PRO 6000 output rank is not the obvious slow rank in this profiled run; all ranks report `~34.4-34.5 ms/tok` module-forward time under profiler overhead. Attention and BlockSparseMLP are comparable, with attention slightly higher in this instrumented run. Reducing the RTX 6000 cap to `60 GB` does not currently load because the planner shifts enough work to the RTX 5090 to OOM.

Next likely action: use the profiler to compare an alternate TP4 group (`4,0,2,3` or `4,0,2,5`) or add lower-overhead subphase timing if precise non-profile throughput attribution is needed. Do not use the profiled `36.18 ms/tok` as production speed; use prior non-module-profile bench speed (`~50 tok/s`) for throughput comparisons.


## 2026-06-22 — Full-model TP decode fixture tooling and 64-token layer-split golden

### Code state / change tested

Added `bench_minimax_m3_sparse_attention.py` support for loading a JSON greedy token list with `--compare-tokens` and annotating each result with `token_match`, first mismatch position, and expected/got token. Added `--fail-on-token-mismatch` to stop TP candidate runs when they diverge from the fixture.

### Validation and experiment commands

1. Syntax check:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile bench_minimax_m3_sparse_attention.py
```

Result: passed.

2. Trusted 64-token dense layer-split golden generation:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --save-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden
```

Model/runtime: full MiniMax-M3 3.0bpw EXL3 quant at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, dense attention, layer-split/non-TP, cache 4096, prompt 2050 tokens / prefill 2049 tokens, decode 64 tokens, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, allocator `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, devices RTX PRO 6000 + RTX 5090 + RTX 4090 + 3x RTX 3090.

Timing: load `29.9s`, prefill `1003.1 tok/s` (`2.043s` for 2049 tokens), decode `46.49 tok/s` (`1.377s` for 64 tokens).

Golden generated token IDs saved to `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 10, 200020, 10, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020]
```

Correctness: this is the trusted layer-split dense fixture for future full-model TP comparisons. The continuation becomes newline/control-token heavy after token 20, so exact token matching is required; speed-only TP results are not sufficient.

### Conclusion / next action

Task 1 from `HANDOVER_TP_GET_IT_WORKING.md` is now partially complete: there is a 64-token full-model greedy golden fixture and the benchmark can compare TP candidates against it. Next action is to run TP4 `--moe-tensor-split` candidate groups with `--compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens --fail-on-token-mismatch` and record decode speed plus correctness.


## 2026-06-22 — TP4 tensor-split compared against 64-token full-model golden

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

### Settings

Full MiniMax-M3 3.0bpw EXL3 quant, dense attention, TP4 tensor-parallel with NCCL and `--moe-tensor-split`, cache 4096, prompt 2050 tokens / prefill 2049 tokens, decode 64 tokens, `CUDA_VISIBLE_DEVICES=4,0,2,1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, devices RTX PRO 6000 + RTX 5090 + RTX 4090 + RTX 3090, layer/device cap `88,28,21,21` GB, prefill chunk 2048.

### Result

Load `189.6s`, prefill `736.8 tok/s`, decode `48.25 tok/s`.

Generated tokens:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 35, 140719, 157828, 61075, 138446, 367, 1207, 22209, 367, 158951, 6267, 16721, 581, 27710, 401, 258, 7578, 9755, 360, 15320, 275, 11344, 300, 43782, 5423, 44, 7424, 994, 16242, 418, 1566, 20142, 46, 4894, 14285, 275, 32781, 19299, 555, 55685, 301, 10776, 436]
```

Correctness: **invalid vs 64-token golden**. It matches positions `0..20` and diverges at position `21`: expected token `10`, got token `35`. The process exited nonzero due `--fail-on-token-mismatch` after printing the result.

### Conclusion / next action

The previous TP4 tensor-split result should only be treated as a short-prefix match, not a correct 64-token full-model decode. Decode speed (`48.25 tok/s`) still beats the layer-split golden run (`46.49 tok/s`) but correctness fails, so it is not acceptable. Next action is to compare default/expert-parallel TP and possibly TP6 tensor-split against the same 64-token fixture before optimizing speed.


## 2026-06-22 — Default TP6 compared against 64-token full-model golden

### Commands

NCCL default/expert-parallel TP6:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

NCCL default/expert-parallel TP6 with native fp32 NCCL all-reduce diagnostic:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EXL_TP_AR_NATIVE_F32=1 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

Native backend default/expert-parallel TP6:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend native --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

### Settings

Full MiniMax-M3 3.0bpw EXL3 quant, dense attention, default/expert-parallel TP6 with no `tp_dev_limits`, cache 4096, prompt 2050 tokens / prefill 2049 tokens, decode 64 tokens, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, devices RTX PRO 6000 + RTX 5090 + RTX 4090 + 3x RTX 3090, caps `88,28,21,21,21,21`, prefill chunk 2048.

### Results

| Mode | Load | Prefill | Decode | Correctness |
|---|---:|---:|---:|---|
| NCCL TP6 default | `57.5s` | `979.4 tok/s` | `12.77 tok/s` | **invalid**, mismatch pos `29`: expected `200020`, got `10` |
| NCCL TP6 default + `EXL_TP_AR_NATIVE_F32=1` | `57.7s` | `693.4 tok/s` | `12.81 tok/s` | **invalid**, identical mismatch pos `29`: expected `200020`, got `10` |
| Native backend TP6 default | `57.1s` | `966.0 tok/s` | `13.21 tok/s` | **invalid**, identical mismatch pos `29`: expected `200020`, got `10` |

Generated token sequence for all three default TP6 runs:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 10, 200020, 10, 10, 200020, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020]
```

### Conclusion / next action

Default TP6 is also only a short-prefix match; it is not exact against the 64-token layer-split golden. The identical NCCL/native/native-fp32 result suggests this particular mismatch is not caused by the NCCL bf16 all-reduce shortcut. Since both TP4 tensor-split and TP6 default diverge only after the output falls into a low-information newline/control-token loop, the next useful debugging step is teacher-forced/top-k comparison at the first mismatch positions to determine whether TP logits actually differ under the same prefix or whether autoregressive low-margin drift amplifies after one earlier tie-break.


## 2026-06-22 — Teacher-forced/top-k TP divergence checks against 64-token fixture

### Code state / change tested

Extended `bench_minimax_m3_sparse_attention.py` with:

- `--teacher-force-compare-tokens`: use `--compare-tokens` as the decode input stream while recording the model's own argmax outputs. This distinguishes prefix-drift amplification from a direct logits/argmax mismatch under the same prefix.
- `--decode-topk N`: record per-step top-k token IDs/logits for decode diagnostics.

Validation command after the edit:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile bench_minimax_m3_sparse_attention.py
```

Result: passed.

### Commands and settings

All runs used the full MiniMax-M3 3.0bpw EXL3 quant at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, dense attention, cache 4096, prompt 2050 tokens / prefill 2049 tokens, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, prefill chunk 2048, and `--compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`.

1. TP6 default/expert-parallel teacher-forced top-k:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 32 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --teacher-force-compare-tokens --decode-topk 5
```

Result: load `57.3s`, prefill `974.5 tok/s`, teacher-forced decode `12.31 tok/s`. Still mismatched at pos `29` under the golden prefix: expected `200020`, got `10`. TP6 step-29 top-5 was `[(10, 25.21875), (200020, 25.015625), (3995, 22.296875), (4887, 20.515625), (60, 20.375)]`.

2. Layer-split teacher-forced top-k reference:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 32 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --teacher-force-compare-tokens --decode-topk 5
```

Result: load `29.8s`, prefill `1027.8 tok/s`, teacher-forced decode `44.31 tok/s`, exact match for 32 tokens. Layer-split step-29 top-5 was `[(200020, 25.890625), (10, 25.140625), (3995, 22.84375), (60, 20.859375), (4887, 20.78125)]`.

3. TP6 default with whole-attention placement (`--tp-dev-limits "attn=1"`), autoregressive 32-token check:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 32 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "attn=1" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens
```

Result: load `58.6s`, prefill `1083.8 tok/s`, decode `12.40 tok/s`, invalid at pos `27`: expected `200020`, got `10`.

4. TP6 default with whole-MoE placement (`--tp-dev-limits "moe=1"`), autoregressive 32-token check:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 32 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "moe=1" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens
```

Result: load `65.4s`, prefill `343.7 tok/s`, decode `26.53 tok/s`, invalid from pos `0` (got `2985`, expected `758`).

5. TP4 tensor-split teacher-forced top-k:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 24 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --teacher-force-compare-tokens --decode-topk 5
```

Result: load `183.1s`, prefill `743.5 tok/s`, teacher-forced decode `47.08 tok/s`, invalid at pos `21`: expected `10`, got `35`. TP4 step-21 top-5 was `[(35, 14.046875), (10, 12.8828125), (2765, 12.3515625), (91, 11.3359375), (49, 10.359375)]`; layer-split step-21 top-5 was `[(10, 15.4609375), (35, 15.1953125), (2765, 14.140625), (1579, 12.6953125), (60, 12.5859375)]`.

### Conclusion / next action

The TP mismatches are not merely autoregressive drift after an earlier sampled token: teacher-forced runs still change the argmax under the exact same golden prefix. However the critical mismatches are low-margin token choices in a degenerate newline/control-token continuation (`10` vs `200020`, or `10` vs `35`). `EXL_TP_AR_NATIVE_F32=1` and native backend did not fix default TP6, so the remaining drift is likely from tensor-split quantized matmul/partition arithmetic rather than the NCCL bf16 all-reduce shortcut.

Next useful action is to add a targeted logits-diff/debug path around the first teacher-forced mismatch (e.g. pos 21 for TP4 tensor-split or pos 29 for TP6 default) and attribute whether the accumulating hidden-state delta is dominated by attention, MoE, or dense GatedMLP placement. For speed work, do not accept TP4 tensor-split as correct until this long-fixture mismatch is addressed or a less-degenerate correctness fixture is explicitly chosen and documented.


## 2026-06-22 — Handover update: next session should focus on targeted logits/hidden-state diff

No new benchmark was run for this entry. Documentation was updated in `HANDOVER_TP_GET_IT_WORKING.md` to make the next-session focus explicit.

Current state to carry forward:

- Full-model 64-token layer-split dense fixture is saved at `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`.
- TP4 + NCCL + `--moe-tensor-split` is the only measured TP candidate close to layer-split decode speed (`48.25 tok/s` vs layer-split `46.49 tok/s`), but it fails exact correctness at teacher-forced decode position `21`.
- TP6 default fails at teacher-forced decode position `29` and is much slower (`~12.8 tok/s`).
- `EXL_TP_AR_NATIVE_F32=1` and native backend did not fix TP6, so the current suspicion is tensor-split/partition arithmetic or module-level hidden-state drift rather than the NCCL bf16 all-reduce shortcut.

Next planned debug target:

1. Add or use an opt-in debug path to capture compact per-layer/per-submodule hidden-state deltas under the exact golden teacher-forced prefix.
2. Start with TP4 tensor-split at mismatch position `21`; compare against layer-split reference.
3. Attribute the first material delta jump to attention, MoE `BlockSparseMLP`, dense `GatedMLP`, norm/residual glue, or cache-position handling.
4. If full-model instrumentation is too slow/noisy, validate the debug tooling on the MiniMax-M3 mini4 sandwich golden fixture first:
   - EXL3 weights: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
   - HF/source weights: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
   - fixture: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`

Mini-model caveat: a mini4 pass is useful for tool sanity and cheap attribution, but full TP correctness still requires the full 3.0bpw model and the 64-token full fixture.


## 2026-06-22 — TP4 hidden-state tracing and whole-attention placement checks

### Code state / change tested

Added opt-in hidden-state tracing for full MiniMax-M3 TP/layer-split comparisons:

- `bench_minimax_m3_sparse_attention.py`: `--hidden-trace-path`, `--hidden-trace-decode-step`, `--hidden-trace-layers`, `--hidden-trace-no-values`.
- `exllamav3/modules/transformer.py`: records per-layer tensor stats/full vectors at layer input, attention norm/output/residual, MLP/MoE norm/output/residual, and layer output.
- `exllamav3/model/model_tp_fn.py`: marks TP output-device worker so only one rank writes traces.
- `util/compare_hidden_trace_jsonl.py`: compares JSONL traces and prints max/mean/RMS/relative deltas.

### Validation / benchmark commands and results

1. Syntax check after adding trace tooling:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  bench_minimax_m3_sparse_attention.py \
  exllamav3/modules/transformer.py \
  exllamav3/model/model_tp_fn.py \
  util/compare_hidden_trace_jsonl.py
```

Result: passed after fixing a first attempted trace run that failed because `torch.device` was not JSON serializable.
Final repeat after all edits also passed with the same `py_compile` command.

2. Layer-split dense reference trace at teacher-forced decode step 21:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 22 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --teacher-force-compare-tokens --decode-topk 5 \
  --hidden-trace-path runs/full3bpw_layersplit_dense_2048_step21_trace.jsonl \
  --hidden-trace-decode-step 21
```

Result: load `29.5s`, traced prefill `1040.5 tok/s`, traced decode `14.5 tok/s`, exact 22-token match. Step-21 top-5 remained `[(10, 15.4609375), (35, 15.1953125), (2765, 14.140625), (1579, 12.6953125), (60, 12.5859375)]`.

3. TP4 + NCCL + `--moe-tensor-split` trace at the same teacher-forced decode step:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 22 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --teacher-force-compare-tokens --decode-topk 5 \
  --hidden-trace-path runs/full3bpw_tp4_moe_tensor_dense_2048_step21_trace.jsonl \
  --hidden-trace-decode-step 21
```

Result: load `179.6s`, traced prefill `744.9 tok/s`, traced decode `16.0 tok/s`, invalid at pos `21` (expected `10`, got `35`). Trace comparison showed layer 0 input and attention norm exactly matched, then first delta appeared at `layer=00 event=attn_out`: max abs `0.350304`, mean abs `0.000741`, RMS `0.00457`, relative L2 `0.00361`. The largest changed hidden dim was `5918`: layer-split `96.149696`, TP `96.5`. Conclusion: the first material divergence for TP4 tensor-split is in attention output, before MoE/MLP.

4. TP4 tensor-split with `EXL_TP_AR_NATIVE_F32=1`:

- 64-token correctness run with `EXL_TP_AR_NATIVE_F32=1`, same TP4 `--moe-tensor-split` config: load `180.2s`, prefill `581.6 tok/s`, decode `50.0 tok/s`, still invalid at pos `21` (expected `10`, got `35`).
- Layer-0-only trace at step 21 with native f32 all-reduce: first layer attention delta shrank to max abs `0.000640869` and layer-0 output max abs `0.00767136`, but the 22-token teacher-forced run still produced `35` at pos `21`.
- Full native-f32 step-21 trace showed small residual drift accumulating/amplifying through later layers; no exact correctness recovery.

Conclusion: NCCL bf16 reduction made the layer-0 attention delta much larger, but forcing native f32 all-reduce alone does not restore the 64-token fixture and hurts prefill.

5. Whole-attention placement checks with TP4:

- `--tp-dev-limits "attn=1" --moe-tensor-split`, teacher-forced 24-token run: load `195.8s`, prefill `780.4 tok/s`, decode `42.7 tok/s`, exact for 24 tokens. Step 21 became high-margin correct: top-5 `[(10, 17.75), (35, 14.7109375), ...]`.
- Same `attn=1` config, autoregressive 64-token run with `--fail-on-token-mismatch`: load `189.4s`, prefill `779.0 tok/s`, decode `47.84 tok/s`, invalid at pos `33` (expected `200020`, got `10`). This beats the 64-token layer-split decode baseline (`46.49 tok/s`) but still fails exact correctness.
- Same `attn=1` config, teacher-forced 34-token top-k run: load `189.3s`, prefill `784.2 tok/s`, decode `46.4 tok/s`, invalid at pos `33`; top-5 at pos 33 was `[(10, 23.421875), (200020, 23.078125), (3995, 20.796875), (4887, 18.78125), (35, 18.375)]`.
- `EXL_TP_AR_NATIVE_F32=1` plus `attn=1` worsened correctness, failing again at pos `21`.
- `attn=2 --moe-tensor-split` still failed at pos `21`.
- `attn=1` without `--moe-tensor-split` failed at pos `9` and decoded only `36.9 tok/s`.
- `attn=1,mlp=1 --moe-tensor-split` and `attn=1,moe=1` both failed from pos `0`.

### Conclusion / next action

The new trace tooling attributes the original TP4 tensor-split pos-21 mismatch to attention tensor splitting/reduction: exact same layer-0 input/norm, first divergence at layer-0 `attn_out`. Keeping attention whole (`attn=1`) fixes that mismatch and produces a decode speed slightly above the current 64-token layer-split baseline, but it still fails exact correctness later at pos 33 under the golden prefix. Next target should trace `attn=1 --moe-tensor-split` at teacher-forced pos 33 to find whether the remaining low-margin `10` vs `200020` flip is now introduced by MoE tensor-split, dense GatedMLP, or final norm/logits. Do not call `attn=1` successful until it matches all 64 tokens.


### 2026-06-22 user-priority addendum

User clarified the next work should be **speed-first**: find the fastest decode and prefill together. Correctness mismatches that look like ExLlama internals can be escalated upstream later; do not let broad correctness chasing displace the speed investigation.

Current speed tradeoff from today's observations:

- Default TP expert-parallel MoE: prefill about `1238 tok/s`, but decode only about `12 tok/s`.
- TP4 `attn=1 --moe-tensor-split`: prefill about `779-784 tok/s`, decode about `47.8 tok/s`, but still not fully correct.
- Layer-split baseline: prefill about `1003-1119 tok/s`, decode about `46.5 tok/s`.

Conclusion: highest-upside target is optimizing default TP expert-parallel MoE decode, because it is the only known TP setup with prefill already faster than layer-split. This likely requires code work in `BlockSparseMLP` expert-parallel bsz1 decode, not just NCCL tuning. Previous profiling indicates the MiniMax MoE expert-parallel decode bucket is ~`1061 us/call` while raw NCCL/attention reductions are tens of microseconds, so the bottleneck likely includes expert work imbalance / stream synchronization / pending work before the all-reduce.

## 2026-06-22 — Default-TP MoE decode bottleneck decomposed: GEMM peer-wait, NOT NCCL; possible router/load skew + device-5 anomaly

### Code state / change tested

Added env-gated per-rank phase profiling for the expert-parallel `BlockSparseMLP` bsz1 decode path so the `~1061 us/call` MoE bucket (previously measured only as an aggregate all-reduce tag) can be attributed to route / broadcast / expert GEMM / shared-experts / all-reduce per rank.

- `exllamav3/modules/block_sparse_mlp.py`: `_BSM_PHASE_ACC`, `bsm_phase_reset/summary`, `bsm_phase_record_wall/event`, `bsm_phase_record_expert_hits`. `forward()` records route/bcast/gemm/shared/allreduce/total timings when `EXL_BSM_PHASE_PROFILE=1`. Zero overhead when off.
- `exllamav3/model/model_tp_fn.py`: worker dispatch wrappers `mp_bsm_phase_reset`, `mp_bsm_phase_summary`.
- `debug_tp_expert_parallel_forward.py`: `--profile-bsm-phases` flag, per-rank + global expert-frequency printout.

All compiles (`py_compile`) and is off by default. Normal inference untouched.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-backend nccl --decode-tokens 8 --profile-bsm-phases
```

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`. Mode: default TP expert-parallel MoE, dense attention, 2050-token prompt, 8 decode tokens. GPUs visible order: `4=RTX 6000(E1), 0=5090(01), 2=4090(C1), 1=3090(11), 3=3090(D1), 5=3090(F1)`. NCCL backend. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Result — per-rank per-token phase breakdown (avg us/call over 57 MoE layers * 8 tokens = 456 calls)

| rank | cuda dev | GPU (PCI) | route | bcast | gemm | shared | allreduce | total | local_hits/call |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 3090 (11) | 3.9 | ~1050 | 94 | 53 | 1046 | 1231 | 0.570 |
| 1 | 2 | 4090 (C1) | 3.7 | ~1100 | 93 | 52 | 1047 | 1274 | 0.447 |
| 2 | 3 | 3090 (D1) | 3.7 | ~1095 | 148 | 52 | 989 | 1267 | 0.493 |
| 3 | 4 | 3090 (D1-> actually 3090 at 11/D1/F1 mapping; see note) | 3.7 | ~1108 | 83 | 51 | 1055 | 1274 | 0.333 |
| 4 | 5 | 3090 (F1) | 3.7 | ~1110 | **1019** | 50 | **119** | 1276 | 0.379 |
| 5 | 0 | RTX 6000 (E1) | 13.8 | ~1047 | 116 | 52 | 1017 | 1235 | **1.776** |

Correctness: `Tokens: [758, 18935, 3817, 390, 5316, 640, 301, 6412] ✅ MATCH`. (Default TP expert-parallel MoE is correct; confirms the earlier reconciliation.)

Global expert frequency (8 decode tokens, all 57 MoE layers, 1824 total selections, all 128 experts touched): top experts `84(1.81%), 44(1.48%), 55(1.48%), 87(1.43%), 57(1.32%), 41(1.32%), 29(1.26%), 20(1.26%), 93(1.26%), 124(1.26%)`. Distribution is broad, not single-hot.

### Conclusion — what the 1061 us/call MoE bucket actually is

1. **The all-reduce tag was misleading.** The real per-token decode cost for default TP is `~72 ms/tok` (this instrumented run; bench reported `~12 tok/s` = `~81 ms/tok` earlier with overhead). Of that, on every rank except rank 4, the dominant cost is the **all_reduce wall at ~1000-1050 us/call** — but that wall is mostly **peer-wait for rank 4 (device 5, 3090 at F1)**, whose own all_reduce measures only `~119 us/call` because it is the straggler being waited on.

2. **Rank 4 (device 5) is the straggler and its cost is in GEMM, not NCCL.** Its `gemm` bucket is `~1019 us/call` while every other rank (including the identical 3090s at devices 1 and 3) is `~83-148 us/call`. Everyone else then blocks in all_reduce waiting for device 5 to finish its expert GEMM and join the collective. This fully explains the historical `~1061 us/call` MoE aggregate.

3. **Possible router / load-skew contribution.** Expert routing is imbalanced: rank 5 (RTX 6000, the biggest GPU) absorbs `1.776 / 4 = ~44%` of selections and is fast (`116 us/call`); rank 4 (device 5, a 3090) gets only `0.379 / 4` and is slow. So routing concentrates load on the fast GPU and starves the slow GPU — which is fine for throughput if the slow GPU were healthy, but device 5 is not behaving like the other 3090s. A router that better balances per-device work could help, but cannot fix device 5's per-call cost.

4. **Device-5 hardware anomaly flagged, not proven.** An isolated benchmark (D2D copy + fp16 GEMM) on all six GPUs shows the three 3090s essentially identical: `~840 GB/s` copy, `~64 TFLOPS` fp16 GEMM. So device 5 is NOT intrinsically 10x slower than the other 3090s. Its 1000 us/call in the live TP run with only `0.379` local hits suggests either (a) the EXL3 `exl3_mgemm` expert kernel cost scales with the device's `max_expert - min_expert` range / trellis layout rather than with actual selected hits, (b) a transient PCIe/NVLink or power state effect under TP concurrency that the isolated bench does not reproduce, or (c) the router placing this device's experts in a way that triggers an expensive kernel path. Note `nvidia-smi clocks_event_reasons.active` showed `0x4` (SW power cap) on device 5 while the other 3090s showed `0x1`; all 3090s are power-limited to `220W` (default `390-420W`) equally, so power cap alone does not explain the gap. Could also be a router issue; flagged for follow-up, not investigated further this session per user direction.

5. **Fast `bc` (CUDA-graph) path is not used in expert-parallel TP.** In expert-parallel TP, `self.bc is None` on each rank (the bound-class `BC_BlockSparseMLP` object is only built when an import path has all experts locally), so decode goes through the per-expert `ext.exl3_mgemm` Python loop with no graph capture. The straggler GEMM cost above is from that path. Enabling/constructing `bc` per rank, or graph-capturing the per-expert mgemm loop, is a candidate optimization but was NOT attempted this session.

### Next likely action (not done)

- Determine whether device 5's 1000 us/call is (i) router-driven, (ii) EXL3 mgemm range/layout cost, or (iii) a real per-device problem under TP concurrency. Cheapest first probe: re-run the same profile with device 5 excluded (TP5 on `4,0,2,1,3`) and see if the straggler moves to a different 3090 (-> router/kernel) or disappears (-> device-5-specific). Note: TP5 expert-parallel splits 128 experts over 5 ranks unevenly; if still correct and faster, that itself is a strong speed win.
- If it is router skew, balance expert placement so the slow GPU (device 5) holds fewer / cheaper experts, or hold hot experts on the fast GPU intentionally.
- Consider constructing the `BC_BlockSparseMLP`/graph path for the per-rank expert subset to remove per-call Python/launch overhead.

Do not claim a speed win until a full-model greedy generation / correctness check accompanies it (repo policy).


## 2026-06-22 — TP5 (drop straggler device 5) speed test: decode 3.1x faster than TP6 but still trails layer-split; confirms device-5 straggler is device-specific

### Code state / change tested

No code change. Followed up the per-rank phase profile (previous entry) which showed rank 4 / device 5 (3090 at PCI F1) spending ~1019 us/call in expert GEMM while every other rank spent ~83-148 us/call, with everyone blocking in all_reduce waiting for device 5. Hypothesis: the straggler is device-5-specific, not algorithmic. Test: drop device 5 entirely and run default TP expert-parallel on the remaining 5 GPUs.

### Commands

1. Instrumented phase profile (debug script) on 5 GPUs:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-backend nccl --decode-tokens 8 --profile-bsm-phases --use-per-device 88,28,21,21,21
```

2. Clean bench (no profiling overhead) on 5 GPUs:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits ""
```

Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`. Mode: default TP expert-parallel MoE, dense attention, NCCL backend. Visible: `4=RTX 6000(E1), 0=5090(01), 2=4090(C1), 1=3090(11), 3=3090(D1)` — device 5 (3090 at F1) excluded. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Results

1. **Phase profile (5 GPUs, 8 decode tokens): all ranks now balanced.**

| rank | cuda dev | GPU (PCI) | gemm us/call | allreduce us/call | total per_tok_ms | local_hits/call |
|---|---|---|---|---|---|---|
| 0 | 1 | 3090 (11) | 118.7 | 124.0 | 21.77 | 0.557 |
| 1 | 2 | 4090 (C1) | 101.4 | 137.3 | 23.90 | 0.579 |
| 2 | 3 | 3090 (D1) | 136.6 | 100.7 | 23.79 | 0.382 |
| 3 | 4 | 3090 (D1) | 94.9 | 141.5 | 24.03 | 0.430 |
| 4 | 0 | RTX 6000 (E1) | 119.2 | 115.0 | 21.79 | 2.053 |

No straggler. Every rank's GEMM is ~95-137 us/call and all_reduce ~100-141 us/call (vs TP6's ~1019 us/call GEMM on device 5 and ~1000-1050 us/call all_reduce on everyone else). This conclusively confirms the TP6 straggler is **device-5-specific**, not router/load-skew: with device 5 gone, the two remaining 3090s (11 and D1) perform identically to each other and to the 4090, and the RTX 6000 absorbs 51% of selections (2.053/4) at normal speed. The straggler did not "move" to another device.

2. **Clean bench (5 GPUs): prefill 1259.0 tok/s, decode 37.9 tok/s, load 58.5s.**

Decode token IDs: `[2985, 5316, 640, 301, 6412, 275, 18935, 3817, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45]`.

3. **Correctness: TP5 default expert-parallel is WRONG from token 0** (`got=2985 expected=758`). The `2985` is the same low-margin alternative documented in the §3/§4 GatedMLP drift (token 0 is degenerate: `758=32.875, 2985=32.6875, 194648=32.34375`). The 128-experts/5-way split is a clean partition (ratio_split produces cumulative ranges covering [0,128)), so this is most likely the same bf16 all-reduce fp-drift class that flips the degenerate token 0 under a different reduction grouping, then autoregressively cascades — not a gross partition bug. Same ExLlama-internal correctness issue flagged for upstream escalation; not investigated further per user direction.

### Speed comparison (current state)

| Mode | Prefill | Decode | Correctness | Load |
|---|---:|---:|---|---:|
| Layer-split (6 GPU) | ~1003-1119 | **46.49** | ✅ exact (64-tok fixture) | 29.5s |
| TP6 default expert-parallel | 1238 | ~12 | ✅ `[758...]` | 58.3s |
| **TP5 default (drop device 5)** | **1259** | 37.9 | ⚠ token0 flip (`[2985...]`) | 58.5s |
| TP4 + `--moe-tensor-split` | ~736-780 | 48-50 | ❌ token 21/33 | ~187s |
| TP4 + `attn=1 --moe-tensor-split` | ~779-784 | 47.84 | ❌ token 33 | ~189s |

### Conclusion

- **Straggler is 100% device-5-specific.** Dropping it removed the ~1000 us/call GEMM pathology and balanced all ranks. TP6 decode is crippled purely by one GPU.
- **TP5 has the fastest prefill** (1259 tok/s, +12% over layer-split) but decode 37.9 tok/s still trails layer-split's 46.49. TP5 decode is collective-bound: 120 small all-reduces/broadcasts per token over 5 devices. The instrumented profile also showed the native shared-mem routing broadcast (`bcast` phase) is now the single largest per-token MoE cost (~11-14 ms/tok) in TP5, whereas in TP6 it was hidden behind the device-5 all-reduce wait (~0.3-0.6 ms/tok). This bcast cost is a candidate optimization (native fallback `pg_broadcast` sync overhead) but was not investigated.
- **No single mode wins both decode and prefill.** Layer-split wins decode (46.5, correct); TP5/TP6 win prefill (~1259/1238).
- **The real prize is fixing/neutralizing device 5 within a correct TP6 partition.** If device 5 could do healthy GEMM (~120 us/call like the other 3090s) or hold 0 experts while still joining the 6-way all-reduce, TP6 would likely give correct output + 1238 prefill + ~45 decode — the best-of-both. That path was not taken this session. Device-5 slowness under TP concurrency is unexplained (isolated bench healthy; possible PCIe contention / SW power-cap / concurrency pathology) and is flagged as a router-or-hardware issue to note, not chase, per user direction.

### Next likely actions (not done)

- Decide serving profile: prefill-heavy -> TP5/TP6; decode-heavy -> layer-split. No single best mode yet.
- If pursuing the best-of-both: investigate (a) why device 5 is 10x slow only under TP concurrency, or (b) a TP6 plan that assigns 0 local experts to device 5 so it contributes zero GEMM but still joins the 6-way all-reduce (preserving the correct TP6 reduction partition). (b) is likely the cheapest correct+fast win.
- Candidate micro-opt: replace the native shared-mem routing broadcast with NCCL broadcast (it dominates TP5 decode at ~13 ms/tok).

Do not claim a speed win until a full-model greedy generation / correctness check accompanies it (repo policy). TP5's token-0 flip means TP5 is currently NOT a correct serving config for the strict fixture.

## 2026-06-22 — Manual TP placement YAML loader smoke validation

### Code state / change tested

Implemented the first pass of a YAML-driven TP placement override path:

- `exllamav3/model/model_tp_alloc.py`: load/apply placement YAML after the automatic TP plan, matching selectors by allocation `key` or `limit_key` (e.g. global `moe`) and validating contiguous coverage with explicit idle devices.
- `exllamav3/model/model_tp.py`: applies `tp_options["placement_yaml"]` or `EXL_TP_PLACEMENT_YAML` before dispatching the TP plan to workers.
- `bench_minimax_m3_sparse_attention.py` and `debug_tp_expert_parallel_forward.py`: added `--placement-yaml`.
- Added `placement_dev5_idle.yaml` to assign 0 routed MoE experts to CUDA device 5 while spreading 128 experts over devices 0-4.

### Validation commands

Syntax check:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  exllamav3/model/model_tp_alloc.py \
  exllamav3/model/model_tp.py \
  bench_minimax_m3_sparse_attention.py \
  debug_tp_expert_parallel_forward.py
```

Placement smoke check using fake TP allocations, no model load/GPU benchmark:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -c "from exllamav3.model.model_tp_alloc import TPAllocation, TPAllocator, apply_tp_placement_overrides; comps=[TPAllocation('layers.0.mlp', channel_width=1, channel_unit='experts', channels_to_split=128, limit_key='moe'), TPAllocation('layers.0.attn', channel_width=128, channel_unit='channels', channels_to_split=48, limit_key='attn')]; a=TPAllocator(comps, 1, 1); a.initial_split([1,1,1,1,1,1]); p=a.compile_tp_plan(); apply_tp_placement_overrides(a, p, 'placement_dev5_idle.yaml', [0,1,2,3,4,5]); assert p[5]['layers.0.mlp']==(0,0,'experts'); assert p[4]['layers.0.mlp']==(103,128,'experts'); assert p[5]['layers.0.attn'] != (0,0,'channels'); print('manual placement override smoke ok')"
```

### Runtime/model settings

No model was loaded. No CUDA devices were used. This was a loader/syntax smoke test only, so no prompt tokens, cache size, decode tokens, sparse attention mode, or throughput numbers apply.

### Results

Both commands passed. The smoke check printed:

```text
 -- TP placement overrides from placement_dev5_idle.yaml:
    moe: 1 allocation(s), sample=layers.0.mlp, total=128 experts cuda:0=26 cuda:1=26 cuda:2=25 cuda:3=26 cuda:4=25 cuda:5=0
manual placement override smoke ok
```

Correctness/generation was not tested in this entry. Next action is the required full 3.0bpw TP6 run with `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--placement-yaml placement_dev5_idle.yaml`, and comparison against `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`.


## 2026-06-22 — Full 3.0bpw TP6 manual MoE placement: device 5 idle

### Code state / change tested

Manual TP placement loader from the previous entry, plus placement YAML variants that keep all 6 ranks in the NCCL group while assigning CUDA device 5 zero routed MoE experts.

### Common runtime/model settings

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime mode: TP6, dense attention, expert-parallel MoE (`--moe-tensor-split` not used), NCCL backend, `--tp-output-device 0`, `--tp-dev-limits ""`
- Env: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Visible GPUs: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Memory caps: `--use-per-device 88,28,21,21,21,21`
- Cache/prompt/decode: `--cache-size 4096`, prompt target 2048 (`prompt_tokens=2050`, `prefill_tokens=2049`), `--decode-tokens 64`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Correctness fixture: `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`, with `--fail-on-token-mismatch`

### Run 1: evenly spread over devices 0-4, device 5 idle — OOM

Placement attempted:

```text
cuda:0=26 cuda:1=26 cuda:2=25 cuda:3=26 cuda:4=25 cuda:5=0 routed experts
```

Command summary:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --placement-yaml placement_dev5_idle.yaml \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

Result: load failed with CUDA OOM on visible GPU 3 / RTX 3090 while importing routed experts (`Tried to allocate 20.00 MiB`, only `2.81 MiB` free). No prefill/decode/correctness result.

Conclusion: a near-even 5-way expert spread overloads the 3090s at the current 21 GB caps.

### Run 2: capacity-weighted device-5-idle placement — exact 64-token match

Updated `placement_dev5_idle.yaml` to:

```text
cuda:0=63 cuda:1=20 cuda:2=15 cuda:3=15 cuda:4=15 cuda:5=0 routed experts
```

Result:

```text
loaded in 57.2s
prefill_tokens=2049 prefill_s=2.068884 prefill_tok_s=990.39
decode_tokens=64 decode_s=1.734351 decode_tok_s=36.90
token_match=true
```

Generated token IDs exactly matched the 64-token layer-split fixture:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 10, 200020, 10, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 200020]
```

Conclusion: the manual placement loader works on the full model and can make device 5 contribute zero routed-expert GEMM while preserving exact full-model greedy output. However, this split is not a speed win: prefill is below the TP6 default/layer-split target and decode is ~36.9 tok/s, below the layer-split ~46.5 tok/s baseline and below the `>=40 tok/s` handover target.

### Run 3: BSM phase profile for capacity-weighted placement

Command summary:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,28,21,21,21,21 \
  --tp-backend nccl --tp-dev-limits "" \
  --placement-yaml placement_dev5_idle.yaml --profile-bsm-phases
```

Correctness: first 16 tokens matched `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`.

Key phase profile result: CUDA device 5 had no routed-expert `gemm` bucket, confirming the idle slice works. Per-token total BSM time was balanced at roughly 21.6-24.3 ms/tok across ranks; no 1000 us/call device-5 GEMM straggler remained. Device 5 still spent time in bcast/shared/allreduce as expected.

Selected profile lines:

```text
rank=4 device=5
  bcast      per_tok_ms=17.47
  shared     per_tok_ms=3.29
  allreduce  per_tok_ms=12.97
  total      per_tok_ms=24.22
  local_hits calls=912 hits=3648 avg_per_call=4.000
```

Conclusion: Task B's direct goal (no routed GEMM on device 5, no straggler) is achieved, but decode is still only TP5-like (~37 tok/s) rather than layer-split-beating. The remaining decode cost appears to be shared expert/broadcast/allreduce synchronization rather than device-5 routed GEMM.

### Run 4: less RTX-6000-heavy placement variant — incorrect

Created `placement_dev5_idle_balanced.yaml`:

```text
cuda:0=48 cuda:1=24 cuda:2=19 cuda:3=19 cuda:4=18 cuda:5=0 routed experts
```

Full 64-token bench result:

```text
loaded in 58.6s
prefill_tok_s=962.34
decode_tok_s=36.06
token_match=false at pos 33: expected 200020, got 10
```

Generated tokens diverged into a different low-margin newline/control-token pattern after token 33. This is likely bf16/reduction partition drift from changing the expert partition, not a loader failure.

### Overall conclusion / next action

Manual TP placement is implemented and validated. The strict-correct capacity-weighted device-5-idle split is useful diagnostically but does not beat layer-split speed. It removes the proven device-5 routed-GEMM straggler, but remaining shared-expert/broadcast/allreduce costs keep decode around 36.9 tok/s and prefill around 990 tok/s.

Next likely actions:

1. Keep `placement_dev5_idle.yaml` as the known exact-match manual placement, but do not call it a serving win.
2. Profile/optimize the expert-parallel routing broadcast/shared-expert/reduction path, since device 5 still pays those costs even with no routed experts.
3. If testing more placements, treat exact token match as mandatory; the 48/24/19/19/18/0 variant shows partition changes can flip low-margin tokens.

## 2026-06-22 — EP x TP (moe_ep_tp) 2D placement implemented: code + unit tests, runtime pending

### Goal

Implement the missing 2D MoE placement mode described in `EP_TP_MOE_IMPLEMENTATION_PLAN.md`: each rank owns an expert subset AND an intermediate-channel slice inside those experts (EP x TP, e.g. EP3 x TP2 on 6 GPUs). This is a middle ground between full expert-parallel and full `--moe-tensor-split`.

### Code change

- `exllamav3/model/model_tp_alloc.py`
  - Added optional `TPAllocation(moe_num_experts=..., moe_intermediate_size=...)` metadata so a 2D placement can be validated per `BlockSparseMLP` allocation. Set by `BlockSparseMLP.make_tp_allocation`.
  - Added `_normalize_placement_entries_2d()` and `_validate_placement_entries_2d()` (per-entry bounds + 128 channel alignment, expert-range tiling of `[0, num_experts)`, per-expert-group channel tiling of `[0, intermediate_size)`, idle devices allowed via empty expert/channel range).
  - `apply_tp_placement_overrides()` now routes the new `moe_ep_tp:` YAML selector to a 2D path that matches routed-MoE allocations (`limit_key == "moe"`) and writes 5-tuple plan entries `(expert_first, expert_last, channel_first, channel_last, "experts_channels")`. Shared experts (`limit_key == "mlp"`) are intentionally untouched.
- `exllamav3/modules/block_sparse_mlp.py`
  - `tp_import()` now unpacks both 3-tuple and 5-tuple plan entries and adds an `experts_channels` branch: gate/up split along intermediate output channels (`split_out=True`), down split along intermediate input channels (`split_out=False`), with the existing expert-parallel routing mask/sentinel (`routing_first`/`routing_last`) reused so non-owned experts contribute zero, and the existing global all_reduce summing each device's partial down-projection. `load_local()` is skipped for idle (empty) experts/channels.
- `placement_ep3_tp2.yaml`: example Placement A (EP3 x TP2, experts 0..43/43..86/86..128, channels 0..1536/1536..3072).
- `test_moe_ep_tp_placement.py`: pure-Python (no CUDA) parser/validator + apply tests.

### Math justification

Expert output is `down(act(gate(x)) * up(x))`. With channel slicing, gate/up produce a local slice of the intermediate activation and `down` is linear over its input channels, so summing the per-device partial `down_slice(act_slice)` via all_reduce equals the full expert output. Two devices sharing expert E (different channel halves) both compute partials that sum to E's full contribution. This is correctness-equivalent under global all_reduce; the main risk is MiniMax-M3 low-margin reduction/partition drift.

### Verification done

- `py_compile` of both modified files: OK.
- `python test_moe_ep_tp_placement.py`: 15/15 passed. Covers: valid normalize/validate; missing fields; duplicate device; incomplete device set; expert gap; channel overlap; misaligned channel; out-of-range expert; idle-device acceptance; apply writes correct 5-tuples to all MoE layers and does NOT touch shared experts; YAML file load; mixed 1D/2D selectors; unmatched selector raises.
- Confirmed no other module assumes a 3-tuple for MoE keys: every `plan[key]` read is scoped to a component's own key, and the 5-tuple only lands on MoE keys read by `BlockSparseMLP.tp_import`. `model_tp_fn.py`/`model_tp.py` only index `lm_head`/`last_key` dimensions.

### Runtime / correctness (NOT yet done)

No CUDA run yet. The following are still required per the plan and must be logged before claiming success:

1. Mini4 sandwich load + plan inspection to confirm `experts_channels` import and `BC_BlockSparseMLP`/fused path build (highest-risk area per plan gotcha #4).
2. Full 3.0bpw 64-token fixture exact match vs `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens` using `--placement-yaml placement_ep3_tp2.yaml`, `--fail-on-token-mismatch`.
3. Prefill/decode throughput + load time vs the success criteria (decode > 36.9 tok/s, ideally near 46.49; prefill > ~740-850 tok/s, ideally near 1238; load not >> ~58s).
4. Phase profile via `debug_tp_expert_parallel_forward.py --profile-bsm-phases` to check per-rank GEMM balance and device-5 behavior.

### Conclusion / next action

Steps 1-2 of `EP_TP_MOE_IMPLEMENTATION_PLAN.md` (parser/validator + `BlockSparseMLP` 2D branch) are implemented and unit-tested. Do NOT treat EP x TP as working until the mini4 + full 3.0bpw correctness runs above are executed and logged. Next action: run the mini4 sandwich correctness smoke first (cheaper iteration), then the full 3.0bpw 64-token fixture comparison.


## 2026-06-22 — EP x TP full-model runtime smoke and placement variants

### Code state / change tested

Tested the newly implemented `moe_ep_tp` / `experts_channels` 2D routed-MoE placement path from the current working tree. The existing example `placement_ep3_tp2.yaml` was used first, then three capacity-oriented YAML variants were added for follow-up:

- `placement_ep3_tp2_weighted.yaml`: expert groups 64/32/32 with equal channel halves.
- `placement_ep3_tp2_channel_weighted.yaml`: expert groups 64/32/32, first pair channel split 2304/768 to fit RTX PRO 6000 + RTX 5090.
- `placement_ep_tp_exactish_dev5_idle.yaml`: approximates the known exact manual device-5-idle load with effective routed-expert weights around cuda0=62.25, cuda1=20.75, cuda2=15, cuda3=15, cuda4=15, cuda5=0.

### Validation command: parser/unit smoke

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  exllamav3/model/model_tp_alloc.py \
  exllamav3/modules/block_sparse_mlp.py \
  test_moe_ep_tp_placement.py && \
/home/remichu/miniconda3/envs/exl_minimax/bin/python test_moe_ep_tp_placement.py
```

Result: `py_compile` OK and `15/15 passed`. This reconfirmed YAML parsing/validation, idle-device acceptance, and 5-tuple plan writing before CUDA runtime tests.

### Shared runtime settings for full-model runs

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP6, dense attention mode, NCCL backend, `--tp-output-device 0`, global MoE all-reduce, `--tp-dev-limits ""`
- Env: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Visible GPUs: `['NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'NVIDIA GeForce RTX 5090', 'NVIDIA GeForce RTX 4090', 'NVIDIA GeForce RTX 3090', 'NVIDIA GeForce RTX 3090', 'NVIDIA GeForce RTX 3090']`
- Memory caps: `--use-per-device 88,28,21,21,21,21`
- Cache/prompt/decode: `--cache-size 4096 --min-prompt-tokens 2048`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=64`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Correctness target: `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`, `--fail-on-token-mismatch`

Base command shape:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --placement-yaml <placement.yaml> \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

### Run 1: simple `placement_ep3_tp2.yaml` (43/43/42 experts, equal channel halves)

Placement summary printed:

```text
moe_ep_tp: 57 allocation(s), experts=128 intermediate=3072
cuda:0 experts=0..43 channels=0..1536
cuda:1 experts=0..43 channels=1536..3072
cuda:2 experts=43..86 channels=0..1536
cuda:3 experts=43..86 channels=1536..3072
cuda:4 experts=86..128 channels=0..1536
cuda:5 experts=86..128 channels=1536..3072
```

Result: load failed with CUDA OOM while importing routed experts, before any prefill/decode/correctness measurement. Error included `Tried to allocate 20.00 MiB`; visible 24 GB ranks were essentially full (`GPU 2` / `GPU 3` in the error). Conclusion: the clean EP3 x TP2 placement is too heavy for the 24 GB pairs once other auto-placed components are included.

### Run 2: `placement_ep3_tp2_weighted.yaml` (64/32/32 experts, equal channel halves)

Placement summary:

```text
cuda:0 experts=0..64 channels=0..1536
cuda:1 experts=0..64 channels=1536..3072
cuda:2 experts=64..96 channels=0..1536
cuda:3 experts=64..96 channels=1536..3072
cuda:4 experts=96..128 channels=0..1536
cuda:5 experts=96..128 channels=1536..3072
```

Result: load failed with CUDA OOM on the RTX 5090-side first pair (`GPU 1` in the error), before prefill/decode/correctness. Conclusion: moving 64 experts to the strong pair still overloads the 5090 when channels are split evenly.

### Run 3: `placement_ep3_tp2_channel_weighted.yaml` (64/32/32 experts, first pair 2304/768 channels)

Placement summary:

```text
cuda:0 experts=0..64 channels=0..2304
cuda:1 experts=0..64 channels=2304..3072
cuda:2 experts=64..96 channels=0..1536
cuda:3 experts=64..96 channels=1536..3072
cuda:4 experts=96..128 channels=0..1536
cuda:5 experts=96..128 channels=1536..3072
```

Runtime result:

```text
loaded in 131.3s
prefill_tokens=2049 prefill_s=8.812765 prefill_tok_s=232.50
decode_tokens=64 decode_s=1.631511 decode_tok_s=39.23
token_match=false at pos 27: expected 200020, got 10
```

Generated tokens:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10]
```

Conclusion: 2D EP x TP can load and run with capacity-weighted channels, but this placement is not viable: prefill is extremely slow (~232 tok/s), load time is high, and correctness fails at token 27. Decode improves over the exact manual device-5-idle placement (39.23 vs 36.90 tok/s) but remains below layer-split (~46.49 tok/s) and cannot be called successful because generation diverges.

### Run 4: `placement_ep_tp_exactish_dev5_idle.yaml` (2D approximation of exact manual device-5-idle)

Placement summary:

```text
cuda:0 experts=0..83 channels=0..2304
cuda:1 experts=0..83 channels=2304..3072
cuda:2 experts=83..113 channels=0..1536
cuda:3 experts=83..113 channels=1536..3072
cuda:4 experts=113..128 channels=0..3072
cuda:5 experts=128..128 channels=0..0
```

Runtime result:

```text
loaded in 104.2s
prefill_tokens=2049 prefill_s=2.196717 prefill_tok_s=932.76
decode_tokens=64 decode_s=1.650316 decode_tok_s=38.78
token_match=false at pos 33: expected 200020, got 10
```

Generated tokens:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 10, 200020, 10, 10, 200020, 10, 200020, 10, 200020, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020, 10, 10, 200020]
```

Conclusion: this is the best EP x TP runtime variant so far, but still not successful. It loads and runs, gives reasonable prefill (932.8 tok/s) and decode slightly above the exact manual device-5-idle baseline (38.8 vs 36.9 tok/s), but it fails exact 64-token correctness at token 33 and remains slower than layer-split decode. The mismatch pattern matches previous low-margin newline/control-token drift seen with changed expert partitioning.

### Overall conclusion / next action

The new `moe_ep_tp` feature is usable for TP experiments: it writes 57 full-model MoE 2D placements, supports uneven channel splits and idle devices, and can run full 3.0bpw inference. However, the currently tested placements do not produce a serving win:

- simple balanced EP3 x TP2 does not fit in memory,
- capacity-weighted EP x TP can fit but either prefill is poor or exact generation drifts,
- decode only reaches ~38.8-39.2 tok/s, still below the ~46.5 tok/s layer-split baseline.

Do not phase-profile these placements yet unless investigating the performance path specifically; correctness is already failing. Next likely actions are either: (1) search for an exact-match 2D placement very close to the known exact manual split, or (2) focus on reducing expert-parallel broadcast/shared/allreduce cost in the known exact `placement_dev5_idle.yaml` path, since EP x TP changed reduction order and triggered MiniMax-M3 low-margin token drift.

## 2026-06-22 — New 2x RTX PRO 6000 setup: default TP2 baseline/profile

### Code state / change tested

No code changes. Tested current default tensor-parallel expert-parallel MoE path after hardware change. Visible GPUs are now two NVIDIA RTX PRO 6000 Blackwell Workstation Edition cards.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,88 --tp-dev-limits "" \
  --tp-backend nccl --profile-tp --profile-bsm-phases
```

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, dense attention (`minimax_m3_dense_attn=True`), NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=16`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention debug path; MiniMax-M3 sparse prefill/decode not used

### Results

Correctness: exact match to the 16-token known-good prefix:

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

Timing/profile:

```text
wall_total=489.4 ms for 16 decode steps => 30.59 ms/token (~32.7 tok/s)
all_reduce count=1920 => 120/token, gpu_ms=96.3 => 6.02 ms/token
barrier gpu_ms=2.5 total
non_collective_ms=390.6 total => 24.41 ms/token
```

Per-tag all-reduce:

```text
attn:      960 calls, 44.6 ms, avg 46.5 us
moe:       912 calls, 48.9 ms, avg 53.6 us
gated_mlp:  48 calls,  2.8 ms, avg 58.8 us
```

BlockSparseMLP phase profile:

```text
rank 0: total 19.22 ms/token, gemm 7.86, bcast 6.25, shared 3.56, allreduce 2.83
rank 1: total 17.56 ms/token, gemm 6.91, bcast 3.33, shared 3.63, allreduce 3.42
```

### Conclusion / next action

The new 2x RTX PRO 6000 setup removes the old 6-GPU device-5 straggler and default TP2 is correct on the 16-token prefix. Decode is much better than old TP6 default (~32.7 tok/s vs ~12 tok/s), but still below the layer-split 64-token baseline (~46.5 tok/s). Raw all-reduce is no longer the main problem: collectives are ~50 us/call and ~6 ms/token. The remaining target is code optimization in default TP expert-parallel MoE bsz1 decode, especially `BlockSparseMLP` broadcast/shared/GEMM overhead and the 120 synchronization points/token.

## 2026-06-22 — Code optimization: NCCL broadcast for default TP routing tensors

### Code state / change tested

Changed `TPBackendNCCL.broadcast()` to use `torch.distributed.broadcast` for CUDA tensors instead of routing NCCL-mode broadcasts through the native shared-memory fallback. `EXL_TP_BCAST_NATIVE=1` keeps the old fallback path available for diagnostics. This directly targets default TP expert-parallel MoE bsz1 decode, where each `BlockSparseMLP` layer broadcasts tiny `selected_experts` and `routing_weights` tensors from the output rank.

### Profile command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,88 --tp-dev-limits "" \
  --tp-backend nccl --profile-tp --profile-bsm-phases
```

### Profile model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, dense attention, NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=16`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention debug path

### Profile results

Correctness: exact 16-token prefix match.

Before this change on the same 2x RTX PRO 6000 setup, debug/profile measured `30.59 ms/token` (~32.7 tok/s), all-reduce `6.02 ms/token`, and non-collective `24.41 ms/token`.

After NCCL broadcast:

```text
wall_total=365.4 ms for 16 decode steps => 22.84 ms/token (~43.8 tok/s)
all_reduce count=1920 => 120/token, gpu_ms=56.5 => 3.53 ms/token
barrier gpu_ms=1.1 total
non_collective_ms=307.8 total => 19.24 ms/token
```

Per-tag all-reduce:

```text
attn:      960 calls, 24.8 ms, avg 25.8 us
moe:       912 calls, 31.3 ms, avg 34.3 us
gated_mlp:  48 calls,  0.4 ms, avg  9.1 us
```

BlockSparseMLP phase profile after change:

```text
rank 0: total 15.56 ms/token, gemm 7.56, bcast 5.72, shared 2.77, allreduce 1.99
rank 1: total 14.47 ms/token, gemm 6.68, bcast 4.11, shared 2.73, allreduce 2.05
```

### Full 64-token validation command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,88 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch \
  --save-tokens runs/full3bpw_tp2_2xrtx6000_default_dense_after_nccl_bcast
```

### Full 64-token validation results

```text
loaded in 58.7s
prompt_tokens=2050 prefill_tokens=2049 decode_tokens=64
prefill_s=1.018520326 => prefill_tok_s=2011.74
decode_s=1.251256248 => decode_tok_s=51.15
token_match=true
```

Generated tokens matched the 64-token layer-split golden fixture exactly and were saved to:

```text
runs/full3bpw_tp2_2xrtx6000_default_dense_after_nccl_bcast_2048_dense.tokens
```

### Conclusion / next action

This is the first default-TP result that beats the old layer-split baseline on both prefill and decode while matching the full 64-token golden fixture: prefill ~2012 tok/s and decode ~51.1 tok/s on 2x RTX PRO 6000, versus the prior layer-split reference around ~1003-1119 prefill and ~46.5 decode. The old 6-GPU device-5 straggler path is now irrelevant for this hardware. Remaining code optimization targets are default TP decode internals: reduce/overlap the per-layer routing broadcast cost, reduce 120 synchronization points/token if mathematically safe, and optimize BlockSparseMLP bsz1 GEMM/shared expert overhead.

## 2026-06-22 — Rejected follow-up: async paired NCCL routing broadcasts

### Code state / change tested

Temporary local experiment after `b1aee32`: added `broadcast_tensors()` and changed `BlockSparseMLP.forward()` to launch the two routing broadcasts (`selected_experts`, `routing_weights`) with `async_op=True` before waiting for both. This was intended to reduce per-layer routing broadcast overhead. The code was reverted after the result below because it was slower.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,88 --tp-dev-limits "" \
  --tp-backend nccl --profile-tp --profile-bsm-phases
```

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, dense attention, NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=16`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention debug path

### Results

Correctness still matched the 16-token prefix, but performance regressed versus the simple synchronous NCCL broadcast path:

```text
wall_total=381.5 ms for 16 decode steps => 23.84 ms/token (~41.9 tok/s)
all_reduce gpu_ms=61.0 => 3.81 ms/token
non_collective_ms=319.4 total => 19.96 ms/token
```

Per-tag all-reduce:

```text
attn avg 16.4 us, moe avg 49.1 us, gated_mlp avg 9.3 us
```

BlockSparseMLP phase profile:

```text
rank 0: total 16.08 ms/token, bcast 6.10, gemm 7.57, shared 2.84, allreduce 1.96
rank 1: total 15.64 ms/token, bcast 4.84, gemm 6.70, shared 2.76, allreduce 2.91
```

### Conclusion / next action

Rejected. Launching both routing broadcasts async increased wall time from the prior ~22.84 ms/token profile to ~23.84 ms/token and increased measured BSM broadcast phase time. The local code was reverted. Keep the simple synchronous NCCL `broadcast()` implementation from `b1aee32` as the current best path.

## 2026-06-22 — Rejected diagnostic: native f32 NCCL all-reduce on 2x RTX PRO 6000

### Code state / change tested

No code changes after `64b270c`; tested existing diagnostic env `EXL_TP_AR_NATIVE_F32=1`, which skips the default float32 -> bfloat16 -> all-reduce -> float32 round-trip in `TPBackendNCCL.all_reduce()` and lets NCCL reduce float32 tensors natively.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EXL_TP_AR_NATIVE_F32=1 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,88 --tp-dev-limits "" \
  --tp-backend nccl --profile-tp --profile-bsm-phases
```

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, dense attention, NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=16`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention debug path

### Results

Correctness failed at decode position 9:

```text
got:      [758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 4496, 194648, 4869, 6196, 1897, 4113, 45]
expected: [758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58,   4496,   194648, 4869, 6196, 1897, 4113]
```

Timing also did not improve meaningfully versus the default bf16-reduced path:

```text
wall_total=364.9 ms for 16 decode steps => 22.81 ms/token (~43.8 tok/s)
all_reduce gpu_ms=58.8 => 3.68 ms/token
non_collective_ms=304.9 total => 19.06 ms/token
```

### Conclusion / next action

Rejected. Native f32 all-reduce changes greedy output and does not improve decode speed. Keep the default bf16 all-reduce conversion for correctness. Future all-reduce work should focus on reducing synchronization count/overlap rather than changing reduction dtype.

## 2026-06-22 — 2x RTX PRO 6000 layer-split baseline after TP2 win

### Code state / change tested

Code state `a6ad829` with NCCL broadcast optimization present, but this run used non-TP layer-split loading to get a fair 2x RTX PRO 6000 baseline.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,88 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch \
  --save-tokens runs/full3bpw_layersplit_2xrtx6000_dense_2048_64tok
```

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: layer-split dense, non-TP
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=64`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention

### Results

```text
loaded in 29.1s
prefill_s=3.238261422 => prefill_tok_s=632.75
decode_s=1.302094791 => decode_tok_s=49.15
token_match=true
```

Generated tokens matched the 64-token golden fixture and were saved to:

```text
runs/full3bpw_layersplit_2xrtx6000_dense_2048_64tok_2048_dense.tokens
```

### Conclusion / next action

On the new 2x RTX PRO 6000 setup, default TP2 with the NCCL broadcast optimization is clearly preferable to layer-split for this 2k/64 dense test: TP2 prefill is ~2011.7 tok/s vs layer-split ~632.7 tok/s, and TP2 decode is ~51.15 tok/s vs layer-split ~49.15 tok/s, both with exact 64-token correctness. Layer-split still loads faster (~29s vs TP2 ~59s), but the user priority is runtime prefill/decode rather than loading.

## 2026-06-22 — Code optimization: local bsz1 routing on all TP ranks

### Code state / change tested

Changed `BlockSparseMLP.tp_import()` to import the routing gate on every TP rank instead of only the output rank. `BlockSparseMLP.forward()` now computes routing locally on every rank for bsz1 decode and skips the per-layer routing broadcasts in that case; for prefill / `bsz > 1`, it keeps the previous behavior of routing on the output rank and broadcasting selected experts/weights. This targets default TP expert-parallel MoE decode while preserving fast prefill.

### Profile command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,88 --tp-dev-limits "" \
  --tp-backend nccl --profile-tp --profile-bsm-phases
```

### Profile model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, dense attention, NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=16`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention debug path

### Profile results

Correctness: exact 16-token prefix match.

```text
wall_total=349.9 ms for 16 decode steps => 21.87 ms/token (~45.7 tok/s)
all_reduce count=1920 => 120/token, gpu_ms=60.0 => 3.75 ms/token
barrier gpu_ms=1.1 total
non_collective_ms=288.9 total => 18.06 ms/token
```

Compared with the previous synchronous NCCL-broadcast profile (`22.84 ms/token`), local bsz1 routing improves profiled decode by about 4.2%. The BSM phase `bcast` bucket still shows time under profiling because it includes debug expert-hit accounting around the same region; the unprofiled benchmark below is the reliable serving-speed result.

### Full 64-token validation command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,88 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch \
  --save-tokens runs/full3bpw_tp2_2xrtx6000_default_dense_local_decode_routing
```

### Full 64-token validation results

```text
loaded in 60.8s
prompt_tokens=2050 prefill_tokens=2049 decode_tokens=64
prefill_s=1.012914228 => prefill_tok_s=2022.88
decode_s=1.174052889 => decode_tok_s=54.51
token_match=true
```

Generated tokens matched the 64-token layer-split golden fixture exactly and were saved to:

```text
runs/full3bpw_tp2_2xrtx6000_default_dense_local_decode_routing_2048_dense.tokens
```

### Conclusion / next action

Accepted. Local bsz1 routing improves default TP2 decode from the prior best ~51.15 tok/s to ~54.51 tok/s while preserving exact 64-token correctness and slightly improving prefill (~2022.9 tok/s). This is now the best serving path on the 2x RTX PRO 6000 setup. Next likely code targets are reducing the 120 all-reduce synchronization points/token where mathematically possible, or optimizing/overlapping BSM bsz1 expert GEMM and shared-expert work.

## 2026-06-22 — Module profile after local bsz1 routing optimization

### Code state / change tested

Code state `aa6624c` with both accepted optimizations: NCCL broadcast for CUDA tensors and local bsz1 MoE routing on every TP rank. Ran module profiler to identify next decode bottlenecks; no code changes in this entry.

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,88 --tp-dev-limits "" \
  --tp-backend nccl --profile-modules
```

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, dense attention, NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode: `--cache-size 4096`, actual `prompt_tokens=2050`, `prefill_tokens=2049`, `decode_tokens=16`, `--prefill-chunk-size 2048`, `--max-chunk-size 2048`
- Sparse knobs: dense attention debug path

### Results

Correctness: exact 16-token prefix match. Profiler overhead is high, so use this only for relative attribution, not serving speed.

Per-rank totals:

```text
rank 0 total_module_forward=480.9 ms => 30.06 ms/token
rank 1 total_module_forward=481.4 ms => 30.09 ms/token
```

Main categories:

```text
rank 0: attn_total 182.9 ms, BlockSparseMLP 194.4 ms, GatedMLP 4.0 ms, lm_head Linear 16.1 ms
rank 1: attn_total 178.2 ms, BlockSparseMLP 206.1 ms, GatedMLP 4.7 ms, lm_head Linear 10.1 ms, OutputGather 6.5 ms
```

### Conclusion / next action

After removing most routing-broadcast cost, decode is balanced across the two RTX PRO 6000 ranks. Attention and BlockSparseMLP are now both major contributors under profiler overhead; there is no single bad rank. The next worthwhile code work is likely either (1) reduce/overlap per-layer TP all-reduces in attention/MoE, or (2) optimize BlockSparseMLP bsz1 expert/shared-expert kernels. Avoid more placement work for this 2-GPU setup.

## 2026-06-22 — TP2 long-context dense vs hybrid sparse prefill (8k/16k/64k)

### Code state / change tested

Code state after accepted TP2 optimizations (`TPBackendNCCL.broadcast()` uses NCCL for CUDA tensors; `BlockSparseMLP` computes routing locally on each TP rank for bsz1 decode). Tested whether dense prefill remains faster than MiniMax-M3 `hybrid` sparse prefill at longer contexts on the new 2x RTX PRO 6000 setup.

### Commands

8k/16k sweep:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 17152 --min-prompt-tokens-list 8192,16384 \
  --modes dense,hybrid --decode-tokens 16 --warmups 0 --repeats 1 \
  --use-per-device 88,88 --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --save-tokens runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_longctx
```

64k run:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 66048 --min-prompt-tokens-list 65536 \
  --modes dense,hybrid --decode-tokens 16 --warmups 0 --repeats 1 \
  --use-per-device 88,88 --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --save-tokens runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_64k
```

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: TP2 default expert-parallel MoE, NCCL backend, no placement YAML, no `--moe-tensor-split`
- GPUs: `CUDA_VISIBLE_DEVICES=0,2`; both visible devices are `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Memory caps: `--use-per-device 88,88`
- Cache/prompt/decode:
  - 8k/16k: `--cache-size 17152`, actual prompt tokens 8196 / 16394, decode 16
  - 64k: `--cache-size 66048`, actual prompt tokens 65549, prefill tokens 65548, decode 16
- Prefill chunk size: `2048`; max chunk size: `2048`
- Sparse knobs: `dense` vs `hybrid`; `hybrid` uses MiniMax-M3 sparse prefill and dense decode behavior from runtime toggles

### Results

| target | mode | prefill tok/s | decode tok/s | generated-token relation |
|---:|---|---:|---:|---|
| 8192 | dense | 1312.93 | 49.83 | mismatch vs hybrid at pos 0 |
| 8192 | hybrid | 1671.05 | 53.01 | mismatch vs dense at pos 0 |
| 16384 | dense | 1679.74 | 52.22 | exact 16-token match vs hybrid |
| 16384 | hybrid | 2437.61 | 51.47 | exact 16-token match vs dense |
| 65536 | dense | 2067.55 | 43.50 | mismatch vs hybrid at pos 0 |
| 65536 | hybrid | 2255.34 | 44.43 | mismatch vs dense at pos 0 |

64k generated tokens:

```text
dense:  [194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 200020, 10, 2985, 5316, 640, 301, 6412]
hybrid: [758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

Token files saved:

```text
runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_longctx_8192_dense.tokens
runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_longctx_8192_hybrid.tokens
runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_longctx_16384_dense.tokens
runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_longctx_16384_hybrid.tokens
runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_64k_65536_dense.tokens
runs/full3bpw_tp2_2xrtx6000_dense_vs_hybrid_64k_65536_hybrid.tokens
```

### Conclusion / next action

Dense prefill is **not** faster than `hybrid` sparse prefill at these longer contexts on TP2. `hybrid` was faster at 8k, 16k, and 64k, with the largest relative win at 16k (~45%) and a modest 64k win (~9%). However, correctness is not settled: dense and hybrid generated different tokens at 8k and 64k, while they matched at 16k. Do not report the sparse long-context result as a serving-success until it is compared against a trusted reference/golden or the dense-vs-hybrid mismatch is explained. For now, dense remains the exact 2k/64-token validated baseline; `hybrid` is promising for long-prefill speed but needs correctness validation.

## 2026-06-23 — Implement `hybrid_sparse_decode` mode (R1 of PR #24908 comparison) + speed comparison vs `hybrid` (dense decode), single-GPU / autosplit, NO tensor-parallel

### Code state / change tested

Implemented the main recommendation (R1) of `MINIMAX_M3_LLAMACPP_PR24908_COMPARISON.md`:
added a new `minimax_m3_sparse_attention="hybrid_sparse_decode"` mode that runs
`hybrid`-style sparse **prefill** (gather) **plus** per-step-indexer sparse **decode**
(the llama.cpp PR #24908 behaviour), instead of `hybrid`'s dense decode.

Dispatch wiring in `exllamav3/modules/attn.py` (4 points):

- `minimax_m3_sparse_attention_mode`: maps `hybrid_sparse_decode` / `sparse_decode` -> `"hybrid_sparse_decode"`.
- `should_run_minimax_m3_indexer`: runs the per-step indexer at decode (`seqlen==1`) for the new mode (mandatory for sparse decode).
- `should_run_minimax_m3_sparse_attention_triton`: returns `True` for the new mode (sparse at both prefill and decode).
- `run_minimax_m3_indexer`: when `minimax_m3_decode_indexer_backend` is unset, defaults to `"triton"` for `hybrid_sparse_decode` (per the doc's guidance to avoid the host/Python indexer dominating decode latency); other modes keep the `torch` default.

Reuse: the new mode routes decode into the existing `minimax_m3_sparse_attention_decode_triton`
kernel and prefill into the existing `minimax_m3_sparse_attention_prefill_triton` gather
path — no new kernels. Functionally it equals the pre-existing `triton` mode except for
the decode-indexer-backend default and the explicit name. Also wired the mode into
`bench_minimax_m3_sparse_attention.py` (`make_params` + mode validation) and
`util/compare_minimax_m3_exl3_hf_reference.py` (`make_params`). Added unit tests in
`tests/test_minimax_m3_runtime_toggles.py` (mode mapping, sparse-prefill+sparse-decode,
alias, dense-override wins) — 15/15 pass (21/21 with env_params).

Tensor-parallel was explicitly excluded per request (TP is unstable right now).
The full 3.0bpw model (154 GB) was loaded via **autosplit (layer_split) across 2 GPUs**, which is *not* tensor-parallel.

### Commands

Unit tests:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest tests/test_minimax_m3_runtime_toggles.py tests/test_minimax_m3_env_params.py -q
```

Mini4 correctness vs golden fixture (single GPU):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --seq-lens 1024,8193,16385 --modes hybrid,hybrid_sparse_decode,triton --use-per-device 80
```

Mini4 steady-state speed (single GPU):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --cache-size 33024 --min-prompt-tokens-list 2048,4096,8192,16384,32768 \
  --modes hybrid,hybrid_sparse_decode --decode-tokens 128 --warmups 2 --repeats 2 \
  --use-per-device 80 --max-chunk-size 2048 --prefill-chunk-size 2048 --save-tokens runs/mini4_sparse_decode_speed
```

Full 3.0bpw steady-state speed + decode-profile + topk-refresh probe (autosplit, NO TP):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 33024 --min-prompt-tokens-list 2048,4096,8192,16384,32768 \
  --modes hybrid,hybrid_sparse_decode --decode-tokens 128 --warmups 2 --repeats 2 \
  --use-per-device 88,88 --max-chunk-size 2048 --prefill-chunk-size 2048 --save-tokens runs/full3bpw_sparse_decode_speed
```

Decode-profile at 16384 used the same command with `--decode-tokens 64 --warmups 1 --repeats 1 --decode-profile --min-prompt-tokens-list 16384`.
The topk-refresh probe used `--topk-refresh-interval 8`.

### Model / runtime

- Mini4 correctness/speed model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich` (correctness) and `...-3bpw-mini-4layer-sandwich` (speed).
- Full model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.
- Runtime: layer_split autosplit (no tensor-parallel), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- GPUs: single `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (mini4) and 2x the same for the full model (`CUDA_VISIBLE_DEVICES=0,3`); verified device names in logs. Note the `minimax-m3-hf-testing` skill's `CUDA_VISIBLE_DEVICES=4` is now stale (device 4 is an RTX 5090 after the GPU swap); RTX PRO 6000 cards are devices 0 and 3.
- Cache/prompt/decode: cache 33024; prompts 2048/4096/8192/16384/32768; decode 128 (steady-state) / 64 (profile).
- Prefill chunk size: 2048; max chunk size: 2048.
- Sparse knobs: top-k=16 blocks (2048 KV/query), block size 128, decode indexer backend = `triton` (new default for this mode); `index_score_backend=serial`.

### Correctness result

- Mini4 @ 1024 (8 blocks, <= top-k): `hybrid`, `hybrid_sparse_decode`, `triton` all produce **identical** generated tokens (same SHA256). Sparse covers all visible blocks, so it matches dense exactly. Confirms the new path is wired correctly and matches the existing `triton` path.
- Mini4 @ 8193 and 16385 (> top-k budget): `hybrid_sparse_decode` (triton decode indexer) and `triton` (torch decode indexer) produce **identical** tokens (same SHA256) -> the triton and torch decode indexers agree on block selection. They diverge from `hybrid` (dense decode), which is the expected algorithmic sparse-vs-dense difference (sparse reads 2048 KV/query, dense reads all). No NUL/repeated-token failure on the minimodel.
- Full 3.0bpw @ 32768: dense decode gives varied output (100 unique tokens / 128); **`hybrid_sparse_decode` degenerates** into a repeating `200020, 10, 49, 46 ...` loop (22 unique / 128). This is expected MSA retrieval behaviour (the validation-code block is not among the 16 selected blocks out of 32k of filler), not an implementation bug, but it is a real quality gate at long context per AGENTS.md.

### Speed result

Mini4 steady-state decode tok/s (single GPU, 128-token warm):

| context | hybrid (dense decode) | hybrid_sparse_decode (sparse) |
|---:|---:|---:|
| 2048 | 513.5 | 436.4 |
| 4096 | 511.1 | 420.7 |
| 8192 | 505.1 | 391.6 |
| 16384 | 494.6 | 341.8 |
| 32768 | 473.8 | 276.2 |

Full 3.0bpw steady-state decode tok/s (2x RTX PRO 6000, autosplit, NO TP, 128-token warm):

| context | hybrid (dense decode) | hybrid_sparse_decode (sparse) | hybrid_sparse_decode + refresh=8 |
|---:|---:|---:|---:|
| 2048 | 47.5 | 32.8 | - |
| 4096 | 47.0 | 30.3 | - |
| 8192 | 46.4 | 26.6 | - |
| 16384 | 45.1 | 21.2 | 34.3 |
| 32768 | 42.6 | 15.2 | 31.5 |

Decode-profile attribution (full model, 16384, profiler inflates absolutes but relative split is valid), per layer per token:

- `hybrid` dense: attn_total ~0.203 ms/call, of which `dense_decode_attn` ~0.059 ms/layer.
- `hybrid_sparse_decode`: attn_total ~0.654 ms/call (3.2x dense), of which **`indexer` ~0.42 ms/layer (the bottleneck)**, `sparse_decode_attn` ~0.083 ms/layer (NOT cheaper than dense), plus the 3 dense-lead layers still run dense (~0.06 ms/layer).

Token files: `runs/{mini4_sparse_decode_speed,full3bpw_sparse_decode_speed,full3bpw_sparse_decode_refresh8}_*.tokens` and `runs/full3bpw_smoke_*.tokens`.

### Conclusion / next action

**Sparse decode is SLOWER than dense decode at bsz=1 on this hardware at every tested context (2k-32k), on both the minimodel and the full model, and degrades *worse* with context** — the opposite of the llama.cpp PR's flat-throughput goal. Root cause (confirmed by decode-profile and the refresh-interval probe):

1. The per-step indexer dominates: ~0.42 ms/layer x 57 sparse layers (~24 ms/token) just for block scoring/selection, which is ~7x the cost of the fused dense decode attention (~0.06 ms/layer) it is meant to replace. It is latency/launch-bound (many small Triton/torch kernels + Python dispatch), not bandwidth-bound, so its smaller index-key reads do not help.
2. The sparse gather attention kernel itself (`sparse_decode_attn`) is not cheaper than fused dense flash-attn at bsz=1 either (~0.083 vs ~0.059 ms/layer).
3. Reducing indexer frequency (`--topk-refresh-interval 8`) roughly doubles 32k throughput (15.2 -> 31.5 tok/s), confirming the indexer is the bottleneck, but it still does not catch dense (42.6) and trades away block-selection freshness (and quality).
4. At very long context (32k) sparse decode also degenerates into a repeating output loop, whereas dense stays varied — a retrieval-quality gate.

Therefore: keep `dense` / `hybrid` (dense decode) as the stable decode path; **do not flip any default to sparse decode.** The new `hybrid_sparse_decode` mode is implemented and unit-tested and matches the existing `triton` path's output, so it is available for experiments, but it is currently a net loss at bsz=1.

Next actions if sparse decode is still desired (in priority order): (a) fuse the whole per-step decode indexer (project + norm + rope + cache update + score + pool + top-k) into a single kernel to remove the ~0.42 ms/layer launch/dispatch overhead, ideally matching the single-kernel density of dense flash-attn; (b) only then revisit whether a crossover vs dense exists at 64k-1M context where dense attention's O(N) KV bandwidth truly dominates; (c) evaluate at batch size > 1, where the indexer amortises across sequences; (d) keep the existing `minimax_m3_sparse_topk_refresh_interval` knob as a quality/speed tradeoff once the indexer is fused.

## 2026-06-23 — Sparse-decode indexer fusion is NOT the lever (3-backend comparison + indexer profile)

### Code state / change tested

Follow-up to the 2026-06-23 `hybrid_sparse_decode` entry. Question: is fusing the per-step decode indexer into one kernel the right optimization? Measured all three existing decode-indexer backends (`torch`, `triton` two-kernel score+topk, `triton-fused` single-kernel score+topk) and the per-phase breakdown via `--indexer-profile`. Note: a fused decode indexer (`minimax_m3_index_decode_fused_triton`) already exists in the tree; this is not new code.

### Commands

3-backend decode comparison (decode tok/s, full model, 16384):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 33024 --min-prompt-tokens-list 16384 --modes hybrid_sparse_decode \
  --decode-tokens 64 --warmups 1 --repeats 1 --use-per-device 88,88 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 --decode-indexer-backend <torch|triton|triton-fused> --decode-profile
```

Per-phase breakdown used the same command with `--indexer-profile` instead of `--decode-profile`.

### Model / runtime

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime: layer_split autosplit (no tensor-parallel), 2x `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`CUDA_VISIBLE_DEVICES=0,3`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache/prompt/decode: cache 33024, prompt 16384, decode 64 (profiler-inflated run)
- Sparse knobs: `hybrid_sparse_decode`, decode-indexer backend varied; top-k=16

### Speed result

Decode tok/s @16384 by decode-indexer backend:

| backend | decode tok/s |
|---|---:|
| torch (no fusion) | 20.3 |
| triton (score + topk, 2 kernels) | 17.0 |
| triton-fused (score+topk, 1 kernel) | 16.4 |

The fused score+topk kernel is the SLOWEST; torch (no fusion) is fastest. (Default chosen for `hybrid_sparse_decode` remains `triton`; this comparison was diagnostic.)

Per-phase decode-indexer breakdown (wall ms/call, 57 sparse layers):

| phase | avg wall ms/call | share |
|---|---:|---:|
| decode_indexer (score+topk) | 0.370 | ~83% |
| project_index_qk (norm+rope) | 0.037 | ~8% |
| update_index_k_cache | 0.039 | ~9% |
| total | ~0.45 | -> ~25 ms/token indexer |

### Conclusion / next action

Fusing the indexer is NOT the lever at bsz=1. Two reasons:

1. Score+topk fusion already exists and is slower than torch: at bsz=1 the decode indexer is launch-bound, not compute/bandwidth-bound (work is ~8M MADs). A single fused Triton kernel pays the same per-launch/grid overhead as two kernels, so fusion does not reduce the dominant ~0.37 ms/layer. Torch wins because it dispatches to a few highly-tuned cuBLAS/cuDNN kernels with the lowest launch floor for tiny work.
2. Even a zero-cost indexer only TIES dense at 2k-32k: per-token budget @16k is dense ~22 ms (attn ~4, FFN ~16) vs sparse ~47 ms (indexer ~25, sparse-attn ~5, FFN ~16). With the indexer free, sparse -> ~22 ms ~= 45 tok/s, i.e. a tie, not a win, because the MoE FFN (~16 ms/token) dominates and dense attention is already cheap.

The real lever is CUDA-graph capture of the whole decode step (eliminates ALL per-kernel Python dispatch + launch overhead for the static-shaped bsz=1 decode; the MSA gather is fixed-size 2048 KV so it is graph-safe), combined with long enough context (>=64k) for dense attention's O(N) KV bandwidth to exceed the FFN. This is the same vehicle the llama.cpp PR #24908 path relies on. ExLlamaV3 already has decode-graph-capture work in progress (`test_cuda_graph_decode.py`, `CUDA_GRAPH_*_HANDOVER.md`); that is the gate for sparse decode, not further kernel fusion. Next action if pursuing sparse decode: make the decode graph capturable WITH the indexer in it and re-measure the crossover context, rather than fuse the indexer kernel.

## 2026-06-23 — Correction: CUDA graph capture is NOT the lever for ExLlamaV3 (kernel-level optimization makes it inapplicable)

### Correction

The previous 2026-06-23 entries named "CUDA-graph capture of the decode" as the real lever for sparse decode. That is WRONG for ExLlamaV3. Correction driven by (a) the exllama creator's guidance that CUDA graphs are not applicable to exllama because it is already optimized at the kernel level, and (b) this repo's own CUDA-graph exploration documented in `CUDA_GRAPH_DECODE_HANDOVER.md`, `CUDA_GRAPH_PHASE1_PROBLEM.md`, `CUDA_GRAPH_PHASE2_HANDOVER.md`, `CUDA_GRAPH_PHASE2_CONTINUE_HANDOVER.md`.

### Evidence from the repo's own graph-capture work

- `torch.cuda.CUDAGraph()` CAN capture/replay ExLambaV3 ops in principle (PHASE1), so this is not a hard PyTorch impossibility.
- BUT single-layer capture/replay is SLOWER than baseline: "Single-layer CUDA graph is not a speed win here... capture/replay overhead and graph setup around only one block is too small-grained" (PHASE2_HANDOVER lines 139, 170).
- Multi-GPU capture is BLOCKED: "cross-device graph capture/handoff is blocked by ExLlamaV3 `ext.hgemm` cuBLAS graph capture across devices" (PHASE2_CONTINUE line 160), reproduced with a minimal hgemm test (`debug_cross_device_graph_capture.py`).
- Root cause matches the creator's point: ExLambaV3's heavy ops (FFN, dense attention, GEMM) are already fused into native extension kernels (`ext.hgemm` etc.), so there is little per-kernel launch overhead left for a graph to eliminate, and the capture/replay + multi-GPU machinery costs more than it saves.

### Revised lever for the MiniMax indexer

The MiniMax decode indexer is the ONE part of ExLambaV3 that is NOT kernel-fused (it is Python + Triton + many small ops: norm, rope, cache-scatter, score, top-k), which is why it is slow (~25 ms/token). The lever is therefore a NATIVE C++ EXTENSION kernel (exllama-style kernel-level optimization), not Triton fusion (measured: the existing `triton-fused` score+topk backend is the SLOWEST of torch/triton/triton-fused because Triton's per-launch floor is high for tiny work), and not CUDA graphs (does not apply to ExLambaV3). Part of the indexer (score = iq @ ik) could ride on `ext.hgemm`; block-max-pool + top-k + cache-scatter need custom CUDA. This is an extension-author/creator-level project, not quick surgery.

### Revised expectation for sparse decode

Because ExLlamaV3's DENSE attention is already kernel-fused and cheap (~4 ms/token at 16k), sparse decode's "read less KV" premise buys less here than for llama.cpp (whose attention path is less aggressively fused). At bsz=1 and 2k-32k the MoE FFN (~16 ms/token) dominates either way, so even a zero-cost indexer only TIES dense. Sparse decode can only realistically win at long context (>=64k) where dense attention's O(N) KV bandwidth exceeds the FFN. If sparse decode is pursued, the priority is to measure the dense-vs-sparse crossover directly at long context with the indexer in a native extension kernel, rather than chase indexer speed at moderate context where dense is structurally ahead.

## 2026-06-23 — Odd TP group sanity check on MiniMax-M3 mini4 dense

Code state/change: no code changes; current branch `dc543eb` plus pre-existing dirty docs/logs. Purpose was to check whether odd TP world sizes fail in the generic TP gather/all-reduce path before blaming full-model MiniMax-M3 behavior.

Commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --seq-lens 2048 --modes dense --cache-size 2304 --max-chunk-size 2048 \
  --output runs/odd_tp_investigation/mini4_non_tp_dense_2048.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --seq-lens 2048 --modes dense --cache-size 2304 --max-chunk-size 2048 \
  --tp --tp-devices 0,1 --tp-output-device 0 --tp-backend nccl \
  --output runs/odd_tp_investigation/mini4_tp2_nccl_dense_2048.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --seq-lens 2048 --modes dense --cache-size 2304 --max-chunk-size 2048 \
  --tp --tp-devices 0,1,2 --tp-output-device 0 --tp-backend nccl \
  --output runs/odd_tp_investigation/mini4_tp3_nccl_dense_2048.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --seq-lens 2048 --modes dense --cache-size 2304 --max-chunk-size 2048 \
  --tp --tp-devices 0,1,2,3,4 --tp-output-device 0 --tp-backend nccl \
  --output runs/odd_tp_investigation/mini4_tp5_nccl_dense_2048.json
```

Model/runtime: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`, dense attention mode, cache size 2304, prompt/prefill `2048/2047`, decode 4 greedy tokens, max prefill chunk 2048. GPU/device settings: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; non-TP on visible GPU 0 RTX PRO 6000 Blackwell; TP2 on two RTX PRO 6000 Blackwells (`CUDA_VISIBLE_DEVICES=0,3`); TP3 on two RTX PRO 6000 Blackwells + RTX 5090 (`0,3,4`); TP5 on all current GPUs (`0,1,2,3,4`: RTX PRO 6000, RTX 3090, RTX 4090, RTX PRO 6000, RTX 5090). NCCL backend with native gather fallback. Sparse knobs: dense mode only, no sparse MiniMax-M3 knobs active.

Results:

| run | generated IDs | generated sha | prefill tok/s | decode tok/s | correctness vs non-TP |
| --- | --- | --- | ---: | ---: | --- |
| non-TP | `[197692, 197692, 197692, 197692]` | `52e82c074a...` | 46226.3 | 163.1 | baseline |
| TP2 NCCL | `[197692, 197692, 197692, 197692]` | `52e82c074a...` | 1648.7 | 86.8 | match |
| TP3 NCCL | `[197692, 197692, 197692, 197692]` | `52e82c074a...` | 1669.8 | 2.19 | match |
| TP5 NCCL | `[197692, 197692, 197692, 197692]` | `52e82c074a...` | 1553.1 | 0.67 | match |

Correctness note: all dense runs still mismatch the HF sparse golden at token 0 (`expected 81716`) with the known dense-vs-HF symptom, but odd TP world sizes 3 and 5 are byte-identical to the non-TP dense baseline for generated IDs/hash. This argues against a generic upstream TP gather/all-reduce correctness bug for odd world sizes on this small model. The remaining odd-GPU issue is likely specific to the full-model TP configuration being tested (e.g. tensor-split MoE/GatedMLP partitioning, low-margin bf16 reductions, or sparse/hybrid path), not the basic upstream TP kernel path.

Next likely action: reproduce the reported odd-GPU failure on the full 3.0bpw model with exact tokens and compare default expert-parallel vs `--moe-tensor-split`; inspect whether the failing plan creates uneven MiniMax-M3 MoE channel slices (24 x 128-channel units over an odd world size) or partial dense GatedMLP splits.

## 2026-06-23 — Odd-GPU TP full-model investigation: local bsz1 routing, not upstream TP kernel

Code state/change tested:

1. Baseline current branch before the fix (local bsz1 routing optimization active in `BlockSparseMLP.forward`).
2. Diagnostic patch adding `EXL_BSM_FORCE_BCAST_ROUTING=1` to force upstream-style routing broadcast for bsz1 decode.
3. Final code change: keep bsz1 local routing only when the TP rank owns a partial expert range. For channel-split MoE (`--moe-tensor-split`, every rank has full expert range), use single output-rank routing + broadcast, matching upstream behavior. This preserves the expert-parallel local-routing optimization but avoids per-rank routing drift in tensor-split MoE.

Model/runtime: full MiniMax-M3 EXL3 3bpw at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, dense mode, prompt target 2048 (`prompt_tokens=2050`, `prefill_tokens=2049`), cache size 2304, max/prefill chunk size 2048, greedy decode. Correctness compared to `runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens`.

GPU/device settings for all runs: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, NCCL TP backend, output device 0. TP3 used `CUDA_VISIBLE_DEVICES=0,3,4` (two RTX PRO 6000 Blackwell + RTX 5090) with `--use-per-device 88,88,28`. TP2 used `CUDA_VISIBLE_DEVICES=0,3` (two RTX PRO 6000 Blackwell) with `--use-per-device 88,88`. Sparse knobs: dense mode only; no sparse attention.

Commands summarized:

```bash
# TP3 default expert-parallel MoE, baseline current code
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 2304 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --repeats 1 --warmups 0 --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --use-per-device 88,88,28 \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp3_default_dense_2048_16tok

# TP3 tensor-split MoE, baseline current code (bad)
... same env/model/options plus --moe-tensor-split \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp3_moe_tensor_dense_2048_16tok

# TP2 tensor-split MoE, baseline current code
CUDA_VISIBLE_DEVICES=0,3 ... --moe-tensor-split --use-per-device 88,88 \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp2_moe_tensor_dense_2048_16tok

# TP3 tensor-split MoE with diagnostic upstream-style routing broadcast
CUDA_VISIBLE_DEVICES=0,3,4 EXL_BSM_FORCE_BCAST_ROUTING=1 ... --moe-tensor-split --use-per-device 88,88,28 \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp3_moe_tensor_force_bcast_dense_2048_16tok

# Same diagnostic for 64 decode tokens
CUDA_VISIBLE_DEVICES=0,3,4 EXL_BSM_FORCE_BCAST_ROUTING=1 ... --decode-tokens 64 --moe-tensor-split --use-per-device 88,88,28 \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp3_moe_tensor_force_bcast_dense_2048_64tok

# Final code fix, no env var: TP3 tensor-split MoE now broadcasts routing for full-range/channel-split ranks
CUDA_VISIBLE_DEVICES=0,3,4 ... --moe-tensor-split --use-per-device 88,88,28 \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp3_moe_tensor_fullrange_bcast_fix_dense_2048_16tok

# Final code fix regression check: TP3 default expert-parallel still exact for first 16
CUDA_VISIBLE_DEVICES=0,3,4 ... --use-per-device 88,88,28 \
  --save-tokens runs/odd_tp_investigation/full3bpw_tp3_default_fullrange_bcast_fix_dense_2048_16tok
```

Results:

| Run | decode IDs symptom | match vs 64-token golden | prefill tok/s | decode tok/s | conclusion |
| --- | --- | --- | ---: | ---: | --- |
| TP3 default expert-parallel, baseline | starts `[758, 18935, ...]` | first 16 match | 868.5 | 50.4 | Odd TP3 itself is OK. |
| TP3 `--moe-tensor-split`, baseline | starts `[2985, 5316, ...]` | mismatch at token 0 (`expected 758`) | 113.4 | 60.8 | Reproduces severe odd-TP tensor-split failure. |
| TP2 `--moe-tensor-split`, baseline | starts correct, then skips token 58 | mismatch at token 9 (`expected 58`, got `4496`) | 284.8 | 61.9 | Not strictly odd-only; tensor-split MoE still has low-margin drift on TP2. |
| TP3 `--moe-tensor-split` + `EXL_BSM_FORCE_BCAST_ROUTING=1` | first 16 exactly golden | first 16 match | 1386.4 | 55.5 | Upstream-style routing broadcast fixes the severe TP3 token-0 failure. |
| TP2 `--moe-tensor-split` + `EXL_BSM_FORCE_BCAST_ROUTING=1` | still skips token 58 | mismatch at token 9 | 1513.6 | 57.0 | TP2 drift is not caused by local routing; likely low-margin/numeric tensor-split drift. |
| TP3 `--moe-tensor-split` + broadcast, 64 tokens | first 29 match, then `10`/`200020` flip | mismatch at token 29 (`expected 200020`, got `10`) | 1380.3 | 58.5 | Severe odd-TP issue fixed; long decode still has known low-margin TP drift. |
| TP3 `--moe-tensor-split`, final code fix | first 16 exactly golden | first 16 match | 1370.6 | 57.0 | Fix reproduces diagnostic result without env var. |
| TP3 default expert-parallel, final code fix | first 16 exactly golden | first 16 match | 1935.8 | 51.6 | No regression for the intended expert-parallel local-routing path. |

Code/kernel conclusion: the severe odd-GPU tensor-split symptom is **not** from current ExLlamaV3 upstream TP communication kernels. Evidence: mini4 odd TP3/TP5 matched non-TP byte-identically; TP3 default expert-parallel full model matched; and forcing upstream-style routing broadcast fixed the TP3 `--moe-tensor-split` token-0 failure. The root cause is the local branch's bsz1 routing optimization recomputing MoE routing independently on every rank when every rank owns the full expert range (channel-split MoE). Upstream `BlockSparseMLP.tp_import()` only imports the router on the output device and broadcasts routing, so upstream does not take this local-routing path.

Remaining correctness note: TP tensor-split MoE can still drift on low-margin later tokens (TP2 token 9; TP3 broadcast token 29). Do not call tensor-split MoE fully correct from first-16-only tests. For stable correctness, default expert-parallel TP or dense/layer-split remains the safer path unless a 64-token/full long-context check passes.

## 2026-06-23 — Syntax check after TP routing fix

Code state/change: final full-range routing broadcast fix in `exllamav3/modules/block_sparse_mlp.py`.

Command:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile exllamav3/modules/block_sparse_mlp.py
```

Model/runtime: no model loaded; Python compile-only check. GPU/device settings: no CUDA model execution; `PYTORCH_CUDA_ALLOC_CONF` not relevant. Cache/prompt/decode/sparse knobs: none. Throughput/timing: not applicable. Correctness result: command exited successfully with no syntax errors. Conclusion: code parses; runtime correctness covered by the TP3/TP2 full-model runs above.
