# HANDOVER: Hybrid PP+TP — TP2 fast pair embedded in a layer-split pipeline

## Goal

Load a model that does **not fit on 2× RTX PRO 6000** while getting:
- **Fastest possible prefill** (the current weak spot), and
- **Decode > 40 tok/s** at batch 2–4.

The existing ExLlamaV3 paths force a tradeoff that neither satisfies:

| Existing path | Prefill | Decode bsz 2–4 | Capacity |
|---|:--:|:--:|:--:|
| Layer-split (all GPUs) | **slow** (one GPU per layer, sequential) | ~43 tok/s | ✅ fits big models |
| Full TP (all GPUs) | fast | **~21 tok/s** (4-way reduce/layer, no P2P) | ✅ |
| TP2 on fast pair only | **fast** (~1064 tok/s) | **~57 tok/s** | ❌ model must fit on 2×6000 |

This doc designs a **hybrid** that keeps the proven TP2 fast-pair path for as many layers as fit on the pair, and spills the overflow layers to the slow GPUs via the proven layer-split path — getting fast-pair prefill speed on the bulk of the model, with a small sequential penalty for the overflow, and decode that stays above 40 tok/s because most layers live on the fast pair.

## The correctness invariant (read this first)

This is the lesson from the failed `HANDOVER_MOE_PAIR_NCCL.md` (per-pair NCCL reduce, REJECTED — wrong tokens).

> **An all_reduce is correct if and only if the participating devices together own the COMPLETE output of the layer.**

The pair-NCCL attempt reduced only 2 of 4 GPUs that each held a *partial* MoE output → incomplete sum → residual drifted → wrong generation. We must not repeat that.

This hybrid is correct **by construction** because it satisfies the invariant in two different, valid ways:

1. **TP2 region** (fast pair, layers `[0, L0)`): the two 6000s together hold a *complete* layer (full attn heads via head-split, full MoE via `moe-tensor-split` channel-split). Their **2-way** reduce sums to the complete layer output on both devices. ✅ This is the exact path already validated at 57.5 decode / 1064 prefill with correct tokens.
2. **Overflow region** (layers `[L0, N)`): each layer lives on **one** device as a whole module (layer-split style). No reduce at all → trivially complete. ✅ This is the exact path already validated at 43.6 decode with correct tokens.

The **boundary** between the two regions is a handoff of the *full* hidden state from the TP output device to the first overflow device — exactly what layer-split already does between any two adjacent devices (`module.prepare_for_device` → `tensor.to(device)`).

So this design **reuses two already-proven-correct execution paths** and only adds the glue at the boundary. There is no third, untested execution mode.

## Architecture

```
                TP2 region (fast pair)             overflow region (layer-split)
        ┌──────────────────────────────┐     ┌─────────────────────────────────────┐
layers  │ 0   1   2   ...  L0-1        │     │ L0   L0+1  ...        N-1           │
        │ ┌─────┐                       │     │ ┌─────┐                              │
        │ │6000#1│ TP2 (NCCL, world=2)  │     │ │6000#1│ whole modules, one device each │
        │ │6000#2│ 2-way reduce/layer  │ ──▶ │ │3090 │ (prepared by tensor.to(device))  │
        │ └─────┘                       │     │ │4090 │                              │
        └──────────────────────────────┘     │ │...  │                              │
                                               └─────┘─────────────────────────────┘
        runs in TP worker processes              runs in MAIN process (pseudo-worker
        (mp_model_worker, size-2 NCCL group)      + direct module.forward calls)
```

**Key design decision — keep the NCCL group size 2.** Only the fast pair joins the NCCL process group. The overflow GPUs (3090/4090) are **NOT** TP workers; they are just devices the main process copies whole layers to via `tensor.to(device)`, exactly as layer-split does today. This avoids the 4-way NCCL group entirely (the thing that gave 21 tok/s decode) and keeps the pair reduce at 2-way (the thing that gave 57 tok/s).

**Why the pseudo-worker can run the overflow region:** In TP mode the output device is a `PseudoParentConn`/`PseudoChild` running synchronously *in the main process* (`model_tp_fn.py` `PseudoParentConn.send`). The main process can touch any CUDA device. So after the TP forward returns the hidden state to the main process, the main process runs the layer-split loop directly on the overflow modules. No extra process or NCCL rank is needed for the overflow GPUs.

## What is reused vs. new

**Reused unchanged (both already correct & validated):**
- `_load_tp` + worker/NCCL setup (`model_tp.py`, `model_tp_fn.py`) — used for the TP2 region only, with `active_devices` = the fast pair.
- `_load_autosplit` + `forward_ls`/`prefill_ls` (`model_ls.py`) — used for the overflow region only.
- `moe-tensor-split` channel-split MoE under TP2 (validated correct: `runs/tp_moe_2x6000_*` tokens match layer-split baseline).
- `prepare_for_device` cross-device copy (`module.py:71`) — used at the TP→overflow boundary.

**New (the glue):**
- A combined load path that (a) loads the first `L0` modules TP2 on the pair, then (b) loads the remaining modules whole onto overflow devices (layer-split style, main process).
- A combined forward/prefill path that runs the TP region via `forward_tp`/`prefill_tp`, hands the output to the main process, then runs the overflow region via `forward_ls`/`prefill_ls`.
- A capacity-driven choice of the boundary `L0` (how many layers fit on the pair in TP2).

## The boundary L0

`L0` = number of layers loaded TP2 on the fast pair. The rest (`60 - L0` for MiniMax-M3) overflow.

- **Larger L0** → faster prefill (more layers parallelized on the pair), faster decode (more layers on fast GPUs), but capped by pair VRAM (`use_per_device` sum on the two 6000s).
- **Smaller L0** → more overflow on slow GPUs → slower prefill and decode.

MVP: take `L0` from an explicit config (e.g. `--hybrid-tp-layers L0` or `tp_options["hybrid_tp_layers"]`). A later iteration can derive it automatically from free VRAM on the pair (run the existing `TPAllocator.initial_split` budget logic on just the pair, count whole layers that fit).

> Note: the TP allocator already splits *within* a layer across devices. Here we are choosing *how many whole layers* go to the TP2 group before spilling. The per-layer split on the pair is unchanged (same `--moe-tensor-split` head/channel splitting that already works).

## Files to modify

### 1. `exllamav3/model/model.py` — new combined load + dispatch flag

In `load_gen`, add a branch for the hybrid mode. Reuse the two existing loaders.

```python
# Pseudocode for the new branch (between the `not tensor_p` autosplit branch and the TP branch)
elif hybrid_pp_tp:  # new load mode
    # 1. Partition module list at boundary
    tp_modules = self.modules[:L0]            # prolog + first L0 inner layers
    ls_modules = self.modules[L0:]            # remaining layers + final norm + lm_head

    # 2. Load TP2 region on the fast pair (existing _load_tp, active_devices = pair)
    #    This spawns the size-2 NCCL workers and imports tp_modules into them.
    yield from self._load_tp(
        ...,
        active_devices = fast_pair,           # e.g. [6000_1, 6000_2]
        modules = tp_modules,
        tp_output_device = fast_pair[0],
        tp_options = {"moe_tensor_split": True, ...},
    )
    # The TP output device's pseudo-worker now holds tp_modules' shards.
    # tp_modules remain registered in self.modules too (whole, CPU-resident metadata).

    # 3. Load overflow region layer-split style (existing _load_autosplit), in the MAIN process,
    #    onto overflow devices (and any leftover room on the pair).
    yield from self._load_autosplit(
        ...,
        active_devices = overflow_devices,    # e.g. [3090, 4090, ...] (+ pair leftovers)
        modules = ls_modules,
    )
    # ls_modules are now whole modules with .device set on overflow GPUs.

    self.hybrid_boundary = L0                 # remember boundary for forward
    self.output_device = self.modules[-1].device  # final lm_head device
```

The architecture-specific module builder (`architecture/minimax_m3.py`) already builds `self.modules` as a flat ordered list (embed → layer0 → layer1 → … → norm → lm_head). Splitting that list at index `L0` (offset past the embedding) gives the two regions. Make sure `L0` is expressed as an inner-layer count and the embedding/prelog stays in the TP region (the first module with `layer_idx` is layer 0).

### 2. `exllamav3/model/model.py` — combined forward / prefill

Add `forward_hybrid` / `prefill_hybrid`. Wire them from `forward()`/`prefill()` when `self.hybrid_boundary is not None`.

```python
def forward_hybrid(self, x, params):
    # --- TP region: layers [0, L0) on the fast pair ---
    y = self.forward_tp(x, params, last_kv_module_idx = self.hybrid_last_tp_kv_idx,
                        modules = self.tp_modules)
    # y is now the full hidden state on the TP output device (a 6000), in the main process
    # via the pseudo-worker result.

    # --- boundary handoff ---
    # The first overflow module's prepare_for_device() will tensor.to() it onto its device.

    # --- overflow region: layers [L0, N) layer-split style ---
    y = self.forward_ls(y, params)   # forward_ls already iterates self.fwd_modules with prepare_for_device
    return y
```

`prefill_hybrid` mirrors this:
```python
def prefill_hybrid(self, x, params):
    # TP region prefills its KV layers and stops at the TP region's last KV module.
    self.prefill_tp(x, params, last_kv_module_idx = self.hybrid_last_tp_kv_idx,
                    modules = self.tp_modules)
    # overflow region prefills its KV layers and stops at the GLOBAL last_kv_module_idx.
    # forward_ls handles the prefill flag via last_kv_module_idx_instance.
    self.prefill_ls(<output from tp region>, params)
```

**Two prefill subleties to get right:**
- `last_kv_module_idx` passed to `prefill_tp` must be the TP *region's* last KV-bearing module (index within the TP region), not the global one, so the workers do `end_cpu_reduce_jobs()` and return at the boundary, not at the global end. Compute `self.hybrid_last_tp_kv_idx` at load time = last module index < L0 with `caps.get("kv_cache")`.
- The global `self.last_kv_module_idx` stays as-is; `prefill_ls` uses `self.last_kv_module_idx_instance` to stop at the real last KV layer (which is in the overflow region unless L0 == N).

**The boundary tensor:** `prefill_tp` currently returns `None` (prefill doesn't need the hidden state, only the cache). For `prefill_hybrid` we need the TP region's *output hidden state* to feed the overflow region. Options: (a) add a `return_hidden` flag to `prefill_tp`/`mp_model_forward` so the boundary returns `x` instead of `None`, or (b) since the output device is the pseudo-worker in the main process, read the hidden state out of its local context after the TP forward. (a) is cleaner; it's a small change to `mp_model_forward` (don't `return None` when `idx == last_kv_module_idx` if `return_hidden`).

### 3. `fwd_modules` for the hybrid

`self.fwd_modules` currently lists ALL modules for `forward_ls`. For the hybrid, `forward_ls` must iterate **only the overflow modules**. Build a `self.fwd_modules_ls` = `[(m, instance, idx) for idx, (m, ...) in enumerate(self.fwd_modules) if global_idx >= L0]` at load time. The TP region uses the worker module lists, not `fwd_modules`.

### 4. KV cache ownership (correctness-critical, but should "just work")

The paged cache is **per-module** (each `Attention` owns its K/V tensors on its own device) and unified by `cache_id`. This already supports distributed caches:
- TP region layers: K/V split across the 2 workers (existing TP cache sharding).
- Overflow layers: K/V whole on each overflow device (existing layer-split behavior).

Both coexist because they're different modules. The one thing to verify: the cache object passed in `params["cache"]` must be visible to both the workers (by `id`, via `prepare_inputs_for_tp`) and the main-process overflow modules (directly). Today layer-split reads `params["cache"]` as the object and TP rewrites it to `id(...)`. For the hybrid, keep the real object in `params["cache"]` for the overflow (layer-split) pass and pass the `id` only into the worker dispatch. `prepare_inputs_for_tp` already rewrites to `id` for worker args; just make sure the *original* object is preserved/restored for the LS pass (it already does `params.update(reserve)`).

### 5. Inputs / embeddings

The embedding layer is in the TP region (it's `self.modules[0]`). `forward_tp` already handles embedding dispatch. No change needed as long as the embedding stays in the TP module set.

## Correctness plan (do NOT skip — this is where the pair-NCCL work failed)

The pair-NCCL failure produced *shifted-but-coherent* tokens (not garbage) because the residual drifted. We must prove the hybrid does NOT drift.

1. **Unit check of the boundary:** after load, assert the TP output device holds the same hidden-state norm as a reference single-device run of the same first `L0` layers (use the golden mini4 sandwich fixture at `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`, layer-by-layer trace via existing `debug_hidden_trace`).
2. **Greedy token match (full model):** compare 16–64 greedy tokens against the proven baselines. They MUST match:
   - `runs/tp_moe_2x6000_2k_20260623_2048_hybrid.tokens` (2×6000 TP2 reference)
   - `runs/tp_moe_paired_2k_20260623_2048_hybrid.tokens` (layer-split-dense reference)
   - Expected: `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`
   Any divergence at token 0 → the boundary or cache handoff is wrong. Drift starting mid-sequence → a reduce/reduce-omission bug (revisit the invariant).
3. **Long context:** once 2k matches, run 8k, 16k, 32k to confirm the distributed KV cache + sparse attention stay correct across the boundary (sparse attention is per-head, comm-free, so it should be fine — see findings below).

## Validation commands

Per `AGENTS.md`, always set:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
and verify the RTX PRO 6000 Blackwell is visible in logs.

Smoke test (correctness first, then speed) — adapt the existing bench:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens-list 2048 --modes hybrid \
  --decode-tokens 16 --warmups 0 --repeats 1 \
  --hybrid-pp-tp --hybrid-tp-pair 0,3 --hybrid-tp-layers 50 \
  --use-per-device 86,86,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --moe-tensor-split --tp-backend nccl --tp-output-device 0 \
  --save-tokens runs/hybrid_pptp_2k_test
```
(Exact flag names TBD during impl; the shape is: select hybrid mode, name the fast pair, set L0.)

Speed target (warmed, repeats=3):
| Region config | Prefill tok/s | Decode tok/s (bsz 2–4) | Correct? |
|---|---:|---:|:---:|
| Full TP2 (model fits on pair) | ~1064 | ~57 | ✅ ref |
| Layer-split all GPUs | ~1000 | ~43.6 | ✅ ref |
| **Hybrid PP+TP (target)** | **>1000** (closer to 1064 as L0→N) | **>40** | ✅ must match |

If decode drops below 40: reduce L0 won't help (that adds slow layers); instead check whether the overflow region has too many layers on slow GPUs — the real fix is more capacity on the pair (lower bpw on overflow layers is out of scope; instead move more layers onto the pair by lowering `use_per_device` headroom).

## Indexer / sparse attention note (no change needed)

Investigated during design: the MiniMax-M3 sparse indexer is **already communication-free and per-head split** (`index_q_proj` head-split via `_import_split`, `index_k_proj` replicated, Triton scorer is one program per `(batch, index_head)`, `minimax_m3_topk` lives in each worker's own `params` — no broadcast/reduce anywhere). So sparse attention does not add cross-device traffic at the boundary and requires no special handling in the hybrid. The only minor redundancy is the replicated `index_k_cache` (fp32, ~2 GB/device at 64k); deduping it to one copy is a separate capacity micro-opt, not part of this build.

## Risks / things that could bite

1. **Prefill boundary return value** (`prefill_tp` returns `None`): must thread the hidden state out at `L0`. Small but easy to get wrong; covered by correctness step 1.
2. **`last_kv_module_idx` semantics split across two regions**: the TP workers must stop at the *regional* last KV module, the overflow LS loop at the *global* one. Compute both at load.
3. **Cache `id` vs object**: `prepare_inputs_for_tp` rewrites `params["cache"]` to an int id and restores via `reserve`. The overflow LS pass needs the object. Make sure ordering is TP-pass-then-restore-then-LS-pass.
4. **Embedding/lm_head placement**: embedding must be in the TP region; lm_head (logits_output) is the last module and must end up wherever `output_device` points. `_load_autosplit` already handles the logits gather via `OutputGather`-style final layer; verify the hybrid's final logits device matches what the sampler expects (today `self.output_device`).
5. **Batch > 1 pipeline overlap (future, NOT MVP):** this design is *sequential* handoff (TP region fully, then overflow fully). At bsz 2–4 that's fine for the >40 tok/s bar. True pipeline filling (overlap region N+1 of request A with region N of request B) is a much larger scheduler addition — out of scope for the first cut, but it's where further decode/throughput gains live.
6. **Pseudo-worker blocking:** keep the output device last in dispatch order (existing convention) so the main-process pseudo-worker doesn't enter a collective before the spawned worker has. Already true for size-2; just don't reorder.

## Summary

- **What:** embed a proven TP2 fast-pair region inside a proven layer-split overflow region; hand off the full hidden state at the boundary.
- **Why correct:** both regions independently satisfy "participating devices own the complete layer output" (TP2 = pair owns full layer; overflow = one device owns full layer). No partial-reduce trap.
- **Why it meets the goal:** prefill parallelizes on the fast pair for most layers (near-2×6000 speed); decode keeps most layers on the fast pair (>40 tok/s) with only a few slow overflow layers.
- **Effort:** moderate. Reuses `_load_tp`/`_load_autosplit`/`forward_tp`/`forward_ls` nearly as-is; the new code is the combined load flag, the combined forward with the boundary handoff, and `L0` selection.

## Files summary

| File | Change | Size |
|---|---|---|
| `model/model.py` | `load_gen` hybrid branch; `forward_hybrid`/`prefill_hybrid`; `fwd_modules_ls`; boundary bookkeeping | ~120 new |
| `model/model_tp_fn.py` | optional `return_hidden` flag on `mp_model_forward` for prefill boundary | ~5 |
| `model_init.py` / bench CLI | `--hybrid-pp-tp`, `--hybrid-tp-pair`, `--hybrid-tp-layers` args | ~20 |
| `experiment_result.md` | log correctness (token match) + speed vs the three references | — |
