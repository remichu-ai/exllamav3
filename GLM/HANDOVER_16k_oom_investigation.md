# GLM-5.2 — 16k+ prefill/decode OOM investigation handover

**Created:** 2026-06-26 (tail end of the Step-5 fused-kernel session).
**Branch/worktree/env:** same as `HANDOVER_phase_3_step3_profiling.md` (`glm5.2-phase1`,
`/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`, env `exl_glm`, GPUs 0,3,4 all SM120).
**Why this exists:** the whole Step-3 decode optimization arc pays off at LONG context
(sparse's flat cost vs dense's decline; user goal is hundreds-of-k context), but the
full-model bench OOMs at 16k+ so the crossover curve is STILL unmeasured. This doc is
the focused investigation bootstrap.

## TL;DR diagnosis

**It is a genuine VRAM-headroom problem, NOT a code bug.** ~199.4 GB of weights across
3 GPUs totalling 224 GB (96+96+32) leaves only ~24 GB for KV cache + activations + the
b12x/indexer scratch, and 16k prefill + decode needs more than that. All three GPUs fill
to 94-97% at peak and the allocation that tips it over fails.

## UPDATE 2026-06-26 — RESOLVED (mixed 5-GPU bring-up works)

**Confirmed on the knife's edge:** re-running the 16k sparse bench on the 3-GPU rig
succeeded but left GPU0/GPU3 with only **~3 GB** free at peak (94692/94329 MiB used of
97887). That is the source of the nondeterministic OOM — fragmentation/timing on a
packed device, not a leak.

**The user's fix (add the 3090/4090) works.** Two prerequisites were required:
1. **Rebuild the `exl_glm` ext for SM86/89/120.** It had been built sm_120-only
   (auto-detected only SM120 GPUs at build time). Rebuilt with
   `TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0"`. Now EXL3 quant matmul runs on the 3090/4090.
2. **Gate b12x on device SM capability in the bench.** `set_config()` had force-enabled
   `_b12x_latent_wanted` on every module → b12x CuTeDSL kernel crashed on the 4090
   (`NO_BINARY_FOR_GPU`). Fixed: modules on SM<120 fall back to dense BF16 latent SDPA.

**Results (5-GPU `0,3,4,2,1`, `--reserve 16,16,5,2,2`):** DENSE 16k=22.51 / 32k=18.51
tok/s; SPARSE 16k=15.86 / 32k=14.49 tok/s. SM120 GPUs now have 15–17 GB headroom.
Sparse is flatter (−8.6% vs dense −17.8% over 16k→32k) but crossover not yet by 32k.

**Efficiency caveat:** naive tail-layer offload to the slow 3090/4090 HURTS decode speed
at moderate context (pipeline latency sums all layers; slow GPUs run dense O(N²) + add
sync). Mixed offload is good for FITTING long context (breaks OOM) but the *efficient*
mixed setup the user wants needs segmented MoE-EXPERT offload (keep all sparse attention
on SM120, offload only the memory-bound MoE experts to the 3090/4090) — a separate effort.

Full details: `experiment_result.md` 2026-06-26 entry.

## The numbers (measured 2026-06-26)

- **Weights:** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0` = **199.4 GB**
  (29 safetensors; `num_hidden_layers=78`, `hidden_size=6144`, `kv_lora_rank=512`,
  `num_experts_per_tok=8`).
- **Total VRAM:** GPU0 96 GB + GPU3 96 GB + GPU4 32 GB = **224 GB**. Headroom after
  weights ≈ **24 GB** for KV cache + activations + scratch across all 3 GPUs.
- **Peak usage during 16k prefill (reserve=1.0, the failing default-ish config):**
  GPU0 97164 MiB used / 86 free, GPU3 96803 / 450 free, GPU4 21774 / 10316 free.
  GPU0 and GPU3 are essentially **exhausted**; GPU4 has ~10 GB free but it holds the
  tail layers + the small 32 GB device.
- **Latent KV cache:** 576 dims/token (per Phase 2.2) — at 16k that's modest, but the
  indexer also needs per-layer scratch + the b12x decode scratch, and prefill runs DENSE
  (no sparsity in prefill) so the full attention `[H, s, chunk]` tensors + indexer
  scoring `[s, nH, T]` tensors are the spike.

## How the memory limit actually works in this codebase (verified)

`exllamav3/model/model.py::load` → `_load_autosplit` (`exllamav3/model/model_ls.py`):
- `reserve_per_device` (float GB → `int * 1024**3` bytes) is passed to
  `set_memory_fraction_reserve` (`exllamav3/util/memory.py`), which sets
  `torch.cuda.set_per_process_memory_fraction((free - reserve)/total, device)`.
- **This cap is set ONLY during load, then `unset_memory_fraction` removes it.** So
  `reserve` controls *where weights get placed* (it forces the autosplit to advance to
  the next device when a device's free-minus-reserve is exceeded), NOT how much headroom
  prefill gets. After load completes, every device is uncapped and prefill/decode can use
  all remaining free VRAM.
- Autosplit is sequential: load modules in order; on OOM advance `current_device_i` to
  the next device; if you run out of devices → `RuntimeError: Insufficient VRAM in split`.

## Partial finding: reserve=4.0 gets prefill through but decode still fails

Raising `--reserve` from 1.0 → 4.0 (forcing weights to spread more onto GPU3/GPU4,
leaving GPU0 more headroom) **got 16k prefill to succeed** (it printed `[enc] L=16384`
and reached decode — no prefill OOM). BUT decode then produced `decode=nan tok/s
(n_timed=0, wall=82.5s)` — i.e. zero timed tokens, an exception was swallowed by the
bench harness during the first decode (the b12x cache allocation / first decode JIT).
Peak at reserve=4.0: GPU0 94652 used / 2598 free, GPU3 94249 / 3004 free, GPU4 26740 /
5350 free.

**So the OOM shifts but doesn't fully resolve at reserve=4.0.** Two things to confirm
next:
1. Does the decode `nan` come from a real OOM (b12x decode-cache alloc) or an unrelated
   caught error? Run the **coherence test** (`GLM/test_step3_b12x_sparse.py`) at 16k with
   reserve=4.0 and look at the actual exception, not the swallowed bench nan.
2. Sweep reserve higher (e.g. 6.0, 8.0) to give decode more headroom — but note GPU0/GPU3
   only have 96 GB each and ~199 GB of weights, so there's a hard ceiling.

## Recommended investigation steps for the new session

1. **Reproduce the decode-time failure with a real traceback.** Run the coherence gate
   (not the bench, which swallows the error) at 16k, reserve=4.0, and capture the actual
   exception:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
   GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
   GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
   /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_step3_b12x_sparse.py \
     -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
     -n 8 -cs 16384 --reserve_per_device 4.0
   ```
   Is it a CUDA OOM on decode-cache alloc, or something else (the b12x JIT, the indexer
   scoring tensor `[s,nH,T]`)? The traceback tells you which allocation to attack.

2. **Quantify the KV + scratch cost at 16k.** The latent cache is 576/token; confirm the
   per-token and per-chunk prefill scratch (dense attention `[H, s, chunk]` + indexer
   `[s, nH, T]`) sizes. The spike is likely prefill dense-attention + indexer scoring,
   NOT the latent KV. If so, lowering `--max_chunk` (512 → 256/128) cuts the prefill
   spike at a speed cost — test if 16k prefill+decode completes at max_chunk=256/128.

3. **If pure VRAM is the wall:** the realistic levers are (a) a lower-bpw quant for the
   long-context measurement (a 2.0bpw or 1.75bpw would free ~20-30 GB — there's already a
   `GLM/quantize_glm5_2_full_3.0bpw_2xrtx6000.sh`; the working one is 2.25bpw), or
   (b) bring a 4th GPU into the split (the 3090/4090 are SM<120 and CAN'T run the sparse
   path but CAN hold dense layers in a PP split — the indexer/sparse layers must stay on
   SM120 though, so this is a constrained placement problem), or (c) a smaller
   `index_topk` (2048 → fewer selected keys) which lowers the b12x decode scratch.

4. **Decide the target.** The user's goal is hundreds-of-k context. At 199 GB weights /
   224 GB VRAM, even 32k may be tight. The real question is whether long-context sparse is
   viable on THIS hardware at THIS quant at all, or whether it needs (a) a lower-bpw
   quant, (b) more/SM120 GPUs, or (c) paged/quantized KV for the indexer K-cache. Get the
   16k number first; extrapolate from there.

## What is NOT the problem (ruled out)

- The OOM is identical for baseline and the fused-kernel path (Step 5 verified) — it's
  not caused by the decode optimization, it pre-dates it.
- It's not the `set_memory_fraction` cap during prefill — that cap is unset after load.
- It's not a leak — usage is stable across the run; it's a steady-state exhaustion.
- GPU4 (32 GB, holds tail layers) consistently has ~10 GB free at peak — the wall is on
  GPU0/GPU3 (the two 96 GB devices holding most of the 78 layers + dense prefill).

## Reproduce commands

Memory-monitored 16k bench (captures per-GPU usage timeline to /tmp/memlog_*.txt):
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
RES=4.0   # sweep 1.0 / 4.0 / 6.0 / 8.0
( CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
    --lengths 16384 --sparse_only --n_warm 1 --n_meas 1 --reserve $RES --max_chunk 512 \
    > /tmp/oom_run_$RES.log 2>&1 ) &
BP=$!
for i in $(seq 1 120); do nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits | tr '\n' ' '; echo " | t=${i}s"; sleep 1; done > /tmp/memlog_$RES.txt &
wait $BP
```
Parse the timeline with: `python3 -c "import re; lines=[l for l in open('/tmp/memlog_4.0.txt') if 't=' in l]; ..."` (see the session transcript for the parser).
