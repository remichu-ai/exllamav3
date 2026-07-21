# Handover 2026-07-08 — b12x PCIe one-shot allreduce on 3090s + two-TP-segment topology investigation

**Status:** continued again on 2026-07-08 evening. Gating measurement failed before latency timing: b12x one-shot builds and creates IPC channels, but the first custom all-reduce hangs on rank0. This now reproduces on both 3090/SM86 pairs and the RTX PRO 6000 Blackwell/SM120 pair.
**Repo:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Model (3.0bpw production, MUL1):** `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`
(older non-MUL1 3.0bpw: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0`)

---

## TL;DR

1. **Meo's opening question:** for GLM-5.2 TP+LS, is there a "slice place" inside MLA where the inter-GPU transfer is smaller than the full hidden state (6144) — e.g. the small MLA latent — so we cut "inside MLA instead of between layers"?
   - **Answer: no, structurally.** The MLA latents (q_lora=2048, kv latent=576) are *transients inside the attention block*, consumed before the residual add. The residual stream (what crosses layers in LS, and what gets all-reduced in TP) is **always hidden_size=6144** by construction (`o_proj` / MoE `down` output). The small latent does not live on the transfer path, so cutting at it cannot shrink the transfer. The current DeepSeek TP scheme *already* exploits the small latent — by **replicating** `q_a_proj`/`kv_a_proj_with_mqa` to avoid communicating it at all.
2. **The real TP bottleneck (from prior profiling):** all-reduce **count × per-call latency**, not payload size or bandwidth. ~120 all-reduces/decode-token (60 TP'd layers × {attn,MoE}), each over `(1,1,6144)` = 12 KB, realized at **~50–80 µs/call** → **6–10 ms/tok/rank**. The NCCL *floor* is ~9.5 µs; the gap is NCCL's per-call software overhead stacked 120-deep. **Payload size is almost irrelevant** — which is exactly why "make the tensor smaller" can't help.
3. **Meo's correction (verified):** "the 3090s have P2P with each other — did you factor that in?" — **No. Two assumptions I made were wrong and are retracted:**
   - ❌ "3090 comm is the worst fabric, kills a 3090 TP segment" → **RETRACTED.** Measured: 3090↔3090 `can_device_access_peer=True`, NCCL `all_reduce` (6144 elem) ≈ **11.3 µs** (vs 6000 Pros ≈ 9.5 µs) — comparable.
   - ❌ "b12x PCIe one-shot is SM120-only" → **FALSIFIED.** `pcie_oneshot.cu`/`.py` have **zero arch guards**; it JIT-compiles and loads on **sm_86 (3090)** (verified — a real `.so` was built under `cu132`).
4. **Continuation result (2026-07-08 evening):** the one-shot path is **not currently runnable in this environment**. A new instrumented probe (`GLM/probe_b12x_pcie_oneshot_latency.py`) shows NCCL init, `PCIeOneshotAllReducePool.from_process_group`, and default channel/CUDA-IPC setup all succeed; the first custom `pool.all_reduce` then hangs on rank0 while rank1 reaches the post-first barrier. This reproduces on 3090 pairs `3,4`, reversed `4,3`, and `1,3`, at `n_elem=6144` and `n_elem=8`; it also reproduces on the SM120 RTX PRO 6000 pair `0,6` at `n_elem=6144`. So the earlier suspected CPU-object/NCCL metadata-exchange cause is retracted, and the failure is not SM86-specific. A gloo exchange group will not fix this observed failure. **Do not proceed to two-TP-segment end-to-end work unless the custom kernel/protocol is fixed or replaced.**

---

## Origin / context

- Prior TP+LS work is documented in `GLM/TOP3_SPEED_IDEAS_IMPLEMENTATION_PLAN.md` (sessions 2026-07-01). Matched-device TP (6000 Pros only) was **correct but too communication-heavy**: 4k decode **11.8 tok/s** vs non-TP **~24 tok/s**. Both `moe_tensor_split=true` and default expert-parallel MoE were negative.
- The profile's own exit rule (TOP3 plan lines 1049, 1162–1167): *"continue TP only if the next change directly reduces all-reduce/broadcast count or latency."*
- The b12x library ships a PCIe one-shot allreduce for no-NVLink rigs (`FINDINGS.md` §3): `b12x/distributed/pcie_oneshot.cu` / `.py`.
- This thread evaluates whether the one-shot kernel (lower per-call latency) + a 3090 TP segment (load-balance off the overloaded 6000 Pros) makes TP a real speed path.

---

## Architecture facts (GLM-5.2 MLA), and why the latent is not a transfer point

Config (`.../GLM-5.2-exl3-3.0bpw-idx6.0/config.json`):
```
hidden_size = 6144          num_hidden_layers = 78
num_attention_heads = 64    qk_nope=192  qk_rope=64  v_head=256
q_lora_rank = 2048          kv_lora_rank = 512
n_routed_experts = 256      num_experts_per_tok = 8     first_k_dense_replace = 3
```

MLA projection topology (`exllamav3/modules/mla.py:122–129`, forward `_project` at `mla.py:791–820`):
```
q_a_proj            hidden(6144) -> q_lora(2048)        # SMALL (transient)
kv_a_proj_with_mqa  hidden(6144) -> kv_lora(512)+rope(64)=576   # SMALL (the MLA cache; transient)
q_b_proj            q_lora(2048) -> H*qk(64*256=16384)
kv_b_proj           kv_lora(512) -> H*(qk_nope+v)(64*448=28672)
o_proj              H*v(64*256=16384) -> hidden(6144)   # OUTPUT = hidden_size (residual stream)
```

Block structure (`exllamav3/modules/transformer.py`): `x = x + attn(x); x = x + mlp(x)`.
- The 576/2048 latents are computed, consumed by q_b/kv_b/attention, and **discarded before the residual add**. They never cross a layer boundary and are never what an all-reduce sums.
- The attention output that enters the residual is `o_proj(...) = 6144`, by construction. The MoE output is `down(...) = 6144`. **Both the LS inter-layer transfer and the TP all-reduce carry 6144.** There is no cut inside MLA that makes the transfer smaller.

**The small-latent lever is already pulled — in the other direction.** The implemented DeepSeek TP scheme (`mla.py:506–523` `make_tp_allocation`, `tp_export`/`tp_import`) **replicates** `q_a_proj` + `kv_a_proj_with_mqa` on every rank *because* their outputs are small — it is cheaper to replicate the cheap down-projections than to communicate the latent. The alternative (split the down-proj, broadcast the 2048+576 latent) would **add** a comm call per layer on top of the unavoidable `o_proj` all-reduce — wrong direction for a latency×count bottleneck.

> Real levers for the TP bottleneck are **(a) lower per-call all-reduce latency** (b12x PCIe one-shot) and **(b) fewer all-reduces** (fusion / reduced-communication MoE). Neither is "smaller payload."

---

## The actual bottleneck (measured, prior runs)

From `TOP3_SPEED_IDEAS_IMPLEMENTATION_PLAN.md`:
- Lines 1044–1046 / 1155–1160: decode-shaped `(1,1,6144)` NCCL all-reduces = **~120/token**; realized cost **~6–10 ms/tok/rank** (rank1 up to ~20 ms/tok in the EP run).
- Lines 761–766 (P2P probe, two 6000 Pros): `can_device_access_peer` True; raw D2D ~5.7 µs floor; **NCCL `all_reduce` 6144 elem ≈ 9.5 µs**; gloo (CPU-bounce) ~70–100 µs (too slow).

Decomposition: total bytes all-reduced/token ≈ 120 × 12 KB ≈ 1.4 MB (≈120 µs at 11.5 GB/s) but we paid ~6–10 ms ⇒ **~98% of the cost is fixed per-call overhead, not bandwidth.** This is why payload size is irrelevant.

---

## Hardware (current rig, 2026-07-08)

```
GPU0  RTX PRO 6000 Blackwell  96 GB  SM120   ~1.8 TB/s
GPU6  RTX PRO 6000 Blackwell  96 GB  SM120   ~1.8 TB/s
GPU7  RTX 5090                32 GB  SM120   ~1.8 TB/s
GPU2  RTX 4090                24 GB  SM89    ~1.0 TB/s
GPU1  RTX 3090                24 GB  SM86    ~0.94 TB/s
GPU3  RTX 3090                24 GB  SM86
GPU4  RTX 3090                24 GB  SM86
GPU5  RTX 3090                24 GB  SM86
```
- **4× 3090s now present** (1,3,4,5). Aggregate 3090 HBM bandwidth ≈ 4 × 0.94 = **~3.76 TB/s** (vs two 6000 Pros ≈ 3.6 TB/s).
- `nvidia-smi topo -m`: **all `NODE`/`PHB`, no NVLink anywhere.** GPU3↔GPU4 = `PHB` (marginally closer); everything else `NODE`.
- At bsz=1 decode, MoE is **pure weight-read bandwidth** (proven B0, `TOP3` plan line 614): ~84 MB expert weights/layer/token at 2.25bpw. TP halves (2-way) or quarters (4-way) the per-GPU read.

---

## Measured facts this session (these correct prior assumptions)

### 1. 3090↔3090 P2P works and is comparable to the 6000 Pros

`GLM/probe_p2p_latency.py` (reused, no code change). All numbers are the 6144-elem / 12 KB / bf16 point.

| metric | 6000 Pros (prior) | 3090 3↔4 (PHB) | 3090 1↔3 (NODE) |
|---|---|---|---|
| `can_device_access_peer` | True | **True** | **True** |
| raw P2P D2D copy | ~5.7 µs floor | 10.5 µs (1.2 GB/s) | 8.4 µs (1.5 GB/s) |
| NCCL `all_reduce` | 9.5 µs | 11.3 µs | 11.1 µs |
| gloo `all_reduce` (CPU-bounce) | ~70–100 µs | ~74–100 µs | ~69–97 µs |

⇒ 3090 NCCL all-reduce is only **~15–20% slower** than the 6000 Pros. `NODE` vs `PHB` barely matters here. Direct P2P (no CPU bounce) is confirmed.

Reproduce:
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,4 $PY GLM/probe_p2p_latency.py --n_elems 64,512,3072,6144,8192,32768
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,3 $PY GLM/probe_p2p_latency.py --n_elems 64,512,3072,6144,8192,32768 --port 29514
```

### 2. b12x PCIe one-shot **builds + loads on SM86** (the gating build fact — PASSED)

Single-process JIT load on a lone 3090:
```
device: NVIDIA GeForce RTX 3090 cap (8, 6)
LOAD OK in 0.0s -> /home/remichu/.cache/torch_extensions/py312_cu132/b12x_pcie_oneshot_ext/b12x_pcie_oneshot_ext.so
has init_custom_ar: True   has all_reduce: True
```
- `pcie_oneshot.py:_load_extension()` compiles with `extra_cuda_cflags=["-O2","--expt-relaxed-constexpr"]` and **no `gencode`/arch pin** ⇒ torch builds for the current GPU's arch (sm_86 here). No SM120 gate exists.
- Supports world sizes {2,4,6,8,10}, dtypes {fp16,bf16,f32}, `max_size` up to 8 MB.

Reproduce:
```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/b12x
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 TORCH_CUDA_ARCH_LIST="8.6" \
PYTHONPATH=/mnt/nvme2n1/gallama2/minimaxm3/b12x $PY - <<'EOF'
import torch
from b12x.distributed.pcie_oneshot import _load_extension
print("cap", torch.cuda.get_device_capability(0))
ext=_load_extension(); print("OK", ext, hasattr(ext,"all_reduce"))
EOF
```

### 3. b12x PCIe one-shot channel setup succeeds, but first custom `all_reduce` hangs (FAILED)

`GLM/probe_b12x_pcie_oneshot_latency.py` was added to localize the canonical torture-test hang. It prints each phase and can skip timing (`--iters 0`) so the first all-reduce is isolated.

Observed on 3090 pairs `CUDA_VISIBLE_DEVICES=3,4`, reversed `4,3`, and `1,3`:

- NCCL `init_process_group` succeeds.
- `PCIeOneshotAllReducePool.from_process_group(...)` succeeds.
- Default `pool.for_stream()` channel creation succeeds, which means CUDA IPC metadata exchange and eager channel buffer setup complete.
- The first custom `pool.all_reduce(... n_elem=6144 bf16 ...)` launches on both ranks; rank1 returns and reaches a post-first `dist.barrier`, but rank0 never returns. The command times out (`exit 124`). Same symptom with `n_elem=8`.

Observed again on the SM120 RTX PRO 6000 pair `CUDA_VISIBLE_DEVICES=0,6`:

- Same phase progression: NCCL init succeeds, pool/channel setup succeeds.
- First custom `pool.all_reduce(n_elem=6144 bf16)` hangs on rank0 while rank1 reaches the post-first barrier.
- This run used busy cards (local vLLM was not stopped), so setup latency was noisy, but the failure point is the same first custom kernel.

Reproduce:
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,4 \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  timeout 90s $PY -u GLM/probe_b12x_pcie_oneshot_latency.py \
  --world_size 2 --n_elems 6144 --warmup 0 --iters 0

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6 \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  timeout 120s $PY -u GLM/probe_b12x_pcie_oneshot_latency.py \
  --world_size 2 --n_elems 6144 --warmup 20 --iters 100
```

Conclusion: the live blocker is in the b12x one-shot custom kernel/protocol, not in pool metadata exchange. The proposed gloo exchange-group fallback will not address this observed failure. Treat the topology idea as blocked/dead unless this kernel-level failure is fixed.

---

## The proposal: two-TP-segment topology with one-shot allreduce

**Topology idea (Meo):** two independent TP segments instead of TP+LS tail.
- Segment A: TP across the two RTX PRO 6000 (cuda 0,6).
- Segment B: TP across the 3090s (cuda 1,3,4,5) — up to 4-way.
- (5090/4090 placement TBD — likely LS, or fold 5090 into segment A.)

**Why this was plausible before the failed one-shot gate:**
1. One-shot allreduce lowers per-call latency on **both** segments toward the D2D floor (~6 µs 6000, ~8–10 µs 3090), collapsing the 6–10 ms/tok NCCL overhead that killed matched-device TP.
2. 4-way TP on 3090s: each 3090 reads **¼** of its layers' weights (vs full read under LS), so the 3090 segment can host a real slice of layers — the old "tail is only 11% of decode" finding was under LS (full weight read each), not TP.
3. Offloading layers off the overloaded 6000 Pros (currently ~79% of decode, lines 698–709) onto 4× 3090s (aggregate ~3.76 TB/s ≈ two 6000 Pros) rebalances the memory-bound decode.

**What it does NOT do:** it does not reduce all-reduce *count* (each segment still does 2/layer/token; total ≥ 2×total_TP_layers). It only attacks per-call *latency* via the one-shot kernel. Because the first one-shot all-reduce currently hangs even on the SM120 pair, this proposal is blocked before end-to-end testing.

---

## START HERE (next agent) — if continuing anyway

The original Step 1–3 latency measurement cannot currently be completed because the first custom one-shot all-reduce hangs before timing. The narrow next choices are:

1. **Stop this topology track (recommended for speed work):** NCCL already works on 3090 pairs at ~11.1-11.3 µs for 6144 bf16, but prior TP profiling showed NCCL per-call overhead still leaves TP far below non-TP decode. Without a working lower-latency one-shot backend, the two-TP-segment topology does not pass its own gate.
2. **Kernel/protocol debug (only if explicitly desired):** inspect `b12x/distributed/pcie_oneshot.cu` around `multi_gpu_barrier` / `pcie_allreduce_kernel`. The asymmetric symptom is rank1 completes while rank0 waits forever on the first kernel, across physical GPU orderings. That suggests a peer-visible signal/protocol issue, not Python metadata exchange. A minimal CUDA signal write/read probe would be the next diagnostic before touching ExL TP integration.
3. **Do not build the two-TP-segment YAML or ExL backend wiring yet.** The required acceptance signal (working 2-way/4-way one-shot with latency below NCCL) is not available.

**Constraints to respect (AGENTS.md / TOP3 guardrails):**
- Placement *strategy* changes are paused, but TP/compute-distribution on a pinned placement is carved out as allowed (precedent: TP-tail/TP-fast sessions). Confirm with Meo if a topology change blurs the line.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for all GLM/ExL runs.
- Fast-iterate: one config, compare to previous best; full sweeps only for reference snapshots.
- 3.0bpw is the target quant (AGENTS: 3.0bpw makes matched-device TP *more* impactful, not less — weight bytes grow, so the memory-bound read dominates more).
- The long-running vLLM container uses GPUs 0,6 — check `nvidia-smi` and avoid disrupting it if it's loaded (it was idle during this session).

---

## Key file references

- MLA module + TP sharding: `exllamav3/modules/mla.py` (`make_tp_allocation` 525–574, `tp_export` 575–640, `tp_import` 640–748, `forward` all_reduce hook 880–881, projection dims 122–129).
- Segmented TP+PP loader: `exllamav3/model/model_segmented.py`, `model_tp_alloc.py`, `model_tp*.py`.
- Existing topology template: `GLM/glm5_2_tp2pp_topology.yaml` (6000-Pro TP + LS tail). Siblings: `..._moe_ep.yaml`, `..._5gpu_tail.yaml`, `..._6gpu_tail.yaml`.
- P2P probe: `GLM/probe_p2p_latency.py`. Layer-placement probe: `GLM/probe_layer_placement.py`. TP correctness: `GLM/test_mla_tp_correctness.py`. Decode bench: `GLM/bench_step3_decode_vs_ctx.py` (has `--tensor_p`). Decode profiler: `GLM/profile_dense_decode.py` (has `--tensor_p`).
- b12x one-shot: `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/distributed/pcie_oneshot.{py,cu}`, `_cuda_ipc.py`; torture test `.../b12x/tests/distributed/test_pcie_oneshot_torture.py`; unit (mock) test `test_pcie_oneshot.py`.
- Prior TP history + decisions: `GLM/TOP3_SPEED_IDEAS_IMPLEMENTATION_PLAN.md` (sessions 2026-07-01, esp. lines 618–730, 771–839, 1023–1168).

---

## Open questions for the next agent

1. **Resolved negatively for now:** real one-shot latency cannot be measured because the first custom all-reduce hangs before timing (confirmed on 3090 pairs and SM120 RTX PRO 6000 pair).
2. **Corrected diagnosis:** `PCIeOneshotAllReducePool.from_process_group` itself does not hang in the instrumented probe; channel setup succeeds. The hang is in the first custom `pool.all_reduce` kernel/protocol.
3. If continuing kernel debug, why does rank0 wait forever while rank1 completes in `pcie_allreduce_kernel` on both SM86/3090 and SM120/6000 Pro PCIe?
4. ExL backend wiring and optimal layer split are not worth solving unless the one-shot backend is made reliable.

## Log requirement

When Step 1–3 measurements are taken, log them in `GLM/experiment_result.md` (date, exact commands, GPU settings, measured µs/call, correctness). These P2P + SM86-build findings already correct documented assumptions and should be recorded even if the topology idea is later abandoned.
