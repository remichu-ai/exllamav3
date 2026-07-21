# GLM-5.2 SM86 EXL3 GEMV optimization handover

**Created:** 2026-07-13 +08

**Next-session objective:** profile and optimize the batch-1 EXL3 MoE GEMV on
RTX 3090 (SM86), then promote only a correctness-safe 64k sparse win.

**Branch/worktree:** `glm5.2-mtp-allocator-fix`,
`/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`

**Known-good implementation/promotion:** `11fe830`, `203b15b`

**Production model:**
`/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`

## 0. First profiling/optimization session outcome (2026-07-13 19:33-19:53 +08)

The mandatory NCU gate is complete. The SM86 routed gate kernel is **not simply
DRAM-bandwidth limited**:

- clean wrapper timing reproduced at gate/up/down `86.0/86.0/101.4 us`, summed
  `273.4 us`;
- NCU gate duration `100.93 us` at fixed base clocks, DRAM `43.46%` / `395.77
  GB/s`, actual `37.87 MB` read + `2.04 MB` write;
- compute/SM `78.29-78.54%`, ALU the leading pipeline at `67.2%`;
- achieved occupancy `91.66%` / 44 active warps per SM, 40 registers/thread,
  no spills;
- 11.00 active and 4.04 eligible warps/scheduler, with at least one eligible
  warp on 83.40% of cycles;
- leading average stalled warps per issue-active cycle: not-selected `3.85`,
  long-scoreboard `3.70`, math-pipe throttle `2.77`, barrier only `0.57`;
- instruction attribution is dequant/compute heavy: 693.3M integer versus
  100.7M FFMA thread instructions.

Logs are `/home/remichu/logs/glm-sm86-gemv-{base,ncu-gate,ncu-pipes,ncu-stalls}.log`.
The actual gate launch is SPLIT_K=16; see the corrected code map below.

Two bounded candidates are closed:

1. SM86-only modulo-24 -> conditional-subtract wrapping in `dq8<3>` was **2.6%
   slower** (`273.4 -> 280.4 us`) and was removed.
2. The already-implemented residual-int8 multi-matrix path was **2.29x slower**
   (`626.6 us`) because it processes the eight experts sequentially through a
   cooperative grid. Do not integrate it. `bench_bsz1_mgemm_splitk.py` now has
   `--backend int8` so this conclusion is directly reproducible.

The baseline extension was rebuilt and imported from this worktree. The
restored check measured `276.5 us` summed (gate/up exactly `86.0/86.0 us`; down
`104.4 us`). The legacy routed probe was repaired: its down path had illegally
aliased input and Hadamard scratch, and its generic threshold was not calibrated
for SM86 scalar reduction. It now passes on the 3090 at gate/up/down relmean
`0.002462/0.002475/0.003301`, while retaining the stricter threshold on newer
architectures. The SM120 control passed at `0.000343/0.000359/0.000597`.
Candidate-versus-baseline production-MUL1 parity remains a separate mandatory
gate.

No candidate met the >=5% component bar, so the production 64k run was
correctly skipped. The promoted `1696.8 / 29.50 tok/s` result is unchanged. A
future int8 lever must be a **new truly batched expert-parallel kernel**, not the
existing serial cooperative multi-matrix path. Otherwise require a new NCU/SASS
idea that materially reduces the balanced integer/FMA work without lowering
occupancy.

## 1. Scope and non-goals

The measured opportunity is in the **MoE expert MLP**, specifically the
`exl3_gemv_mgemm_gr` batch-1 routed-expert path on SM86. It is not currently
attributed to MLA or DSA.

Keep the first session narrow:

- Profile the existing routed-expert GEMV on one physical RTX 3090.
- Establish actual DRAM throughput, cache behavior, occupancy, and warp stalls.
- Change only the SM86 specialization justified by that profile.
- Preserve SM89/SM120 behavior unless a shared change is proven neutral.
- Use the single production 64k sparse benchmark only after a candidate passes
  the component speed and correctness gates.

Do **not** start by changing:

- MLA, DSA selection, sparse gather, cache layout, or indexer kernels;
- layer placement (`pro27_24` is rejected and remains unpromoted);
- `GLM_GEMV_SPLIT_K` heuristics (the full `{1,2,4,8,16}` sweep is already
  negative; the current default won on both SM86 and SM120);
- quantization, routing semantics, top-k, or accumulation precision;
- MTP/DSpark, which are separate closed tracks without a new checkpoint or
  verifier lever.

## 2. Production baseline to protect

The fresh post-commit 64k confirmation used the prior promoted placement, not
`pro27_24`:

| metric | promoted baseline |
|---|---:|
| prefill | **1696.8 tok/s** |
| TTFT | **38.624 s** |
| decode | **29.50 tok/s** |
| prompt/cache | 65,536 / 65,792 tokens |
| decode sample | 4 warm, 47 timed (`--n_meas 48`) |
| quality | 51 tokens, 41 unique, max run 1, coherent |

Exact placement:

```text
CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
logical devices: 6000 Pro, 6000 Pro, 5090, 4090, 3090, 3090, 3090, 3090
layer split:     26 / 24 / 6 / 5 / 4 / 4 / 4 / 5
reserve GiB:     4  / 4  / 1 / .5 / .5 / .5 / .5 / .5
placement: GLM/glm5_2_placement_8gpu_3bpw_64k.yaml
```

The confirmation log is
`GLM/logs/glm_3bpw_64k_async_confirm_20260713_1912.log`. The complete result is
in `GLM/experiment_result.md` under `2026-07-13 19:12-19:14 +08`.

## 3. What the existing bandwidth result means

The real-weight probe `GLM/bench_bsz1_mgemm_splitk.py` loads 64 routed experts
from layer 30 and changes the selected eight experts across iterations so their
working set exceeds the RTX 3090's 6 MiB L2 cache.

It measures the complete `exl3_gemv_mgemm_gr` wrapper:

1. per-selected-expert input Hadamard;
2. pointer-list quantized GEMV;
3. output Hadamard and, for down projection, weighted reduction.

Its reported bandwidth is:

```text
effective packed-weight bandwidth = packed EXL3 payload bytes / wrapper time
```

This is **not yet a hardware-counter measurement of DRAM traffic**. Metadata,
Hadamards, dequantization, reductions, and instruction stalls consume time but
are not included in the byte numerator. It is still a valid same-workload GPU
comparison:

| GPU | effective weight bandwidth | approximate peak fraction |
|---|---:|---:|
| RTX 3090, SM86 | **369-439 GB/s** | **40-47%** |
| RTX PRO 6000, SM120 | **1250-1290 GB/s** | **70-72%** |

The full decode `nsys` trace also places the routed expert main calls near
77-79 us on SM86 versus about 29.9 us on SM120. Whole-layer decode busy is
approximately 0.63-0.65 ms on the 3090s versus 0.35-0.38 ms on the Pros.

Closing roughly half of the routed-kernel efficiency gap across the four 3090
segments was estimated to save about **1.2 ms/token**, enough to move 29.50
tok/s into the 30.5 tok/s range. Treat that as a sizing estimate, not a result.

## 4. GLM-5.2 MoE structure: routed versus shared

The production config has:

```text
num_hidden_layers       = 78
first_k_dense_replace   = 3
n_routed_experts        = 256
num_experts_per_tok     = 8
n_shared_experts        = 1
moe_intermediate_size   = 2048
hidden_size             = 6144
```

Layers 0-2 are dense. Each of layers 3-77 has:

- top-8 routing among 256 routed experts; and
- one separate, always-on shared expert of the same 2048 intermediate width.

The shared expert is not routed expert ID 0 or any other fixed ID. It has
separate `mlp.shared_experts.{gate,up,down}_proj` weights and its output is added
to the routed result. There is one shared expert **per MoE layer**, not one
global expert reused by the model.

The 369-439 GB/s result covers the eight **routed** experts only. The shared
expert uses the ordinary `GatedMLP`/scalar `exl3_gemv` path and should be
profiled separately only after the routed attribution is complete. Its fixed
access pattern may be a useful second lever, but do not mix it into the first
kernel result.

Production projection shapes for the routed path are:

```text
gate/up: A [1, 1, 6144] -> C [8, 1, 2048], FP16 output
down:    A [8, 1, 2048] -> C [8, 1, 6144], FP32 accumulation/reduction
slots:   8 selected routed experts
quant:   3.0bpw MUL1
```

## 5. Code map

| File | Purpose |
|---|---|
| `GLM/bench_bsz1_mgemm_splitk.py` | real production-weight timing probe; default split-K already wins; `--backend int8` reproduces the serial cooperative no-go |
| `GLM/probe_f2_mgemv_routed.py` | routed gate/up/down correctness versus `exl3_mgemm` |
| `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh` | main scalar-FMA GEMV kernels, Hadamard helpers, reduction |
| `exllamav3/exllamav3_ext/quant/exl3_gemv.cu` | dispatch, `choose_split_k`, graph parameter recording |
| `exllamav3/modules/block_sparse_mlp.py` | production routed call and shared-expert execution |
| `exllamav3/architecture/glm5_moe_dsa.py` | GLM routed/shared expert construction |
| `GLM/FINDINGS_SPARSE_DECODE_64K_30TPS_2026-07-13.md` | source measurements and full 30 tok/s investigation |
| `GLM/run_3bpw_64k_baseline.sh` | sole full-model promotion command |

The main routed kernel is `exl3_gemv_mgemm_kernel` around line 228 of
`exl3_gemv_kernel.cuh`. Its launch is currently:

```text
grid  = (N / 16, 1, 8 slots)
block = (32 lanes, SPLIT_K warps)
SM86 default SPLIT_K = 16 for gate/up (6144 -> 2048)
SM86 default SPLIT_K = 8 for down    (2048 -> 6144)
```

The gate value is confirmed by the 2026-07-13 NCU capture
(`exl3_gemv_mgemm_kernel<3, false, 2, 16>`), rather than inferred from the
heuristic. The earlier blanket “SPLIT_K=8” description was incorrect.

## 6. Mandatory first step: profile SM86 with `ncu`

Do not edit the kernel before this gate. The host has:

```text
/proc/driver/nvidia/params: RmProfilingAdminOnly=1
/usr/local/cuda/bin/ncu
passwordless sudo: available as of 2026-07-13
```

Physical GPU 1 is an RTX 3090. With PCI ordering, expose only that GPU so it
becomes `cuda:0` inside the probe. Confirm it is idle first.

### 6.1 Clean real-weight timing baseline

Run long/profiling work in tmux and log it:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
mkdir -p /home/remichu/logs

tmux new-session -d -s glm-sm86-gemv-base \
  "cd $PWD && \
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
   /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
   GLM/bench_bsz1_mgemm_splitk.py --device cuda:0 --layer 30 \
     --experts 64 --iters 100 --split_k 0 \
   2>&1 | tee /home/remichu/logs/glm-sm86-gemv-base.log"
```

`--split_k 0` means the current heuristic only. Do not repeat the old sweep.
Record gate, up, down, and their summed `layer(g+u+d)` time.

### 6.2 First counter capture: routed gate projection

The benchmark performs 20 warmups then 100 measured calls per projection. With
the kernel filter below, `--launch-skip 20` selects the first measured gate
projection rather than a warmup. `ncu` cache control should prevent replay from
turning this into an accidental hot-L2 result.

```bash
tmux new-session -d -s glm-sm86-gemv-ncu-gate \
  "cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
   sudo env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
   /usr/local/cuda/bin/ncu \
     -k regex:exl3_gemv_mgemm_kernel \
     --launch-skip 20 --launch-count 1 \
     --cache-control all --clock-control base \
     --section SpeedOfLight \
     --section MemoryWorkloadAnalysis \
     --section WarpStateStats \
     --section Occupancy \
     /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
       GLM/bench_bsz1_mgemm_splitk.py --device cuda:0 --layer 30 \
         --experts 64 --iters 100 --split_k 0 \
   2>&1 | tee /home/remichu/logs/glm-sm86-gemv-ncu-gate.log"
```

If the kernel regex does not match, list kernel names with a short `ncu
--query-metrics`/`nsys` pass and correct the regex; do not broaden the capture to
thousands of unrelated kernels.

For later projection-specific captures with the unchanged benchmark:

```text
gate first measured call: launch-skip 20
up first measured call:   launch-skip 140  (120 gate + 20 up warmups)
down first measured call: launch-skip 260  (120 gate + 120 up + 20 down warmups)
```

Start with gate. Profile down only if gate attribution does not explain the
total or if its FP32 reduction clearly needs separate treatment.

### 6.3 Metrics that decide the next action

Capture and record at least:

- kernel duration and achieved occupancy;
- `dram__throughput` percent of sustained peak and actual DRAM bytes;
- L1/TEX and L2 hit rates and throughput;
- active and eligible warps per scheduler;
- registers per thread and resident blocks/warps;
- warp stalls, especially long scoreboard, MIO throttle, math-pipe throttle,
  not-selected, and barrier;
- instruction mix if the memory and occupancy sections do not explain the gap.

Interpretation ladder:

1. **High actual DRAM throughput, low effective payload throughput:** the time
   is likely metadata/dequant/Hadamard/reduction or excess traffic, not a lack
   of memory requests. Measure stage 1/2/3 separately before changing tiling.
2. **Low DRAM throughput + high long-scoreboard + few eligible warps:** improve
   memory-level parallelism, coalescing, or prefetch in an SM86-only kernel.
3. **Low achieved occupancy due registers:** reduce register pressure or try an
   SM86 launch-bounds/block specialization; do not blindly change split-K.
4. **High MIO/math-pipe throttle:** dequantization or conversion issue; inspect
   `dq_dispatch`, half2/float conversion, and instruction scheduling.
5. **High barrier/reduction fraction:** isolate the shared-memory split-K
   reduction, especially the FP32 down projection.
6. **Unexpected high L2 hit rate:** the probe is not reproducing cold routed
   experts. Verify fresh expert selections and cache control before trusting it.

Do not claim “40% physical bandwidth utilization” until the hardware counter
actually supports that statement.

## 7. Candidate hypotheses after profiling

Only fund the branch supported by counters. Plausible candidates include:

1. **SM86-only load/dequant scheduling.** Add an `__CUDA_ARCH__ == 860` or
   `< 890` specialization for vectorized/coalesced trellis loads or software
   prefetch of the next K tile. Keep SM120 SASS unchanged.
2. **Reduce redundant activation work.** Within each warp, lanes sharing the
   same `lane % 4` reload the same activation `half2` values for different N
   columns. Warp broadcast or a small shared/register staging scheme may reduce
   loads/conversions if NCU shows instruction or MIO pressure. Weight traffic is
   still dominant, so reject this if the counter projection is tiny.
3. **Occupancy-specific block shape.** The current SM86 path uses eight warps
   per CTA. A separate kernel may improve resident/eligible warps without
   changing the global split-K policy. Measure; do not infer from theoretical
   occupancy alone.
4. **Reduction specialization.** The shared `reduce[SPLIT_K][16]`, barrier, and
   warp-0 final sum may deserve a warp-shuffle or two-stage SM86 variant if
   barrier/reduction stalls are material, especially for down projection.
5. **Gate+up fusion, later only.** Gate and up share input and selected experts,
   but use distinct quant metadata. A fused kernel could save launches and some
   input work, then directly form the SiLU product. This is more invasive and
   must follow a counter-backed component estimate.
6. **Shared expert, separate second track.** Its fixed weights and ordinary
   scalar GEMV may have better optimization options, but measure its
   `tb_moe_shared` share independently. Never combine its result with routed
   bandwidth accounting.

## 8. Correctness and speed gates

### Gate A: extension build/import

Use CUDA 13.2 to match the `exl_glm` torch build and compile all installed GPU
architectures:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_HOME=/usr/local/cuda-13.2 \
PATH=/usr/local/cuda-13.2/bin:$PATH \
LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64:${LD_LIBRARY_PATH:-} \
TORCH_CUDA_ARCH_LIST='8.6;8.9;12.0+PTX' MAX_JOBS=16 \
/home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
```

After every rebuild, print the imported extension path and verify it points to
this worktree/current build rather than another ExLlama checkout.

### Gate B: routed projection correctness on SM86

Run the existing real-quant comparison on physical GPU 1:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_f2_mgemv_routed.py
```

Gate, up, and down must pass the existing tolerances. That probe uses the older
mini-quant fixture, so treat it as a generic kernel smoke, not sufficient MUL1
coverage. Its gate/up relmean tolerance is `0.003` on SM86 (the clean CUDA 13.2
baseline is about `0.0025` from the cooperative reference) and remains `0.001`
on newer architectures. The down path must use distinct input and Hadamard
scratch tensors; the old alias produced an all-zero reference and is fixed.
Also compare candidate versus baseline on identical selected expert IDs and
inputs loaded from production MUL1 layer 30. A faster kernel with changed routed
output is a rejection; the generic SM86 tolerance does not replace that exact
candidate parity gate.

### Gate C: one component benchmark

Run only the candidate and compare its summed gate+up+down median with the
same-session baseline. A candidate must improve the SM86 summed time by at
least **5%** before paying for a full 64k model run. No multi-configuration
sweep: use the single counter-backed candidate.

### Gate D: one production 64k sparse run

Run in tmux with a new log:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
tmux new-session -d -s glm-sm86-gemv-64k \
  "cd $PWD && \
   GLM_DECODE_SEGMENT_STATE_COALESCED=1 GLM_SEG_ASYNC_STAGE=1 \
   bash GLM/run_3bpw_64k_baseline.sh \
   2>&1 | tee /home/remichu/logs/glm-sm86-gemv-64k.log"
```

Promotion requirements:

- report **both** prefill tok/s/TTFT and decode tok/s;
- coherent, non-degenerate `gen:` line, with no repeated-token/newline/NUL
  symptom;
- prefill no worse than 2% below 1696.8 tok/s unless the cause is documented
  as run noise and immediately confirmed;
- decode at least **29.80 tok/s** (1% over 29.50) for promotion; the primary
  target is >=30.0 tok/s;
- no new SM89/SM120 correctness failure. If shared code changed, run the
  component correctness probe on a Pro as a control before promotion.

Do not use `pro27_24` to make a kernel candidate appear faster.

## 9. Experiment discipline

- Every `ncu`, microbenchmark, correctness probe, build validation, and
  full-model run must be appended to `GLM/experiment_result.md` with the exact
  command, code state, physical/logical GPU, model, settings, and conclusion.
- Long runs/profilers must run in tmux with a persistent log. Use bounded
  `tail`/`capture-pane` checks.
- One code change gets one fast component benchmark. Only a component winner
  receives the one 64k production run.
- Keep unrelated dirty worktree files untouched and stage explicit paths.
- Commit completed code/test/docs changes after validation.

## 10. Recommended opening sequence for the next session

**2026-07-13 update:** steps 1-5 below are complete and recorded in section 0;
do not repeat the baseline/NCU captures unless a materially different kernel is
being profiled. The conditional-wrap and existing serial residual-int8 paths are
closed NO-GOs. A continuation starts by specifying a new counter-backed design,
then resumes at build/correctness/component Gates A-C.

1. Read this file, `GLM/README.md`, and the latest 64k entry in
   `GLM/experiment_result.md`.
2. Confirm physical GPU 1 is the RTX 3090 and idle.
3. Run the one default-only real-weight timing baseline in tmux.
4. Run the gate-projection `ncu` capture under sudo.
5. Write down actual DRAM/cache/occupancy/stall metrics before proposing code.
6. Choose exactly one SM86-specific candidate from the measured bottleneck.
7. Build, run routed correctness, then the one component benchmark.
8. Run the production 64k gate only if the component improves by >=5%.

The first useful output of the next session is an evidence-backed statement of
whether SM86 is truly DRAM-latency/bandwidth limited or instead spending its
time in dequantization, Hadamard, occupancy, or reduction overhead.
