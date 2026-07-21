# Device 5 straggler — riser vs card vs kernel-specific (diagnosis plan)

Date: 2026-06-22
Related: `experiment_result.md` (2026-06-22 entries), `HANDOVER_TP_GET_IT_WORKING.md`, `util/diag_gpu_health.py`

## The suspect

One RTX 3090: **PCI bus `0000:F1:00.0`, nvidia-smi index 5, UUID `GPU-f0ff1060-9b90-b918-f27d-9f79888edb56`**. In TP runs with
`CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, it is visible CUDA ordinal 5 / EXL device 5. Treat nvidia-smi index, CUDA visible ordinal, and TP worker rank as separate labels; re-confirm all after moving hardware.
Confirm the mapping on the target machine (stable across sessions):

```bash
nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv
# expect: 5, 00000000:F1:00.0, NVIDIA GeForce RTX 3090
```


## Current hardware inventory before physical swaps

Snapshot taken 2026-06-22 before any GPU/riser/slot swap. Use the **GPU UUID + PCI bus ID + subsystem ID** to identify cards after moving hardware; Linux `nvidia-smi` indices can change after a swap or BIOS/driver change.

Command used:

```bash
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,pci.device_id,pci.sub_device_id,driver_version,vbios_version,display_active,pstate,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit,power.max_limit,clocks.current.sm,clocks.max.sm,temperature.gpu --format=csv,noheader
```

| nvidia-smi index | UUID | GPU | PCI bus | Device ID | Subsystem ID | VBIOS | Display | Idle P-state | PCIe current | PCIe max | Power limit / default / max | SM clock current / max | Temp |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---:|
| 0 | `GPU-d61e1fd6-37ca-e586-0c72-fc6e337d4af4` | RTX 5090 | `00000000:01:00.0` | `0x2B8510DE` | `0x53061462` | `98.02.2E.40.AF` | Enabled | P0 | Gen5 x16 | Gen5 x16 | 435W / 575W / 575W | 2550 / 3090 MHz | 49C |
| 1 | `GPU-ad2e7d8f-3631-168e-87af-decdd68542b3` | RTX 3090 | `00000000:11:00.0` | `0x220410DE` | `0x39823842` | `94.02.42.C0.05` | Disabled | P8 | Gen1 x4 idle | Gen4 x16 | 220W / 420W / 450W | 210 / 2100 MHz | 49C |
| 2 | `GPU-e2a470d1-34b7-0a9d-a6dd-4361e7363123` | RTX 4090 | `00000000:C1:00.0` | `0x268410DE` | `0x367519DA` | `95.02.18.80.B2` | Disabled | P8 | Gen1 x16 idle | Gen4 x16 | 270W / 450W / 495W | 210 / 3120 MHz | 34C |
| 3 | `GPU-870e18e2-00be-77ae-6331-745c300ed11e` | RTX 3090 | `00000000:D1:00.0` | `0x220410DE` | `0x87AF1043` | `94.02.42.00.A9` | Disabled | P8 | Gen1 x8 idle | Gen4 x16 | 220W / 390W / 480W | 210 / 2130 MHz | 52C |
| 4 | `GPU-24d0f2c8-1f83-0e4c-71c3-325d845891a5` | RTX PRO 6000 Blackwell Workstation Edition | `00000000:E1:00.0` | `0x2BB110DE` | `0x204B10DE` | `98.02.81.00.07` | Disabled | P8 | Gen1 x16 idle | Gen5 x16 | 480W / 600W / 600W | 180 / 3090 MHz | 34C |
| 5 | `GPU-f0ff1060-9b90-b918-f27d-9f79888edb56` | RTX 3090 **SUSPECT** | `00000000:F1:00.0` | `0x220410DE` | `0x39823842` | `94.02.42.C0.05` | Disabled | P8 | Gen1 x16 idle | Gen4 x16 | 220W / 420W / 450W | 210 / 2100 MHz | 32C |

Serial query availability:

```text
index 0 serial=0
index 1 serial=N/A
index 2 serial=N/A
index 3 serial=N/A
index 4 serial=1794525032099
index 5 serial=N/A
```

PCI/sysfs location snapshot:

| nvidia-smi index | PCI bus | sysfs path | Root segment | Kernel driver | Notes |
|---:|---|---|---|---|---|
| 0 | `0000:01:00.0` | `/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0` | `pci0000:00` | `nvidia` | Display-active RTX 5090 |
| 1 | `0000:11:00.0` | `/sys/devices/pci0000:10/0000:10:01.1/0000:11:00.0` | `pci0000:10` | `nvidia` | RTX 3090, subsystem `0x39823842` |
| 2 | `0000:C1:00.0` | `/sys/devices/pci0000:c0/0000:c0:01.1/0000:c1:00.0` | `pci0000:c0` | `nvidia` | RTX 4090 |
| 3 | `0000:D1:00.0` | `/sys/devices/pci0000:d0/0000:d0:01.1/0000:d1:00.0` | `pci0000:d0` | `nvidia` | RTX 3090, subsystem `0x87AF1043` |
| 4 | `0000:E1:00.0` | `/sys/devices/pci0000:e0/0000:e0:01.1/0000:e1:00.0` | `pci0000:e0` | `nvidia` | RTX PRO 6000 |
| 5 | `0000:F1:00.0` | `/sys/devices/pci0000:f0/0000:f0:01.1/0000:f1:00.0` | `pci0000:f0` | `nvidia` | **suspect RTX 3090**, subsystem matches index 1 |

`lspci -D -vv` did not expose ACPI/chassis physical slot labels as non-root (`Capabilities: <access denied>`), and `/sys/bus/pci/slots` only listed unrelated slot addresses (`0000:43:00`, `0000:76:00`). Therefore the reliable swap-tracking identifiers from the OS are the PCI bus path above and GPU UUID/subsystem/VBIOS. If physical chassis slot names matter, label the riser/slot manually before moving cards.

Topology snapshot from `nvidia-smi topo -m`: every GPU pair is `NODE` (no `PIX`/`PXB`/`PHB` local pair and no NVLink shown), CPU affinity `0-47`, NUMA affinity `0` for all GPUs. Earlier P2P check found `torch.cuda.can_device_access_peer == 0` for every pair.

Important idle-link note: most cards are in P8 at idle, so `current` PCIe speed may show Gen1. Use `max` fields and re-check `current` while under load if diagnosing riser signal integrity.

## Symptom (only under real 6-way TP)

Under `debug_tp_expert_parallel_forward.py --profile-bsm-phases` (the real EXL3
`exl3_mgemm` routed-expert decode path), device 5 spends **~1000 µs/call** on the
MoE routed-expert GEMM, while the other two identical 3090s spend **~83–148 µs/call**.
Every other rank then blocks in the all_reduce waiting for device 5, capping TP6
decode at **~12 tok/s**.

Dropping device 5 (TP5 on `4,0,2,1,3`) removes the straggler entirely: all five
remaining ranks balance at ~22–24 ms/tok, decode **37.9 tok/s**. So the bottleneck
is **100% device-5-specific** under the real workload.

Notable sub-facts from the profile:
- Device 5 had **fewer** local expert hits (0.379/call) than device 3 (0.493), yet
  was **10× slower** → the cost is per-call kernel cost, not hit count.
- Device 5's **shared-expert** GEMM is normal (~50 µs). Only the **routed-expert**
  `exl3_mgemm` path is slow.

## What is NOT the cause (already ruled out)

`util/diag_gpu_health.py` runs a generic fp16 `torch.matmul` + pinned host<->device
copy, isolated and concurrently. Observed 2026-06-22:

```
SEQUENTIAL (isolated)            CONCURRENT (all 6 at once)
cuda  gemm  pcie                 cuda  gemm  pcie
 3     58   ~27                    3     58    6.7   <- 3090 PCI 11
 4     58   ~27                    4     53   13.4   <- 3090 PCI D1
 5     57   ~27                    5     57   26.9   <- 3090 PCI F1  (SUSPECT, healthy here)
```

Device 5 is **healthy on generic compute and PCIe in both isolated and 6-way
concurrent** (it even has the best PCIe of the three 3090s under concurrency).
So the straggler is **not** a generic compute fault and **not** generic PCIe/riser
contention — it is specific to the EXL3 `exl3_mgemm` routed-expert kernel on this
card. A marginal card can still fail only under a specific kernel pattern, so a
card fault is not yet ruled out.

## The question to answer later

Is device 5 slow under the EXL3 mgemm because of:
(a) the **riser / PCIe slot** (F1) — fix by changing slot/riser, or
(b) the **GPU card itself** — replace/retire the card, or
(c) a **device-5-specific interaction with the EXL3 mgemm kernel** (card healthy,
    kernel/workload triggers it) — fix in software (no-expert placement; see handover).

## Tests (cheapest first)

### Test 1 — Re-confirm the real TP straggler (software, ~3 min, authoritative reproducer)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-backend nccl --decode-tokens 8 --profile-bsm-phases
```

Expect `rank=4 device=5` `gemm avg_us ~1000` while other ranks ~100–150. If it
does, the issue still reproduces. This is the only test that uses the real kernel.

### Test 2 — Generic concurrency triage (software, ~10 s, already a known negative)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/diag_gpu_health.py \
  --devices 0,1,2,3,4,5 --mode both --duration 2
```

Known to NOT reproduce on device 5 (see above). Re-run only if you want to confirm
the machine state is unchanged. If device 5 now drops in concurrent mode vs
isolated, the machine state changed (re-check riser/thermals).

### Test 3 — PCIe link + throttling while Test 1 runs (software, run in parallel)

```bash
# power / util / clocks every 1s on device 5 for 60s
nvidia-smi dmon -s puc -c 60 -i 5
# one-shot link + throttle reasons
nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active,power.draw,power.limit,clocks.current.sm,clocks.max.sm,temperature.gpu --format=csv
```

Watch device 5 for: link width/gen drop under load (signal integrity / riser),
`clocks_event_reasons.active` bits (0x1 idle, 0x4 SW power cap, 0x8 HW slowdown),
clock drop below max, abnormal power/temperature. Earlier snapshot showed 0x4
(SW power cap) on device 5 while siblings showed 0x1; all three 3090s are
power-limited to 220 W (default 390–420 W) equally.

### Test 4 — Card swap (definitive for card vs slot/riser, requires hardware)

Physically move the **F1 card** to another slot, **or** swap it with a known-healthy
3090 (e.g. the one at PCI `D1`). Keep the same `CUDA_VISIBLE_DEVICES` ordinal.

Then rerun **Test 1** and look at `rank=4 device=5 gemm avg_us`:

```
straggler FOLLOWS the card          -> the card is bad (replace it)
straggler FOLLOWS the F1 slot/riser -> the riser/slot is bad (replace riser / use another slot)
straggler disappears entirely       -> was a transient / reseat issue (watch for recurrence)
```

### Test 5 — Optional: EXL3 mgemm in isolation on device 5 (software)

If feasible, run the full model on a single GPU (`CUDA_VISIBLE_DEVICES=5`) and time
the MoE layers, or use the YAML manual-placement loader (see handover) to force all
experts onto device 5 alone. If the mgemm is slow even single-GPU on device 5, the
card is failing under that kernel pattern regardless of concurrency -> card fault.

## Interpretation summary

| Test 2 (generic concurrent) | Test 4 (card swap) | Conclusion |
|---|---|---|
| device 5 healthy (as today) | straggler follows card | card fault under EXL3 mgemm only |
| device 5 healthy | straggler follows F1 slot | riser / slot fault under that workload |
| device 5 healthy | straggler gone | transient / reseat; monitor |
| device 5 drops | — | generic PCIe/compute fault (re-seat riser first) |

## Note on serving impact

The **no-expert-on-device-5 placement** (see `HANDOVER_TP_GET_IT_WORKING.md`) is a
software fix that works **regardless of root cause**: device 5 holds 0 routed
experts, does no slow mgemm, and still joins the all_reduce. So serving does not
need to wait for the hardware verdict. This hardware diagnosis is for deciding
whether to physically replace the card/riser.
