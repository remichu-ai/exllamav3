# Handover - GLM MTP after TV graph correctness fix

**Date:** 2026-07-09 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-mtp-allocator-fix`  
**Latest MTP commit:** `341b765 Fix GLM MTP TV graph replay state`

## TL;DR

MTP TV graph correctness is fixed enough to continue experiments, but it is **not
worth promoting**. The latest full 16k D2 run is coherent and no longer OOBs, but
decode only improves **+1.1%** while TTFT is still about **2.2x worse**:

| path | prefill tok/s | TTFT | decode tok/s | acceptance | result |
|---|---:|---:|---:|---:|---|
| sparse baseline | 1354.2 | 12.098s | 27.77 | - | coherent |
| MTP D2 TV graph | 625.2 | 26.205s | 28.09 | 26/18, acc 0.591 | coherent |

The next session should start with **MTP TTFT/prefill regression**, not more TV
graph polishing. The current draft-head prompt prefill is serialized after target
prefill, so MTP halves prefill throughput before decode even starts.

## Current status

### Fixed in `341b765`

1. **TV graph stale `cs` fixed.**
   - In `exllamav3/modules/mla.py`, graph-active causal masks now read the
     fixed-address `_prefill_graph_cs` device scalar instead of baking the Python
     `cs` integer into the captured graph.
   - This resolved normal reusable TV graph replay divergence that previously
     required diagnostic `GLM_MTP_TV_GRAPH_KEY_CS=1`.

2. **16k e2e OOB fixed by disabling segment graph on MTP draft-head forwards.**
   - `CUDA_LAUNCH_BLOCKING=1` localized the OOB to:
     `draft_model.forward -> _forward_ls_graphed -> graph.replay()`.
   - That is the draft model's normal decode segment graph, not target TV graph.
   - Added `params["disable_decode_segment_graph"]` and set it only on GLM MTP
     draft-head forward/prefill calls.
   - Target model decode segment graphs and TV graphs remain enabled.

### Verified logs

- 2k semantic check: `/home/remichu/logs/glm-mtp-tvgraph-csfix-2k.log`
  - `GLM_MTP_TV_GRAPH=1`, `GLM_MTP_TV_GRAPH_KEY_CS=0`
  - window argmax rows match eager for the key first windows:
    `[4363,304,614]`, `[43123,364,1154]`, `[276,1154,323]`
  - accepted/rejected `6/4`, acc `0.600`
  - coherent text: `" likely in Chang 'an , and failed it , probably because"`

- Failed 16k e2e after stale-`cs` fix only:
  `/home/remichu/logs/glm-mtp-tvgraph-csfix-e2e-16k.log`
  - still hit async vectorized gather OOB.

- Launch-blocking localization:
  `/home/remichu/logs/glm-mtp-tvgraph-csfix-blocking-16k.log`
  - actual failure was draft-head decode segment graph replay.

- Short 16k pass after draft-head guard:
  `/home/remichu/logs/glm-mtp-tvgraph-draftguard-short-16k.log`
  - `rc=0`, no OOB.

- Full 16k gate after draft-head guard:
  `/home/remichu/logs/glm-mtp-tvgraph-draftguard-e2e-16k.log`
  - baseline `1354.2` prefill tok/s, `27.77` decode tok/s, coherent.
  - MTP D2 TV graph `625.2` prefill tok/s, `28.09` decode tok/s, acc `0.591`,
    coherent.

### Documentation already updated

- `GLM/MTP_PROPOSAL_VERIFY_LIKE_DECODE_2026-07-08.md` has addendum `0.6`.
- `GLM/experiment_result.md` has the 2026-07-09 MTP TV graph stale-`cs` / draft
  guard entry.

## Important interpretation

Do **not** promote `GLM_MTP_TV_GRAPH=1` yet.

The graph path is now correctness-clean for the tested 16k D2 config, but the
performance result is marginal because disabling the draft-head decode segment
graph removes part of the expected graph win. The remaining big production
blocker is TTFT:

```text
baseline prefill: 1354.2 tok/s, TTFT 12.098s
MTP prefill:       625.2 tok/s, TTFT 26.205s
```

This is consistent with the older Phase 0 result: the MTP draft-head prompt pass
is serialized after target prefill. A +1% decode gain is not useful if TTFT
doubles.

## Recommended next session plan

### Step 1 - Map the MTP prefill flow

Goal: identify exactly where the draft-head prompt prefill is run and why it is
serialized.

Read these first:

- `exllamav3/generator/job.py` around MTP prefill/carry hidden setup.
- `exllamav3/generator/generator.py`
  - `iterate_draftmodel_mtp_gen`
  - `iterate_mtp_draft_only_verify_gen`
  - generic verifier accept/update block around `target_hidden`
- `exllamav3/model/model.py` `prefill()` and segmented prefill paths.
- `GLM/bench_step3_decode_vs_ctx.py` `measure()` for TTFT measurement boundaries.

Success criterion: write down which forward/prefill calls happen before first
token and which can be overlapped/deferred.

### Step 2 - Add timing probes before changing behavior

Add narrow MTP-prefill timing behind an env flag, for example
`GLM_MTP_PREFILL_PROFILE=1`, reporting:

- target prefill wall/TTFT component
- draft-head prompt prefill wall
- hidden capture/copy time
- first MTP draft step time

Use the same 16k command below. Do not report decode-only numbers.

Success criterion: explain the `625 tok/s` MTP prefill result from measured
components, not inference.

### Step 3 - Fix or reduce the TTFT regression

Likely approaches, in order:

1. **Overlap draft-head chunk prefill with target chunk pipeline.**
   - As target prefill chunks produce hidden states, feed the MTP draft head for
     the previous completed chunk while the target model works on the next chunk.
   - This is the best serving path if the architecture makes it practical.

2. **Late materialize only needed draft state.**
   - If full prompt draft prefill is only needed to seed the first draft state,
     test whether a smaller suffix can be materialized without hurting acceptance.
   - Must validate coherent generation and acceptance.

3. **Keep draft-head decode segment graph disabled for now.**
   - Re-enabling it is a smaller lever and currently unsafe.
   - Treat safe draft-head graphing as a separate later task.

Success gate for TTFT work:

| metric | target |
|---|---:|
| MTP prefill | at least 1200 tok/s at 16k |
| MTP TTFT | near baseline, ideally <= 14s at 16k |
| MTP decode | still >= baseline same-run |
| generation | coherent, non-degenerate |

### Step 4 - Then measure acceptance by position

After TTFT is not terrible, add per-position acceptance:

- `a1`: first draft token accepted / windows
- `a2`: second draft token accepted / windows where first accepted, or direct
  second-position accept stats
- emitted tokens per verify window

This matters because at a roughly 60ms verifier, acceptance is worth more than a
few ms of graph polish.

## Exact command template

Use this 16k D2 natural-text gate unless deliberately doing a smaller smoke:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_IDX_RECONSTRUCT=wq_b \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
GLM_MTP_GENERIC_VERIFY=1 GLM_MTP_TV_EXTEND=1 GLM_MTP_TV_GRAPH=1 \
GLM_MTP_TV_GRAPH_KEY_CS=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only --mtp --num_draft_tokens 2 --natural_text
```

Run long jobs in tmux and tee logs, for example:

```bash
tmux new-session -d -s glm-mtp-ttft-profile-16k 'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && ... 2>&1 | tee /home/remichu/logs/glm-mtp-ttft-profile-16k.log'
```

## Stop conditions

Stop and reassess if:

- MTP TTFT cannot be reduced below about 14-16s at 16k.
- Per-position acceptance shows depth 2 is mostly wasted (`a2` near zero).
- Any MTP path produces repeated tokens, repeated newlines, NULs, or OOB/device
  asserts.
- A result reports decode speed without prefill/TTFT and generation quality.

## Worktree note

At the time of this handover, unrelated dirty work existed in the repository
from topology/allocation experiments, including:

- `exllamav3/conversion/allocation.py`
- an unstaged 3.0bpw topology entry in `GLM/experiment_result.md`
- many untracked GLM logs and topology docs

Do not revert or clean those unless the user explicitly asks. Keep MTP changes
separate.
