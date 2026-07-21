# GLM-5.2 DFlash artifact audit

**Date:** 2026-07-11  
**Checkpoint:** `UCloud-org/GLM-5.2-FP8-DFlash`  
**Local path:** `/home/remichu/gallama/models/GLM-5.2-FP8-DFlash`

## Artifact identity

- `model.safetensors` SHA-256:
  `4801e62be0c6a4a0f82093c7b1158b8d7dd78d28c0892b48361a6965b6cef2a2`
- `tokenizer.json` SHA-256:
  `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`
- The tokenizer hash exactly matches the production target at
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`.
- The flat download does not contain a Hugging Face commit-revision marker, so
  the full safetensors hash above is the exact local artifact pin.

## Tensor inventory

The safetensors file contains 60 tensors and 3,727,762,048 parameters
(6.943 GiB at BF16). Two standalone target tensors are present only for
standalone Hugging Face inference:

- `embed_tokens.weight`: `[154880, 6144]`
- `lm_head.weight`: `[154880, 6144]`

Together they contain 1,903,165,440 parameters. Excluding them leaves
1,824,596,608 independently loaded drafter parameters (3.399 GiB at BF16;
0.850 GiB raw payload at 4 bpw before EXL3 metadata/scales).

The ExLlamaV3 `DFlashModel` module tree contains only `fc`, `hidden_norm`, five
transformer layers, and final `norm`. Compilation walks that module tree and
therefore omits the duplicate embedding and lm-head automatically. No converter
change is required to satisfy the attached-target reuse rule.

## Architecture compatibility

- Config loads locally as `DFlashConfig` / `DFlashDraftModel` without remote
  code.
- Hidden size: 6144; layers: 5; block size: 16; default draft length: 15.
- Checkpoint target layer IDs `[1, 20, 38, 56, 75]` name the target blocks whose
  post-block states condition the drafter. Hugging Face reads tuple entries
  `[2, 21, 39, 57, 76]` only because its hidden-state tuple includes the
  embedding at index zero; vLLM uses those same incremented indices to capture
  the inputs to the following blocks. ExLlamaV3's `export_state_layers`
  captures block outputs directly, so its correct export IDs are the raw
  checkpoint IDs `[1, 20, 38, 56, 75]`. The original audit incorrectly applied
  the Hugging Face tuple offset to ExLlamaV3 block IDs; fixed 2026-07-11.
- Runtime caps report `attach_target=True`, `dflash_draft=True`, and
  `uncalibrated_quantize=True`.

## First conversion decision

Quantize one candidate only: EXL3 4.0 bpw, MUL1 codebook, no HQ override, and
serial conversion. MUL1 is chosen for the later int8-activation GEMV path;
serial mode avoids the known parallel MUL1 metadata corruption. Draft KV cache
format is unaffected and remains FP16 for the first end-to-end gate.
