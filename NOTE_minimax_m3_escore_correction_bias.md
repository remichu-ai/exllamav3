# MiniMax-M3 `e_score_correction_bias` EXL3 quant/export finding

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Summary

We found that MiniMax-M3 EXL3 quant/export needs a special handling for MoE router `e_score_correction_bias`.

The important point is not higher precision. Hugging Face is loaded with `torch_dtype=torch.bfloat16`, so the effective HF runtime bias values are BF16-rounded. EXL3 routing kernels currently require the bias tensor to be FP16, so the saved EXL3 tensor should contain the HF BF16-rounded numeric values inside an FP16 tensor container.

The fix applied was:

```python
if architecture is MiniMax-M3 and tensor key ends with "block_sparse_moe.e_score_correction_bias":
    saved_tensor = source_tensor.bfloat16().half()
```

This changed the saved EXL3 values from direct FP16-rounded source values to BF16-rounded-then-FP16 values, matching HF runtime semantics.

## Why this matters

MiniMax-M3 MoE routing does roughly:

```python
router_logits = gate(hidden_state)
routing_scores = sigmoid(router_logits)
choice_scores = routing_scores + e_score_correction_bias
selected_experts = topk(choice_scores)
```

The bias values are relatively large, around `12` or `20`, while many expert choice scores are very close. Tiny FP16-vs-BF16 rounding differences in `e_score_correction_bias` can flip selected experts. Once expert selection differs, the MoE output diverges sharply even when router logits are otherwise close.

One diagnostic example before the fix:

- layer 2, position 7 router logits relative RMSE was only about `0.0029`
- HF selected experts: `[16, 34, 43, 78]`
- EXL3 selected experts before fix: `[32, 81, 103, 98]`
- MoE output relative RMSE was about `0.96`

So the issue was not primarily attention or expert matrix quantization. It was router expert selection caused by bias rounding semantics.

## Code location of the applied fix

Commit:

```text
96b0e30 fix: preserve minimax m3 escore bias rounding
```

File:

```text
exllamav3/conversion/convert_model.py
```

Added helper:

```python
_MINIMAX_M3_ARCHS = {
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
}
_MINIMAX_M3_ESCORE_SUFFIX = ".block_sparse_moe.e_score_correction_bias"


def apply_minimax_m3_escore_export_fix(q_tensors: dict, config) -> int:
    if config.architecture not in _MINIMAX_M3_ARCHS:
        return 0

    fixed = 0
    for key in list(q_tensors.keys()):
        if not key.endswith(_MINIMAX_M3_ESCORE_SUFFIX):
            continue

        source_tensor = config.stc.get_tensor(
            key,
            torch.device("cpu"),
            optional = True,
            allow_bf16 = True,
        )
        if source_tensor is None:
            continue

        q_tensors[key] = source_tensor.bfloat16().half().contiguous()
        fixed += 1

    return fixed
```

It is called after converted module tensors are collected and before the qtensor safetensor is saved.

## Validation result

A fresh 8.0bpw 4-layer MiniMax-M3 sandwich minimodel was requantized with the fix.

Output model:

```text
/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix
```

Quant log:

```text
runs/minimax_m3_quant_logs/20260620_210548/quantize.log
```

### Saved tensor check

Compared output EXL3 saved tensors against `source_tensor.bfloat16().half()`:

```text
language_model.model.layers.2.block_sparse_moe.e_score_correction_bias max_abs 0.0 mean_abs 0.0 num_diff 0
language_model.model.layers.3.block_sparse_moe.e_score_correction_bias max_abs 0.0 mean_abs 0.0 num_diff 0
```

This confirms the saved EXL3 FP16 tensors now exactly contain the HF BF16-runtime values.

### Before fix / diagnostic runtime patch

Before the saved-model fix, dense no-cache teacher-forced comparison on the 8bpw minimodel had:

```text
KL HF→EXL3: step0 0.1567, step1 0.1956, step2 0.3939
step1/step2 greedy top-1 mismatch
```

When we temporarily patched the loaded EXL3 model in memory by copying HF runtime `e_score_correction_bias`, the result improved to:

```text
KL HF→EXL3: step0 0.000489, step1 0.000403, step2 0.001001
step0/step1/step2 top-1 all match HF
```

That diagnostic strongly identified `e_score_correction_bias` rounding as the root cause.

### After saved-model export fix

After requantization with the export fix, without any runtime patch:

Intralayer comparison:

```text
step0 context 1024 KL HF→EXL3 0.00042910; router set-match layer2 0.99414062, layer3 0.92578125
step1 context 1025 KL HF→EXL3 0.00027598; router set-match layer2 0.99414635, layer3 0.92292684
step2 context 1026 KL HF→EXL3 0.00052250; router set-match layer2 0.99415207, layer3 0.92300195
```

Teacher-forced logits:

```text
step0 context 1024 expected 197692, HF top1 197692, EXL3 top1 197692, top1_match true, expected_exl3_rank 1, KL 0.00042910, top5 overlap 5/5
step1 context 1025 expected 81716,  HF top1 81716,  EXL3 top1 81716,  top1_match true, expected_exl3_rank 1, KL 0.00027598, top5 overlap 5/5
step2 context 1026 expected 70058,  HF top1 70058,  EXL3 top1 70058,  top1_match true, expected_exl3_rank 1, KL 0.00052250, top5 overlap 5/5
```

Conclusion: the saved-model export fix reproduced the earlier diagnostic `--patch-exl3-escore-from-hf` behavior and fixed the major dense no-cache layer-math / teacher-forced mismatch on the sandwich minimodel.

## Scope / caveats

This was validated on the MiniMax-M3 4-layer sandwich minimodel at 8.0bpw, dense no-cache teacher-forced mode around 1024 context.

It does not by itself prove:

- full 3.0bpw model correctness
- KV-cache generation correctness
- sparse attention mode correctness
- long-context greedy generation correctness

The fix is intentionally narrow and currently only applies to MiniMax-M3 architecture names and `*.block_sparse_moe.e_score_correction_bias` tensors.

## Related observation about other models

Other EXL3 MoE architecture files also reference `e_score_correction_bias`, for example:

- `exllamav3/architecture/minimax_m2.py`
- `exllamav3/architecture/glm4_moe.py`
- `exllamav3/architecture/ernie4_5_moe.py`

However, we did not test whether those models have the same BF16-runtime-vs-FP16-export issue. The current patch should not be generalized blindly without checking each model's HF runtime dtype and router sensitivity.

## Question for ExLlama maintainer

Does this look like the right layer to fix the issue?

Possible design options:

1. Keep a narrow MiniMax-M3 conversion/export special case as implemented.
2. Add architecture/module metadata for auxiliary non-quantized tensors that need to preserve HF runtime rounding semantics, e.g. `source.bfloat16().half()` when the reference model runs BF16 but the EXL3 kernel requires half.
3. Handle this in `BlockSparseMLP.get_tensors()`, though that may be too late if the loaded tensor was already direct-FP16-rounded instead of BF16-rounded.
4. Support BF16 bias directly in the routing kernel, though an earlier runtime experiment failed because the extension required `kHalf` for the bias.

My current view: option 1 is safest for now because this was specifically proven for MiniMax-M3 and avoids changing behavior for other MoE models.
