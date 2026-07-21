# GLM EXL3 quant KLD / top-1 agreement evaluation HOWTO

Use this when a new GLM EXL3 quant finishes and you want to compare it against the BF16/source model with ExLlamaV3's existing `eval/model_diff.py` tool.

This computes:

- perplexity for quant and BF16 reference
- label-in-top-K for each model
- top-K agreement between quant and BF16
- KL divergence in both directions

## Requirements

Run from the ExLlamaV3 GLM worktree:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
```

Use the `exl_glm` environment and keep long evals inside `tmux`.

The BF16 source model currently used for GLM-5.2 is:

```text
/home/remichu/gallama/models/GLM-5.2-Full
```

## Recommended eval settings

Default quality check:

- dataset: WikiText2, as loaded internally by `eval/model_diff.py`
- rows: `100`
- sequence length: `2048` tokens per row, fixed inside `model_diff.py`
- batch size: `1`
- device: one RTX PRO 6000 Blackwell if available

So `-r 100 -bsz 1` evaluates about 100 × 2048 tokens, with next-token metrics computed on shifted targets.

## Command template

Replace `QUANT_DIR`, `RUN_NAME`, and `LOG_PATH`.

```bash
mkdir -p GLM/logs

tmux new-session -d -s RUN_NAME '
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent \
GLM_MLA_ABSORBED=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u eval/model_diff.py \
  -ma QUANT_DIR \
  -mb /home/remichu/gallama/models/GLM-5.2-Full \
  -r 100 -bsz 1 -d 0 \
  2>&1 | tee LOG_PATH
'
```

Example for the 3.0bpw MUL1 quant:

```bash
tmux new-session -d -s glm-kld-3bpw-mul1 '
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent \
GLM_MLA_ABSORBED=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u eval/model_diff.py \
  -ma /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  -mb /home/remichu/gallama/models/GLM-5.2-Full \
  -r 100 -bsz 1 -d 0 \
  2>&1 | tee GLM/logs/glm_modeldiff_full_3bpw_mul1_20260708.log
'
```

## Monitoring

Bounded checks only; do not stream the full log forever.

```bash
tmux capture-pane -pt RUN_NAME -S -120
```

The script streams one module/layer at a time and then prints the final metrics at the end.

## Important output fields

At the end of the log, record these values:

```text
-- A perplexity: ...
-- B perplexity: ...
-- A label in top-K:
   K = 1: ...
   ...
-- B label in top-K:
   K = 1: ...
   ...
-- Top-K agreement, A vs B:
   K = 1: ...
   ...
-- KL divergence (A, B): ...
-- KL divergence (B, A): ...
```

Interpretation:

- A is the quant model passed with `-ma`.
- B is the BF16/source reference passed with `-mb`.
- `Top-K agreement, A vs B`, `K = 1` is the top-1 agreement.
- `KL divergence (A, B)` is KLD(quant || BF16) if A is the quant.
- `KL divergence (B, A)` is KLD(BF16 || quant) if B is the BF16 reference.

## Write a portable result file into the quant folder

After the run, create `EVAL_RESULTS.md` inside the quant directory so the results travel with the shared model folder.

Template:

````markdown
# GLM-5.2 EXL3 quant evaluation results

Quant folder: `QUANT_DIR_BASENAME`

Evaluation date: YYYY-MM-DD HH:MM TZ

## Models compared

- **A / quant:** `QUANT_DIR`
- **B / BF16 reference:** `/home/remichu/gallama/models/GLM-5.2-Full`

## Evaluation command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u eval/model_diff.py \
  -ma QUANT_DIR \
  -mb /home/remichu/gallama/models/GLM-5.2-Full \
  -r 100 -bsz 1 -d 0
```

## Results

| Metric | Quant A | BF16 B |
|---|---:|---:|
| Perplexity | FILL | FILL |
| Label in top-1 | FILL | FILL |
| Label in top-5 | FILL | FILL |

## Quant vs BF16 agreement

| Agreement metric | Value |
|---|---:|
| Top-1 agreement | FILL |
| Top-5 agreement | FILL |

## KL divergence

| Direction | KLD |
|---|---:|
| KLD(A quant \|\| B BF16) | FILL |
| KLD(B BF16 \|\| A quant) | FILL |

## Notes

This is a distribution/top-k agreement evaluation only. It does not replace a separate greedy generation quality check for runtime promotion.
````

## Log the experiment in the repo

Also add an entry to:

```text
GLM/experiment_result.md
```

Include:

- date/time
- code state / git commit
- quant path and BF16 path
- exact command
- GPU and env settings
- rows, sequence length, batch size
- KLD and top-1 agreement
- conclusion

## Sanity checks

For a good 3bpw full GLM quant, expect:

- quant perplexity worse than BF16, but not catastrophically worse
- top-1 agreement against BF16 reasonably high
- KLD finite and not huge
- no NaN/Inf errors in the layer stream

This eval is not enough to promote the quant by itself. Run a separate greedy generation quality check before using the quant as a runtime default.
