#!/bin/bash
# GPU-busy (kineto) probes for the medium26 LS-vs-TP2 S1/S4 verifier windows.
set -x
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
EXL_BSM_F_THRESHOLD=5 GLM_MTP_VERIFY_MOE_BATCH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_tp2_mla_region_breakdown.py --mode ls --ctx 32768 --widths 1,4 \
  --warm 8 --meas 24 --max_chunk 2048 --reserve 4,4 --profile-kind busy \
  --result-json /home/remichu/logs/glm-tp2-medium26/busy-ls-32k.json \
  2>&1 | tee /home/remichu/logs/glm-tp2-med26-busy-ls-32k.log

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$PWD:/mnt/nvme2n1/gallama2/minimaxm3/b12x \
EXL_BSM_PACKED_ROUTING_BCAST=1 EXL_TP_BCAST_NATIVE=1 \
EXL_TP_B12X_ONESHOT_MAX_INPUT_BYTES=65536 \
EXL_TP_B12X_F32_BF16_FUSED=1 EXL_TP_B12X_F32_BF16_FUSED_MIN_ROWS=2 \
EXL_BSM_F_THRESHOLD=5 GLM_MTP_VERIFY_MOE_BATCH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_tp2_mla_region_breakdown.py --mode tp --tp-backend b12x_oneshot \
  --ctx 32768 --widths 1,4 \
  --warm 8 --meas 24 --max_chunk 2048 --reserve 4,4 --profile-kind busy \
  --result-json /home/remichu/logs/glm-tp2-medium26/busy-tp-b12x-32k.json \
  2>&1 | tee /home/remichu/logs/glm-tp2-med26-busy-tp-b12x-32k.log

echo ALL_DONE
