#!/bin/bash
# Phase-0 B4 concurrent decode attribution probe (production 3.1bpw model).
set -e
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-afdb5899-f06d-d000-def4-df682d08a893,GPU-24d0f2c8-1f83-0e4c-71c3-325d845891a5,GPU-d61e1fd6-37ca-e586-0c72-fc6e337d4af4,GPU-e2a470d1-34b7-0a9d-a6dd-4361e7363123,GPU-ad2e7d8f-3631-168e-87af-decdd68542b3,GPU-4dbed925-8c1c-4bab-6aee-139c3fd0103d,GPU-f0ff1060-9b90-b918-f27d-9f79888edb56,GPU-870e18e2-00be-77ae-6331-745c300ed11e
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
export PYTHONUNBUFFERED=1
exec /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/profile_concurrent_b4_decode.py "$@"
