#!/usr/bin/env python
"""Minimal decode loop for ncu to attach to. Runs prefill + a handful of decode
tokens on the GLM-5.2 mini model, single GPU, then exits. No profiling logic here
— ncu does the measurement externally via kernel replay.

Run under ncu:
  ncu --set=full --target-processes all --kernel-name regex:"exl3_gemm_kernel|exl3_mgemm_kernel|flash_fwd" \
      --launch-skip 50 --launch-count 40 -o report ...
"""
from __future__ import annotations
import os
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_B12X_LATENT"] = "0"
os.environ["GLM_MLA_B12X_EXTEND"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

MINI = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256
PAD = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def main():
    L = 4096
    n_decode = 16  # enough launches for ncu --launch-count
    config = Config.from_directory(MINI)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=((L + n_decode + PAGE - 1) // PAGE) * PAGE, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True)
    for m in model:
        if isinstance(m, MLA):
            m._b12x_latent_wanted = False
            m._b12x_extend_wanted = False
    tokenizer = Tokenizer.from_config(config)
    reps = max(4, (L // 40) + 8)
    body = (PAD * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same style.\n\n" + body, None)
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= L:
        ids = ids[:, :L]
    else:
        p = tokenizer.encode(PAD, encode_special_tokens=True)[0]
        need = L - ids.shape[1]
        ids = torch.cat([ids, p.repeat(1 + need // p.numel())[:need].unsqueeze(0)], dim=1)
    ids = ids.contiguous()
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=ids, max_new_tokens=n_decode, sampler=GreedySampler())
    gen.enqueue(job)
    print(f"[ncu_target] prefill {ids.shape[1]} + decode {n_decode}", flush=True)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()
    print("[ncu_target] done", flush=True)
    for mm in model.modules:
        try:
            mm.unload()
        except Exception:
            pass


if __name__ == "__main__":
    main()
