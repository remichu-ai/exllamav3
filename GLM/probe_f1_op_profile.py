#!/usr/bin/env python
"""F1 full-model operator profile: WHY is cuda:0 39% slower under the graph?

The segment-timing probe showed cuda:0 (27 layers + embed prolog) goes 10.9->15.1
ms under graph capture while other devices get faster. cuda:0 is the busiest
segment. Two suspects:
  1. BC MLP disable: _forward_ls_graph_core sets disable_gated_mlp_bc=True +
     EXL_BSM_DISABLE_BC=1, forcing exl3_mgemm instead of the fast BC bsz1 kernel.
     With 27 layers on cuda:0, that's a lot of MLP work on the slow path.
  2. Bucket padding: DG=1 pads the latent read to bucket W. At 8k, W=16384 vs
     eager L~8192 -> 2x KV rows in attention.

This probe runs torch.profiler on the full model decode and prints the top
operators, for eager (DG=0 SG=0) vs graphed (DG=1 SG=1), so we can see which
kernels change.

Usage:
  F1_PROF_MODE=eager   ... one process
  F1_PROF_MODE=graphed ... another process
"""
import os, torch
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

MODEL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256


def build_input_ids(tokenizer, model, target_len):
    body = ("The quick brown fox jumps over the lazy dog near the old wooden "
            "bridge where the river bends sharply to the south. " * 200).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it.\n\n" + body, None)
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        return ids[:, :target_len].contiguous()
    pad = tokenizer.encode("The quick brown fox. ", encode_special_tokens=True)[0]
    need = target_len - ids.shape[1]
    ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
    return torch.cat([ids, ext], dim=1).contiguous()


def main():
    mode = os.environ.get("F1_PROF_MODE", "graphed")
    L = int(os.environ.get("F1_PROF_L", "8192"))
    N = int(os.environ.get("F1_PROF_N", "16"))
    print(f"=== F1 OPERATOR PROFILE: {mode} @ L={L}, decode={N} ===")
    if mode == "graphed":
        os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
        os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1"
    else:
        os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
        os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"

    config = Config.from_directory(MODEL)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=((L + N + 64 + PAGE - 1)//PAGE)*PAGE,
                  layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               segment_topology_yaml="GLM/glm5_2_placement_5gpu.yaml",
               reserve_per_device=[16, 16, 5, 2, 2])
    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False; m._b12x_extend_wanted = False
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, L)

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=input_ids, max_new_tokens=N, sampler=GreedySampler())
    gen.enqueue(job)
    # Warmup drain (first ~4 tokens absorb capture/JIT).
    n = 0
    while gen.num_remaining_jobs() and n < 4:
        for r in gen.iterate():
            if r.get("stage") == "streaming" and r.get("token_ids") is not None:
                n += r["token_ids"].shape[-1]

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                pass  # drain measured tokens under profiler
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25))

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
