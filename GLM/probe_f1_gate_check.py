#!/usr/bin/env python
"""F1 verification: does the segment graph actually fire on the full (segmented) model?

The graph gate at model_ls.py:338 checks id(fwd_modules) == id(self.fwd_modules).
In segmented mode, forward_segmented passes seg.fwd_modules, which is built by a
list comprehension (model_segmented.py:250) -- a NEW list object. If the identity
check fails, the segment graph NEVER fires on the multi-GPU model, and only the
MLA bucketing overhead (DG=1) runs -- which would explain why full-model F1 is
~0.7% SLOWER than pure eager despite F1 winning 8% on the (non-segmented) mini.

This probe loads the full model with the placement YAML, runs ONE decode token,
and reports for each forward_ls call:
  - whether the graph branch was taken or the eager loop
  - id(fwd_modules) vs id(self.fwd_modules)
  - whether seg.fwd_modules IS self.fwd_modules or a copy

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \\
  GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 \\
  GLM_MLA_DECODE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f1_gate_check.py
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
    L = int(os.environ.get("F1_GATE_L", "8192"))
    print("=" * 74)
    print("F1 GATE CHECK -- does the segment graph fire on the full model?")
    print(f"loaded_segmented = (determined at runtime); L={L}")
    print(f"GLM_DECODE_SEGMENT_GRAPH={os.environ.get('GLM_DECODE_SEGMENT_GRAPH','0')}")
    print("=" * 74)

    config = Config.from_directory(MODEL)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=((L + 64 + PAGE - 1)//PAGE)*PAGE,
                  layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               segment_topology_yaml=os.environ.get(
                   "F1_PLACEMENT_YAML", "GLM/glm5_2_placement_5gpu.yaml"),
               reserve_per_device=[16, 16, 5, 2, 2])
    print(f"[load] active devices: {model.active_devices}")
    print(f"[load] loaded_segmented = {model.loaded_segmented}")
    print(f"[load] loaded_hybrid   = {model.loaded_hybrid}")
    print(f"[load] loaded_tp       = {model.loaded_tp}")

    # Inspect fwd_modules identity for the segmented case.
    if model.loaded_segmented:
        print(f"\n[segments] {len(model.segments)} segments:")
        for i, seg in enumerate(model.segments):
            same = id(seg.fwd_modules) == id(model.fwd_modules)
            print(f"  seg {i} ({seg.name}, kind={seg.kind}): "
                  f"fwd_modules id={id(seg.fwd_modules)} "
                  f"== self.fwd_modules ({id(model.fwd_modules)})? {same}  "
                  f"len={len(seg.fwd_modules)}")
        print("\n>>> If all segments show 'False', the graph gate at model_ls.py:338")
        print(">>> (id(fwd_modules) == id(self.fwd_modules)) NEVER fires on the full model.")
    else:
        print("\n[!] model NOT loaded_segmented -- graph gate identity may pass.")

    # Instrument forward_ls to record whether the graph branch was taken.
    calls = []
    orig = type(model).forward_ls
    def patched(self, x, params, fwd_modules=None):
        if fwd_modules is None:
            fwd_modules = self.fwd_modules
        sg = os.environ.get("GLM_DECODE_SEGMENT_GRAPH", "0") != "0"
        seqlen1 = x.shape[1] == 1
        id_match = id(fwd_modules) == id(self.fwd_modules)
        graph_would_fire = sg and seqlen1 and id_match
        calls.append({"seqlen": x.shape[1], "sg": sg, "id_match": id_match,
                      "graph_would_fire": graph_would_fire,
                      "fwd_id": id(fwd_modules), "self_id": id(self.fwd_modules),
                      "n_mods": len(fwd_modules)})
        return orig(self, x, params, fwd_modules)
    type(model).forward_ls = patched

    # Instrument _forward_ls_graphed to confirm it actually runs.
    graph_runs = [0]
    orig_graphed = type(model)._forward_ls_graphed
    def patched_graphed(self, x, params, fwd_modules):
        graph_runs[0] += 1
        return orig_graphed(self, x, params, fwd_modules)
    type(model)._forward_ls_graphed = patched_graphed

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, L)
    print(f"\nprompt {input_ids.shape[1]} tokens; running prefill + 4 decode...")

    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
    job = Job(input_ids=input_ids, max_new_tokens=4, sampler=GreedySampler())
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        gen.iterate()

    type(model).forward_ls = orig
    type(model)._forward_ls_graphed = orig_graphed

    print(f"\nforward_ls called {len(calls)} times; _forward_ls_graphed actually ran {graph_runs[0]} times.")
    decode_calls = [c for c in calls if c["seqlen"] == 1]
    print(f"decode (seqlen==1) calls: {len(decode_calls)}")
    fired = sum(c["graph_would_fire"] for c in decode_calls)
    print(f"  graph branch WOULD fire on: {fired}/{len(decode_calls)} decode calls")
    if decode_calls:
        c = decode_calls[0]
        print(f"\n  sample decode call: sg={c['sg']} id_match={c['id_match']} "
              f"graph_would_fire={c['graph_would_fire']}")
        print(f"  >>> fwd_modules id {c['fwd_id']} vs self.fwd_modules id {c['self_id']}")

    if model.loaded_segmented and fired == 0 and len(decode_calls) > 0:
        print("\n" + "=" * 74)
        print("CONFIRMED BUG: segment graph NEVER fires on the full model because")
        print("seg.fwd_modules is a different list object than model.fwd_modules.")
        print("The id() guard at model_ls.py:338 disables it in segmented mode.")
        print("On the full model, only the MLA bucketing (DG=1) runs -- which adds")
        print("padding overhead with NO graph benefit -- exactly matching the observed")
        print("27.17 (F1) vs 27.37 (eager) tok/s: F1 is bucketing-only-no-graph.")
        print("=" * 74)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
