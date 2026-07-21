#!/usr/bin/env python
"""F1 full-model: per-device-segment timing breakdown (graphed vs eager).

The segment graph fires on the full model but doesn't beat eager (27.17 vs 27.37
tok/s @16k). Hypothesis: graph replay serializes the multi-GPU pipeline. In eager
mode, async kernel dispatch lets GPU1 start while GPU0 is still finishing (natural
cross-device overlap). Under graphs, each device does copy_in -> replay -> the
output is consumed by the next device's copy_in, serializing the pipeline.

This probe instruments _forward_ls_graph_core (graphed) and the eager forward_ls
loop with CUDA events to measure, per decode token:
  - GPU time of each per-device sub-graph / eager device run
  - wall time of the full forward_ls call
  - the gap between consecutive device segments (serialization indicator)

Runs prefill + N decode tokens in graphed mode, then eager mode, on the full model.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_MLA_ABSORBED=0 \\
  GLM_MLA_DECODE_EINSUM_FP16=1 GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f1_segment_timing.py
"""
import os, time, torch
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA
from exllamav3.modules.transformer import TransformerBlock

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


def _clear_graph_state(model):
    for attr in list(model.__dict__):
        if attr.startswith("_ls_graph_"):
            delattr(model, attr)


def main():
    L = int(os.environ.get("F1_SEG_L", "8192"))
    N_DECODE = int(os.environ.get("F1_SEG_NDECODE", "12"))
    do_graph = os.environ.get("F1_SEG_GRAPH", "1") == "1"  # run graphed first

    print("=" * 78)
    print("F1 PER-DEVICE-SEGMENT TIMING (full model)")
    print(f"L={L}, decode tokens={N_DECODE}, graphed={do_graph}")
    print("=" * 78)

    config = Config.from_directory(MODEL)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=((L + N_DECODE + 64 + PAGE - 1)//PAGE)*PAGE,
                  layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               segment_topology_yaml="GLM/glm5_2_placement_5gpu.yaml",
               reserve_per_device=[16, 16, 5, 2, 2])
    print(f"[load] active devices: {model.active_devices}")
    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, L)
    print(f"[prompt] {input_ids.shape[1]} tokens")

    # Count TransformerBlock device groups in fwd_modules (what _forward_ls_graphed sees).
    groups = []
    i = 0
    fms = model.fwd_modules
    n = len(fms)
    while i < n:
        mod = fms[i][0]
        if not isinstance(mod, TransformerBlock):
            i += 1; continue
        dev = mod.device
        j = i
        while j + 1 < n and isinstance(fms[j+1][0], TransformerBlock) and fms[j+1][0].device == dev:
            j += 1
        groups.append((dev, j - i + 1))
        i = j + 1
    print(f"[fwd_modules] {len(fms)} modules; {len(groups)} same-device TB groups: "
          + ", ".join(f"cuda:{d.index}({cnt}L)" for d, cnt in groups))

    # ---- Instrument: record CUDA events around each per-device segment. ----
    # We patch _forward_ls_graphed (the per-call entry) to create a fresh record
    # list, and _forward_ls_graph_core (per-device segment) to append events.
    seg_records = []  # list per forward_ls call: list of (dev, start_event, end_event)
    cur_call = [None]
    orig_graph_core = type(model)._forward_ls_graph_core
    orig_graphed = type(model)._forward_ls_graphed

    def patched_graphed(self, x, params, fwd_modules):
        rec = []
        seg_records.append(rec)
        cur_call[0] = rec
        try:
            return orig_graphed(self, x, params, fwd_modules)
        finally:
            cur_call[0] = None

    def patched_graph_core(self, x, params, fwd_modules, first_tb, last_tb, dev):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = orig_graph_core(self, x, params, fwd_modules, first_tb, last_tb, dev)
        e.record()
        if cur_call[0] is not None:
            cur_call[0].append((dev.index, s, e))
        return out
    type(model)._forward_ls_graphed = patched_graphed
    type(model)._forward_ls_graph_core = patched_graph_core

    # For eager mode, instrument the eager loop in forward_ls by patching to a
    # version that brackets each same-device TB group with events.
    eager_seg_records = []
    def patched_forward_ls(self, x, params, fwd_modules=None):
        if fwd_modules is None:
            fwd_modules = self.fwd_modules
        sg = os.environ.get("GLM_DECODE_SEGMENT_GRAPH", "0") != "0"
        if sg and x.shape[1] == 1 and id(fwd_modules) == id(self.fwd_modules):
            # Route through the (patched) graphed method so events are recorded.
            return type(self)._forward_ls_graphed(self, x, params, fwd_modules)
        # EAGER path -- instrument per-device-group timing for decode tokens.
        if x.shape[1] == 1:
            rec = []
            eager_seg_records.append(rec)
            i2 = 0; n2 = len(fwd_modules)
            while i2 < n2:
                mod, inst, idx = fwd_modules[i2]
                if not isinstance(mod, TransformerBlock):
                    params["layer_instance"] = inst
                    x = mod.prepare_for_device(x, params); x = mod.forward(x, params)
                    i2 += 1; continue
                dev = mod.device; j2 = i2
                while j2 + 1 < n2 and isinstance(fwd_modules[j2+1][0], TransformerBlock) \
                        and fwd_modules[j2+1][0].device == dev:
                    j2 += 1
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record()
                for k2 in range(i2, j2+1):
                    m2, in2, _ = fwd_modules[k2]
                    params["layer_instance"] = in2
                    x = m2.prepare_for_device(x, params); x = m2.forward(x, params)
                e.record()
                rec.append((dev.index, s, e))
                i2 = j2 + 1
            return x
        # Non-decode (prefill): run uninstrumented eager.
        for module, instance, idx in fwd_modules:
            params["layer_instance"] = instance
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                x = x[..., -num:, :].contiguous()
            x = module.prepare_for_device(x, params); x = module.forward(x, params)
        return x
    type(model).forward_ls = patched_forward_ls

    def run_mode(graphed: bool, label: str):
        if graphed:
            os.environ["GLM_MLA_DECODE_GRAPH"] = "1"
            os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "1"
        else:
            os.environ["GLM_MLA_DECODE_GRAPH"] = "0"
            os.environ["GLM_DECODE_SEGMENT_GRAPH"] = "0"
        _clear_graph_state(model)
        for m in mlas:
            m._b12x_latent_wanted = False; m._b12x_extend_wanted = False
        seg_records.clear(); eager_seg_records.clear()

        gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=512)
        job = Job(input_ids=input_ids, max_new_tokens=N_DECODE, sampler=GreedySampler())
        gen.enqueue(job)
        # Need a fresh cache each run since we re-prefill.
        # We can't easily reset; instead use a NEW cache. But cache is bound to model.
        # Simplest: clear cache pages.
        n_tok = 0
        per_token_wall = []
        torch.cuda.synchronize()
        while gen.num_remaining_jobs():
            t0 = time.perf_counter()
            res = gen.iterate()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            for r in res:
                if r.get("stage") == "streaming" and r.get("token_ids") is not None:
                    n_tok += r["token_ids"].shape[-1]
                    per_token_wall.append(dt)
        print(f"\n--- {label} ---  generated {n_tok} tokens")
        recs = seg_records if graphed else eager_seg_records
        # Skip the first decode token (capture cost for graphed). Use tokens 2..end.
        # Each decode token == one forward_ls call == one entry in recs (decode only).
        # But forward_ls is called once per token; prefill calls forward_ls once too
        # (non-decode, not recorded in eager_seg_records since seqlen!=1; for graphed,
        # prefill doesn't enter graphed branch either). So recs = decode tokens.
        print(f"  recorded {len(recs)} decode forward_ls calls")
        if not recs:
            print("  (no records)"); return
        # Compute per-segment GPU times.
        # For each call, force a sync so event elapsed_time is valid.
        torch.cuda.synchronize()
        # Sum GPU time per device across all measured decode tokens (skip first).
        from collections import defaultdict
        per_dev_gpu = defaultdict(float)
        per_dev_calls = defaultdict(int)
        # Also measure overlap: within one call, do device segments overlap in time?
        no_overlap_gap_total = 0.0  # sum of gaps between consecutive seg end->next start
        serial_wall_if_no_overlap = 0.0
        n_measured = 0
        for ci, rec in enumerate(recs):
            if ci == 0:  # skip first (capture)
                continue
            n_measured += 1
            prev_end = None
            call_total = 0.0
            for dev_idx, s_ev, e_ev in rec:
                gpu = s_ev.elapsed_time(e_ev)  # ms
                per_dev_gpu[dev_idx] += gpu
                per_dev_calls[dev_idx] += 1
                call_total += gpu
                if prev_end is not None:
                    # gap between this segment's start and previous segment's end
                    # (positive = gap/no-overlap; negative = overlap)
                    pass  # computed below
                prev_end = e_ev
            serial_wall_if_no_overlap += call_total
        # Overlap analysis: for each call, check if segment time-ranges overlap.
        overlap_calls = 0
        total_calls = 0
        max_overlap_ms = 0.0
        for ci, rec in enumerate(recs):
            if ci == 0 or len(rec) < 2: continue
            total_calls += 1
            # Get [start,end] ms (relative to call) for each seg.
            base = rec[0][1]  # first start event
            ranges = []
            for dev_idx, s_ev, e_ev in rec:
                st = base.elapsed_time(s_ev)
                en = base.elapsed_time(e_ev)
                ranges.append((st, en, dev_idx))
            # Check pairwise overlap between consecutive device segments.
            call_overlap = False
            for k in range(len(ranges)-1):
                if ranges[k+1][0] < ranges[k][1] - 0.001:  # next starts before prev ends
                    call_overlap = True
                    max_overlap_ms = max(max_overlap_ms, ranges[k][1] - ranges[k+1][0])
            if call_overlap:
                overlap_calls += 1
        print(f"  measured decode tokens (excl. first): {n_measured}")
        print(f"  per-device GPU time (avg ms/token):")
        for dev_idx in sorted(per_dev_gpu):
            avg = per_dev_gpu[dev_idx] / max(per_dev_calls[dev_idx],1)
            print(f"    cuda:{dev_idx}: {avg:.3f} ms/tok  ({per_dev_calls[dev_idx]} samples)")
        print(f"  sum of per-device GPU times (serial estimate): {serial_wall_if_no_overlap/max(n_measured,1):.3f} ms/tok")
        print(f"  mean decode wall (Python, incl sync): {sum(per_token_wall[1:])/max(len(per_token_wall)-1,1):.3f} ms/tok")
        print(f"  device-segment overlap: {overlap_calls}/{total_calls} calls had overlap "
              f"(max overlap {max_overlap_ms:.3f} ms)")
        return {"per_dev": dict(per_dev_gpu), "n": n_measured,
                "wall_ms": sum(per_token_wall[1:])/max(len(per_token_wall)-1,1)}

    # Run a single mode per process (env F1_SEG_MODE = eager|graphed).
    mode = os.environ.get("F1_SEG_MODE", "graphed")
    if mode == "graphed":
        run_mode(True, "GRAPHED (DG=1 SG=1)")
    else:
        run_mode(False, "EAGER (DG=0 SG=0)")
    eager_res = graph_res = None

    type(model)._forward_ls_graph_core = orig_graph_core
    type(model)._forward_ls_graphed = orig_graphed
    del type(model).forward_ls  # remove the monkeypatch, restore class method

    print("\n" + "=" * 78)
    print("COMPARISON")
    print("=" * 78)
    if eager_res and graph_res:
        print(f"  eager   wall: {eager_res['wall_ms']:.3f} ms/tok")
        print(f"  graphed wall: {graph_res['wall_ms']:.3f} ms/tok")
        print(f"  ratio: {graph_res['wall_ms']/eager_res['wall_ms']:.3f}x")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
