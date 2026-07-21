#!/usr/bin/env python
"""Profile GLM-5.2 ExLlamaV3 dense latent decode at a fixed context length.

This is the dense counterpart to profile_step3_sparse_decode.py. It disables DSA
sparse decode and b12x latent decode, then profiles only steady-state decode
tokens after prefill and warmup. Region timings come from the shared cuda.Event
profiler in exllamav3.modules._region_profiler.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("GLM_PROFILE_REGIONS", "1")
os.environ["GLM_DSA_SPARSE"] = "0"
os.environ["GLM_MLA_B12X_LATENT"] = "0"
os.environ["GLM_MLA_B12X_EXTEND"] = "0"

import torch
from torch.profiler import ProfilerActivity, profile

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules import _region_profiler as _rp
from exllamav3.modules._region_profiler import _REGION_EVENTS
from exllamav3.modules.mla import MLA
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.model.model_tp_fn import (
    mp_bsm_phase_reset,
    mp_bsm_phase_summary,
    mp_module_profile_reset,
    mp_module_profile_summary,
    mp_tp_backend_profile_reset,
    mp_tp_backend_profile_summary,
)

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def build_input_ids(tokenizer, model, target_len: int) -> torch.Tensor:
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same style.\n\n" + body,
        None,
    )
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def elapsed_ms(entry) -> float:
    return entry[0].elapsed_time(entry[1])


def entry_meta(entry) -> dict:
    return entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else {}


def summarize_regions(names: list[str], n_tok: int, n_layers: int):
    rows = []
    for name in names:
        entries = _REGION_EVENTS.get(name, [])
        ms = sum(elapsed_ms(e) for e in entries)
        rows.append((name, len(entries), ms))
    total = sum(ms for _, _, ms in rows) or 1.0
    print(f"{'region':<16}{'calls':>8}{'self_ms':>12}{'per_tok_ms':>13}{'per_layer_us':>15}{'share':>9}")
    for name, calls, ms in rows:
        print(
            f"{name:<16}{calls:>8}{ms:>12.3f}{ms / n_tok:>13.4f}"
            f"{ms / n_tok / max(1, n_layers) * 1000:>15.1f}{ms / total * 100:>8.1f}%"
        )
    print(
        f"{'TOTAL':<16}{sum(c for _, c, _ in rows):>8}{total:>12.3f}{total / n_tok:>13.4f}"
        f"{total / n_tok / max(1, n_layers) * 1000:>15.1f}{100.0:>8.1f}%"
    )


def token_stats(token_ids: list[int]) -> dict[str, int]:
    max_run = 0
    cur_run = 0
    prev = None
    for t in token_ids:
        if t == prev:
            cur_run += 1
        else:
            cur_run = 1
            prev = t
        max_run = max(max_run, cur_run)
    return {"n": len(token_ids), "unique": len(set(token_ids)), "max_run": max_run}


def summarize_tb_forward(n_tok: int):
    entries = _REGION_EVENTS.get("tb_forward", [])
    by_dev: dict[int, list[float]] = {}
    for e in entries:
        meta = entry_meta(e)
        dev = int(meta.get("dev", -1))
        by_dev.setdefault(dev, []).append(elapsed_ms(e))
    if not by_dev:
        return
    print("\n=== tb_forward by CUDA device (decode window) ===")
    print(f"{'dev':<8}{'calls':>8}{'self_ms':>12}{'ms/tok':>12}{'ms/call':>12}")
    for dev, vals in sorted(by_dev.items()):
        ms = sum(vals)
        print(f"cuda:{dev:<3}{len(vals):>8}{ms:>12.3f}{ms / n_tok:>12.4f}{ms / len(vals):>12.4f}")


def summarize_per_device(mlas, mlps, n_prof):
    """Attribute every MLA/MoE leaf region to its runtime device using the module
    list's own .device (post-warmup == runtime placement), with R=0 alignment.

    Why R=0 for leaf regions: _REGION_RECORDING flips True inside MLA.forward at
    layer 0 of the first profiled decode token and stays True through the window.
    MLA/MoE leaf regions are emitted AFTER that flip, so their event lists are
    strictly [tok: L0..L77] (MLA, 78) / [tok: L3..L77] (MoE, 75) repeated -- no
    rotation. tb_forward is NOT clean (its _region_start for the very first
    layer-0 fires before the flip and is dropped -> 1169 not 1170 events), so the
    device map is taken from the module objects, not from tb_forward. Each leaf
    event i therefore maps to module (i mod N)."""
    torch.cuda.synchronize()
    if not mlas:
        return
    dev_by_layer = [m.device.index if (m.device is not None and m.device.type == "cuda") else -1 for m in mlas]
    n_layers = len(mlas)
    counts = {}
    for d in dev_by_layer:
        counts[d] = counts.get(d, 0) + 1
    print("\n=== Runtime layer->device map (module .device after warmup) ===")
    start = 0
    for k in range(n_layers):
        if k == n_layers - 1 or dev_by_layer[k + 1] != dev_by_layer[k]:
            print(f"  layers [{start:>3},{k + 1:<3}) -> cuda:{dev_by_layer[start]}  ({k + 1 - start} layers)")
            start = k + 1
    print("  counts: " + " ".join(f"cuda:{d}={c}" for d, c in sorted(counts.items())))
    print("  (cuda:4 entries confirm whether the reserved 3090 hosts layers at runtime)")

    def bucket(region, mods):
        evs = _REGION_EVENTS.get(region, [])
        N = len(mods)
        by = {}
        for i, e in enumerate(evs):
            m = mods[i % N]
            d = m.device.index if (m.device is not None and m.device.type == "cuda") else -1
            by[d] = by.get(d, 0.0) + elapsed_ms(e)
        return by, len(evs)

    mla_regions = ["lat.q_a", "lat.q_b", "lat.q_abs", "lat.kv_a", "lat_cache",
                   "pf_attn", "pf_vdec", "pf_oproj", "lat.rope"]
    moe_regions = ["moe.route", "moe.expert_fused_bsz1", "moe.combine", "moe.shared"]
    devs = sorted(set(dev_by_layer) | {-1})
    hdr = f"{'region':<22}" + "".join(f"{('cuda:' + str(d) if d >= 0 else 'other'):>10}" for d in devs) + f"{'count':>8}"

    def print_block(title, regions, mods, tot):
        print("\n" + title)
        print(hdr)
        for r in regions:
            b, cnt = bucket(r, mods)
            row = f"{r:<22}" + "".join(f"{b.get(d, 0.0) / n_prof:>10.4f}" for d in devs) + f"{cnt:>8}"
            print(row)
            for d in devs:
                tot[d] = tot.get(d, 0.0) + b.get(d, 0.0)

    mla_tot = {d: 0.0 for d in devs}
    print_block("=== Per-device MLA compute (ms/tok) ===", mla_regions, mlas, mla_tot)
    print(("MLA_TOTAL" + " " * 11)[:22] + "".join(f"{mla_tot[d] / n_prof:>10.4f}" for d in devs))
    moe_tot = {d: 0.0 for d in devs}
    print_block("=== Per-device MoE compute (ms/tok) ===", moe_regions, mlps, moe_tot)
    print(("MoE_TOTAL" + " " * 11)[:22] + "".join(f"{moe_tot[d] / n_prof:>10.4f}" for d in devs))
    print("\n=== Per-device grand total MLA+MoE (ms/tok) ===")
    grand = 0.0
    for d in devs:
        v = (mla_tot[d] + moe_tot[d]) / n_prof
        grand += v
        print(f"  cuda:{d}: {v:.4f} ms/tok  ({counts.get(d, 0)} layers)")
    print(f"  SUM:   {grand:.4f} ms/tok")



def _region_ms(name: str) -> float:
    return sum(elapsed_ms(e) for e in _REGION_EVENTS.get(name, []))


def _region_us_per_layer(name: str, n_tok: int, n_layers: int) -> float:
    return _region_ms(name) / max(1, n_tok) / max(1, n_layers) * 1000.0


def _linear_quant_desc(linear) -> str:
    qtype = getattr(linear, "quant_type", None) or "unloaded"
    inner = getattr(linear, "inner", None)
    inner_name = inner.__class__.__name__ if inner is not None else "None"
    return f"{qtype}/{inner_name}"


def _decode_einsum_quant_desc(family: str) -> str:
    if os.environ.get("GLM_MLA_DECODE_EINSUM_FP16", "0") == "0":
        return "torch/einsum fp32"
    if family == "q_abs":
        return "torch/einsum fp16->fp32"
    if family == "v_dec":
        return "torch/einsum fp16 downcast->fp32"
    return "torch/einsum"


def _linear_shape(linear, m: int = 1) -> str:
    return f"M={m}, K={linear.in_features_unpadded}, N={linear.out_features_unpadded}"


def summarize_shape_inventory(mlas: list[MLA], mlps: list[BlockSparseMLP], n_tok: int):
    if not mlas:
        return

    mla = mlas[0]
    rows = [
        (
            "q_a_proj",
            _linear_shape(mla.q_a_proj),
            f"x[1,1,{mla.hidden_size}] -> c_q[1,1,{mla.q_lora_rank}]",
            _linear_quant_desc(mla.q_a_proj),
            "lat.q_a",
        ),
        (
            "q_b_proj",
            _linear_shape(mla.q_b_proj),
            f"c_q[1,1,{mla.q_lora_rank}] -> q[1,1,{mla.num_heads},{mla.qk_head_dim}]",
            _linear_quant_desc(mla.q_b_proj),
            "lat.q_b",
        ),
        (
            "q_absorb",
            f"einsum H={mla.num_heads}, D={mla.qk_nope_head_dim}, R={mla.kv_lora_rank}",
            f"q_nope[1,1,H,{mla.qk_nope_head_dim}] @ wk_b[H,{mla.qk_nope_head_dim},{mla.kv_lora_rank}]",
            _decode_einsum_quant_desc("q_abs"),
            "lat.q_abs",
        ),
        (
            "kv_a_proj",
            _linear_shape(mla.kv_a_proj_with_mqa),
            f"x[1,1,{mla.hidden_size}] -> c_kv+k_rope[1,1,{mla.kv_lora_rank + mla.qk_rope_head_dim}]",
            _linear_quant_desc(mla.kv_a_proj_with_mqa),
            "lat.kv_a",
        ),
        (
            "latent_cache",
            f"T≈ctx, W={mla.kv_lora_rank + mla.qk_rope_head_dim}",
            "paged gather or single-seq contiguous read/write",
            "fp16 cache",
            "lat_cache",
        ),
        (
            "latent_attn",
            f"H={mla.num_heads}, T≈ctx, D={mla.kv_lora_rank + mla.qk_rope_head_dim}",
            "chunked latent QK/PV matmul (flash-attn head_dim cap fallback)",
            "torch matmul",
            "pf_attn",
        ),
        (
            "v_decompress",
            f"einsum H={mla.num_heads}, R={mla.kv_lora_rank}, V={mla.v_head_dim}",
            f"PV[H,1,{mla.kv_lora_rank}] @ wv_b[H,{mla.v_head_dim},{mla.kv_lora_rank}]",
            _decode_einsum_quant_desc("v_dec"),
            "pf_vdec",
        ),
        (
            "o_proj",
            _linear_shape(mla.o_proj),
            f"out[1,1,{mla.num_heads * mla.v_head_dim}] -> hidden[1,1,{mla.hidden_size}]",
            _linear_quant_desc(mla.o_proj),
            "pf_oproj",
        ),
    ]

    if mlps:
        mlp = mlps[0]
        if mlp.routing_gate is not None:
            rows.append((
                "moe_route",
                _linear_shape(mlp.routing_gate),
                f"hidden[1,1,{mlp.hidden_size}] -> experts[{mlp.num_experts}], topk={mlp.num_experts_per_tok}",
                _linear_quant_desc(mlp.routing_gate),
                "moe.route",
            ))
        gate = mlp.gates[0] if mlp.gates else None
        up = mlp.ups[0] if mlp.ups else None
        down = mlp.downs[0] if mlp.downs else None
        expert_quant = "/".join(_linear_quant_desc(x) for x in (gate, up, down) if x is not None)
        rows.append((
            "moe_expert_bsz1",
            f"topk={mlp.num_experts_per_tok}; gate/up K={mlp.hidden_size}, N={mlp.intermediate_size}; down K={mlp.intermediate_size}, N={mlp.hidden_size}",
            f"{mlp.num_experts} routed experts, fused bsz=1 path when available",
            expert_quant or "unknown",
            "moe.expert_fused_bsz1",
        ))
        if mlp.shared_gate is not None or getattr(mlp, "shared_experts", None) is not None:
            rows.append((
                "moe_shared",
                "shared gate/expert path",
                "runs in addition to routed experts when configured",
                _linear_quant_desc(mlp.shared_gate) if mlp.shared_gate is not None else "module",
                "moe.shared",
            ))

    print("\n=== Decode-critical shape inventory (M=1, representative layer) ===")
    print("Inventory us/layer uses op-specific layer counts: MLA rows divide by MLA layers; MoE rows divide by MoE layers. Use ms/tok for cross-table comparisons.")
    if mlps and len(mlps) != len(mlas):
        print(f"Note: dense MLP layers are included in tb_mlp above but not in MoE-specific rows ({len(mlps)} MoE layers vs {len(mlas)} MLA layers).")
    print(f"{'family':<18}{'op shape':<54}{'dtype/quant':<26}{'region':<24}{'us/layer':>12}{'ms/tok':>12}")
    for family, shape, _, quant, region in rows:
        ms = _region_ms(region)
        layer_count = len(mlps) if family.startswith("moe_") and mlps else len(mlas)
        us_layer = _region_us_per_layer(region, n_tok, layer_count)
        print(f"{family:<18}{shape[:53]:<54}{quant[:25]:<26}{region:<24}{us_layer:>12.1f}{ms / max(1, n_tok):>12.4f}")

    print("\n--- Shape detail ---")
    for family, shape, detail, quant, region in rows:
        print(f"{family}: {detail}; op={shape}; quant={quant}; region={region}")


def _tp_contexts(model):
    get_ctxs = getattr(model, "_segment_tp_contexts", None)
    if get_ctxs is not None:
        ctxs = get_ctxs()
        if ctxs is not None:
            return ctxs
    if getattr(model, "loaded_tp", False):
        return [None]
    return []


def _tp_dispatch_wait_all(model, fn, args=()):
    rows = []
    for ctx in _tp_contexts(model):
        if ctx is not None:
            model._install_tp_context(ctx)
        rows.extend(model.tp_worker_dispatch_wait_multi(model.active_devices, fn, args))
    return rows


def reset_tp_profiles(model):
    if not _tp_contexts(model):
        return
    if os.environ.get("EXL_TP_MODULE_PROFILE") == "1":
        print("[tp-profile] module reset:", _tp_dispatch_wait_all(model, mp_module_profile_reset))
    if os.environ.get("EXL_BSM_PHASE_PROFILE") == "1":
        print("[tp-profile] bsm reset:", _tp_dispatch_wait_all(model, mp_bsm_phase_reset))
    if os.environ.get("EXL_TP_PROFILE") == "1":
        print("[tp-profile] backend reset:", _tp_dispatch_wait_all(model, mp_tp_backend_profile_reset))


def _fmt_device(row) -> str:
    return f"cuda:{row.get('device')} rank:{row.get('rank')}"


def summarize_tp_module_profiles(model, n_tok: int, n_decode: int | None = None):
    if not _tp_contexts(model) or os.environ.get("EXL_TP_MODULE_PROFILE") != "1":
        return
    rows = _tp_dispatch_wait_all(model, mp_module_profile_summary)
    print("\n=== TP worker module profile (decode-shaped records only) ===")
    for row in rows:
        if not row.get("enabled"):
            print(f"{_fmt_device(row)} disabled")
            continue
        norm_tok = n_decode or n_tok
        total = row.get("total_decode_module_forward_ms", 0.0)
        print(
            f"\n{_fmt_device(row)} records={row.get('decode_record_count', 0)} "
            f"decode_tokens={norm_tok} module_forward_ms={total:.3f} "
            f"ms/decode_tok={total / max(1, norm_tok):.4f}"
        )
        print(f"{'category':<18}{'calls':>8}{'ms':>12}{'ms/decode':>12}{'max_ms':>12}")
        for r in row.get("by_category_decode", []):
            ms = r["ms"]
            print(f"{r['category']:<18}{r['count']:>8}{ms:>12.3f}{ms / max(1, norm_tok):>12.4f}{r['max_ms']:>12.4f}")
        print("  top decode keys:")
        for r in row.get("top_by_key_decode", [])[:12]:
            ms = r["ms"]
            print(
                f"    {r['category']:<15} L{str(r.get('layer_idx')):<3} "
                f"{r['cls']:<18} calls={r['count']:<4} ms/decode={ms / max(1, norm_tok):.4f} max={r['max_ms']:.4f}"
            )


def summarize_tp_backend_profiles(model, n_tok: int, n_decode: int | None = None):
    if not _tp_contexts(model) or os.environ.get("EXL_TP_PROFILE") != "1":
        return
    rows = _tp_dispatch_wait_all(model, mp_tp_backend_profile_summary)
    print("\n=== TP backend/NCCL profile ===")
    norm_tok = n_decode or n_tok
    print("Note: backend reset occurs before prefill; totals include prefill/chunk all-reduces. Shape (1, 1, 6144) is decode-shaped.")
    for row in rows:
        if not row.get("enabled"):
            print(f"{_fmt_device(row)} disabled")
            continue
        print(
            f"\n{_fmt_device(row)} all_reduce={row.get('ar_count', 0)} "
            f"barrier={row.get('bar_count', 0)} ar_ms={row.get('ar_ms', 0.0):.3f} "
            f"bar_ms={row.get('bar_ms', 0.0):.3f} ar_ms/decode_tok={row.get('ar_ms', 0.0) / max(1, norm_tok):.4f}"
        )
        print("  all_reduce by tag:")
        for r in row.get("ar_by_tag", []):
            print(f"    {r['tag']:<24} calls={r['count']:<5} ms/decode={r['ms'] / max(1, norm_tok):.4f} bytes={r['bytes']}")
        print("  all_reduce by shape:")
        for r in row.get("ar_by_shape", [])[:10]:
            print(
                f"    {str(r['dtype']):<12} {str(tuple(r['shape'])):<24} "
                f"contrib={str(r['contribution']):<5} calls={r['count']:<5} ms/decode={r['ms'] / max(1, norm_tok):.4f}"
            )


def summarize_tp_bsm_phase_profiles(model, n_tok: int, n_decode: int | None = None):
    if not _tp_contexts(model) or os.environ.get("EXL_BSM_PHASE_PROFILE") != "1":
        return
    rows = _tp_dispatch_wait_all(model, mp_bsm_phase_summary)
    print("\n=== TP BlockSparseMLP phase profile ===")
    norm_tok = n_decode or n_tok
    print("Note: BSM phase totals include prefill/warmup work because reset happens before generation.")
    for row in rows:
        print(f"\n{_fmt_device(row)}")
        phases = row.get("phases", {})
        for dev, dev_phases in sorted(phases.items()):
            print(f"  worker-local cuda:{dev}")
            for name, stats in sorted(dev_phases.items()):
                if name in ("expert_freq", "local_hits"):
                    print(f"    {name}: {stats}")
                    continue
                print(
                    f"    {name:<28} calls={stats['count']:<5} "
                    f"ms/decode={stats['sum_ms'] / max(1, norm_tok):.4f} avg={stats['avg_ms']:.4f} max={stats['max_ms']:.4f}"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--prof", type=int, default=8)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--tensor_p", action="store_true",
                    help="Load with tensor-parallel support. Required for segmented TP+PP topology YAMLs.")
    ap.add_argument("--torch_profiler", action="store_true")
    ap.add_argument("--single_seq_contig_latent_cache", action="store_true",
                    help="Enable GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 for bsz=1 "
                         "dense BF16 latent decode profiling. Default-off because "
                         "it duplicates normal paged cache storage; no gain when "
                         "b12x latent decode is active.")
    args = ap.parse_args()
    if args.single_seq_contig_latent_cache:
        os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"

    if "," in args.reserve:
        reserve_per_device = [float(x) for x in args.reserve.split(",")]
    else:
        reserve_per_device = float(args.reserve)

    print("=" * 78)
    print(f"model      : {args.model_dir}")
    print(f"ctx/warm/prof: {args.ctx}/{args.warm}/{args.prof}")
    print(f"env        : GLM_MLA_MODE={os.environ.get('GLM_MLA_MODE')} dense latent, DSA=0, b12x=0, "
          f"contig_latent_cache={os.environ.get('GLM_MLA_SINGLE_SEQ_CONTIG_CACHE', '0')} "
          f"(legacy={os.environ.get('GLM_LATENT_CONTIG_CACHE', '0')}), "
          f"decode_einsum_fp16={os.environ.get('GLM_MLA_DECODE_EINSUM_FP16', '0')}")
    print(f"visible gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
    print("=" * 78)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.warm + args.prof + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    t0 = time.time()
    load_kwargs = dict(progressbar=False, autosplit_no_forward=True, reserve_per_device=reserve_per_device)
    if args.placement_yaml:
        load_kwargs["segment_topology_yaml"] = args.placement_yaml
    if args.tensor_p:
        load_kwargs["tensor_p"] = True
    model.load(**load_kwargs)
    print(f"[load] {time.time() - t0:.1f}s; active devices: {model.active_devices}")
    reset_tp_profiles(model)

    mlas = [m for m in model if isinstance(m, MLA)]
    for m in mlas:
        m._b12x_latent_wanted = False
        m._b12x_extend_wanted = False
    print(f"[mla] modules={len(mlas)}; b12x disabled; sparse disabled")
    mlps = [m for m in model if isinstance(m, BlockSparseMLP)]
    print(f"[moe] modules={len(mlps)}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}")

    state = {"decode_count": 0, "started": False}
    first_layer_idx = mlas[0].layer_idx
    orig_forward = MLA.forward
    prof = profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=False)

    def patched_forward(self, x, params, out_dtype=None):
        bsz, seqlen, _ = x.shape
        if seqlen == 1 and self.layer_idx == first_layer_idx:
            state["decode_count"] += 1
            if state["decode_count"] == args.warm + 1 and not state["started"]:
                if args.torch_profiler:
                    prof.start()
                _rp._REGION_RECORDING = True
                state["started"] = True
        return orig_forward(self, x, params, out_dtype)

    MLA.forward = patched_forward
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=args.max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=args.warm + args.prof, sampler=GreedySampler())
    gen.enqueue(job)
    wall_start = None
    wall_end = None
    last_result = {}
    generated_ids: list[int] = []
    while gen.num_remaining_jobs():
        if state["started"] and wall_start is None:
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
        results = gen.iterate()
        for r in results:
            if r.get("stage") == "streaming":
                last_result = r
                ids = r.get("token_ids")
                if ids is not None:
                    generated_ids.extend(int(t) for t in ids.flatten().tolist())
    if state["started"]:
        torch.cuda.synchronize()
        wall_end = time.perf_counter()
        _rp._REGION_RECORDING = False
        if args.torch_profiler:
            prof.stop()
    MLA.forward = orig_forward

    n_prof = max(1, state["decode_count"] - args.warm)
    wall = (wall_end - wall_start) if wall_start and wall_end else float("nan")
    decode_tps = n_prof / wall if wall == wall else float("nan")
    ttft = last_result.get("time_prefill")
    ttft_ms = ttft * 1000.0 if ttft is not None else float("nan")
    prefill_tps = args.ctx / ttft if ttft and ttft > 0 else float("nan")
    stats = token_stats(generated_ids)
    print(f"\n[done] decoded={state['decode_count']} profiled={n_prof} wall_profile={wall:.4f}s tok/s={decode_tps:.2f}")
    print(f"[prefill] ttft_ms={ttft_ms:.1f} prefill_tok/s={prefill_tps:.2f}")
    print(f"[gen] tokens={stats['n']} unique={stats['unique']} max_run={stats['max_run']} ids={generated_ids[:32]}")
    torch.cuda.synchronize()

    print("\n=== MLA dense latent regions (decode window) ===")
    summarize_regions(["lat_proj", "lat_cache", "pf_idx", "pf_attn", "pf_vdec", "pf_oproj"], n_prof, len(mlas))

    print("\n=== MLA lat_proj subregions (nested inside lat_proj) ===")
    summarize_regions([
        "lat.q_a", "lat.q_a_norm", "lat.q_b", "lat.q_abs", "lat.kv_a", "lat.kv_norm", "lat.rope"
    ], n_prof, len(mlas))

    print("\n=== Transformer / MoE regions (decode window, nested timings) ===")
    summarize_regions(["tb_forward", "tb_mlp", "tb_moe_route", "tb_moe_experts", "tb_moe_shared"], n_prof, len(mlas))

    print("\n=== MoE subregions (nested inside tb_mlp where available) ===")
    summarize_regions([
        "moe.route", "moe.expert_fused_bsz1", "moe.expert_fused_batch",
        "moe.expert_gate_up", "moe.act", "moe.expert_down", "moe.combine", "moe.shared"
    ], n_prof, len(mlas))
    summarize_tb_forward(n_prof)
    summarize_per_device(mlas, mlps, n_prof)
    summarize_shape_inventory(mlas, mlps, n_prof)
    summarize_tp_module_profiles(model, n_prof, state["decode_count"])
    summarize_tp_backend_profiles(model, n_prof, state["decode_count"])
    summarize_tp_bsm_phase_profiles(model, n_prof, state["decode_count"])

    if args.torch_profiler:
        print("\n=== top CUDA ops by self device time ===")
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=25))
        print("\n=== top CPU ops by self time ===")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
