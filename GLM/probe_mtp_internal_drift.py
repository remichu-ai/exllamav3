#!/usr/bin/env python
"""
Localize GLM same-prefix cached-vs-recompute drift inside segmented inference.

This diagnostic compares one fixed same-prefix target position, not generated
sequences. It records last-token tensors at final-logit, epilog, segment, and
optionally transformer-block boundaries so the first cached/no-cache divergence
can be identified.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.modules.transformer import TransformerBlock
from GLM.probe_mtp_same_prefix_logits import (
    PREFIX_CASES,
    PrefixCase,
    add_suffix,
    candidate_map,
    compare_to_ref,
    topk_pairs,
)
from GLM.probe_mtp_target_recompute_oracle import (
    ENV_KEYS_TO_LOG,
    PROMPT,
    build_input_ids,
    make_block_table,
    make_cache,
    parse_reserve,
    prefill_prefix,
    reset_glm_runtime_state,
    round_page,
    zero_cache,
)


FULL_QUANT_3BPW = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0"
DEFAULT_PLACEMENT_3BPW = "GLM/glm5_2_placement_8gpu_3bpw.yaml"


@dataclass
class TensorRecord:
    name: str
    kind: str
    device: str
    shape: tuple[int, ...]
    dtype: str
    tensor: torch.Tensor


def selected_case(raw: str) -> PrefixCase:
    matches = [case for case in PREFIX_CASES if case.name == raw]
    if not matches:
        raise ValueError(f"unknown prefix case {raw!r}; choices={[case.name for case in PREFIX_CASES]}")
    return matches[0]


def last_token_cpu_float(x: torch.Tensor) -> torch.Tensor:
    y = x.detach()
    if y.dim() >= 3:
        y = y[:, -1:, :]
    elif y.dim() == 2:
        y = y[-1:, :]
    return y.float().cpu().contiguous()


def tensor_digest(x: torch.Tensor, n: int = 4096) -> str:
    flat = x.reshape(-1).contiguous()
    sample = flat[: min(n, flat.numel())].numpy()
    return hashlib.sha256(sample.tobytes()).hexdigest()[:16]


def tensor_stats(x: torch.Tensor) -> dict[str, float | str]:
    flat = x.reshape(-1).float()
    return {
        "sum": float(flat.sum().item()),
        "mean": float(flat.mean().item()),
        "std": float(flat.std().item()) if flat.numel() > 1 else 0.0,
        "norm": float(torch.linalg.vector_norm(flat).item()),
        "sha256_sample": tensor_digest(flat),
    }


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    return float(F.cosine_similarity(af, bf, dim=0).item())


def compare_tensor(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float]:
    diff = (cur.float() - ref.float()).abs()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "cosine": cosine(ref, cur),
    }


def print_record(label: str, rec: TensorRecord) -> None:
    stats = tensor_stats(rec.tensor)
    print(
        f"[{label}] name={rec.name} kind={rec.kind} device={rec.device} "
        f"shape={rec.shape} dtype={rec.dtype} "
        f"sum={stats['sum']:.8g} mean={stats['mean']:.8g} std={stats['std']:.8g} "
        f"norm={stats['norm']:.8g} sha256_sample={stats['sha256_sample']}",
        flush=True,
    )


def print_record_compare(name: str, ref: TensorRecord | None, cur: TensorRecord | None) -> bool:
    if ref is None or cur is None:
        print(f"[compare] name={name} missing_ref={ref is None} missing_cur={cur is None}", flush=True)
        return False
    metrics = compare_tensor(ref.tensor, cur.tensor)
    print(
        f"[compare] name={name} ref_shape={ref.shape} cur_shape={cur.shape} "
        f"max_abs_diff={metrics['max_abs_diff']:.8g} "
        f"mean_abs_diff={metrics['mean_abs_diff']:.8g} cosine={metrics['cosine']:.8g}",
        flush=True,
    )
    return True


class TraceCollector:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.records: list[TensorRecord] = []

    def record(self, name: str, kind: str, x: torch.Tensor) -> None:
        if not self.enabled:
            return
        y = last_token_cpu_float(x)
        self.records.append(TensorRecord(
            name=name,
            kind=kind,
            device=str(x.device),
            shape=tuple(x.shape),
            dtype=str(x.dtype),
            tensor=y,
        ))

    def by_name(self) -> dict[str, TensorRecord]:
        return {rec.name: rec for rec in self.records}


def install_trace_wrappers(model: Model) -> None:
    if getattr(model, "_glm_internal_drift_trace_wrapped", False):
        return

    orig_forward_ls = model.forward_ls
    orig_forward_tp_segment = model._forward_tp_segment

    def segment_name_for_fwd_modules(self, fwd_modules):
        for seg in getattr(self, "segments", []):
            if id(seg.fwd_modules) == id(fwd_modules):
                return seg.name
        return "default"

    def traced_forward_ls(self, x, params, fwd_modules=None):
        if fwd_modules is None:
            fwd_modules = self.fwd_modules
        collector = params.get("_glm_internal_drift_trace")
        if collector is None:
            return orig_forward_ls(x, params, fwd_modules=fwd_modules)

        seg_name = segment_name_for_fwd_modules(self, fwd_modules)
        for module, instance, idx in fwd_modules:
            params["layer_instance"] = instance
            if module.key.endswith(".norm") and not isinstance(module, TransformerBlock):
                collector.record("pre_final_norm", "epilog", x)
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                collector.record("pre_lm_head", "epilog", x)
                x = x[..., -num:, :].contiguous()
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
        collector.record(f"segment:{seg_name}", "segment", x)
        return x

    def traced_forward_tp_segment(self, seg, x, params, return_hidden):
        y = orig_forward_tp_segment(seg, x, params, return_hidden)
        collector = params.get("_glm_internal_drift_trace")
        if collector is not None and y is not None:
            collector.record(f"segment:{seg.name}", "segment", y[0] if isinstance(y, tuple) else y)
        return y

    model.forward_ls = types.MethodType(traced_forward_ls, model)
    model._forward_tp_segment = types.MethodType(traced_forward_tp_segment, model)
    model._glm_internal_drift_trace_wrapped = True


def install_kv_a_reconstruct_all(model: Model) -> int:
    patched = 0

    def make_forced(orig_forward):
        def forced_kv_a_forward(_linear_self, x, params):
            call_params = dict(params)
            call_params["reconstruct"] = True
            return orig_forward(x, call_params)
        return forced_kv_a_forward

    for module in model.modules:
        attn = getattr(module, "attn", None)
        linear = getattr(attn, "kv_a_proj_with_mqa", None)
        if linear is None:
            continue
        orig_forward = linear.forward
        linear.forward = types.MethodType(make_forced(orig_forward), linear)
        patched += 1
    return patched


def make_base_params() -> dict:
    params: dict = {"last_tokens_only": 1}
    apply_minimax_m3_env_params(params)
    return params


@torch.inference_mode()
def run_recompute(
    model: Model,
    ids: torch.Tensor,
    *,
    trace_level: str,
    trace_layers: set[int] | None,
) -> tuple[torch.Tensor, TraceCollector, dict]:
    reset_glm_runtime_state(model)
    collector = TraceCollector(enabled=trace_level in {"segment", "layer"})
    params = make_base_params()
    params.update({
        "attn_mode": "flash_attn_nc",
        "_glm_internal_drift_trace": collector,
    })
    if trace_level == "layer" and trace_layers:
        params["export_block_trace_layers"] = trace_layers
    logits = model.forward(ids, params)
    collector.record("final_logits", "logits", logits)
    return logits[0, -1, :].detach().float().cpu(), collector, params


@torch.inference_mode()
def run_cached(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    ids: torch.Tensor,
    max_chunk: int,
    zero_target_cache: bool,
    *,
    trace_level: str,
    trace_layers: set[int] | None,
) -> tuple[torch.Tensor, TraceCollector, dict, int]:
    reset_glm_runtime_state(model)
    if zero_target_cache:
        zero_cache(cache)
    cache_pos = prefill_prefix(model, cache, block_table, ids, max_chunk)
    token = int(ids[0, -1].item())
    collector = TraceCollector(enabled=trace_level in {"segment", "layer"})
    params = make_base_params()
    params.update({
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
        "_glm_internal_drift_trace": collector,
    })
    if trace_level == "layer" and trace_layers:
        params["export_block_trace_layers"] = trace_layers
    logits = model.forward(torch.tensor([[token]], dtype=torch.long), params)
    collector.record("final_logits", "logits", logits)
    return logits[0, -1, :].detach().float().cpu(), collector, params, cache_pos


def print_logits_compare(
    ref: torch.Tensor,
    cur: torch.Tensor,
    prefix_case: PrefixCase,
) -> None:
    print(f"[recompute] argmax={int(torch.argmax(ref).item())} top20={topk_pairs(ref, 20)}", flush=True)
    print(f"[recompute] candidate_logits={candidate_map(ref, prefix_case.candidates)}", flush=True)
    print(f"[cached]    argmax={int(torch.argmax(cur).item())} top20={topk_pairs(cur, 20)}", flush=True)
    print(f"[cached]    candidate_logits={candidate_map(cur, prefix_case.candidates)}", flush=True)
    metrics = compare_to_ref(ref, cur)
    print(
        "[logits] "
        + " ".join(
            f"{key}={value:.8g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in metrics.items()
        ),
        flush=True,
    )


def layer_range_for_segment(model: Model, segment_name: str | None) -> set[int] | None:
    if not segment_name:
        return None
    clean = segment_name.removeprefix("segment:")
    for seg in getattr(model, "segments", []):
        if seg.name == clean:
            return set(range(seg.layer_range[0], seg.layer_range[1]))
    raise ValueError(f"unknown segment {segment_name!r}; choices={[seg.name for seg in model.segments]}")


def block_trace_map(params: dict) -> dict[tuple[int, str], torch.Tensor]:
    out = {}
    for rec in params.get("export_block_traces") or []:
        tensor = rec["tensor"]
        out[(int(rec["layer"]), str(rec["event"]))] = last_token_cpu_float(tensor)
    return out


def compare_block_traces(ref_params: dict, cur_params: dict, threshold: float) -> str | None:
    ref = block_trace_map(ref_params)
    cur = block_trace_map(cur_params)
    event_order = {
        "layer_input": 0,
        "layer_after_input_transforms": 1,
        "attn_input": 2,
        "attn_norm": 3,
        "attn_out": 4,
        "attn_residual": 5,
        "mlp_input": 6,
        "mlp_norm": 7,
        "mlp_out": 8,
        "mlp_residual": 9,
        "layer_output": 10,
    }
    keys = sorted(set(ref) | set(cur), key=lambda k: (k[0], event_order.get(k[1], 999), k[1]))
    first_bad = None
    print("\n--- per-layer block trace comparison ---", flush=True)
    for key in keys:
        a = ref.get(key)
        b = cur.get(key)
        if a is None or b is None:
            print(f"[block] layer={key[0]} event={key[1]} missing_ref={a is None} missing_cur={b is None}")
            continue
        m = compare_tensor(a, b)
        print(
            f"[block] layer={key[0]} event={key[1]} max_abs_diff={m['max_abs_diff']:.8g} "
            f"mean_abs_diff={m['mean_abs_diff']:.8g} cosine={m['cosine']:.8g}",
            flush=True,
        )
        if first_bad is None and m["max_abs_diff"] > threshold:
            first_bad = f"layer={key[0]} event={key[1]}"
    return first_bad


def _flat(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1).float()


def _top_abs_diff_rows(ref: torch.Tensor, cur: torch.Tensor, k: int) -> list[tuple[int, float, float, float]]:
    rf = _flat(ref)
    cf = _flat(cur)
    diff = (cf - rf).abs()
    vals, idxs = torch.topk(diff, k=min(k, diff.numel()))
    return [
        (int(idx), float(rf[idx].item()), float(cf[idx].item()), float(val))
        for idx, val in zip(idxs.tolist(), vals.tolist())
    ]


def _cpu_rmsnorm(module, x: torch.Tensor) -> tuple[torch.Tensor, float]:
    xf = _flat(x)
    denom = torch.sqrt(xf.pow(2).mean() + float(module.rms_norm_eps))
    y = xf / denom
    if not getattr(module, "unweighted", False):
        weight = module.weight.detach().float().cpu().reshape(-1)
        bias = float(getattr(module, "constant_bias", 0.0))
        scale = float(getattr(module, "constant_scale", 1.0))
        if bias == 0.0:
            y = y * weight * scale
        else:
            y = y * (weight + bias) * scale
    return y, float(denom.item())


def summarize_norm_detail(
    model: Model,
    ref_params: dict,
    cur_params: dict,
    *,
    layer: int | None,
    kind: str,
    topk: int,
) -> None:
    if layer is None:
        return

    ref = block_trace_map(ref_params)
    cur = block_trace_map(cur_params)
    input_event = f"{kind}_input"
    norm_event = f"{kind}_norm"
    ref_in = ref.get((layer, input_event))
    cur_in = cur.get((layer, input_event))
    ref_out = ref.get((layer, norm_event))
    cur_out = cur.get((layer, norm_event))
    print(f"\n--- norm detail layer={layer} kind={kind} ---", flush=True)
    if ref_in is None or cur_in is None or ref_out is None or cur_out is None:
        print(
            f"[norm_detail] missing tensors ref_in={ref_in is not None} cur_in={cur_in is not None} "
            f"ref_out={ref_out is not None} cur_out={cur_out is not None}",
            flush=True,
        )
        return

    block = model.modules[model.first_block_idx + layer]
    module = getattr(block, f"{kind}_norm")
    if module is None:
        print(f"[norm_detail] layer={layer} kind={kind} has no norm module", flush=True)
        return

    in_metrics = compare_tensor(ref_in, cur_in)
    out_metrics = compare_tensor(ref_out, cur_out)
    ref_recon, ref_denom = _cpu_rmsnorm(module, ref_in)
    cur_recon, cur_denom = _cpu_rmsnorm(module, cur_in)
    ref_out_flat = _flat(ref_out)
    cur_out_flat = _flat(cur_out)
    ref_recon_metrics = compare_tensor(ref_recon, ref_out_flat)
    cur_recon_metrics = compare_tensor(cur_recon, cur_out_flat)
    max_amp = out_metrics["max_abs_diff"] / max(in_metrics["max_abs_diff"], 1e-12)
    mean_amp = out_metrics["mean_abs_diff"] / max(in_metrics["mean_abs_diff"], 1e-12)

    print(
        f"[norm_detail] input max_abs_diff={in_metrics['max_abs_diff']:.8g} "
        f"mean_abs_diff={in_metrics['mean_abs_diff']:.8g} cosine={in_metrics['cosine']:.8g}",
        flush=True,
    )
    print(
        f"[norm_detail] output max_abs_diff={out_metrics['max_abs_diff']:.8g} "
        f"mean_abs_diff={out_metrics['mean_abs_diff']:.8g} cosine={out_metrics['cosine']:.8g}",
        flush=True,
    )
    print(
        f"[norm_detail] rms_denom_ref={ref_denom:.10g} rms_denom_cur={cur_denom:.10g} "
        f"rms_denom_abs_diff={abs(cur_denom - ref_denom):.8g} "
        f"max_amp={max_amp:.8g} mean_amp={mean_amp:.8g}",
        flush=True,
    )
    print(
        f"[norm_detail] cpu_reconstruct_ref_vs_capture max_abs_diff={ref_recon_metrics['max_abs_diff']:.8g} "
        f"mean_abs_diff={ref_recon_metrics['mean_abs_diff']:.8g} cosine={ref_recon_metrics['cosine']:.8g}",
        flush=True,
    )
    print(
        f"[norm_detail] cpu_reconstruct_cur_vs_capture max_abs_diff={cur_recon_metrics['max_abs_diff']:.8g} "
        f"mean_abs_diff={cur_recon_metrics['mean_abs_diff']:.8g} cosine={cur_recon_metrics['cosine']:.8g}",
        flush=True,
    )
    print(f"[norm_detail] top_input_diffs={_top_abs_diff_rows(ref_in, cur_in, topk)}", flush=True)
    print(f"[norm_detail] top_output_diffs={_top_abs_diff_rows(ref_out, cur_out, topk)}", flush=True)


def compare_records(
    ref: TraceCollector,
    cur: TraceCollector,
    threshold: float,
) -> str | None:
    ref_by_name = ref.by_name()
    cur_by_name = cur.by_name()
    names = []
    for rec in ref.records:
        if rec.name not in names:
            names.append(rec.name)
    for rec in cur.records:
        if rec.name not in names:
            names.append(rec.name)

    first_bad = None
    print("\n--- tensor boundary records ---", flush=True)
    for name in names:
        r = ref_by_name.get(name)
        c = cur_by_name.get(name)
        if r is not None:
            print_record("recompute", r)
        if c is not None:
            print_record("cached", c)
        if not print_record_compare(name, r, c):
            continue
        metrics = compare_tensor(r.tensor, c.tensor)
        if first_bad is None and name.startswith("segment:") and metrics["max_abs_diff"] > threshold:
            first_bad = name
    return first_bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT_3BPW)
    ap.add_argument("--model_label", default="3.0bpw")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="8,8,2,1,1,1,1,1")
    ap.add_argument("--placement_yaml", default=DEFAULT_PLACEMENT_3BPW)
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--prefix_case", default="initial")
    ap.add_argument("--zero_target_cache", action="store_true")
    ap.add_argument("--level", choices=("final", "segment", "layer"), default="segment")
    ap.add_argument("--layer_segment", default=None)
    ap.add_argument("--diff_threshold", type=float, default=1e-3)
    ap.add_argument("--norm_detail_layer", type=int, default=None)
    ap.add_argument("--norm_detail_kind", choices=("attn", "mlp"), default="mlp")
    ap.add_argument("--norm_detail_topk", type=int, default=10)
    ap.add_argument("--force_all_kv_a_reconstruct", action="store_true")
    args = ap.parse_args()

    prefix_case = selected_case(args.prefix_case)

    print("=" * 74)
    print("GLM MTP internal drift probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"label      : {args.model_label}")
    print(f"prefix     : {prefix_case.name}")
    print(f"level      : {args.level}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"reserve    : {args.reserve}")
    print(f"placement  : {args.placement_yaml}")
    print(f"tensor_p   : {args.tensor_p}")
    print(f"zero_cache : {args.zero_target_cache}")
    print(f"all_kv_recon: {args.force_all_kv_a_reconstruct}")
    print("env        : " + " ".join(
        f"{k}={os.environ[k]}" for k in ENV_KEYS_TO_LOG if k in os.environ
    ))

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    ids = add_suffix(input_ids, prefix_case.suffix)
    cache_tokens = max(round_page(ids.shape[1] + 2), round_page(args.max_chunk))
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"prefix toks: {ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")

    cache = make_cache(model, cache_tokens)
    block_table = make_block_table(cache_tokens)

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml or None,
        tensor_p=args.tensor_p,
    )
    print(f"[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")
    if args.force_all_kv_a_reconstruct:
        patched = install_kv_a_reconstruct_all(model)
        print(f"[kv_a_reconstruct_all] patched_layers={patched}", flush=True)
    install_trace_wrappers(model)

    trace_layers = layer_range_for_segment(model, args.layer_segment)
    if args.norm_detail_layer is not None:
        if args.level != "layer":
            raise ValueError("--norm_detail_layer requires --level layer")
        if trace_layers is None:
            trace_layers = {args.norm_detail_layer}
        else:
            trace_layers = set(trace_layers)
            trace_layers.add(args.norm_detail_layer)
    if args.level == "layer" and trace_layers is None:
        trace_layers = set(range(model.config.num_hidden_layers))
        print("[level layer] no --layer_segment supplied; tracing all layers", flush=True)
    elif args.level == "layer":
        print(f"[level layer] tracing layers={min(trace_layers)}..{max(trace_layers)}", flush=True)

    ref_logits, ref_trace, ref_params = run_recompute(
        model,
        ids,
        trace_level=args.level,
        trace_layers=trace_layers,
    )
    cur_logits, cur_trace, cur_params, cache_pos = run_cached(
        model,
        cache,
        block_table,
        ids,
        args.max_chunk,
        args.zero_target_cache,
        trace_level=args.level,
        trace_layers=trace_layers,
    )
    print(f"[cached] cache_pos={cache_pos}", flush=True)

    print("\n--- final logits ---", flush=True)
    print_logits_compare(ref_logits, cur_logits, prefix_case)

    first_bad_segment = None
    if args.level in {"segment", "layer"}:
        first_bad_segment = compare_records(ref_trace, cur_trace, args.diff_threshold)
        if first_bad_segment:
            print(f"[summary] first_divergent_segment={first_bad_segment}", flush=True)
        else:
            print("[summary] no segment hidden/logit boundary exceeded threshold", flush=True)

    if args.level == "layer":
        first_bad_layer = compare_block_traces(ref_params, cur_params, args.diff_threshold)
        if first_bad_layer:
            print(f"[summary] first_divergent_layer_boundary={first_bad_layer}", flush=True)
        else:
            print("[summary] no traced layer boundary exceeded threshold", flush=True)
        summarize_norm_detail(
            model,
            ref_params,
            cur_params,
            layer=args.norm_detail_layer,
            kind=args.norm_detail_kind,
            topk=args.norm_detail_topk,
        )


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
