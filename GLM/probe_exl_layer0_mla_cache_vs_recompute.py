#!/usr/bin/env python
"""
Trace ExLlama GLM latent MLA internals for one layer.

The probe compares a fixed full-prefix no-cache forward with a prefill plus
single-token cached decode, focusing on latent projection and paged cache
read/write boundaries.
"""
from __future__ import annotations

import argparse
import os
import time
import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.util.tensor import get_for_device
from GLM.probe_mtp_same_prefix_logits import (
    PREFIX_CASES,
    PrefixCase,
    add_suffix,
    candidate_map,
    topk_pairs,
)
from GLM.probe_mtp_target_recompute_oracle import (
    ENV_KEYS_TO_LOG,
    PROMPT,
    build_input_ids,
    make_block_table,
    make_cache,
    parse_reserve,
    reset_glm_runtime_state,
    round_page,
    zero_cache,
)


DEFAULT_MODEL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"


@dataclass
class TensorRecord:
    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    tensor: torch.Tensor


class TraceCollector:
    def __init__(self) -> None:
        self.active_label: str | None = None
        self.records: dict[str, list[TensorRecord]] = {}
        self.notes: dict[str, list[str]] = {}

    def begin(self, label: str) -> None:
        self.active_label = label
        self.records[label] = []
        self.notes[label] = []

    def end(self) -> None:
        self.active_label = None

    def record(self, name: str, x: torch.Tensor, *, last_only: bool = True) -> None:
        if self.active_label is None:
            return
        y = x.detach()
        if last_only:
            if y.dim() >= 3:
                y = y[:, -1:, ...]
            elif y.dim() == 2:
                y = y[-1:, ...]
        self.records[self.active_label].append(
            TensorRecord(
                name=name,
                shape=tuple(x.shape),
                dtype=str(x.dtype),
                device=str(x.device),
                tensor=y.float().cpu().contiguous(),
            )
        )

    def note(self, text: str) -> None:
        if self.active_label is None:
            return
        self.notes[self.active_label].append(text)

    def latest(self, label: str, name: str) -> TensorRecord | None:
        for rec in reversed(self.records.get(label, [])):
            if rec.name == name:
                return rec
        return None

    def names(self) -> list[str]:
        out: list[str] = []
        for records in self.records.values():
            for rec in records:
                if rec.name not in out:
                    out.append(rec.name)
        return out


def selected_case(raw: str) -> PrefixCase:
    matches = [case for case in PREFIX_CASES if case.name == raw]
    if not matches:
        raise ValueError(f"unknown prefix case {raw!r}; choices={[case.name for case in PREFIX_CASES]}")
    return matches[0]


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    return float(F.cosine_similarity(af, bf, dim=0).item())


def align_last_token(ref: torch.Tensor, cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if ref.numel() == cur.numel():
        return ref, cur
    a = ref
    b = cur
    if a.dim() >= 3 and b.dim() >= 3 and a.shape[0] == b.shape[0] and a.shape[2:] == b.shape[2:]:
        a = a[:, -b.shape[1]:, ...]
    elif a.dim() == 2 and b.dim() == 2 and a.shape[-1] == b.shape[-1]:
        a = a[-b.shape[0]:, ...]
    elif a.shape[-1] == b.shape[-1]:
        b_rows = b.numel() // b.shape[-1]
        a = a.reshape(-1, a.shape[-1])[-b_rows:, :]
        b = b.reshape(-1, b.shape[-1])
    return a, b


def compare_tensor(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float]:
    ref, cur = align_last_token(ref, cur)
    diff = (cur.float() - ref.float()).abs()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "cosine": cosine(ref, cur),
    }


def print_compare(name: str, ref: TensorRecord | None, cur: TensorRecord | None) -> None:
    if ref is None or cur is None:
        print(f"[compare] name={name} missing_ref={ref is None} missing_cur={cur is None}", flush=True)
        return
    metrics = compare_tensor(ref.tensor, cur.tensor)
    print(
        f"[compare] name={name} ref_shape={ref.shape} cur_shape={cur.shape} "
        f"ref_dtype={ref.dtype} cur_dtype={cur.dtype} "
        f"max_abs_diff={metrics['max_abs_diff']:.8g} "
        f"mean_abs_diff={metrics['mean_abs_diff']:.8g} cosine={metrics['cosine']:.8g}",
        flush=True,
    )


def print_logits(label: str, vec: torch.Tensor, case: PrefixCase) -> None:
    top20 = topk_pairs(vec, 20)
    print(f"[{label}] argmax={int(torch.argmax(vec).item())} top20={top20}", flush=True)
    print(f"[{label}] candidate_logits={candidate_map(vec, case.candidates)}", flush=True)


def _tensor_preview(x: torch.Tensor | None) -> str:
    if x is None:
        return "None"
    y = x.detach().cpu()
    flat = y.reshape(-1)
    vals = flat[: min(8, flat.numel())].tolist()
    return f"shape={tuple(x.shape)} dtype={x.dtype} device={x.device} values={vals}"


def record_rope_inputs(collector: TraceCollector, mla, q_rope: torch.Tensor, k_rope: torch.Tensor, params: dict) -> None:
    position_raw = params.get("position", 0)
    if isinstance(position_raw, torch.Tensor):
        position = int(position_raw.detach().cpu().reshape(-1)[0].item())
    else:
        position = int(position_raw)
    positions = get_for_device(params, "positions", mla.device, None)
    position_ids = get_for_device(params, "position_ids", mla.device, None)
    cache_seqlens = get_for_device(params, "cache_seqlens", mla.device, None)

    bsz, qlen = q_rope.shape[0], q_rope.shape[1]
    if positions is not None:
        resolved = torch.arange(qlen, device=mla.device).unsqueeze(0).repeat(bsz, 1)
        resolved = resolved + positions.reshape(-1, 1)
    elif position_ids is not None:
        resolved = position_ids.unsqueeze(0) if position_ids.dim() == 1 else position_ids
    else:
        resolved = torch.arange(position, position + qlen, device=mla.device).unsqueeze(0).repeat(bsz, 1)

    mla.rope.expand_cache(int(resolved.max().item()))
    sin = mla.rope.cached_sin[resolved]
    cos = mla.rope.cached_cos[resolved]

    collector.note(
        "rope_meta "
        f"position={position} qlen={qlen} "
        f"q_rope_dtype={q_rope.dtype} k_rope_dtype={k_rope.dtype} "
        f"positions={_tensor_preview(positions)} "
        f"position_ids={_tensor_preview(position_ids)} "
        f"cache_seqlens={_tensor_preview(cache_seqlens)} "
        f"resolved={_tensor_preview(resolved)} "
        f"sin_dtype={sin.dtype} cos_dtype={cos.dtype}"
    )
    collector.record("rope_position_ids", resolved, last_only=False)
    collector.record("rope_sin", sin)
    collector.record("rope_cos", cos)


def install_mla_trace(
    model: Model,
    layer_idx: int,
    collector: TraceCollector,
    *,
    force_kv_a_reconstruct: bool = False,
    force_o_proj_reconstruct: bool = False,
):
    block = model.modules[model.first_block_idx + layer_idx]
    mla = block.attn

    orig_project = mla._project_latent
    orig_rope = mla._latent_rope
    orig_write = mla._latent_write_paged
    orig_read = mla._latent_read_paged
    orig_attention_out = mla._latent_attention_out
    orig_q_a_forward = mla.q_a_proj.forward
    orig_q_norm_forward = mla.q_a_layernorm.forward
    orig_q_b_forward = mla.q_b_proj.forward
    orig_kv_a_forward = mla.kv_a_proj_with_mqa.forward
    orig_kv_norm_forward = mla.kv_a_layernorm.forward
    orig_o_proj_forward = mla.o_proj.forward

    def traced_project(self, x, params):
        collector.record("layer_input", x)
        q_nope_abs, q_rope, c_kv, k_rope, q_resid = orig_project(x, params)
        collector.record("q_nope_abs", q_nope_abs)
        collector.record("q_rope_pre", q_rope)
        collector.record("c_kv", c_kv, last_only=False)
        collector.record("k_rope_pre", k_rope)
        collector.record("q_resid", q_resid)
        self._glm_mla_trace_last_c_kv = c_kv.detach()
        return q_nope_abs, q_rope, c_kv, k_rope, q_resid

    def traced_q_a_forward(_linear_self, x, params):
        out = orig_q_a_forward(x, params)
        collector.record("q_a_proj", out, last_only=False)
        return out

    def traced_q_norm_forward(_norm_self, x, params, out_dtype=None):
        collector.record("q_norm_input", x, last_only=False)
        out = orig_q_norm_forward(x, params, out_dtype=out_dtype)
        collector.record("q_norm_output", out, last_only=False)
        return out

    def traced_q_b_forward(_linear_self, x, params):
        out = orig_q_b_forward(x, params)
        unpadded = out[..., : mla.q_b_proj.out_features_unpadded]
        q = unpadded.view(unpadded.shape[0], unpadded.shape[1], mla.num_heads, mla.qk_head_dim)
        q_nope = q[..., : mla.qk_nope_head_dim]
        q_rope = q[..., mla.qk_nope_head_dim :]
        collector.record("q_b_proj_raw_padded", out, last_only=False)
        collector.record("q_b_proj_unpadded", unpadded, last_only=False)
        collector.record("q_nope_pre_abs", q_nope, last_only=False)
        collector.record("q_rope_from_q_b", q_rope, last_only=False)
        return out

    def traced_kv_a_forward(_linear_self, x, params):
        call_params = dict(params) if force_kv_a_reconstruct else params
        if force_kv_a_reconstruct:
            call_params["reconstruct"] = True
        out = orig_kv_a_forward(x, call_params)
        unpadded = out[..., : mla.kv_a_proj_with_mqa.out_features_unpadded]
        c_pre, k_raw = unpadded.split([mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)
        collector.record("kv_a_proj_raw_padded", out, last_only=False)
        collector.record("kv_a_proj_unpadded", unpadded, last_only=False)
        collector.record("c_kv_pre_norm", c_pre, last_only=False)
        collector.record("k_rope_from_kv_a", k_raw)
        return out

    def traced_kv_norm_forward(_norm_self, x, params, out_dtype=None):
        collector.record("kv_norm_input", x, last_only=False)
        out = orig_kv_norm_forward(x, params, out_dtype=out_dtype)
        collector.record("kv_norm_output", out, last_only=False)
        return out

    def traced_rope(self, q_nope_abs, q_rope, k_rope, params):
        record_rope_inputs(collector, self, q_rope, k_rope, params)
        Q, k_rope_out = orig_rope(q_nope_abs, q_rope, k_rope, params)
        collector.record("Q", Q)
        collector.record("k_rope_post", k_rope_out, last_only=False)
        c_kv = getattr(self, "_glm_mla_trace_last_c_kv", None)
        if c_kv is not None and c_kv.shape[1] == k_rope_out.shape[1]:
            latent_fresh = torch.cat([c_kv, k_rope_out], dim=-1).squeeze(0)
            collector.record("latent_fresh_float", latent_fresh, last_only=False)
            collector.record("latent_fresh_half", latent_fresh.half(), last_only=False)
        return Q, k_rope_out

    def traced_write(self, k_cache, latent_new, cs, seqlen, block_table, block_table_cpu=None):
        collector.record("latent_write", latent_new, last_only=False)
        collector.record("latent_write_last", latent_new)
        return orig_write(k_cache, latent_new, cs, seqlen, block_table, block_table_cpu=block_table_cpu)

    def traced_read(self, k_cache, L, block_table):
        latent = orig_read(k_cache, L, block_table)
        collector.record("latent_read", latent, last_only=False)
        collector.record("latent_read_last", latent)
        return latent

    def traced_attention_out(self, attn, V, seqlen):
        collector.record("attn", attn)
        collector.record("V", V, last_only=False)
        PV = torch.matmul(attn, V)
        out_h = torch.einsum("hsd,hed->hse", PV, self.wv_b.float())
        out = out_h.permute(1, 0, 2).contiguous().reshape(seqlen, self.num_heads * self.v_head_dim)
        out = out.unsqueeze(0).half()
        collector.record("PV", PV)
        collector.record("out_h", out_h)
        collector.record("pre_o_proj", out)
        return orig_attention_out(attn, V, seqlen)

    def traced_o_proj_forward(_linear_self, x, params):
        collector.record("o_proj_input", x, last_only=False)
        call_params = dict(params) if force_o_proj_reconstruct else params
        if force_o_proj_reconstruct:
            call_params["reconstruct"] = True
        out = orig_o_proj_forward(x, call_params)
        collector.record("o_proj_output", out, last_only=False)
        return out

    mla._project_latent = types.MethodType(traced_project, mla)
    mla._latent_rope = types.MethodType(traced_rope, mla)
    mla._latent_write_paged = types.MethodType(traced_write, mla)
    mla._latent_read_paged = types.MethodType(traced_read, mla)
    mla._latent_attention_out = types.MethodType(traced_attention_out, mla)
    mla.q_a_proj.forward = types.MethodType(traced_q_a_forward, mla.q_a_proj)
    mla.q_a_layernorm.forward = types.MethodType(traced_q_norm_forward, mla.q_a_layernorm)
    mla.q_b_proj.forward = types.MethodType(traced_q_b_forward, mla.q_b_proj)
    mla.kv_a_proj_with_mqa.forward = types.MethodType(traced_kv_a_forward, mla.kv_a_proj_with_mqa)
    mla.kv_a_layernorm.forward = types.MethodType(traced_kv_norm_forward, mla.kv_a_layernorm)
    mla.o_proj.forward = types.MethodType(traced_o_proj_forward, mla.o_proj)
    return mla


def install_kv_a_reconstruct_all(model: Model, *, skip_layer_idx: int | None = None) -> int:
    patched = 0

    def make_forced(orig_forward):
        def forced_kv_a_forward(_linear_self, x, params):
            call_params = dict(params)
            call_params["reconstruct"] = True
            return orig_forward(x, call_params)
        return forced_kv_a_forward

    for module in model.modules:
        layer_idx = getattr(module, "layer_idx", None)
        if skip_layer_idx is not None and layer_idx == skip_layer_idx:
            continue
        attn = getattr(module, "attn", None)
        linear = getattr(attn, "kv_a_proj_with_mqa", None)
        if linear is None:
            continue
        orig_forward = linear.forward
        linear.forward = types.MethodType(make_forced(orig_forward), linear)
        patched += 1
    return patched


def reconstruct_dense_attention(model: Model, layer_idx: int, collector: TraceCollector, label: str) -> None:
    block = model.modules[model.first_block_idx + layer_idx]
    mla = block.attn
    q_rec = collector.latest(label, "Q")
    latent_rec = collector.latest(label, "latent_read") or collector.latest(label, "latent_fresh_float")
    if q_rec is None or latent_rec is None:
        return
    Q = q_rec.tensor.to(mla.device)
    latent = latent_rec.tensor.to(mla.device)
    if Q.dim() == 4:
        Qh = Q.squeeze(0)
    else:
        Qh = Q
    if Qh.shape[1] != 1:
        Qh = Qh[:, -1:, :]
    V = latent[:, : mla.kv_lora_rank]
    scores = torch.matmul(Qh.float(), latent.float().t()) * mla.sm_scale
    attn = torch.softmax(scores, dim=-1)
    PV = torch.matmul(attn, V.float())
    out_h = torch.einsum("hsd,hed->hse", PV, mla.wv_b.float())
    out = out_h.permute(1, 0, 2).contiguous().reshape(1, mla.num_heads * mla.v_head_dim)
    collector.record(f"{label}.recon_scores", scores, last_only=False)
    collector.record(f"{label}.recon_attn", attn, last_only=False)
    collector.record(f"{label}.recon_PV", PV, last_only=False)
    collector.record(f"{label}.recon_out_h", out_h, last_only=False)
    collector.record(f"{label}.recon_pre_o_proj", out.unsqueeze(0).half(), last_only=False)


def make_params(
    mode: str,
    cache: Cache | None = None,
    block_table: torch.Tensor | None = None,
    cache_pos: int = 0,
    *,
    reconstruct: bool = False,
    target_verify: bool = False,
) -> dict:
    params = {
        "attn_mode": mode,
        "last_tokens_only": 1,
    }
    if reconstruct:
        params["reconstruct"] = True
    if target_verify:
        params["glm_target_verify"] = True
    if cache is not None and block_table is not None:
        params.update({
            "cache": cache,
            "block_table": block_table,
            "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
        })
    apply_minimax_m3_env_params(params)
    return params


@torch.inference_mode()
def prefill_prefix_probe(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
    *,
    reconstruct: bool = False,
    target_verify: bool = False,
) -> int:
    prefix_len = input_ids.shape[1] - 1
    for start in range(0, prefix_len, max_chunk):
        end = min(start + max_chunk, prefix_len)
        params = make_params(
            "flash_attn",
            cache,
            block_table,
            start,
            reconstruct=reconstruct,
            target_verify=target_verify,
        )
        model.prefill(input_ids[:, start:end].contiguous(), params)
    return prefix_len


@torch.inference_mode()
def run_recompute(
    model: Model,
    ids: torch.Tensor,
    collector: TraceCollector,
    *,
    reconstruct: bool = False,
    target_verify: bool = False,
) -> torch.Tensor:
    reset_glm_runtime_state(model)
    collector.begin("recompute")
    logits = model.forward(ids, make_params("flash_attn_nc", reconstruct=reconstruct, target_verify=target_verify))
    collector.end()
    return logits[0, -1, :].detach().float().cpu()


@torch.inference_mode()
def run_cached(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    ids: torch.Tensor,
    max_chunk: int,
    collector: TraceCollector,
    zero_target_cache: bool,
    reconstruct: bool = False,
    target_verify: bool = False,
) -> tuple[torch.Tensor, int]:
    reset_glm_runtime_state(model)
    if zero_target_cache:
        zero_cache(cache)
    cache_pos = prefill_prefix_probe(
        model,
        cache,
        block_table,
        ids,
        max_chunk,
        reconstruct=reconstruct,
        target_verify=target_verify,
    )
    token = torch.tensor([[int(ids[0, -1].item())]], dtype=torch.long)
    collector.begin("cached")
    logits = model.forward(
        token,
        make_params("flash_attn", cache, block_table, cache_pos, reconstruct=reconstruct, target_verify=target_verify),
    )
    collector.end()
    return logits[0, -1, :].detach().float().cpu(), cache_pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--prefix_case", default="initial")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", default="4")
    ap.add_argument("--placement_yaml", default="")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--zero_target_cache", action="store_true")
    ap.add_argument("--force_kv_a_reconstruct", action="store_true")
    ap.add_argument("--force_all_kv_a_reconstruct", action="store_true")
    ap.add_argument("--force_o_proj_reconstruct", action="store_true")
    ap.add_argument("--force_global_reconstruct", action="store_true")
    ap.add_argument("--target_verify", action="store_true")
    args = ap.parse_args()

    case = selected_case(args.prefix_case)
    print("=" * 74)
    print("GLM ExLlama layer MLA cache-vs-recompute probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"prefix     : {case.name}")
    print(f"layer      : {args.layer}")
    print(f"max_chunk  : {args.max_chunk}")
    print(f"reserve    : {args.reserve}")
    print(f"placement  : {args.placement_yaml}")
    print(f"kv_a_recon : {args.force_kv_a_reconstruct}")
    print(f"all_kv_recon: {args.force_all_kv_a_reconstruct}")
    print(f"o_proj_recon: {args.force_o_proj_reconstruct}")
    print(f"global_recon: {args.force_global_reconstruct}")
    print(f"target_verify: {args.target_verify}")
    print("env        : " + " ".join(
        f"{key}={os.environ[key]}" for key in ENV_KEYS_TO_LOG if key in os.environ
    ))

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    ids = add_suffix(input_ids, case.suffix)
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

    collector = TraceCollector()
    patched = 0
    if args.force_all_kv_a_reconstruct:
        patched = install_kv_a_reconstruct_all(model, skip_layer_idx=args.layer)
        print(f"[kv_a_reconstruct_all] patched_layers={patched}", flush=True)
    install_mla_trace(
        model,
        args.layer,
        collector,
        force_kv_a_reconstruct=args.force_kv_a_reconstruct or args.force_all_kv_a_reconstruct,
        force_o_proj_reconstruct=args.force_o_proj_reconstruct,
    )

    ref_logits = run_recompute(
        model,
        ids,
        collector,
        reconstruct=args.force_global_reconstruct,
        target_verify=args.target_verify,
    )
    cur_logits, cache_pos = run_cached(
        model,
        cache,
        block_table,
        ids,
        args.max_chunk,
        collector,
        args.zero_target_cache,
        reconstruct=args.force_global_reconstruct,
        target_verify=args.target_verify,
    )
    print(f"[cached] cache_pos={cache_pos}", flush=True)
    print_logits("recompute", ref_logits, case)
    print_logits("cached", cur_logits, case)
    print_compare(
        "final_logits",
        TensorRecord("final_logits", tuple(ref_logits.shape), str(ref_logits.dtype), "cpu", ref_logits),
        TensorRecord("final_logits", tuple(cur_logits.shape), str(cur_logits.dtype), "cpu", cur_logits),
    )

    print("\n--- captured RoPE metadata ---", flush=True)
    for label in ("recompute", "cached"):
        for note in collector.notes.get(label, []):
            print(f"[{label}] {note}", flush=True)

    collector.begin("recompute_recon")
    reconstruct_dense_attention(model, args.layer, collector, "recompute")
    collector.end()
    collector.begin("cached_recon")
    reconstruct_dense_attention(model, args.layer, collector, "cached")
    collector.end()

    print("\n--- captured tensor comparisons ---", flush=True)
    for name in collector.names():
        if name.startswith("recompute.") or name.startswith("cached."):
            continue
        print_compare(name, collector.latest("recompute", name), collector.latest("cached", name))

    print("\n--- targeted latent cache comparisons ---", flush=True)
    print_compare(
        "recompute.latent_fresh_half_vs_cached.latent_read",
        collector.latest("recompute", "latent_fresh_half"),
        collector.latest("cached", "latent_read"),
    )
    print_compare(
        "cached.latent_fresh_half_vs_latent_write",
        collector.latest("cached", "latent_fresh_half"),
        collector.latest("cached", "latent_write"),
    )
    print_compare(
        "cached.latent_write_last_vs_read_last",
        collector.latest("cached", "latent_write_last"),
        collector.latest("cached", "latent_read_last"),
    )

    print("\n--- reconstructed dense attention comparisons ---", flush=True)
    for suffix in ("recon_scores", "recon_attn", "recon_PV", "recon_out_h", "recon_pre_o_proj"):
        print_compare(
            suffix,
            collector.latest("recompute_recon", f"recompute.{suffix}"),
            collector.latest("cached_recon", f"cached.{suffix}"),
        )

    print("prefill/decode tok/s: N/A", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
