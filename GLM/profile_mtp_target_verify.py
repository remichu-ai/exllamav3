#!/usr/bin/env python
"""
GLM-5.2 generic-MTP target-verify region profiler.

This is a narrow diagnostic for the experimental path:

  GLM_MTP_GENERIC_VERIFY=1 GLM_TARGET_VERIFY_FUSED=1

It runs a tiny MTP generation job and records existing CUDA-event regions only
while the target model is executing a `glm_target_verify && seqlen > 1` forward.
Production behavior is unchanged; the script patches only the loaded model
instance in this process.
"""
from __future__ import annotations

import argparse
import os
import time

# Must be set before importing modules that read _REGION_TIMING.
os.environ.setdefault("GLM_PROFILE_REGIONS", "1")
os.environ.setdefault("GLM_MTP_GENERIC_VERIFY", "1")
os.environ.setdefault("GLM_TARGET_VERIFY_FUSED", "1")

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules import _region_profiler as _rp
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)

_NATURAL_TEXT_CACHE: str | None = None


def _load_natural_corpus() -> str:
    """Load WikiText-2 test prose from the local HuggingFace cache."""
    global _NATURAL_TEXT_CACHE
    if _NATURAL_TEXT_CACHE is not None:
        return _NATURAL_TEXT_CACHE
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    _NATURAL_TEXT_CACHE = "\n\n".join(t for t in ds["text"] if t.strip())
    return _NATURAL_TEXT_CACHE


REGION_ORDER = [
    "tv_model_forward",
    "tv_lat_proj",
    "tv_idx",
    "tv_attn",
    "tv_vdec",
    "tv_oproj",
    "lat_proj",
    "lat_cache",
    "pf_idx",
    "pf_attn_tv_paged",
    "pf_attn_tv_fused",
    "pf_attn",
    "pf_vdec",
    "pf_oproj",
    "tb_mlp_norm",
    "tb_mlp",
    "tb_moe_route",
    "tb_moe_experts",
    "tb_moe_shared",
    "tb_forward",
]

LAYER_REGIONS = {
    "tv_lat_proj",
    "tv_idx",
    "tv_attn",
    "tv_vdec",
    "tv_oproj",
    "lat_proj",
    "lat_cache",
    "pf_idx",
    "pf_attn_tv_paged",
    "pf_attn_tv_fused",
    "pf_attn",
    "pf_vdec",
    "pf_oproj",
    "tb_mlp_norm",
    "tb_mlp",
    "tb_moe_route",
    "tb_moe_experts",
    "tb_moe_shared",
    "tb_forward",
}


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def build_input_ids(
    tokenizer: Tokenizer,
    model: Model,
    target_len: int,
    natural_text: bool = False,
) -> torch.Tensor:
    if natural_text:
        corpus = _load_natural_corpus()
        ids_corpus = tokenizer.encode(corpus, encode_special_tokens=True)[0]
        if ids_corpus.numel() >= target_len:
            return ids_corpus[:target_len].unsqueeze(0).contiguous()
        need = target_len - ids_corpus.numel()
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        ext = pad.repeat(1 + need // pad.numel())[:need]
        return torch.cat([ids_corpus, ext]).unsqueeze(0).contiguous()

    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same "
        "style.\n\n" + body,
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


def sm120(dev: torch.device) -> bool:
    if dev is None or dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def set_sparse_config(mlas: list[MLA], sparse: bool) -> None:
    os.environ["GLM_DSA_SPARSE"] = "1" if sparse else "0"
    extend_on = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for m in mlas:
        m._b12x_latent_wanted = bool(sparse) and sm120(m.device)
        m._b12x_extend_wanted = bool(sparse) and extend_on and sm120(m.device)


def max_repeat_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for token_id in ids:
        cur = cur + 1 if token_id == last else 1
        best = max(best, cur)
        last = token_id
    return best


def install_target_verify_profiler(model: Model) -> dict:
    state = {"windows": 0, "shapes": []}
    orig_forward = model.forward

    def profiled_forward(input_ids: torch.Tensor, params: dict | None = None):
        params = params or {}
        is_target_verify = (
            (
                params.get("glm_forward_mode") == "target_verify"
                or bool(params.get("glm_target_verify", False))
            )
            and input_ids.shape[-1] > 1
        )
        if not is_target_verify:
            return orig_forward(input_ids=input_ids, params=params)

        state["windows"] += 1
        state["shapes"].append((
            int(input_ids.shape[0]),
            int(input_ids.shape[-1]),
            int(params.get("glm_verify_num_tokens", params.get("glm_target_verify_num_tokens", input_ids.shape[-1]))),
            [int(x) for x in params.get("cache_seqlens", torch.empty(0, dtype=torch.int32)).cpu().tolist()],
        ))
        _rp._REGION_RECORDING = True
        try:
            with _rp._region("tv_model_forward"):
                return orig_forward(input_ids=input_ids, params=params)
        finally:
            _rp._REGION_RECORDING = False

    model.forward = profiled_forward
    state["restore"] = lambda: setattr(model, "forward", orig_forward)
    return state


def summarize_events() -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    for name, entries in _rp._REGION_EVENTS.items():
        total_ms = 0.0
        for entry in entries:
            total_ms += entry[0].elapsed_time(entry[1])
        out[name] = (total_ms, len(entries))
    return out


def summarize_per_device(region_name: str) -> tuple[dict[int, float], dict[int, int]]:
    dev_ms: dict[int, float] = {}
    dev_count: dict[int, int] = {}
    for entry in _rp._REGION_EVENTS.get(region_name, []):
        extra = entry[2] if len(entry) > 2 else {}
        dev = int(extra.get("dev", -1))
        ms = entry[0].elapsed_time(entry[1])
        dev_ms[dev] = dev_ms.get(dev, 0.0) + ms
        dev_count[dev] = dev_count.get(dev, 0) + 1
    return dev_ms, dev_count


def print_region_report(summary: dict[str, tuple[float, int]], windows: int, n_layers: int) -> None:
    print("\n=== target-verify region profile ===")
    print(f"windows={windows}  layers={n_layers}")
    print(
        f"{'region':<20}{'count':>8}{'total_ms':>12}"
        f"{'ms/window':>12}{'us/layer/window':>18}"
    )
    ordered = [name for name in REGION_ORDER if name in summary]
    ordered += sorted(name for name in summary if name not in set(ordered))
    for name in ordered:
        total_ms, count = summary[name]
        ms_per_window = total_ms / windows if windows else float("nan")
        if name in LAYER_REGIONS and windows and n_layers:
            us_per_layer_window = total_ms * 1000.0 / (windows * n_layers)
            layer_s = f"{us_per_layer_window:18.1f}"
        else:
            layer_s = f"{'-':>18}"
        print(f"{name:<20}{count:>8}{total_ms:>12.3f}{ms_per_window:>12.3f}{layer_s}")

    if "tv_model_forward" in summary and windows:
        tv_ms = summary["tv_model_forward"][0] / windows
        verdict = "PASS" if tv_ms <= 100.0 else "FAIL"
        print(
            f"\n=== verifier speed gate: {verdict} ===\n"
            f"whole target-verify window = {tv_ms:.3f} ms/window; "
            "hard gate <= 100 ms/window, target <= 60 ms/window"
        )

    dev_ms, dev_count = summarize_per_device("tb_forward")
    if dev_ms:
        total = sum(dev_ms.values()) or 1.0
        print("\n=== tb_forward by CUDA device ===")
        print(f"{'device':>8}{'count':>8}{'ms':>12}{'pct':>8}{'ms/call':>10}")
        for dev in sorted(dev_ms):
            ms = dev_ms[dev]
            count = dev_count[dev]
            print(f"{'cuda:'+str(dev):>8}{count:>8}{ms:>12.1f}{ms / total * 100:>7.1f}%{ms / count:>10.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--mtp_model_dir", type=str, default=None,
                    help="Optional model directory containing the MTP component.")
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--n_warm", type=int, default=3)
    ap.add_argument("--n_meas", type=int, default=6)
    ap.add_argument("--num_draft_tokens", type=int, default=2,
        help=(
            "Verifier depth for this run. Run once with 2 and once with 3 "
            "for the handover D2/D3 gate."
        ),
    )
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--natural_text", action="store_true",
                    help="Use WikiText-2 test prose instead of repeated padding text.")
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    # Keep a couple of spare pages beyond the generated tokens. The generator
    # may allocate a page-aligned request window around a page-aligned prompt.
    cache_size = round_page(args.length + args.n_warm + args.n_meas + args.num_draft_tokens + PAGE * 2)

    print("=" * 80)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} ({props.total_memory / 1e9:.1f} GB)")
    print(f"length={args.length}  n_warm/n_meas={args.n_warm}/{args.n_meas}  depth={args.num_draft_tokens}  natural_text={args.natural_text}")
    print(f"cache_size={cache_size}  max_chunk={args.max_chunk}")
    print(f"reserve={reserve_per_device}  placement_yaml={args.placement_yaml}  tensor_p={args.tensor_p}")
    print(
        "env: "
        f"GLM_PROFILE_REGIONS={os.environ.get('GLM_PROFILE_REGIONS')} "
        f"GLM_MTP_GENERIC_VERIFY={os.environ.get('GLM_MTP_GENERIC_VERIFY')} "
        f"GLM_TARGET_VERIFY_FUSED={os.environ.get('GLM_TARGET_VERIFY_FUSED')} "
        f"GLM_TARGET_VERIFY_FUSED_GATHER={os.environ.get('GLM_TARGET_VERIFY_FUSED_GATHER', '0')}"
    )
    print("=" * 80)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)

    t0 = time.time()
    if args.placement_yaml:
        model.load(
            progressbar=True,
            autosplit_no_forward=True,
            reserve_per_device=reserve_per_device,
            segment_topology_yaml=args.placement_yaml,
            tensor_p=args.tensor_p,
        )
    else:
        model.load(progressbar=True, autosplit_no_forward=True, reserve_per_device=reserve_per_device)
    print(f"\n[load] target in {time.time() - t0:.1f}s; devices={model.active_devices}")

    draft_config = Config.from_directory(args.mtp_model_dir) \
        if args.mtp_model_dir else config
    if "mtp" not in draft_config.model_classes:
        raise RuntimeError("Model config does not expose an MTP component")
    draft_model = Model.from_config(draft_config, component="mtp")
    draft_cache = Cache(draft_model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    draft_model.load(device=torch.device("cuda:0"), progressbar=True)
    print(
        f"[load] draft MTP head from {args.mtp_model_dir or args.model_dir} "
        f"in {time.time() - t0:.1f}s on cuda:0"
    )

    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    set_sparse_config(mlas, True)
    print(f"[mla] layers={len(mlas)} b12x_capable={sum(m._b12x_latent_wanted for m in mlas)}")

    input_ids = build_input_ids(tokenizer, model, args.length, natural_text=args.natural_text)
    print(f"[prompt] {input_ids.shape[1]} tokens ({'WikiText-2 natural prose' if args.natural_text else 'padded repeat'})")

    for key in list(_rp._REGION_EVENTS):
        del _rp._REGION_EVENTS[key]
    profile_state = install_target_verify_profiler(model)

    total_new = args.n_warm + args.n_meas
    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=args.num_draft_tokens,
    )
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen.enqueue(job)

    timed = []
    gen_ids: list[int] = []
    n_decoded = 0
    eos_result = None
    t0 = time.perf_counter()
    try:
        while gen.num_remaining_jobs():
            it0 = time.perf_counter()
            results = gen.iterate()
            dt = time.perf_counter() - it0
            for result in results:
                if result.get("stage") != "streaming":
                    continue
                ids = result.get("token_ids")
                if ids is not None:
                    k = ids.shape[-1]
                    prev_decoded = n_decoded
                    gen_ids.extend(ids.reshape(-1).tolist())
                    n_decoded += k
                    if prev_decoded >= args.n_warm:
                        timed.extend([dt / k] * k)
                if result.get("eos"):
                    eos_result = result
                    break
    finally:
        profile_state["restore"]()
        _rp._REGION_RECORDING = False

    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    mean_dt = sum(timed) / len(timed) if timed else float("nan")
    decode_toks = 1.0 / mean_dt if mean_dt == mean_dt and mean_dt > 0 else float("nan")
    ttft = eos_result.get("time_prefill") if eos_result else None
    prefill_toks = args.length / ttft if ttft and ttft > 0 else float("nan")
    accepted = int(eos_result.get("accepted_draft_tokens", 0)) if eos_result else 0
    rejected = int(eos_result.get("rejected_draft_tokens", 0)) if eos_result else 0
    total_draft = accepted + rejected
    acc_rate = accepted / total_draft if total_draft else 0.0
    gen_text = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long)) if gen_ids else ""
    gen_text = gen_text.replace("\n", "\\n")[:160]

    print("\n=== generation summary ===")
    print(
        f"prefill={prefill_toks:.1f} tok/s "
        f"(TTFT={ttft * 1000.0 if ttft else float('nan'):.0f} ms)  "
        f"decode={decode_toks:.3f} tok/s  n_timed={len(timed)}  wall={wall:.1f}s"
    )
    print(f"mtp: accepted={accepted} rejected={rejected} acc_rate={acc_rate:.3f}")
    print(
        f"gen: tokens={len(gen_ids)} unique={len(set(gen_ids))} "
        f"max_run={max_repeat_run(gen_ids)} text={gen_text!r}"
    )
    print(f"target_verify_shapes={profile_state['shapes']}")

    summary = summarize_events()
    print_region_report(summary, int(profile_state["windows"]), len(mlas))

    try:
        for module in model.modules:
            module.unload()
        for module in draft_model.modules:
            module.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
