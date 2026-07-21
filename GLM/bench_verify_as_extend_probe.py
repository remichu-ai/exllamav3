#!/usr/bin/env python
"""
GLM-5.2 "verify as extend" cost probe.

Question this answers: if the MTP target-verify window rode the NORMAL
seqlen>1 sparse extend path (b12x run_unified_prefill on SM120 layers +
torch gather-prefill fallback on the 4090/3090 tail) instead of the
special target-verify path, what would a D2 window (seqlen=3) cost at 16k?

It times, after a real chunked 16k prefill:
  1. baseline single-token decode forwards (the production fast path), and
  2. plain seqlen=S forwards (S in --windows) through the normal extend
     path, with NO target-verify params set,
both with CUDA events around the whole model.forward, plus the per-region
breakdown (GLM_PROFILE_REGIONS=1) for each.

This is a pure cost probe: the S-token windows feed continuation tokens
from the corpus, advance the cache like a real accepted window would, and
do not check output correctness beyond a greedy-decode sanity string.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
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


def _load_natural_corpus() -> str:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(t for t in ds["text"] if t.strip())


def parse_reserve(raw: str):
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def sm120(dev: torch.device) -> bool:
    if dev is None or dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def set_sparse_config(mlas: list[MLA]) -> None:
    os.environ["GLM_DSA_SPARSE"] = "1"
    extend_on = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for m in mlas:
        m._b12x_latent_wanted = sm120(m.device)
        m._b12x_extend_wanted = extend_on and sm120(m.device)


def build_ids(tokenizer: Tokenizer, need_len: int, natural_text: bool) -> torch.Tensor:
    if natural_text:
        corpus = _load_natural_corpus()
        ids = tokenizer.encode(corpus, encode_special_tokens=True)[0]
    else:
        ids = tokenizer.encode(PADDING_TEXT * (need_len // 40 + 8),
                               encode_special_tokens=True)[0]
    if ids.numel() < need_len:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        ext = pad.repeat(1 + (need_len - ids.numel()) // pad.numel())
        ids = torch.cat([ids, ext])
    return ids[:need_len].unsqueeze(0).contiguous()


def make_params(cache: Cache, pos: int, blocks: torch.Tensor,
                tv_window: int = 0) -> dict:
    params = {
        "attn_mode": "flash_attn",
        "block_table": blocks,
        "cache": cache,
        "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
    }
    if tv_window > 1:
        # Attach the generic target-verify contract to this window so the
        # forward runs the exact TV-extend code path the generator uses
        # (GLM_MTP_TV_EXTEND=1 must be set in the env). The model's
        # normalize_glm_target_verify_params fills in verify cache locs /
        # positions from cache_seqlens (identical to the generator's explicit
        # contiguous window) and forces glm_capture_hidden=True.
        params["glm_forward_mode"] = "target_verify"
        params["glm_verify_num_tokens"] = tv_window
    apply_minimax_m3_env_params(params)
    return params


def clear_regions() -> None:
    for key in list(_rp._REGION_EVENTS):
        del _rp._REGION_EVENTS[key]


def region_summary(n_calls: int, label: str) -> None:
    if not _rp._REGION_EVENTS:
        return
    print(f"\n--- region breakdown: {label} (per call, over {n_calls} calls) ---")
    rows = []
    for name, entries in _rp._REGION_EVENTS.items():
        total = sum(e[0].elapsed_time(e[1]) for e in entries)
        rows.append((total / n_calls, name, len(entries)))
    for per_call, name, count in sorted(rows, reverse=True):
        print(f"  {name:<24}{count:>8}{per_call:>12.3f} ms/call")


def timed_forwards(model, feed_list, cache, blocks, pos0, n_warm, label,
                   record_regions=True, tv_params=False):
    """Run len(feed_list) forwards; feed_list[i] is a [1,s] token tensor.
    Returns (per-call ms list for calls >= n_warm, final pos)."""
    pos = pos0
    events = []
    clear_regions()
    for i, feed in enumerate(feed_list):
        if i == n_warm:
            torch.cuda.synchronize()
            if record_regions:
                _rp._REGION_RECORDING = True
        params = make_params(cache, pos, blocks,
                             tv_window=feed.shape[1] if tv_params else 0)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        logits = model.forward(feed, params=params)
        e.record()
        if i >= n_warm:
            events.append((s, e))
        pos += feed.shape[1]
        del logits
    _rp._REGION_RECORDING = False
    torch.cuda.synchronize()
    ms = [s.elapsed_time(e) for s, e in events]
    mean = sum(ms) / len(ms)
    print(f"\n[{label}] n={len(ms)} mean={mean:.2f} ms  min={min(ms):.2f}  "
          f"max={max(ms):.2f}  (all: {' '.join(f'{v:.1f}' for v in ms)})")
    region_summary(len(ms), label)
    return ms, pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--windows", default="3",
                    help="comma-separated extend window sizes, e.g. 2,3,4")
    ap.add_argument("--n_warm", type=int, default=4)
    ap.add_argument("--n_meas", type=int, default=16)
    ap.add_argument("--n_dec_warm", type=int, default=4)
    ap.add_argument("--n_dec_meas", type=int, default=16)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str,
                    default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--natural_text", action="store_true")
    ap.add_argument("--dense_windows", action="store_true",
                    help="After prefill, disable b12x extend + prefill gather so "
                         "the S-token windows run the DENSE causal fallback "
                         "(mirrors dense decode below GLM_DSA_GATHER_MIN_CTX).")
    ap.add_argument("--tv_params", action="store_true",
                    help="Attach the generic target-verify params to each "
                         "S-token window (set GLM_MTP_TV_EXTEND=1 in the env) "
                         "so the windows run the real TV-extend path in this "
                         "tight loop -- isolates TV-param overhead from "
                         "generator/draft-chain effects.")
    args = ap.parse_args()

    windows = [int(x) for x in args.windows.split(",") if x.strip()]
    total_advance = (args.n_dec_warm + args.n_dec_meas) + \
        sum(w * (args.n_warm + args.n_meas) for w in windows)
    cache_size = round_page(args.length + total_advance + PAGE * 2)
    need_ids = args.length + total_advance + 8

    print("=" * 80)
    print(f"model_dir : {args.model_dir}")
    print(f"length={args.length} windows={windows} "
          f"n_warm/n_meas={args.n_warm}/{args.n_meas} cache_size={cache_size}")
    print(f"env: B12X_EXTEND={os.environ.get('GLM_MLA_B12X_EXTEND')} "
          f"DSA_PREFILL_GATHER={os.environ.get('GLM_DSA_PREFILL_GATHER')} "
          f"PROFILE_REGIONS={os.environ.get('GLM_PROFILE_REGIONS')}")
    print("=" * 80, flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml or None,
        tensor_p=args.tensor_p,
    )
    print(f"[load] {time.time() - t0:.1f}s; devices={model.active_devices}")

    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    set_sparse_config(mlas)
    print(f"[mla] layers={len(mlas)} "
          f"b12x_extend={sum(m._b12x_extend_wanted for m in mlas)}")

    ids = build_ids(tokenizer, need_ids, args.natural_text)
    blocks = torch.arange(cache_size // PAGE, dtype=torch.int32).view(1, -1)

    # ---- chunked prefill of the first `length` tokens ----
    t0 = time.time()
    pos = 0
    while pos < args.length:
        end = min(pos + args.max_chunk, args.length)
        params = make_params(cache, pos, blocks)
        model.prefill(ids[:, pos:end], params=params)
        pos = end
    torch.cuda.synchronize()
    print(f"[prefill] {args.length} tokens in {time.time() - t0:.1f}s", flush=True)

    if args.dense_windows:
        os.environ["GLM_DSA_PREFILL_GATHER"] = "0"
        for m in mlas:
            m._b12x_extend_wanted = False
        print("[dense_windows] b12x extend + prefill gather disabled for windows")

    # ---- baseline single-token decode ----
    dec_feeds = [ids[:, pos + i: pos + i + 1]
                 for i in range(args.n_dec_warm + args.n_dec_meas)]
    dec_ms, pos = timed_forwards(
        model, dec_feeds, cache, blocks, pos,
        args.n_dec_warm, "decode seqlen=1")
    dec_mean = sum(dec_ms) / len(dec_ms)

    # ---- plain extend windows ----
    for w in windows:
        feeds = [ids[:, pos + i * w: pos + (i + 1) * w]
                 for i in range(args.n_warm + args.n_meas)]
        win_ms, pos = timed_forwards(
            model, feeds, cache, blocks, pos,
            args.n_warm, f"extend seqlen={w}" + (" +tv_params" if args.tv_params else ""),
            tv_params=args.tv_params)
        win_mean = sum(win_ms) / len(win_ms)
        ratio = win_mean / dec_mean
        # D = w-1 drafts; emitted/window at acceptance a: 1 + sum a^i
        for acc in (0.5, 0.6, 0.7):
            emit = sum(acc ** i for i in range(w))
            eff = emit * 1000.0 / win_mean
            print(f"  [model] S={w} acc={acc:.1f}: emitted/window={emit:.2f} "
                  f"-> {eff:.2f} tok/s vs baseline {1000.0 / dec_mean:.2f} tok/s")
        print(f"  [ratio] extend S={w} / decode = {ratio:.2f}x "
              f"({win_mean:.1f} ms vs {dec_mean:.1f} ms)")

    # sanity: greedy continue a few tokens to confirm cache state is not garbage
    cur = ids[:, pos - 1: pos]
    out_ids = []
    for _ in range(24):
        params = make_params(cache, pos, blocks)
        logits = model.forward(cur, params=params)
        cur = torch.argmax(logits[:, -1, :], dim=-1).view(1, 1).cpu()
        out_ids.append(int(cur))
        pos += 1
    text = tokenizer.decode(torch.tensor(out_ids)).replace("\n", "\\n")
    print(f"\n[sanity gen] {text!r}")

    for module in model.modules:
        module.unload()


if __name__ == "__main__":
    main()
