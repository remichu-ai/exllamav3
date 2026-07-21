#!/usr/bin/env python3
"""Build a fixed sparse HF-vs-ExLlama GLM mini reference fixture.

This is a stronger follow-up to scalar PPL: it runs the repaired 4-layer
HF-reference mini on fixed token IDs at a selective sparse length, captures DSA
top-k selections for full-indexer layers, then runs ExLlama through the cached
sparse-prefill path on the same IDs and compares:
  - per-layer DSA top-k set overlap for layers 0/1/2
  - final next-token logits summary and top-k logit overlap

The output JSON intentionally stores compact evidence: input IDs, aggregate
metrics, selected top-k row samples, row hashes, and final top logits.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from types import MethodType
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16


DEFAULT_MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx"
DEFAULT_OUT = "GLM/fixtures/glm_sparse_hfref_mini4096_fixture.json"
PAGE = 256


def build_input_ids(tokenizer: Tokenizer, length: int) -> torch.Tensor:
    base = (
        "The quick brown fox jumps over the lazy dog. "
        "Sparse attention should select earlier context consistently. "
    )
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (length + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :length].contiguous().long()


def tensor_hash(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def row_hashes(t: torch.Tensor, rows: list[int], valid_prefix: bool = True) -> dict[str, str]:
    out = {}
    width = t.shape[-1]
    for row in rows:
        n = min(width, row + 1) if valid_prefix else width
        out[str(row)] = tensor_hash(t[row, :n])
    return out


def top_values(logits: torch.Tensor, k: int) -> list[dict[str, float | int]]:
    vals, idx = logits.float().topk(k)
    return [
        {"token": int(i), "logit": float(v)}
        for v, i in zip(vals.tolist(), idx.tolist())
    ]


def logits_metrics(a: torch.Tensor, b: torch.Tensor, topn: int) -> dict[str, Any]:
    a = a.float().cpu()
    b = b.float().cpu()
    diff = (a - b).abs()
    top_a = a.topk(topn).indices
    top_b = b.topk(topn).indices
    overlap = len(set(top_a.tolist()) & set(top_b.tolist()))
    denom = torch.linalg.vector_norm(a - b).item()
    ref = torch.linalg.vector_norm(a).item()
    sqnr = 20.0 * torch.log10(torch.tensor(ref / max(denom, 1e-12))).item()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0).item()),
        "sqnr_db": float(sqnr),
        "top1_agree": bool(int(a.argmax().item()) == int(b.argmax().item())),
        f"top{topn}_overlap": f"{overlap}/{topn}",
        "hf_top": top_values(a, topn),
        "exllama_top": top_values(b, topn),
    }


def topk_overlap_metrics(hf: torch.Tensor, exl: torch.Tensor) -> dict[str, Any]:
    assert hf.shape == exl.shape, (hf.shape, exl.shape)
    rows, width = hf.shape
    total_recall = 0.0
    total_jaccard = 0.0
    exact_rows = 0
    compared = 0
    worst = {"row": -1, "recall": 1.0, "jaccard": 1.0}
    sampled_recalls = {}

    for row in range(rows):
        n = min(width, row + 1)
        hs = set(int(x) for x in hf[row, :n].tolist())
        es = set(int(x) for x in exl[row, :n].tolist())
        inter = len(hs & es)
        union = len(hs | es)
        recall = inter / max(len(hs), 1)
        jaccard = inter / max(union, 1)
        total_recall += recall
        total_jaccard += jaccard
        compared += 1
        if torch.equal(hf[row, :n], exl[row, :n]):
            exact_rows += 1
        if recall < worst["recall"]:
            worst = {"row": row, "recall": recall, "jaccard": jaccard}
        if row in (0, 1, 127, 511, 1023, 2047, 2048, rows - 1):
            sampled_recalls[str(row)] = {"recall": recall, "jaccard": jaccard, "valid_k": n}

    return {
        "rows": rows,
        "width": width,
        "valid_prefix_rule": "score first min(index_topk, position+1) entries per row",
        "mean_recall": total_recall / compared,
        "mean_jaccard": total_jaccard / compared,
        "exact_valid_prefix_rows": f"{exact_rows}/{rows}",
        "worst_row": worst,
        "sampled_rows": sampled_recalls,
    }


@torch.inference_mode()
def run_hf(model_dir: str, input_ids: torch.Tensor, device: str, logits_topn: int):
    from transformers import AutoModelForCausalLM

    captures: dict[int, torch.Tensor] = {}
    print(f"[hf] loading {model_dir} on {device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="eager",
    ).eval()

    for layer_idx, layer in enumerate(model.model.layers):
        indexer = layer.self_attn.indexer
        if indexer is None:
            continue
        original = indexer.forward

        def wrapped(self, *args, _original=original, _layer_idx=layer_idx, **kwargs):
            out = _original(*args, **kwargs)
            captures[_layer_idx] = out[0].detach().cpu().to(torch.int32)
            return out

        indexer.forward = MethodType(wrapped, indexer)

    ids = input_ids.to(device)
    out = model(ids, use_cache=False, logits_to_keep=1)
    logits = out.logits[0, -1].detach().float().cpu()
    print(f"[hf] captured layers: {sorted(captures)} top{logits_topn}={top_values(logits, logits_topn)[:3]}", flush=True)

    del out, ids, model
    torch.cuda.empty_cache()
    gc.collect()
    return captures, logits


def exllama_sparse_env() -> dict[str, str]:
    return {
        "GLM_MLA_MODE": "latent",
        "GLM_MLA_ABSORBED": "0",
        "GLM_DSA_SPARSE": "1",
        "GLM_DSA_PREFILL_SPARSE": "1",
        "GLM_DSA_PREFILL_GATHER": "0",
        "GLM_DSA_GATHER": "0",
        "GLM_MLA_B12X_LATENT": "0",
        "GLM_MLA_B12X_EXTEND": "0",
        "GLM_IDX_DECODE_GRAPH": "0",
        "GLM_IDX_SCORE_KERNEL": "0",
        "GLM_IDX_SCORE_GRAPH": "0",
        "GLM_IDX_PREFILL_SCORE_KERNEL": "0",
        "GLM_IDX_PREFILL_KEY_TILE": "0",
    }


class temporary_env:
    def __init__(self, values: dict[str, str]):
        self.values = values
        self.old: dict[str, str | None] = {}

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.values}
        os.environ.update(self.values)

    def __exit__(self, exc_type, exc, tb):
        for key, value in self.old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@torch.inference_mode()
def run_exllama(
    model_dir: str,
    input_ids: torch.Tensor,
    device: str,
    reserve: float,
    logits_topn: int,
):
    captures: dict[int, torch.Tensor] = {}
    env = exllama_sparse_env()
    print(f"[exllama] loading {model_dir} on {device}", flush=True)
    with temporary_env(env):
        exl_device = torch.device(device)
        config = Config.from_directory(model_dir)
        model = Model.from_config(config)
        cache_tokens = ((input_ids.shape[1] + PAGE - 1) // PAGE) * PAGE
        cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_fp16, max_batch_size=1)

        for module in model.modules:
            attn = getattr(module, "attn", None)
            if attn is None or getattr(attn, "glm_indexer_wq_b", None) is None:
                continue
            original = attn._glm_indexer_forward

            def wrapped(self, *args, _original=original, **kwargs):
                out = _original(*args, **kwargs)
                if out is not None:
                    captures[self.layer_idx] = out.detach().cpu().to(torch.int32)
                return out

            attn._glm_indexer_forward = MethodType(wrapped, attn)

        model.load(
            device=exl_device,
            progressbar=False,
            max_chunk_size=input_ids.shape[1],
            max_output_size=1,
        )

        pages = cache_tokens // PAGE
        params = {
            "attn_mode": "flash_attn",
            "block_table": torch.arange(pages, dtype=torch.int32).view(1, pages),
            "cache": cache,
            "cache_seqlens": torch.tensor([0], dtype=torch.int32),
            "last_tokens_only": 1,
        }
        logits = model.forward(input_ids=input_ids, params=params)[0, -1].detach().float().cpu()
        print(f"[exllama] captured layers: {sorted(captures)} top{logits_topn}={top_values(logits, logits_topn)[:3]}", flush=True)

        try:
            model.unload()
        except Exception:
            pass
        del model, cache, config
        torch.cuda.empty_cache()
        gc.collect()
    return captures, logits, env


def parse_positions(spec: str, length: int) -> list[int]:
    if spec.strip():
        rows = [int(x.strip()) for x in spec.split(",") if x.strip()]
    else:
        rows = [0, 1, 127, 511, 1023, 2047, 2048, length - 1]
    return sorted(set(r for r in rows if 0 <= r < length))


def compact_topk_samples(topk: torch.Tensor, rows: list[int], n_values: int) -> dict[str, list[int]]:
    out = {}
    for row in rows:
        n = min(topk.shape[-1], row + 1, n_values)
        out[str(row)] = [int(x) for x in topk[row, :n].tolist()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=DEFAULT_MODEL)
    ap.add_argument("-L", "--length", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reserve", type=float, default=4.0)
    ap.add_argument("--sample_positions", default="")
    ap.add_argument("--sample_topk_values", type=int, default=32)
    ap.add_argument("--logits_topn", type=int, default=20)
    ap.add_argument("--topk_recall_gate", type=float, default=0.99)
    ap.add_argument("--logit_topn_overlap_gate", type=int, default=10)
    ap.add_argument("-o", "--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    tokenizer = Tokenizer.from_config(Config.from_directory(args.model_dir))
    input_ids = build_input_ids(tokenizer, args.length)
    sample_rows = parse_positions(args.sample_positions, args.length)

    print(f"model={args.model_dir}", flush=True)
    print(f"length={args.length} sample_rows={sample_rows}", flush=True)
    print(f"input sha256={tensor_hash(input_ids)}", flush=True)

    hf_topk, hf_logits = run_hf(args.model_dir, input_ids, args.device, args.logits_topn)
    exl_topk, exl_logits, exl_env = run_exllama(
        args.model_dir, input_ids, args.device, args.reserve, args.logits_topn
    )

    layers = sorted(set(hf_topk) | set(exl_topk))
    layer_metrics = {}
    topk_samples = {}
    all_topk_ok = True
    for layer in layers:
        if layer not in hf_topk or layer not in exl_topk:
            layer_metrics[str(layer)] = {"missing": {"hf": layer not in hf_topk, "exllama": layer not in exl_topk}}
            all_topk_ok = False
            continue
        metrics = topk_overlap_metrics(hf_topk[layer], exl_topk[layer])
        layer_metrics[str(layer)] = metrics
        all_topk_ok = all_topk_ok and metrics["mean_recall"] >= args.topk_recall_gate
        topk_samples[str(layer)] = {
            "hf_row_hashes": row_hashes(hf_topk[layer], sample_rows),
            "exllama_row_hashes": row_hashes(exl_topk[layer], sample_rows),
            "hf_first_values": compact_topk_samples(hf_topk[layer], sample_rows, args.sample_topk_values),
            "exllama_first_values": compact_topk_samples(exl_topk[layer], sample_rows, args.sample_topk_values),
        }

    logit_metrics = logits_metrics(hf_logits, exl_logits, args.logits_topn)
    overlap_text = logit_metrics[f"top{args.logits_topn}_overlap"]
    overlap_n = int(overlap_text.split("/")[0])
    logits_ok = overlap_n >= args.logit_topn_overlap_gate

    result = {
        "model_dir": args.model_dir,
        "length": args.length,
        "device": args.device,
        "input_ids": [int(x) for x in input_ids[0].tolist()],
        "input_sha256": tensor_hash(input_ids),
        "runtime": {
            "hf": {"dtype": "bfloat16", "attn_implementation": "eager", "use_cache": False},
            "exllama": {"cache_tokens": ((args.length + PAGE - 1) // PAGE) * PAGE, "env": exl_env},
        },
        "topk_layer_metrics": layer_metrics,
        "topk_samples": topk_samples,
        "final_logits": logit_metrics,
        "gates": {
            "topk_mean_recall_min": args.topk_recall_gate,
            f"top{args.logits_topn}_logit_overlap_min": args.logit_topn_overlap_gate,
            "topk_pass": all_topk_ok,
            "logits_pass": logits_ok,
            "overall": all_topk_ok and logits_ok,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    print(json.dumps(result["gates"], indent=2), flush=True)

    raise SystemExit(0 if result["gates"]["overall"] else 1)


if __name__ == "__main__":
    main()
