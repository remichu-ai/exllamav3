#!/usr/bin/env python3
"""Build and validate the compact GLM-5.2 DSpark output-head fixture."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from exllamav3.architecture.dspark import DSparkConfig
from exllamav3.modules.arch_specific.dspark import DSparkOutputHead


EXPECTED_MODEL_REVISION = "a278cc09c65def2b23cabb6d2273d911a811135e"
EXPECTED_MODEL_SHA256 = "f37949296ef25ea6549dbb81d3d3f4f5084a70358d26bd16a10ef42fa328311c"
EXPECTED_SPECULATORS_COMMIT = "6030a44f2f25c53c031d82caa46631311c1a920a"
EXPECTED_VLLM_COMMIT = "bec0a4ede621bc9f1ec7be39b79ed2e286da4ca1"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark",
    )
    parser.add_argument(
        "--speculators",
        default="/tmp/speculators-dspark-reference",
    )
    parser.add_argument(
        "--vllm",
        default="/mnt/nvme2n1/gallama2/minimaxm3/vllm",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--anchor-token-id", type=int, default=12345)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--output",
        default="tests/fixtures/dspark_glm52_output_head_reference.json",
    )
    parser.add_argument("--write-fixture", action="store_true")
    parser.add_argument("--skip-model-sha256", action="store_true")
    return parser.parse_args()


def git_rev(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def deterministic_hidden(
    hidden_size: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    # Integer-derived values avoid RNG/version drift while covering a realistic
    # normalized activation range. The anchor row is retained in the fixture
    # even though DSpark samples only rows 1..block_size-1.
    index = torch.arange(block_size * hidden_size, dtype=torch.int64)
    hidden = (((index * 17 + 23) % 257) - 128).float() / 64.0
    return hidden.view(1, block_size, hidden_size).to(torch.bfloat16).to(device)


def load_tensor(path: Path, key: str, device: torch.device) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).to(device)


def official_reference(
    model_file: Path,
    speculators_dir: Path,
    config: DSparkConfig,
    hidden: torch.Tensor,
    anchor_token_id: int,
):
    definitions_path = (
        speculators_dir
        / "src/speculators/models/dspark/model_definitions.py"
    )
    spec = importlib.util.spec_from_file_location(
        "pinned_speculators_dspark_model_definitions",
        definitions_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pinned DSpark definitions: {definitions_path}")
    definitions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(definitions)
    ConfidenceHead = definitions.ConfidenceHead
    MarkovHead = definitions.MarkovHead

    hidden_size = hidden.shape[-1]
    vocab_size = config.vocab_size
    markov_rank = config.markov_rank
    device = hidden.device

    with torch.device("meta"):
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        markov_head = MarkovHead(
            verifier_vocab_size=vocab_size,
            draft_vocab_size=vocab_size,
            markov_rank=markov_rank,
            hidden_size=hidden_size,
            head_type="vanilla",
        )
        confidence_head = ConfidenceHead(hidden_size + markov_rank)

    lm_head.weight = nn.Parameter(
        load_tensor(model_file, "lm_head.weight", device),
        requires_grad=False,
    )
    markov_head.markov_w1.weight = nn.Parameter(
        load_tensor(model_file, "markov_head.markov_w1.weight", device),
        requires_grad=False,
    )
    markov_head.markov_w2.weight = nn.Parameter(
        load_tensor(model_file, "markov_head.markov_w2.weight", device),
        requires_grad=False,
    )
    confidence_head.proj.weight = nn.Parameter(
        load_tensor(model_file, "confidence_head.proj.weight", device),
        requires_grad=False,
    )
    confidence_head.proj.bias = nn.Parameter(
        load_tensor(model_file, "confidence_head.proj.bias", device),
        requires_grad=False,
    )

    proposal_hidden = hidden[:, 1:config.block_size]
    base_logits = lm_head(proposal_hidden)
    prev = torch.tensor([anchor_token_id], dtype=torch.long, device=device)
    proposals = []
    biased_logits = []
    confidence_logits = []
    vllm_style_match = True

    for position in range(config.block_size - 1):
        prev_embed = markov_head.prev_embeddings(prev)
        official_bias = markov_head.block_bias(
            prev_token_ids=prev.view(1, 1),
            hidden_states=proposal_hidden[:, position:position + 1],
            prev_emb=prev_embed.view(1, 1, markov_rank),
        )[:, 0]
        # qwen3_dspark.py exposes these as markov_embed() then markov_bias().
        vllm_style_bias = F.linear(
            F.embedding(prev, markov_head.markov_w1.weight),
            markov_head.markov_w2.weight,
        )
        vllm_style_match &= torch.equal(official_bias, vllm_style_bias)

        logits = base_logits[:, position] + official_bias.to(base_logits.dtype)
        proposal = logits.argmax(dim=-1)
        features = torch.cat(
            [proposal_hidden[:, position], prev_embed.to(proposal_hidden.dtype)],
            dim=-1,
        )
        confidence_logit = confidence_head(
            features.to(confidence_head.proj.weight.dtype)
        ).float()

        proposals.append(proposal)
        biased_logits.append(logits)
        confidence_logits.append(confidence_logit)
        prev = proposal

    debug = {
        "base_logits": base_logits,
        "biased_logits": torch.stack(biased_logits, dim=1),
        "confidence_logits": torch.stack(confidence_logits, dim=1),
    }
    tokens = torch.stack(proposals, dim=1)
    confidence = torch.sigmoid(debug["confidence_logits"])
    return tokens, confidence, debug, vllm_style_match


def topk_rows(logits: torch.Tensor, top_k: int):
    values, indices = logits.float().topk(top_k, dim=-1)
    return [
        {
            "token_ids": indices[0, row].cpu().tolist(),
            "logits": values[0, row].cpu().tolist(),
        }
        for row in range(logits.shape[1])
    ]


def max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.float() - right.float()).abs().max().item())


def main():
    args = parse_args()
    model_dir = Path(args.model).resolve()
    model_file = model_dir / "model.safetensors"
    speculators_dir = Path(args.speculators).resolve()
    vllm_dir = Path(args.vllm).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)

    speculators_commit = git_rev(speculators_dir)
    vllm_commit = git_rev(vllm_dir)
    if speculators_commit != EXPECTED_SPECULATORS_COMMIT:
        raise RuntimeError(f"unexpected Speculators commit: {speculators_commit}")
    if vllm_commit != EXPECTED_VLLM_COMMIT:
        raise RuntimeError(f"unexpected vLLM commit: {vllm_commit}")

    model_sha256 = file_sha256(model_file)
    if not args.skip_model_sha256:
        if model_sha256 != EXPECTED_MODEL_SHA256:
            raise RuntimeError(f"unexpected checkpoint SHA-256: {model_sha256}")
    revision_file = (
        model_dir / ".cache/huggingface/download/model.safetensors.metadata"
    )
    model_revision = (
        revision_file.read_text(encoding="utf-8").splitlines()[0]
        if revision_file.is_file()
        else EXPECTED_MODEL_REVISION
    )

    config = DSparkConfig(str(model_dir))
    hidden = deterministic_hidden(config.hidden_size, config.block_size, device)
    print(
        f"device={device} gpu={torch.cuda.get_device_name(device)} "
        f"hidden_sha256={tensor_sha256(hidden)}",
        flush=True,
    )

    with torch.inference_mode():
        ref_tokens, ref_confidence, ref_debug, vllm_style_match = official_reference(
            model_file,
            speculators_dir,
            config,
            hidden,
            args.anchor_token_id,
        )
    if not vllm_style_match:
        raise AssertionError("official Markov bias differs from the pinned vLLM algebra")
    print(f"official_tokens={ref_tokens.cpu().tolist()}", flush=True)
    print(f"official_confidence={ref_confidence.cpu().tolist()}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    output_head = DSparkOutputHead(
        config=config,
        hidden_size=config.hidden_size,
        vocab_size=config.vocab_size,
        markov_rank=config.markov_rank,
        block_size=config.block_size,
    )
    output_head.load(device)
    with torch.inference_mode():
        exl_result, exl_debug = output_head.sample(
            hidden,
            torch.tensor([args.anchor_token_id], dtype=torch.long),
            return_debug=True,
        )

    parity = {
        "draft_ids_exact": bool(torch.equal(exl_result.tokens, ref_tokens)),
        "base_logits_max_abs": max_abs(exl_debug["base_logits"], ref_debug["base_logits"]),
        "biased_logits_max_abs": max_abs(
            exl_debug["biased_logits"], ref_debug["biased_logits"]
        ),
        "confidence_logits_max_abs": max_abs(
            exl_debug["confidence_logits"], ref_debug["confidence_logits"]
        ),
        "confidence_max_abs": max_abs(exl_result.confidence, ref_confidence),
        "vllm_style_markov_bias_exact": vllm_style_match,
    }
    print(f"parity={json.dumps(parity, sort_keys=True)}", flush=True)
    if not parity["draft_ids_exact"]:
        raise AssertionError(
            f"draft mismatch: ref={ref_tokens.cpu().tolist()} "
            f"exl={exl_result.tokens.cpu().tolist()}"
        )
    if parity["confidence_max_abs"] > 5e-4:
        raise AssertionError(f"confidence parity failed: {parity}")

    hidden_cpu = hidden.cpu()
    fixture = {
        "format_version": 1,
        "description": (
            "Real-weight BF16 DSpark output-head reference for the GLM-5.2 "
            f"{config.block_size - 1}-proposal bonus-anchor recurrence."
        ),
        "source": {
            "model_dir": str(model_dir),
            "revision": model_revision,
            "model_sha256": model_sha256,
            "tensor_dtype": "bfloat16",
        },
        "references": {
            "speculators_commit": speculators_commit,
            "vllm_commit": vllm_commit,
            "exllamav3_base_commit": git_rev(Path(__file__).resolve().parents[1]),
        },
        "input": {
            "anchor_token_id": args.anchor_token_id,
            "block_hidden_shape": list(hidden.shape),
            "block_hidden_dtype": str(hidden.dtype).removeprefix("torch."),
            "block_hidden_formula": (
                f"((((arange({config.block_size}*{config.hidden_size})*17+23)"
                "%257)-128)/64).bfloat16()"
            ),
            "block_hidden_sha256": tensor_sha256(hidden),
            "block_hidden_stats": {
                "min": float(hidden_cpu.float().min().item()),
                "max": float(hidden_cpu.float().max().item()),
                "mean": float(hidden_cpu.float().mean().item()),
            },
        },
        "output": {
            "draft_token_ids": ref_tokens[0].cpu().tolist(),
            "base_topk": topk_rows(ref_debug["base_logits"], args.top_k),
            "biased_topk": topk_rows(ref_debug["biased_logits"], args.top_k),
            "confidence_logits": ref_debug["confidence_logits"][0].cpu().tolist(),
            "confidence": ref_confidence[0].cpu().tolist(),
        },
        "parity": parity,
    }

    if args.write_fixture:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
        print(f"wrote_fixture={output}", flush=True)
    else:
        print(json.dumps(fixture, indent=2), flush=True)


if __name__ == "__main__":
    main()
