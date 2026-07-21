#!/usr/bin/env python
"""
GLM-5.2 Step 3 Task 3 — decode tok/s vs context-length benchmark.

Measures steady-state DECODE throughput at target running context lengths for
two latent-path configs, on the real indexer-bearing -idx6.0 quant:

  DENSE  : BF16 latent SDPA over ALL keys        (GLM_DSA_SPARSE=0, b12x off)
  SPARSE : b12x SM120 FP8 over the indexer's     (GLM_DSA_SPARSE=1, b12x on)
            selected top-2048 keys
  HYBRID : b12x sparse prefill/extend + dense BF16 latent decode
            (GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE=1)

The headline Step-3 question: does the sparse path's decode cost STOP GROWING
with context (O(N x 2048)) vs dense's O(N^2)? Beat the ~28 tok/s BF16-dense
baseline, especially at long context (8k/16k/32k).

Method (per target L, per config):
  1. fresh greedy sequence prefilling L tokens (long repeated body);
  2. JIT-warmup decode (excluded from timing) — absorbs the cute-DSL compile +
     lazy b12x/indexer allocation on the first decode;
  3. measure decode of N tokens, recording per-token latency bucketed by the
     running context (~L..L+N). Report mean decode tok/s @ L.

GLM_DSA_SPARSE is read live each forward and _b12x_latent_wanted is a plain
attribute, so both configs run in ONE process (load once) — the dense block
runs first (never touches the b12x buffers), then the sparse block (with its
own warmup so the JIT compile is excluded).

Env: exl_glm (CUDA 13.2 / torch 2.12). SM120 + b12x required.

Run (2x RTX PRO 6000 Blackwell + RTX 5090):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_ABSORBED=0 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
INDEX_TOPK = 2048
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)
CREATIVE_QUESTION = (
    "\n\n### Creative writing task\n"
    "Imagine a city where memories can be bought and sold as currency. "
    "Write a vivid opening scene in which a street musician discovers that "
    "one of her own childhood memories is being auctioned. Focus on sensory "
    "detail, character voice, and emotional tension rather than explaining "
    "the entire world.\n\nOpening scene:\n"
)
CODE_QUESTION = (
    "\n\n### Coding task\n"
    "Write production-quality Python code for an async function "
    "`run_dag(tasks, dependencies, max_concurrency)` that executes a directed "
    "acyclic graph of coroutine factories. Detect cycles before starting, "
    "never exceed the concurrency limit, return results keyed by task name, "
    "and cancel only downstream dependents when a task fails. Include type "
    "hints and concise pytest tests for success, cycle detection, concurrency, "
    "and failure propagation.\n\nImplementation:\n"
)

# Natural-text corpus for acceptance-fair MTP benchmarks. The default padded
# prompt repeats a single short paragraph, which inflates draft acceptance to
# ~1.000 and overstates any MTP speedup. WikiText-2 test is the same corpus
# used by eval/model_diff.py and is cached locally, so loading it is offline.
_NATURAL_TEXT_CACHE: str | None = None
_CODE_TEXT_CACHE: str | None = None


def _load_natural_corpus() -> str:
    """Load the WikiText-2 raw test split as a single string (cached).

    Mirrors eval/model_diff.py's get_dataset_text. Uses the HuggingFace cache;
    no network access is needed if the dataset is already downloaded.
    """
    global _NATURAL_TEXT_CACHE
    if _NATURAL_TEXT_CACHE is not None:
        return _NATURAL_TEXT_CACHE
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    _NATURAL_TEXT_CACHE = "\n\n".join(t for t in ds["text"] if t.strip())
    return _NATURAL_TEXT_CACHE


def _load_code_corpus() -> str:
    """Load a deterministic local Python corpus for code-continuation gates."""
    global _CODE_TEXT_CACHE
    if _CODE_TEXT_CACHE is not None:
        return _CODE_TEXT_CACHE
    repo_root = Path(__file__).resolve().parent.parent
    source_roots = (repo_root / "exllamav3", repo_root / "GLM")
    paths = sorted(
        path
        for root in source_roots
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    chunks = []
    for path in paths:
        relative = path.relative_to(repo_root)
        chunks.append(f"\n# File: {relative}\n{path.read_text(errors='replace')}\n")
    _CODE_TEXT_CACHE = "".join(chunks)
    if not _CODE_TEXT_CACHE:
        raise RuntimeError("No local Python files found for the code-text workload")
    return _CODE_TEXT_CACHE


def build_input_ids(tokenizer, model, target_len: int,
                    natural_text: bool = False,
                    code_text: bool = False,
                    code_task: bool = False,
                    creative_text: bool = False) -> torch.Tensor:
    if creative_text or code_task:
        # Preserve the actual task at the tail of the requested context;
        # ordinary left-to-right truncation would otherwise remove it.
        corpus = _load_code_corpus() if code_task else _load_natural_corpus()
        question = CODE_QUESTION if code_task else CREATIVE_QUESTION
        corpus_ids = tokenizer.encode(
            corpus, encode_special_tokens=True
        )[0]
        question_ids = tokenizer.encode(
            question, encode_special_tokens=True
        )[0]
        if question_ids.numel() >= target_len:
            raise ValueError("Task question does not fit in target context")
        body_len = target_len - question_ids.numel()
        if corpus_ids.numel() < body_len:
            corpus_ids = corpus_ids.repeat(
                1 + body_len // corpus_ids.numel()
            )
        ids = torch.cat([corpus_ids[:body_len], question_ids]).unsqueeze(0)
        return ids.contiguous()
    if natural_text or code_text:
        # Use real prose (WikiText-2 test) as the prompt body so draft
        # acceptance reflects realistic token entropy rather than the
        # near-perfect acceptance of a repeated paragraph.
        corpus = _load_code_corpus() if code_text else _load_natural_corpus()
        ids_corpus = tokenizer.encode(corpus, encode_special_tokens=True)[0]
        if ids_corpus.numel() >= target_len:
            return ids_corpus[:target_len].unsqueeze(0).contiguous()
        # Repeat the selected corpus if it is shorter than the target context.
        need = target_len - ids_corpus.numel()
        ext = ids_corpus.repeat(1 + need // ids_corpus.numel())[:need]
        ids = torch.cat([ids_corpus, ext]).unsqueeze(0)
        return ids.contiguous()
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same "
        "style.\n\n" + body, None)
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def _sm120(dev: torch.device) -> bool:
    """b12x CuTeDSL sparse-MLA kernels are SM120-only (Blackwell/5090). On older
    archs (3090/SM86, 4090/SM89) the latent path falls back to BF16 dense
    chunked latent matmul (still correct everywhere)."""
    if dev is None or dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def hybrid_enabled() -> bool:
    return os.environ.get("GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE", "0") != "0"


def set_config(mlas, sparse: bool):
    os.environ["GLM_DSA_SPARSE"] = "1" if sparse else "0"
    # b12x fused sparse PREFILL (extend) is opt-in via GLM_MLA_B12X_EXTEND; like
    # decode it is SM120-only, and it requires sparse (the extend path runs the
    # DSA indexer with cache_only=False to produce the top-k selection).
    extend_on = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for m in mlas:
        # b12x sparse MLA is SM120-only. In a mixed-GPU split the modules that
        # landed on a 3090/4090 keep _b12x_latent_wanted=False and decode over
        # those layers uses the dense BF16 latent matmul fallback (still correct).
        m._b12x_latent_wanted = bool(sparse) and _sm120(m.device)
        m._b12x_extend_wanted = bool(sparse) and extend_on and _sm120(m.device)


def max_repeat_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for t in ids:
        cur = cur + 1 if t == last else 1
        best = max(best, cur)
        last = t
    return best


def measure(model, tokenizer, cache, mlas, input_ids, n_warm: int, n_meas: int,
            sparse: bool, max_chunk: int, return_logits: bool = False,
            draft_model=None, draft_cache=None, num_draft_tokens=None):
    L = input_ids.shape[1]
    set_config(mlas, sparse)
    # Release reserved-but-unused allocator peaks from prior runs so the packed
    # weight GPUs (esp. GPU0) keep headroom for prefill indexer scoring + caches.
    torch.cuda.empty_cache()
    total_new = n_warm + n_meas

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk,
                    draft_model=draft_model, draft_cache=draft_cache,
                    num_draft_tokens=num_draft_tokens)
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler(),
              return_logits=return_logits)
    gen.enqueue(job)

    timed = []
    gen_ids = []
    n_decoded = 0
    logits_cpu = []
    eos_result = None
    while gen.num_remaining_jobs():
        t0 = time.perf_counter()
        results = gen.iterate()
        dt = time.perf_counter() - t0
        iter_ids = []
        for r in results:
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    iter_ids.extend(ids.reshape(-1).tolist())
                if return_logits and "logits" in r:
                    logits_cpu.append(r["logits"].detach().float().cpu())
                if r.get("eos"):
                    eos_result = r
                    break
        if iter_ids:
            prev_decoded = n_decoded
            gen_ids.extend(iter_ids)
            n_decoded += len(iter_ids)
            if prev_decoded >= n_warm:
                timed.extend([dt / len(iter_ids)] * len(iter_ids))
    mean_dt = sum(timed) / len(timed) if timed else float("nan")
    decode_toks = (1.0 / mean_dt) if mean_dt == mean_dt else float("nan")
    # Prefill: use the job's TTFT (time_prefill = time to first token = pure
    # prefill of the prompt, excludes the b12x first-decode JIT). prefill tok/s
    # = prompt length / TTFT.  TTFT in ms is also returned for the record.
    ttft = eos_result.get("time_prefill") if eos_result else None
    prefill_toks = (L / ttft) if (ttft and ttft > 0) else float("nan")
    ttft_ms = (ttft * 1000.0) if (ttft is not None) else float("nan")
    logits = torch.cat(logits_cpu, dim=1) if logits_cpu else None
    accepted = int(eos_result.get("accepted_draft_tokens", 0)) if eos_result else 0
    rejected = int(eos_result.get("rejected_draft_tokens", 0)) if eos_result else 0
    # Per-draft-position acceptance (a1/a2) + generic-verify host-overhead
    # profile (GLM/PLAN_MTP_SPARSE_SPEED_WIN_2026-07-09.md Phase A). Only
    # populated on the generic-verify path (GLM_MTP_GENERIC_VERIFY=1).
    verify_windows = int(getattr(gen, "mtp_verify_windows", 0))
    verify_accept_pos = dict(getattr(gen, "mtp_verify_accept_pos", {}) or {})
    verify_profile = {
        name: list(vals)
        for name, vals in getattr(gen, "mtp_verify_profile", {}).items()
    } or None
    return (L, prefill_toks, decode_toks, ttft_ms, len(timed), gen_ids, logits,
            accepted, rejected, verify_windows, verify_accept_pos, verify_profile)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--lengths", type=str, default="2048,4096,8192,16384,32768",
                    help="comma-separated target context lengths")
    ap.add_argument("--cache_size", type=int, default=None,
                    help="Optional explicit cache capacity in tokens. Must be a "
                         "multiple of 256 and large enough for the longest prompt "
                         "plus warmup/measured decode tokens.")
    ap.add_argument("--n_warm", type=int, default=4, help="untimed warmup decode tokens")
    ap.add_argument("--n_meas", type=int, default=40, help="timed decode tokens per L")
    ap.add_argument("--max_chunk", type=int, default=512,
                    help="prefill chunk size; the indexer prefill scoring peaks "
                         "at [chunk, 32, T] float32, so a smaller chunk keeps the "
                         "long-context prefill within the packed GPUs' reserve")
    ap.add_argument("--reserve", type=str, default="4.0",
                    help="GB reserve per device for latent dequant + prefill "
                         "indexer scoring headroom at long context (4k+). "
                         "Either a single float (uniform) or a comma-separated "
                         "per-device list, e.g. '18,18,6,2,2' (negative excludes "
                         "a device). Enables offloading tail layers onto small / "
                         "non-SM120 GPUs in a mixed-GPU split.")
    ap.add_argument("--dense_only", action="store_true")
    ap.add_argument("--sparse_only", action="store_true")
    ap.add_argument("--hybrid_only", action="store_true",
                    help="Run only the hybrid sparse-prefill + dense-decode mode; "
                         "sets GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE=1")
    ap.add_argument("--single_seq_contig_latent_cache", action="store_true",
                    help="Enable GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 for bsz=1 "
                         "dense BF16 latent decode/serving benchmarks. Default-off "
                         "because it duplicates normal paged cache storage; no gain "
                         "when b12x latent decode is active.")
    ap.add_argument("--cache_quant", type=str, default=None,
                    help="Quantize the paged cache. Specify one bitrate or a "
                         "K,V pair, e.g. 8 or 8,8. GLM latent MLA stores one "
                         "compressed KV row, so it uses the K bitrate without "
                         "allocating a duplicate V payload.")
    ap.add_argument("--mtp_cache_quant", type=str, default=None,
                    help="Quantize only the GLM MTP draft cache, leaving the "
                         "target cache unchanged. Accepts the same bitrate "
                         "syntax as --cache_quant, e.g. 8 or 8,8.")
    ap.add_argument("--dense_einsum_ab", action="store_true",
                    help="Run same-process dense decode A/B for "
                         "GLM_MLA_DECODE_EINSUM_FP16=0 then =1. This loads once "
                         "and is intended to remove cross-process variance.")
    ap.add_argument("--fused_attn_ab", action="store_true",
                    help="Run same-process dense decode A/B for "
                         "GLM_FUSED_MLA_ATTN=0 then =1 (built-in fused latent "
                         "attention kernel, scalar impl). Requires "
                         "--single_seq_contig_latent_cache. Loads once.")
    ap.add_argument("--placement_yaml", type=str, default=None,
                    help="Path to a segment-topology YAML for EXACT layer->GPU "
                         "placement (ls or tp+ls segments). Overrides --reserve. Use "
                         "this for any reference/snapshot benchmark so the "
                         "layer->device map does not move with reserve/VRAM.")
    ap.add_argument("--tensor_p", action="store_true",
                    help="Enable tensor-parallel segmented loading. Required for "
                         "placement YAMLs containing kind: tp segments.")
    ap.add_argument("--tp_backend", type=str, default="native",
                    choices=("native", "nccl", "b12x_oneshot"),
                    help="Tensor-parallel backend to use when --tensor_p is set.")
    ap.add_argument("--tp_max_parallelism_attn", type=int, default=None,
                    help="Tensor-parallel max device count for attention modules.")
    ap.add_argument("--tp_max_parallelism_moe", type=int, default=None,
                    help="Tensor-parallel max device count for routed MoE modules.")
    ap.add_argument("--tp_max_parallelism_mlp", type=int, default=None,
                    help="Tensor-parallel max device count for dense MLP modules.")
    ap.add_argument("--tp_max_parallelism_linear", type=int, default=None,
                    help="Tensor-parallel max device count for output linear modules.")
    ap.add_argument("--mtp", action="store_true",
                    help="Enable GLM MTP speculative decode and report decode "
                         "tok/s + acceptance rate against the same-config "
                         "baseline. Defaults to draft-only-verify unless "
                         "GLM_MTP_GENERIC_VERIFY=1 is set. Loads the 'mtp' "
                         "component from the model dir and allocates a same-size "
                         "draft cache.")
    ap.add_argument("--mtp_model_dir", type=str, default=None,
                    help="Optional model directory supplying only the MTP draft "
                         "component. The target and baseline still use --model_dir. "
                         "Useful when a production quant omits auxiliary MTP tensors.")
    ap.add_argument("--mtp_device", type=str, default="cuda:0",
                    help="CUDA device for the GLM MTP draft overlay and its cache. "
                         "Defaults to cuda:0; use cuda:1 when the target's first "
                         "segment lacks headroom at high context.")
    ap.add_argument("--dflash_model_dir", type=str, default=None,
                    help="Optional standalone DFlash draft model. Mutually exclusive with --mtp.")
    ap.add_argument("--num_draft_tokens", type=str, default=None,
                    help="Draft depth for MTP or DFlash (number of tokens drafted per target "
                         "step). Defaults to the architecture's default_draft_size. "
                         "The draft-only-verify and generic verifier paths support any depth >= 1. "
                         "Accepts a comma-separated list (e.g. '2,3,4') to sweep "
                         "multiple depths in one process (model loaded once).")
    ap.add_argument("--natural_text", action="store_true",
                    help="Fill the prompt body with WikiText-2 test prose "
                         "instead of the repeated PADDING_TEXT paragraph. "
                         "Use this for MTP acceptance-fair benchmarks: the "
                         "padded prompt gives acc_rate ~1.000 (inflated) "
                         "because a repeated paragraph is trivially "
                         "predictable; natural text gives a realistic "
                         "acceptance rate and speedup.")
    ap.add_argument("--code_text", action="store_true",
                    help="Fill the prompt with a deterministic corpus of local "
                         "Python sources for the MTP code-continuation gate.")
    ap.add_argument("--code_task", action="store_true",
                    help="Use a local Python context ending in a fixed request "
                         "to implement and test async code.")
    ap.add_argument("--creative_text", action="store_true",
                    help="Use a 32k-style prose context ending in a fixed "
                         "creative-writing question for the MTP task gate.")
    ap.add_argument("--mtp_tv_graph_ab", action="store_true",
                    help="Run eager MTP then TV-graph MTP in the same loaded "
                         "process. GLM_MTP_TV_GRAPH is restored afterward.")
    ap.add_argument("--mtp_full_segment_graph_ab", action="store_true",
                    help="Run eager MTP then full-segment-graph MTP in the same "
                         "loaded process. The default-off S-row graph flag is "
                         "restored afterward.")
    ap.add_argument("--mtp_srow_score_ab", action="store_true",
                    help="Run legacy then fused S-row MTP indexer scoring in "
                         "the same loaded process. The default-off fused-score "
                         "flag is restored afterward.")
    args = ap.parse_args()
    if sum((
        args.natural_text,
        args.code_text,
        args.code_task,
        args.creative_text,
    )) > 1:
        ap.error(
            "--natural_text, --code_text, --code_task, and --creative_text "
            "are mutually exclusive"
        )
    if args.mtp and args.dflash_model_dir:
        ap.error("--mtp and --dflash_model_dir are mutually exclusive")
    if args.mtp_cache_quant and not args.mtp:
        ap.error("--mtp_cache_quant requires --mtp")
    # Parse num_draft_tokens into a list of depths (or None for the arch default).
    if args.num_draft_tokens is not None:
        try:
            args.num_draft_tokens = [int(x) for x in args.num_draft_tokens.split(",")]
        except ValueError:
            ap.error("--num_draft_tokens must be an int or comma-separated ints")
    else:
        args.num_draft_tokens = []
    if args.single_seq_contig_latent_cache:
        os.environ["GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] = "1"
    if args.dense_einsum_ab:
        if args.sparse_only or args.hybrid_only:
            ap.error("--dense_einsum_ab cannot be combined with --sparse_only/--hybrid_only")
        args.dense_only = True
    if args.fused_attn_ab:
        if args.sparse_only or args.hybrid_only:
            ap.error("--fused_attn_ab cannot be combined with --sparse_only/--hybrid_only")
        args.dense_only = True
    if args.hybrid_only:
        if args.dense_only or args.sparse_only:
            ap.error("--hybrid_only cannot be combined with --dense_only/--sparse_only")
        os.environ["GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE"] = "1"
        args.sparse_only = True
    # --reserve: single float (uniform) or comma-separated per-device list.
    if "," in args.reserve:
        reserve_per_device = [float(x) for x in args.reserve.split(",")]
    else:
        reserve_per_device = float(args.reserve)
    tp_dev_limits = {}
    for key, attr in (
        ("attn", "tp_max_parallelism_attn"),
        ("moe", "tp_max_parallelism_moe"),
        ("mlp", "tp_max_parallelism_mlp"),
        ("linear", "tp_max_parallelism_linear"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            tp_dev_limits[key] = value
    if not tp_dev_limits:
        tp_dev_limits = None
    lengths = sorted(set(int(x) for x in args.lengths.split(",")))
    max_L = max(lengths)
    min_cache_size = ((max_L + args.n_warm + args.n_meas + PAGE - 1) // PAGE) * PAGE
    cache_size = args.cache_size or min_cache_size
    if cache_size % PAGE:
        ap.error(f"--cache_size must be a multiple of {PAGE}")
    if cache_size < min_cache_size:
        ap.error(
            f"--cache_size {cache_size} is smaller than the required "
            f"capacity {min_cache_size}"
        )

    print("=" * 74)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} "
              f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
    print(f"lengths   : {lengths}")
    print(f"reserve   : {reserve_per_device}")
    print(f"n_warm/n_meas: {args.n_warm}/{args.n_meas}   cache_size: {cache_size}")
    print(f"index_topk: {INDEX_TOPK}")
    print(f"contig latent cache: {os.environ.get('GLM_MLA_SINGLE_SEQ_CONTIG_CACHE', '0')} "
          f"(legacy={os.environ.get('GLM_LATENT_CONTIG_CACHE', '0')})")
    print(f"decode einsum fp16: {os.environ.get('GLM_MLA_DECODE_EINSUM_FP16', '0')}")
    cache_backend = os.environ.get("GLM_MLA_CACHE_QUANT_BACKEND", "fp8") \
        if args.cache_quant or args.mtp_cache_quant else "n/a"
    print(f"cache quant: {args.cache_quant or 'fp16'} (MLA backend={cache_backend})")
    print(f"MTP draft cache quant: {args.mtp_cache_quant or args.cache_quant or 'fp16'}")
    print("=" * 74)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_kwargs = {}
    cache_layer_type = CacheLayer_fp16
    if args.cache_quant:
        bits = [int(v) for v in args.cache_quant.split(",")]
        if len(bits) == 1:
            k_bits = v_bits = bits[0]
        elif len(bits) == 2:
            k_bits, v_bits = bits
        else:
            raise ValueError("--cache_quant accepts one bitrate or a K,V pair")
        cache_layer_type = CacheLayer_quant
        cache_kwargs = {"k_bits": k_bits, "v_bits": v_bits}
    draft_cache_layer_type = cache_layer_type
    draft_cache_kwargs = cache_kwargs
    if args.mtp_cache_quant:
        bits = [int(v) for v in args.mtp_cache_quant.split(",")]
        if len(bits) == 1:
            draft_k_bits = draft_v_bits = bits[0]
        elif len(bits) == 2:
            draft_k_bits, draft_v_bits = bits
        else:
            raise ValueError("--mtp_cache_quant accepts one bitrate or a K,V pair")
        draft_cache_layer_type = CacheLayer_quant
        draft_cache_kwargs = {"k_bits": draft_k_bits, "v_bits": draft_v_bits}
    cache = Cache(
        model,
        max_num_tokens=cache_size,
        layer_type=cache_layer_type,
        **cache_kwargs,
    )
    t0 = time.time()
    if args.placement_yaml and not args.tensor_p:
        print("[load] WARNING: --placement_yaml without --tensor_p is ignored by Model.load; using regular autosplit")
    if args.placement_yaml:
        model.load(progressbar=True, autosplit_no_forward=True,
                   reserve_per_device=reserve_per_device,
                   segment_topology_yaml=args.placement_yaml,
                   tensor_p=args.tensor_p,
                   tp_backend=args.tp_backend,
                   tp_dev_limits=tp_dev_limits,
                   max_chunk_size=args.max_chunk)
        if args.tensor_p:
            print(f"[load] exact placement YAML: {args.placement_yaml}  reserve(headroom)={reserve_per_device}")
        else:
            print(f"[load] ignored placement YAML: {args.placement_yaml}  reserve(headroom)={reserve_per_device}")
    else:
        model.load(progressbar=True, autosplit_no_forward=True,
                   reserve_per_device=reserve_per_device,
                   tensor_p=args.tensor_p,
                   tp_backend=args.tp_backend,
                   tp_dev_limits=tp_dev_limits,
                   max_chunk_size=args.max_chunk)
    print(f"\n[load] autosplit in {time.time() - t0:.1f}s; devices {model.active_devices}")
    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    print(f"[mla] {len(mlas)} modules; b12x_sparse_decode(now)="
          f"{sum(m._b12x_sparse_decode() for m in mlas)}")

    draft_model = None
    draft_cache = None
    if args.mtp:
        draft_config = Config.from_directory(args.mtp_model_dir) \
            if args.mtp_model_dir else config
        if "mtp" not in draft_config.model_classes:
            raise RuntimeError(
                "--mtp requested but the draft config does not expose an MTP component")
        draft_model = Model.from_config(draft_config, component="mtp")
        # IMPORTANT: allocate the draft cache BEFORE draft_model.load(). The MLA
        # module's post_load() calls cl.alloc(device) for each bound cache layer;
        # if the cache is attached after load those layers are never allocated
        # and the first draft forward hits a None k_cache. (Matches the probe.)
        draft_cache = Cache(draft_model, max_num_tokens=cache_size,
                            layer_type=draft_cache_layer_type, **draft_cache_kwargs)
        t_d0 = time.time()
        # The borrowed target hidden, embedding, and lm-head paths already move
        # tensors to their consumer devices. Keep cuda:0 as the compatibility
        # default, but allow the large overlay/cache to use a device with more
        # high-context headroom.
        draft_dev = torch.device(args.mtp_device)
        if draft_dev.type != "cuda" or draft_dev.index is None:
            raise ValueError("--mtp_device must be an explicit CUDA device such as cuda:1")
        if draft_dev.index >= torch.cuda.device_count():
            raise ValueError(
                f"--mtp_device {draft_dev} is not visible; "
                f"visible CUDA device count is {torch.cuda.device_count()}"
            )
        draft_model.load(device=draft_dev, progressbar=True)
        planned_depths = args.num_draft_tokens or [draft_model.caps.get("default_draft_size", 1)]
        draft_source = args.mtp_model_dir or args.model_dir
        print(f"[mtp load] source={draft_source}; draft head on {draft_dev} "
              f"in {time.time() - t_d0:.1f}s; "
              f"num_draft_tokens(sweep)={planned_depths}; "
              f"force_reject(cap)={draft_model.caps.get('mtp_force_reject')}")
        print(f"[mtp cache] draft cache max_num_tokens={cache_size}")
    elif args.dflash_model_dir:
        draft_config = Config.from_directory(args.dflash_model_dir)
        draft_model = Model.from_config(draft_config)
        draft_cache = Cache(draft_model, max_num_tokens=cache_size,
                            layer_type=cache_layer_type, **cache_kwargs)
        t_d0 = time.time()
        draft_dev = torch.device("cuda:0")
        draft_model.load(device=draft_dev, progressbar=True)
        planned_depths = args.num_draft_tokens or [draft_model.caps.get("default_draft_size", 15)]
        print(f"[dflash load] source={args.dflash_model_dir}; draft on {draft_dev} "
              f"in {time.time() - t_d0:.1f}s; num_draft_tokens(sweep)={planned_depths}")
        print(f"[dflash cache] max_num_tokens={cache_size}")

    enc = {
        L: build_input_ids(
            tokenizer, model, L,
            natural_text=args.natural_text,
            code_text=args.code_text,
            code_task=args.code_task,
            creative_text=args.creative_text,
        )
        for L in lengths
    }
    prompt_desc = (
        "code_task=fixed implementation request" if args.code_task else
        "code_text=local Python" if args.code_text else
        "creative_text=fixed writing task" if args.creative_text else
        "natural_text=WikiText-2 test" if args.natural_text else
        "padded"
    )
    for L in lengths:
        print(f"[enc] L={L} -> {enc[L].shape[1]} tokens ({prompt_desc})")

    results = {"dense": {}, "sparse": {}, "hybrid": {}, "dense_fp32_einsum": {}, "dense_fp16_einsum": {}, "dense_fused_ref": {}, "dense_fused_kernel": {}}

    def run_block(sparse: bool, name_override: str | None = None, einsum_fp16: bool | None = None, fused_attn: bool | None = None):
        name = name_override or ("hybrid" if sparse and hybrid_enabled() else ("sparse" if sparse else "dense"))
        if (sparse and args.dense_only) or (not sparse and args.sparse_only):
            return
        if einsum_fp16 is not None:
            os.environ["GLM_MLA_DECODE_EINSUM_FP16"] = "1" if einsum_fp16 else "0"
        if fused_attn is not None:
            os.environ["GLM_FUSED_MLA_ATTN"] = "1" if fused_attn else "0"
        set_config(mlas, sparse)
        decode_desc = "sparse prefill/extend + BF16 dense latent matmul" if name == "hybrid" else \
            ("first decode JIT-compiles b12x + allocates caches" if sparse else "BF16 latent matmul")
        print(f"\n[{name.upper()}] GLM_DSA_SPARSE={os.environ.get('GLM_DSA_SPARSE')} "
              f"_b12x_latent_wanted={sparse}; contig_latent_cache="
              f"{os.environ.get('GLM_MLA_SINGLE_SEQ_CONTIG_CACHE', '0')} "
              f"(legacy={os.environ.get('GLM_LATENT_CONTIG_CACHE', '0')}); "
              f"decode_einsum_fp16={os.environ.get('GLM_MLA_DECODE_EINSUM_FP16', '0')}; {decode_desc}")
        for L in lengths:
            t0 = time.perf_counter()
            (_, prefill_toks, decode_toks, ttft_ms, n_timed, gen_ids, logits,
             _acc, _rej, _vwin, _vacc, _vprof) = measure(
                model, tokenizer, cache, mlas, enc[L],
                args.n_warm, args.n_meas, sparse, args.max_chunk,
                return_logits=args.dense_einsum_ab or args.fused_attn_ab)
            wall = time.perf_counter() - t0
            decode_wall = n_timed / decode_toks if decode_toks > 0 else float("nan")
            tag = " (k_sel=L: dense-equiv, no sparse win yet)" \
                if (sparse and L <= INDEX_TOPK) else ""
            gen_text = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long)) if gen_ids else ""
            gen_text = gen_text.replace("\n", "\\n")[:120]
            print(f"  [{name}] L={L:>6}  prefill={prefill_toks:8.1f} tok/s "
                  f"(TTFT={ttft_ms:7.0f} ms)  decode={decode_toks:7.2f} tok/s "
                  f"(n_timed={n_timed}, decode_wall={decode_wall:.3f}s, "
                  f"total_wall={wall:.1f}s){tag}", flush=True)
            print(f"           gen: tokens={len(gen_ids)} unique={len(set(gen_ids))} "
                  f"max_run={max_repeat_run(gen_ids)} text={gen_text!r}", flush=True)
            results[name][L] = {"prefill": prefill_toks, "decode": decode_toks,
                                "ttft_ms": ttft_ms, "gen_ids": gen_ids,
                                "logits": logits}

    def run_mtp_block(sparse: bool, ndt: int, variant: str = ""):
        # GLM MTP speculative decode benchmark.
        # Reports decode tok/s + acceptance rate alongside the same prefill/TTFT
        # and generation-quality columns as run_block, so a speed number always
        # comes with a coherence check (per AGENTS.md mandatory rules). MTP is
        # decode-only; prefill tok/s should match the non-MTP baseline.
        if not (args.mtp or args.dflash_model_dir):
            return
        # MTP runs on the same sparse/dense decode config the caller selected.
        set_config(mlas, sparse)
        draft_kind = "dflash" if args.dflash_model_dir else "mtp"
        name = f"{draft_kind}_d{ndt}{variant}"
        mtp_mode = "DFlash target-verify" if draft_kind == "dflash" else (
            "generic target-verify" if os.environ.get("GLM_MTP_GENERIC_VERIFY", "0") == "1"
            else "draft-only-verify"
        )
        print(f"\n[{name.upper()}] GLM {mtp_mode}; "
              f"GLM_DSA_SPARSE={os.environ.get('GLM_DSA_SPARSE')} "
              f"_b12x_latent_wanted={sparse}; num_draft_tokens={ndt}")
        results.setdefault(name, {})
        for L in lengths:
            t0 = time.perf_counter()
            (_, prefill_toks, decode_toks, ttft_ms, n_timed, gen_ids, logits,
             accepted, rejected, verify_windows, verify_accept_pos,
             verify_profile) = measure(
                model, tokenizer, cache, mlas, enc[L],
                args.n_warm, args.n_meas, sparse, args.max_chunk,
                draft_model=draft_model, draft_cache=draft_cache,
                num_draft_tokens=ndt)
            wall = time.perf_counter() - t0
            decode_wall = n_timed / decode_toks if decode_toks > 0 else float("nan")
            total_draft = accepted + rejected
            acc_rate = (accepted / total_draft) if total_draft else 0.0
            gen_text = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long)) if gen_ids else ""
            gen_text = gen_text.replace("\n", "\\n")[:120]
            print(f"  [{name}] L={L:>6}  prefill={prefill_toks:8.1f} tok/s "
                  f"(TTFT={ttft_ms:7.0f} ms)  decode={decode_toks:7.2f} tok/s "
                  f"(n_timed={n_timed}, decode_wall={decode_wall:.3f}s, "
                  f"total_wall={wall:.1f}s)", flush=True)
            print(f"           {draft_kind}: accepted={accepted} rejected={rejected} "
                  f"acc_rate={acc_rate:.3f} (depth={ndt})", flush=True)
            tokens_per_window = float("nan")
            if verify_windows:
                positions = range(1, ndt + 1)
                _pos_line = " ".join(
                    f"p{p}={verify_accept_pos.get(p, 0) / verify_windows:.3f}"
                    for p in positions)
                conditional = []
                prior_count = verify_windows
                for p in positions:
                    count = verify_accept_pos.get(p, 0)
                    rate = count / prior_count if prior_count else 0.0
                    conditional.append(f"a{p}={rate:.3f}")
                    prior_count = count
                tokens_per_window = 1.0 + sum(verify_accept_pos.values()) / verify_windows
                print(f"           acc_pos_unconditional: {_pos_line} "
                      f"(windows={verify_windows})", flush=True)
                print(f"           acc_conditional: {' '.join(conditional)} "
                      f"tokens_per_window={tokens_per_window:.3f}", flush=True)
            # Acceptance counters cover the complete generation while decode
            # timing excludes warmup, so this is an approximate derived cost.
            derived_window_ms = (
                1000.0 * tokens_per_window / decode_toks
                if tokens_per_window == tokens_per_window and decode_toks > 0
                else float("nan")
            )
            if derived_window_ms == derived_window_ms:
                print(f"           derived_window_ms={derived_window_ms:.1f}", flush=True)
            if verify_profile:
                _vp_items = [
                    f"{_rn}={sum(_rv) / len(_rv):.1f}ms(n={len(_rv)})"
                    for _rn, _rv in sorted(verify_profile.items())]
                print(f"           verify_profile: " + " ".join(_vp_items), flush=True)
            print(f"           gen: tokens={len(gen_ids)} unique={len(set(gen_ids))} "
                  f"max_run={max_repeat_run(gen_ids)} text={gen_text!r}", flush=True)
            results[name][L] = {
                "prefill": prefill_toks, "decode": decode_toks, "ttft_ms": ttft_ms,
                "gen_ids": gen_ids, "logits": logits,
                "accepted": accepted, "rejected": rejected, "acc_rate": acc_rate,
                "verify_windows": verify_windows, "acc_pos": verify_accept_pos,
                "tokens_per_window": tokens_per_window,
                "derived_window_ms": derived_window_ms,
            }

    if args.dense_einsum_ab:
        run_block(sparse=False, name_override="dense_fp32_einsum", einsum_fp16=False)
        run_block(sparse=False, name_override="dense_fp16_einsum", einsum_fp16=True)
        for L in lengths:
            a = results["dense_fp32_einsum"].get(L, {}).get("gen_ids", [])
            b = results["dense_fp16_einsum"].get(L, {}).get("gen_ids", [])
            n = min(len(a), len(b))
            div = next((i for i in range(n) if a[i] != b[i]), None)
            if div is None and len(a) != len(b):
                div = n
            msg = "identical" if div is None else f"diverged_at={div} fp32={a[div:div+8]} fp16={b[div:div+8]}"
            print(f"[dense_einsum_ab] L={L} generated-token compare: {msg}", flush=True)
            la = results["dense_fp32_einsum"].get(L, {}).get("logits")
            lb = results["dense_fp16_einsum"].get(L, {}).get("logits")
            if la is not None and lb is not None:
                m = min(la.shape[1], lb.shape[1])
                la = la[:, :m, :]
                lb = lb[:, :m, :]
                top_a = la.argmax(dim=-1)
                top_b = lb.argmax(dim=-1)
                top1_agree = (top_a == top_b).float().mean().item() if m else float("nan")
                finite = torch.isfinite(la) & torch.isfinite(lb)
                if finite.any():
                    diff = (la[finite] - lb[finite]).abs()
                    max_abs = diff.max().item()
                    mean_abs = diff.mean().item()
                    finite_frac = finite.float().mean().item()
                else:
                    max_abs = mean_abs = finite_frac = float("nan")
                print(f"[dense_einsum_ab] L={L} logits: positions={m} top1_agree={top1_agree:.4f} "
                      f"finite_frac={finite_frac:.4f} mean_abs={mean_abs:.6g} max_abs={max_abs:.6g}", flush=True)
    elif args.fused_attn_ab:
        run_block(sparse=False, name_override="dense_fused_ref", fused_attn=False)
        run_block(sparse=False, name_override="dense_fused_kernel", fused_attn=True)
        for L in lengths:
            a = results["dense_fused_ref"].get(L, {}).get("gen_ids", [])
            b = results["dense_fused_kernel"].get(L, {}).get("gen_ids", [])
            n = min(len(a), len(b))
            div = next((i for i in range(n) if a[i] != b[i]), None)
            if div is None and len(a) != len(b):
                div = n
            msg = "identical" if div is None else f"diverged_at={div} ref={a[div:div+8]} fused={b[div:div+8]}"
            print(f"[fused_attn_ab] L={L} generated-token compare: {msg}", flush=True)
            la = results["dense_fused_ref"].get(L, {}).get("logits")
            lb = results["dense_fused_kernel"].get(L, {}).get("logits")
            if la is not None and lb is not None:
                m = min(la.shape[1], lb.shape[1])
                la = la[:, :m, :]
                lb = lb[:, :m, :]
                top_a = la.argmax(dim=-1)
                top_b = lb.argmax(dim=-1)
                top1_agree = (top_a == top_b).float().mean().item() if m else float("nan")
                finite = torch.isfinite(la) & torch.isfinite(lb)
                if finite.any():
                    diff = (la[finite] - lb[finite]).abs()
                    max_abs = diff.max().item()
                    mean_abs = diff.mean().item()
                    finite_frac = finite.float().mean().item()
                else:
                    max_abs = mean_abs = finite_frac = float("nan")
                print(f"[fused_attn_ab] L={L} logits: positions={m} top1_agree={top1_agree:.4f} "
                      f"finite_frac={finite_frac:.4f} mean_abs={mean_abs:.6g} max_abs={max_abs:.6g}", flush=True)
    else:
        run_block(sparse=False)
        run_block(sparse=True)

    # GLM MTP speculative-decode benchmark. Runs on the same (sparse) decode
    # config as the primary comparison. Skipped during the dense_einsum_ab /
    # fused_attn_ab diagnostic modes (those compare non-MTP kernel variants).
    if (args.mtp or args.dflash_model_dir) and not args.dense_einsum_ab and not args.fused_attn_ab:
        mtp_sparse = not args.dense_only
        # Sweep the requested draft depths (or the arch default if none given).
        depths = args.num_draft_tokens or [draft_model.caps.get("default_draft_size", 1)]
        for ndt in depths:
            if args.mtp_full_segment_graph_ab:
                old_full_graph = os.environ.get("GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH")
                old_tv_graph = os.environ.get("GLM_MTP_TV_GRAPH")
                try:
                    os.environ["GLM_MTP_TV_GRAPH"] = "0"
                    os.environ["GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH"] = "0"
                    run_mtp_block(sparse=mtp_sparse, ndt=ndt, variant="_eager")
                    os.environ["GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH"] = "1"
                    run_mtp_block(sparse=mtp_sparse, ndt=ndt, variant="_full_graph")
                finally:
                    if old_full_graph is None:
                        os.environ.pop("GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH", None)
                    else:
                        os.environ["GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH"] = old_full_graph
                    if old_tv_graph is None:
                        os.environ.pop("GLM_MTP_TV_GRAPH", None)
                    else:
                        os.environ["GLM_MTP_TV_GRAPH"] = old_tv_graph
            elif args.mtp_tv_graph_ab:
                old_tv_graph = os.environ.get("GLM_MTP_TV_GRAPH")
                try:
                    os.environ["GLM_MTP_TV_GRAPH"] = "0"
                    run_mtp_block(sparse=mtp_sparse, ndt=ndt, variant="_eager")
                    os.environ["GLM_MTP_TV_GRAPH"] = "1"
                    run_mtp_block(sparse=mtp_sparse, ndt=ndt, variant="_graph")
                finally:
                    if old_tv_graph is None:
                        os.environ.pop("GLM_MTP_TV_GRAPH", None)
                    else:
                        os.environ["GLM_MTP_TV_GRAPH"] = old_tv_graph
            elif args.mtp_srow_score_ab:
                old_fused_rows = os.environ.get(
                    "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS"
                )
                try:
                    os.environ["GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS"] = "0"
                    run_mtp_block(sparse=mtp_sparse, ndt=ndt,
                                  variant="_legacy_score")
                    os.environ["GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS"] = "1"
                    run_mtp_block(sparse=mtp_sparse, ndt=ndt,
                                  variant="_fused_score")
                finally:
                    if old_fused_rows is None:
                        os.environ.pop(
                            "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS", None
                        )
                    else:
                        os.environ[
                            "GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS"
                        ] = old_fused_rows
            else:
                run_mtp_block(sparse=mtp_sparse, ndt=ndt)

    if args.dense_einsum_ab:
        compare_name = "dense_fp16_einsum"
        compare_label = "fp16 einsum"
        dense_key = "dense_fp32_einsum"
    elif args.fused_attn_ab:
        compare_name = "dense_fused_kernel"
        compare_label = "fused attn"
        dense_key = "dense_fused_ref"
    else:
        compare_name = "hybrid" if results["hybrid"] else "sparse"
        compare_label = "hybrid" if compare_name == "hybrid" else "sparse b12x"
        dense_key = "dense"
    print("\n" + "=" * 86)
    print("PREFILL tok/s vs CONTEXT LENGTH")
    print(f"  {'L':>7} | {'dense BF16':>12} | {compare_label:>12} | {compare_name + '/dense':>12}")
    for L in lengths:
        d = (results[dense_key].get(L) or {}).get("prefill", float("nan"))
        s = (results[compare_name].get(L) or {}).get("prefill", float("nan"))
        ratio = (s / d) if (d == d and s == s and d) else float("nan")
        ds = f"{d:8.1f}" if d == d else "      -"
        ss = f"{s:8.1f}" if s == s else "      -"
        rs = f"{ratio:8.2f}x" if ratio == ratio else "      -"
        print(f"  {L:>7} | {ds:>12} | {ss:>12} | {rs:>12}")
    print("=" * 86)
    print("DECODE tok/s vs CONTEXT LENGTH")
    print(f"  {'L':>7} | {'dense BF16':>12} | {compare_label:>12} | {compare_name + '/dense':>12}")
    for L in lengths:
        d = (results[dense_key].get(L) or {}).get("decode", float("nan"))
        s = (results[compare_name].get(L) or {}).get("decode", float("nan"))
        ratio = (s / d) if (d == d and s == s and d) else float("nan")
        ds = f"{d:8.2f}" if d == d else "      -"
        ss = f"{s:8.2f}" if s == s else "      -"
        rs = f"{ratio:8.2f}x" if ratio == ratio else "      -"
        mark = f"  <-- {compare_name} < dense (LOST)" if (s == s and d == d and s < d) else ""
        print(f"  {L:>7} | {ds:>12} | {ss:>12} | {rs:>12}{mark}")
    print("=" * 86)

    if args.mtp or args.dflash_model_dir:
        draft_prefix = "dflash_d" if args.dflash_model_dir else "mtp_d"
        mtp_keys = sorted(k for k in results if k.startswith(draft_prefix))
        if mtp_keys:
            base_key = compare_name
            label = "DFLASH" if args.dflash_model_dir else "MTP"
            mtp_mode = "DFlash target-verify" if args.dflash_model_dir else (
                "generic target-verify" if os.environ.get("GLM_MTP_GENERIC_VERIFY", "0") == "1"
                else "draft-only-verify"
            )
            print(f"{label} DECODE SPEEDUP vs BASELINE ({mtp_mode})")
            print(f"  {'L':>7} | {compare_label + ' decode':>14} | {label + ' decode':>12} | "
                  f"{'speedup':>9} | {'acc_rate':>9} | {'depth':>5}")
            for mk in mtp_keys:
                ndt = int(mk.split("_d")[1].split("_")[0])
                for L in lengths:
                    b = (results[base_key].get(L) or {}).get("decode", float("nan"))
                    m = (results[mk].get(L) or {}).get("decode", float("nan"))
                    acc = (results[mk].get(L) or {}).get("acc_rate", float("nan"))
                    speedup = (m - b) / b if (b == b and m == m and b) else float("nan")
                    bs = f"{b:8.2f}" if b == b else "      -"
                    ms = f"{m:8.2f}" if m == m else "      -"
                    ss = f"{speedup*100:7.1f}%" if speedup == speedup else "      -"
                    acs = f"{acc:8.3f}" if acc == acc else "      -"
                    print(f"  {L:>7} | {bs:>14} | {ms:>12} | {ss:>9} | {acs:>9} | {ndt:>5}")
            print("=" * 86)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
