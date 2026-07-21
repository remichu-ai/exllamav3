from __future__ import annotations
import os
from contextlib import contextmanager
from typing_extensions import override
import torch
import torch.nn.functional as F
from ..ext import exllamav3_ext as ext
from ._region_profiler import _region, _REGION_EVENTS
# _REGION_RECORDING is NOT imported here — toggle it through _region_profiler directly
# to avoid stale-local-reference bugs. Use: from . import _region_profiler; _region_profiler._REGION_RECORDING = ...

import atexit

_MTP_SF_STATS = {
    "helper_calls": 0,
    "full_indexer_windows": 0,
    "hits": 0,
    "fallback_scored": 0,
    "miss_missing": 0,
    "miss_stale": 0,
    "miss_bad_state": 0,
    "shared_layer_passthrough": 0,
    "cache_append_ms": 0.0,
    "cache_append_n": 0,
    "idx_rebuild_ms": 0.0,
    "idx_rebuild_n": 0,
    "forward_idx_ms": 0.0,
    "forward_idx_n": 0,
    "b12x_prefill_ms": 0.0,
    "b12x_prefill_n": 0,
}
_MTP_SF_LAYER_STATS = {}
_MTP_SF_PENDING_EVENTS = []
def _mtp_sf_stats_enabled():
    return os.environ.get("GLM_MTP_VERIFY_SHARED_TOPK_STATS", "0").strip().lower() not in (
        "", "0", "false", "no", "off")


def _mtp_sf_layer_stats(layer_idx):
    return _MTP_SF_LAYER_STATS.setdefault(int(layer_idx), {
        "full": 0,
        "hits": 0,
        "fallback": 0,
        "missing": 0,
        "stale": 0,
        "bad_state": 0,
    })


def _mtp_sf_add_ms(name, ms):
    _MTP_SF_STATS[f"{name}_ms"] += float(ms)
    _MTP_SF_STATS[f"{name}_n"] += 1


def _mtp_sf_begin_event(device):
    if not _mtp_sf_stats_enabled():
        return None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(torch.cuda.current_stream(device))
    return start, end


def _mtp_sf_end_event(name, event_pair, device):
    if event_pair is None:
        return
    start, end = event_pair
    end.record(torch.cuda.current_stream(device))
    _MTP_SF_PENDING_EVENTS.append((name, start, end))


def _mtp_sf_flush_events():
    if not _MTP_SF_PENDING_EVENTS:
        return
    for name, start, end in _MTP_SF_PENDING_EVENTS:
        end.synchronize()
        _mtp_sf_add_ms(name, start.elapsed_time(end))
    _MTP_SF_PENDING_EVENTS.clear()


def _mtp_sf_stats_print():
    if not _mtp_sf_stats_enabled():
        return
    _mtp_sf_flush_events()
    s = _MTP_SF_STATS
    def avg(name):
        n = s[f"{name}_n"]
        return s[f"{name}_ms"] / n if n else 0.0
    print(
        "[MTP SF STATS] "
        f"helper_calls={s['helper_calls']} full_indexer_windows={s['full_indexer_windows']} "
        f"hits={s['hits']} fallback_scored={s['fallback_scored']} "
        f"miss_missing={s['miss_missing']} miss_stale={s['miss_stale']} "
        f"miss_bad_state={s['miss_bad_state']} shared_layer_passthrough={s['shared_layer_passthrough']} "
        f"cache_append_ms={s['cache_append_ms']:.3f}/{s['cache_append_n']} avg={avg('cache_append'):.3f} "
        f"idx_rebuild_ms={s['idx_rebuild_ms']:.3f}/{s['idx_rebuild_n']} avg={avg('idx_rebuild'):.3f} "
        f"forward_idx_ms={s['forward_idx_ms']:.3f}/{s['forward_idx_n']} avg={avg('forward_idx'):.3f} "
        f"b12x_prefill_ms={s['b12x_prefill_ms']:.3f}/{s['b12x_prefill_n']} avg={avg('b12x_prefill'):.3f}",
        flush=True,
    )
    for layer_idx in sorted(_MTP_SF_LAYER_STATS):
        ls = _MTP_SF_LAYER_STATS[layer_idx]
        print(
            "[MTP SF LAYER] "
            f"layer={layer_idx} full={ls['full']} hits={ls['hits']} "
            f"fallback={ls['fallback']} missing={ls['missing']} "
            f"stale={ls['stale']} bad_state={ls['bad_state']}",
            flush=True,
        )


atexit.register(_mtp_sf_stats_print)

from ..constants import PAGE_SIZE
from ..model.config import Config
from ..util.rope import RopeSettings, RoPE
from ..util.tensor import to2, get_for_device
from ..util.cuda_xfer import should_cpu_bounce_cuda_pair
from ..cache import Cache, CacheLayer
from . import Module, Linear, RMSNorm
from .attention_fn import attn_dispatch
from ..model.model_tp_alloc import TPAllocation
from ..architecture.glm_target_verify import glm_target_verify_enabled

# b12x SM120 MLA decode kernel FP8 KV-cache packing (656-byte NSA layout).
# Mirrors GLM/test_mla_fp8_layout.py::our_pack, which is byte-identical to
# b12x's pack_mla_kv_cache_reference. Layout per token:
#   [512 FP8e4m3 nope | 16B = 4x fp32 per-128-group scales | 128B = 64 bf16 rope]
_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FP8_E4M3_MIN = float(torch.finfo(torch.float8_e4m3fn).min)
_MLA_FP8_GROUP = 128
_LATENT_CONTIG_LOGGED_CONFIGS = set()


def _env_flag(name: str, default: bool = False) -> bool:
    value = "1" if default else "0"
    return os.environ.get(name, value).strip().lower() not in ("", "0", "false", "no", "off")


def _glm_concurrent_batched_mla_enabled() -> bool:
    """Use throughput-first batch math only in the opt-in concurrent profile."""
    return _env_flag(
        "GLM_CONCURRENT_BATCHED_MLA",
        default=_env_flag("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH"),
    )


def _glm_mtp_tv_fused_score_rows_enabled() -> bool:
    return _env_flag("GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS", default=True)


def _glm_mtp_tv_indexer_score_kernel_enabled(seqlen: int) -> bool:
    return _env_flag(
        "GLM_MTP_TV_INDEXER_SCORE_KERNEL",
        default=2 <= seqlen <= 10,
    )


def _glm_mtp_tv_fused_score_row_chunks(seqlen: int) -> tuple[tuple[int, int], ...]:
    if not 6 <= seqlen <= 10:
        return ()
    split = seqlen // 2
    return ((0, split), (split, seqlen))


def _glm_dsa_gather_min_ctx() -> int:
    try:
        return int(os.environ.get("GLM_DSA_GATHER_MIN_CTX", "0") or "0")
    except ValueError:
        return 0


@contextmanager
def _tf32_matmul(enabled: bool):
    if not enabled:
        yield
        return
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _f9_non_sm120_matmul_mode_for_device(device: torch.device) -> str:
    """Opt-in precision mode for fp32 fallback matmuls on non-SM120 GPUs."""
    mode = os.environ.get("GLM_F9_NONSM120_MATMUL", "").strip().lower()
    if not mode:
        if _env_flag("GLM_F9_NONSM120_BF16"):
            mode = "bf16"
        elif _env_flag("GLM_F9_NONSM120_TF32"):
            mode = "tf32"
        else:
            mode = "fp32"
    if mode not in ("fp32", "tf32", "bf16"):
        mode = "fp32"
    if mode == "fp32":
        return mode
    if _env_flag("GLM_F9_FORCE"):
        return mode
    dev = torch.device(device)
    if dev.type != "cuda":
        return "fp32"
    major, _minor = torch.cuda.get_device_capability(dev)
    return "fp32" if major >= 12 else mode


def _cache_seqlen_host(params: dict) -> int:
    """Read the cache sequence length (cs) as a host int WITHOUT a GPU sync.

    The generator builds `cache_seqlens` as a CPU int32 tensor (generator.py),
    and get_for_device() copies it onto each device. Reading .item() from the
    GPU copy forces a cudaStreamSynchronize — and this fires once per MLA layer
    per decode token (78x/token on the full model), which dominated CPU dispatch
    (the #1 Self CPU op in the full-model decode profile, 2026-07-03). Reading
    the original CPU tensor's value is sync-free: the value was set on the host
    before the forward started and never changes during the forward. bsz==1 on
    the latent path, so [0] is the only element."""
    cs_t = params.get("cache_seqlens")
    if cs_t is not None and cs_t.device.type == "cpu":
        return int(cs_t[0].item())
    # Fallback (shouldn't happen on the GLM generator path): the tensor was
    # already on GPU. Do the sync here, once, rather than per-layer.
    return int(cs_t[0].item()) if cs_t is not None else 0


def _pack_mla_kv(c_kv: torch.Tensor, k_rope: torch.Tensor) -> torch.Tensor:
    """Pack latent [c_kv(kv_lora) | k_rope(rope)] (float) -> uint8 [t, 656].

    Vectorized over FP8 groups (was a Python per-group loop emitting ~40 tiny
    kernels for a single decode row; that pure launch overhead dominated the
    per-token decode cost -- see GLM/HANDOVER_phase_3_step3_profiling Step 3).
    Output is byte-identical to the original loop version (verified for t=1,7,13)."""
    t = c_kv.shape[0]
    kv_lora = c_kv.shape[1]
    ng = kv_lora // _MLA_FP8_GROUP
    blk = c_kv.float().reshape(t, ng, _MLA_FP8_GROUP)
    scale = blk.abs().amax(dim=2) / _FP8_E4M3_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    quant = (blk / scale.unsqueeze(2)).clamp(_FP8_E4M3_MIN, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    qbytes = quant.view(torch.uint8).reshape(t, kv_lora)
    sbytes = scale.view(torch.uint8).reshape(t, ng * 4)
    rope = k_rope.to(torch.bfloat16).view(torch.uint8).reshape(t, k_rope.shape[1] * 2)
    return torch.cat([qbytes, sbytes, rope], dim=1).contiguous()


# MLA decompressed attention (DeepSeek-V3 / GLM-5.2 style).
#
# Phase 1 scope: dense decompressed MLA only.
#   - No weight absorption (q_b / kv_b kept explicit).
#   - No DSA indexer, no b12x kernels, no TP.
#   - Supports the two attn_modes the rest of the engine uses:
#       "flash_attn_nc" : no-cache forward (this is the path quantization
#                         calibration runs, see conversion/convert_model.py).
#       "flash_attn"    : cached forward, needed for greedy generation.
#
# Projection topology (verified against GLM-5.2 HF tensors):
#   q_a_proj            hidden(6144) -> q_lora(2048)
#   q_a_layernorm       RMSNorm over q_lora
#   q_b_proj            q_lora(2048) -> H * qk_head_dim  (H=64, qk=192+64=256)
#   kv_a_proj_with_mqa  hidden(6144) -> kv_lora(512) + qk_rope(64)  = 576
#   kv_a_layernorm      RMSNorm over the kv_lora(512) part only
#   kv_b_proj           kv_lora(512) -> H * (qk_nope + v_head)  (192 + 256 = 448)
#   o_proj              H * v_head(256) -> hidden(6144)
#
# RoPE is GPTJ (interleaved), applied only to the decoupled qk_rope(64) subspace.


class MLA(Module):

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        rms_norm_eps: float,
        rope_settings: RopeSettings,
        qmap: str = "block.attn",
        out_dtype: torch.dtype | None = torch.float,
        select_hq_bits: int = 2,
        qbits_key: str = "bits",
        # TP import path: pre-built (possibly head-sharded) submodules. When
        # provided, skip construction from config (config may be None). See
        # tp_export / tp_import for the DeepSeek-V3 MLA sharding scheme.
        q_a_proj: Linear | None = None,
        q_a_layernorm: RMSNorm | None = None,
        q_b_proj: Linear | None = None,
        kv_a_proj_with_mqa: Linear | None = None,
        kv_a_layernorm: RMSNorm | None = None,
        kv_b_proj: Linear | None = None,
        o_proj: Linear | None = None,
    ):
        super().__init__(config, key, None)

        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.rope_settings = rope_settings
        self.out_dtype = out_dtype

        # The engine cache (cache/fp16.py) sizes each layer's storage from
        # num_kv_heads x head_dim. For the DECOMPRESSED path that is the full
        # per-head MHA cache (num_heads x qk_head_dim = 64 x 256 -> 4992
        # KiB/token). For the LATENT path (GLM_MLA_MODE=latent) the cached state
        # is the single 576-wide MQA latent [c_kv(512) | k_rope(64)], so we
        # expose a 1 x 576 footprint and have forward_cache_latent read/write
        # the engine cache directly (57x smaller -> long context feasible).
        # The mode is a process-level env flag, fixed at construction time.
        self._latent_mode = MLA._latent_mode_env()
        self.cache_stores_v = not self._latent_mode
        if self._latent_mode:
            self.num_kv_heads = 1
            self.head_dim = self.kv_lora_rank + self.qk_rope_head_dim
            # Match the proven vLLM/SGLang MLA cache layout: quantize only the
            # compressed latent/value payload and preserve the RoPE key tail as
            # BF16. CacheLayer_quant uses this boundary for its K-only store.
            self.cache_quantized_dim = self.kv_lora_rank
        else:
            # Decompressed MLA behaves as standard MHA: one k/v per query head.
            # The shared cache tensor stores k and v with the same last dim.
            # GLM-5.2 has v_head_dim == qk_head_dim == 256, so this is exact.
            self.num_kv_heads = num_heads
            self.head_dim = self.qk_head_dim
            assert self.v_head_dim == self.head_dim, \
                f"MLA cache path assumes v_head_dim == qk_head_dim; got {self.v_head_dim} vs {self.head_dim}"

        self.sm_scale = self.qk_head_dim ** -0.5

        # q_priority biases HQ bit allocation toward attention input projections.
        self.q_priority = 2 + select_hq_bits

        # Q path
        self.q_a_proj = q_a_proj if q_a_proj is not None else Linear(
            config, f"{key}.q_a_proj",
            hidden_size, q_lora_rank,
            qmap = qmap + ".input", qgroup = key + ".qkv",
            select_hq_bits = select_hq_bits,
            qbits_key = qbits_key,
        )
        self.q_a_layernorm = q_a_layernorm if q_a_layernorm is not None else RMSNorm(
            config, f"{key}.q_a_layernorm",
            rms_norm_eps = rms_norm_eps,
        )
        self.q_b_proj = q_b_proj if q_b_proj is not None else Linear(
            config, f"{key}.q_b_proj",
            q_lora_rank, num_heads * self.qk_head_dim,
            qmap = qmap + ".qb", qgroup = key + ".qkv",
            select_hq_bits = select_hq_bits,
            qbits_key = qbits_key,
        )

        # KV path. q_a_proj and kv_a_proj_with_mqa share the same input (x), so
        # they share the ".input" qmap and thus one captured Hessian.
        self.kv_a_proj_with_mqa = kv_a_proj_with_mqa if kv_a_proj_with_mqa is not None else Linear(
            config, f"{key}.kv_a_proj_with_mqa",
            hidden_size, kv_lora_rank + qk_rope_head_dim,
            qmap = qmap + ".input", qgroup = key + ".qkv",
            select_hq_bits = select_hq_bits,
            qbits_key = qbits_key,
        )
        self.kv_a_layernorm = kv_a_layernorm if kv_a_layernorm is not None else RMSNorm(
            config, f"{key}.kv_a_layernorm",
            rms_norm_eps = rms_norm_eps,
        )
        self.kv_b_proj = kv_b_proj if kv_b_proj is not None else Linear(
            config, f"{key}.kv_b_proj",
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim),
            qmap = qmap + ".kvb", qgroup = key + ".qkv",
            select_hq_bits = select_hq_bits,
            qbits_key = qbits_key,
        )

        # Output
        self.o_proj = o_proj if o_proj is not None else Linear(
            config, f"{key}.o_proj",
            num_heads * v_head_dim, hidden_size,
            qmap = qmap + ".o", qgroup = key + ".o",
            out_dtype = out_dtype,
            select_hq_bits = select_hq_bits,
            qbits_key = qbits_key,
        )

        for m in [
            self.q_a_proj, self.q_a_layernorm, self.q_b_proj,
            self.kv_a_proj_with_mqa, self.kv_a_layernorm, self.kv_b_proj,
            self.o_proj,
        ]:
            self.register_submodule(m)

        self.caps.update({"kv_cache": True})
        self.cache_layers = []
        self.tp_cache_lookup = {}
        self.has_split_cache = False
        self.rope = None
        self.tp_reduce = False

        # Phase 2.1 absorbed-MLA path (SM120, fp16 weights). When active the
        # module stores the 576-wide latent cache [c_kv(512) | k_rope(64)]
        # instead of the decompressed per-head cache, and folds kv_b into the
        # query (B_h) and output (W_out_abs_h) projections. The latent c_kv
        # (512) serves as V. sm_scale stays qk_head_dim^-0.5 (absorption
        # preserves the Q.K dot product). See GLM/phase_2.1.md.
        self.absorbed_ready = False
        self.latent_cache = None
        self.B_h = None
        self.W_out_abs_h = None
        self.W_qb_rope_h = None
        self._absorbed_wanted = False

        # Phase 2.1 Step 4b: b12x SM120 FP8 decode kernel (lazy plan + storage).
        # Active only for single-token decode when absorbed is on; the 4a torch
        # absorbed path remains the fallback (and the 4b oracle).
        #
        # The kernel cute-DSL specializes on the indices WIDTH (topk) + num_splits:
        # changing the width across calls RECOMPILES the kernel (~1-2 s each). So
        # the indices buffer width is fixed to the cache capacity and only the
        # runtime active length (swa_topk_lengths) varies per token. The uint8
        # FP8 cache is packed incrementally (one row per new token).
        self._b12x_wanted = False
        self._b12x_latent_wanted = False
        # b12x SM120 fused sparse PREFILL (extend). Sparse-only (run_unified_prefill
        # gathers the DSA indexer's top-k keys, O(N*k) not O(N^2)). Set under the
        # same SM120 + b12x gate as decode; see forward_cache_latent_b12x_extend.
        self._b12x_extend_wanted = False
        self._b12x_plan = None
        self._b12x_storage = None
        self._b12x_cache = None     # [max_tokens, 1, 656] uint8 (fixed-width)
        # Indices into the FP8 cache the kernel gathers. DENSE decode =
        # arange(max_tokens) [1, max_tokens]; DSA sparse decode (Step 3) = a
        # fixed-width index_topk (2048) buffer written per token with the
        # indexer's selected positions (see _b12x_sparse_decode / forward_cache_latent_b12x).
        self._b12x_idx = None
        # CUDA-graph of the steady b12x sparse decode (grid+merge), gated by
        # GLM_B12X_DECODE_GRAPH=1. Captured once per layer on the first sparse
        # decode token; replayed each token (per-token q / idx / active length
        # live at fixed addresses). See _b12x_decode_graphed / forward_cache_latent_b12x.
        self._b12x_static_q = None
        self._b12x_static_active = None
        self._b12x_graph = None
        self._b12x_graph_pv = None

        # Phase 2.2 latent-MLA path (universal, correct on quant). Caches the
        # 576-wide latent [c_kv(512) | k_rope(64)] as one MQA head (57x smaller
        # cache than decompressed) while keeping kv_b's nope/v slices (wk_b/wv_b)
        # as SEPARATE dequantized half weights applied per token — NOT as stored
        # weight products, so there is no quant-error compounding (the flaw that
        # kills absorbed on quant). q_b and o_proj stay as fused-quant forwards.
        # Plain-torch matmul attention -> runs on every CUDA arch (Ampere..Blackwell).
        # Opt-in via GLM_MLA_MODE=latent. See GLM/HANDOVER_phase_2.2_latent.md.
        self._latent_wanted = False
        self._latent_ready = False
        self.wk_b = None     # [H, qk_nope_head_dim, kv_lora_rank] half
        self.wv_b = None     # [H, v_head_dim,         kv_lora_rank] half

        # Phase 3 DSA indexer (GLM_DSA_SPARSE). None unless the arch registered
        # it on a "full" indexer layer. Faithful to HF GlmMoeDsaIndexer: topk
        # over ALL causal positions (no recent-token sink), non-interleaved
        # (rotate_half) RoPE. Shared layers reuse the previous full layer's
        # selection via params["_glm_dsa_topk"]. See GLM/HANDOVER_phase_3_dsa_indexer.md.
        self.glm_indexer_wq_b = None
        self.glm_indexer_wk = None
        self.glm_indexer_weights_proj = None
        self.glm_indexer_k_norm = None
        self.glm_indexer_n_heads = 0
        self.glm_indexer_head_dim = 0
        self.glm_indexer_rope_dim = 0
        self.glm_indexer_topk = 0
        self.glm_indexer_topk_freq = 1
        self.glm_indexer_skip_topk_offset = 0
        self.glm_indexer_layer_idx = -1
        self.glm_indexer_theta = 10000.0
        self.glm_indexer_rope_interleave = False
        # Model-level (set by the arch on every layer): whether this checkpoint
        # carries the DSA indexer, and the constant index_topk width. Shared
        # layers lack their own wq_b but still need these for the b12x sparse
        # decode width decision (see _b12x_sparse_decode).
        self.glm_indexer_present = False
        self._glm_idx_kcache = None  # preallocated [max_tokens, head_dim] buffer; None until first use
        self._glm_idx_kcache_len = 0   # number of valid rows in _glm_idx_kcache
        self._glm_idx_workspace_mode = None
        self._glm_idx_slab_rows = 0
        self._glm_idx_slab_capacity = 0
        self._glm_idx_slab_owners = None
        self._glm_idx_slab_lens = None
        self._glm_idx_cached_topk = None
        self._glm_idx_cached_topk_pos = -1
        self._glm_gather_cached_topk = None
        self._glm_gather_cached_topk_pos = -1
        self._glm_gather_cached_latent = None
        self._glm_gather_cached_L = -1
        # CUDA-graph of the indexer's FIXED-SHAPE decode prefix (cossin +
        # wq_b/wk/k_norm projections + rope), gated GLM_IDX_DECODE_GRAPH=1.
        # The cost is GPU-starved CPU dispatch of ~tiny fixed-size kernels (see
        # experiment_result.md 2026-06-26); a graph collapses it (b12x precedent).
        # Captures once per layer on the first decode token (s==1); the T-dependent
        # score/topk still run normally on the static q/k outputs. See
        # _glm_indexer_decode_graphed / _glm_indexer_forward.
        self._idx_graph = None
        self._idx_static_x = None
        self._idx_static_qr = None
        self._idx_static_pos = None
        self._idx_out_q = None
        self._idx_out_k = None
        self._idx_out_wp = None
        # CUDA-graph of the indexer's T-DEPENDENT decode tail (score einsum +
        # relu + wp einsum + causal mask + topk), gated GLM_IDX_DECODE_GRAPH=1.
        # T grows each token so one fixed graph can't cover it; instead one graph
        # per LENGTH BUCKET (W = next pow2 >= max(T, topk)). Within a bucket the
        # kc[:W] view is fixed shape; the causal mask uses _idx_static_pos
        # (=T-1, written by the prefix graph copy_) so stale rows >= T get -inf
        # and are never selected. Invalidated when _glm_idx_kcache reallocates
        # (fresh sequence). See _glm_indexer_tail_graphed / _glm_indexer_forward.
        self._idx_tail_graphs = {}   # bucket W -> CUDAGraph
        self._idx_tail_outs = {}     # bucket W -> sel_idx [1, topk] int32 view
        # Fused custom score kernel (glm_idx_score) for the T-dependent idx
        # tail. Computes index_scores[t] over [0,T) in one CUDA kernel that
        # reads T from a device pointer -> fixed grid/pointers -> CUDA-graphable
        # with NO length bucketing (T varies on replay via T_dev). Breaks the
        # two blockers that killed the torch-op tail graph: (1) topk is run
        # EAGERLY on the kernel's [:T] output (so torch.topk graph-unsafety is
        # moot), and (2) each t is scored independently (no cuBLAS matmul, no
        # width padding) -> [0,T) results are identical for any buffer width ->
        # no cuBLAS-algo-flip topk divergence at long context. Gated
        # GLM_IDX_SCORE_KERNEL=1 (uses the kernel); GLM_IDX_SCORE_GRAPH=1 also
        # CUDA-graphs the kernel launch. See _glm_indexer_score_kernel.
        self._idx_score_out = None      # [max_tokens] float index_scores buffer
        self._idx_score_tdev = None     # [1] int32 device -> current T
        self._idx_score_graph = None    # CUDAGraph of the kernel launch
        self._idx_topk_out = None       # [rows, k] int32 selected indices
        self._idx_topk_thresholds = None  # [rows] int32 bitcast sortable float key
        self._idx_topk_counts = None    # [rows] int32 fill counters
        self._idx_topk_buffers = {}     # (device, rows, k) -> persistent graph buffers
        self._idx_topk_attention_ref = None  # diagnostic torch selection for attention gate
        self._idx_topk_attention_gate_done = False
        # Optional single-sequence contiguous latent cache. Default-off because it
        # duplicates the normal paged engine cache and is only safe for bsz==1
        # serving/benchmarking. Enable with GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1
        # (legacy profiling alias GLM_LATENT_CONTIG_CACHE=1 still works).
        self._latent_contig_cache = None
        self._latent_contig_cache_capacity_tokens = 0
        # Per-segment decode graph: fixed-address T scalar for the padded-bucket
        # attention mask (GLM_MLA_DECODE_GRAPH=1). Allocated lazily per device.
        self._decode_graph_T = None
        # Graph-safe latent cache write: index_copy_ destination row (filled
        # eagerly before replay with the current cs). index_copy_ reads the
        # VALUE of this tensor at replay time, so the write lands at the right
        # row even though the graph captured with a different cs (validated
        # CUDA-graph-safe). See _latent_write_read_contig / F1 plan.
        self._latent_graph_idx = None
        # Per-layer T/cs/active state bound into the outer segment graph. The
        # explicit shared mode aliases these across layers; the coalesced mode
        # binds distinct one-element views into owner-held backing arrays.
        self._segment_graph_state_T = None
        self._segment_graph_state_cs = None
        self._segment_graph_state_active = None
        # Coalesced backing storage lives on the first MLA layer in a segment.
        # Keeping both arrays and views here makes every captured address stable
        # for the lifetime of the layer/segment graph.
        self._segment_graph_coalesced_T_all = None
        self._segment_graph_coalesced_cs_all = None
        self._segment_graph_coalesced_active_all = None
        self._segment_graph_coalesced_topk_all = None
        self._segment_graph_coalesced_topks = None
        self._segment_graph_coalesced_views = None
        # Concurrent decode graphs keep one stable scalar slice per compact
        # request row. Backing arrays live on the first MLA in a segment and
        # each layer binds its own row views while the B-bucket graph captures.
        self._segment_graph_batch_T_all = None
        self._segment_graph_batch_cs_all = None
        self._segment_graph_batch_active_all = None
        self._segment_graph_batch_topk_all = None
        self._segment_graph_batch_shape = None
        self._segment_graph_batch_views = None
        self._segment_graph_batch_row_views = None
        # Set True by the segment-graph pre-replay step (_decode_graph_set_per_token)
        # to signal that _latent_graph_idx holds the current cs and the index_copy_
        # write path should be used. Cleared after the segment graph finishes, so
        # eager decode (not under the segment graph) uses the normal slice write.
        self._segment_graph_active = False
        # Per-segment prefill graph (F7, GLM_PREFILL_PIPELINE_GRAPH=1):
        # fixed-address cs device scalar for graph-safe multi-chunk replay.
        # The graph wraps the entire layer loop, so any Python-int cs becomes
        # a capture-time constant; this scalar is filled eagerly before
        # capture/replay and read via index_copy_ destinations so replay
        # uses the current chunk's cs, not the capture-time value.
        self._prefill_graph_cs = None  # [1] int64 device tensor
        self._prefill_graph_active = False

    def on_cache_pages_restored(
        self,
        cache_id: int,
        physical_pages: tuple[int, ...],
        logical_positions: tuple[int, ...],
    ):
        """Invalidate request-derived mirrors after canonical page import."""
        if not any(layer.cache_id == cache_id for layer in self.cache_layers):
            return

        self._latent_contig_cache = None
        self._latent_contig_cache_capacity_tokens = 0
        self._b12x_plan = None
        self._b12x_storage = None
        self._b12x_cache = None
        self._b12x_idx = None
        self._b12x_static_q = None
        self._b12x_static_active = None
        self._b12x_graph = None
        self._b12x_graph_pv = None

        self._glm_idx_kcache_len = 0
        self._glm_idx_cached_topk = None
        self._glm_idx_cached_topk_pos = -1
        self._glm_dsa_gather_cache_clear()
        self._idx_graph = None
        self._idx_out_q = None
        self._idx_out_k = None
        self._idx_out_wp = None
        self._idx_tail_graphs = {}
        self._idx_tail_outs = {}
        self._idx_score_graph = None


    def _glm_hydrate_host_restore_mirrors(
        self,
        params,
        cache_layer,
        k_cache,
        block_table,
        cs,
        use_contig_cache,
    ):
        """Lazily rebuild latent mirrors once, on the first resumed forward."""
        if "_glm_host_pages_restored" not in params or cs <= 0:
            return
        if not use_contig_cache and not self._b12x_latent_wanted:
            return

        if bool(getattr(cache_layer, "mla_q8", False)):
            latent_prefix = cache_layer.get_mla_prefix(cs, block_table)
        else:
            latent_prefix = self._latent_read_paged(k_cache, cs, block_table)

        if use_contig_cache:
            capacity = int(cache_layer.max_num_tokens)
            self._latent_contig_cache = torch.empty(
                (capacity, self.kv_lora_rank + self.qk_rope_head_dim),
                dtype=latent_prefix.dtype,
                device=latent_prefix.device,
            )
            self._latent_contig_cache[:cs].copy_(latent_prefix)
            self._latent_contig_cache_capacity_tokens = capacity
            self._log_latent_contig_cache(capacity, latent_prefix.element_size())

        if self._b12x_latent_wanted:
            self._ensure_b12x_cache()
            packed = _pack_mla_kv(
                latent_prefix[:, :self.kv_lora_rank],
                latent_prefix[:, self.kv_lora_rank:],
            )
            self._b12x_cache[:cs, 0, :].copy_(packed)

        params["_glm_host_hydrated_layers"] = \
            params.get("_glm_host_hydrated_layers", 0) + 1

    @override
    def optimizer_targets(self):
        # Group projections by shared input state for the HQ optimizer:
        #   stage 0: q_a + kv_a (both consume the attention input x)
        #   stage 1: q_b  (consumes normalized q-compressed)
        #   stage 2: kv_b (consumes normalized kv-compressed)
        #   stage 3: o    (consumes the attention output)
        qa = self.q_a_proj.optimizer_targets()
        kva = self.kv_a_proj_with_mqa.optimizer_targets()
        qb = self.q_b_proj.optimizer_targets()
        kvb = self.kv_b_proj.optimizer_targets()
        o = self.o_proj.optimizer_targets()
        return [[qa + kva, qb, kvb, o]]


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.load_local(device)

    def load_local(self, device: torch.device, **kwargs):
        """Post-load setup (cache alloc, RoPE, env-driven latent/b12x flags).

        Called by ``load`` after the normal (recursive) submodule load, and also
        by ``tp_import`` where the head-sharded submodules are already placed on
        the device by ``tp_import_split`` and must NOT be re-loaded (their
        ``load`` would re-read full unsharded weights from the tensor store).
        """
        self.device = device
        for cl in self.cache_layers:
            cl.alloc(device)
        if self.rope_settings:
            self.rope = RoPE(device, self.rope_settings)

        # Absorbed matrices are computed lazily on the first forward: the weight
        # tensors are filled in a separate pass AFTER module.load() returns, so
        # reading inner.weight here would read zeros for the early layers.
        self.absorbed_ready = False
        self._absorbed_wanted = self._absorbed_capable(device)
        self._b12x_wanted = self._absorbed_wanted and self._b12x_decode_capable(device)

        # Phase 2.2 latent path takes precedence over absorbed/decompressed when
        # GLM_MLA_MODE=latent. It is plain torch (no SM gate), so it is the
        # universal Ampere/Ada/Blackwell correctness baseline.
        self._latent_ready = False
        if os.environ.get("GLM_MLA_MODE", "").lower() == "latent":
            self._latent_wanted = self._latent_capable(device)
            if self._latent_wanted:
                self._absorbed_wanted = False
                self._b12x_wanted = False
                # b12x FP8 latent decode kernel (SM120 only). Default on; force
                # off via GLM_MLA_B12X_LATENT=0 -> decode falls back to BF16
                # latent SDPA. Prefill (seqlen>1) always uses the BF16 SDPA path.
                self._b12x_latent_wanted = self._b12x_latent_capable(device)
                # b12x fused sparse PREFILL (extend): same SM120+b12x gate as
                # decode, additionally GLM_MLA_B12X_EXTEND=1. Sparse-only
                # (needs GLM_DSA_SPARSE + an indexer; forward_cache_latent_b12x_extend
                # asserts a selection exists). Non-SM120 layers fall back to torch.
                self._b12x_extend_wanted = self._b12x_latent_capable(device) and \
                    os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
        else:
            self._latent_wanted = False

    def _cache_from_params(self, params: dict):
        cache = params.get("cache")
        if self.has_split_cache:
            cache = self.tp_cache_lookup[cache]
        return cache

    def _get_cache_layer_from_params(self, params: dict):
        cache = self._cache_from_params(params)
        if isinstance(cache, CacheLayer):
            return cache
        elif isinstance(cache, Cache):
            instance = params.get("layer_instance") or 0
            return cache.layers[self.layer_idx, instance]
        else:
            raise TypeError(f"Unsupported MLA cache object: {type(cache).__name__}")

    def _get_k_cache_from_params(self, params: dict, cache_seqlens, block_table):
        cache_layer = self._get_cache_layer_from_params(params)
        k_cache, _ = cache_layer.get_kv(cache_seqlens, block_table, -1)
        return k_cache

    def _get_indexer_cache_from_params(self, params: dict):
        """Return the paged GLM indexer-K sidecar for this cache layer."""
        cache = self._cache_from_params(params)
        if isinstance(cache, CacheLayer):
            cache_layer = cache
        elif isinstance(cache, Cache):
            instance = params.get("layer_instance") or 0
            cache_layer = cache.layers[self.layer_idx, instance]
        else:
            raise TypeError(f"Unsupported MLA cache object: {type(cache).__name__}")
        ensure = getattr(cache_layer, "ensure_indexer", None)
        if ensure is None:
            raise TypeError(
                f"Cache layer {type(cache_layer).__name__} does not support GLM indexer paging"
            )
        return ensure(self.glm_indexer_head_dim)


    # ------------------------------------------------------------------
    # Tensor-parallel sharding (DeepSeek-V3 MLA scheme). Mirror Attention:
    # one coordinated allocation keyed by self.key, channel_unit "heads".
    #
    #   REPLICATE (full on every rank): q_a_proj, kv_a_proj_with_mqa,
    #     q_a_layernorm, kv_a_layernorm, and ALL DSA indexer linears/norm
    #     (the selector must choose identical keys on every rank).
    #   HEAD-SPLIT (contiguous local head shard per rank): q_b_proj (out =
    #     H*qk_head_dim), kv_b_proj (out = H*(qk_nope+v_head)), o_proj (in =
    #     H*v_head). Per-rank num_heads = local shard; the partial o_proj
    #     outputs are summed via the existing ``if self.tp_reduce`` all_reduce.
    #
    # Latent mode (GLM_MLA_MODE=latent, the production path): the
    # num_kv_heads=1 MQA latent is produced by the REPLICATED
    # kv_a_proj_with_mqa, so both ranks write the same latent KV (a duplicated
    # but consistent cache). The head-split q_b/kv_b/o_proj then operate on the
    # local head shard, and o_proj's partial output is all-reduced.
    # ------------------------------------------------------------------

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        # Head-splittable storage (q_b + kv_b + o)
        storage = 0
        storage += self.q_b_proj.storage_size()
        storage += self.kv_b_proj.storage_size()
        storage += self.o_proj.storage_size()
        # Replicated storage (q_a + kv_a + norms + DSA indexer)
        storage_per_device = 0
        storage_per_device += self.q_a_proj.storage_size()
        storage_per_device += self.kv_a_proj_with_mqa.storage_size()
        if getattr(self, "glm_indexer_wq_b", None) is not None:
            storage_per_device += self.glm_indexer_wq_b.storage_size()
            storage_per_device += self.glm_indexer_wk.storage_size()
            storage_per_device += self.glm_indexer_weights_proj.storage_size()
        recons = max(
            self.q_b_proj.recons_size(),
            self.kv_b_proj.recons_size(),
            self.o_proj.recons_size(),
        )
        # Minimal head-group size (channel_width) so EVERY split tensor stays
        # 128-channel-aligned at the split boundary (EXL3 quant group = 128).
        widths = [
            self.qk_head_dim,                              # q_b_proj out / head
            self.qk_nope_head_dim + self.v_head_dim,      # kv_b_proj out / head
            self.v_head_dim,                              # o_proj in / head
        ]
        channel_width = 1
        while channel_width < self.num_heads and any(
            (channel_width * w) % 128 != 0 for w in widths
        ):
            channel_width *= 2
            assert self.num_heads % channel_width == 0, \
                "MLA heads cannot divide into 128-channel-aligned tensors for TP"
        channels_to_split = self.num_heads // channel_width
        overhead_s = 2 * self.hidden_size * (self.out_dtype or torch.float).itemsize
        tpa = TPAllocation(
            key = self.key,
            channel_width = channel_width,
            channel_unit = "heads",
            storage_per_device = storage_per_device,
            storage_to_split = storage,
            overhead_per_device = 0,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = channels_to_split,
            limit_key = "attn",
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        # The model-level flags glm_indexer_present / glm_indexer_topk are set
        # on EVERY layer by the arch (shared layers borrow the selection via
        # params["_glm_dsa_topk"]); they must be preserved on every rank. The
        # wq_b/wk/weights_proj/k_norm linears + per-indexer dims exist only on
        # "full" indexer layers and are exported (replicated) only then.
        indexer = None
        if getattr(self, "glm_indexer_wq_b", None) is not None:
            indexer = {
                "n_heads": self.glm_indexer_n_heads,
                "head_dim": self.glm_indexer_head_dim,
                "rope_dim": self.glm_indexer_rope_dim,
                "layer_idx": self.glm_indexer_layer_idx,
                "theta": self.glm_indexer_theta,
                "rope_interleave": self.glm_indexer_rope_interleave,
                **{name: _export(getattr(self, name, None)) for name in (
                    "glm_indexer_wq_b",
                    "glm_indexer_wk",
                    "glm_indexer_weights_proj",
                    "glm_indexer_k_norm",
                )},
            }

        return {
            "cls": MLA,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "hidden_size": self.hidden_size,
                "num_heads": self.num_heads,
                "qk_nope_head_dim": self.qk_nope_head_dim,
                "qk_rope_head_dim": self.qk_rope_head_dim,
                "v_head_dim": self.v_head_dim,
                "q_lora_rank": self.q_lora_rank,
                "kv_lora_rank": self.kv_lora_rank,
                "rms_norm_eps": self.q_a_layernorm.rms_norm_eps,
                "rope_settings": self.rope_settings,
                "qmap": self.qmap,
                "out_dtype": self.out_dtype,
                "select_hq_bits": self.q_b_proj.select_hq_bits,
            },
            "q_a_proj": _export(self.q_a_proj),
            "q_a_layernorm": _export(self.q_a_layernorm),
            "q_b_proj": _export(self.q_b_proj),
            "kv_a_proj_with_mqa": _export(self.kv_a_proj_with_mqa),
            "kv_a_layernorm": _export(self.kv_a_layernorm),
            "kv_b_proj": _export(self.kv_b_proj),
            "o_proj": _export(self.o_proj),
            "indexer": indexer,
            "device": self.device,
            "glm_indexer_present": self.glm_indexer_present,
            "glm_indexer_topk": self.glm_indexer_topk,
            "glm_indexer_topk_freq": self.glm_indexer_topk_freq,
            "glm_indexer_skip_topk_offset": self.glm_indexer_skip_topk_offset,
            "cache_layers": [
                cl.tp_export(plan) for cl in self.cache_layers
            ],
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        device = local_context["device"]
        key = exported["kwargs"]["key"]
        first, last, unit = plan[key]
        assert unit == "heads", f"MLA TP plan for {key} must be 'heads', got {unit!r}"
        local_num_heads = last - first

        qk_nope = exported["kwargs"]["qk_nope_head_dim"]
        qk_rope = exported["kwargs"]["qk_rope_head_dim"]
        v_head = exported["kwargs"]["v_head_dim"]
        qk_head_dim = qk_nope + qk_rope
        kv_b_per_head = qk_nope + v_head

        # Head-scaled slices for the three split tensors.
        q_b_split = (True, first * qk_head_dim, last * qk_head_dim) \
            if local_num_heads else None
        kv_b_split = (True, first * kv_b_per_head, last * kv_b_per_head) \
            if local_num_heads else None
        o_split = (False, first * v_head, last * v_head) \
            if local_num_heads else None

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_split(name, split):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import_split(
                local_context, exported[name], plan, split,
            ) if split and exported.get(name) else None

        # TP dev limits can assign zero attention heads to some ranks. Those
        # ranks still participate in the module-level all-reduce with a zero
        # hidden-state contribution, but they must be importable without real
        # head-split q_b/kv_b/o shards.
        if local_num_heads == 0 and exported["kwargs"].get("qmap") is None:
            exported["kwargs"]["qmap"] = "block.attn"
        kw = dict(exported["kwargs"])
        kw["num_heads"] = local_num_heads
        module = MLA(
            config = None,
            **kw,
            q_a_proj = _import("q_a_proj"),
            q_a_layernorm = _import("q_a_layernorm"),
            q_b_proj = _import_split("q_b_proj", q_b_split),
            kv_a_proj_with_mqa = _import("kv_a_proj_with_mqa"),
            kv_a_layernorm = _import("kv_a_layernorm"),
            kv_b_proj = _import_split("kv_b_proj", kv_b_split),
            o_proj = _import_split("o_proj", o_split),
        )

        # Restore the true (unpadded) output widths. Linear.tp_export captures
        # the PADDED out_features, so without this the [..., : out_features_unpadded]
        # slices in the latent path would keep quant padding (e.g. kv_a 576 -> 640)
        # and kv_a.split([kv_lora, qk_rope]) would fail. The q_b/kv_b widths are
        # the LOCAL head-sharded widths. Indexer linears are unaffected (they slice
        # by n_heads, not out_features_unpadded).
        module.q_a_proj.out_features_unpadded = module.q_lora_rank
        module.kv_a_proj_with_mqa.out_features_unpadded = module.kv_lora_rank + module.qk_rope_head_dim
        module.o_proj.out_features_unpadded = module.hidden_size
        if local_num_heads:
            module.q_b_proj.out_features_unpadded = local_num_heads * qk_head_dim
            module.kv_b_proj.out_features_unpadded = local_num_heads * kv_b_per_head

        if local_num_heads:
            cache_layers = exported.get("cache_layers", [])
            if len(cache_layers):
                module.has_split_cache = True
                for cl in cache_layers:
                    cli = cl["cls"](None, module, **cl["args"])
                    module.cache_layers.append(cli)
                    module.tp_cache_lookup[cl["args"]["cache_id"]] = cli

        # Restore the model-level indexer flags on every rank (the arch sets
        # these on ALL layers, including shared ones that borrow the selection
        # via params["_glm_dsa_topk"] and have no linears of their own).
        module.glm_indexer_present = exported.get("glm_indexer_present", False)
        module.glm_indexer_topk = exported.get("glm_indexer_topk", 0)
        module.glm_indexer_topk_freq = exported.get("glm_indexer_topk_freq", 1)
        module.glm_indexer_skip_topk_offset = exported.get("glm_indexer_skip_topk_offset", 0)
        # Attach the (replicated) full-indexer linears + dims only on "full"
        # indexer layers; both ranks must select identical sparse keys.
        idx = exported.get("indexer")
        if idx:
            def _idx_import(name):
                nonlocal idx, plan
                return idx[name]["cls"].tp_import(local_context, idx[name], plan) \
                    if idx.get(name) else None
            module.glm_indexer_wq_b = _idx_import("glm_indexer_wq_b")
            module.glm_indexer_wk = _idx_import("glm_indexer_wk")
            module.glm_indexer_weights_proj = _idx_import("glm_indexer_weights_proj")
            module.glm_indexer_k_norm = _idx_import("glm_indexer_k_norm")
            module.glm_indexer_n_heads = idx["n_heads"]
            module.glm_indexer_head_dim = idx["head_dim"]
            module.glm_indexer_rope_dim = idx["rope_dim"]
            module.glm_indexer_layer_idx = idx["layer_idx"]
            module.glm_indexer_theta = idx["theta"]
            module.glm_indexer_rope_interleave = idx.get("rope_interleave", False)
            for m in (
                module.glm_indexer_wq_b, module.glm_indexer_wk,
                module.glm_indexer_weights_proj, module.glm_indexer_k_norm,
            ):
                module.register_submodule(m)

        module.device = device
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True

        module.load_local(device)
        torch.cuda.synchronize()
        return module


    @override
    def unload(self):
        super().unload()
        for cl in self.cache_layers:
            cl.free()
        self.rope = None
        self.absorbed_ready = False
        self._absorbed_wanted = False
        self.latent_cache = None
        self.B_h = self.W_out_abs_h = self.W_qb_rope_h = None
        self._latent_ready = False
        self._latent_wanted = False
        self.wk_b = self.wv_b = None
        self._latent_contig_cache = None
        self._latent_contig_cache_capacity_tokens = 0
        self._decode_graph_T = None
        self._latent_graph_idx = None
        self._segment_graph_state_T = None
        self._segment_graph_state_cs = None
        self._segment_graph_state_active = None
        self._segment_graph_coalesced_T_all = None
        self._segment_graph_coalesced_cs_all = None
        self._segment_graph_coalesced_active_all = None
        self._segment_graph_coalesced_topk_all = None
        self._segment_graph_coalesced_topks = None
        self._segment_graph_coalesced_views = None
        self._segment_graph_batch_T_all = None
        self._segment_graph_batch_cs_all = None
        self._segment_graph_batch_active_all = None
        self._segment_graph_batch_topk_all = None
        self._segment_graph_batch_shape = None
        self._segment_graph_batch_views = None
        self._segment_graph_batch_row_views = None
        self._segment_graph_active = False
        self._b12x_wanted = False
        self._b12x_latent_wanted = False
        self._b12x_extend_wanted = False
        self._b12x_plan = None
        self._b12x_storage = None
        self._b12x_cache = None
        self._b12x_idx = None
        self._b12x_static_q = None
        self._b12x_static_active = None
        self._b12x_graph = None
        self._b12x_graph_pv = None
        self._idx_graph = None
        self._idx_static_x = None
        self._idx_static_qr = None
        self._idx_static_pos = None
        self._idx_out_q = None
        self._idx_out_k = None
        self._idx_out_wp = None
        self._idx_tail_graphs = {}
        self._idx_tail_outs = {}
        self._idx_score_out = None
        self._idx_score_tdev = None
        self._idx_score_graph = None
        self._idx_topk_out = None
        self._idx_topk_thresholds = None
        self._idx_topk_counts = None
        self._idx_topk_buffers = {}
        self._idx_topk_attention_ref = None
        self._idx_topk_attention_gate_done = False


    def _project(self, x: torch.Tensor, params: dict):
        """Run q_a/q_b and kv_a/kv_b, returning decompressed q_nope, q_rope,
        k_nope, k_rope (single shared head), v."""
        bsz, seqlen, _ = x.shape

        # Q. Linear pads out_features up to a multiple of pad_to (128), so strip
        # the padding back to the true width before reshaping/splitting.
        q_c = self.q_a_proj.forward(x, params)
        q_c = self.q_a_layernorm.forward(q_c, params, out_dtype = torch.half)
        q = self.q_b_proj.forward(q_c, params)[..., : self.q_b_proj.out_features_unpadded]
        q = q.view(bsz, seqlen, self.num_heads, self.qk_head_dim)
        q_nope = q[..., : self.qk_nope_head_dim]
        q_rope = q[..., self.qk_nope_head_dim :]

        # KV. kv_a_proj_with_mqa outputs kv_lora(512) + qk_rope(64) = 576, which
        # pads to 640; the padding sits at the tail, so slicing to the unpadded
        # width leaves [kv_lora | qk_rope] intact.
        kv_a = self.kv_a_proj_with_mqa.forward(x, params)[..., : self.kv_a_proj_with_mqa.out_features_unpadded]
        kv_c, k_rope = kv_a.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim = -1
        )
        kv_c = self.kv_a_layernorm.forward(kv_c, params, out_dtype = torch.half)
        kv = self.kv_b_proj.forward(kv_c, params)[..., : self.kv_b_proj.out_features_unpadded]
        kv = kv.view(
            bsz, seqlen, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope = kv[..., : self.qk_nope_head_dim]
        v = kv[..., self.qk_nope_head_dim :]

        return q_nope, q_rope, k_nope, k_rope, v, q_c


    def _apply_rope(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        params: dict,
    ):
        """Interleaved RoPE on the decoupled qk_rope subspace only.

        k_rope enters as (bsz, seq, qk_rope) shared across heads; we keep it as a
        single head for the RoPE op (RoPE is position-only, head-independent) and
        expand to num_heads afterwards."""
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        if positions is not None:
            self._segment_graph_attention_trace(
                params, "mla_rope_positions", positions
            )
        if position_ids is not None:
            self._segment_graph_attention_trace(
                params, "mla_rope_position_ids", position_ids
            )

        k_rope_h = k_rope.view(k_rope.shape[0], k_rope.shape[1], 1, self.qk_rope_head_dim)
        q_rope, k_rope_h = self.rope.apply(
            q_rope, k_rope_h, position, positions, position_ids
        )
        k_rope = k_rope_h.expand(-1, -1, self.num_heads, -1)
        return q_rope, k_rope


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        if self.tp_reduce and self.num_heads == 0:
            # Match the FP32 o_proj partial produced by ranks with attention
            # heads. The TP backend may then apply its configured BF16 wire
            # conversion consistently on every rank.
            o = torch.zeros_like(x, dtype = torch.float32)
            params["backend"].all_reduce(o, tag = "attn")
            return to2(o, out_dtype, self.out_dtype)
        self._ensure_latent()
        if not self._latent_ready:
            self._ensure_absorbed()
        attn_mode = params.get("attn_mode", "flash_attn_nc")
        if self._latent_ready:
            if attn_mode == "flash_attn_nc":
                o = self.forward_nc_latent(x, bsz, seqlen, params)
            elif attn_mode == "flash_attn":
                o = self.forward_cache_latent(x, bsz, seqlen, params)
            else:
                raise ValueError(f"Unknown attn_mode: {attn_mode}")
        elif self.absorbed_ready:
            if attn_mode == "flash_attn_nc":
                o = self.forward_nc_absorbed(x, bsz, seqlen, params)
            elif attn_mode == "flash_attn":
                o = self.forward_cache_absorbed(x, bsz, seqlen, params)
            else:
                raise ValueError(f"Unknown attn_mode: {attn_mode}")
        else:
            if attn_mode == "flash_attn_nc":
                o = self.forward_nc(x, bsz, seqlen, params)
            elif attn_mode == "flash_attn":
                o = self.forward_cache(x, bsz, seqlen, params)
            else:
                raise ValueError(f"Unknown attn_mode: {attn_mode}")

        if self.tp_reduce:
            params["backend"].all_reduce(o, tag = "attn")

        return to2(o, out_dtype, self.out_dtype)


    def forward_nc(self, x, bsz, seqlen, params):
        q_nope, q_rope, k_nope, k_rope, v, q_resid = self._project(x, params)
        q_rope, k_rope = self._apply_rope(q_rope, k_rope, params)

        q = torch.cat([q_nope, q_rope], dim = -1)
        k = torch.cat([k_nope, k_rope], dim = -1)

        o = attn_dispatch(
            q = q, k = k, v = v,
            causal = params.get("causal", True),
            sm_scale = self.sm_scale,
        )
        o = o.reshape(bsz, seqlen, self.num_heads * self.v_head_dim)
        o = self.o_proj.forward(o, params)

        # Phase 3 DSA indexer: exercise the indexer linears on the decompressed
        # (calibration) path so they capture GPTQ Hessians. Calibration always
        # uses forward_nc (GLM_MLA_ABSORBED=0) with bsz > 1, and the full topk
        # math (_glm_indexer_forward) assumes bsz == 1, so we run only the
        # submodule forwards here (the topk result is irrelevant for Hessian
        # capture). Without this the indexer qmap never captures -> KeyError at
        # quantize time. Gated on GLM_DSA_SPARSE + indexer presence.
        if os.environ.get("GLM_DSA_SPARSE", "0") != "0" and self.glm_indexer_wq_b is not None:
            self._glm_indexer_capture_h(x, q_resid, params)
        return o


    def forward_cache(self, x, bsz, seqlen, params):
        q_nope, q_rope, k_nope, k_rope, v, q_resid = self._project(x, params)
        q_rope, k_rope = self._apply_rope(q_rope, k_rope, params)

        q = torch.cat([q_nope, q_rope], dim = -1)
        k = torch.cat([k_nope, k_rope], dim = -1)

        cache = self._cache_from_params(params)
        block_table = get_for_device(params, "block_table", self.device)
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)

        o = attn_dispatch(
            q = q, k = k, v = v,
            cache = cache,
            cache_idx = self.layer_idx,
            cache_instance = params.get("layer_instance"),
            block_table = block_table,
            cache_seqlens = cache_seqlens,
            causal = params.get("causal", True),
            sm_scale = self.sm_scale,
        )
        o = o.reshape(bsz, seqlen, self.num_heads * self.v_head_dim)
        return self.o_proj.forward(o, params)

    # ------------------------------------------------------------------
    # Phase 2.1 absorbed-MLA path (SM120, fp16 weights)
    # ------------------------------------------------------------------

    def _ensure_absorbed(self):
        """Lazily compute absorbed matrices + allocate the latent cache on first use."""
        if self._absorbed_wanted and not self.absorbed_ready:
            self._compute_absorbed_weights()
            max_tokens = self.cache_layers[0].max_num_tokens if self.cache_layers else 0
            self.latent_cache = torch.zeros(
                max_tokens, self.kv_lora_rank + self.qk_rope_head_dim,
                dtype = torch.float, device = self.device,
            )
            self.absorbed_ready = True

    def _absorbed_capable(self, device: torch.device) -> bool:
        """Absorbed path reads the q_b/kv_b/o weights once to build the absorbed
        matrices. Both LinearFP16 (.weight) and LinearEXL3 (get_weight_tensor()
        one-time dequant) are supported.

        IMPORTANT: absorbed MLA is NUMERICALLY BROKEN on quantized weights — the
        precomputed products B_h = kv_b^T @ q_b and W_out_abs = o @ kv_b compound
        per-weight quant error across layers (measured 7.4x logit-std divergence
        vs decompressed on the 3bpw minimodel). It also needs ~43 GB of dense
        absorbed-weight storage. So absorbed auto-activates ONLY on unquantized
        (LinearFP16) weights; on EXL3 it is OPT-IN via GLM_MLA_ABSORBED=1 for
        experiments. GLM_MLA_ABSORBED='0' force-off everywhere.
        The stable default on quant is decompressed, and the latent path
        (GLM_MLA_MODE=latent) is the intended long-context path. See
        GLM/HANDOVER_phase_2.2_latent.md."""
        env = os.environ.get("GLM_MLA_ABSORBED")
        if env == "0":
            return False
        from .quant.fp16 import LinearFP16
        from .quant.exl3 import LinearEXL3
        inner = self.q_b_proj.inner
        is_fp16 = isinstance(inner, LinearFP16)
        is_exl3 = isinstance(inner, LinearEXL3)
        if not (is_fp16 or is_exl3):
            return False
        # EXL3 (quant) is opt-in only: absorbed is broken on quant. fp16 is fine.
        if is_exl3 and env != "1":
            return False
        if env == "1":
            return True
        device = torch.device(device)
        if device.type != "cuda":
            return False
        cap = torch.cuda.get_device_capability(device)
        return (cap[0] * 10 + cap[1]) >= 120

    def _get_absorption_weight(self, proj):
        """Return the dequantized half weight in a CONSISTENT [out_features,
        in_features] layout (HF/nn.Linear convention) from either fp16 or
        EXL3-quantized storage, for the one-time absorption math.

        Layout note: LinearFP16 stores .weight as [in, out] (for matmul), so we
        transpose to [out, in]. LinearEXL3.get_weight_tensor() returns [in, out],
        so we also transpose. Both branches therefore yield [out, in], which the
        absorbed/latent code reshapes as view(H, out_per_head, in)."""
        from .quant.fp16 import LinearFP16
        inner = proj.inner
        if isinstance(inner, LinearFP16):
            return inner.weight.t()
        return inner.get_weight_tensor().t().contiguous()

    def _b12x_decode_capable(self, device: torch.device) -> bool:
        """b12x SM120 decode kernel needs SM>=120 and b12x importable.
        GLM_MLA_B12X_DECODE: '1' force-on, '0' force-off (-> 4a torch path)."""
        env = os.environ.get("GLM_MLA_B12X_DECODE")
        if env == "0":
            return False
        device = torch.device(device)
        if device.type != "cuda":
            return False
        cap = torch.cuda.get_device_capability(device)
        if (cap[0] * 10 + cap[1]) < 120:
            return False
        if env == "1":
            return True
        try:
            import b12x  # noqa: F401
            return True
        except ImportError:
            return False

    def _b12x_latent_capable(self, device: torch.device) -> bool:
        """Latent-path b12x SM120 FP8 decode kernel. Needs SM>=120 and b12x
        importable. OPT-IN (default off): the b12x *sparse* MLA kernel is slower
        than the BF16 dense latent SDPA for the latent path's DENSE attention at
        all context lengths tested, and FP8 re-quant of c_kv on the 2.25bpw quant
        degrades greedy generation (see GLM/experiment_result.md 2026-06-25 Step
        B). Enable with GLM_MLA_B12X_LATENT=1 to experiment; decode then uses the
        b12x kernel, else falls back to BF16 latent SDPA."""
        if os.environ.get("GLM_MLA_B12X_LATENT", "0") != "1":
            return False
        device = torch.device(device)
        if device.type != "cuda":
            return False
        cap = torch.cuda.get_device_capability(device)
        if (cap[0] * 10 + cap[1]) < 120:
            return False
        try:
            import b12x  # noqa: F401
            return True
        except ImportError:
            return False

    def _b12x_extend_skip_device(self) -> bool:
        raw = os.environ.get("GLM_B12X_EXTEND_SKIP_DEVICES", "")
        if not raw:
            return False
        dev = torch.device(self.device)
        if dev.type != "cuda" or dev.index is None:
            return False
        skips = {item.strip() for item in raw.split(",") if item.strip()}
        return str(dev.index) in skips

    def _b12x_sparse_decode(self):
        """Whether the latent b12x kernel should attend over the DSA indexer's
        selected top-k keys (fixed width = glm_indexer_topk) instead of dense
        arange. Active when GLM_DSA_SPARSE is on AND this checkpoint carries an
        indexer (full layers compute the selection; shared layers reuse the
        previous full layer's selection threaded through params)."""
        if os.environ.get("GLM_DSA_SPARSE", "0") == "0":
            return False
        return getattr(self, "glm_indexer_present", False) and self.glm_indexer_topk > 0

    def _ensure_b12x_decode_plan(self):
        """Lazily allocate the b12x scratch plan/storage + the fixed-width uint8
        FP8 cache and indices buffer, sized once for the full cache capacity.

        The indices WIDTH is held constant across decode calls: the SM120
        cute-DSL kernel specializes on the width + num_splits, so a
        per-token-changing width triggers a ~1-2 s recompile every token. Only
        the runtime active length (swa_topk_lengths) varies. Dense decode fixes
        the width to max_tokens (arange); DSA sparse decode fixes it to
        index_topk (2048) and rewrites the buffer per token with the selected
        positions (see forward_cache_latent_b12x)."""
        if self._b12x_plan is not None:
            return
        self._ensure_b12x_cache()
        from b12x.integration.sparse_mla_scratch import B12XSparseMLAScratchCaps, plan_sparse_mla_scratch
        max_tokens = self.cache_layers[0].max_num_tokens if self.cache_layers else 0
        idx_width = self.glm_indexer_topk if self._b12x_sparse_decode() else max_tokens
        caps = B12XSparseMLAScratchCaps(
            device=self.device, num_q_heads=self.num_heads, max_q_rows=1, max_batch=1,
            max_width=idx_width, max_kv_rows=max_tokens,
            head_dim=self.kv_lora_rank + self.qk_rope_head_dim,
            v_head_dim=self.kv_lora_rank,
            max_chunks_per_row=max(8, max_tokens // 64), page_size=64, mode="decode",
        )
        plan = plan_sparse_mla_scratch(caps)
        (spec,) = plan.scratch_specs()
        self._b12x_storage = torch.zeros(spec.shape, dtype=spec.dtype, device=self.device)
        self._b12x_plan = plan

    def _ensure_b12x_graph_state(self):
        """Lazy static input buffers for the graphed b12x decode: a fixed-address
        q ([1,H,576] bf16) and active length ([1] int32). The selected-indices
        buffer is already fixed-address (self._b12x_idx, written in place by the
        indexer before replay)."""
        if self._b12x_static_q is None:
            self._b12x_static_q = torch.zeros(
                1, self.num_heads,
                self.kv_lora_rank + self.qk_rope_head_dim,
                dtype=torch.bfloat16, device=self.device)
            self._b12x_static_active = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._b12x_graph = None
            self._b12x_graph_pv = None

    def _b12x_decode_graphed(self, q: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """CUDA-graph the steady b12x sparse MLA decode (grid + merge custom ops).

        Per nsys/torch.profiler (2026-06-25) the dominant per-layer decode cost is
        ~376 us/layer of CPU dispatch INSIDE the b12x custom ops (cute-DSL
        from_dlpack + arg build), which Python memoization cannot touch. A graph
        captures the whole grid+merge launch sequence once and replays it, removing
        ALL per-launch CPU dispatch. Proven bit-identical + 2.7x per-call in
        GLM/probe_b12x_graph_capture.py.

        Captured once on the first sparse decode token after a side-stream warmup
        (which JIT-compiles the cute kernel). Per-token inputs live at fixed
        addresses: static_q (copied each token), self._b12x_idx (rewritten in
        place by the indexer OUTSIDE the graph), static_active (length; read
        in-kernel via the per-token-length path so its value may vary). Replay
        returns the workspace output view (self._b12x_graph_pv)."""
        from b12x.attention.mla.kernel import run_unified_decode
        self._ensure_b12x_graph_state()
        sq, sa = self._b12x_static_q, self._b12x_static_active
        dev = self.device

        def _run():
            binding = self._b12x_plan.bind(
                scratch=self._b12x_storage, q=sq, selected_indices=self._b12x_idx,
                cache_seqlens_int32=sa, nsa_cache_seqlens_int32=sa)
            return run_unified_decode(
                q_all=sq, swa_k_cache=self._b12x_cache, swa_indices=self._b12x_idx,
                swa_topk_lengths=sa, workspace=binding.scratch,
                sm_scale=self.sm_scale, swa_page_size=64, forced_num_splits=1)

        # Graph capture does NOT inherit the caller's torch.cuda.device() context
        # (the layer-split forward pins it for the non-graph op, but the graph
        # capture on a non-zero device index otherwise captures on cuda:0 and the
        # custom op's from_dlpack rejects cross-device export). Establish the
        # device explicitly + capture on a dedicated stream on that device.
        with torch.cuda.device(dev):
            if not self._segment_graph_active:
                sa.copy_(active)
            else:
                sq.copy_(q)
                return _run()
            if self._b12x_graph is None:
                sq.copy_(q)

                # Warm up (JIT-compile the cute kernel) on a side stream.
                warm = torch.cuda.Stream(device=dev)
                warm.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        _run()
                torch.cuda.current_stream(dev).wait_stream(warm)
                # Capture on a dedicated capture stream bound to this device.
                cap = torch.cuda.Stream(device=dev)
                cap.wait_stream(torch.cuda.current_stream(dev))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=cap):
                    self._b12x_graph_pv = _run()
                torch.cuda.current_stream(dev).wait_stream(cap)
                self._b12x_graph = graph
            else:
                sq.copy_(q)
                self._b12x_graph.replay()
        return self._b12x_graph_pv

    def _ensure_b12x_cache(self):
        """Allocate ONLY the persistent uint8 FP8 cache + fixed-width indices
        (needed for packing every forward, prefill + decode). The kernel scratch
        /plan (_ensure_b12x_decode_plan) is deferred to first decode so the
        prefill memory footprint stays minimal on the tight layer-split."""
        if self._b12x_cache is not None:
            return
        max_tokens = self.cache_layers[0].max_num_tokens if self.cache_layers else 0
        assert max_tokens > 0, "b12x path requires an attached cache"
        packed_width = self.kv_lora_rank + (self.kv_lora_rank // _MLA_FP8_GROUP) * 4 + self.qk_rope_head_dim * 2
        self._b12x_cache = torch.zeros(max_tokens, 1, packed_width, dtype=torch.uint8, device=self.device)
        if self._b12x_sparse_decode():
            # DSA sparse: fixed-width index_topk buffer, zero-init (stale slots
            # past swa_topk_lengths are never read). Forward_cache_latent_b12x
            # overwrites [0, k_sel] each decode token with the indexer selection.
            self._b12x_idx = torch.zeros(1, self.glm_indexer_topk, dtype=torch.int32, device=self.device)
        else:
            self._b12x_idx = torch.arange(max_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)

    def _b12x_pack_new(self, c_kv: torch.Tensor, k_rope: torch.Tensor, cs: int, seqlen: int):
        """Pack the seqlen just-projected latent rows into the persistent uint8
        cache at logical positions [cs, cs+seqlen). Called for every forward
        (prefill + decode) so the cache stays in sync incrementally."""
        self._ensure_b12x_cache()
        packed = None
        if os.environ.get("GLM_TRITON_PACK", "0") == "1" and seqlen == 1 \
                and not self._prefill_graph_active and not self._segment_graph_active:
            # Fused Triton kernel (decode-only, t=1): absmax+quantize+pack+
            # uint8 cache write in one launch. ~3x faster than the PyTorch path
            # (14us vs 48us isolated). Prefill (seqlen>1) uses the vectorized
            # PyTorch path which is faster for batch sizes.
            with torch.cuda.device(self.device):
                from GLM.triton_pack_kernel import fused_pack_b12x
                fused_pack_b12x(c_kv.squeeze(0), k_rope.squeeze(0),
                               self._b12x_cache, cs)
        else:
            packed = _pack_mla_kv(c_kv.squeeze(0), k_rope.squeeze(0))
            if self._prefill_graph_active or self._segment_graph_active:
                if self._prefill_graph_active:
                    self._ensure_prefill_graph_cs(self.device)
                    graph_cs = self._prefill_graph_cs
                else:
                    self._ensure_latent_graph_idx(self.device)
                    graph_cs = self._latent_graph_idx
                rows = graph_cs.to(torch.long) + \
                    torch.arange(seqlen, device=self.device, dtype=torch.long)
                self._b12x_cache[:, 0, :].index_copy_(0, rows, packed)
            else:
                self._b12x_cache[cs : cs + seqlen, 0, :] = packed

    def _forward_cache_absorbed_b12x(self, Q: torch.Tensor, L: int) -> torch.Tensor:
        """Fused b12x SM120 FP8 decode kernel for a single new token.
        Q: [1, H, 1, 576] float (absorbed, rotated). Returns output [1, 1, hidden].
        Attends over the persistent uint8 cache rows [0, L) (the just-packed token
        included) using the fixed-width indices buffer + runtime active length."""
        self._ensure_b12x_decode_plan()
        from b12x.attention.mla.kernel import run_unified_decode
        q = Q[:, :, 0, :].contiguous().to(torch.bfloat16)               # [1,H,576] bf16
        seqlen = torch.tensor([L], dtype=torch.int32, device=self.device)
        binding = self._b12x_plan.bind(
            scratch=self._b12x_storage, q=q, selected_indices=self._b12x_idx,
            cache_seqlens_int32=seqlen, nsa_cache_seqlens_int32=seqlen,
        )
        pv = run_unified_decode(
            q_all=q, swa_k_cache=self._b12x_cache, swa_indices=self._b12x_idx,
            swa_topk_lengths=seqlen, workspace=binding.scratch,
            sm_scale=self.sm_scale, swa_page_size=64, forced_num_splits=1,
        )                                                              # [1,H,512] bf16
        out = torch.einsum("rhd,hod->ro", pv.float(), self.W_out_abs_h)   # [1, hidden]
        return out.unsqueeze(0)                                        # [1,1,hidden]

    def forward_cache_latent_b12x(self, Q: torch.Tensor, x: torch.Tensor, q_resid: torch.Tensor,
                                 L: int, params: dict) -> torch.Tensor:
        """Fused b12x SM120 FP8 decode kernel for the LATENT path, single new
        token. This is `_forward_cache_absorbed_b12x` with the latent V-sink:
        the kernel returns the same pv [1,H,512] bf16 (attention weights already
        applied to the FP8-cached c_kv latent), but instead of folding it through
        the broken stored product W_out_abs_h, we runtime-decompress through the
        SEPARATE dequantized wv_b slice (pv @ wv_b -> [H,256]) and then the
        fused-quant o_proj — exactly _latent_attention_out's runtime expansion,
        no stored product (so no quant-error compounding). Q is the latent
        rotated query [1,H,1,576] from _project_latent + _latent_rope (NOT the
        absorbed precomputed B_h); the kernel is Q-source-agnostic.

        Step 3 (DSA sparse): when _b12x_sparse_decode() is active the kernel
        gathers only the indexer's selected top-k keys instead of dense arange.
        The indices WIDTH is fixed at index_topk (kernel specializes on width);
        each decode token we run the Step-1 indexer (_glm_dsa_topk, full layers
        compute + publish via params, shared layers reuse) and load its [1, k_sel]
        selected positions into the fixed-width buffer, passing swa_topk_lengths =
        k_sel = min(index_topk, L). The indexer itself runs BF16; only the MLA
        QK+PV over the selected keys uses the FP8 cache."""
        from b12x.attention.mla.kernel import run_unified_decode
        # The b12x custom op's from_dlpack checks torch.cuda.current_device(),
        # but the layer-split forward does not set it (plain torch ops use the
        # tensor device implicitly). Pin the device for the plan + kernel launch.
        with torch.cuda.device(self.device):
            self._ensure_b12x_decode_plan()
            q = Q[:, :, 0, :].contiguous().to(torch.bfloat16)               # [1,H,576]
            if self._b12x_sparse_decode():
                # Fresh sequence: drop stale per-request indexer/top-k state.
                cs = _cache_seqlen_host(params)  # sync-free host read
                if cs == 0:
                    self._glm_begin_sequence()
                with _region("idx_topk"):
                    sel = self._glm_dsa_topk(x, q_resid, params, L, persist = True)  # [1, k_sel] int32
                assert sel is not None, \
                    "b12x sparse decode selected no indices (indexer missing?)"
                k_sel = sel.shape[1]                                      # min(index_topk, L)
                self._b12x_idx[:, :k_sel] = sel.to(self.device)
                active = torch.tensor([k_sel], dtype=torch.int32, device=self.device)
            else:
                active = torch.tensor([L], dtype=torch.int32, device=self.device)
            with _region("b12x_kernel"):
                if os.environ.get("GLM_B12X_DECODE_GRAPH", "0") == "1" and self._b12x_sparse_decode():
                    # CUDA-graph the grid+merge launch sequence (captured once,
                    # replayed per token). Bit-identical to the non-graph op;
                    # removes the ~376us/layer of per-launch cute-DSL dispatch.
                    pv = self._b12x_decode_graphed(q, active)
                else:
                    binding = self._b12x_plan.bind(
                        scratch=self._b12x_storage, q=q, selected_indices=self._b12x_idx,
                        cache_seqlens_int32=active, nsa_cache_seqlens_int32=active,
                    )
                    pv = run_unified_decode(
                        q_all=q, swa_k_cache=self._b12x_cache, swa_indices=self._b12x_idx,
                        swa_topk_lengths=active, workspace=binding.scratch,
                        sm_scale=self.sm_scale, swa_page_size=64, forced_num_splits=1,
                    )                                                              # [1,H,512] bf16
        # V-decompress: pv[0] is [H,512] -> [H,1,512]; einsum with wv_b -> [H,1,256]
        with _region("v_decompress"):
            pv_h = pv[0].float().unsqueeze(1)                              # [H,1,512]
            out_h = torch.einsum("hsd,hed->hse", pv_h, self.wv_b.float())  # [H,1,256]
            out = out_h.permute(1, 0, 2).contiguous().reshape(
                1, self.num_heads * self.v_head_dim)                        # [1, H*256]
            out = out.unsqueeze(0).half()                                   # [1,1,H*256]
        with _region("o_proj"):
            return self.o_proj.forward(out, params)                         # [1,1,hidden]

    def _b12x_extend_clamp_selection(self, sel: torch.Tensor, L: int) -> torch.Tensor:
        """Clamp verifier selections against the replay-time live length."""
        if self._segment_graph_active:
            self._ensure_decode_graph_T(sel.device)
            live_max = self._decode_graph_T.to(sel.dtype) - 1
            return torch.minimum(sel.clamp_min(0), live_max)
        return sel.clamp(0, L - 1)

    def forward_cache_latent_b12x_extend(self, Q: torch.Tensor, x: torch.Tensor,
                                        q_resid: torch.Tensor, cs: int,
                                        seqlen: int, L: int, params: dict) -> torch.Tensor:
        """Fused b12x SM120 sparse PREFILL over the FP8 latent cache.

        The prefill analogue of forward_cache_latent_b12x (decode): it replaces
        the O(N^2) Python matmul+softmax attention loop in forward_cache_latent
        with b12x's single-pass fused sparse MLA prefill (run_unified_prefill),
        which gathers ONLY the DSA indexer's top-k keys per query token ->
        O(N*k) with k=index_topk(2048), so per-token prefill cost stays ~flat
        with context instead of O(N). This is the only lever that fixes the
        long-context prefill collapse (pf_attn grew 58->96% of prefill at 4k->32k;
        see GLM/HANDOVER_prefill_optimization.md Lever 0).

        run_unified_prefill is SPARSE-ONLY (no dense extend path): it attends
        token i over the slots topk_indices[i], reading the persistent uint8 FP8
        cache (self._b12x_cache, packed every forward by _b12x_pack_new). The
        selection comes from the DSA indexer (_glm_dsa_topk, cache_only=False so
        the full [s,nH,T] scoring + topk runs at prefill).

        CAUSAL correctness: the kernel does NOT impose its own causal mask (it
        has no token-position info); causality lives entirely in the selection.
        The indexer masks positions > cs+i to -inf before topk, so sel[i] is
        causal-first (real-scored causal positions ahead of -inf future ones).
        We pad to the kernel's fixed width index_topk and pass a per-token
        topk_length = min(k_sel, cs+i+1) so each token attends to exactly its
        causal selections -- matching the torch sparse path (causal mask + DSA
        mask) bit-for-bit in which slots are attended.

        Returns [1, s, hidden] via the SAME runtime V-decompress (pv @ wv_b) +
        fused-quant o_proj tail as forward_cache_latent_b12x / the torch prefill.
        D_V=512 = kv_lora_rank (the latent c_kv), so the kernel output pv is
        exactly out_pv in the torch path before the wv_b einsum."""
        from b12x.attention.mla.prefill import run_unified_prefill
        with torch.cuda.device(self.device):
            # Fresh sequence: drop stale per-request indexer/top-k state. This
            # reset sits below the b12x return in forward_cache_latent, so the
            # extend path must do it itself.
            if cs == 0:
                self._glm_begin_sequence()
            target_verify_window = glm_target_verify_enabled(params) and seqlen > 1
            with _region("tv_idx" if target_verify_window else "pf_idx"):
                sel = self._glm_dsa_shared_topk_window(
                    x, q_resid, params, cs, seqlen, L)
                if sel is None:
                    sel = self._glm_dsa_topk(x, q_resid, params, L, persist = True,
                                             cache_only = False)        # [s, k_sel] int32
                    if (
                        target_verify_window and
                        _env_flag("GLM_MTP_VERIFY_SHARED_TOPK") and
                        self.glm_indexer_wq_b is not None and
                        sel is not None
                    ):
                        self._glm_idx_cached_topk = sel[:1].contiguous()
                        self._glm_idx_cached_topk_pos = int(cs)
            assert sel is not None, \
                "b12x extend prefill needs a DSA selection (GLM_DSA_SPARSE=1 + " \
                "a full indexer layer upstream); got None"
            s = sel.shape[0]
            k_sel = int(sel.shape[1])                                 # min(topk, L)
            width = self.glm_indexer_topk                             # fixed = 2048 (MG gate)
            # Fixed-width index buffer [s, width]; stale slots past k_sel are
            # masked by topk_length below (init to 0 = slot 0, never read).
            forward_idx_event = _mtp_sf_begin_event(self.device) if target_verify_window else None
            idx = torch.zeros(s, width, dtype = torch.int32, device = self.device)
            idx[:, :k_sel] = self._b12x_extend_clamp_selection(
                sel.to(self.device), L
            )
            # Belt-and-suspenders sanitize the destination buffer too. On the
            # completed 8-GPU rig, cuda:2 has occasionally surfaced invalid
            # int32 slots after the source-clamped assignment under memory
            # pressure; b12x treats every valid-length slot as an address.
            idx.copy_(self._b12x_extend_clamp_selection(idx, L))
            # Per-token valid count = causal selections. Local token i is at
            # global position cs+i, so it may attend to positions [0 .. cs+i]
            # = cs+i+1 slots, capped by how many the indexer returned (k_sel).
            arange_s = torch.arange(s, device = self.device, dtype = torch.int32)
            if self._prefill_graph_active:
                self._ensure_prefill_graph_cs(self.device)
                cs_for_len = self._prefill_graph_cs.to(torch.int32)
            elif self._segment_graph_active:
                self._ensure_latent_graph_idx(self.device)
                cs_for_len = self._latent_graph_idx.to(torch.int32)
            else:
                cs_for_len = cs
            topk_length = torch.clamp(arange_s + (cs_for_len + 1), max = k_sel)   # [s] int32
            _mtp_sf_end_event("forward_idx", forward_idx_event, self.device)
            q_all = Q.squeeze(0).permute(1, 0, 2).contiguous() \
                .to(torch.bfloat16)                                   # [s, H, 576] bf16
            if os.environ.get("GLM_B12X_EXTEND_TRACE", "0") != "0":
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                print(
                    f"[B12X EXTEND TRACE] layer={self.layer_idx} dev={self.device} "
                    f"cs={cs} seqlen={seqlen} L={L} s={s} k_sel={k_sel} "
                    f"idx_shape={tuple(idx.shape)} idx_min={int(idx.min().item())} "
                    f"idx_max={int(idx.max().item())} len_min={int(topk_length.min().item())} "
                    f"len_max={int(topk_length.max().item())} "
                    f"q_shape={tuple(q_all.shape)} cache_shape={tuple(self._b12x_cache.shape)} "
                    f"mem_free={free_b / (1024 ** 3):.2f}GiB/{total_b / (1024 ** 3):.2f}GiB",
                    flush=True,
                )
                if os.environ.get("GLM_B12X_EXTEND_TRACE_SYNC", "0") != "0":
                    torch.cuda.synchronize(self.device)
            with _region("b12x_kernel"):
                b12x_event = _mtp_sf_begin_event(self.device) if target_verify_window else None
                pv, _lse = run_unified_prefill(
                    q = q_all,
                    kv_cache = self._b12x_cache,
                    topk_indices = idx,
                    sm_scale = self.sm_scale,
                    page_block_size = 64,
                    topk_length = topk_length,
                )                                                    # pv [s, H, 512] bf16
                _mtp_sf_end_event("b12x_prefill", b12x_event, self.device)
            # DEBUG: validate the kernel's attention output (pv) against the
            # torch-sparse reference computed on the SAME selection + causal
        # logic, reading the BF16 latent cache. The diff isolates FP8 re-quant
        # noise (expected ~1e-2 relative) from a selection/causal bug (which
        # would show a large/structural mismatch). pv_h [H, s, 512] vs ref
        # out_pv [H, s, 512].
        debug_layers_raw = os.environ.get("GLM_B12X_EXTEND_DEBUG_LAYERS", "").strip()
        debug_layers = {
            int(x) for x in debug_layers_raw.split(",") if x.strip().lstrip("-").isdigit()
        }
        debug_this_layer = (
            os.environ.get("GLM_B12X_EXTEND_DEBUG", "0") == "1" and
            (not debug_layers or self.layer_idx in debug_layers)
        )
        if debug_this_layer:
            block_table = get_for_device(params, "block_table", self.device)
            k_cache = self._get_k_cache_from_params(
                params, get_for_device(params, "cache_seqlens", self.device), block_table)
            latent = self._latent_read_paged(k_cache, L, block_table).float()   # [L,576]
            V = latent[:, : self.kv_lora_rank]                                 # [L,512]
            lt = latent.t()                                                   # [576, L]
            Qh = Q.squeeze(0).float()                                         # [H,s,576]
            dev = Qh.device
            ref = torch.empty(self.num_heads, s, self.kv_lora_rank,
                              dtype=torch.float, device=dev)                  # [H,s,512]
            for qs in range(0, s, 32):
                qe = min(qs + 32, s)
                scores = torch.matmul(Qh[:, qs:qe, :], lt) * self.sm_scale     # [H, qsub, L]
                iq = torch.arange(qe - qs, device=dev).unsqueeze(1) + cs + qs
                ik = torch.arange(L, device=dev).unsqueeze(0)
                scores = scores + torch.where(ik <= iq, 0.0, float("-inf"))
                scores = self._glm_dsa_mask_scores(scores, qs, qe, sel, L)
                attn = torch.softmax(scores, dim=-1)
                ref[:, qs:qe] = torch.matmul(attn, V)
            pv_ref = pv.permute(1, 0, 2).float()                              # [H,s,512]
            diff = (pv_ref - ref).abs()
            print(f"[B12X EXTEND DEBUG] layer {self.layer_idx} cs={cs} s={s} "
                  f"L={L} k_sel={k_sel}: pv vs torch-sparse ref "
                  f"max|d|={diff.max().item():.4f} "
                  f"rel={diff.mean().item()/max(ref.abs().mean().item(),1e-9):.4f}",
                  flush=True)
        # runtime V-decompress (pv @ wv_b) once over the whole chunk -- same tail
        # as forward_cache_latent_b12x / the torch prefill pf_vdec + pf_oproj.
        # pv from the kernel is [s, H, 512] (tokens-first); permute to [H, s, 512]
        # to match the decode/torch einsum layout ("hsd,hed->hse").
        with _region("pf_vdec"):
            pv_h = pv.permute(1, 0, 2).float()                  # [H, s, 512]
            out_h = torch.einsum("hsd,hed->hse", pv_h, self.wv_b.float())  # [H, s, 256]
            out = out_h.permute(1, 0, 2).contiguous().reshape(
                seqlen, self.num_heads * self.v_head_dim)             # [s, H*256]
            out = out.unsqueeze(0).half()                             # [1, s, H*256]
        with _region("pf_oproj"):
            return self.o_proj.forward(out, params)
        """Fold kv_b into the query (B_h) and output (W_out_abs_h) projections.
        Mirrors GLM/test_mla_absorbed.py::build_absorbed_weights (proven exact).
        Computed once at load in float32 from the loaded fp16 weights."""
        H = self.num_heads
        w_qb = self._get_absorption_weight(self.q_b_proj).view(H, self.qk_head_dim, self.q_lora_rank)            # [H,256,2048]
        w_kvb = self._get_absorption_weight(self.kv_b_proj).view(H, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)  # [H,448,512]
        w_o = self._get_absorption_weight(self.o_proj).view(self.hidden_size, H, self.v_head_dim)                # [6144,H,256]
        w_qb, w_kvb, w_o = w_qb.float(), w_kvb.float(), w_o.float()

        W_qb_nope = w_qb[:, : self.qk_nope_head_dim, :]       # [H,192,2048]
        W_qb_rope = w_qb[:, self.qk_nope_head_dim :, :]       # [H,64,2048]   (not absorbed)
        W_kvb_nope = w_kvb[:, : self.qk_nope_head_dim, :]     # [H,192,512]
        W_kvb_v = w_kvb[:, self.qk_nope_head_dim :, :]        # [H,256,512]
        W_o_h = w_o.permute(1, 0, 2)                          # [H,6144,256]

        # B_h = W_kvb_nope^T @ W_qb_nope        -> [H,512,2048]  (replaces q_b nope)
        # W_out_abs_h = W_o_h @ W_kvb_v          -> [H,6144,512]  (replaces o_proj)
        self.B_h = torch.matmul(W_kvb_nope.transpose(1, 2), W_qb_nope).contiguous()
        self.W_out_abs_h = torch.matmul(W_o_h, W_kvb_v).contiguous()
        self.W_qb_rope_h = W_qb_rope.contiguous()

    def _project_absorbed(self, x: torch.Tensor, params: dict):
        """q_a / kv_a projections only; return absorbed queries and the latent.
        Q_nope: [1,H,s,512], Q_rope: [1,H,s,64] (unrotated), c_kv: [1,s,512], k_rope: [1,s,64]."""
        c_q = self.q_a_proj.forward(x, params)
        c_q = self.q_a_layernorm.forward(c_q, params, out_dtype = torch.half).float()                  # [1,s,2048] float
        Q_nope = torch.einsum("bsd,hod->bhso", c_q, self.B_h)                                          # [1,H,s,512]
        Q_rope = torch.einsum("bsd,hod->bhso", c_q, self.W_qb_rope_h)                                 # [1,H,s,64]
        kv_a = self.kv_a_proj_with_mqa.forward(x, params)
        kv_a = kv_a[..., : self.kv_a_proj_with_mqa.out_features_unpadded]                              # [1,s,576]
        c_kv, k_rope = kv_a.split([self.kv_lora_rank, self.qk_rope_head_dim], dim = -1)              # [1,s,512],[1,s,64]
        c_kv = self.kv_a_layernorm.forward(c_kv, params, out_dtype = torch.half)                      # [1,s,512]
        return Q_nope, Q_rope, c_kv, k_rope

    def _absorbed_rope(self, Q_nope, Q_rope, k_rope, params):
        """Interleaved RoPE on the 64-dim rope subspace. Returns Q [1,H,s,576] and
        the shared rotated k_rope [1,s,64] (latent V = c_kv needs no RoPE)."""
        # The RoPE kernel (ext.rope) runs in half; the absorbed query math runs in float.
        Q_rope = Q_rope.permute(0, 2, 1, 3).contiguous().half()           # [1,s,H,64]
        Q_rope, k_rope_exp = self._apply_rope(Q_rope, k_rope, params)     # both [1,s,H,64] half
        Q_rope = Q_rope.permute(0, 2, 1, 3).float()                      # [1,H,s,64]
        k_rope = k_rope_exp[:, :, 0, :].float()                          # [1,s,64] (shared over heads)
        Q = torch.cat([Q_nope, Q_rope], dim = -1)                        # [1,H,s,576] float
        return Q, k_rope

    def forward_nc_absorbed(self, x, bsz, seqlen, params):
        """Absorbed no-cache causal forward (quant calibration / sanity check)."""
        assert bsz == 1, "Absorbed MLA path currently supports batch size 1"
        Q_nope, Q_rope, c_kv, k_rope = self._project_absorbed(x, params)
        Q, k_rope = self._absorbed_rope(Q_nope, Q_rope, k_rope, params)
        latent = torch.cat([c_kv, k_rope], dim = -1).squeeze(0)          # [s,576]
        V = latent[:, : self.kv_lora_rank]                                # [s,512]
        Qh = Q.squeeze(0)                                                # [H,s,576]
        scores = torch.matmul(Qh, latent.t()) * self.sm_scale            # [H,s,s]
        device = Qh.device
        iq = torch.arange(seqlen, device = device).unsqueeze(1)
        ik = torch.arange(seqlen, device = device).unsqueeze(0)
        scores = scores + torch.where(ik <= iq, 0.0, float("-inf"))
        attn = torch.softmax(scores, dim = -1)
        PV = torch.matmul(attn, V)                                       # [H,s,512]
        out = torch.einsum("hsd,hod->so", PV, self.W_out_abs_h)          # [s,6144]
        return out.unsqueeze(0)

    def forward_cache_absorbed(self, x, bsz, seqlen, params):
        """Absorbed cached forward: stores the 576-wide latent cache and attends
        over [0 .. cache_seqlens+seqlen). Prefill (seqlen>1) is causal; decode
        (seqlen==1) is dense. Single-sequence (bsz==1) for now."""
        assert bsz == 1, "Absorbed MLA cache path currently supports batch size 1"
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)
        cs = _cache_seqlen_host(params)  # sync-free host read (avoids per-layer GPU .item())

        Q_nope, Q_rope, c_kv, k_rope = self._project_absorbed(x, params)
        Q, k_rope = self._absorbed_rope(Q_nope, Q_rope, k_rope, params)   # Q[1,H,s,576], k_rope[1,s,64]

        latent_new = torch.cat([c_kv, k_rope], dim = -1)                  # [1,s,576]
        if self._segment_graph_active:
            self.latent_cache.index_copy_(0, self._latent_graph_idx, latent_new.squeeze(0))
        else:
            self.latent_cache[cs : cs + seqlen].copy_(latent_new.squeeze(0))  # write at logical positions
        if self._b12x_wanted:
            self._b12x_pack_new(c_kv, k_rope, cs, seqlen)                 # mirror into uint8 FP8 cache

        L = cs + seqlen

        # Decode (seqlen==1): fused b12x SM120 FP8 kernel when available. The
        # 4a torch path below remains the prefill path and the b12x-disabled
        # decode oracle (GLM_MLA_B12X_DECODE=0).
        if seqlen == 1 and self._b12x_wanted:
            return self._forward_cache_absorbed_b12x(Q, L)

        latent = self.latent_cache[:L]                                    # [L,576]
        V = latent[:, : self.kv_lora_rank]                               # [L,512]

        Qh = Q.squeeze(0)                                                # [H,s,576]
        scores = torch.matmul(Qh, latent.t()) * self.sm_scale           # [H,s,L]
        if seqlen > 1:
            # prefill: new token i (global pos cs+i) attends to K[0 .. cs+i]
            device = Qh.device
            iq = torch.arange(seqlen, device = device).unsqueeze(1) + cs  # [s,1]
            ik = torch.arange(L, device = device).unsqueeze(0)            # [1,L]
            scores = scores + torch.where(ik <= iq, 0.0, float("-inf"))   # broadcasts over heads
        attn = torch.softmax(scores, dim = -1)
        PV = torch.matmul(attn, V)                                       # [H,s,512]
        out = torch.einsum("hsd,hod->so", PV, self.W_out_abs_h)          # [s,6144]
        return out.unsqueeze(0)

    # ------------------------------------------------------------------
    # Phase 2.2 latent-MLA path (universal, correct on quant)
    # ------------------------------------------------------------------

    @staticmethod
    def _latent_mode_env() -> bool:
        """Latent MLA is opt-in via the GLM_MLA_MODE=latent env flag. It is a
        process-level constant, so it is safe to read it both at construction
        (to size the engine cache) and at load."""
        return os.environ.get("GLM_MLA_MODE", "").lower() == "latent"

    @staticmethod
    def _hybrid_sparse_prefill_dense_decode_env() -> bool:
        """Experimental serving mode: use b12x/DSA sparse prefill when available,
        but force dense BF16 latent attention for single-token decode."""
        return os.environ.get("GLM_HYBRID_SPARSE_PREFILL_DENSE_DECODE", "0") != "0"

    def _latent_capable(self, device: torch.device) -> bool:
        """Latent path is plain-torch matmul attention over the 576-wide MQA
        latent, so it runs on every CUDA arch (Ampere/Ada/Blackwell) — that
        universality is the whole point of Phase A. Activated via
        GLM_MLA_MODE=latent. Returns True for any CUDA device."""
        return torch.device(device).type == "cuda"

    def _latent_write_paged(self, k_cache, latent_new, cs, seqlen, block_table,
                            block_table_cpu=None):
        """Write seqlen new 576-wide latent rows into the paged engine cache at
        logical positions [cs, cs+seqlen), following the block_table. bsz==1.
        k_cache: [num_pages, PAGE_SIZE, 1, 576] half (the engine cache 'k').
        latent_new: [seqlen, 576] half.

        block_table_cpu: the CPU-side page indices for this chunk, read
        sync-free from params["block_table"] before entering the GPU path.
        Reading the GPU block_table's .item() per page boundary would force a
        cudaStreamSynchronize each iteration, serializing the F7 prefill pipeline
        wavefront (and adding CPU dispatch cost even when sequential). When
        provided, the loop below is fully sync-free; when None, falls back to
        the old per-page .item() path (one sync per page boundary)."""
        if self._prefill_graph_active or self._segment_graph_active:
            if self._prefill_graph_active:
                self._ensure_prefill_graph_cs(k_cache.device)
                graph_cs = self._prefill_graph_cs
            else:
                self._ensure_latent_graph_idx(k_cache.device)
                graph_cs = self._latent_graph_idx
            rows = graph_cs.to(torch.long) + \
                torch.arange(seqlen, device=k_cache.device, dtype=torch.long)
            page_off = torch.div(rows, PAGE_SIZE, rounding_mode="floor")
            tok_off = rows - page_off * PAGE_SIZE
            pages = block_table[0].to(k_cache.device, dtype=torch.long).index_select(0, page_off)
            k_cache[pages, tok_off, 0, :] = latent_new
            return
        if block_table_cpu is not None:
            bt = block_table_cpu
            pos = cs
            q = 0
            while q < seqlen:
                page_off = pos // PAGE_SIZE
                tok_off = pos % PAGE_SIZE
                chunk = min(PAGE_SIZE - tok_off, seqlen - q)
                page = bt[page_off]
                k_cache[page, tok_off:tok_off + chunk, 0, :] = latent_new[q:q + chunk]
                pos += chunk
                q += chunk
            return
        # Fallback (old path): GPU .item() per page boundary.
        bt = block_table[0]
        pos = cs
        q = 0
        while q < seqlen:
            page_off = pos // PAGE_SIZE
            tok_off = pos % PAGE_SIZE
            chunk = min(PAGE_SIZE - tok_off, seqlen - q)
            page = int(bt[page_off].item())
            k_cache[page, tok_off:tok_off + chunk, 0, :] = latent_new[q:q + chunk]
            pos += chunk
            q += chunk

    def _latent_read_paged(self, k_cache, L, block_table):
        """Gather the first L logical latent rows from the paged engine cache into
        a contiguous [L, 576] half tensor. bsz==1."""
        num_pages = (L + PAGE_SIZE - 1) // PAGE_SIZE
        bt = block_table[0, :num_pages].to(k_cache.device, dtype=torch.long)
        gathered = k_cache[bt]                                   # [num_pages, PAGE_SIZE, 1, 576]
        return gathered.reshape(num_pages * PAGE_SIZE, 576)[:L]

    def _indexer_write_paged(self, indexer_cache, k, cs, seqlen, block_table):
        """Write logical GLM indexer rows through one request's block table."""
        if self._prefill_graph_active or self._segment_graph_active:
            if self._prefill_graph_active:
                self._ensure_prefill_graph_cs(indexer_cache.device)
                graph_cs = self._prefill_graph_cs
            else:
                self._ensure_latent_graph_idx(indexer_cache.device)
                graph_cs = self._latent_graph_idx
            pos = graph_cs.to(torch.long) + torch.arange(
                seqlen, device=indexer_cache.device, dtype=torch.long
            )
        else:
            pos = torch.arange(
                cs, cs + seqlen, device=indexer_cache.device, dtype=torch.long
            )
        page_off = torch.div(pos, PAGE_SIZE, rounding_mode="floor")
        tok_off = pos - page_off * PAGE_SIZE
        bt = block_table[0].to(indexer_cache.device, dtype=torch.long)
        pages = bt.index_select(0, page_off)
        indexer_cache[pages, tok_off, :] = k

    @staticmethod
    def _indexer_read_paged(indexer_cache, L, block_table):
        """Gather one request's logical indexer prefix into contiguous order."""
        num_pages = (L + PAGE_SIZE - 1) // PAGE_SIZE
        bt = block_table[0, :num_pages].to(indexer_cache.device, dtype=torch.long)
        return indexer_cache[bt].reshape(-1, indexer_cache.shape[-1])[:L]

    def _latent_contig_enabled(self) -> bool:
        """Default-off serving/benchmark option for bsz==1 decode.

        GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1 is the productized name. The older
        GLM_LATENT_CONTIG_CACHE=1 alias is kept so existing experiment commands
        remain reproducible. The flag must stay fixed for the lifetime of a
        sequence, and the mode supports exactly one active sequence per layer
        instance. It only helps the BF16 latent attention path. It may coexist
        with b12x sparse prefill, which keeps its separate packed cache.
        """
        return _env_flag("GLM_MLA_SINGLE_SEQ_CONTIG_CACHE") or _env_flag("GLM_LATENT_CONTIG_CACHE")

    def _latent_decode_einsum_fp16(self, seqlen: int) -> bool:
        """Opt-in experiment: use fp16 math for decode-only q_abs/v_decompress.

        Default stays fp32 because this affects logits. The gate is decode-only
        so prefill/cache construction remains unchanged while we measure the M=1
        path highlighted by the A0 inventory.
        """
        return seqlen == 1 and _env_flag("GLM_MLA_DECODE_EINSUM_FP16")

    def _glm_dsa_gather_cache_clear(self):
        """Drop per-layer gathered-latent reuse state for DSA gather decode."""
        self._glm_gather_cached_topk = None
        self._glm_gather_cached_topk_pos = -1
        self._glm_gather_cached_latent = None
        self._glm_gather_cached_L = -1

    def _glm_begin_sequence(self):
        """Reset per-sequence GLM DSA/indexer state at cache position 0.

        Serving can run multiple independent requests through the same loaded
        MLA module. Any cached top-k or CUDA graph that depends on the previous
        sequence's indexer K-cache must not survive into the next request.
        """
        self._glm_idx_kcache = None
        self._glm_idx_kcache_len = 0
        self._glm_idx_workspace_mode = None
        self._glm_idx_slab_rows = 0
        self._glm_idx_slab_capacity = 0
        self._glm_idx_slab_owners = None
        self._glm_idx_slab_lens = None
        self._glm_idx_cached_topk = None
        self._glm_idx_cached_topk_pos = -1
        self._glm_dsa_gather_cache_clear()
        # The fixed-shape indexer prefix graph captures temporary storage used
        # by the quantized projection path. Request-level reset may release
        # that storage back to the global tensor cache while this module still
        # owns the CUDAGraph and its raw addresses. Reusing the graph on the
        # next sequence then reads/writes recycled storage. Drop the capture
        # and its output views; the first decode token lazily recaptures it
        # against the new sequence's live allocations.
        self._idx_graph = None
        self._idx_out_q = None
        self._idx_out_k = None
        self._idx_out_wp = None
        self._idx_tail_graphs = {}
        self._idx_tail_outs = {}
        self._idx_score_graph = None

    def rewind_speculative(self, num_tokens: int):
        """
        Rewind GLM DSA side caches after speculative verification rejects draft
        tokens. The generator rewinds the paged latent cache separately; this
        handles the MLA module's append-only indexer K-cache and cached top-k.
        """
        if num_tokens <= 0:
            return
        if self._glm_idx_kcache is not None:
            self._glm_idx_kcache_len = max(0, self._glm_idx_kcache_len - num_tokens)
        self._glm_idx_cached_topk = None
        self._glm_idx_cached_topk_pos = -1
        self._glm_dsa_gather_cache_clear()

    # ------------------------------------------------------------------
    # Per-segment CUDA-graph decode support (GLM_MLA_DECODE_GRAPH=1)
    # ------------------------------------------------------------------

    def _decode_graph_enabled(self) -> bool:
        """Gate for the per-segment decode graph. Dense BF16 latent decode only
        (no b12x, no DSA sparse), single sequence, seqlen==1."""
        return _env_flag("GLM_MLA_DECODE_GRAPH")

    def _decode_graph_bucket(self, L: int, cap: int | None = None) -> int:
        """Power-of-2 bucket width >= L, optionally clamped to a cache cap."""
        W = 1 << max(11, (L - 1).bit_length())
        if cap is None:
            cap = (self._latent_contig_cache.shape[0]
                   if self._latent_contig_cache is not None else W)
        return min(W, cap)

    def _ensure_decode_graph_T(self, device):
        """Fixed-address [1] int32 device tensor holding the live T (= cs + 1)
        for the current decode token. The graph reads this on replay to mask
        stale rows past T in the padded bucket. Copy T in before replay."""
        if self._decode_graph_T is None or self._decode_graph_T.device != device:
            self._decode_graph_T = torch.zeros(1, dtype=torch.int32, device=device)

    def _decode_graph_set_T(self, T: int):
        """Write the live T into the static device tensor (before graph replay).
        MUST run eagerly (outside the captured region): the segment graph wraps
        the whole layer loop, so a fill_ inside forward_cache_latent would be
        captured with the capture-time T and never update on replay. The eager
        pre-replay step in _forward_ls_graph_core calls this before replay()."""
        self._ensure_decode_graph_T(self.device)
        self._decode_graph_T.fill_(T)

    def _ensure_latent_graph_idx(self, device):
        """Fixed-address [1] int64 device tensor: the destination row for the
        graph-safe latent cache write (index_copy_). Its VALUE (not address) is
        set eagerly before each replay to the current cs."""
        if self._latent_graph_idx is None or self._latent_graph_idx.device != device:
            self._latent_graph_idx = torch.zeros(1, dtype=torch.int64, device=device)

    def _decode_graph_set_cs(self, cs: int):
        """Write the live cs into the static latent-graph index tensor (before
        graph replay). Called eagerly from _forward_ls_graph_core."""
        self._ensure_latent_graph_idx(self.device)
        self._latent_graph_idx.fill_(cs)

    def _segment_graph_bind_state(
        self, T_dev, cs_dev, active_dev, T: int, score_capacity: int | None = None
    ):
        """Bind all graph consumers to this layer's fixed-address state."""
        self._segment_graph_state_T = T_dev
        self._segment_graph_state_cs = cs_dev
        self._segment_graph_state_active = active_dev
        self._decode_graph_T = T_dev
        self._latent_graph_idx = cs_dev
        if self._glm_idx_kcache is not None:
            self._glm_idx_kcache_len = T
            max_tokens = score_capacity or self._glm_idx_kcache.shape[0]
            # Grow-only, sized to the full workspace: batch mode (slab
            # capacity) and single-sequence mode (full capacity) must share
            # one stable allocation. Reallocating per mode changed a pointer
            # that live bucket graphs had captured.
            if self._idx_score_out is None or self._idx_score_out.shape[0] < max_tokens:
                self._idx_score_out = torch.empty(
                    max(max_tokens, self._glm_idx_kcache.shape[0]),
                    dtype=torch.float, device=self.device,
                )
                self._idx_score_graph = None
            if self._idx_score_tdev is not T_dev:
                self._idx_score_tdev = T_dev
                self._idx_score_graph = None
        if self._b12x_sparse_decode() and self._b12x_cache is not None:
            self._ensure_b12x_graph_state()
            if self._b12x_static_active is not active_dev:
                self._b12x_static_active = active_dev
                self._b12x_graph = None
        # _idx_static_pos stays module-private: the graphed indexer prefix
        # reads cs via a recorded copy from _latent_graph_idx instead of
        # aliasing generator-owned graph state. Aliasing left the private
        # prefix graph holding (and eager steps writing through) a pointer
        # into a replaceable graph pool; after the concurrent graph was
        # replaced this surfaced as Xid-31 reads at the freed address
        # (2026-07-15 pointer trace).

    def _segment_graph_bind_shared_state(self, T_dev, cs_dev, active_dev, T: int):
        """Bind the known-unsafe pointer-aliasing diagnostic state."""
        self._segment_graph_bind_state(T_dev, cs_dev, active_dev, T)

    def _segment_graph_unbind_state(self):
        """Restore lazily allocated private scalars after an env mode switch."""
        if self._segment_graph_state_T is None:
            return
        self._segment_graph_state_T = None
        self._segment_graph_state_cs = None
        self._segment_graph_state_active = None
        self._decode_graph_T = None
        self._latent_graph_idx = None
        self._idx_score_tdev = None
        self._idx_score_graph = None
        self._idx_static_x = None
        self._idx_static_qr = None
        self._idx_static_pos = None
        self._idx_graph = None
        self._idx_out_q = None
        self._idx_out_k = None
        self._idx_out_wp = None
        self._b12x_static_q = None
        self._b12x_static_active = None
        self._b12x_graph = None
        self._b12x_graph_pv = None

    def _segment_graph_ensure_coalesced_state(self, attns, device, T: int):
        """Allocate and bind persistent private state slices for one segment."""
        topks = tuple(attn.glm_indexer_topk for attn in attns)
        n = len(attns)
        needs_alloc = (
            self._segment_graph_coalesced_T_all is None or
            self._segment_graph_coalesced_T_all.device != device or
            self._segment_graph_coalesced_T_all.numel() != n or
            self._segment_graph_coalesced_topks != topks
        )
        if needs_alloc:
            self._segment_graph_coalesced_T_all = torch.zeros(n, dtype=torch.int32, device=device)
            self._segment_graph_coalesced_cs_all = torch.zeros(n, dtype=torch.int64, device=device)
            self._segment_graph_coalesced_active_all = torch.zeros(n, dtype=torch.int32, device=device)
            self._segment_graph_coalesced_topk_all = torch.tensor(topks, dtype=torch.int32, device=device)
            self._segment_graph_coalesced_topks = topks
            self._segment_graph_coalesced_views = tuple(
                (
                    self._segment_graph_coalesced_T_all[i:i + 1],
                    self._segment_graph_coalesced_cs_all[i:i + 1],
                    self._segment_graph_coalesced_active_all[i:i + 1],
                )
                for i in range(n)
            )
        for attn, state in zip(attns, self._segment_graph_coalesced_views):
            attn._segment_graph_bind_state(*state, T)
        return (
            self._segment_graph_coalesced_T_all,
            self._segment_graph_coalesced_cs_all,
            self._segment_graph_coalesced_active_all,
            self._segment_graph_coalesced_topk_all,
        )

    def _segment_graph_ensure_batch_state(
        self, attns, device, batch_size: int, capacity: int | None = None
    ):
        """Allocate stable per-layer/per-request state for the B-bucket graphs.

        Backing tensors are sized ONCE for `capacity` rows (the generator's
        max batch), never per active batch width: every B1..B4 bucket graph
        captures row views of the same fixed-address arrays, so admissions
        and drains change staged CONTENT, not captured pointers. Sizing per
        active B (the pre-2026-07-15 behavior) reallocated this state on
        every width change, invalidating all sibling bucket graphs and
        forcing the per-wave recapture churn measured in the three-wave
        gate."""
        topks = tuple(attn.glm_indexer_topk for attn in attns)
        rows = max(int(batch_size), int(capacity or 0))
        shape = (len(attns), topks)
        needs_alloc = (
            self._segment_graph_batch_T_all is None or
            self._segment_graph_batch_T_all.device != device or
            self._segment_graph_batch_shape != shape or
            self._segment_graph_batch_T_all.shape[1] < rows
        )
        if needs_alloc:
            n, b = len(attns), rows
            self._segment_graph_batch_T_all = torch.zeros(
                n, b, dtype=torch.int32, device=device
            )
            self._segment_graph_batch_cs_all = torch.zeros(
                n, b, dtype=torch.int64, device=device
            )
            self._segment_graph_batch_active_all = torch.zeros(
                n, b, dtype=torch.int32, device=device
            )
            self._segment_graph_batch_topk_all = torch.tensor(
                topks, dtype=torch.int32, device=device
            ).view(n, 1)
            self._segment_graph_batch_shape = shape
            self._segment_graph_batch_views = tuple(
                tuple(
                    (
                        self._segment_graph_batch_T_all[layer, row:row + 1],
                        self._segment_graph_batch_cs_all[layer, row:row + 1],
                        self._segment_graph_batch_active_all[layer, row:row + 1],
                    )
                    for row in range(b)
                )
                for layer in range(n)
            )
        for attn, row_views in zip(attns, self._segment_graph_batch_views):
            attn._segment_graph_batch_row_views = row_views
        return (
            self._segment_graph_batch_T_all,
            self._segment_graph_batch_cs_all,
            self._segment_graph_batch_active_all,
            self._segment_graph_batch_topk_all,
        )

    def _segment_graph_bind_batch_row(self, row: int, T: int):
        """Bind the fixed scalar addresses captured for one compact batch row."""
        if self._segment_graph_batch_row_views is None:
            raise RuntimeError("concurrent segment graph row state is not staged")
        try:
            state = self._segment_graph_batch_row_views[int(row)]
        except IndexError as exc:
            raise RuntimeError(
                f"concurrent segment graph row {row} exceeds staged batch state"
            ) from exc
        score_capacity = (
            self._glm_idx_slab_capacity
            if self._glm_idx_slab_capacity > 0 else None
        )
        self._segment_graph_bind_state(
            *state, int(T), score_capacity=score_capacity
        )
        self._segment_graph_active = True

    def _segment_graph_set_sparse_state(self, T: int):
        """Legacy per-layer staging used when shared state is disabled."""
        if self._glm_idx_kcache is not None:
            self._glm_idx_kcache_len = T
            max_tokens = self._glm_idx_kcache.shape[0]
            if self._idx_score_tdev is None or self._idx_score_out is None \
                    or self._idx_score_out.shape[0] < max_tokens:
                self._idx_score_tdev = torch.zeros(1, dtype=torch.int32, device=self.device)
                self._idx_score_out = torch.empty(max_tokens, dtype=torch.float, device=self.device)
                self._idx_score_graph = None
            self._idx_score_tdev.fill_(T)
        if self._b12x_sparse_decode() and self._b12x_cache is not None:
            self._ensure_b12x_graph_state()
            self._b12x_static_active.fill_(min(self.glm_indexer_topk, T))
        if self._idx_static_pos is not None:
            self._idx_static_pos.fill_(T - 1)

    def _decode_graph_latent(self, latent_contig, L: int):
        """Return the padded latent view [W, 576] and the bucket width W for the
        graphable attention. Reads the contig cache up to W (fixed shape); stale
        rows [T:W] are masked later via _decode_graph_T.

        T is set here when running eagerly (not inside a CUDA-graph capture): the
        bucketed attention path without the segment graph needs T set every token.
        When the segment graph IS active, _decode_graph_set_per_token (in
        _forward_ls_graph_core) sets T eagerly before capture/replay; a fill_
        inside the captured forward would be captured with a stale value, so we
        skip it when torch.cuda.is_current_stream_capturing()."""
        W = self._decode_graph_bucket(L)
        if not torch.cuda.is_current_stream_capturing():
            self._decode_graph_set_T(L)
        # latent_contig is _latent_contig_cache[:L]; read the fixed [:W] slice.
        # The buffer is preallocated and address-stable (grown once at cs==0).
        return self._latent_contig_cache[:W].half(), W

    # Prefill graph device scalars (F7, GLM_PREFILL_PIPELINE_GRAPH=1)

    def _ensure_prefill_graph_cs(self, device):
        """Fixed-address [1] int64 device tensor for graph-safe multi-chunk
        prefill. The graph wraps the entire layer loop; any Python-int cs used
        in slicing/indexing becomes a capture-time constant. This scalar is
        filled eagerly before capture/replay by `_prefill_graph_set_cs`, and
        read inside captured tensor expressions so replay can use the current
        chunk's cs."""
        if self._prefill_graph_cs is None or self._prefill_graph_cs.device != device:
            self._prefill_graph_cs = torch.zeros(1, dtype=torch.int64, device=device)

    def _prefill_graph_set_cs(self, cs: int):
        """Write the live cs into the static prefill-graph cs tensor (before
        graph capture/replay). Called eagerly from _prefill_graph_get_or_capture
        before each chunk's capture/replay."""
        self._ensure_prefill_graph_cs(self.device)
        self._prefill_graph_cs.fill_(cs)

    def _latent_contig_memory_bytes(self, capacity_tokens: int, element_size: int) -> int:
        width = self.kv_lora_rank + self.qk_rope_head_dim
        return int(capacity_tokens) * width * int(element_size)

    def _log_latent_contig_cache(self, capacity_tokens: int, element_size: int):
        global _LATENT_CONTIG_LOGGED_CONFIGS
        width = self.kv_lora_rank + self.qk_rope_head_dim
        n_layers = getattr(self.config, "num_hidden_layers", None)
        key = (int(capacity_tokens), width, int(element_size), int(n_layers) if n_layers else None)
        if key in _LATENT_CONTIG_LOGGED_CONFIGS:
            return
        _LATENT_CONTIG_LOGGED_CONFIGS.add(key)
        per_layer = self._latent_contig_memory_bytes(capacity_tokens, element_size)
        per_layer_gib = per_layer / (1024 ** 3)
        if n_layers:
            total_gib = per_layer_gib * int(n_layers)
            total_msg = f"; approx model extra={total_gib:.2f} GiB over {int(n_layers)} MLA layers"
        else:
            total_msg = ""
        alias_msg = " (legacy GLM_LATENT_CONTIG_CACHE alias active)" if _env_flag("GLM_LATENT_CONTIG_CACHE") else ""
        print(
            "[GLM] GLM_MLA_SINGLE_SEQ_CONTIG_CACHE enabled"
            f"{alias_msg}: capacity={capacity_tokens} tokens, width={width}, "
            f"extra={per_layer_gib:.3f} GiB/layer{total_msg}. "
            "The normal paged cache is still allocated; use only for single-sequence serving/benchmarks.",
            flush = True,
        )

    def _latent_write_read_contig(self, latent_new, cs, seqlen, capacity_tokens):
        L = cs + seqlen
        width = self.kv_lora_rank + self.qk_rope_head_dim
        cap = max(int(capacity_tokens), L)
        if (
            self._latent_contig_cache is None or
            self._latent_contig_cache.device != latent_new.device or
            self._latent_contig_cache.dtype != latent_new.dtype or
            self._latent_contig_cache.shape[0] < cap
        ):
            old = self._latent_contig_cache
            if old is None and cs > 0:
                raise RuntimeError(
                    "GLM_MLA_SINGLE_SEQ_CONTIG_CACHE was enabled mid-sequence "
                    "without an in-process contiguous latent prefix. Enable it "
                    "before prefill, keep it fixed for the sequence lifetime, "
                    "or disable it for prompt-cache/resume paths."
                )
            new = torch.empty((cap, width), device=latent_new.device, dtype=latent_new.dtype)
            if old is not None and old.device == new.device and old.dtype == new.dtype and cs > 0:
                n = min(cs, old.shape[0], new.shape[0])
                new[:n].copy_(old[:n])
            self._latent_contig_cache = new
            self._latent_contig_cache_capacity_tokens = cap
            self._log_latent_contig_cache(cap, latent_new.element_size())
        # If cs == 0, this fresh sequence overwrites the readable prefix; stale
        # tail rows may remain allocated but are never returned below.
        #
        # Graph-safety (GLM_MLA_DECODE_GRAPH): a Python-int slice [cs:L] bakes
        # the capture-time cs into the captured kernel, so on replay the write
        # lands at the wrong row. For steady-state decode (seqlen==1) under the
        # decode graph, write via index_copy_ with a fixed-address index tensor
        # whose VALUE is set eagerly before each replay (_latent_graph_idx). This
        # is CUDA-graph-safe (validated: the write target is read from the index
        # tensor value at replay time). The eager pre-replay step in
        # _forward_ls_graph_core fills _latent_graph_idx with the current cs.
        if self._segment_graph_active:
            rows = self._latent_graph_idx.to(torch.long) + torch.arange(
                seqlen, device=latent_new.device, dtype=torch.long
            )
            self._latent_contig_cache.index_copy_(0, rows, latent_new)
        else:
            self._latent_contig_cache[cs:L].copy_(latent_new)
        return self._latent_contig_cache[:L]

    def _ensure_latent(self):
        """Lazily dequantize kv_b's nope/v slices (once, half) on first use. The
        576-wide latent cache is NOT allocated here: in latent mode the engine
        cache IS sized to the 1 x 576 latent footprint (see __init__), and
        forward_cache_latent reads/writes it directly. There are NO weight
        products, only two standalone dequantized slices, so the per-layer
        quant error does not compound."""
        if self._latent_wanted and not self._latent_ready:
            self._compute_latent_weights()
            self._latent_ready = True

    def _compute_latent_weights(self):
        """Dequantize kv_b's nope/v slices (wk_b/wv_b) ONCE as half tensors,
        stored SEPARATELY (never as a cross-weight product). q_b and o_proj stay
        as fused-quant forwards (exactly what decompressed uses), so the latent
        path matches decompressed's precision AND avoids the weight-product
        compounding (B_h = kv_b^T @ q_b, W_out_abs = o @ kv_b) that makes
        absorbed numerically broken on quant. Memory: only ~30 MB/layer."""
        H = self.num_heads
        w_kvb = self._get_absorption_weight(self.kv_b_proj).view(
            H, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)   # [H,448,512]
        self.wk_b = w_kvb[:, : self.qk_nope_head_dim, :].contiguous().half() # [H,192,512]
        self.wv_b = w_kvb[:, self.qk_nope_head_dim :, :].contiguous().half() # [H,256,512]

    def _project_latent(self, x: torch.Tensor, params: dict):
        """Q via fused-quant q_b (same precision decompressed uses), then
        runtime-absorb kv_b's nope slice into Q (q_nope @ wk_b, dequant-once
        half, NO product); KV latent via fused-quant kv_a + norm. Returns
        q_nope_abs [1,H,s,512] (float), q_rope [1,s,H,64] (half, unrotated),
        c_kv [1,s,512] (half, normalized), k_rope [1,s,64] (half)."""
        bsz, seqlen, _ = x.shape
        with _region("lat.q_a"):
            c_q = self.q_a_proj.forward(x, params)
            self._segment_graph_attention_trace(params, "mla_q_a", c_q)
        with _region("lat.q_a_norm"):
            c_q = self.q_a_layernorm.forward(c_q, params, out_dtype = torch.half)
            self._segment_graph_attention_trace(params, "mla_q_a_norm", c_q)
        with _region("lat.q_b"):
            q = self.q_b_proj.forward(c_q, params)[..., : self.q_b_proj.out_features_unpadded]  # [1,s,H*256]
            q = q.view(bsz, seqlen, self.num_heads, self.qk_head_dim)
            self._segment_graph_attention_trace(params, "mla_q_b", q)
            q_nope = q[..., : self.qk_nope_head_dim]          # [1,s,H,192]
            q_rope = q[..., self.qk_nope_head_dim :]          # [1,s,H,64]
        # runtime absorption of kv_b-nope into Q (dequant-once half slice, NO product)
        with _region("lat.q_abs"):
            mode = _f9_non_sm120_matmul_mode_for_device(self.device)
            decode_style_verify = glm_target_verify_enabled(params) and _env_flag("GLM_MLA_DECODE_EINSUM_FP16")
            fp16_math = self._latent_decode_einsum_fp16(seqlen) or decode_style_verify
            decode_bmm = seqlen == 1 and fp16_math and _env_flag("GLM_MLA_DECODE_BMM")
            if fp16_math:
                # q_nope and wk_b are already fp16 here; this path keeps fp16
                # math instead of upcasting both operands to fp32.
                if decode_bmm:
                    if bsz == 1:
                        q_nope_hsd = q_nope.permute(0, 2, 1, 3).reshape(
                            self.num_heads, seqlen, self.qk_nope_head_dim
                        )
                        q_nope_abs = torch.bmm(
                            q_nope_hsd, self.wk_b
                        ).float().unsqueeze(0)
                    else:
                        q_nope_hsd = q_nope.permute(0, 2, 1, 3).reshape(
                            bsz * self.num_heads, seqlen,
                            self.qk_nope_head_dim,
                        )
                        wk_b = self.wk_b.unsqueeze(0).expand(
                            bsz, -1, -1, -1
                        ).reshape(
                            bsz * self.num_heads,
                            self.qk_nope_head_dim,
                            self.kv_lora_rank,
                        )
                        q_nope_abs = torch.bmm(q_nope_hsd, wk_b).float().view(
                            bsz, self.num_heads, seqlen, self.kv_lora_rank
                        )
                else:
                    q_nope_abs = torch.einsum("bshd,hde->bshe", q_nope, self.wk_b).float()
            elif mode == "bf16":
                q_nope_abs = torch.einsum(
                    "bshd,hde->bshe", q_nope.to(torch.bfloat16), self.wk_b.to(torch.bfloat16)
                ).float()
            else:
                with _tf32_matmul(mode == "tf32"):
                    q_nope_abs = torch.einsum("bshd,hde->bshe", q_nope.float(), self.wk_b.float())  # [1,s,H,512]
            if not decode_bmm:
                q_nope_abs = q_nope_abs.permute(0, 2, 1, 3)   # [1,H,s,512]
            self._segment_graph_attention_trace(params, "mla_q_abs", q_nope_abs)
            self._segment_graph_attention_trace(params, "mla_q_rope_raw", q_rope)
        with _region("lat.kv_a"):
            kv_a = self.kv_a_proj_with_mqa.forward(x, params)[..., : self.kv_a_proj_with_mqa.out_features_unpadded]
            c_kv, k_rope = kv_a.split([self.kv_lora_rank, self.qk_rope_head_dim], dim = -1)
        with _region("lat.kv_norm"):
            c_kv = self.kv_a_layernorm.forward(c_kv, params, out_dtype = torch.half)          # [1,s,512]
        return q_nope_abs, q_rope, c_kv, k_rope, c_q

    def _latent_rope(self, q_nope_abs, q_rope, k_rope, params):
        """Interleaved RoPE on the 64-d rope subspace. Returns Q [1,H,s,576]
        (float) = cat(absorbed-nope, rotated-rope), and the shared rotated
        k_rope [1,s,64] (float). The latent c_kv V needs no RoPE."""
        q_rope, k_rope_exp = self._apply_rope(q_rope, k_rope, params)   # both [1,s,H,64] half
        q_rope = q_rope.permute(0, 2, 1, 3).float()                    # [1,H,s,64]
        self._segment_graph_attention_trace(params, "mla_q_rope", q_rope)
        k_rope = k_rope_exp[:, :, 0, :].float()                        # [1,s,64]
        Q = torch.cat([q_nope_abs, q_rope], dim = -1)                  # [1,H,s,576] float
        return Q, k_rope

    def _latent_attention_out(self, attn, V, seqlen):
        """Apply the attention weights to the 512-d latent V, then runtime-
        decompress through kv_b's v slice (pv @ wv_b, dequant-once half, NO
        product) -> [1, s, H*v_head_dim] half, ready for fused-quant o_proj.
        The permute(1,0,2) is required: out_h is head-major [H,s,256] and must
        become token-major [s,H,256] before flattening to [s, H*256] for o_proj."""
        PV = torch.matmul(attn, V)                                       # [H,s,512] float
        out_h = torch.einsum("hsd,hed->hse", PV, self.wv_b.float())    # [H,s,256] float  (wv_b:[H,256,512])
        out = out_h.permute(1, 0, 2).contiguous().reshape(seqlen, self.num_heads * self.v_head_dim)
        return out.unsqueeze(0).half()                                   # [1,s,H*256] half

    def _concurrent_attention_epilog(self, row_inputs, params):
        """Batch the fixed-width sparse decode epilog after row-local gathers."""
        Qh = torch.stack([item[0] for item in row_inputs], dim=0)
        latent = torch.stack([item[1] for item in row_inputs], dim=0)
        mode = _f9_non_sm120_matmul_mode_for_device(Qh.device)
        gath = latent.to(torch.bfloat16) if mode == "bf16" else latent.float()
        q_mm = Qh.squeeze(2)
        if mode == "bf16":
            q_mm = q_mm.to(torch.bfloat16)
        with _region("pf_attn"):
            with _tf32_matmul(mode == "tf32"):
                scores = torch.bmm(q_mm, gath.transpose(1, 2)) * self.sm_scale
            if mode == "bf16":
                scores = scores.float()
            attn = torch.softmax(scores, dim=-1)
            with _tf32_matmul(mode == "tf32"):
                out_pv = torch.bmm(
                    attn.to(torch.bfloat16) if mode == "bf16" else attn,
                    gath[:, :, : self.kv_lora_rank],
                ).float()
        with _region("pf_vdec"):
            if _env_flag("GLM_MLA_DECODE_EINSUM_FP16"):
                out_h = torch.bmm(
                    out_pv.half().permute(1, 0, 2),
                    self.wv_b.transpose(1, 2),
                ).float().permute(1, 0, 2)
            elif mode == "bf16":
                out_h = torch.bmm(
                    out_pv.to(torch.bfloat16).permute(1, 0, 2),
                    self.wv_b.to(torch.bfloat16).transpose(1, 2),
                ).float().permute(1, 0, 2)
            else:
                with _tf32_matmul(mode == "tf32"):
                    out_h = torch.bmm(
                        out_pv.permute(1, 0, 2),
                        self.wv_b.float().transpose(1, 2),
                    ).permute(1, 0, 2)
            out = out_h.contiguous().reshape(
                Qh.shape[0], 1, self.num_heads * self.v_head_dim
            ).half()
        with _region("pf_oproj"):
            return self.o_proj.forward(out, params)

    def _segment_graph_attention_trace(self, params, event, tensor):
        records = params.get("_ls_graph_debug_stage_refs")
        layers = params.get("_ls_graph_debug_stage_layers")
        if records is None or not layers or self.layer_idx not in layers:
            return
        if (
            not torch.cuda.is_current_stream_capturing()
            and not params.get("_ls_graph_debug_allow_eager_trace", False)
        ):
            return
        records.append({
            "layer": self.layer_idx,
            "event": event,
            "tensor": tensor.detach().clone(),
        })

    # ------------------------------------------------------------------ #
    # Phase 3: GLM DSA indexer (GLM_DSA_SPARSE). Math validated bit-exact
    # vs HF GlmMoeDsaIndexer in GLM/test_dsa_indexer_vs_hf.py.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _glm_rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim = -1)

    @staticmethod
    def _glm_indexer_apply_rope(x, cos, sin, interleaved):
        """Apply indexer RoPE to x [s, heads, rope_dim]."""
        if interleaved:
            c = cos[..., : cos.shape[-1] // 2].unsqueeze(1)
            sn = sin[..., : sin.shape[-1] // 2].unsqueeze(1)
            x1, x2 = x[..., 0::2], x[..., 1::2]
            return torch.cat([x1 * c - x2 * sn, x2 * c + x1 * sn], dim = -1)
        c = cos.unsqueeze(1)
        sn = sin.unsqueeze(1)
        return x * c + MLA._glm_rotate_half(x) * sn

    def _glm_dsa_topk(self, x, q_resid, params, L, persist, cache_only=False):
        """Return the DSA top-k selection [s, topk] int32 for this forward, or
        None to stay dense. Full layers compute it (and publish it for the next
        shared layer via params["_glm_dsa_topk"]); shared layers reuse it.

        cache_only: during dense prefill (masking off) the selection is never
        consumed, so a full layer just APPENDS its indexer keys to the K-cache
        (cheap: wk + k_norm + rope) and returns None -- skipping the expensive
        [s, nH, T] scoring + topk. The K-cache is all decode needs."""
        if os.environ.get("GLM_DSA_SPARSE", "0") == "0":
            return None
        trace_topk = os.environ.get("GLM_DSA_TOPK_TRACE", "0") != "0"

        def _set_topk_meta(topk, reused, pos):
            if topk is None:
                return
            params["_glm_dsa_topk_meta"] = {
                "producer_layer": self.layer_idx,
                "producer_device": str(self.device),
                "producer_L": int(L),
                "producer_pos": int(pos),
                "reused": bool(reused),
                "shape": tuple(topk.shape),
            }
            if trace_topk:
                try:
                    tmin = int(topk.min().item())
                    tmax = int(topk.max().item())
                except Exception:
                    tmin = tmax = -1
                print(
                    f"[DSA TOPK TRACE] produce layer={self.layer_idx} dev={self.device} "
                    f"L={int(L)} pos={int(pos)} shape={tuple(topk.shape)} "
                    f"min={tmin} max={tmax} reused={bool(reused)}",
                    flush=True,
                )

        if os.environ.get("GLM_DSA_DEBUG") and not getattr(self, "_dbg_topk_logged", False):
            self._dbg_topk_logged = True
            print(f"[DSA DEBUG] _glm_dsa_topk layer {self.layer_idx} L={L} "
                  f"indexer_registered={self.glm_indexer_wq_b is not None} "
                  f"topk_cfg={self.glm_indexer_topk}", flush=True)
        if self.glm_indexer_wq_b is not None:
            # Match the native GLM-5.2 IndexCache schedule used by HF,
            # SGLang, and vLLM: every full-indexer layer computes a fresh
            # selection for the current token, then following shared-indexer
            # layers reuse that selection through params. index_topk_freq and
            # index_skip_topk_offset describe the layer pattern; they are not a
            # license to reuse a selection across autoregressive positions.
            topk = self._glm_indexer_forward(x, q_resid, params, persist, cache_only, L)
            if topk is not None:
                params["_glm_dsa_topk"] = topk
                params["_glm_dsa_topk_reused"] = False
                pos = int(L) - 1 if persist and x.shape[1] == 1 else -1
                params["_glm_dsa_topk_pos"] = pos
                # Retain the latest full-layer result for the separate,
                # explicitly gated MTP shared-topk experiments. Normal target
                # decode never consumes this cache.
                if pos >= 0:
                    self._glm_idx_cached_topk = topk
                    self._glm_idx_cached_topk_pos = pos
                _set_topk_meta(topk, False, pos)
            return topk
        topk = params.get("_glm_dsa_topk")
        target_device = torch.device(f"cuda:{self.device}") if isinstance(self.device, int) else self.device
        if topk is not None and topk.device != target_device:
            # Shared-indexer layers can cross segment/device boundaries. The
            # reused top-k tensor is not part of the hidden-state copy, so there
            # is no implicit inter-device stream dependency for it. Without a
            # source sync, cuda:N can observe partially-written/corrupt indices
            # from cuda:N-1 on the completed rig, which later trips b12x/gather.
            if topk.is_cuda:
                torch.cuda.synchronize(topk.device)
            cpu_bounce = topk.is_cuda and target_device.type == "cuda" and should_cpu_bounce_cuda_pair(
                topk.device.index,
                target_device.index,
                force_env="GLM_DSA_TOPK_CPU_BOUNCE",
                pairs_env="GLM_DSA_TOPK_CPU_BOUNCE_PAIRS",
            )
            if cpu_bounce:
                topk = topk.cpu().to(target_device, non_blocking=False)
            else:
                topk = topk.to(target_device, non_blocking=False)
            params["_glm_dsa_topk"] = topk
        if trace_topk and topk is not None:
            meta = params.get("_glm_dsa_topk_meta", {})
            try:
                tmin = int(topk.min().item())
                tmax = int(topk.max().item())
            except Exception:
                tmin = tmax = -1
            print(
                f"[DSA TOPK TRACE] consume layer={self.layer_idx} dev={self.device} "
                f"L={int(L)} from_layer={meta.get('producer_layer')} "
                f"from_dev={meta.get('producer_device')} from_L={meta.get('producer_L')} "
                f"from_pos={meta.get('producer_pos')} shape={tuple(topk.shape)} "
                f"min={tmin} max={tmax}",
                flush=True,
            )
        return topk

    def _glm_dsa_shared_topk_window(self, x, q_resid, params, cs, seqlen, L):
        """Reuse the last decode DSA selection for a target-verify window.

        GLM-5.2 is trained with stale/shared indexer selections for MTP
        iteration. For short target-verify windows, append the window's indexer
        keys to the K-cache but skip scoring/topk, then broadcast the last
        decode selection to every row and inject the window's own positions so
        causality has a valid slot for the freshly appended rows.
        """
        if not _env_flag("GLM_MTP_VERIFY_SHARED_TOPK"):
            return None
        if not glm_target_verify_enabled(params) or seqlen <= 1:
            return None
        stats = _mtp_sf_stats_enabled()
        if stats:
            _MTP_SF_STATS["helper_calls"] += 1
        if self.glm_indexer_wq_b is None:
            if stats:
                _MTP_SF_STATS["shared_layer_passthrough"] += 1
            return self._glm_dsa_topk(x, q_resid, params, L, persist = True)

        layer_stats = _mtp_sf_layer_stats(self.layer_idx) if stats else None
        if stats:
            _MTP_SF_STATS["full_indexer_windows"] += 1
            layer_stats["full"] += 1
        cached = getattr(self, "_glm_idx_cached_topk", None)
        cached_pos = int(getattr(self, "_glm_idx_cached_topk_pos", -1))
        try:
            max_stale = int(os.environ.get(
                "GLM_MTP_VERIFY_SHARED_TOPK_MAX_STALE",
                str(max(1, getattr(self, "glm_indexer_topk_freq", 4))),
            ) or "4")
        except ValueError:
            max_stale = max(1, getattr(self, "glm_indexer_topk_freq", 4))
        stale = int(cs) - cached_pos
        if cached is None or cached_pos < 0:
            if stats:
                _MTP_SF_STATS["miss_missing"] += 1
                _MTP_SF_STATS["fallback_scored"] += 1
                layer_stats["missing"] += 1
                layer_stats["fallback"] += 1
            return None
        if stale < 1:
            if stats:
                _MTP_SF_STATS["miss_bad_state"] += 1
                _MTP_SF_STATS["fallback_scored"] += 1
                layer_stats["bad_state"] += 1
                layer_stats["fallback"] += 1
            return None
        if stale > max_stale:
            if stats:
                _MTP_SF_STATS["miss_stale"] += 1
                _MTP_SF_STATS["fallback_scored"] += 1
                layer_stats["stale"] += 1
                layer_stats["fallback"] += 1
            return None

        # Keep future full top-k recomputes correct: the selection is reused,
        # but the indexer K-cache must still receive this whole verify window.
        cache_event = _mtp_sf_begin_event(self.device)
        self._glm_indexer_forward(x, q_resid, params, True, cache_only = True)
        _mtp_sf_end_event("cache_append", cache_event, self.device)

        idx_event = _mtp_sf_begin_event(self.device)
        s = int(seqlen)
        width = int(self.glm_indexer_topk)
        k_cached = min(int(cached.shape[1]), width)
        idx = torch.zeros(s, width, dtype = torch.int32, device = self.device)
        base = cached[0, :k_cached].to(self.device).clamp(0, L - 1)
        if k_cached > 0:
            idx[:, :k_cached] = base.view(1, -1).expand(s, -1)

        for row in range(s):
            inject_n = min(row + 1, width)
            active = min(width, max(k_cached, min(L, int(cs) + row + 1)))
            start = max(0, active - inject_n)
            stop = min(width, start + inject_n)
            vals = torch.arange(
                int(cs),
                int(cs) + (stop - start),
                device = self.device,
                dtype = torch.int32,
            )
            idx[row, start:stop] = vals
        idx.clamp_(0, L - 1)
        _mtp_sf_end_event("idx_rebuild", idx_event, self.device)

        params["_glm_dsa_topk"] = idx
        params["_glm_dsa_topk_reused"] = True
        params["_glm_dsa_topk_pos"] = cached_pos
        params["_glm_dsa_topk_meta"] = {
            "producer_layer": self.layer_idx,
            "producer_device": str(self.device),
            "producer_L": int(L),
            "producer_pos": int(cached_pos),
            "reused": True,
            "shared_window": True,
            "shape": tuple(idx.shape),
        }
        if stats:
            _MTP_SF_STATS["hits"] += 1
            layer_stats["hits"] += 1
        if os.environ.get("GLM_MTP_VERIFY_SHARED_TOPK_TRACE", "0") != "0":
            print(
                f"[MTP SF TOPK] layer={self.layer_idx} dev={self.device} "
                f"cs={int(cs)} s={s} L={int(L)} cached_pos={cached_pos} "
                f"stale={stale} width={width}",
                flush=True,
            )
        return idx

    def _glm_indexer_cos_sin(self, positions, s):
        """Indexer cos/sin [s, rope_dim] with base=theta and duplicated freqs."""
        dim = self.glm_indexer_rope_dim
        inv_freq = 1.0 / (self.glm_indexer_theta ** (
            torch.arange(0, dim, 2, device = positions.device, dtype = torch.float) / dim))  # [dim/2]
        freqs = positions.float().unsqueeze(-1) * inv_freq              # [s, dim/2]
        emb = torch.cat([freqs, freqs], dim = -1)                       # [s, dim]
        return emb.cos(), emb.sin()

    def _glm_indexer_cache_update(
        self,
        k,
        persist,
        write_start=None,
        logical_end=None,
        cache_only=False,
        paged_cache=None,
        block_table=None,
        hydrate_from_paged=False,
        defer_paged_write=False,
        workspace_row=None,
        workspace_rows=None,
        workspace_owner=None,
    ):
        """Write new indexer keys [s, head_dim] to the per-layer cache and
        return the valid cache view [L, head_dim]. In no-cache mode (persist=False)
        the cache is just the current keys (T = s).

        The cache is a preallocated [max_tokens, head_dim] buffer written in place
        (no per-token torch.cat realloc/copy); _glm_idx_kcache_len tracks valid
        rows. The buffer is lazily allocated on first use and its address is stable
        for the rest of the sequence (a prerequisite for CUDA-graphing the
        indexer). Reset to None at a fresh sequence -> reallocates lazily.

        Eager writes use the caller's host-side token range rather than append
        order. This is required when prompt-cache reuse skips a full-page prefix:
        the module-global indexer cache may still be longer than the revived
        prefix, so the recomputed suffix must overwrite its true rows and shorten
        the logical view. Graph paths keep their existing device-staged row
        writes and manage their live length separately."""
        if not persist:
            return k
        kc = self._glm_idx_kcache
        if kc is None:
            head_dim = k.shape[-1]
            max_tokens = self.cache_layers[0].max_num_tokens if self.cache_layers else 0
            assert max_tokens > 0, "indexer cache_update requires an attached cache"
            kc = torch.zeros(max_tokens, head_dim, dtype=k.dtype, device=k.device)
            self._glm_idx_kcache = kc
            self._glm_idx_kcache_len = 0
            self._glm_idx_workspace_mode = None
            self._glm_idx_slab_rows = 0
            self._glm_idx_slab_capacity = 0
            self._glm_idx_slab_owners = None
            self._glm_idx_slab_lens = None
            self._glm_dsa_gather_cache_clear()
            # New buffer address: any captured tail graphs read the old address.
            self._idx_tail_graphs = {}
            self._idx_tail_outs = {}
            self._idx_score_graph = None   # score graph reads this kc base
        s = k.shape[0]
        old_len = self._glm_idx_kcache_len
        defer_paged_write = bool(
            defer_paged_write and
            paged_cache is not None and
            not self._prefill_graph_active and
            not self._segment_graph_active
        )
        concurrent_graph_workspace = bool(
            self._segment_graph_active
            and _env_flag("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH")
            and workspace_row is not None
            and workspace_rows is not None
            and int(workspace_rows) > 1
        )
        if concurrent_graph_workspace and (
            _env_flag("GLM_IDX_SCORE_KERNEL")
            or _env_flag("GLM_IDX_TAIL_GRAPH")
        ):
            raise RuntimeError(
                "concurrent segment graph requires captured Torch indexer tail"
            )
        use_graph_workspace_slab = bool(
            concurrent_graph_workspace
            and paged_cache is not None
        )
        if use_graph_workspace_slab:
            assert block_table is not None
            assert write_start is not None and logical_end is not None
            slab_row = int(workspace_row)
            slab_rows = int(workspace_rows)
            slab_capacity = kc.shape[0] // slab_rows
            if not 0 <= slab_row < slab_rows:
                raise RuntimeError("concurrent graph indexer slab row is invalid")
            if int(logical_end) > slab_capacity:
                raise RuntimeError(
                    "concurrent graph indexer slab capacity exceeded: "
                    f"logical_end={logical_end} capacity={slab_capacity}"
                )
            if (
                self._glm_idx_slab_rows != slab_rows
                or self._glm_idx_slab_capacity != slab_capacity
                or self._glm_idx_slab_owners is None
            ):
                raise RuntimeError(
                    "concurrent graph indexer slabs require one eager ownership "
                    "transition step before capture"
                )
            slab_start = slab_row * slab_capacity
            slab = kc[slab_start:slab_start + slab_capacity]
            self._indexer_write_paged(
                paged_cache, k, int(write_start), s, block_table
            )
            rows = self._latent_graph_idx.to(torch.long) + torch.arange(
                s, device=k.device, dtype=torch.long
            )
            slab.index_copy_(0, rows, k)
            self._glm_idx_workspace_mode = "slabs"
            width = self._decode_graph_bucket(int(logical_end), slab_capacity)
            return slab[:width]
        use_workspace_slab = bool(
            hydrate_from_paged
            and _env_flag("GLM_CONCURRENT_INDEXER_SLABS", default=True)
            and workspace_row is not None
            and workspace_rows is not None
            and workspace_owner is not None
            and int(workspace_rows) > 1
            and paged_cache is not None
            and not defer_paged_write
            and not self._segment_graph_active
            and not _env_flag("GLM_IDX_TAIL_GRAPH")
            and not _env_flag("GLM_IDX_SCORE_KERNEL")
        )
        if paged_cache is not None:
            assert block_table is not None
            assert write_start is not None and logical_end is not None
            if use_workspace_slab:
                slab_row = int(workspace_row)
                slab_rows = int(workspace_rows)
                slab_capacity = kc.shape[0] // slab_rows
                use_workspace_slab = bool(
                    0 <= slab_row < slab_rows
                    and int(logical_end) <= slab_capacity
                )
                if use_workspace_slab:
                    if (
                        self._glm_idx_slab_rows != slab_rows
                        or self._glm_idx_slab_capacity != slab_capacity
                        or self._glm_idx_slab_owners is None
                    ):
                        self._glm_idx_slab_rows = slab_rows
                        self._glm_idx_slab_capacity = slab_capacity
                        self._glm_idx_slab_owners = [None] * slab_rows
                        self._glm_idx_slab_lens = [0] * slab_rows
                    slab_start = slab_row * slab_capacity
                    slab = kc[slab_start:slab_start + slab_capacity]
                    owner_matches = (
                        self._glm_idx_slab_owners[slab_row] == workspace_owner
                    )
                    slab_len = self._glm_idx_slab_lens[slab_row]
                    self._indexer_write_paged(
                        paged_cache, k, int(write_start), s, block_table
                    )
                    if owner_matches and slab_len == int(write_start):
                        slab[int(write_start):int(logical_end)].copy_(k)
                    else:
                        slab[:int(logical_end)].copy_(
                            self._indexer_read_paged(
                                paged_cache, int(logical_end), block_table
                            )
                        )
                    self._glm_idx_slab_owners[slab_row] = workspace_owner
                    self._glm_idx_slab_lens[slab_row] = int(logical_end)
                    self._glm_idx_workspace_mode = "slabs"
                    self._glm_idx_cached_topk = None
                    self._glm_idx_cached_topk_pos = -1
                    self._glm_dsa_gather_cache_clear()
                    return slab[:int(logical_end)]
            if not defer_paged_write:
                self._indexer_write_paged(
                    paged_cache, k, int(write_start), s, block_table
                )
            if hydrate_from_paged:
                # Each row in a concurrent batch can have a different block
                # table and length. Rehydrate the address-stable score workspace
                # from that row's physical pages before running the unchanged
                # contiguous score/top-k kernels.
                hydrate_end = (
                    int(write_start) if defer_paged_write else int(logical_end)
                )
                if hydrate_end:
                    kc[:hydrate_end].copy_(
                        self._indexer_read_paged(
                            paged_cache, hydrate_end, block_table
                        )
                    )
                self._glm_idx_kcache_len = hydrate_end
                self._glm_idx_workspace_mode = "global"
                old_len = hydrate_end
                self._glm_idx_cached_topk = None
                self._glm_idx_cached_topk_pos = -1
                self._glm_dsa_gather_cache_clear()
                if not defer_paged_write:
                    return kc[:hydrate_end]
        if self._prefill_graph_active or self._segment_graph_active:
            if self._prefill_graph_active:
                self._ensure_prefill_graph_cs(k.device)
                graph_cs = self._prefill_graph_cs
            else:
                self._ensure_latent_graph_idx(k.device)
                graph_cs = self._latent_graph_idx
            rows = graph_cs.to(torch.long) + \
                torch.arange(s, device=k.device, dtype=torch.long)
            kc.index_copy_(0, rows, k)
            if self._prefill_graph_active:
                self._glm_idx_kcache_len += s
        else:
            assert write_start is not None and logical_end is not None, \
                "eager indexer cache update requires an explicit token range"
            write_start = int(write_start)
            logical_end = int(logical_end)
            assert logical_end - write_start == s, \
                "indexer cache token range does not match key rows"
            assert 0 <= write_start <= logical_end <= kc.shape[0], \
                "indexer cache token range exceeds cache capacity"
            if write_start < old_len:
                self._glm_idx_cached_topk = None
                self._glm_idx_cached_topk_pos = -1
                self._glm_dsa_gather_cache_clear()
            kc[write_start:logical_end] = k
            self._glm_idx_kcache_len = logical_end

            if _env_flag("GLM_IDX_CACHE_INVARIANT"):
                previous_s = getattr(self, "_glm_idx_invariant_last_s", None)
                mismatch = old_len != write_start
                should_log = old_len == 0 or mismatch or (s == 1 and previous_s != 1)
                if should_log:
                    state = "append" if old_len == write_start else \
                        ("rebase" if old_len > write_start else "gap")
                    print(
                        "[GLM IDX CACHE] "
                        f"layer={self.layer_idx} device={self.device} "
                        f"cs={write_start} seqlen={s} L={logical_end} "
                        f"old_idx_kcache_len={old_len} write_start={write_start} "
                        f"write_end={logical_end} "
                        f"new_idx_kcache_len={self._glm_idx_kcache_len} "
                        f"prefill_graph_active={self._prefill_graph_active} "
                        f"segment_graph_active={self._segment_graph_active} "
                        f"cache_only={bool(cache_only)} state={state}",
                        flush=True,
                    )
                self._glm_idx_invariant_last_s = s
                if _env_flag("GLM_IDX_CACHE_INVARIANT_STRICT"):
                    if old_len < write_start:
                        raise RuntimeError(
                            "GLM indexer cache has an unowned prefix gap: "
                            f"layer={self.layer_idx} old_len={old_len} "
                            f"write_start={write_start} logical_end={logical_end}"
                        )
                    if self._glm_idx_kcache_len != logical_end:
                        raise RuntimeError(
                            "GLM indexer cache logical length mismatch: "
                            f"layer={self.layer_idx} expected={logical_end} "
                            f"actual={self._glm_idx_kcache_len}"
                        )
        if defer_paged_write:
            write_start_i = int(write_start)
            logical_end_i = int(logical_end)
            first_page_start = write_start_i // PAGE_SIZE * PAGE_SIZE
            completed_end = logical_end_i // PAGE_SIZE * PAGE_SIZE
            if completed_end > first_page_start:
                self._indexer_write_paged(
                    paged_cache,
                    kc[first_page_start:completed_end],
                    first_page_start,
                    completed_end - first_page_start,
                    block_table,
                )

        if self._segment_graph_active or self._prefill_graph_active:
            # Outer graphs must capture a stable score width. For multi-token
            # TV capture, logical_end is the live cs+S supplied by the caller;
            # replay updates the device-side cs while retaining this bucket.
            live_len = int(logical_end) if logical_end is not None else \
                self._glm_idx_kcache_len
            W = self._decode_graph_bucket(live_len, kc.shape[0])
            return kc[:W]
        return kc[: self._glm_idx_kcache_len]

    def _ensure_idx_graph_state(self, x, q_resid):
        """Lazy static input buffers for the graphed indexer decode prefix:
        fixed-address x ([1,1,hidden]), q_resid ([1,1,q_lora]) and positions
        ([1] long). The prefix output views (q [1,nH,hd], k [1,hd]) are captured
        into _idx_out_q / _idx_out_k by the graph."""
        if self._idx_static_x is None:
            self._idx_static_x = torch.zeros(1, 1, self.hidden_size,
                                             dtype=x.dtype, device=self.device)
            self._idx_static_qr = torch.zeros(1, 1, self.q_lora_rank,
                                              dtype=q_resid.dtype, device=self.device)
            self._idx_static_pos = torch.zeros(1, dtype=torch.long, device=self.device)
            self._idx_graph = None
            self._idx_out_q = None
            self._idx_out_k = None
            self._idx_out_wp = None
        elif self._idx_static_pos is None:
            self._idx_static_pos = torch.zeros(1, dtype=torch.long, device=self.device)
            self._idx_graph = None

    def _glm_indexer_decode_graphed(self, x, q_resid, params):
        """CUDA-graph the indexer's FIXED-SHAPE decode prefix: cossin(positions)
        + the 4 projection forwards (wq_b / wk / k_norm / weights_proj) + RoPE.
        Returns the rotated q [1, nH, hd], the new k row [1, hd], and the head
        weights wp [1, nH] via captured output views. All ops are s==1 /
        shape-invariant (no T dependence, no allocation now that _glm_idx_kcache
        is preallocated), so one capture per layer replays for every decode token.
        Per-token inputs (x, q_resid, positions) live at fixed addresses; the
        T-dependent score/topk run outside this graph on the returned q/k/wp.
        Mirrors _b12x_decode_graphed's capture/replay pattern."""
        nH, hd, rd = self.glm_indexer_n_heads, self.glm_indexer_head_dim, self.glm_indexer_rope_dim
        positions = get_for_device(params, "positions", self.device, None)
        if positions is None:
            position = params.get("position", 0)
            positions = torch.tensor([position], device=self.device)
        positions = positions.view(-1)[:1].to(torch.long)
        self._ensure_idx_graph_state(x, q_resid)
        sx, sqr, spos = self._idx_static_x, self._idx_static_qr, self._idx_static_pos
        dev = self.device
        idx_reconstruct_tags = {
            tag.strip() for tag in os.environ.get("GLM_IDX_RECONSTRUCT", "").split(",") if tag.strip()
        }

        def idx_params(tag):
            if tag in idx_reconstruct_tags or "all" in idx_reconstruct_tags:
                recon_params = dict(params)
                recon_params["reconstruct"] = True
                return recon_params
            return params

        def _run(outputs=None):
            cos, sin = self._glm_indexer_cos_sin(spos, 1)
            q = self.glm_indexer_wq_b.forward(sqr, idx_params("wq_b")).view(1, 1, nH, hd)
            q_rot, q_pass = torch.split(q, [rd, hd - rd], dim = -1)
            k = self.glm_indexer_wk.forward(sx, idx_params("wk"))
            k = self.glm_indexer_k_norm.forward(k, params).view(1, 1, 1, hd)
            k_rot, k_pass = torch.split(k, [rd, hd - rd], dim = -1)
            q_rot = q_rot[0]                                            # [1, nH, rd]
            k_rot = k_rot[0]                                           # [1, 1, rd]
            q_rot = self._glm_indexer_apply_rope(
                q_rot, cos, sin, self.glm_indexer_rope_interleave)
            k_rot = self._glm_indexer_apply_rope(
                k_rot, cos, sin, self.glm_indexer_rope_interleave)
            q = torch.cat([q_rot, q_pass[0]], dim = -1)                # [1, nH, hd]
            k = torch.cat([k_rot, k_pass[0]], dim = -1).squeeze(1)     # [1, hd]
            wp = self.glm_indexer_weights_proj.forward(sx, idx_params("weights_proj"))[..., :nH]
            if outputs is not None:
                out_q, out_k, out_wp = outputs
                out_q.copy_(q)
                out_k.copy_(k)
                out_wp.copy_(wp)
                return outputs
            return q, k, wp

        with torch.cuda.device(dev):
            if self._segment_graph_active:
                sx.copy_(x); sqr.copy_(q_resid)
                # Recorded D2D copy of the live device-side position; rebinds
                # at every outer capture, so a replaced outer graph can never
                # leave the prefix reading a dangling cs pointer.
                if self._latent_graph_idx is not None \
                        and spos.data_ptr() != self._latent_graph_idx.data_ptr():
                    spos.copy_(self._latent_graph_idx)
                else:
                    spos.copy_(positions)
                return _run()
            if torch.cuda.is_current_stream_capturing():
                # Inside a foreign capture, creating/replaying the private
                # prefix graph is unsafe: capture-time allocations would land
                # in the foreign graph's private pool and dangle when that
                # graph is replaced. Record the prefix ops directly instead.
                sx.copy_(x); sqr.copy_(q_resid)
                spos.copy_(positions)
                return _run()
            if self._idx_graph is None:
                sx.copy_(x); sqr.copy_(q_resid)
                spos.copy_(positions)

                # Warm up (JIT/plan any extension kernels) on a side stream.
                warm = torch.cuda.Stream(device=dev)
                warm.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        _run()
                torch.cuda.current_stream(dev).wait_stream(warm)
                # EXL3 batch-one projections may return views into reusable
                # global tensor-cache storage. A CUDAGraph retains raw
                # addresses, not ownership of that storage, so returning the
                # expression outputs directly lets later projections recycle
                # or overwrite them. Allocate module-owned graph outputs
                # outside capture and record explicit copies into them.
                out_q, out_k, out_wp = _run()
                # Shapes are static; reuse module-lifetime output storage
                # across recaptures so no earlier capture's outputs can
                # dangle while a caller still holds them.
                if self._idx_out_q is None:
                    self._idx_out_q = torch.empty_like(out_q)
                    self._idx_out_k = torch.empty_like(out_k)
                    self._idx_out_wp = torch.empty_like(out_wp)
                cap = torch.cuda.Stream(device=dev)
                cap.wait_stream(torch.cuda.current_stream(dev))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=cap):
                    _run((self._idx_out_q, self._idx_out_k, self._idx_out_wp))
                torch.cuda.current_stream(dev).wait_stream(cap)
                self._idx_graph = graph
            else:
                sx.copy_(x); sqr.copy_(q_resid)
                spos.copy_(positions)
                self._idx_graph.replay()
        return self._idx_out_q, self._idx_out_k, self._idx_out_wp

    def _glm_indexer_tail_graphed(self, q, wp, T):
        """CUDA-graph the indexer's T-DEPENDENT decode tail (score einsum + relu
        + wp einsum + causal mask + topk) via length-bucketing. The tail is
        ~140 us/layer of dispatch-bound, L-flat tiny kernels (per-region
        profile); a graph collapses it. T grows each token so one fixed graph
        can't cover it -- instead one graph per LENGTH BUCKET W = next pow2 >=
        max(T, topk). Within a bucket:

          - the kc view _glm_idx_kcache[:W] is FIXED shape [W, hd] (the buffer
            is preallocated and address-stable; stale rows past T are masked);
          - the causal mask `key_pos > (T-1)` uses _idx_static_pos (== the
            current decode position, already copied by the prefix graph this
            token) so rows >= T get -inf and are never selected into the
            top-topk. No separate T-mask tensor is needed -- the decode
            position IS the gate.

        q [1,nH,hd] and wp [1,nH] are the prefix graph's fixed-address outputs
        (_idx_out_q/_idx_out_wp); the prefix replay runs before this on the
        same stream so its writes are visible. Only called when T >= topk
        (steady state); early tokens T<topk use the ungraphed tail. Returns
        sel_idx [1, topk] int32.

        BIT-EXACTNESS LIMITATION (2026-06-26): this is gated OFF by default
        (GLM_IDX_TAIL_GRAPH=0) because it is NOT bit-exact at L>4096:
          1. torch.topk is NON-equivalent under CUDA-graph capture (it returns a
             wholly different selection vs eager -- verified all-2048 indices
             differ, not FP noise). So topk runs EAGERLY on the graph's masked
             index_scores output (only score+relu+wp+mask are graphed).
          2. Even with eager topk, the score einsum runs over the padded bucket
             width W while the HF-faithful eager path uses exact T. cuBLAS picks
             a different GEMM algorithm per shape -> ~1e-6 FP differences that
             flip the rank-2048 topk at tie boundaries for real data. Bit-exact
             at L=4096 (W=8192) by coincidence; diverges at L>=8192.
        The minimodel (the bit-exact correctness proxy) therefore diverges from
        the ungraphed reference at L>4096 even though full-model generation stays
        coherent (+3.6% tok/s @4k). A proper fix needs a custom fused (ds4-style
        dual-path) kernel that is both graph-safe and computes over a stable
        shape -- see HANDOVER_phase_3_step3_profiling option 1 / ds4 reference."""
        topk = self.glm_indexer_topk
        nH = self.glm_indexer_n_heads
        hd = self.glm_indexer_head_dim
        scale = hd ** -0.5
        # Bucket = smallest power of two >= max(T, 2048); clamp to cache size.
        W = 1 << max(11, (T - 1).bit_length())
        max_tokens = self._glm_idx_kcache.shape[0]
        if W > max_tokens:
            W = max_tokens
        kc_view = self._glm_idx_kcache[:W]          # [W, hd] fixed shape + address
        pos = self._idx_static_pos                  # [1] long == T-1 (prefix wrote it)
        graphs = self._idx_tail_graphs
        outs = self._idx_tail_outs
        dev = self.device

        mode = _f9_non_sm120_matmul_mode_for_device(dev)

        def _run():
            if mode == "bf16":
                scores = torch.einsum(
                    "shd,td->sht", q.to(torch.bfloat16), kc_view.to(torch.bfloat16)
                ).float() * scale  # [1,nH,W]
            else:
                with _tf32_matmul(mode == "tf32"):
                    scores = torch.einsum("shd,td->sht", q.float(), kc_view.float()) * scale  # [1,nH,W]
            scores = F.relu(scores)
            weights = wp.view(1, nH).float() * (nH ** -0.5)
            with _tf32_matmul(mode == "tf32"):
                index_scores = torch.einsum("sh,sht->st", weights, scores)     # [1, W]
            key_pos = torch.arange(W, device = dev)
            causal = key_pos[None, :] > pos[:, None]
            index_scores = index_scores.masked_fill(causal, float("-inf"))
            return index_scores                                       # [1, W] masked

        # Graph capture does not inherit the caller's torch.cuda.device() ctx
        # (same reason as _b12x_decode_graphed); pin the device explicitly.
        # NOTE: torch.topk is NOT equivalent under CUDA-graph capture (it returns
        # a wholly different selection vs eager -- verified 2026-06-26), so the
        # topk runs EAGERLY on the graph's masked index_scores output. The
        # graphed part (score einsum + relu + wp einsum + causal mask) is the
        # bulk of the tail cost (~100 us/layer); topk is only ~37 us/layer.
        with torch.cuda.device(dev):
            if W not in graphs:
                # Warm up (plan any extension kernels) on a side stream.
                warm = torch.cuda.Stream(device = dev)
                warm.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        _run()
                torch.cuda.current_stream(dev).wait_stream(warm)
                cap = torch.cuda.Stream(device = dev)
                cap.wait_stream(torch.cuda.current_stream(dev))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream = cap):
                    outs[W] = _run()        # masked index_scores [1, W] (valid this token)
                torch.cuda.current_stream(dev).wait_stream(cap)
                graphs[W] = graph
            else:
                with _region("idx.tail"):
                    graphs[W].replay()
        # Eager topk on the graph-produced masked scores (topk is graph-unsafe).
        with _region("idx.topk"):
            return outs[W].topk(topk, dim = -1).indices.to(torch.int32)

    def _glm_indexer_score_kernel(self, q, wp, T):
        """Fused custom CUDA kernel for the T-dependent idx tail (decode, s==1).
        Replaces the score einsum + relu + wp einsum + causal mask with ONE
        kernel (ext.glm_idx_score) that computes index_scores[t] over [0,T)
        and writes -inf for t>=T. The kernel reads T from a device int32 pointer
        (_idx_score_tdev, fixed address) so the launch grid/pointers are FIXED ->
        CUDA-graphable with NO length bucketing (T varies on replay, exactly the
        b12x `active` pattern). topk then runs EAGERLY on the kernel's [:T]
        output (torch.topk is graph-unsafe, so it stays out of the graph).

        Why this is bit-stable across L (unlike the torch-op tail graph): each t
        is scored independently -- there is no cuBLAS matmul and no width
        padding, so the [0,T) results are identical for any buffer width. The
        torch-op tail graph diverged at L>4096 precisely because cuBLAS picked a
        different GEMM algo for the padded bucket width; that cannot happen here.

        q [1,nH,hd], wp [1,nH] are the prefix graph's fixed-address outputs
        (_idx_out_q/_idx_out_wp); kc is the address-stable _glm_idx_kcache.
        GLM_IDX_SCORE_GRAPH=1 also CUDA-graphs the single kernel launch.
        Returns index_scores [T] float (a view into the static buffer) for eager
        topk by the caller."""
        nH = self.glm_indexer_n_heads
        hd = self.glm_indexer_head_dim
        scale = hd ** -0.5
        inv_sqrt_nH = nH ** -0.5
        kc = self._glm_idx_kcache                       # [max_tokens, hd] half
        max_tokens = kc.shape[0]
        if self._idx_score_out is None or self._idx_score_out.shape[0] < max_tokens:
            self._idx_score_out = torch.empty(max_tokens, dtype=torch.float, device=self.device)
            self._idx_score_tdev = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._idx_score_graph = None
        out = self._idx_score_out
        tdev = self._idx_score_tdev
        if not self._segment_graph_active:
            tdev[0] = T
        graphed = os.environ.get("GLM_IDX_SCORE_GRAPH", "0") == "1"
        dev = self.device
        def _launch():
            ext.glm_idx_score(q, kc, wp, tdev, out, nH, hd, scale, inv_sqrt_nH)
        if not graphed or self._segment_graph_active:
            _launch()
            return out[:T]
        with torch.cuda.device(dev):
            if self._idx_score_graph is None:
                # Warm up (JIT/load the kernel) on a side stream before capture.
                warm = torch.cuda.Stream(device=dev)
                warm.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        _launch()
                torch.cuda.current_stream(dev).wait_stream(warm)
                cap = torch.cuda.Stream(device=dev)
                cap.wait_stream(torch.cuda.current_stream(dev))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=cap):
                    _launch()
                torch.cuda.current_stream(dev).wait_stream(cap)
                self._idx_score_graph = graph
            else:
                self._idx_score_graph.replay()
        return out[:T]

    def _glm_indexer_prefill_score_kernel(
        self, q, k_cache, wp, positions, *, fused_rows=False
    ):
        """Fused CUDA prefill indexer score (s>1). Generalizes the decode
        glm_idx_score to s query tokens: computes index_scores [s, T] in ONE
        launch with a per-query causal mask (positions[i]) and per-query head
        weights, avoiding the [s, nH, T] torch materialization that dominates
        long-context prefill (pf_idx) and risks OOM. Tiled over T
        (GLM_IDX_PREFILL_TILE=32 in the kernel). topk runs EAGERLY by the caller.

        q [s,nH,hd], k_cache [T,hd], wp [s,nH], positions [s] (absolute).
        Returns index_scores [s, T] float (causal-masked: -inf for t>positions[i]).

        Bit-stability: each (i,t) is scored independently (no cuBLAS, no
        padding), so [0,T) results are identical for any T -> stable selection.
        The only diff vs the torch einsum is FP32 reduction order (a few ulp)."""
        nH = self.glm_indexer_n_heads
        hd = self.glm_indexer_head_dim
        scale = hd ** -0.5
        inv_sqrt_nH = nH ** -0.5
        s = q.shape[0]
        T = k_cache.shape[0]
        qf = q.contiguous().float()                       # [s, nH, hd]
        kcf = k_cache.contiguous().float()                 # [T, hd]
        wph = wp.contiguous().reshape(s, nH).to(torch.half)  # [s, nH]
        # Replicate the torch reference's causal-mask broadcast EXACTLY:
        #   causal = arange(T)[None,:] > positions[:,None]
        # When positions is a scalar [1] = chunk-start cs (the actual GLM
        # threading), torch broadcasts it so EVERY query uses cutoff t > cs
        # (block-causal). When positions is per-token [s], it is per-query.
        # Expand to [s] so the kernel's per-query positions[i] reproduces both.
        pos_flat = positions.reshape(-1).to(torch.int32)
        if pos_flat.numel() == 1:
            pos_q = pos_flat.expand(s).contiguous()         # [s] all = cs
        else:
            pos_q = pos_flat[:s].contiguous()              # [s] per-query
        out = torch.empty(s, T, dtype=torch.float, device=self.device)
        if fused_rows:
            chunks = _glm_mtp_tv_fused_score_row_chunks(s)
            if chunks:
                for start, end in chunks:
                    ext.glm_idx_fused_score_rows(
                        qf[start:end], kcf, wph[start:end], pos_q[start:end], out[start:end]
                    )
            else:
                ext.glm_idx_fused_score_rows(qf, kcf, wph, pos_q, out)
        else:
            ext.glm_idx_prefill_score(qf, kcf, wph, pos_q, out,
                                      nH, hd, scale, inv_sqrt_nH)
        return out                                         # [s, T]

    def _glm_indexer_topk_kernel(self, index_scores, k_sel):
        """Graph-capturable row top-k using the qualified ExLlama extension."""
        rows, width = index_scores.shape
        device_key = (index_scores.device.type, index_scores.device.index, rows, k_sel)
        buffers = self._idx_topk_buffers.get(device_key)
        if buffers is None:
            buffers = {
                "indices": torch.empty(rows, k_sel, dtype=torch.int32, device=index_scores.device),
                "thresholds": torch.empty(rows, dtype=torch.int32, device=index_scores.device),
                "counts": torch.empty(rows, dtype=torch.int32, device=index_scores.device),
            }
            self._idx_topk_buffers[device_key] = buffers
        self._idx_topk_out = buffers["indices"]
        self._idx_topk_thresholds = buffers["thresholds"]
        self._idx_topk_counts = buffers["counts"]
        ext.glm_idx_topk(
            index_scores,
            self._idx_topk_out,
            self._idx_topk_thresholds,
            self._idx_topk_counts,
            k_sel,
        )
        if (
            os.environ.get("GLM_IDX_TOPK_ATTENTION_GATE", "0") == "1"
            and not self._idx_topk_attention_gate_done
            and not torch.cuda.is_current_stream_capturing()
            and (
                os.environ.get("GLM_IDX_TOPK_ATTENTION_GATE_LAYER") is None
                or int(os.environ["GLM_IDX_TOPK_ATTENTION_GATE_LAYER"]) == self.layer_idx
            )
            and (
                os.environ.get("GLM_IDX_TOPK_ATTENTION_GATE_WIDTH") is None
                or int(os.environ["GLM_IDX_TOPK_ATTENTION_GATE_WIDTH"]) == width
            )
        ):
            self._idx_topk_attention_ref = index_scores.topk(
                k_sel, dim=-1, sorted=True
            ).indices.to(torch.int32)
            candidate = self._idx_topk_out.long()
            reference = self._idx_topk_attention_ref.long()
            candidate_values = index_scores.gather(1, candidate)
            reference_values = index_scores.gather(1, reference)
            overlap = torch.isin(candidate, reference).sum().item()
            value_match = torch.equal(
                candidate_values.sort(dim=-1).values,
                reference_values.sort(dim=-1).values,
            )
            ref_threshold = reference_values.amin().item()
            candidate_below_ref = (candidate_values < ref_threshold).sum().item()
            finite = torch.isfinite(index_scores)
            print(
                f"[GLM-IDX-SCORE-GATE] layer={self.layer_idx} device={index_scores.device} "
                f"width={width} overlap={overlap}/{k_sel} value_match={value_match} "
                f"candidate_min={candidate_values.amin().item():.9g} "
                f"reference_min={ref_threshold:.9g} candidate_below_ref={candidate_below_ref} "
                f"score_finite={finite.sum().item()}/{index_scores.numel()} "
                f"score_nan={torch.isnan(index_scores).sum().item()} "
                f"score_posinf={torch.isposinf(index_scores).sum().item()} "
                f"score_neginf={torch.isneginf(index_scores).sum().item()}",
                flush=True,
            )
            dump_path = os.environ.get("GLM_IDX_TOPK_ATTENTION_GATE_DUMP")
            if dump_path:
                torch.save(
                    {
                        "scores": index_scores.detach().cpu(),
                        "candidate": self._idx_topk_out.detach().cpu(),
                        "reference": self._idx_topk_attention_ref.detach().cpu(),
                        "layer": self.layer_idx,
                        "width": width,
                        "k": k_sel,
                    },
                    dump_path,
                )
        if (
            self._segment_graph_active
            and os.environ.get("GLM_IDX_TOPK_CANONICAL_ORDER", "0") == "1"
        ):
            # The compact ExLlama selector intentionally emits an unordered set:
            # parallel fill slots are assigned with atomicAdd. Set membership is
            # stable, but replay scheduling can permute the 2048 selected rows.
            # Sparse attention is mathematically permutation-invariant, yet its
            # PV reduction order is not bit-invariant. Canonical position order
            # keeps graph replay deterministic without changing membership.
            return self._idx_topk_out.sort(dim=-1).values
        return self._idx_topk_out

    def _glm_indexer_prefill_score_torch_tiled(self, q, k_cache, wp, positions, scale, tile_size):
        """Exact torch/cuBLAS prefill indexer score in query tiles.

        This preserves the current torch math and causal-mask broadcasting while
        capping the temporary scores tensor at [tile, nH, T] instead of [s,nH,T].
        It is a capacity lever for larger external prefill chunks, not a new
        approximation.
        """
        s = q.shape[0]
        nH = self.glm_indexer_n_heads
        T = k_cache.shape[0]
        out = torch.empty(s, T, dtype=torch.float, device=self.device)
        key_pos = torch.arange(T, device=out.device)
        pos_flat = positions.long().reshape(-1)
        weights_all = wp.view(s, nH).float() * (nH ** -0.5)
        mode = _f9_non_sm120_matmul_mode_for_device(self.device)
        k_mm_all = k_cache.to(torch.bfloat16) if mode == "bf16" else None

        for qs in range(0, s, tile_size):
            qe = min(qs + tile_size, s)
            q_tile = q[qs:qe]
            weights = weights_all[qs:qe]
            if mode == "bf16":
                scores = torch.einsum(
                    "shd,td->sht", q_tile.to(torch.bfloat16), k_mm_all
                ).float() * scale
            else:
                with _tf32_matmul(mode == "tf32"):
                    scores = torch.einsum("shd,td->sht", q_tile.float(), k_cache.float()) * scale
            scores = F.relu(scores)
            with _tf32_matmul(mode == "tf32"):
                index_scores = torch.einsum("sh,sht->st", weights, scores)
            if pos_flat.numel() == 1:
                pos_tile = pos_flat
            else:
                pos_tile = pos_flat[qs:qe]
            causal = key_pos[None, :] > pos_tile[:, None]
            out[qs:qe] = index_scores.masked_fill(causal, float("-inf"))

        return out

    def _glm_indexer_prefill_topk_streamed(self, q, k_cache, wp, positions, scale,
                                           q_tile, k_tile, k_sel):
        """Exact prefill indexer top-k with BOUNDED memory (O(q_tile x nH x k_tile)).

        Streams over the key/cache dimension in chunks of k_tile, keeping a
        running per-query top-k_sel (score, index) instead of materializing
        either the [s, nH, T] score tensor (untiled path) or the [s, T] output
        (query-tiled path). Peak transient is independent of T, so this path
        scales to 128k+ context on the 24-32 GB cards.

        Per-key scores are computed with the same einsum/relu/head-weight math
        as the tiled path (each key's score reduction is independent of the
        chunking), so selection matches the exact path up to cuBLAS
        shape-dependent FP noise and top-k tie order.

        Returns sel_idx [s, k_sel] int64 (caller casts to int32). Rows with
        fewer than k_sel causal-valid keys pad with -inf-scored positions,
        matching the existing topk-over-masked-scores behavior (attention
        applies its own causal mask, so padded indices are harmless).
        """
        s = q.shape[0]
        nH = self.glm_indexer_n_heads
        T = k_cache.shape[0]
        assert k_tile >= k_sel, "first key chunk must cover k_sel candidates"
        key_pos_all = torch.arange(T, device = self.device)
        pos_flat = positions.long().reshape(-1)
        weights_all = wp.view(s, nH).float() * (nH ** -0.5)
        mode = _f9_non_sm120_matmul_mode_for_device(self.device)
        sel_out = torch.empty(s, k_sel, dtype = torch.long, device = self.device)

        for qs in range(0, s, q_tile):
            qe = min(qs + q_tile, s)
            q_t = q[qs:qe].to(torch.bfloat16) if mode == "bf16" else q[qs:qe].float()  # [qt, nH, hd]
            w_t = weights_all[qs:qe]                                 # [qt, nH]
            pos_t = (pos_flat if pos_flat.numel() == 1 else pos_flat[qs:qe])[:, None]
            run_vals = None                                          # [qt, k_sel]
            run_idx = None                                           # [qt, k_sel]
            for ks in range(0, T, k_tile):
                ke = min(ks + k_tile, T)
                k_c = k_cache[ks:ke].to(torch.bfloat16) if mode == "bf16" else k_cache[ks:ke].float()
                with _tf32_matmul(mode == "tf32"):
                    sc = torch.einsum("shd,td->sht", q_t, k_c) * scale   # [qt, nH, kc]
                if mode == "bf16":
                    sc = sc.float()
                sc = F.relu(sc)
                with _tf32_matmul(mode == "tf32"):
                    sc = torch.einsum("sh,sht->st", w_t, sc)             # [qt, kc]
                causal = key_pos_all[None, ks:ke] > pos_t
                sc = sc.masked_fill(causal, float("-inf"))
                if run_vals is None:
                    k0 = min(k_sel, ke - ks)
                    run_vals, run_idx = sc.topk(k0, dim = -1)
                    run_idx = run_idx + ks
                    if k0 < k_sel:                                   # T < k_sel: done in one chunk
                        break
                else:
                    cand_vals = torch.cat([run_vals, sc], dim = -1)
                    cand_idx = torch.cat(
                        [run_idx, key_pos_all[ks:ke].expand(qe - qs, -1)], dim = -1)
                    run_vals, top_pos = cand_vals.topk(k_sel, dim = -1)
                    run_idx = cand_idx.gather(-1, top_pos)
            sel_out[qs:qe, : run_idx.shape[-1]] = run_idx
            if run_idx.shape[-1] < k_sel:
                sel_out = sel_out[:, : run_idx.shape[-1]]
        return sel_out

    def _glm_indexer_capture_h(self, x, q_resid, params):
        """Hessian-capture-only indexer exercise for the decompressed calibration
        path (forward_nc, where bsz may be > 1). Runs the 4 indexer submodules'
        forwards so their shared qmap captures GPTQ Hessians; discards outputs.
        The full topk selection math runs on the latent paths (bsz == 1) via
        _glm_indexer_forward. Batch-robust: capture_H flattens any batch shape."""
        self.glm_indexer_wq_b.forward(q_resid, params)
        k = self.glm_indexer_wk.forward(x, params)
        self.glm_indexer_k_norm.forward(k, params)
        self.glm_indexer_weights_proj.forward(x, params)

    def _glm_indexer_forward(self, x, q_resid, params, persist, cache_only=False, select_limit=None):
        """Score every cached position with a cheap 32-head attention pass and
        select the top index_topk per query token. Mirrors HF exactly.
        x: [1,s,hidden] half; q_resid: [1,s,q_lora] half -> topk [s, topk] int32.

        cache_only=True: skip the scoring + topk (unused during dense prefill)
        and only append the indexer keys to the K-cache -> returns None. This
        avoids the [s, nH, T] scoring tensor that OOMs the packed weight GPUs at
        long context; the K-cache build is all decode selection needs."""
        bsz, s, _ = x.shape
        nH = self.glm_indexer_n_heads
        hd = self.glm_indexer_head_dim
        rd = self.glm_indexer_rope_dim
        topk = self.glm_indexer_topk
        scale = hd ** -0.5
        paged_indexer_cache = None
        indexer_block_table = None
        hydrate_indexer = bool(
            params.get("_glm_concurrent_row", False)
            or params.get("_glm_host_pages_restored", False)
            or self._glm_idx_workspace_mode == "slabs"
        )
        workspace_row = params.get("_glm_concurrent_workspace_row")
        workspace_rows = params.get("_glm_concurrent_workspace_rows")
        workspace_owner = params.get("_glm_concurrent_workspace_owner")
        defer_paged_indexer_write = bool(
            bsz == 1 and params.get("glm_paged_indexer_deferred_write", False)
        )
        if persist and params.get("glm_paged_indexer_cache", False):
            paged_indexer_cache = self._get_indexer_cache_from_params(params)
            # Any captured consumer must read the STAGED fixed-address table:
            # the raw "block_table" is a fresh get_for_device temp every step,
            # so a graph that captures it replays against a freed allocation
            # that only allocator reuse keeps coincidentally correct. Batch
            # transitions shift the allocation pattern and turn that luck into
            # garbage page ids (the B2 -> B1 IndexKernel OOB, 2026-07-15).
            block_table_key = (
                "_segment_graph_block_table_long"
                if (
                    params.get("_glm_concurrent_segment_graph_row", False)
                    or self._segment_graph_active
                )
                and "_segment_graph_block_table_long" in params
                else "block_table"
            )
            indexer_block_table = get_for_device(
                params, block_table_key, paged_indexer_cache.device
            )

        idx_reconstruct_tags = {
            tag.strip() for tag in os.environ.get("GLM_IDX_RECONSTRUCT", "").split(",") if tag.strip()
        }
        idx_compare_tags = {
            tag.strip() for tag in os.environ.get("GLM_IDX_COMPARE_RECONSTRUCT", "").split(",") if tag.strip()
        }
        try:
            idx_compare_limit = int(os.environ.get("GLM_IDX_COMPARE_LIMIT", "2") or "2")
        except ValueError:
            idx_compare_limit = 2

        def idx_linear_forward(module, tag, inp):
            force_reconstruct = tag in idx_reconstruct_tags or "all" in idx_reconstruct_tags
            compare_reconstruct = tag in idx_compare_tags or "all" in idx_compare_tags
            if compare_reconstruct:
                packed_params = dict(params)
                packed_params.pop("reconstruct", None)
                packed_out = module.forward(inp, packed_params)
                recon_params = dict(params)
                recon_params["reconstruct"] = True
                recon_out = module.forward(inp, recon_params)
                counter_name = f"_glm_idx_compare_{tag}_count"
                counter = getattr(module, counter_name, 0)
                if counter < idx_compare_limit:
                    with torch.no_grad():
                        diff = (packed_out.float() - recon_out.float()).abs()
                        max_abs = diff.max().item() if diff.numel() else 0.0
                        mean_abs = diff.mean().item() if diff.numel() else 0.0
                        mismatch = 0
                        if packed_out.numel():
                            packed_flat = packed_out.float().reshape(-1, packed_out.shape[-1])
                            recon_flat = recon_out.float().reshape(-1, recon_out.shape[-1])
                            mismatch = (packed_flat.argmax(dim = -1) != recon_flat.argmax(dim = -1)).sum().item()
                        rows = inp.numel() // inp.shape[-1]
                        print(
                            "[glm_idx_compare] "
                            f"layer={getattr(self, 'layer_idx', '?')} tag={tag} rows={rows} "
                            f"in={getattr(module, 'in_features', '?')} out={getattr(module, 'out_features', '?')} "
                            f"max_abs={max_abs:.8g} mean_abs={mean_abs:.8g} argmax_mismatch={mismatch}",
                            flush = True
                        )
                setattr(module, counter_name, counter + 1)
                return recon_out if force_reconstruct else packed_out
            if force_reconstruct and os.environ.get("GLM_IDX_RECONSTRUCT_DEBUG", "0") == "1":
                counter_name = f"_glm_idx_reconstruct_{tag}_count"
                counter = getattr(module, counter_name, 0)
                if counter < idx_compare_limit:
                    rows = inp.numel() // inp.shape[-1]
                    print(
                        "[glm_idx_reconstruct] "
                        f"layer={getattr(self, 'layer_idx', '?')} tag={tag} rows={rows} "
                        f"in={getattr(module, 'in_features', '?')} out={getattr(module, 'out_features', '?')}",
                        flush = True
                    )
                setattr(module, counter_name, counter + 1)
            if force_reconstruct:
                recon_params = dict(params)
                recon_params["reconstruct"] = True
                return module.forward(inp, recon_params)
            return module.forward(inp, params)

        positions = get_for_device(params, "positions", self.device, None)
        if positions is None:
            if (self._prefill_graph_active or self._segment_graph_active) and s > 1:
                if self._prefill_graph_active:
                    self._ensure_prefill_graph_cs(self.device)
                    graph_cs = self._prefill_graph_cs
                else:
                    self._ensure_latent_graph_idx(self.device)
                    graph_cs = self._latent_graph_idx
                positions = graph_cs.to(torch.long) + \
                    torch.arange(s, device = self.device, dtype = torch.long)
            else:
                position = params.get("position", 0)
                positions = torch.arange(position, position + s, device = self.device)
        elif positions.numel() == 1 and s > 1:
            # The generator supplies positions = cache_seqlens = [chunk_start]
            # (a scalar per chunk). The main attention RoPE interprets that as
            # "sequence starts here", but the indexer needs TRUE per-token
            # positions: the scalar broadcast (a) rotates every indexer key in
            # the chunk as chunk_start, and (b) causal-masks every query as if
            # it sat at chunk_start, so tokens cannot select their own chunk's
            # earlier keys and (in the b12x-extend path, whose per-token
            # topk_length assumes per-token causality) early-chunk queries
            # attend -inf junk slots. This silently degraded ALL chunked sparse
            # prefill, catastrophically at max_chunk > 512.
            if self._prefill_graph_active or self._segment_graph_active:
                if self._prefill_graph_active:
                    self._ensure_prefill_graph_cs(self.device)
                    graph_cs = self._prefill_graph_cs
                else:
                    self._ensure_latent_graph_idx(self.device)
                    graph_cs = self._latent_graph_idx
                positions = graph_cs.to(torch.long) + \
                    torch.arange(s, device = self.device, dtype = torch.long)
            else:
                positions = positions.long().reshape(1) + \
                    torch.arange(s, device = self.device)
        graphed = (s == 1 and os.environ.get("GLM_IDX_DECODE_GRAPH", "0") == "1")
        # cache_only can now also fire at s==1 (dense decode below
        # GLM_DSA_GATHER_MIN_CTX keeps the indexer K-cache in sync); it needs
        # cos/sin even when the graphed decode prefix would otherwise compute
        # them inside the CUDA graph.
        if not graphed or cache_only:
            with _region("idx.cossin"):
                cos, sin = self._glm_indexer_cos_sin(positions, s)             # [s, rd]

        if cache_only:
            k = idx_linear_forward(self.glm_indexer_wk, "wk", x)
            k = self.glm_indexer_k_norm.forward(k, params).view(bsz, s, 1, hd)
            k_rot, k_pass = torch.split(k, [rd, hd - rd], dim = -1)
            k_rot = self._glm_indexer_apply_rope(
                k_rot[0], cos, sin, self.glm_indexer_rope_interleave)
            k = torch.cat([k_rot, k_pass[0]], dim = -1).squeeze(1)   # [s, hd]
            self._glm_indexer_cache_update(
                k,
                persist,
                write_start=None if select_limit is None else int(select_limit) - s,
                logical_end=select_limit,
                cache_only=True,
                paged_cache=paged_indexer_cache,
                block_table=indexer_block_table,
                hydrate_from_paged=hydrate_indexer,
                defer_paged_write=defer_paged_indexer_write,
                workspace_row=workspace_row,
                workspace_rows=workspace_rows,
                workspace_owner=workspace_owner,
            )
            return None

        if graphed:
            with _region("idx.proj"):
                q, k, wp = self._glm_indexer_decode_graphed(x, q_resid, params)
        else:
            with _region("idx.proj"):
                q = idx_linear_forward(self.glm_indexer_wq_b, "wq_b", q_resid).view(bsz, s, nH, hd)
                q_rot, q_pass = torch.split(q, [rd, hd - rd], dim = -1)
                k = idx_linear_forward(self.glm_indexer_wk, "wk", x)
                k = self.glm_indexer_k_norm.forward(k, params).view(bsz, s, 1, hd)
                k_rot, k_pass = torch.split(k, [rd, hd - rd], dim = -1)

            with _region("idx.rope"):
                q_rot = q_rot[0]                                              # [s, nH, rd]
                k_rot = k_rot[0]                                             # [s, 1, rd]
                q_rot = self._glm_indexer_apply_rope(
                    q_rot, cos, sin, self.glm_indexer_rope_interleave)
                k_rot = self._glm_indexer_apply_rope(
                    k_rot, cos, sin, self.glm_indexer_rope_interleave)
                q = torch.cat([q_rot, q_pass[0]], dim = -1)                  # [s, nH, hd]
                k = torch.cat([k_rot, k_pass[0]], dim = -1).squeeze(1)       # [s, hd]

        with _region("idx.cat"):
            k_cache = self._glm_indexer_cache_update(
                k,
                persist,
                write_start=None if select_limit is None else int(select_limit) - s,
                logical_end=select_limit,
                cache_only=False,
                paged_cache=paged_indexer_cache,
                block_table=indexer_block_table,
                hydrate_from_paged=hydrate_indexer,
                defer_paged_write=defer_paged_indexer_write,
                workspace_row=workspace_row,
                workspace_rows=workspace_rows,
                workspace_owner=workspace_owner,
            )                                                           # [T, hd]
        T_raw = k_cache.shape[0]
        if self._segment_graph_active:
            # The outer graph needs one stable score/top-k shape. The score
            # kernel and causal mask drop rows at/after the live device-side T.
            T = T_raw
        elif select_limit is not None:
            T = min(T_raw, max(0, int(select_limit)))
            k_cache = k_cache[:T]
        else:
            T = T_raw
        # Steady-state decode (graphed prefix + T >= topk): the score/wp/topk
        # tail is L-flat + dispatch-bound (~140 us/layer), so graph it via
        # length-bucketing (one graph per pow2 bucket; the causal mask over the
        # fixed W-row kc view uses the decode position to drop stale rows).
        # Early tokens (T < topk) fall through to the ungraphed tail below.
        # GLM_IDX_TAIL_GRAPH defaults OFF: the torch-op tail graph is NOT
        # bit-exact at L>4096 (see _glm_indexer_tail_graphed docstring), so it is
        # opt-in pending a custom fused (ds4-style) kernel that can be both
        # graph-safe and shape-stable.
        tail_graphed = graphed and T >= topk and \
            os.environ.get("GLM_IDX_TAIL_GRAPH", "0") == "1"
        if tail_graphed:
            return self._glm_indexer_tail_graphed(q, wp, T)
        # Fused custom score kernel (decode, s==1, graphed prefix): replaces the
        # score einsum + relu + wp einsum + causal mask with one CUDA kernel that
        # is CUDA-graphable with no bucketing (T via device pointer) and is
        # bit-stable across L (no cuBLAS-algo-flip from padding). topk runs
        # EAGERLY on the kernel's [:T] output afterwards (bit-identical selection
        # to the eager path, modulo the FP32 reduction-order diff vs cuBLAS).
        # See _glm_indexer_score_kernel.
        score_kernel = graphed and \
            os.environ.get("GLM_IDX_SCORE_KERNEL", "0") == "1"
        if score_kernel:
            with _region("idx.score"):
                index_scores = self._glm_indexer_score_kernel(q, wp, T)[None, :]   # [1, T]
        else:
            # Prefill (s>1) fused score kernel: generalizes the decode
            # glm_idx_score to s queries -> writes [s, T] in one launch (no
            # [s, nH, T] materialization -> kills the long-context pf_idx cost +
            # the OOM risk). Gated by GLM_IDX_PREFILL_SCORE_KERNEL; non-SM120
            # / flag-off falls through to the torch einsum path below.
            prefill_score_kernel = (
                (not graphed)
                and s > 1
                and (
                    os.environ.get("GLM_IDX_PREFILL_SCORE_KERNEL", "0") == "1"
                    or (
                        glm_target_verify_enabled(params)
                        and _glm_mtp_tv_indexer_score_kernel_enabled(s)
                    )
                )
            )
            if prefill_score_kernel:
                with _region("idx.wp"):
                    wp_full = idx_linear_forward(self.glm_indexer_weights_proj, "weights_proj", x)[..., :nH]
                fused_score_rows = (
                    glm_target_verify_enabled(params)
                    and 2 <= s <= 10
                    and not self._prefill_graph_active
                    and not self._segment_graph_active
                    and _glm_mtp_tv_fused_score_rows_enabled()
                )
                if os.environ.get("GLM_IDX_PREFILL_SCORE_DEBUG", "0") == "1":
                    # Debug: compute BOTH paths on identical real inputs and
                    # report score diff + selection match, returning the
                    # selected reference path so generation stays off the
                    # candidate.
                    if fused_score_rows:
                        # Lever-A real-tensor gate: compare the candidate with
                        # the exact legacy S-row kernel it replaces. Returning
                        # legacy keeps the diagnostic out of the model path.
                        is_ref = self._glm_indexer_prefill_score_kernel(
                            q, k_cache, wp_full, positions, fused_rows=False)
                        ref_name = "legacy"
                    else:
                        scores_ref = torch.einsum(
                            "shd,td->sht", q.float(), k_cache.float()
                        ) * scale
                        scores_ref = F.relu(scores_ref)
                        weights_ref = wp_full.view(s, nH).float() * (nH ** -0.5)
                        is_ref = torch.einsum("sh,sht->st", weights_ref, scores_ref)
                        key_pos = torch.arange(T, device = is_ref.device)
                        causal = key_pos[None, :] > positions.long()[:, None]
                        is_ref = is_ref.masked_fill(causal, float("-inf"))
                        ref_name = "torch"
                    is_ker = self._glm_indexer_prefill_score_kernel(
                        q, k_cache, wp_full, positions,
                        fused_rows=fused_score_rows)
                    valid = torch.isfinite(is_ref)
                    mask_ker = torch.isfinite(is_ker)
                    mask_agree = torch.equal(mask_ker, valid)
                    both_finite = valid & mask_ker
                    max_abs = (is_ker - is_ref).abs()[both_finite].max().item() \
                        if both_finite.any() else float('nan')
                    n_ker_nan = torch.isnan(is_ker).sum().item()
                    n_ker_inf = torch.isinf(is_ker).sum().item()
                    k_sel = min(self.glm_indexer_topk, T)
                    sel_ref = is_ref.topk(k_sel, dim = -1).indices
                    sel_ker = is_ker.topk(k_sel, dim = -1).indices
                    sel_match = (sel_ref == sel_ker).float().mean().item()
                    # Set-based selection match (order-independent): fraction of
                    # ref's selected slots also selected by the kernel.
                    set_match = (
                        (sel_ref.sort(dim=-1).values ==
                         sel_ker.sort(dim=-1).values).float().mean().item()
                        if sel_ref.numel() else 1.0
                    )
                    self._dbg_prefill_score_n = getattr(self, "_dbg_prefill_score_n", 0) + 1
                    if self._dbg_prefill_score_n <= 4 or T >= 8192:
                        print(f"[PF-IDX-SCORE] layer {self.layer_idx} s={s} T={T} "
                              f"ref={ref_name} cs={int(positions[0].item())} k_sel={k_sel} "
                              f"max_abs(bf)={max_abs:.3e} mask_agree={mask_agree} "
                              f"nan={n_ker_nan} inf={n_ker_inf} "
                              f"sel_match(ord)={sel_match:.6f} "
                              f"set_match={set_match:.6f}",
                              flush = True)
                    index_scores = is_ref
                else:
                    with _region("idx.score"):
                        index_scores = self._glm_indexer_prefill_score_kernel(
                            q, k_cache, wp_full, positions,
                            fused_rows=fused_score_rows)                 # [s, T]
            else:
                try:
                    prefill_tile_env = int(os.environ.get("GLM_IDX_PREFILL_QUERY_TILE", "0") or "0")
                except ValueError:
                    prefill_tile_env = 0
                try:
                    prefill_ktile_env = int(os.environ.get("GLM_IDX_PREFILL_KEY_TILE", "0") or "0")
                except ValueError:
                    prefill_ktile_env = 0
                # Tiny GLM target-verify windows are decode-like, not prompt
                # prefill. At S=2/3 the untiled [S,nH,T] score intermediate is
                # only about 16/24 MiB at 64k, while the production 8k key tile
                # otherwise serializes eight score/top-k merges per full
                # indexer layer. Keep long prompt prefill bounded, but allow an
                # explicitly gated verify window to use the cheaper single
                # full-width score pass.
                tiny_target_verify_full_score = (
                    glm_target_verify_enabled(params)
                    and 1 < s <= 10
                    and _env_flag("GLM_MTP_TV_INDEXER_FULL_SCORE")
                )
                # Streaming top-k (bounded memory, O(q_tile x nH x k_tile) peak
                # independent of T): the only prefill indexer path that scales
                # to 64k/128k on the 24-32 GB cards. Skips the [s,T] score
                # materialization entirely and returns selection directly.
                if (
                    (not graphed) and s > 1 and prefill_ktile_env > 0
                    and not tiny_target_verify_full_score
                ):
                    k_sel = min(topk, T)
                    k_tile = max(prefill_ktile_env, k_sel)
                    q_tile = prefill_tile_env if 0 < prefill_tile_env < s else s
                    with _region("idx.wp"):
                        wp_full = idx_linear_forward(self.glm_indexer_weights_proj, "weights_proj", x)
                        wp = wp_full[..., :nH]
                    with _region("idx.score"):
                        # Stateless computation (reads q/k_cache only), so an
                        # OOM can be retried with halved tiles instead of
                        # killing a long prefill on a packed tail GPU.
                        while True:
                            try:
                                sel_idx = self._glm_indexer_prefill_topk_streamed(
                                    q, k_cache, wp, positions, scale,
                                    q_tile, k_tile, k_sel)
                                break
                            except torch.OutOfMemoryError:
                                if q_tile <= 32 and k_tile <= max(k_sel, 1024):
                                    raise
                                if q_tile > 32:
                                    q_tile = max(32, q_tile // 2)
                                else:
                                    k_tile = max(k_sel, 1024, k_tile // 2)
                    if os.environ.get("GLM_IDX_PREFILL_STREAM_DEBUG", "0") != "0":
                        with torch.no_grad():
                            scores_ref = self._glm_indexer_prefill_score_torch_tiled(
                                q, k_cache, wp, positions, scale, q_tile)
                            ref_idx = scores_ref.topk(k_sel, dim = -1).indices
                            sel_long = sel_idx.long()
                            ord_match = (sel_long == ref_idx).float().mean().item()
                            set_match = (
                                sel_long.sort(dim = -1).values ==
                                ref_idx.sort(dim = -1).values
                            ).float().mean().item()
                            ref_min = int(ref_idx.min().item())
                            ref_max = int(ref_idx.max().item())
                            stream_min = int(sel_long.min().item())
                            stream_max = int(sel_long.max().item())
                            rows_diff = int((sel_long != ref_idx).any(dim = -1).sum().item())
                            try:
                                pos0_dbg = int(positions[0].item())
                                pos1_dbg = int(positions[-1].item())
                            except Exception:
                                pos0_dbg = 0
                                pos1_dbg = 0
                            new_sel = int((sel_long >= pos0_dbg).sum().item()) if pos0_dbg > 0 else 0
                            old_score = scores_ref[:, :pos0_dbg] if pos0_dbg > 0 else scores_ref[:, :0]
                            new_score = scores_ref[:, pos0_dbg:T] if 0 < pos0_dbg < T else scores_ref[:, :0]
                            old_finite = old_score[torch.isfinite(old_score)]
                            new_finite = new_score[torch.isfinite(new_score)]
                            old_max = float(old_finite.max().item()) if old_finite.numel() else float("nan")
                            new_max = float(new_finite.max().item()) if new_finite.numel() else float("nan")
                            old_mean = float(old_finite.mean().item()) if old_finite.numel() else float("nan")
                            new_mean = float(new_finite.mean().item()) if new_finite.numel() else float("nan")
                            old_k = k_cache[:pos0_dbg] if pos0_dbg > 0 else k_cache[:0]
                            new_k = k_cache[pos0_dbg:T] if 0 < pos0_dbg < T else k_cache[:0]
                            old_k_norm = float(old_k.float().norm(dim = -1).mean().item()) \
                                if old_k.numel() else float("nan")
                            new_k_norm = float(new_k.float().norm(dim = -1).mean().item()) \
                                if new_k.numel() else float("nan")
                            x_norm = float(x.float().norm(dim = -1).mean().item())
                            q_resid_norm = float(q_resid.float().norm(dim = -1).mean().item())
                            q_norm = float(q.float().norm(dim = -1).mean().item())
                            wp_abs = float(wp.float().abs().mean().item())
                            wp_full_abs = float(wp_full.float().abs().mean().item())
                            print(
                                f"[PF-IDX-STREAM-DEBUG] layer {self.layer_idx} dev={self.device} "
                                f"s={s} T={T} q_tile={q_tile} k_tile={k_tile} k_sel={k_sel} "
                                f"stream_min={stream_min} stream_max={stream_max} "
                                f"ref_min={ref_min} ref_max={ref_max} "
                                f"ord_match={ord_match:.6f} set_match={set_match:.6f} "
                                f"rows_diff={rows_diff}/{s} pos={pos0_dbg}..{pos1_dbg} "
                                f"new_sel={new_sel}/{sel_long.numel()} "
                                f"score_old_max={old_max:.3e} score_new_max={new_max:.3e} "
                                f"score_old_mean={old_mean:.3e} score_new_mean={new_mean:.3e} "
                                f"k_old_norm={old_k_norm:.3e} k_new_norm={new_k_norm:.3e} "
                                f"x_norm={x_norm:.3e} q_resid_norm={q_resid_norm:.3e} "
                                f"q_norm={q_norm:.3e} wp_abs={wp_abs:.3e} "
                                f"wp_full_abs={wp_full_abs:.3e}",
                                flush=True,
                            )
                    if os.environ.get("GLM_DSA_TOPK_TRACE", "0") != "0":
                        try:
                            pos0 = int(positions[0].item())
                            pos1 = int(positions[-1].item())
                            tmin = int(sel_idx.min().item())
                            tmax = int(sel_idx.max().item())
                        except Exception:
                            pos0 = pos1 = tmin = tmax = -1
                        print(
                            f"[DSA TOPK TRACE] full-stream layer={self.layer_idx} dev={self.device} "
                            f"s={s} T={T} pos={pos0}..{pos1} q_tile={q_tile} "
                            f"k_tile={k_tile} k_sel={k_sel} sel_min={tmin} sel_max={tmax}",
                            flush=True,
                        )
                    with _region("idx.topk"):
                        return sel_idx.to(torch.int32)
                use_prefill_tiling = (not graphed) and s > 1 and \
                    prefill_tile_env > 0 and prefill_tile_env < s
                if use_prefill_tiling:
                    # weights_proj has index_n_heads (32) real outputs but the EXL3 Linear
                    # zero-pads out_features to a multiple of 128 (trellis/Hadamard); strip
                    # the padding down to the real n_heads before the head-weight einsum.
                    with _region("idx.wp"):
                        wp = idx_linear_forward(self.glm_indexer_weights_proj, "weights_proj", x)[..., :nH]
                    with _region("idx.score"):
                        index_scores = self._glm_indexer_prefill_score_torch_tiled(
                            q, k_cache, wp, positions, scale, prefill_tile_env)
                else:
                    with _region("idx.score"):
                        mode = _f9_non_sm120_matmul_mode_for_device(self.device)
                        if mode == "bf16":
                            scores = torch.einsum(
                                "shd,td->sht", q.to(torch.bfloat16), k_cache.to(torch.bfloat16)
                            ).float() * scale  # [s, nH, T]
                        else:
                            with _tf32_matmul(mode == "tf32"):
                                scores = torch.einsum("shd,td->sht", q.float(), k_cache.float()) * scale  # [s, nH, T]
                        scores = F.relu(scores)
                    # weights_proj has index_n_heads (32) real outputs but the EXL3 Linear
                    # zero-pads out_features to a multiple of 128 (trellis/Hadamard); strip
                    # the padding down to the real n_heads before the head-weight einsum.
                    with _region("idx.wp"):
                        if not graphed:
                            wp = idx_linear_forward(self.glm_indexer_weights_proj, "weights_proj", x)[..., :nH]
                        weights = wp.view(s, nH).float() * (nH ** -0.5)
                        with _tf32_matmul(mode == "tf32"):
                            index_scores = torch.einsum("sh,sht->st", weights, scores)   # [s, T]
                        key_pos = torch.arange(T, device = index_scores.device)
                        causal = key_pos[None, :] > positions.long()[:, None]
                        index_scores = index_scores.masked_fill(causal, float("-inf"))
        k_sel = min(topk, T)
        with _region("idx.topk"):
            # Current torch/CUDA stacks capture fixed-shape torch.topk exactly
            # across changing inputs. Under the outer decode graph, index_scores
            # is the stable [1, W] bucket and rows past live T are already -inf,
            # so torch.topk is both graph-safe and guaranteed to return indices
            # below T. This remains opt-in globally; the exact 3bpw/64k runner
            # enables it after its full sparse quality and corruption gates.
            capture_torch_topk = (
                (
                    self._segment_graph_active
                    or (
                        self._prefill_graph_active
                        and _env_flag("GLM_MTP_TV_TOPK_CAPTURE_TORCH")
                    )
                )
                and _env_flag("GLM_IDX_TOPK_CAPTURE_TORCH")
            )
            graph_requires_custom_topk = (
                not capture_torch_topk
                and (
                    self._segment_graph_active
                    or self._prefill_graph_active
                    or (index_scores.is_cuda and torch.cuda.is_current_stream_capturing())
                )
            )
            use_topk_kernel = (
                graph_requires_custom_topk
                and index_scores.is_cuda
                and index_scores.dtype == torch.float
                and index_scores.is_contiguous()
                and k_sel > 0
                and T >= k_sel
            )
            if use_topk_kernel:
                sel_idx = self._glm_indexer_topk_kernel(index_scores, k_sel)  # [s, topk]
                if os.environ.get("GLM_IDX_TOPK_KERNEL_DEBUG", "0") == "1" \
                        and not torch.cuda.is_current_stream_capturing():
                    ref_idx = index_scores.topk(k_sel, dim = -1).indices.to(torch.int32)
                    set_match = (
                        sel_idx.long().sort(dim = -1).values ==
                        ref_idx.long().sort(dim = -1).values
                    ).float().mean().item()
                    ord_match = (sel_idx == ref_idx).float().mean().item()
                    print(
                        f"[GLM-IDX-TOPK-KERNEL] layer={self.layer_idx} s={s} T={T} "
                        f"k={k_sel} set_match={set_match:.6f} ord_match={ord_match:.6f}",
                        flush=True,
                    )
            else:
                sel_idx = index_scores.topk(k_sel, dim = -1).indices.to(torch.int32)  # [s, topk]
        if os.environ.get("GLM_DSA_TOPK_TRACE", "0") != "0" and s > 1:
            try:
                pos0 = int(positions[0].item())
                pos1 = int(positions[-1].item())
                tmin = int(sel_idx.min().item())
                tmax = int(sel_idx.max().item())
            except Exception:
                pos0 = pos1 = tmin = tmax = -1
            print(
                f"[DSA TOPK TRACE] full layer={self.layer_idx} dev={self.device} "
                f"s={s} T={T} pos={pos0}..{pos1} k_sel={k_sel} "
                f"sel_min={tmin} sel_max={tmax}",
                flush=True,
            )
        if os.environ.get("GLM_DSA_DEBUG") and s == 1 and not getattr(self, "_dbg_sel_logged", False):
            self._dbg_sel_logged = True
            r0 = sel_idx[0].long()
            recent = (r0 >= T - 64).sum().item()
            print(f"[DSA DEBUG] indexer sel(DECODE) layer {self.layer_idx} T={T} k_sel={k_sel} "
                  f"pos[min]={r0.min().item()} pos[max]={r0.max().item()} "
                  f"last64_selected={recent}/64 unique={r0.unique().numel()}",
                  flush=True)
        return sel_idx

    def _glm_dsa_mask_scores(self, scores, qs, qe, dsa_topk, L):
        """Additive mask: non-selected keys -> finfo.min before softmax.
        scores: [H, qsub, L]; dsa_topk: [s, topk] int32 (whole forward)."""
        sel = dsa_topk[qs:qe].long().to(scores.device)               # [qsub, topk]
        # Step-3 debug (GLM_DSA_DEBUG): the selection width k_sel = sel.shape[1]
        # is min(topk, T_at_compute) where topk is the full layer's index_topk
        # (shared layers reuse it, so their own glm_indexer_topk is 0 -- read
        # the width from sel itself). When k_sel >= L the masking is a no-op
        # (every position selected); assert that to prove the no-op independent
        # of FP noise. Print once when masking first goes active (k_sel < L).
        if os.environ.get("GLM_DSA_DEBUG"):
            k_sel = sel.shape[1]
            if k_sel >= L:
                uniq = torch.unique(sel).numel()
                assert uniq == L, \
                    f"DSA no-op violated at L={L}: unique selected={uniq} != L " \
                    f"(k_sel={k_sel})"
            elif not getattr(self, "_dbg_sparse_active_logged", False):
                self._dbg_sparse_active_logged = True
                print(f"[DSA DEBUG] layer {self.layer_idx} L={L} k_sel={k_sel}: "
                      f"masking ACTIVE ({L - k_sel} positions dropped)", flush=True)
        neg = torch.finfo(scores.dtype).min
        mask = torch.full((qe - qs, L), neg, device = scores.device, dtype = scores.dtype)
        mask.scatter_(1, sel, 0.0)
        return scores + mask.unsqueeze(0)

    def forward_nc_latent(self, x, bsz, seqlen, params):
        """Latent no-cache causal forward (quant calibration / sanity check).
        Algebra == decompressed (q_b/o_proj fused-quant, kv_b only as per-token
        wk_b/wv_b matmuls) -> should agree to ~1e-3 on FP16, within quant noise
        on EXL3."""
        assert bsz == 1, "Latent MLA no-cache path currently supports batch size 1"
        q_nope_abs, q_rope, c_kv, k_rope, q_resid = self._project_latent(x, params)
        with _region("lat.rope"):
            Q, k_rope = self._latent_rope(q_nope_abs, q_rope, k_rope, params)
        latent = torch.cat([c_kv, k_rope], dim = -1).squeeze(0)         # [s,576] float
        V = latent[:, : self.kv_lora_rank]                              # [s,512]
        Qh = Q.squeeze(0)                                              # [H,s,576]
        scores = torch.matmul(Qh, latent.t()) * self.sm_scale          # [H,s,s]
        device = Qh.device
        iq = torch.arange(seqlen, device = device).unsqueeze(1)
        ik = torch.arange(seqlen, device = device).unsqueeze(0)
        scores = scores + torch.where(ik <= iq, 0.0, float("-inf"))
        dsa_topk = self._glm_dsa_topk(x, q_resid, params, seqlen, persist = False)
        if dsa_topk is not None:
            neg = torch.finfo(scores.dtype).min
            mask = torch.full((seqlen, seqlen), neg, device = device, dtype = scores.dtype)
            mask.scatter_(1, dsa_topk.long(), 0.0)
            scores = scores + mask.unsqueeze(0)
        attn = torch.softmax(scores, dim = -1)
        out = self._latent_attention_out(attn, V, seqlen)
        return self.o_proj.forward(out, params)

    def forward_cache_latent(self, x, bsz, seqlen, params):
        if bsz > 1:
            if not params.get("glm_paged_indexer_cache", False):
                raise RuntimeError(
                    "Concurrent GLM latent inference requires paged indexer cache state"
                )
            row_params = params.get("_glm_concurrent_row_params")
            if row_params is None or len(row_params) != bsz:
                row_params = []
                for _ in range(bsz):
                    rp = dict(params)
                    rp.pop("dev_cache", None)
                    rp.pop("_glm_concurrent_row_params", None)
                    for key in list(rp):
                        if key.startswith("_glm_dsa_"):
                            rp.pop(key, None)
                    row_params.append(rp)
                params["_glm_concurrent_row_params"] = row_params

            batched_projection = None
            if seqlen == 1 and _glm_concurrent_batched_mla_enabled():
                with _region("lat_proj"):
                    q_nope_abs, q_rope, c_kv, k_rope, q_resid = \
                        self._project_latent(x, params)
                    with _region("lat.rope"):
                        Q, k_rope = self._latent_rope(
                            q_nope_abs, q_rope, k_rope, params
                        )
                batched_projection = Q, c_kv, k_rope, q_resid
                if _env_flag("GLM_CONCURRENT_BATCH_DEBUG") and not getattr(
                    self, "_glm_concurrent_batch_debug_logged", False
                ):
                    self._glm_concurrent_batch_debug_logged = True

                    def row_delta(tensor):
                        ref = tensor[:1].float()
                        delta = (tensor.float() - ref).abs()
                        return bool(torch.equal(tensor, tensor[:1].expand_as(tensor))), \
                            float(delta.max().item())

                    debug_parts = []
                    for name, tensor in (
                        ("x", x), ("Q", Q), ("c_kv", c_kv),
                        ("k_rope", k_rope), ("q_resid", q_resid),
                    ):
                        equal, max_abs = row_delta(tensor)
                        debug_parts.append(
                            f"{name}_equal={equal} {name}_max={max_abs:.8g}"
                        )
                    print(
                        f"[GLM CONCURRENT BATCH DEBUG] layer={self.layer_idx} "
                        + " ".join(debug_parts),
                        flush=True,
                    )

            batched_attention = (
                batched_projection is not None
                and _env_flag("GLM_CONCURRENT_BATCHED_ATTN", default=True)
            )
            if batched_attention:
                cache_seqlens = params.get("cache_seqlens")
                batched_attention = bool(
                    _env_flag("GLM_DSA_SPARSE")
                    and _env_flag("GLM_DSA_GATHER")
                    and isinstance(cache_seqlens, torch.Tensor)
                    and cache_seqlens.numel() == bsz
                    and min(int(value) for value in cache_seqlens.tolist())
                    + seqlen >= _glm_dsa_gather_min_ctx()
                )
            concurrent_segment_graph = bool(
                self._segment_graph_active
                and params.get("glm_concurrent_segment_graph", False)
            )

            slice_keys = (
                "block_table", "cache_seqlens", "positions", "position_ids",
                "glm_verify_cache_locs", "glm_verify_positions",
                "glm_verify_allow_mask", "_segment_graph_block_table_long",
            )
            outputs = []
            sequence_ids = params.get("glm_concurrent_sequence_ids")
            workspace_rows = getattr(params.get("cache"), "num_slots", bsz)
            for row, rp in enumerate(row_params):
                rp["_glm_concurrent_row"] = True
                rp["_glm_concurrent_workspace_row"] = row
                rp["_glm_concurrent_workspace_rows"] = workspace_rows
                rp["_glm_concurrent_workspace_owner"] = (
                    sequence_ids[row]
                    if sequence_ids is not None and row < len(sequence_ids)
                    else (id(params), row)
                )
                if concurrent_segment_graph:
                    rp["_glm_concurrent_segment_graph_row"] = True
                rp["disable_decode_segment_graph"] = True
                rp["layer_instance"] = params.get("layer_instance")
                rp["backend"] = params.get("backend")
                for key in slice_keys:
                    value = params.get(key)
                    if isinstance(value, torch.Tensor) and value.ndim > 0 \
                            and value.shape[0] == bsz:
                        rp[key] = value[row:row + 1]
                    elif value is not None:
                        rp[key] = value
                if isinstance(params.get("recurrent_states"), list):
                    rp["recurrent_states"] = params["recurrent_states"][row:row + 1]
                if concurrent_segment_graph:
                    self._segment_graph_bind_batch_row(
                        row, _cache_seqlen_host(rp) + seqlen
                    )
                if glm_target_verify_enabled(rp) and seqlen > 1:
                    out = self.forward_cache_latent_target_verify(
                        x[row:row + 1], 1, seqlen, rp
                    )
                else:
                    row_projection = None
                    if batched_projection is not None:
                        Q, c_kv, k_rope, q_resid = batched_projection
                        row_projection = (
                            Q[row:row + 1],
                            c_kv[row:row + 1],
                            k_rope[row:row + 1],
                            q_resid[row:row + 1],
                        )
                    out = self._forward_cache_latent_impl(
                        x[row:row + 1], 1, seqlen, rp,
                        preprojected=row_projection,
                        return_concurrent_attn=batched_attention,
                    )
                outputs.append(out)
            if batched_attention:
                return self._concurrent_attention_epilog(outputs, params)
            return torch.cat(outputs, dim=0)
        if glm_target_verify_enabled(params) and seqlen > 1:
            return self.forward_cache_latent_target_verify(x, bsz, seqlen, params)
        return self._forward_cache_latent_impl(x, bsz, seqlen, params)

    def forward_cache_latent_target_verify(self, x, bsz, seqlen, params):
        """Dedicated GLM target-verify MLA entry point."""
        return self._forward_cache_latent_impl(x, bsz, seqlen, params)

    def _forward_cache_latent_impl(
        self, x, bsz, seqlen, params, preprojected=None,
        return_concurrent_attn=False,
    ):
        """Latent cached forward: the engine cache (sized 1 x 576 in latent mode)
        IS the 576-wide latent [c_kv(512) | k_rope(64)]. Write the new rows into
        it via the page table, then attend over [0 .. cache_seqlens+seqlen).
        Prefill (seqlen>1) is causal; decode (seqlen==1) is dense. bsz==1."""
        assert bsz == 1, "Latent MLA cache path currently supports batch size 1"
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)
        cs = _cache_seqlen_host(params)  # sync-free host read (avoids per-layer GPU .item())
        block_table_key = (
            "_segment_graph_block_table_long"
            if self._segment_graph_active and
            "_segment_graph_block_table_long" in params
            else "block_table"
        )
        block_table = get_for_device(params, block_table_key, self.device)
        cache_block_table = (
            block_table
            if params.get("_glm_concurrent_segment_graph_row", False)
            or (
                self._segment_graph_active
                and "_segment_graph_block_table_long" in params
            )
            else get_for_device(params, "block_table", self.device)
        )
        target_verify = glm_target_verify_enabled(params)
        target_verify_window = target_verify and seqlen > 1

        if preprojected is None:
            with _region("tv_lat_proj" if target_verify_window else "lat_proj"):
                q_nope_abs, q_rope, c_kv, k_rope, q_resid = self._project_latent(x, params)
                with _region("lat.rope"):
                    Q, k_rope = self._latent_rope(q_nope_abs, q_rope, k_rope, params)   # Q[1,H,s,576], k_rope[1,s,64]
        else:
            Q, c_kv, k_rope, q_resid = preprojected

        latent_new = torch.cat([c_kv, k_rope], dim = -1).half().squeeze(0)   # [seqlen,576] half
        cache_layer = self._get_cache_layer_from_params(params)
        L = cs + seqlen
        concurrent_row = bool(params.get("_glm_concurrent_row", False))
        use_contig_cache = self._latent_contig_enabled() and not concurrent_row
        if use_contig_cache and bsz != 1:
            raise RuntimeError("GLM_MLA_SINGLE_SEQ_CONTIG_CACHE requires batch size 1")
        direct_q8_cache = bool(getattr(cache_layer, "mla_q8", False)) and \
            not use_contig_cache and not target_verify_window
        k_cache = None
        if not direct_q8_cache:
            k_cache, _ = cache_layer.get_kv(
                cache_seqlens, cache_block_table, -1
            )
        self._glm_hydrate_host_restore_mirrors(
            params,
            cache_layer,
            k_cache,
            cache_block_table,
            cs,
            use_contig_cache,
        )
        with _region("lat_cache"):
            if use_contig_cache:
                latent_contig = self._latent_write_read_contig(
                    latent_new, cs, seqlen, k_cache.shape[0] * PAGE_SIZE)
            elif direct_q8_cache:
                q8_logical_start = None
                q8_block_table_write = cache_block_table
                if self._prefill_graph_active:
                    self._ensure_prefill_graph_cs(self.device)
                    q8_logical_start = self._prefill_graph_cs
                    if "_prefill_graph_block_table_long" in params:
                        q8_block_table_write = get_for_device(
                            params, "_prefill_graph_block_table_long", self.device
                        )
                elif self._segment_graph_active:
                    self._ensure_latent_graph_idx(self.device)
                    q8_logical_start = self._latent_graph_idx
                    q8_block_table_write = block_table
                cache_layer.update_mla_rows(
                    cache_seqlens, q8_block_table_write, latent_new,
                    logical_start=q8_logical_start,
                )
                latent_contig = None
            else:
                # Sync-free page-index read: params["block_table"] is a CPU
                # int32 tensor built by the generator (it does not change during
                # the forward). Reading .tolist() on the CPU tensor avoids the
                # per-page-boundary cudaStreamSynchronize that the GPU .item()
                # path pays — critical for the F7 pipeline wavefront to overlap.
                bt_cpu_tensor = params.get("block_table")
                bt_cpu = bt_cpu_tensor[0].tolist() if bt_cpu_tensor is not None \
                    and bt_cpu_tensor.device.type == "cpu" else None
                block_table_write = get_for_device(
                    params, "_prefill_graph_block_table_long", self.device
                ) if self._prefill_graph_active else block_table
                self._latent_write_paged(k_cache, latent_new, cs, seqlen,
                                         block_table_write, block_table_cpu=bt_cpu)
                cache_layer.update_kv(
                    cache_seqlens, cache_block_table,
                    k_cache, None, seqlen,
                )
                latent_contig = None

        # b12x SM120 FP8 fast paths (OPT-IN, GLM_MLA_B12X_LATENT=1): mirror the
        # new latent into the uint8 FP8 cache when a b12x path may consume it.
        # Normal mode uses b12x for single-token decode (when enabled) and may
        # use b12x sparse extend for prefill. Hybrid mode deliberately uses only
        # sparse extend: decode falls through to dense BF16 latent attention and
        # skips b12x packing/indexing on single-token steps. GLM_DSA_GATHER=1
        # likewise routes decode through the BF16 latent path (attending only
        # over the DSA-selected keys), avoiding the b12x FP8 kernel + lat_pack.
        hybrid_sparse_prefill_dense_decode = self._hybrid_sparse_prefill_dense_decode_env()
        gather_env = os.environ.get("GLM_DSA_GATHER", "0") == "1"
        # Length-aware hybrid decode (GLM_DSA_GATHER_MIN_CTX=<N>): dense BF16
        # latent decode below N cached tokens (dense wins at short-mid context),
        # gather decode at/above N (gather is L-flat and wins past the ~32k
        # crossover). Crossing the threshold mid-generation is safe: the BF16
        # latent cache is always written, and the dense steps below keep the
        # DSA indexer K-cache in sync via a cache_only indexer call.
        gather_min_ctx = _glm_dsa_gather_min_ctx()
        gather_decode = (seqlen == 1 and gather_env and L >= gather_min_ctx)
        dense_decode_below_min = (seqlen == 1 and gather_env and L < gather_min_ctx)
        tv_extend = target_verify_window and _env_flag("GLM_MTP_TV_EXTEND")
        tv_bmm_attn = _env_flag("GLM_MTP_TV_BMM_ATTN", default=tv_extend)
        cache_capacity = (
            int(k_cache.shape[0]) * PAGE_SIZE
            if k_cache is not None else int(cache_layer.max_num_tokens)
        )
        if self._b12x_latent_wanted and not concurrent_row \
                and not (hybrid_sparse_prefill_dense_decode and seqlen == 1):
            # Skip the b12x FP8 pack for single-token decode when gather is on:
            # the gather path attends from the BF16 latent cache and never reads
            # the uint8 b12x cache, so lat_pack would be pure overhead. Prefill
            # (seqlen>1) still packs (the b12x extend kernel consumes it).
            if not (seqlen == 1 and (gather_decode or dense_decode_below_min)):
                with _region("lat_pack"):
                    self._b12x_pack_new(c_kv, k_rope, cs, seqlen)
            if seqlen == 1 and not gather_decode and not dense_decode_below_min:
                return self.forward_cache_latent_b12x(Q, x, q_resid, L, params)
            if (
                seqlen > 1 and (not target_verify or (tv_extend and L >= gather_min_ctx)) and
                self._b12x_extend_wanted and L >= self.glm_indexer_topk and
                not self._b12x_extend_skip_device()
            ):
                return self.forward_cache_latent_b12x_extend(
                    Q, x, q_resid, cs, seqlen, L, params)

        def read_latent_cache():
            with _region("lat_cache"):
                block_table_read = get_for_device(
                    params, "_prefill_graph_block_table_long", self.device
                ) if self._prefill_graph_active and "_prefill_graph_block_table_long" in params else block_table
                if latent_contig is not None:
                    if target_verify_window and self._segment_graph_active:
                        return self._decode_graph_latent(latent_contig, L)[0]
                    return latent_contig
                read_L = L
                if target_verify_window and (
                    self._prefill_graph_active or self._segment_graph_active
                ):
                    # Replays within a length bucket may select rows appended
                    # after capture. Read the graph's fixed-capacity paged view,
                    # not the capture-time [:L] prefix.
                    read_L = self._decode_graph_bucket(L)
                    read_L = min(
                        read_L,
                        int(block_table_read.shape[1]) * PAGE_SIZE,
                        cache_capacity,
                    )
                if direct_q8_cache:
                    return cache_layer.get_mla_prefix(read_L, block_table_read)
                return self._latent_read_paged(k_cache, read_L, block_table_read)

        target_verify_direct_paged_attn = (
            target_verify_window and
            ((not tv_extend and _env_flag("GLM_TARGET_VERIFY_FUSED")) or tv_bmm_attn)
        )
        defer_segment_decode_latent = (
            self._segment_graph_active and seqlen == 1 and not use_contig_cache
        )
        # Phase-1 TV segment graph: the dense TV-extend path needs a fixed
        # bucket-width latent read. Defer the normal [L,576] paged read so the
        # graph does not capture a length-specialized gather before bucketing.
        defer_tv_extend_dense_graph_latent = (
            target_verify_window and tv_extend and
            (self._prefill_graph_active or self._segment_graph_active) and
            L < gather_min_ctx
        )
        defer_target_verify_latent = (
            target_verify_direct_paged_attn or defer_tv_extend_dense_graph_latent
            or defer_segment_decode_latent
        )
        defer_q8_gather_latent = (
            direct_q8_cache and seqlen == 1 and gather_env and
            L >= gather_min_ctx
        )
        latent = None if defer_target_verify_latent or defer_q8_gather_latent \
            else read_latent_cache()

        # Phase 3 DSA: run the indexer (full layer) or reuse the previous full
        # layer's selection (shared layer), then mask non-selected keys out of
        # the latent attention. Default OFF (GLM_DSA_SPARSE); when off, or when
        # no indexer is registered and no prior selection exists, stays dense.
        if cs == 0:
            # Fresh sequence: drop stale per-request indexer/top-k state.
            self._glm_begin_sequence()
        # Sparse decode masking (default) + dense prefill. HF applies the
        # indexer during prefill too, but sparse prefill on the quantized model
        # degrades the cached hidden states past index_topk and collapses
        # generation (see GLM/experiment_result.md); dense prefill + sparse
        # decode is the validated Step-3 config and matches the handover's
        # 'prefill stays BF16 SDPA (Step E territory)' intent. The indexer key
        # cache is still built during prefill (below) so decode can select.
        # Force sparse prefill with GLM_DSA_PREFILL_SPARSE=1 (Step E).
        prefill_sparse = os.environ.get("GLM_DSA_PREFILL_SPARSE", "0") != "0"
        # Sparse prefill via per-query GATHER for the torch fallback layers
        # (GLM_DSA_PREFILL_GATHER=1). The b12x-extend layers already do sparse
        # prefill and return above; this makes the non-SM120 tail layers sparse
        # too (attend over each query's top-k selection instead of all L keys),
        # replacing the O(L^2) dense tail attention that dominates TTFT at
        # 64k+. Needs a real selection, so it disables prefill cache_only.
        prefill_gather = (
            (target_verify_window and not (tv_extend and L < gather_min_ctx)) or
            (
                seqlen > 1 and not target_verify and
                os.environ.get("GLM_DSA_PREFILL_GATHER", "0") != "0"
            )
        )
        # During dense prefill the selection is unused (mask off), so build the
        # indexer K-cache cheaply (cache_only) -- skip the [s,nH,T] scoring that
        # OOMs the packed weight GPUs at long context.
        prefill_cache_only = (seqlen > 1 and not prefill_sparse and not prefill_gather)
        if hybrid_sparse_prefill_dense_decode and seqlen == 1:
            dsa_topk = None
        else:
            # Dense decode below the gather threshold: keep the indexer K-cache
            # in sync (cache_only appends this token's indexer key without the
            # scoring/topk) so gather selection is correct once L crosses
            # GLM_DSA_GATHER_MIN_CTX mid-generation.
            with _region("tv_idx" if target_verify_window else "pf_idx"):
                dsa_topk = self._glm_dsa_topk(x, q_resid, params, L, persist = True,
                                              cache_only = prefill_cache_only or
                                                           dense_decode_below_min)
        mask_dsa = dsa_topk is not None and (seqlen == 1 or prefill_sparse)
        gather_prefill = prefill_gather and dsa_topk is not None and not prefill_sparse
        target_verify_fused_ready = (
            defer_target_verify_latent and gather_prefill and dsa_topk is not None
        )
        if latent is None and not target_verify_fused_ready \
                and not defer_tv_extend_dense_graph_latent and not defer_segment_decode_latent \
                and not defer_q8_gather_latent:
            latent = read_latent_cache()

        # Sparse gather optimization (GLM_DSA_GATHER=1): instead of computing
        # attention scores over ALL L cached keys and masking the non-selected
        # positions to -inf (the mask_dsa path), GATHER only the DSA-indexer-
        # selected keys from the BF16 latent cache and attend over just those.
        # Algebraically identical to the mask (softmax(x with -inf at j) ==
        # softmax(x[sel])) but avoids the [H, s, L] score matmul, replacing it
        # with [H, s, k_sel] (k_sel=2048 << L at long context). Decode-only
        # (seqlen==1); prefill keeps the causal+mask path (sel is per-query).
        gather_sparse = (
            mask_dsa and seqlen == 1 and
            os.environ.get("GLM_DSA_GATHER", "0") == "1"
        )
        attention_gate_ref_latent = None
        attention_gate_ref_sel = None
        if gather_sparse:
            # dsa_topk is [1, k_sel] int32 indexing [0, L) logical positions.
            # Explicit MTP shared-topk experiments may reuse the same top-k
            # tensor. Reuse already-gathered latent rows for this MLA module
            # when that happens; the BF16 latent cache is append-only.
            cache_enabled = _env_flag("GLM_DSA_GATHER_CACHE") and not self._segment_graph_active
            cached_latent = self._glm_gather_cached_latent
            latent_device = latent_new.device if latent is None else latent.device
            cache_hit = (
                cache_enabled and
                params.get("_glm_dsa_topk_reused", False) and
                self._glm_gather_cached_topk is dsa_topk and
                cached_latent is not None and
                cached_latent.device == latent_device and
                self._glm_gather_cached_L <= L
            )
            if cache_hit:
                if _env_flag("GLM_DSA_GATHER_CACHE_CHECK"):
                    sel = dsa_topk[0].long().to(latent_device)
                    fresh_latent = cache_layer.get_mla_rows(
                        sel, cache_block_table
                    ) if direct_q8_cache else latent[sel]
                    if not torch.equal(cached_latent, fresh_latent):
                        max_diff = (cached_latent - fresh_latent).abs().max().item()
                        raise RuntimeError(
                            "GLM_DSA_GATHER_CACHE stale cache hit: "
                            f"layer={self.layer_idx} L={L} "
                            f"cached_L={self._glm_gather_cached_L} "
                            f"topk_pos={params.get('_glm_dsa_topk_pos', -1)} "
                            f"cached_topk_pos={self._glm_gather_cached_topk_pos} "
                            f"max_diff={max_diff}"
                        )
                latent = cached_latent.clone() if _env_flag("GLM_DSA_GATHER_CACHE_CLONE") else cached_latent
            else:
                gather_device = latent_device
                sel = dsa_topk[0].long().to(gather_device)      # [k_sel]
                attention_gate = (
                    os.environ.get("GLM_IDX_TOPK_ATTENTION_GATE", "0") == "1"
                    and not self._idx_topk_attention_gate_done
                    and self._idx_topk_attention_ref is not None
                    and not torch.cuda.is_current_stream_capturing()
                )
                if attention_gate:
                    attention_gate_ref_sel = self._idx_topk_attention_ref[0].long().to(gather_device)
                if _env_flag("GLM_DSA_GATHER_BOUNDS_CHECK") and not self._segment_graph_active:
                    sel_min = int(sel.min().item()) if sel.numel() else 0
                    sel_max = int(sel.max().item()) if sel.numel() else -1
                    latent_len = L if latent is None else int(latent.shape[0])
                    if sel_min < 0 or sel_max >= latent_len:
                        raise RuntimeError(
                            "GLM DSA gather index out of bounds: "
                            f"layer={self.layer_idx} dev={self.device} "
                            f"cs={cs} seqlen={seqlen} L={L} "
                            f"latent_len={latent_len} sel_min={sel_min} sel_max={sel_max} "
                            f"idx_kcache_len={getattr(self, '_glm_idx_kcache_len', -1)} "
                            f"topk_pos={params.get('_glm_dsa_topk_pos', -1)} "
                            f"target_verify={target_verify} "
                            f"cache_shape={tuple(k_cache.shape) if k_cache is not None else ('q8', cache_capacity)} "
                            f"block_table_shape={tuple(block_table.shape)}"
                        )
                if direct_q8_cache:
                    latent = cache_layer.get_mla_rows(sel, cache_block_table)
                    if attention_gate_ref_sel is not None:
                        attention_gate_ref_latent = cache_layer.get_mla_rows(
                            attention_gate_ref_sel, cache_block_table
                        )
                elif self._segment_graph_active and not use_contig_cache:
                    page_off = torch.div(sel, PAGE_SIZE, rounding_mode="floor")
                    tok_off = sel - page_off * PAGE_SIZE
                    bt = block_table[0].to(device=latent_new.device, dtype=torch.long)
                    pages = bt.index_select(0, page_off)
                    latent = k_cache[pages, tok_off, 0, :].contiguous()
                    if attention_gate_ref_sel is not None:
                        ref_page_off = torch.div(
                            attention_gate_ref_sel, PAGE_SIZE, rounding_mode="floor"
                        )
                        ref_tok_off = attention_gate_ref_sel - ref_page_off * PAGE_SIZE
                        ref_pages = bt.index_select(0, ref_page_off)
                        attention_gate_ref_latent = k_cache[
                            ref_pages, ref_tok_off, 0, :
                        ].contiguous()
                else:
                    # A segment graph replays while L grows within the same
                    # cache bucket. Capture the fixed-capacity contiguous view,
                    # not the capture-time [:L] slice, so a later token may
                    # select a newly appended row without indexing past the
                    # captured source shape.
                    if self._segment_graph_active and use_contig_cache:
                        latent_source, _ = self._decode_graph_latent(
                            latent_contig, L
                        )
                    else:
                        latent_source = latent
                    latent = latent_source[sel]                 # [k_sel, 576] gathered
                    if attention_gate_ref_sel is not None:
                        attention_gate_ref_latent = latent_source[
                            attention_gate_ref_sel
                        ].contiguous()
                if cache_enabled:
                    self._glm_gather_cached_topk = dsa_topk
                    self._glm_gather_cached_topk_pos = params.get("_glm_dsa_topk_pos", -1)
                    self._glm_gather_cached_latent = latent
                    self._glm_gather_cached_L = L
            mask_dsa = False                                # gathered, no mask needed

        # Per-segment CUDA-graph decode/TV support: pad the latent read to a
        # fixed bucket width W so attention shapes are graph-stable. Decode uses
        # the contig cache; TV-extend dense windows use a fixed-width paged read
        # while the outer TV graph is active. Stale rows [T:W] are masked to
        # -inf in the softmax via a fixed-address device tensor.
        decode_graph = seqlen == 1 and self._decode_graph_enabled() and \
            use_contig_cache and latent_contig is not None and not mask_dsa and \
            not gather_sparse
        segment_contig_graph = self._segment_graph_active and seqlen == 1 and \
            use_contig_cache and latent_contig is not None and not mask_dsa and \
            not gather_sparse
        segment_paged_graph = self._segment_graph_active and seqlen == 1 and \
            not use_contig_cache and not mask_dsa and not gather_sparse
        tv_dense_graph = target_verify_window and tv_extend and \
            self._prefill_graph_active and not gather_prefill and not mask_dsa and \
            not gather_sparse
        graph_bucket_attention = decode_graph or segment_contig_graph \
            or segment_paged_graph or tv_dense_graph
        if graph_bucket_attention:
            if decode_graph or segment_contig_graph:
                latent, attn_L = self._decode_graph_latent(latent_contig, L)
            else:
                if not torch.cuda.is_current_stream_capturing():
                    self._decode_graph_set_T(L)
                attn_L = self._decode_graph_bucket(L)
                block_table_read = get_for_device(
                    params, "_prefill_graph_block_table_long", self.device
                ) if "_prefill_graph_block_table_long" in params else block_table
                attn_L = min(
                    attn_L,
                    int(block_table_read.shape[1]) * PAGE_SIZE,
                    cache_capacity,
                )
                latent = cache_layer.get_mla_prefix(attn_L, block_table_read) \
                    if direct_q8_cache else \
                    self._latent_read_paged(k_cache, attn_L, block_table_read).half()
        else:
            attn_L = latent.shape[0] if gather_sparse else L

        Qh = Q.squeeze(0)                                                  # [H,s,576]
        self._segment_graph_attention_trace(params, "mla_q", Qh)
        if dsa_topk is not None:
            self._segment_graph_attention_trace(params, "mla_topk", dsa_topk)
        device = Qh.device
        mode = _f9_non_sm120_matmul_mode_for_device(device)
        if return_concurrent_attn:
            if not gather_sparse or graph_bucket_attention or mask_dsa:
                raise RuntimeError(
                    "Batched concurrent MLA epilog requires sparse gather decode"
                )
            if attention_gate_ref_latent is not None:
                raise RuntimeError(
                    "Batched concurrent MLA epilog is incompatible with the attention gate"
                )
            return Qh, latent
        fused_sm120_only = os.environ.get("GLM_FUSED_MLA_ATTN_SM120_ONLY", "1") != "0"
        fused_device_ok = True
        if fused_sm120_only:
            fused_device_ok = getattr(self, "_fused_mla_sm120_ok", None)
            if fused_device_ok is None:
                fused_device_ok = torch.cuda.get_device_capability(self.device)[0] >= 12
                self._fused_mla_sm120_ok = fused_device_ok
        use_fused_mla_attn = (
            os.environ.get("GLM_FUSED_MLA_ATTN", "0") != "0" and
            fused_device_ok and
            seqlen == 1 and
            latent.is_contiguous() and
            not graph_bucket_attention and
            not mask_dsa and
            not gather_sparse
        )
        if use_fused_mla_attn:
            fused_impl = os.environ.get("GLM_FUSED_MLA_ATTN_IMPL", "llama")
            if fused_impl == "llama":
                fused_name = "glm_mla_attn_decode_llama"
                q_fused = Qh[:, 0, :].half().contiguous()
            elif fused_impl == "tiled":
                fused_name = "glm_mla_attn_decode_tiled"
                q_fused = Qh[:, 0, :].half().contiguous()
            elif fused_impl == "scalar":
                fused_name = "glm_mla_attn_decode"
                q_fused = Qh[:, 0, :].contiguous()
            else:
                raise RuntimeError(f"Unsupported GLM_FUSED_MLA_ATTN_IMPL={fused_impl!r}")
            fused_attn = getattr(ext, fused_name, None)
            if fused_attn is None:
                raise RuntimeError(f"GLM_FUSED_MLA_ATTN=1 requires an extension build with {fused_name}")
            out_pv_2d = torch.empty(
                self.num_heads, self.kv_lora_rank,
                dtype = torch.float, device = device)                       # [H,512]
            kv_chunk = int(os.environ.get("GLM_FUSED_MLA_ATTN_CHUNK", "256"))
            with _region("pf_attn_fused"):
                fused_attn(q_fused, latent, out_pv_2d, kv_chunk, float(self.sm_scale))
            out_pv = out_pv_2d.unsqueeze(1)                                # [H,1,512]
        elif (
            target_verify_window and gather_prefill and tv_bmm_attn
        ):
            # Gather only the DSA-selected latent rows directly from the paged
            # cache, then batch all verifier queries. TV-extend enables this by
            # default to avoid reconstructing the full [L,576] prefix on the
            # non-b12x fallback devices; GLM_MTP_TV_BMM_ATTN=0 rolls it back.
            # Keep the configured matmul mode so the optimization changes only
            # the paged read/gather schedule, not attention precision.
            sel = dsa_topk.long().to(device)                                # [s,k]
            sel_gather = sel.clamp(0, L - 1)
            page_off = torch.div(sel_gather, PAGE_SIZE, rounding_mode = "floor")
            tok_off = sel_gather - page_off * PAGE_SIZE
            bt = block_table[0].to(device = device, dtype = torch.long)
            pages = bt.index_select(0, page_off.reshape(-1)).view_as(page_off)
            latent_gathered = k_cache[pages, tok_off, 0, :].contiguous()     # [s,k,576] half
            q_t = Qh.permute(1, 0, 2).contiguous()                          # [s,H,576]
            if mode == "bf16":
                q_t = q_t.to(torch.bfloat16)
                gath = latent_gathered.to(torch.bfloat16)
            else:
                gath = latent_gathered.float()
            out_pv = torch.empty(
                self.num_heads, seqlen, self.kv_lora_rank,
                dtype = torch.float, device = device)                       # [H,s,512]
            with _region("tv_attn"):
                with _tf32_matmul(mode == "tf32"):
                    scores = torch.bmm(q_t, gath.transpose(1, 2)) * self.sm_scale  # [s,H,k]
                if mode == "bf16":
                    scores = scores.float()
                if self._prefill_graph_active or self._segment_graph_active:
                    if self._prefill_graph_active:
                        self._ensure_prefill_graph_cs(device)
                        cs_pos = self._prefill_graph_cs.to(torch.long)
                    else:
                        self._ensure_latent_graph_idx(device)
                        cs_pos = self._latent_graph_idx.to(torch.long)
                else:
                    cs_pos = cs
                pos_q = torch.arange(seqlen, device = device, dtype = torch.long).unsqueeze(1) + cs_pos
                fut = sel > pos_q                                           # [s,k]
                scores = scores.masked_fill(fut.unsqueeze(1), float("-inf"))
                attn = torch.softmax(scores, dim = -1)
                with _tf32_matmul(mode == "tf32"):
                    pv = torch.bmm(
                        attn.to(torch.bfloat16) if mode == "bf16" else attn,
                        gath[:, :, : self.kv_lora_rank],
                    )                                                        # [s,H,512]
                out_pv = pv.float().permute(1, 0, 2).contiguous()            # [H,s,512]
        elif (
            target_verify_window and gather_prefill and not tv_extend and
            _env_flag("GLM_TARGET_VERIFY_FUSED")
        ):
            sel_i = dsa_topk.to(device = device, dtype = torch.int32).contiguous()
            q_fused = Qh.half().contiguous()                                 # [H,s,576]
            out_pv = torch.empty(
                self.num_heads, seqlen, self.kv_lora_rank,
                dtype = torch.float, device = device)                        # [H,s,512]
            if _env_flag("GLM_TARGET_VERIFY_FUSED_GATHER"):
                fused_attn = getattr(ext, "glm_mla_attn_target_verify", None)
                if fused_attn is None:
                    raise RuntimeError("GLM_TARGET_VERIFY_FUSED_GATHER=1 requires an extension build with glm_mla_attn_target_verify")
                latent_for_gather = latent if latent is not None else read_latent_cache()
                sel_long = sel_i.long().clamp_(0, L - 1)
                latent_gathered = latent_for_gather[sel_long].contiguous()    # [s,k,576] half
                with _region("tv_attn"):
                    fused_attn(q_fused, latent_gathered, sel_i, out_pv, int(cs), float(self.sm_scale))
            else:
                fused_attn = getattr(ext, "glm_mla_attn_target_verify_paged", None)
                if fused_attn is None:
                    raise RuntimeError("GLM_TARGET_VERIFY_FUSED=1 requires an extension build with glm_mla_attn_target_verify_paged")
                block_table_i = block_table.to(device = device, dtype = torch.int32).contiguous()
                with _region("tv_attn"):
                    if self._prefill_graph_active or self._segment_graph_active:
                        # Graph-safe: pass cs via device tensor so the captured
                        # graph replays correctly with a different cs each step.
                        if self._prefill_graph_active:
                            self._ensure_prefill_graph_cs(device)
                            graph_cs = self._prefill_graph_cs
                        else:
                            self._ensure_latent_graph_idx(device)
                            graph_cs = self._latent_graph_idx
                        cs_i32 = graph_cs.to(torch.int32)
                        fused_attn_graph = getattr(ext, "glm_mla_attn_target_verify_paged_graph", None)
                        if fused_attn_graph is None:
                            raise RuntimeError("GLM_MTP_TV_GRAPH requires glm_mla_attn_target_verify_paged_graph")
                        fused_attn_graph(q_fused, k_cache, block_table_i, sel_i, out_pv, cs_i32, float(self.sm_scale))
                    else:
                        fused_attn(q_fused, k_cache, block_table_i, sel_i, out_pv, int(cs), float(self.sm_scale))
        else:
            if latent is None:
                latent = read_latent_cache()
            if not gather_prefill:
                # The gather-prefill branch reads only [qt,k,576] slices per
                # tile, so keep the full latent in half and upcast the gathered
                # rows instead -- the [L,576] fp32 copy (300 MB at 128k) is
                # exactly what the packed tail GPUs cannot afford.
                latent = latent.to(torch.bfloat16) if mode == "bf16" else latent.float()
            self._segment_graph_attention_trace(params, "mla_latent", latent)
            V = latent[:, : self.kv_lora_rank]                              # [attn_L,512]
            # flash_attn in this build caps head_dim at 256, but the latent
            # head_dim is 576, so the fused kernel cannot be used. Plain-torch
            # matmul attention would materialize the full [H, s, attn_L] score matrix,
            # which OOMs on long prefill (the layer-split GPUs are ~full of weights
            # with only ~1 GB free). Sub-chunk over the query dimension so the peak
            # is [H, qsub, attn_L] regardless of seqlen. The algebra is identical
            # (softmax is per query row, independent across query positions). Tune
            # via GLM_MLA_LATENT_QSUB (default 32; decode seqlen==1 is a single block).
            # TV-extend windows (GLM_MTP_TV_EXTEND=1) must mirror the plain
            # extend path: batch all S verify queries in one tile. The qsub=1
            # forcing below predates TV-extend (2026-07-06 draft-only probe);
            # per-row tiles triple the score/PV latent traffic at S=3 and
            # serialize 3x the kernel launches per layer. The batched causal
            # loop is algebraically identical (softmax is per query row; the
            # causal mask is applied per row via iq = arange + cs + qs).
            qsub = 1 if (target_verify and not tv_extend) else \
                int(os.environ.get("GLM_MLA_LATENT_QSUB", "32"))
            lt = latent.t()                                                 # [576, attn_L]
            out_pv = torch.empty(
                self.num_heads, seqlen, self.kv_lora_rank,
                dtype = torch.float, device = device)                       # [H, s, 512]
            with _region("tv_attn" if target_verify_window else "pf_attn"):
                for qs in range(0, seqlen, qsub):
                    qe = min(qs + qsub, seqlen)
                    if gather_prefill:
                        # Sparse prefill gather: each query attends only over
                        # its own DSA top-k keys. Gather [qt,k,576] rows, then
                        # batched per-query matmuls -> [qt,H,k] scores instead
                        # of [H,qt,L]. The indexer's -inf padding rows (queries
                        # with pos < k_sel valid keys) can point at future
                        # positions, so causality is re-applied on the gathered
                        # key POSITIONS (sel > query pos -> -inf), exactly the
                        # mask the dense path applies on all L columns.
                        sel = dsa_topk[qs:qe].long().to(latent.device)   # [qt, k]
                        # Under TV graph replay, L is the capture-time Python
                        # value. Torch top-k already causally masks positions
                        # above the live device-side cs, so clamp only to the
                        # fixed graph source capacity instead of stale L.
                        sel_gather = sel.clamp(
                            0,
                            latent.shape[0] - 1
                            if self._prefill_graph_active or self._segment_graph_active
                            else L - 1,
                        )
                        gath = latent[sel_gather]
                        gath = gath.to(torch.bfloat16) if mode == "bf16" else gath.float()
                        q_t = Qh[:, qs:qe, :].permute(1, 0, 2)           # [qt, H, 576]
                        if mode == "bf16":
                            q_t = q_t.to(torch.bfloat16)
                        with _tf32_matmul(mode == "tf32"):
                            scores = torch.bmm(q_t, gath.transpose(1, 2)) * self.sm_scale  # [qt,H,k]
                        if mode == "bf16":
                            scores = scores.float()
                        if self._prefill_graph_active or self._segment_graph_active:
                            if self._prefill_graph_active:
                                self._ensure_prefill_graph_cs(device)
                                cs_pos = self._prefill_graph_cs.to(torch.long)
                            else:
                                self._ensure_latent_graph_idx(device)
                                cs_pos = self._latent_graph_idx.to(torch.long)
                        else:
                            cs_pos = cs
                        pos_q = torch.arange(qe - qs, device = device).unsqueeze(1) + cs_pos + qs
                        fut = sel > pos_q                                # [qt, k]
                        scores = scores.masked_fill(fut.unsqueeze(1), float("-inf"))
                        attn = torch.softmax(scores, dim = -1)           # [qt, H, k]
                        with _tf32_matmul(mode == "tf32"):
                            pv = torch.bmm(
                                attn.to(torch.bfloat16) if mode == "bf16" else attn,
                                gath[:, :, : self.kv_lora_rank]
                            )  # [qt,H,512]
                        out_pv[:, qs:qe] = pv.float().permute(1, 0, 2)   # [H, qt, 512]
                        continue
                    q_mm = Qh[:, qs:qe, :].to(torch.bfloat16) if mode == "bf16" else Qh[:, qs:qe, :]
                    with _tf32_matmul(mode == "tf32"):
                        scores = torch.matmul(q_mm, lt) * self.sm_scale  # [H, qsub, attn_L]
                    if mode == "bf16":
                        scores = scores.float()
                    if graph_bucket_attention:
                        # Mask stale rows [T:attn_L] to -inf so the padded bucket
                        # does not pollute softmax. T is read from a fixed-address
                        # device tensor (_decode_graph_T) so this is graph-safe.
                        key_pos = torch.arange(attn_L, device = device)
                        stale = key_pos[None, None, :] >= self._decode_graph_T[:, None, None]
                        scores = scores.masked_fill(stale, float("-inf"))
                    if seqlen > 1:
                        # prefill: token i (global pos cs+qs+i) attends to K[0 .. cs+qs+i]
                        if self._prefill_graph_active or self._segment_graph_active:
                            if self._prefill_graph_active:
                                self._ensure_prefill_graph_cs(device)
                                cs_pos = self._prefill_graph_cs.to(torch.long)
                            else:
                                self._ensure_latent_graph_idx(device)
                                cs_pos = self._latent_graph_idx.to(torch.long)
                        else:
                            cs_pos = cs
                        iq = torch.arange(qe - qs, device = device).unsqueeze(1) + cs_pos + qs  # [qsub,1]
                        ik = torch.arange(attn_L, device = device).unsqueeze(0)            # [1,attn_L]
                        scores = scores + torch.where(ik <= iq, 0.0, float("-inf"))
                    if mask_dsa:
                        scores = self._glm_dsa_mask_scores(scores, qs, qe, dsa_topk, L)
                    self._segment_graph_attention_trace(params, "mla_scores", scores)
                    attn = torch.softmax(scores, dim = -1)                      # [H, qsub, L]
                    self._segment_graph_attention_trace(params, "mla_softmax", attn)
                    with _tf32_matmul(mode == "tf32"):
                        pv = torch.matmul(attn.to(torch.bfloat16) if mode == "bf16" else attn, V)
                    self._segment_graph_attention_trace(params, "mla_pv", pv)
                    out_pv[:, qs:qe] = pv.float()                    # [H, qsub, 512]
        self._segment_graph_attention_trace(params, "mla_out_pv", out_pv)
        attention_gate_ref_pv = None
        if attention_gate_ref_latent is not None:
            ref_latent = (
                attention_gate_ref_latent.to(torch.bfloat16)
                if mode == "bf16" else attention_gate_ref_latent.float()
            )
            ref_q = Qh[:, :1, :].to(torch.bfloat16) if mode == "bf16" else Qh[:, :1, :]
            with _tf32_matmul(mode == "tf32"):
                ref_scores = torch.matmul(ref_q, ref_latent.t()) * self.sm_scale
            if mode == "bf16":
                ref_scores = ref_scores.float()
            ref_attn = torch.softmax(ref_scores, dim=-1)
            with _tf32_matmul(mode == "tf32"):
                ref_pv = torch.matmul(
                    ref_attn.to(torch.bfloat16) if mode == "bf16" else ref_attn,
                    ref_latent[:, : self.kv_lora_rank],
                )
            attention_gate_ref_pv = ref_pv.float()
        # runtime V-decompress (out_pv @ wv_b) once over the whole chunk
        with _region("tv_vdec" if target_verify_window else "pf_vdec"):
            decode_style_verify = target_verify and _env_flag("GLM_MLA_DECODE_EINSUM_FP16")
            if self._latent_decode_einsum_fp16(seqlen) or decode_style_verify:
                # out_pv is fp32 from latent attention; this path explicitly
                # downcasts it for decode-only V decompression, then returns
                # fp32 to preserve the existing downstream contract.
                if seqlen == 1 and _env_flag("GLM_MLA_DECODE_BMM"):
                    out_h = torch.bmm(out_pv.half(), self.wv_b.transpose(1, 2)).float()
                else:
                    out_h = torch.einsum("hsd,hed->hse", out_pv.half(), self.wv_b).float()
            else:
                if mode == "bf16":
                    out_h = torch.einsum(
                        "hsd,hed->hse", out_pv.to(torch.bfloat16), self.wv_b.to(torch.bfloat16)
                    ).float()
                else:
                    with _tf32_matmul(mode == "tf32"):
                        out_h = torch.einsum("hsd,hed->hse", out_pv, self.wv_b.float())  # [H, s, 256]
            out = out_h.permute(1, 0, 2).contiguous().reshape(
                seqlen, self.num_heads * self.v_head_dim)                     # [s, H*256]
            out = out.unsqueeze(0).half()                                     # [1, s, H*256]
            self._segment_graph_attention_trace(params, "mla_vdec", out)
            attention_gate_ref_out = None
            if attention_gate_ref_pv is not None:
                if self._latent_decode_einsum_fp16(seqlen):
                    ref_out_h = torch.einsum(
                        "hsd,hed->hse", attention_gate_ref_pv.half(), self.wv_b
                    ).float()
                elif mode == "bf16":
                    ref_out_h = torch.einsum(
                        "hsd,hed->hse",
                        attention_gate_ref_pv.to(torch.bfloat16),
                        self.wv_b.to(torch.bfloat16),
                    ).float()
                else:
                    with _tf32_matmul(mode == "tf32"):
                        ref_out_h = torch.einsum(
                            "hsd,hed->hse", attention_gate_ref_pv, self.wv_b.float()
                        )
                attention_gate_ref_out = ref_out_h.permute(1, 0, 2).contiguous().reshape(
                    seqlen, self.num_heads * self.v_head_dim
                ).unsqueeze(0).half()
        with _region("tv_oproj" if target_verify_window else "pf_oproj"):
            result = self.o_proj.forward(out, params)
            self._segment_graph_attention_trace(params, "mla_oproj", result)
            if attention_gate_ref_out is not None:
                ref_result = self.o_proj.forward(attention_gate_ref_out, params)

                def metrics(candidate, reference):
                    delta = (candidate.float() - reference.float()).abs()
                    cosine = F.cosine_similarity(
                        candidate.float().reshape(1, -1),
                        reference.float().reshape(1, -1),
                    ).item()
                    return cosine, delta.max().item(), delta.mean().item(), bool(
                        torch.isfinite(candidate).all() and torch.isfinite(reference).all()
                    )

                pv_metrics = metrics(out_pv, attention_gate_ref_pv)
                vdec_metrics = metrics(out, attention_gate_ref_out)
                result_metrics = metrics(result, ref_result)
                set_match = torch.equal(
                    dsa_topk.long().sort(dim=-1).values,
                    self._idx_topk_attention_ref.long().sort(dim=-1).values,
                )
                order_match = (dsa_topk == self._idx_topk_attention_ref).float().mean().item()
                print(
                    f"[GLM-IDX-ATTN-GATE] layer={self.layer_idx} device={self.device} "
                    f"L={L} set_match={set_match} order_match={order_match:.6f} "
                    f"pv_cos={pv_metrics[0]:.9f} pv_max={pv_metrics[1]:.6g} "
                    f"pv_mean={pv_metrics[2]:.6g} pv_finite={pv_metrics[3]} "
                    f"vdec_cos={vdec_metrics[0]:.9f} vdec_max={vdec_metrics[1]:.6g} "
                    f"vdec_mean={vdec_metrics[2]:.6g} vdec_finite={vdec_metrics[3]} "
                    f"oproj_cos={result_metrics[0]:.9f} oproj_max={result_metrics[1]:.6g} "
                    f"oproj_mean={result_metrics[2]:.6g} oproj_finite={result_metrics[3]}",
                    flush=True,
                )
                self._idx_topk_attention_gate_done = True
                self._idx_topk_attention_ref = None
            return result
