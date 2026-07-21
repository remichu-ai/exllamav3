from __future__ import annotations
from typing_extensions import override
import torch
import time
from ..model.config import Config
from ..util.rope import RopeSettings, RoPE
from ..util.tensor import get_for_device, to2
from . import Module, Linear, RMSNorm, LayerNorm
from ..constants import PAGE_SIZE
from .multilinear import MultiLinear
from ..ext import exllamav3_ext as ext
from ..model.model_tp_alloc import TPAllocation
from ..util import profile_opt
from ..util.tensor import g_tensor_cache
from .attention_fn import attn_dispatch
from .minimax_m3_indexer import (
    minimax_m3_index_decode_torch,
    minimax_m3_index_prefill_torch,
    minimax_m3_update_index_k_cache_torch,
)
from .minimax_m3_indexer_triton import (
    has_triton as has_minimax_m3_indexer_triton,
    minimax_m3_index_prefill_triton,
    minimax_m3_index_prefill_fused_triton,
    minimax_m3_index_score_triton,
    minimax_m3_index_score_triton_parallel_blocks,
    minimax_m3_index_topk_triton,
    minimax_m3_index_decode_triton,
    minimax_m3_index_decode_fused_triton,
)
from .minimax_m3_sparse_attn import (
    minimax_m3_sparse_attention_prefill_triton,
    minimax_m3_sparse_attention_prefill_kv_outer_triton,
    minimax_m3_sparse_attention_prefill_kv_outer_fused_triton,
    minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton,
    minimax_m3_sparse_attention_prefill_qtile_triton,
    minimax_m3_sparse_attention_decode_triton,
    minimax_m3_sparse_attention_torch,
    minimax_m3_sparse_attention_torch_sample,
)


def minimax_m3_index_score_dtype(params: dict) -> torch.dtype:
    """Resolve the index-score dtype for the MiniMax-M3 sparse indexer.

    Default is FP32 (the historical behavior: index-K cache stored FP32, projections
    upcast FP16->FP32). ``minimax_m3_index_score_dtype="fp16"`` selects the Tier 1
    low-precision path: FP16 index-K cache + FP16 tl.dot scoring (FP32 accumulate),
    ~1.9x faster score kernel at 32k but can flip top-k ties at long context.
    ``"fp8"`` selects the Tier 2b FP8 E4M3 path (SM89+ only): FP8 cache + FP8
    tl.dot, a further ~1.3-1.4x over FP16. On SM86 (no FP8 hardware) it falls back
    to FP16 so the param never errors on any GPU. See HANDOVER_low_precision_indexer.md.
    """
    value = params.get("minimax_m3_index_score_dtype")
    if value is None or value == "fp32":
        return torch.float32
    if value == "fp16":
        return torch.float16
    if value == "fp8":
        # FP8 tensor-core MMA requires SM89+ (Ada / Blackwell). SM86 (Ampere, e.g.
        # 3090/A6000) has no FP8 hardware, so fall back to FP16 rather than erroring --
        # the param stays meaningful on the whole fleet. The Triton FP8 tl.dot lowers
        # to the native FP8 MMA on SM89/SM120; on SM86 it would silently fall back to
        # FP16 emulation, so we make that explicit here.
        cap = torch.cuda.get_device_capability()
        if cap >= (8, 9):
            return torch.float8_e4m3fn
        return torch.float16
    raise ValueError(
        f"Unsupported minimax_m3_index_score_dtype: {value!r} (expected 'fp32', 'fp16', or 'fp8')"
    )

"""
                   
Flash Attention:
                
    attn_mode: "flash_attn"
    batch_shape: tuple of (bsz, max_seq_len)
    cache: Cache with capacity of at least bsz*max_seq_len tokens
    past_len: int, *OR*
    cache_seqlens: shape (bsz) 
    position: int (overrides past_len for position emb)
    positions: shape (bsz) (overrides cache_seqlens for position emb) *OR*
    position_ids: shape (bsz, seq_len) (overrides cache_seqlens for position emb)
    - max_seq_len must be divisible by 256
    
    attn_mode: "flash_attn"
    block_table: list of page indices, shape (bsz, pages_per_seq)
    cache: Paged cache
    cache_seqlens: shape (bsz)
    positions: shape (bsz) (overrides cache_seqlens for position emb) *OR*
    position_ids: shape (bsz, seq_len) (overrides cache_seqlens for position emb)

    attn_mode: "flash_attn_nc"
    position (optional, default = 0): int *OR*
    positions: shape (bsz) *OR*
    position_ids: shape (bsz, seq_len)    
    - no cache
    - no chunking
    - batch shape is determined by shape of input_ids
"""

def prepare_flash_attn_nc(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    assert "cache" not in params, \
        f"Cache provided for attn_mode: flash_attn_nc"
    return input_ids


def prepare_flash_attn(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    bsz, seq_len = input_ids.shape

    if "batch_shape" in params:
        cache = params["cache"]
        cache_bsz, cache_max_seq_len = params["batch_shape"]
        past_len = params.get("past_len")
        cache_seqlens = params.get("cache_seqlens") if past_len is None else None
        position = params.get("position") if past_len is None else None
        positions = params.get("positions") if past_len is None else None
        position_ids = params.get("position_ids") if past_len is None else None
        assert cache_bsz >= bsz, "batch size too large for cache"
        assert cache_max_seq_len % PAGE_SIZE == 0, f"cache seq len must be a multiple of {PAGE_SIZE}"
        # assert (past_len is not None) ^ (cache_seqlens is not None), "Need either past_len or cache_seqlens"
        assert bsz * cache_max_seq_len <= cache.max_num_tokens, "Cache too small for batch shape"
        cache_bsz = min(bsz, cache_bsz)
        num_pages = cache_bsz * cache_max_seq_len // PAGE_SIZE
        block_table = torch.arange(num_pages, dtype = torch.int32).view(cache_bsz, cache_max_seq_len // PAGE_SIZE)
        if past_len is not None:
            cache_seqlens = torch.tensor([past_len], dtype = torch.int32).repeat(bsz)
            if position is None: position = past_len
        else:
            if positions is None and position_ids is None: positions = cache_seqlens
        if position is None: position = 0
        params["block_table"] = block_table
        params["cache_seqlens"] = cache_seqlens
        params["position"] = position
        params["positions"] = positions
        params["position_ids"] = position_ids

    elif "block_table" in params:
        positions = params.get("positions")
        position_ids = params.get("position_ids")
        cache_seqlens = params.get("cache_seqlens")
        if positions is None and position_ids is None: positions = cache_seqlens
        params["cache_seqlens"] = cache_seqlens
        params["positions"] = positions
        params["position_ids"] = position_ids

    return input_ids


def prepare_for_attn(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Add attn parameters to state
    """
    attn_mode = params.get("attn_mode", "flash_attn_nc")
    match attn_mode:
        case "flash_attn":
            return prepare_flash_attn(input_ids, params)
        case "flash_attn_nc":
            return prepare_flash_attn_nc(input_ids, params)
        case _:
            raise ValueError(f"Unknown attn_mode: {attn_mode}")


class Attention(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        rope_settings: RopeSettings | None,
        sm_scale: float | None = None,
        key_q: str | None = None,
        key_k: str | None = None,
        key_v: str | None = None,
        key_o: str | None = None,
        key_g: str | None = None,
        key_fused_qkv: str | None = None,
        key_sinks: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        sliding_window: int = -1,
        logit_softcapping: float = 0.0,
        q_norm: RMSNorm | LayerNorm | None = None,
        k_norm: RMSNorm | LayerNorm | None = None,
        v_norm: RMSNorm | LayerNorm | None = None,
        q_proj: Linear | Module | None = None,
        k_proj: Linear | Module | None = None,
        v_proj: Linear | Module | None = None,
        kv_proj: Linear | Module | None = None,
        o_proj: Linear | Module | None = None,
        g_proj: Linear | Module | None = None,
        interleaved_gate: bool = False,
        ve_gate: bool = False,
        use_k_as_v: bool = False,
        transpose_qkv: bool = True,
        use_cu_seqlens: bool = False,
        post_rope_norm: bool = False,
        full_gate: bool = False,
        tp_split_norm: bool = True,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
        minimax_m3_sparse_block_size: int = 128,
        minimax_m3_sparse_topk_blocks: int = 16,
        minimax_m3_sparse_init_blocks: int = 0,
        minimax_m3_sparse_local_blocks: int = 1,
    ):
        super().__init__(config, key, None)

        self.q_priority = 2 + select_hq_bits
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.gqa = (num_q_heads != num_kv_heads)
        self.sm_scale = sm_scale or self.head_dim ** (-0.5)
        self.rope_settings = rope_settings
        self.rope = None
        self.out_dtype = out_dtype
        self.sliding_window = sliding_window
        self.logit_softcapping = logit_softcapping
        self.interleaved_gate = interleaved_gate
        self.ve_gate = ve_gate
        self.use_cu_seqlens = use_cu_seqlens
        self.post_rope_norm = post_rope_norm
        self.tp_split_norm = tp_split_norm
        self.use_k_as_v = use_k_as_v
        self.full_gate = full_gate
        self.key_sinks = key_sinks
        self.sinks = None

        self.index_q_proj = None
        self.index_k_proj = None
        self.index_q_norm = None
        self.index_k_norm = None
        self.minimax_m3_sparse_block_size = minimax_m3_sparse_block_size
        self.minimax_m3_sparse_topk_blocks = minimax_m3_sparse_topk_blocks
        self.minimax_m3_sparse_init_blocks = minimax_m3_sparse_init_blocks
        self.minimax_m3_sparse_local_blocks = minimax_m3_sparse_local_blocks
        self.minimax_m3_index_k_caches = {}
        self._mm3_prev_topk_idx = None
        self._mm3_idx_q_raw = None
        self._mm3_idx_k_raw = None
        self._mm3_topk_refresh_counter = 0

        if post_rope_norm:
            assert q_norm is None and k_norm is None, \
                "Post-RoPE norm only supported without weights"

        if self.num_kv_heads == 0:
            return

        # Create q, k, v projections
        if key_fused_qkv:
            assert not interleaved_gate, "Attn: interleaved_gate not implemented for fused QKV tensor"
            fkey = f"{key}.{key_fused_qkv}"
            frange_q = (0, num_q_heads * head_dim)
            frange_k = (frange_q[1], frange_q[1] + num_kv_heads * head_dim)
            frange_v = (frange_k[1], frange_k[1] + num_kv_heads * head_dim)
        else:
            fkey, frange_q, frange_k, frange_v = None, None, None, None

        if key_q or frange_q:
            f = 2 if interleaved_gate else 1
            self.q_proj = Linear(
                config,
                f"{key}.{key_q}" if key_q else f"{key}.q_proj",
                hidden_size,
                num_q_heads * head_dim * f,
                qmap = qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_q,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.register_submodule(self.q_proj)
        else:
            assert q_proj
            self.q_proj = q_proj
            self.register_submodule(self.q_proj)

        if key_k or frange_k:
            assert key_v or frange_v or use_k_as_v
            self.k_proj = Linear(
                config,
                f"{key}.{key_k}" if key_k else f"{key}.k_proj",
                hidden_size,
                num_kv_heads * head_dim,
                qmap =  qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_k,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.v_proj = Linear(
                config,
                f"{key}.{key_v}" if key_v else f"{key}.v_proj",
                hidden_size,
                num_kv_heads * head_dim,
                qmap =  qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_v,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            ) if not use_k_as_v else None
            self.register_submodule(self.k_proj)
            self.register_submodule(self.v_proj)
        else:
            if kv_proj:
                self.kv_proj = kv_proj
                self.register_submodule(self.kv_proj)
            else:
                self.k_proj = k_proj
                self.v_proj = v_proj
                self.register_submodule(self.k_proj)
                if self.v_proj:
                    self.register_submodule(self.v_proj)

        # Create o proj
        if key_o:
            self.o_proj = Linear(
                config,
                f"{key}.{key_o}",
                num_q_heads * head_dim,
                hidden_size,
                qmap =  qmap + ".o" if qmap is not None else None,
                out_dtype = out_dtype,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".o" if qmap is not None else None,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.register_submodule(self.o_proj)
        else:
            assert o_proj
            self.o_proj = o_proj
            self.register_submodule(self.o_proj)

        # Register q/k norms
        if q_norm:
            assert k_norm, "Must have both Q and K norms, or neither"
            self.q_norm = q_norm
            self.k_norm = k_norm
            self.register_submodule(self.q_norm)
            self.register_submodule(self.k_norm)
            if isinstance(q_norm, RMSNorm):
                self.norm_eps = q_norm.rms_norm_eps
                self.norm_constant_bias = q_norm.constant_bias
                assert self.norm_eps == k_norm.rms_norm_eps
            else:
                self.norm_eps = q_norm.layernorm_eps
                self.norm_constant_bias = 0.0
        else:
            self.q_norm = None
            self.k_norm = None
            self.norm_eps = 1e-6
            self.norm_constant_bias = 0.0

        # Register v norm
        if v_norm:
            self.v_norm = v_norm
            self.register_submodule(self.v_norm)
        else:
            self.v_norm = None

        # Register headwise gate
        if key_g:
            assert not interleaved_gate, \
                "Cannot apply both interleaved and headwise gate"
            gate_features = num_q_heads * head_dim if full_gate else num_q_heads
            _qmap = ".input" if full_gate else None
            self.g_proj = Linear(
                config,
                f"{key}.{key_g}",
                hidden_size,
                gate_features,
                qmap = _qmap,
                out_dtype = torch.half,
                pad_to = 1,
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
            )
            self.headwise_gate = not full_gate
            self.register_submodule(self.g_proj)
        else:
            if g_proj:
                self.g_proj = g_proj
                self.headwise_gate = not full_gate
                self.register_submodule(self.g_proj)
            else:
                self.g_proj = None
                self.headwise_gate = False

        self.caps.update({
            "kv_cache": True
        })

        self.cache_layers = []
        self.tp_cache_lookup = {}
        self.multi_kv = None
        self.multi_qg = None
        self.tp_reduce = False

        self.q_norm_tensor = None
        self.k_norm_tensor = None

        self.has_split_cache = False

        # TP-aware span_heads norm support
        self.tp_span_heads_norm = False
        self.q_global_dim = 0
        self.k_global_dim = 0

        self.prealloc_qgh_1 = None
        self.prealloc_qg_1 = None
        self.prealloc_kvh_1 = None
        self.prealloc_kv_1 = None

    @override
    def optimizer_targets(self):
        q = self.q_proj.optimizer_targets()
        k = self.k_proj.optimizer_targets()
        v = self.v_proj.optimizer_targets()
        o = self.o_proj.optimizer_targets()
        return [[q, k + v, o]]


    def load_local(self, device, **kwargs):

        if self.num_kv_heads == 0:
            return

        # Cache
        for cl in self.cache_layers:
            cl.alloc(device)

        if self.rope_settings:
            self.rope = RoPE(
                device,
                self.rope_settings,
            )

        if self.key_sinks:
            self.sinks = self.config.stc.get_tensor(
                f"{self.key}.{self.key_sinks}", device, no_defer = True
            ).float().contiguous()

        # Test if K and V proj can be fused
        if (
            not self.config.infer_params.no_reconstruct and
            not self.use_k_as_v and
            device != torch.device("cpu") and
            self.k_proj.quant_type == "exl3" and
            self.v_proj is not None and
            self.v_proj.quant_type == "exl3" and
            self.k_proj.out_features == self.v_proj.out_features and
            self.k_proj.inner.K == self.v_proj.inner.K and
            self.k_proj.inner.bias is None and
            self.v_proj.inner.bias is None and
            self.k_proj.inner.K >= self.config.infer_params.mgemm_K_threshold
        ):
            self.multi_kv = MultiLinear(self. device, [self.k_proj, self.v_proj])
            # Staging buffers span the padded K, not hidden_size (e.g. NemotronH 3136 -> 3200)
            self.prealloc_kvh_1 = g_tensor_cache.get(device, (2, 1, self.k_proj.in_features), torch.half, "kvh_1")
            self.prealloc_kv_1 = g_tensor_cache.get(device, (2, 1, self.num_kv_heads * self.head_dim), torch.half, "kv_1")

        # Test if Q and G proj can be fused
        if (
            not self.config.infer_params.no_reconstruct and
            self.g_proj is not None and
            device != torch.device("cpu") and
            self.q_proj.quant_type == "exl3" and
            self.g_proj.quant_type == "exl3" and
            self.q_proj.out_features == self.g_proj.out_features and
            self.q_proj.inner.K == self.g_proj.inner.K and
            self.q_proj.inner.bias is None and
            self.g_proj.inner.bias is None and
            self.k_proj.inner.K >= self.config.infer_params.mgemm_K_threshold
        ):
            self.multi_qg = MultiLinear(self. device, [self.q_proj, self.g_proj])
            self.prealloc_qgh_1 = g_tensor_cache.get(device, (2, 1, self.q_proj.in_features), torch.half, "qgh_1")
            self.prealloc_qg_1 = g_tensor_cache.get(device, (2, 1, self.num_q_heads * self.head_dim), torch.half, "qg_1")

        # Head norm
        if self.q_norm and isinstance(self.q_norm, RMSNorm) and not self.q_norm.span_heads:
            self.q_norm_tensor = self.q_norm.weight.data
            self.k_norm_tensor = self.k_norm.weight.data


    @override
    def load(self, device: torch.Device, **kwargs):
        super().load(device, **kwargs)
        self.load_local(device, **kwargs)


    @override
    def get_tensors(self):
        t = {}
        if self.sinks is not None:
            # bf16 -> fp16 is exact at sink-logit magnitudes; stored as loaded
            t[f"{self.key}.{self.key_sinks}"] = self.sinks.half().contiguous()
        return t


    @override
    def unload(self):
        super().unload()

        for cl in self.cache_layers:
            cl.free()

        self.rope = None
        self.sinks = None

        if self.multi_kv is not None:
            self.multi_kv.unload()
            self.multi_kv = None

        if self.multi_qg is not None:
            self.multi_qg.unload()
            self.multi_qg = None

        self.q_norm_tensor = None
        self.k_norm_tensor = None
        self.minimax_m3_index_k_caches = {}
        self._mm3_prev_topk_idx = None
        self._mm3_idx_q_raw = None
        self._mm3_idx_k_raw = None
        self._mm3_topk_refresh_counter = 0

        self.prealloc_qgh_1 = None
        self.prealloc_qg_1 = None
        self.prealloc_kvh_1 = None
        self.prealloc_kv_1 = None


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        if self.num_kv_heads == 0:
            x = torch.zeros_like(x, dtype = self.out_dtype)
            if self.tp_reduce:
                params["backend"].all_reduce(x, False, tag = "attn_zero")
        else:
            bsz, seqlen, _ = x.shape
            attn_mode = params.get("attn_mode", "flash_attn_nc")
            match attn_mode:
                case "flash_attn":
                    x = self.decode_flash_attn(x, bsz, seqlen, params)
                case "flash_attn_nc":
                    x = self.decode_flash_attn_nc(x, bsz, seqlen, params)
                case _:
                    raise ValueError(f"Unknown attn_mode: {attn_mode}")
            if self.tp_reduce:
                params["backend"].all_reduce(x, tag = "attn")

        return to2(x, out_dtype, self.out_dtype)

    def project_qkv(self, x: torch.Tensor, params: dict) -> tuple:
        bsz, q_len, dim = x.shape

        if self.multi_qg is None or bsz * q_len > 32:
            q = self.q_proj.forward(x, params)
            if self.interleaved_gate:
                q, g = torch.chunk(q.view(bsz, q_len, -1, self.head_dim * 2), 2, dim = -1)
                g = g.reshape(bsz, q_len, -1)
            elif self.g_proj:
                g = self.g_proj.forward(x, params)
            else:
                g = None

        else:
            # Unlike Linear.forward, the fused path doesn't zero-extend the input for padded
            # in_features, so do it here (K is the padded width the mgemm kernel reads)
            if x.shape[-1] < self.q_proj.in_features:
                x = torch.nn.functional.pad(x, (0, self.q_proj.in_features - x.shape[-1]))
            x = x.view(1, bsz * q_len, self.q_proj.in_features)
            if bsz * q_len == 1:
                qgh = self.prealloc_qgh_1
                qg = self.prealloc_qg_1
            else:
                qgh = torch.empty((2, bsz * q_len, self.q_proj.in_features), dtype = torch.half, device = x.device)
                qg = torch.empty((2, bsz * q_len, self.num_q_heads * self.head_dim), dtype = torch.half, device = x.device)
            ext.exl3_mgemm(
                x,
                self.multi_qg.ptrs_trellis,
                qg,
                self.multi_qg.ptrs_suh,
                qgh,
                self.multi_qg.ptrs_svh,
                None,
                None,
                self.multi_qg.K,
                -1,
                self.multi_qg.mcg,
                self.multi_qg.mul1,
                -1,
                -1,
                0
            )
            q = qg[0].view(bsz, q_len, self.num_q_heads * self.head_dim)
            g = qg[1].view(bsz, q_len, self.num_q_heads * self.head_dim)

        if self.multi_kv is None or bsz * q_len > 32:
            k = self.k_proj.forward(x, params)
            v = self.v_proj.forward(x, params) if not self.use_k_as_v else k

        else:
            if x.shape[-1] < self.k_proj.in_features:
                x = torch.nn.functional.pad(x, (0, self.k_proj.in_features - x.shape[-1]))
            x = x.view(1, bsz * q_len, self.k_proj.in_features)
            if bsz * q_len == 1:
                kvh = self.prealloc_kvh_1
                kv = self.prealloc_kv_1
            else:
                kvh = torch.empty((2, bsz * q_len, self.k_proj.in_features), dtype = torch.half, device = x.device)
                kv = torch.empty((2, bsz * q_len, self.num_kv_heads * self.head_dim), dtype = torch.half, device = x.device)
            ext.exl3_mgemm(
                x,
                self.multi_kv.ptrs_trellis,
                kv,
                self.multi_kv.ptrs_suh,
                kvh,
                self.multi_kv.ptrs_svh,
                None,
                None,
                self.multi_kv.K,
                -1,
                self.multi_kv.mcg,
                self.multi_kv.mul1,
                -1,
                -1,
                0
            )
            k = kv[0].view(bsz, q_len, self.num_kv_heads * self.head_dim)
            v = kv[1].view(bsz, q_len, self.num_kv_heads * self.head_dim)

        q = q.view(bsz, q_len, self.num_q_heads, self.head_dim)
        k = k.view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim)

        # Proposal 8: fuse raw index Q/K matmuls into project_qkv to save
        # separate matmul launches in project_minimax_m3_index_qk.
        # Only pre-compute when indexer will run (flash_attn mode with cache).
        if self.has_minimax_m3_indexer() and self.should_run_minimax_m3_indexer(params, q_len):
            self._mm3_idx_q_raw = self.index_q_proj.forward(x, params)
            self._mm3_idx_k_raw = self.index_k_proj.forward(x, params)
        else:
            self._mm3_idx_q_raw = None
            self._mm3_idx_k_raw = None

        if self.v_norm is not None:
            v = self.v_norm.forward(v, params, out_dtype = torch.half)

        return q, k, v, g


    def has_minimax_m3_indexer(self) -> bool:
        return (
            self.index_q_proj is not None and
            self.index_k_proj is not None and
            self.index_q_norm is not None and
            self.index_k_norm is not None
        )


    def minimax_m3_sparse_attention_mode(self, params: dict) -> str | None:
        mode = params.get("minimax_m3_sparse_attention")
        if isinstance(mode, str):
            mode = mode.lower()
            if mode in ("dense", "off", "false", "none"):
                return None
            if mode in ("hybrid", "prefill", "prefill_triton", "triton_prefill_dense_decode"):
                return "hybrid"
            if mode in ("hybrid_sparse_decode", "sparse_decode"):
                # hybrid prefill (sparse gather) + per-step-indexer sparse decode
                # (the llama.cpp PR #24908 behaviour). Unlike plain `hybrid`, decode
                # also runs the indexer + sparse gather so decode throughput stays
                # flat as context grows instead of scaling with full context.
                return "hybrid_sparse_decode"
            if mode in ("hybrid_exact", "hybrid_dense_match", "prefill_dense_match"):
                return "hybrid_exact"
            if mode in ("hybrid_kv_outer", "kv_outer", "prefill_kv_outer", "kv_outer_prefill_dense_decode"):
                return "hybrid_kv_outer"
            if mode in ("hybrid_qtile", "qtile", "prefill_qtile", "qtile_prefill_dense_decode"):
                return "hybrid_qtile"
            if mode in ("triton", "auto", "true"):
                return "triton"
            if mode in ("ref", "reference", "torch"):
                return "ref"
            raise ValueError(f"Unknown minimax_m3_sparse_attention mode: {mode}")
        if mode is True:
            return "triton"
        if params.get("minimax_m3_force_triton", False):
            return "triton"
        if params.get("minimax_m3_sparse_attention_triton", False):
            return "triton"
        if params.get("minimax_m3_sparse_attention_ref", False):
            return "ref"
        return None


    def should_run_minimax_m3_indexer(self, params: dict, seqlen: int | None = None) -> bool:
        sparse_mode = self.minimax_m3_sparse_attention_mode(params)
        run_sparse_attention = (
            not params.get("minimax_m3_dense_attn", False) and
            sparse_mode is not None and
            (
                # hybrid_sparse_decode runs the per-step indexer at decode too
                sparse_mode == "hybrid_sparse_decode" or
                not sparse_mode.startswith("hybrid") or
                seqlen is None or
                seqlen > 1
            )
        )
        return self.has_minimax_m3_indexer() and (
            params.get("minimax_m3_run_indexer", False) or
            params.get("minimax_m3_sparse_debug", False) or
            params.get("minimax_m3_validate_topk", False) or
            run_sparse_attention
        )


    def minimax_m3_cross_layer_topk_state(self, params: dict) -> tuple[dict, int]:
        state = params.setdefault("_minimax_m3_cross_layer_topk_state", {})
        last_layer_idx = state.get("last_layer_idx")
        if last_layer_idx is not None and last_layer_idx >= self.layer_idx:
            state.clear()
        ordinal = state.get("next_sparse_ordinal", 0)
        state["next_sparse_ordinal"] = ordinal + 1
        state["last_layer_idx"] = self.layer_idx
        return state, ordinal


    def should_profile_minimax_m3_decode(self, params: dict, seqlen: int) -> bool:
        profile = params.get("minimax_m3_decode_profile", False)
        if seqlen != 1 or not profile:
            return False
        if isinstance(profile, bool):
            return profile
        if isinstance(profile, int):
            return self.layer_idx == profile
        if isinstance(profile, (list, tuple, set)):
            return self.layer_idx in profile
        return False

    def profile_minimax_m3_decode_cuda(self, params: dict, name: str, seqlen: int, fn):
        if not self.should_profile_minimax_m3_decode(params, seqlen):
            return fn()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device):
            start.record()
            result = fn()
            end.record()
            end.synchronize()
        elapsed_ms = start.elapsed_time(end)

        stats = params.setdefault("_minimax_m3_decode_profile_stats", {})
        phase = stats.setdefault(name, {"ms": 0.0, "count": 0, "max_ms": 0.0, "layers": {}})
        phase["ms"] += elapsed_ms
        phase["count"] += 1
        phase["max_ms"] = max(phase["max_ms"], elapsed_ms)
        layer_key = str(self.layer_idx)
        layer = phase["layers"].setdefault(layer_key, {"ms": 0.0, "count": 0, "max_ms": 0.0})
        layer["ms"] += elapsed_ms
        layer["count"] += 1
        layer["max_ms"] = max(layer["max_ms"], elapsed_ms)
        return result

    def should_profile_minimax_m3_indexer(self, params: dict) -> bool:
        profile = params.get("minimax_m3_indexer_profile", False)
        if not profile:
            return False
        if isinstance(profile, bool):
            return profile
        if isinstance(profile, int):
            return self.layer_idx == profile
        if isinstance(profile, (list, tuple, set)):
            return self.layer_idx in profile
        return False

    def profile_minimax_m3_indexer_cuda(self, params: dict, name: str, fn):
        if not self.should_profile_minimax_m3_indexer(params):
            return fn()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
            start.record()
            result = fn()
            end.record()
            end.synchronize()
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        cuda_ms = start.elapsed_time(end)

        stats = params.setdefault("_minimax_m3_indexer_profile_stats", {})
        phase = stats.setdefault(name, {"cuda_ms": 0.0, "wall_ms": 0.0, "count": 0, "max_cuda_ms": 0.0, "max_wall_ms": 0.0, "layers": {}})
        phase["cuda_ms"] += cuda_ms
        phase["wall_ms"] += wall_ms
        phase["count"] += 1
        phase["max_cuda_ms"] = max(phase["max_cuda_ms"], cuda_ms)
        phase["max_wall_ms"] = max(phase["max_wall_ms"], wall_ms)
        layer_key = str(self.layer_idx)
        layer = phase["layers"].setdefault(layer_key, {"cuda_ms": 0.0, "wall_ms": 0.0, "count": 0, "max_cuda_ms": 0.0, "max_wall_ms": 0.0})
        layer["cuda_ms"] += cuda_ms
        layer["wall_ms"] += wall_ms
        layer["count"] += 1
        layer["max_cuda_ms"] = max(layer["max_cuda_ms"], cuda_ms)
        layer["max_wall_ms"] = max(layer["max_wall_ms"], wall_ms)
        return result


    @staticmethod
    def _minimax_m3_debug_indices(value, limit: int, default: list[int]) -> list[int]:
        if value is None:
            return [idx for idx in default if -limit <= idx < limit]
        if isinstance(value, str):
            items = [item.strip() for item in value.split(",") if item.strip()]
            return [int(item) for item in items]
        if isinstance(value, int):
            return [value]
        return [int(item) for item in value]

    def maybe_compare_minimax_m3_sparse_ref(
        self,
        params: dict,
        q: torch.Tensor,
        o: torch.Tensor,
        cache,
        cache_idx: int,
        cache_instance: int | None,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        topk: torch.Tensor,
        sparse_block_size: int,
        sm_scale: float,
    ) -> None:
        compare_layer = params.get("minimax_m3_sparse_ref_compare_layer")
        if compare_layer is None:
            return
        if compare_layer != "all" and int(compare_layer) != self.layer_idx:
            return
        compare_q_len = params.get("minimax_m3_sparse_ref_compare_q_len")
        if compare_q_len is not None and q.shape[1] != int(compare_q_len):
            return

        compare_once_key = f"_minimax_m3_sparse_ref_compared_{self.layer_idx}"
        if params.get("minimax_m3_sparse_ref_compare_once", True) and params.get(compare_once_key):
            return
        params[compare_once_key] = True

        query_indices = self._minimax_m3_debug_indices(
            params.get("minimax_m3_sparse_ref_compare_queries"),
            q.shape[1],
            [0, q.shape[1] - 1] if q.shape[1] > 1 else [0],
        )
        head_indices = self._minimax_m3_debug_indices(
            params.get("minimax_m3_sparse_ref_compare_heads"),
            q.shape[2],
            [0, q.shape[2] // 2, q.shape[2] - 1],
        )
        ref, sample_indices = minimax_m3_sparse_attention_torch_sample(
            q,
            cache,
            cache_idx,
            cache_instance,
            block_table,
            cache_seqlens,
            topk,
            sparse_block_size,
            query_indices,
            head_indices,
            sm_scale,
        )
        if ref.numel() == 0:
            print(
                "MINIMAX_M3_SPARSE_REF_COMPARE "
                f"layer={self.layer_idx} q_len={q.shape[1]} samples=0"
            )
            return
        actual = torch.stack([o[batch_idx, query_idx, q_head] for batch_idx, query_idx, q_head in sample_indices], dim=0)
        diff = (actual.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        print(
            "MINIMAX_M3_SPARSE_REF_COMPARE "
            f"layer={self.layer_idx} q_len={q.shape[1]} "
            f"cache_seqlens={cache_seqlens.detach().cpu().tolist()} "
            f"samples={sample_indices} max_abs={max_abs:.6g} mean_abs={mean_abs:.6g}"
        )
    def project_minimax_m3_index_qk(
        self,
        x: torch.Tensor,
        params: dict,
        position: int,
        positions: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        inv_freq: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, q_len, _ = x.shape
        index_dim = self.index_k_proj.out_features_unpadded
        num_index_heads = self.index_q_proj.out_features_unpadded // index_dim

        if self._mm3_idx_q_raw is not None:
            index_q = self._mm3_idx_q_raw.view(bsz, q_len, num_index_heads, index_dim)
            index_k = self._mm3_idx_k_raw.view(bsz, q_len, index_dim)
            self._mm3_idx_q_raw = None
            self._mm3_idx_k_raw = None
        else:
            index_q = self.index_q_proj.forward(x, params).view(bsz, q_len, num_index_heads, index_dim)
            index_k = self.index_k_proj.forward(x, params).view(bsz, q_len, index_dim)
        index_q = self.index_q_norm.forward(index_q, params, out_dtype = torch.half)
        index_k = self.index_k_norm.forward(index_k, params, out_dtype = torch.half)

        if self.rope:
            index_q, index_k_heads = self.rope.apply(
                index_q,
                index_k.unsqueeze(2),
                position,
                positions,
                position_ids,
                False,
                None,
                None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
                self.post_rope_norm
            )
            index_k = index_k_heads.squeeze(2)

        # Low-precision indexer: the projections output FP16 after the norms/RoPE. By
        # default the index score dtype is FP32, so we upcast here to preserve the
        # historical FP32 behavior exactly (the O(N) score stage was always FP32-
        # accumulated). The opt-in low-precision dtypes keep index_q/index_k in their
        # target dtype so the Triton score kernels' tl.dot lowers to the matching
        # tensor-core MMA (FP32 accumulate), shrinking the memory traffic of the
        # memory-bound score stage:
        #   - "fp16" (Tier 1, all archs): FP16 cache + FP16 tl.dot, ~1.9x faster score
        #     kernel at 32k. Opt-in because FP16 rounding can flip top-k ties at long
        #     context (full 3.0bpw 32k greedy diverges from FP32 at decode step 9; see
        #     experiment_result.md 2026-07-02 Tier 1 entry).
        #   - "fp8"  (Tier 2b, SM89+ only): FP8 E4M3 cache + FP8 tl.dot, a further
        #     ~1.3-1.4x over FP16 (~2.5-2.7x over FP32). Resolved to FP16 on SM86.
        #     Higher quantization noise than FP16, so top-k flips are more likely; this
        #     is the experimental path being validated. See HANDOVER_low_precision_indexer.md.
        score_dtype = minimax_m3_index_score_dtype(params)
        if score_dtype == torch.float32:
            return index_q.float(), index_k.float()
        if score_dtype == torch.float8_e4m3fn:
            # torch .to() for fp8_e4m3fn does a saturating cast (clamps to [-448, 448]).
            # Post-RMSNorm index q/k are unit-RMS (max abs ~4-5), so no values saturate.
            return index_q.to(torch.float8_e4m3fn), index_k.to(torch.float8_e4m3fn)
        # FP16
        return index_q, index_k



    def get_minimax_m3_index_k_cache(
        self,
        cache,
        index_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cache_key = (id(cache), dtype)
        index_cache = self.minimax_m3_index_k_caches.get(cache_key)
        if index_cache is None:
            max_num_tokens = cache.max_num_tokens
            # The index-K side cache is only read by the block-score stage (tl.dot / torch
            # einsum), never by the main attention path. dtype is chosen by
            # minimax_m3_index_score_dtype (FP32 by default = historical behavior; FP16/FP8
            # for the opt-in low-precision paths). See HANDOVER_low_precision_indexer.md.
            index_cache = torch.zeros(
                (max_num_tokens // PAGE_SIZE, PAGE_SIZE, index_dim),
                dtype = dtype,
                device = self.device,
            )
            self.minimax_m3_index_k_caches[cache_key] = index_cache
        return index_cache


    def run_minimax_m3_indexer(
        self,
        x: torch.Tensor,
        params: dict,
        cache,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        position: int,
        positions: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        inv_freq: torch.Tensor | None,
    ) -> torch.Tensor:
        def maybe_force_last_block(topk_: torch.Tensor) -> torch.Tensor:
            if not params.get("minimax_m3_force_last_block", False):
                return topk_
            return self.force_minimax_m3_topk_last_block(topk_, cache_seqlens, q_len)

        bsz, q_len, _ = x.shape
        index_q, index_k = self.profile_minimax_m3_indexer_cuda(
            params,
            "project_index_qk",
            lambda: self.project_minimax_m3_index_qk(
                x,
                params,
                position,
                positions,
                position_ids,
                inv_freq,
            ),
        )
        index_k_cache = self.get_minimax_m3_index_k_cache(cache, index_k.shape[-1], index_k.dtype)
        self.profile_minimax_m3_indexer_cuda(params, "update_index_k_cache", lambda: minimax_m3_update_index_k_cache_torch(index_k_cache, index_k, block_table, cache_seqlens))

        flat_index_q = index_q.reshape(bsz * q_len, index_q.shape[2], index_q.shape[3])
        seq_lens = cache_seqlens + q_len
        max_seq_len = block_table.shape[1] * PAGE_SIZE
        refresh_interval = params.get("minimax_m3_sparse_topk_refresh_interval", 1)
        if q_len == 1:
            if refresh_interval > 1:
                self._mm3_topk_refresh_counter += 1
                if self._mm3_topk_refresh_counter > 1 and self._mm3_topk_refresh_counter % refresh_interval != 0:
                    # Reuse previous topk — indexer is skipped entirely
                    topk = maybe_force_last_block(self._mm3_prev_topk_idx)
                    params.setdefault("minimax_m3_topk", {})[self.layer_idx] = topk
                    return topk
            cross_layer_freq = int(params.get("minimax_m3_sparse_cross_layer_freq", 1) or 1)
            cross_layer_state = None
            if cross_layer_freq > 1:
                cross_layer_state, sparse_ordinal = self.minimax_m3_cross_layer_topk_state(params)
                if sparse_ordinal % cross_layer_freq != 0:
                    prev_topk = cross_layer_state.get("topk")
                    if prev_topk is not None:
                        topk = maybe_force_last_block(prev_topk)
                        params.setdefault("minimax_m3_topk", {})[self.layer_idx] = topk
                        if refresh_interval > 1:
                            self._mm3_prev_topk_idx = topk
                        return topk
            # Fall through: run indexer normally on first step or refresh step
            decode_indexer_backend = params.get("minimax_m3_decode_indexer_backend")
            if decode_indexer_backend is None:
                # Default to the unfused two-kernel Triton indexer for hybrid_sparse_decode.
                # The unfused parallel_blocks score kernel spreads the per-block scan across
                # ~max_sparse_blocks CTAs (256 at 32k) instead of the fused kernel's
                # batch*num_index_heads (=4 at bsz1) CTAs, so it is ~2.7x faster at 32k
                # (33.3 vs 12.4 tok/s) and ~13.8x faster per score+topk layer, with
                # byte-identical output. The fp32-index-cache shared-memory pressure that
                # originally forced the triton-fused default was fixed by the num_warps=8,
                # num_stages=1 pinning (commit 00ae0c7); triton-fused is retained as opt-in.
                sparse_mode = self.minimax_m3_sparse_attention_mode(params)
                decode_indexer_backend = "triton" if sparse_mode == "hybrid_sparse_decode" else "torch"
            if decode_indexer_backend == "triton":
                score_backend = params.get("minimax_m3_index_score_backend", "parallel_blocks")
                with torch.cuda.device(flat_index_q.device):
                    topk = self.profile_minimax_m3_indexer_cuda(
                        params,
                        "decode_indexer_triton",
                        lambda: minimax_m3_index_decode_triton(
                            flat_index_q,
                            index_k_cache,
                            block_table,
                            seq_lens,
                            max_seq_len,
                            topk = self.minimax_m3_sparse_topk_blocks,
                            init_blocks = self.minimax_m3_sparse_init_blocks,
                            local_blocks = self.minimax_m3_sparse_local_blocks,
                            sparse_block_size = self.minimax_m3_sparse_block_size,
                            score_backend = score_backend,
                        ),
                    )
            elif decode_indexer_backend == "triton-fused":
                with torch.cuda.device(flat_index_q.device):
                    topk = self.profile_minimax_m3_indexer_cuda(
                        params,
                        "decode_indexer_fused",
                        lambda: minimax_m3_index_decode_fused_triton(
                            flat_index_q,
                            index_k_cache,
                            block_table,
                            seq_lens,
                            max_seq_len,
                            topk = self.minimax_m3_sparse_topk_blocks,
                            init_blocks = self.minimax_m3_sparse_init_blocks,
                            local_blocks = self.minimax_m3_sparse_local_blocks,
                            sparse_block_size = self.minimax_m3_sparse_block_size,
                        ),
                    )
            elif decode_indexer_backend == "torch":
                topk = self.profile_minimax_m3_indexer_cuda(
                    params,
                    "decode_indexer_torch",
                    lambda: minimax_m3_index_decode_torch(
                        flat_index_q,
                        index_k_cache,
                        block_table,
                        seq_lens,
                        max_seq_len,
                        topk = self.minimax_m3_sparse_topk_blocks,
                        init_blocks = self.minimax_m3_sparse_init_blocks,
                        local_blocks = self.minimax_m3_sparse_local_blocks,
                        sparse_block_size = self.minimax_m3_sparse_block_size,
                    ),
                )
            else:
                raise ValueError(f"Unsupported MiniMax-M3 decode indexer backend: {decode_indexer_backend}")
        else:
            # Reset topk reuse state on new prefill
            self._mm3_topk_refresh_counter = 0
            self._mm3_prev_topk_idx = None
            params.pop("_minimax_m3_cross_layer_topk_state", None)
            metadata_cache = params.setdefault("_minimax_m3_indexer_metadata", {})
            cu_device_key = (x.device.type, x.device.index, bsz, q_len)
            cu_seqlens_q = metadata_cache.get(("cu_seqlens_q", cu_device_key))
            if cu_seqlens_q is None:
                cu_seqlens_q = torch.arange(
                    0,
                    (bsz + 1) * q_len,
                    q_len,
                    dtype = torch.int32,
                    device = x.device,
                )
                metadata_cache[("cu_seqlens_q", cu_device_key)] = cu_seqlens_q
            indexer_backend = params.get("minimax_m3_indexer_backend")
            if indexer_backend is None:
                # The unfused score+topk Triton path (parallel_blocks) is ~16-19x faster
                # than triton-fused-prefill at typical MiniMax-M3 shapes, and the score
                # kernels now pin num_warps/num_stages so they fit Blackwell shared memory.
                # triton-fused-prefill is retained as an explicit opt-in.
                indexer_backend = "triton" if has_minimax_m3_indexer_triton else "torch"
            if indexer_backend == "triton":
                triton_device = flat_index_q.device
                triton_device_key = (triton_device.type, triton_device.index)
                triton_metadata = metadata_cache.setdefault(("triton", triton_device_key), {})
                triton_block_table = triton_metadata.get("block_table")
                if triton_block_table is None:
                    triton_block_table = block_table.to(triton_device, non_blocking=True)
                    triton_metadata["block_table"] = triton_block_table
                triton_seq_lens = triton_metadata.get("seq_lens")
                if triton_seq_lens is None:
                    triton_seq_lens = seq_lens.to(triton_device, non_blocking=True)
                    triton_metadata["seq_lens"] = triton_seq_lens
                triton_cache_seqlens = triton_metadata.get("cache_seqlens")
                if triton_cache_seqlens is None:
                    triton_cache_seqlens = cache_seqlens.to(triton_device, non_blocking=True)
                    triton_metadata["cache_seqlens"] = triton_cache_seqlens
                with torch.cuda.device(triton_device):
                    if self.should_profile_minimax_m3_indexer(params):
                        score_fn = minimax_m3_index_score_triton
                        score_backend = params.get("minimax_m3_index_score_backend", "parallel_blocks")
                        if score_backend == "parallel_blocks":
                            score_fn = minimax_m3_index_score_triton_parallel_blocks
                        elif score_backend != "serial":
                            raise ValueError(f"Unsupported MiniMax-M3 index score backend: {score_backend}")
                        score_profile_name = "score_blocks_triton"
                        if score_backend != "serial":
                            score_profile_name = f"score_blocks_triton_{score_backend}"
                        score = self.profile_minimax_m3_indexer_cuda(
                            params,
                            score_profile_name,
                            lambda: score_fn(
                                flat_index_q,
                                index_k_cache,
                                triton_block_table,
                                cu_seqlens_q,
                                triton_seq_lens,
                                triton_cache_seqlens,
                                q_len,
                                max_seq_len,
                                self.minimax_m3_sparse_block_size,
                            ),
                        )
                        topk = self.profile_minimax_m3_indexer_cuda(
                            params,
                            "topk_select_triton",
                            lambda: minimax_m3_index_topk_triton(
                                score,
                                cu_seqlens_q,
                                triton_cache_seqlens,
                                q_len,
                                self.minimax_m3_sparse_topk_blocks,
                                self.minimax_m3_sparse_init_blocks,
                                self.minimax_m3_sparse_local_blocks,
                                self.minimax_m3_sparse_block_size,
                            ),
                        )
                    else:
                        topk = minimax_m3_index_prefill_triton(
                            flat_index_q,
                            index_k_cache,
                            triton_block_table,
                            cu_seqlens_q,
                            triton_seq_lens,
                            triton_cache_seqlens,
                            q_len,
                            max_seq_len,
                            topk = self.minimax_m3_sparse_topk_blocks,
                            init_blocks = self.minimax_m3_sparse_init_blocks,
                            local_blocks = self.minimax_m3_sparse_local_blocks,
                            sparse_block_size = self.minimax_m3_sparse_block_size,
                            score_backend = params.get("minimax_m3_index_score_backend", "parallel_blocks"),
                        )
            elif indexer_backend == "triton-fused-prefill":
                triton_device = flat_index_q.device
                triton_device_key = (triton_device.type, triton_device.index)
                triton_metadata = metadata_cache.setdefault(("triton", triton_device_key), {})
                triton_block_table = triton_metadata.get("block_table")
                if triton_block_table is None:
                    triton_block_table = block_table.to(triton_device, non_blocking=True)
                    triton_metadata["block_table"] = triton_block_table
                triton_seq_lens = triton_metadata.get("seq_lens")
                if triton_seq_lens is None:
                    triton_seq_lens = seq_lens.to(triton_device, non_blocking=True)
                    triton_metadata["seq_lens"] = triton_seq_lens
                triton_cache_seqlens = triton_metadata.get("cache_seqlens")
                if triton_cache_seqlens is None:
                    triton_cache_seqlens = cache_seqlens.to(triton_device, non_blocking=True)
                    triton_metadata["cache_seqlens"] = triton_cache_seqlens
                with torch.cuda.device(triton_device):
                    topk = minimax_m3_index_prefill_fused_triton(
                        flat_index_q,
                        index_k_cache,
                        triton_block_table,
                        cu_seqlens_q,
                        triton_seq_lens,
                        triton_cache_seqlens,
                        q_len,
                        max_seq_len,
                        topk = self.minimax_m3_sparse_topk_blocks,
                        init_blocks = self.minimax_m3_sparse_init_blocks,
                        local_blocks = self.minimax_m3_sparse_local_blocks,
                        sparse_block_size = self.minimax_m3_sparse_block_size,
                    )
            elif indexer_backend == "torch":
                topk = minimax_m3_index_prefill_torch(
                    flat_index_q,
                    index_k_cache,
                    block_table,
                    cu_seqlens_q,
                    seq_lens,
                    cache_seqlens,
                    q_len,
                    max_seq_len,
                    topk = self.minimax_m3_sparse_topk_blocks,
                    init_blocks = self.minimax_m3_sparse_init_blocks,
                    local_blocks = self.minimax_m3_sparse_local_blocks,
                    sparse_block_size = self.minimax_m3_sparse_block_size,
                )
            else:
                raise ValueError(f"Unsupported MiniMax-M3 indexer backend: {indexer_backend}")

        topk = maybe_force_last_block(topk)
        params.setdefault("minimax_m3_topk", {})[self.layer_idx] = topk
        if q_len == 1 and params.get("minimax_m3_sparse_cross_layer_freq", 1) > 1:
            if cross_layer_state is None:
                cross_layer_state, _ = self.minimax_m3_cross_layer_topk_state(params)
            cross_layer_state["topk"] = topk
        # Store topk for potential reuse on next decode steps
        if refresh_interval > 1:
            self._mm3_prev_topk_idx = topk
        return topk


    def force_minimax_m3_topk_last_block(
        self,
        topk: torch.Tensor,
        cache_seqlens: torch.Tensor,
        q_len: int,
    ) -> torch.Tensor:
        """Reserve the final top-k slot for the causal local sparse block.

        This diagnostic mode lets long-context runs test whether looping is
        caused by a missing current/local block. Earlier slots become the
        non-local budget; duplicate local-block entries there are nulled so the
        sparse attention kernel does not attend to the same block twice.
        """
        if topk.shape[-1] == 0:
            return topk

        batch = cache_seqlens.shape[0]
        total_q = batch * q_len
        if topk.shape[1] != total_q:
            raise ValueError(
                "MiniMax-M3 force-last-block expected topk total_q "
                f"{total_q}, got {topk.shape[1]}"
            )

        device = topk.device
        offsets = torch.arange(q_len, dtype=torch.long, device=device)
        prefix = cache_seqlens.to(device=device, dtype=torch.long)[:, None]
        local_blocks = ((prefix + offsets[None, :]) // self.minimax_m3_sparse_block_size).reshape(total_q)
        local_blocks_i32 = local_blocks.to(dtype=torch.int32)

        forced = topk.clone()
        if forced.shape[-1] > 1:
            local_view = local_blocks_i32.view(1, total_q, 1)
            forced[:, :, :-1] = forced[:, :, :-1].masked_fill(forced[:, :, :-1] == local_view, -1)
        forced[:, :, -1] = local_blocks_i32.view(1, total_q)
        return forced.contiguous()


    def should_run_minimax_m3_sparse_attention_ref(self, params: dict) -> bool:
        return (
            self.has_minimax_m3_indexer() and
            not params.get("minimax_m3_dense_attn", False) and
            self.minimax_m3_sparse_attention_mode(params) == "ref"
        )


    def should_run_minimax_m3_hybrid_exact_sparse_prefill(
        self,
        seqlen: int | None,
        cache_seqlens: torch.Tensor | None,
    ) -> bool:
        if seqlen is None or seqlen <= 1 or cache_seqlens is None:
            return False
        max_visible_len = int(cache_seqlens.max().item()) + seqlen
        visible_blocks = (max_visible_len + self.minimax_m3_sparse_block_size - 1) // self.minimax_m3_sparse_block_size
        return visible_blocks <= self.minimax_m3_sparse_topk_blocks
    def should_run_minimax_m3_sparse_attention_triton(
        self,
        params: dict,
        seqlen: int | None = None,
        cache_seqlens: torch.Tensor | None = None,
    ) -> bool:
        sparse_mode = self.minimax_m3_sparse_attention_mode(params)
        if not (
            self.has_minimax_m3_indexer() and
            not params.get("minimax_m3_dense_attn", False) and
            sparse_mode is not None
        ):
            return False
        if sparse_mode == "triton":
            return True
        if sparse_mode == "hybrid_sparse_decode":
            # sparse at both prefill (gather) and decode (per-step indexer)
            return True
        if sparse_mode == "hybrid_exact":
            return self.should_run_minimax_m3_hybrid_exact_sparse_prefill(seqlen, cache_seqlens)
        return sparse_mode.startswith("hybrid") and (seqlen is None or seqlen > 1)


    def project_o(self, o: torch.Tensor, bsz: int, seqlen: int, params: dict) -> torch.Tensor:
        # o = o.reshape(bsz, seqlen, self.num_q_heads * self.head_dim)
        x = self.o_proj.forward(o, params)
        return x


    def apply_qk_norms_tp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        params: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply Q/K RMSNorm with TP-aware variance reduction.
        Used when span_heads=True and tp_reduce=True.

        The variance is computed locally, then all-reduced across TP ranks
        to get the true global variance.
        """
        backend = params["backend"]
        orig_q_shape = q.shape
        orig_k_shape = k.shape
        bsz, seq_len = q.shape[0], q.shape[1]

        # Flatten head dimension for norm computation: (bsz, seq, num_heads*head_dim)
        q_flat = q.view(bsz, seq_len, -1).float()
        k_flat = k.view(bsz, seq_len, -1).float()

        # Compute local sum of squares
        q_sq_sum = q_flat.pow(2).sum(dim=-1, keepdim=True)
        k_sq_sum = k_flat.pow(2).sum(dim=-1, keepdim=True)

        # Native TP backend requires data_size (numel * 2 bytes) to be multiple of 16.
        # So numel must be multiple of 8. We have 2 values (q, k) per position.
        # Flatten to 1D and pad to multiple of 8 elements.
        qk_sq_sum = torch.cat([q_sq_sum.view(-1), k_sq_sum.view(-1)])  # (bsz*seq_len*2,)
        numel = qk_sq_sum.numel()
        pad_to = (numel + 7) // 8 * 8
        if pad_to > numel:
            qk_sq_sum = torch.nn.functional.pad(qk_sq_sum, (0, pad_to - numel))
        backend.all_reduce(qk_sq_sum, tag = "attn_span_heads_norm")
        # Extract back (first half is q, second half is k)
        half = bsz * seq_len
        q_sq_sum = qk_sq_sum[:half].view(bsz, seq_len, 1)
        k_sq_sum = qk_sq_sum[half:half*2].view(bsz, seq_len, 1)

        # Compute global variance (sum / global_dim)
        q_var = q_sq_sum / self.q_global_dim
        k_var = k_sq_sum / self.k_global_dim

        # Compute normalization factors
        q_rmf = torch.rsqrt(q_var + self.norm_eps)
        k_rmf = torch.rsqrt(k_var + self.norm_eps)

        # Get weights (handle constant_bias if needed)
        q_w = self.q_norm.weight
        k_w = self.k_norm.weight
        if self.norm_constant_bias != 0.0:
            q_w = q_w + self.norm_constant_bias
            k_w = k_w + self.norm_constant_bias

        # Apply normalization and reshape back
        q = (q_flat * q_rmf * q_w).half().view(orig_q_shape)
        k = (k_flat * k_rmf * k_w).half().view(orig_k_shape)

        return q, k


    def decode_flash_attn_nc(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        causal = params.get("causal", True)
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        cu_seqlens = get_for_device(params, "cu_seqlens", self.device, None) if self.use_cu_seqlens else None
        max_seqlen = params["max_seqlen"] if cu_seqlens is not None else None

        q, k, v, g = self.project_qkv(x, params)

        # Optional addend to V tensor (e.g. value embeddings)
        if self.ve_gate:
            v_addend = params.pop(f"_nc_ve.{self.layer_idx}")
            v.add_(v_addend)

        if self.q_norm:
            if self.tp_span_heads_norm:
                # TP-aware path for span_heads=True
                q, k = self.apply_qk_norms_tp(q, k, params)
            elif not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor if not self.tp_span_heads_norm else None,
                self.k_norm_tensor if not self.tp_span_heads_norm else None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
                self.post_rope_norm
            )

        o = attn_dispatch(
            q = q,
            k = k,
            v = v,
            cu_seqlens = cu_seqlens,
            max_seqlen = max_seqlen,
            causal = causal,
            sm_scale = self.sm_scale,
            window_size = self.sliding_window,
            softcap = self.logit_softcapping,
            sinks = self.sinks,
        )

        if self.headwise_gate: ext.mul_sigmoid_broadcast_(o, g)
        o = o.reshape((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate or self.interleaved_gate: ext.mul_sigmoid_(o, g)

        o = self.project_o(o, bsz, seqlen, params)
        return o


    def decode_flash_attn(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        cache = params.get("cache")
        # In TP child processes the cache param arrives as an opaque id; resolve it to the local split
        # CacheLayer before anything (like the BC-attn graph path) inspects it
        if self.has_split_cache:
            cache = self.tp_cache_lookup[cache]
        block_table = get_for_device(params, "block_table", self.device)
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        causal = params.get("causal", True)
        non_causal_spans = params.get("non_causal_spans")

        # === FUSED DECODE PATH: combine QKV projection + attention for single-token hybrid decode ===
        # Only active when seqlen==1, no sparse/indexer path is taken (standard hybrid decode),
        # and profiling is disabled (to keep comparison meaningful).
        if (seqlen == 1 and
            not self.should_run_minimax_m3_indexer(params, seqlen) and
            not self.should_run_minimax_m3_sparse_attention_triton(params, seqlen, cache_seqlens) and
            not self.should_run_minimax_m3_sparse_attention_ref(params) and
            not self.should_profile_minimax_m3_decode(params, seqlen)):
            return self.fused_qkv_decode_flash_attn(x, bsz, seqlen, params)

        profile_decode = self.should_profile_minimax_m3_decode(params, seqlen)
        if profile_decode:
            q, k, v, g = self.profile_minimax_m3_decode_cuda(params, "project_qkv", seqlen, lambda: self.project_qkv(x, params))
        else:
            q, k, v, g = self.project_qkv(x, params)

        # Optional addend to V tensor (e.g. value embeddings)
        if self.ve_gate:
            v_addend = params.pop(f"_nc_ve.{self.layer_idx}")
            v.add_(v_addend)

        if self.q_norm:
            if self.tp_span_heads_norm:
                # TP-aware path for span_heads=True
                q, k = self.apply_qk_norms_tp(q, k, params)
            elif not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor if not self.tp_span_heads_norm else None,
                self.k_norm_tensor if not self.tp_span_heads_norm else None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
                self.post_rope_norm
            )

        if self.should_run_minimax_m3_indexer(params, seqlen):
            if profile_decode:
                self.profile_minimax_m3_decode_cuda(
                    params,
                    "indexer",
                    seqlen,
                    lambda: self.run_minimax_m3_indexer(
                        x,
                        params,
                        cache,
                        block_table,
                        cache_seqlens,
                        position,
                        positions,
                        position_ids,
                        inv_freq,
                    ),
                )
            else:
                self.run_minimax_m3_indexer(
                    x,
                    params,
                    cache,
                    block_table,
                    cache_seqlens,
                    position,
                    positions,
                    position_ids,
                    inv_freq,
                )

        if self.should_run_minimax_m3_sparse_attention_triton(params, seqlen, cache_seqlens):
            topk = params["minimax_m3_topk"][self.layer_idx]
            if seqlen > 1:
                sparse_mode = self.minimax_m3_sparse_attention_mode(params)
                if sparse_mode == "hybrid_kv_outer" and seqlen % self.minimax_m3_sparse_block_size == 0:
                    kv_outer_profile = params.get("minimax_m3_sparse_kv_outer_profile", False)
                    if isinstance(kv_outer_profile, int) and not isinstance(kv_outer_profile, bool):
                        kv_outer_profile = self.layer_idx == kv_outer_profile
                    elif isinstance(kv_outer_profile, (list, tuple, set)):
                        kv_outer_profile = self.layer_idx in kv_outer_profile
                    kv_outer_func = minimax_m3_sparse_attention_prefill_kv_outer_triton
                    kv_outer_kwargs = {
                        "block_q": params.get("minimax_m3_sparse_kv_outer_block_q", 4),
                        "block_d": params.get("minimax_m3_sparse_kv_outer_block_d"),
                        "deduplicate_blocks": params.get("minimax_m3_sparse_kv_outer_deduplicate", False),
                    }
                    if params.get("minimax_m3_sparse_kv_outer_fused_state", False):
                        kv_outer_func = minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton
                        kv_outer_kwargs = {
                            "block_q": params.get("minimax_m3_sparse_kv_outer_block_q", 4),
                            "block_d": params.get("minimax_m3_sparse_kv_outer_block_d"),
                        }
                    elif params.get("minimax_m3_sparse_kv_outer_fused", False):
                        kv_outer_func = minimax_m3_sparse_attention_prefill_kv_outer_fused_triton
                        kv_outer_kwargs = {
                            "block_q": params.get("minimax_m3_sparse_kv_outer_block_q", 1),
                            "block_d": params.get("minimax_m3_sparse_kv_outer_block_d"),
                        }
                    o = kv_outer_func(
                        q = q,
                        k = k,
                        v = v,
                        cache = cache,
                        cache_idx = self.layer_idx,
                        cache_instance = params.get("layer_instance"),
                        block_table = block_table,
                        cache_seqlens = cache_seqlens,
                        topk = topk,
                        sparse_block_size = self.minimax_m3_sparse_block_size,
                        causal = causal,
                        sm_scale = self.sm_scale,
                        profile = kv_outer_profile,
                        **kv_outer_kwargs,
                    )
                elif sparse_mode == "hybrid_qtile":
                    qtile_block_q = params.get("minimax_m3_sparse_qtile_block_q", 4)
                    qtile_profile = params.get("minimax_m3_sparse_kv_outer_profile", False)  # reuse same param for Q-tile profiling
                    if isinstance(qtile_profile, int) and not isinstance(qtile_profile, bool):
                        qtile_profile = self.layer_idx == qtile_profile
                    elif isinstance(qtile_profile, (list, tuple, set)):
                        qtile_profile = self.layer_idx in qtile_profile
                    o = minimax_m3_sparse_attention_prefill_qtile_triton(
                        q = q,
                        k = k,
                        v = v,
                        cache = cache,
                        cache_idx = self.layer_idx,
                        cache_instance = params.get("layer_instance"),
                        block_table = block_table,
                        cache_seqlens = cache_seqlens,
                        topk = topk,
                        sparse_block_size = self.minimax_m3_sparse_block_size,
                        causal = causal,
                        sm_scale = self.sm_scale,
                        block_q = qtile_block_q,
                        profile = qtile_profile,
                    )
                else:
                    q_outer_profile = params.get("minimax_m3_sparse_kv_outer_profile", False)  # reuse same param for Q-outer profiling
                    if isinstance(q_outer_profile, int) and not isinstance(q_outer_profile, bool):
                        q_outer_profile = self.layer_idx == q_outer_profile
                    elif isinstance(q_outer_profile, (list, tuple, set)):
                        q_outer_profile = self.layer_idx in q_outer_profile
                    o = minimax_m3_sparse_attention_prefill_triton(
                        q = q,
                        k = k,
                        v = v,
                        cache = cache,
                        cache_idx = self.layer_idx,
                        cache_instance = params.get("layer_instance"),
                        block_table = block_table,
                        cache_seqlens = cache_seqlens,
                        topk = topk,
                        sparse_block_size = self.minimax_m3_sparse_block_size,
                        causal = causal,
                        sm_scale = self.sm_scale,
                        block_n = params.get("minimax_m3_sparse_prefill_block_n"),
                        block_dv = params.get("minimax_m3_sparse_prefill_block_dv"),
                        profile = q_outer_profile,
                    )
            else:
                if profile_decode:
                    o = self.profile_minimax_m3_decode_cuda(
                        params,
                        "sparse_decode_attn",
                        seqlen,
                        lambda: minimax_m3_sparse_attention_decode_triton(
                            q = q,
                            k = k,
                            v = v,
                            cache = cache,
                            cache_idx = self.layer_idx,
                            cache_instance = params.get("layer_instance"),
                            block_table = block_table,
                            cache_seqlens = cache_seqlens,
                            topk = topk,
                            sparse_block_size = self.minimax_m3_sparse_block_size,
                            causal = causal,
                            sm_scale = self.sm_scale,
                            block_n = params.get("minimax_m3_sparse_decode_block_n"),
                            block_dv = params.get("minimax_m3_sparse_decode_block_dv"),
                            num_topk_chunks = params.get("minimax_m3_sparse_decode_topk_chunks"),
                        ),
                    )
                else:
                    o = minimax_m3_sparse_attention_decode_triton(
                        q = q,
                        k = k,
                        v = v,
                        cache = cache,
                        cache_idx = self.layer_idx,
                        cache_instance = params.get("layer_instance"),
                        block_table = block_table,
                        cache_seqlens = cache_seqlens,
                        topk = topk,
                        sparse_block_size = self.minimax_m3_sparse_block_size,
                        causal = causal,
                        sm_scale = self.sm_scale,
                        block_n = params.get("minimax_m3_sparse_decode_block_n"),
                        block_dv = params.get("minimax_m3_sparse_decode_block_dv"),
                        num_topk_chunks = params.get("minimax_m3_sparse_decode_topk_chunks"),
                    )

            self.maybe_compare_minimax_m3_sparse_ref(
                params,
                q,
                o,
                cache,
                self.layer_idx,
                params.get("layer_instance"),
                block_table,
                cache_seqlens,
                topk,
                self.minimax_m3_sparse_block_size,
                self.sm_scale,
            )
        elif self.should_run_minimax_m3_sparse_attention_ref(params):
            topk = params["minimax_m3_topk"][self.layer_idx]
            o = minimax_m3_sparse_attention_torch(
                q = q,
                k = k,
                v = v,
                cache = cache,
                cache_idx = self.layer_idx,
                cache_instance = params.get("layer_instance"),
                block_table = block_table,
                cache_seqlens = cache_seqlens,
                topk = topk,
                sparse_block_size = self.minimax_m3_sparse_block_size,
                causal = causal,
                sm_scale = self.sm_scale,
            )
        else:
            if profile_decode:
                o = self.profile_minimax_m3_decode_cuda(
                    params,
                    "dense_decode_attn",
                    seqlen,
                    lambda: attn_dispatch(
                        q = q,
                        k = k,
                        v = v,
                        cache = cache,
                        cache_idx = self.layer_idx,
                        cache_instance = params.get("layer_instance"),
                        block_table = block_table,
                        cache_seqlens = cache_seqlens,
                        causal = causal,
                        sm_scale = self.sm_scale,
                        window_size = self.sliding_window,
                        softcap = self.logit_softcapping,
                        non_causal_spans = non_causal_spans,
                    ),
                )
            else:
                o = attn_dispatch(
                    q = q,
                    k = k,
                    v = v,
                    cache = cache,
                    cache_idx = self.layer_idx,
                    cache_instance = params.get("layer_instance"),
                    block_table = block_table,
                    cache_seqlens = cache_seqlens,
                    causal = causal,
                    sm_scale = self.sm_scale,
                    window_size = self.sliding_window,
                    softcap = self.logit_softcapping,
                    non_causal_spans = non_causal_spans,
                )

        if self.headwise_gate: ext.mul_sigmoid_broadcast_(o, g)
        o = o.view((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate or self.interleaved_gate: ext.mul_sigmoid_(o, g)

        if profile_decode:
            o = self.profile_minimax_m3_decode_cuda(params, "project_o", seqlen, lambda: self.project_o(o, bsz, seqlen, params))
        else:
            o = self.project_o(o, bsz, seqlen, params)
        return o


    def fused_qkv_decode_flash_attn(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ) -> torch.Tensor:
        """
        Fused QKV projection + flash attention for single-token decode.

        Inlines project_qkv for seqlen==1 and immediately dispatches to attn_dispatch,
        keeping the Q tensor on the same code path from projection to attention.
        This eliminates the separate project_qkv call boundary and sets up the
        structure for a future single-CUDA-kernel fusion (Option C).
        """
        # --- QKV projection (inline from project_qkv, seqlen==1 path) ---
        if self.multi_qg is None or bsz * seqlen > 32:
            q = self.q_proj.forward(x, params)
            if self.interleaved_gate:
                q, g = torch.chunk(q.view(bsz, seqlen, -1, self.head_dim * 2), 2, dim = -1)
                g = g.reshape(bsz, seqlen, -1)
            elif self.g_proj:
                g = self.g_proj.forward(x, params)
            else:
                g = None
        else:
            x_flat = x.view(1, bsz * seqlen, self.hidden_size)
            qgh = self.prealloc_qgh_1
            qg = self.prealloc_qg_1
            ext.exl3_mgemm(
                x_flat,
                self.multi_qg.ptrs_trellis, qg,
                self.multi_qg.ptrs_suh, qgh,
                self.multi_qg.ptrs_svh, None, None,
                self.multi_qg.K, -1, self.multi_qg.mcg, self.multi_qg.mul1,
                -1, -1, 0
            )
            q = qg[0].view(bsz, seqlen, self.num_q_heads * self.head_dim)
            g = qg[1].view(bsz, seqlen, self.num_q_heads * self.head_dim)

        if self.multi_kv is None or bsz * seqlen > 32:
            k = self.k_proj.forward(x, params)
            v = self.v_proj.forward(x, params) if not self.use_k_as_v else k
        else:
            x_flat = x.view(1, bsz * seqlen, self.hidden_size)
            kvh = self.prealloc_kvh_1
            kv = self.prealloc_kv_1
            ext.exl3_mgemm(
                x_flat,
                self.multi_kv.ptrs_trellis, kv,
                self.multi_kv.ptrs_suh, kvh,
                self.multi_kv.ptrs_svh, None, None,
                self.multi_kv.K, -1, self.multi_kv.mcg, self.multi_kv.mul1,
                -1, -1, 0
            )
            k = kv[0].view(bsz, seqlen, self.num_kv_heads * self.head_dim)
            v = kv[1].view(bsz, seqlen, self.num_kv_heads * self.head_dim)
        q = q.view(bsz, seqlen, self.num_q_heads, self.head_dim)
        k = k.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, seqlen, self.num_kv_heads, self.head_dim)

        # MiniMax-M3 indexer fused matmul (Proposal 8)
        if self.has_minimax_m3_indexer() and self.should_run_minimax_m3_indexer(params, seqlen):
            self._mm3_idx_q_raw = self.index_q_proj.forward(x, params)
            self._mm3_idx_k_raw = self.index_k_proj.forward(x, params)
        else:
            self._mm3_idx_q_raw = None
            self._mm3_idx_k_raw = None

        if self.v_norm is not None:
            v = self.v_norm.forward(v, params, out_dtype = torch.half)

        # --- ve_gate ---
        if self.ve_gate:
            v_addend = params.pop(f"_nc_ve.{self.layer_idx}")
            v.add_(v_addend)

        # --- Q/K norms ---
        if self.q_norm:
            if self.tp_span_heads_norm:
                q, k = self.apply_qk_norms_tp(q, k, params)
            elif not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        # --- RoPE ---
        if self.rope:
            position = params.get("position", 0)
            positions = get_for_device(params, "positions", self.device, None)
            position_ids = get_for_device(params, "position_ids", self.device, None)
            inv_freq = get_for_device(params, "inv_freq", self.device, None)
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor if not self.tp_span_heads_norm else None,
                self.k_norm_tensor if not self.tp_span_heads_norm else None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
                self.post_rope_norm
            )

        # --- Split cache ---
        cache = params.get("cache")
        if self.has_split_cache:
            cache = self.tp_cache_lookup[cache]

        # --- Attention dispatch ---
        causal = params.get("causal", True)
        non_causal_spans = params.get("non_causal_spans")
        block_table = get_for_device(params, "block_table", self.device)
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)

        o = attn_dispatch(
            q = q,
            k = k,
            v = v,
            cache = cache,
            cache_idx = self.layer_idx,
            cache_instance = params.get("layer_instance"),
            block_table = block_table,
            cache_seqlens = cache_seqlens,
            causal = causal,
            sm_scale = self.sm_scale,
            window_size = self.sliding_window,
            softcap = self.logit_softcapping,
            non_causal_spans = non_causal_spans,
            sinks = self.sinks,
        )

        # --- Gating ---
        if self.headwise_gate: ext.mul_sigmoid_broadcast_(o, g)
        o = o.reshape((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate or self.interleaved_gate: ext.mul_sigmoid_(o, g)

        # --- Output projection ---
        o = self.project_o(o, bsz, seqlen, params)
        return o


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage_per_device = 0
        storage = 0
        storage += self.q_proj.storage_size()
        storage += self.k_proj.storage_size()
        storage += self.v_proj.storage_size() if self.v_proj else 0
        storage += self.o_proj.storage_size()
        if self.has_minimax_m3_indexer():
            storage += self.index_q_proj.storage_size()
            storage_per_device += self.index_k_proj.storage_size()
            storage_per_device += sum(self.config.stc.get_tensor_sizes(self.index_q_norm.key))
            storage_per_device += sum(self.config.stc.get_tensor_sizes(self.index_k_norm.key))
        for cl in self.cache_layers:
            storage += cl.storage_size()
        overhead_d = 0
        overhead_d += self.hidden_size * (self.out_dtype or torch.half).itemsize
        overhead_s = 0
        for cl in self.cache_layers:
            overhead_s += cl.overhead_size()
        overhead_s += 2 * self.num_q_heads * self.head_dim * torch.half.itemsize  # q, o
        overhead_s += 2 * self.num_kv_heads * self.head_dim * torch.half.itemsize  # k, v
        recons = max(
            self.q_proj.recons_size(),
            self.k_proj.recons_size(),
            self.v_proj.recons_size() if self.v_proj else 0,
            self.o_proj.recons_size(),
            self.index_q_proj.recons_size() if self.has_minimax_m3_indexer() else 0,
            self.index_k_proj.recons_size() if self.has_minimax_m3_indexer() else 0,
        )
        channel_width = 1
        channels_to_split = self.num_kv_heads
        while channel_width * self.head_dim < 128:
            assert channels_to_split % 2 == 0, \
                "Model's K/V heads cannot divide into 128-channel tensors"
            channel_width *= 2
            channels_to_split //= 2
        assert (channel_width * self.head_dim) % 128 == 0, \
            "Model's K/V heads cannot divide into 128-channel tensors"
        # TODO: Account for flash-attn temp VRAM usage
        tpa = TPAllocation(
            key = self.key,
            channel_width = channel_width,
            channel_unit = "heads",
            storage_per_device = storage_per_device,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = channels_to_split,
            limit_key = "attn"
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        # Check if q_norm uses span_heads
        q_norm_span_heads = (
            self.q_norm is not None and
            isinstance(self.q_norm, RMSNorm) and
            self.q_norm.span_heads
        )

        return {
            "cls": Attention,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "hidden_size": self.hidden_size,
                "head_dim": self.head_dim,
                "rope_settings": self.rope_settings,
                "sm_scale": self.sm_scale,
                "out_dtype": self.out_dtype,
                "sliding_window": self.sliding_window,
                "logit_softcapping": self.logit_softcapping,
                "post_rope_norm": self.post_rope_norm,
                "tp_split_norm": self.tp_split_norm,
                "use_k_as_v": self.use_k_as_v,
                "interleaved_gate": self.interleaved_gate,
                "minimax_m3_sparse_block_size": self.minimax_m3_sparse_block_size,
                "minimax_m3_sparse_topk_blocks": self.minimax_m3_sparse_topk_blocks,
                "minimax_m3_sparse_init_blocks": self.minimax_m3_sparse_init_blocks,
                "minimax_m3_sparse_local_blocks": self.minimax_m3_sparse_local_blocks,
            },
            "num_kv_heads": self.num_kv_heads,
            **{name: _export(getattr(self, name, None)) for name in (
                "q_norm",
                "k_norm",
                "q_proj",
                "k_proj",
                "v_proj",
                "kv_proj",
                "o_proj",
                "g_proj",
                "index_q_proj",
                "index_k_proj",
                "index_q_norm",
                "index_k_norm",
            )},
            # Learned attention sinks (gpt-oss): one logit per query head, sliced to the local heads on import
            "sinks": producer.send(self.sinks) if self.sinks is not None else None,
            "device": self.device,
            "cache_layers": [
                cl.tp_export(plan) for cl in self.cache_layers
            ],
            "n_gqa": self.num_q_heads // self.num_kv_heads,
            # For TP-aware span_heads norm
            "q_norm_span_heads": q_norm_span_heads,
            "q_global_dim": self.num_q_heads * self.head_dim if self.q_norm else 0,
            "k_global_dim": self.num_kv_heads * self.head_dim if self.k_norm else 0,
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        key = exported["kwargs"]["key"]
        interleaved_gate = exported["kwargs"]["interleaved_gate"]
        head_dim = exported["kwargs"]["head_dim"]
        n_gqa = exported["n_gqa"]
        device = local_context["device"]
        tp_split_norm = exported["kwargs"]["tp_split_norm"]
        first, last, unit = plan[key]
        assert unit == "heads"
        num_kv_heads = last - first
        num_q_heads = num_kv_heads * n_gqa

        q_split = (True, first * head_dim * n_gqa, last * head_dim * n_gqa) \
            if num_kv_heads else None
        if interleaved_gate and num_kv_heads:
            q_split = q_split[0], q_split[1] * 2, q_split[2] * 2
        qh_split = (True, first * n_gqa, last * n_gqa) \
            if num_kv_heads else None
        kv_split = (True, first * head_dim, last * head_dim) \
            if num_kv_heads else None
        o_split = (False, first * head_dim * n_gqa, last * head_dim * n_gqa) \
            if num_kv_heads else None
        # For span_heads norms, we need element indices (head_idx * head_dim)
        # For regular norms, we use head indices
        q_norm_span_heads = exported.get("q_norm_span_heads", False)
        if q_norm_span_heads:
            # span_heads=True: norm weight is 1D with shape (num_heads * head_dim,)
            norm_q_split = (first * head_dim * n_gqa, last * head_dim * n_gqa) \
                if num_kv_heads else None
            norm_k_split = (first * head_dim, last * head_dim) \
                if num_kv_heads else None
        else:
            # span_heads=False: norm weight is 2D with shape (num_heads, head_dim)
            norm_q_split = (first * n_gqa, last * n_gqa) \
                if num_kv_heads else None
            norm_k_split = (first, last) \
                if num_kv_heads else None

        index_q_split = None
        has_indexer = bool(exported.get("index_q_proj"))
        if has_indexer:
            index_q_features = exported["index_q_proj"]["kwargs"]["out_features"]
            index_dim = exported["index_k_proj"]["kwargs"]["out_features"]
            if index_q_features % index_dim != 0:
                raise ValueError("MiniMax-M3 index_q_proj features must divide by index_k_proj features")
            total_index_heads = index_q_features // index_dim
            if total_index_heads != exported["num_kv_heads"]:
                raise ValueError("MiniMax-M3 index heads must match KV heads for TP splitting")
            index_q_split = (True, first * index_dim, last * index_dim) \
                if num_kv_heads else None

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_split(name, split):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import_split(local_context, exported[name], plan, split) \
                if split and exported.get(name) else None

        module = Attention(
            config = None,
            **exported["kwargs"],
            num_q_heads = num_q_heads,
            num_kv_heads = num_kv_heads,
            q_norm = _import_split("q_norm", norm_q_split) if tp_split_norm else _import("q_norm"),
            k_norm = _import_split("k_norm", norm_k_split) if tp_split_norm else _import("k_norm"),
            q_proj = _import_split("q_proj", q_split),
            k_proj = _import_split("k_proj", kv_split),
            v_proj = _import_split("v_proj", kv_split),
            kv_proj = _import_split("kv_proj", kv_split),
            o_proj = _import_split("o_proj", o_split),
            g_proj = _import_split("g_proj", qh_split),
        )

        if num_kv_heads and has_indexer:
            module.index_q_proj = _import_split("index_q_proj", index_q_split)
            module.index_q_proj.out_features_unpadded = module.index_q_proj.out_features
            module.index_k_proj = _import("index_k_proj")
            module.index_q_norm = _import("index_q_norm")
            module.index_k_norm = _import("index_k_norm")
            module.register_submodule(module.index_q_proj)
            module.register_submodule(module.index_k_proj)
            module.register_submodule(module.index_q_norm)
            module.register_submodule(module.index_k_norm)

        # Attention sinks are one logit per query head; each rank keeps its local head range
        if exported.get("sinks") is not None and num_kv_heads:
            consumer = local_context["consumer"]
            module.sinks = consumer.recv(
                exported["sinks"], cuda = True, slice_dim = 0, first = first * n_gqa, last = last * n_gqa
            )

        if num_kv_heads:
            cache_layers = exported["cache_layers"]
            if len(cache_layers):
                module.has_split_cache = True
                for cl in exported["cache_layers"]:
                    cli = cl["cls"](None, module, **cl["args"])
                    module.cache_layers.append(cli)
                    module.tp_cache_lookup[cl["args"]["cache_id"]] = cli

        module.device = device
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True

        # Set up TP-aware span_heads norm if needed
        if exported.get("q_norm_span_heads", False):
            module.tp_span_heads_norm = True
            module.q_global_dim = exported.get("q_global_dim", 0)
            module.k_global_dim = exported.get("k_global_dim", 0)

        module.load_local(device)
        torch.cuda.synchronize()
        return module
