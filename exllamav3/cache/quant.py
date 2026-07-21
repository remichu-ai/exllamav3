from __future__ import annotations
from typing_extensions import override
import os
import torch
from ..constants import PAGE_SIZE
from ..model import Config
from .cache import CacheLayer, CachePagePayload, CachePageTensor
from typing import TYPE_CHECKING
from exllamav3.ext import exllamav3_ext as ext
if TYPE_CHECKING:
    from ..modules import Attention
import numpy as np

_MLA_FP8_GROUP = 128
_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FP8_E4M3_MIN = float(torch.finfo(torch.float8_e4m3fn).min)

class CacheLayer_quant(CacheLayer):

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        store_v: bool | None = None,
        quantized_k_dim: int | None = None,
        mla_backend: str | None = None,
        paged_indexer: bool = False,
        indexer_dim: int = 0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."
        assert (2 <= k_bits <= 8) and (2 <= v_bits <= 8), "quantized cache must be from 2 to 8 bits"

        self.store_v = (
            bool(getattr(attention, "cache_stores_v", True))
            if store_v is None else bool(store_v)
        )
        self.shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, attention.num_kv_heads, attention.head_dim)
            if attention else None
        )

        self.k_bits = k_bits
        self.v_bits = v_bits
        self.token_dim = attention.num_kv_heads * attention.head_dim
        self.quantized_k_dim = int(
            quantized_k_dim
            if quantized_k_dim is not None
            else getattr(attention, "cache_quantized_dim", self.token_dim)
        )
        assert 0 < self.quantized_k_dim <= self.token_dim
        assert self.quantized_k_dim % 32 == 0
        self.unquantized_k_dim = self.token_dim - self.quantized_k_dim
        assert self.unquantized_k_dim % 32 == 0
        assert not self.store_v or self.unquantized_k_dim == 0, \
            "split quantized/raw K storage is only supported for K-only MLA caches"
        self.mla_split = not self.store_v and self.unquantized_k_dim > 0
        self.mla_backend = (
            mla_backend or os.environ.get("GLM_MLA_CACHE_QUANT_BACKEND", "fp8")
        ).lower()
        if self.mla_split and self.mla_backend not in ("fp8", "q8"):
            raise ValueError(
                "GLM_MLA_CACHE_QUANT_BACKEND must be 'fp8' or 'q8', got "
                f"{self.mla_backend!r}"
            )
        self.mla_fp8 = self.mla_split and self.mla_backend == "fp8"
        self.mla_q8 = self.mla_split and self.mla_backend == "q8"
        self.mla_fp8_active = None
        if self.mla_fp8:
            assert k_bits == 8, "compressed MLA cache currently supports 8-bit cache quantization only"
            assert self.quantized_k_dim % _MLA_FP8_GROUP == 0
            num_scales = self.quantized_k_dim // _MLA_FP8_GROUP
            self.mla_packed_dim = (
                self.quantized_k_dim + num_scales * torch.float.itemsize
                + self.unquantized_k_dim * torch.bfloat16.itemsize
            )
            self.qshape_k = (
                max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.mla_packed_dim
            )
            self.qshape_raw = None
        elif self.mla_q8:
            assert k_bits == 8, "compressed MLA Q8 cache requires 8-bit K cache"
            self.mla_packed_dim = 0
            self.qshape_k = (
                max_num_tokens // PAGE_SIZE,
                PAGE_SIZE,
                self.quantized_k_dim // 32 * k_bits,
            )
            self.qshape_raw = (
                max_num_tokens // PAGE_SIZE,
                PAGE_SIZE,
                self.unquantized_k_dim,
            )
        else:
            self.mla_packed_dim = 0
            self.qshape_k = (
                (max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.quantized_k_dim // 32 * k_bits)
                if attention else None
            )
            self.qshape_raw = None
        self.qshape_v = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // 32 * v_bits)
            if attention and self.store_v else None
        )
        self.qshape_s = None if self.mla_fp8 else (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.quantized_k_dim // 32)
            if attention else None
        )

        self.qk = None
        self.k_fp16 = None
        self.k_raw = None
        self.qv = None
        self.sk = None
        self.sv = None
        self.indexer_k = None
        self.paged_indexer = bool(paged_indexer)
        self.indexer_dim = int(indexer_dim)
        if self.paged_indexer and not self.indexer_dim \
                and getattr(attention, "glm_indexer_wk", None) is not None:
            self.indexer_dim = int(attention.glm_indexer_head_dim)
        self.device = None


    @override
    def alloc(self, device: torch.device):
        self.device = device
        if self.mla_fp8:
            dev = torch.device(device)
            self.mla_fp8_active = (
                dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] >= 12
            )
        else:
            self.mla_fp8_active = False
        qk_dtype = torch.uint8 if self.mla_fp8 else torch.int
        self.qk = torch.zeros(self.qshape_k, dtype = qk_dtype, device = device) \
            if self.qshape_k and (not self.mla_fp8 or self.mla_fp8_active) else None
        self.k_fp16 = torch.zeros(self.shape, dtype=torch.half, device=device) \
            if self.mla_fp8 and not self.mla_fp8_active else None
        self.k_raw = torch.zeros(self.qshape_raw, dtype=torch.half, device=device) \
            if self.qshape_raw else None
        self.qv = torch.zeros(self.qshape_v, dtype = torch.int, device = device) if self.qshape_v else None
        self.sk = torch.zeros(self.qshape_s, dtype = torch.half, device = device) if self.qshape_s else None
        self.sv = torch.zeros(self.qshape_s, dtype = torch.half, device = device) if self.store_v and self.shape else None
        if self.indexer_dim:
            self.indexer_k = torch.zeros(
                self.shape[0], PAGE_SIZE, self.indexer_dim,
                dtype = torch.float, device = device,
            )


    def ensure_indexer(self, head_dim: int):
        if self.indexer_k is None:
            assert self.device is not None, "cache layer must be allocated before indexer sidecar"
            self.indexer_dim = int(head_dim)
            self.indexer_k = torch.zeros(
                self.shape[0], PAGE_SIZE, self.indexer_dim,
                dtype = torch.float, device = self.device,
            )
        else:
            assert self.indexer_dim == int(head_dim)
        return self.indexer_k


    @override
    def free(self):
        self.device = None
        self.qk = None
        self.k_fp16 = None
        self.k_raw = None
        self.qv = None
        self.sk = None
        self.sv = None
        self.indexer_k = None


    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1):
        k = torch.empty(self.shape, dtype = torch.half, device = self.device)
        if self.mla_fp8 and not self.mla_fp8_active:
            return self.k_fp16, None
        if self.mla_fp8:
            self._dequant_mla_fp8(k, block_table)
            v = None
        elif self.mla_q8:
            latent = torch.empty(
                self.shape[0] * PAGE_SIZE, self.quantized_k_dim,
                dtype=torch.half, device=self.device,
            )
            ext.dequant_cache_cont(
                self.qk.view(-1, self.qshape_k[-1]),
                self.sk.view(-1, self.qshape_s[-1]),
                latent,
            )
            rows = torch.cat((latent, self.k_raw.view(-1, self.unquantized_k_dim)), dim=-1)
            k.copy_(rows.view(*self.shape))
            v = None
        elif self.store_v:
            v = torch.empty(self.shape, dtype = torch.half, device = self.device)
            ext.dequant_cache_paged(
                self.qk, self.sk, k, self.qv, self.sv, v,
                cache_seqlens, block_table, PAGE_SIZE, sliding_window,
            )
        else:
            raise RuntimeError("K-only quantized cache requires the compressed MLA FP8 layout")
        return k, v


    def update_mla_rows(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        rows: torch.Tensor,
        logical_start: torch.Tensor | None = None,
    ):
        """Write unpacked sequential MLA rows directly into the Q8 paged store."""
        assert self.mla_q8
        assert rows.dim() == 2 and rows.shape[-1] == self.token_dim
        length = rows.shape[0]
        start = cache_seqlens if logical_start is None else logical_start
        logical = start.long().reshape(-1)[0] + torch.arange(
            length, dtype=torch.long, device=rows.device
        )
        page_offsets = torch.div(logical, PAGE_SIZE, rounding_mode="floor")
        token_offsets = logical - page_offsets * PAGE_SIZE
        pages = block_table[0].long().index_select(0, page_offsets)
        q = torch.empty(
            length, self.qshape_k[-1], dtype=torch.int32, device=rows.device
        )
        scales = torch.empty(
            length, self.qshape_s[-1], dtype=torch.half, device=rows.device
        )
        ext.quant_cache_cont(
            rows[:, :self.quantized_k_dim].contiguous(), q, scales
        )
        self.qk[pages, token_offsets] = q
        self.sk[pages, token_offsets] = scales
        self.k_raw[pages, token_offsets] = rows[:, self.quantized_k_dim:]


    def get_mla_rows(
        self,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Read arbitrary logical MLA rows, dequantizing only those rows."""
        assert self.mla_q8
        logical = logical_positions.to(device=self.device, dtype=torch.long).reshape(-1)
        if not logical.is_contiguous():
            logical = logical.contiguous()
        block_table_i32 = block_table.to(
            device=self.device, dtype=torch.int32
        ).contiguous()
        fused = getattr(ext, "dequant_cache_mla_q8_rows", None)
        if fused is not None:
            rows = torch.empty(
                logical.shape[0], self.token_dim,
                dtype=torch.half, device=self.device,
            )
            fused(
                self.qk, self.sk, self.k_raw, rows,
                logical, block_table_i32,
            )
            return rows
        page_offsets = torch.div(logical, PAGE_SIZE, rounding_mode="floor")
        token_offsets = logical - page_offsets * PAGE_SIZE
        pages = block_table_i32[0].long().index_select(0, page_offsets)
        q = self.qk[pages, token_offsets].contiguous()
        scales = self.sk[pages, token_offsets].contiguous()
        latent = torch.empty(
            logical.shape[0], self.quantized_k_dim,
            dtype=torch.half, device=self.device,
        )
        ext.dequant_cache_cont(q, scales, latent)
        raw = self.k_raw[pages, token_offsets]
        return torch.cat((latent, raw), dim=-1)


    def get_mla_prefix(self, length: int, block_table: torch.Tensor) -> torch.Tensor:
        assert self.mla_q8
        positions = torch.arange(length, dtype=torch.long, device=self.device)
        return self.get_mla_rows(positions, block_table)


    def _dequant_mla_fp8(self, k: torch.Tensor, block_table: torch.Tensor):
        pages = block_table.long().reshape(-1)
        packed = self.qk.index_select(0, pages)
        qbytes = packed[..., :self.quantized_k_dim]
        scale_end = self.quantized_k_dim + \
            self.quantized_k_dim // _MLA_FP8_GROUP * torch.float.itemsize
        scales = packed[..., self.quantized_k_dim:scale_end].view(torch.float)
        q = qbytes.view(torch.float8_e4m3fn).float().reshape(
            *qbytes.shape[:-1], -1, _MLA_FP8_GROUP
        )
        latent = (q * scales.unsqueeze(-1)).reshape(
            *qbytes.shape[:-1], self.quantized_k_dim
        )
        rope = packed[..., scale_end:].view(torch.bfloat16).float()
        rows = torch.cat((latent, rope), dim=-1).half().unsqueeze(-2)
        k.index_copy_(0, pages, rows)


    def _quant_mla_fp8(
        self,
        k: torch.Tensor,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        length: int,
    ):
        logical = cache_seqlens.long().unsqueeze(1) + torch.arange(
            length, dtype=torch.long, device=cache_seqlens.device
        ).unsqueeze(0)
        page_offsets = torch.div(logical, PAGE_SIZE, rounding_mode="floor")
        token_offsets = logical - page_offsets * PAGE_SIZE
        pages = block_table.long().gather(1, page_offsets)
        rows = k[pages, token_offsets, 0, :]
        latent = rows[..., :self.quantized_k_dim].float().reshape(
            *rows.shape[:-1], -1, _MLA_FP8_GROUP
        )
        scales = latent.abs().amax(dim=-1) / _FP8_E4M3_MAX
        scales = torch.where(scales > 0, scales, torch.ones_like(scales))
        quant = (latent / scales.unsqueeze(-1)).clamp(
            _FP8_E4M3_MIN, _FP8_E4M3_MAX
        ).to(torch.float8_e4m3fn)
        qbytes = quant.view(torch.uint8).reshape(
            *rows.shape[:-1], self.quantized_k_dim
        )
        scale_bytes = scales.contiguous().view(torch.uint8).reshape(
            *rows.shape[:-1], -1
        )
        rope_bytes = rows[..., self.quantized_k_dim:].to(
            torch.bfloat16
        ).contiguous().view(torch.uint8).reshape(*rows.shape[:-1], -1)
        packed = torch.cat((qbytes, scale_bytes, rope_bytes), dim=-1)
        self.qk[pages, token_offsets, :] = packed


    @override
    def get_kv_alloc_placeholder(self):
        if self.mla_fp8 and not self.mla_fp8_active:
            return None
        k = torch.empty(self.shape, dtype = torch.half, device = self.device)
        v = torch.empty(self.shape, dtype = torch.half, device = self.device) if self.store_v else None
        return k, v


    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        if self.mla_fp8 and not self.mla_fp8_active:
            return
        if self.mla_fp8:
            return self._quant_mla_fp8(k, cache_seqlens, block_table, length)
        elif self.mla_q8:
            logical = cache_seqlens.long().reshape(-1)[0] + torch.arange(
                length, dtype=torch.long, device=k.device
            )
            page_offsets = torch.div(logical, PAGE_SIZE, rounding_mode="floor")
            token_offsets = logical - page_offsets * PAGE_SIZE
            pages = block_table[0].long().index_select(0, page_offsets)
            rows = k[pages, token_offsets, 0, :]
            return self.update_mla_rows(cache_seqlens, block_table, rows)
        elif self.store_v:
            ext.quant_cache_paged(
                k, self.qk, self.sk,
                v, self.qv, self.sv,
                cache_seqlens, block_table,
                PAGE_SIZE,
                length,
            )
        else:
            raise RuntimeError("K-only quantized cache requires the compressed MLA FP8 layout")


    @override
    def copy_page(self, source: CacheLayer_quant, from_page: int, to_page: int, num_tokens: int):
        assert self.qshape_k == source.qshape_k
        assert self.qshape_v == source.qshape_v
        assert self.store_v == source.store_v
        assert self.mla_fp8_active == source.mla_fp8_active
        if self.k_fp16 is not None:
            self.k_fp16[to_page, :num_tokens, :, :].copy_(
                source.k_fp16[from_page, :num_tokens, :, :], non_blocking=True
            )
        else:
            self.qk[to_page, :num_tokens, :].copy_(source.qk[from_page, :num_tokens, :], non_blocking = True)
        if self.k_raw is not None:
            self.k_raw[to_page, :num_tokens, :].copy_(
                source.k_raw[from_page, :num_tokens, :], non_blocking=True
            )
        if self.sk is not None:
            self.sk[to_page, :num_tokens, :].copy_(source.sk[from_page, :num_tokens, :], non_blocking = True)
        if self.store_v:
            self.qv[to_page, :num_tokens, :].copy_(source.qv[from_page, :num_tokens, :], non_blocking = True)
            self.sv[to_page, :num_tokens, :].copy_(source.sv[from_page, :num_tokens, :], non_blocking = True)
        if self.indexer_k is not None:
            assert source.indexer_k is not None
            assert self.indexer_dim == source.indexer_dim
            self.indexer_k[to_page, :num_tokens, :].copy_(
                source.indexer_k[from_page, :num_tokens, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [
            t for t in (self.qk, self.k_fp16, self.k_raw, self.qv, self.sk, self.sv, self.indexer_k)
            if t is not None and t.numel()
        ]


    def _page_tensors(self):
        return (
            ("qk", self.qk),
            ("k_fp16", self.k_fp16),
            ("k_raw", self.k_raw),
            ("qv", self.qv),
            ("sk", self.sk),
            ("sv", self.sv),
            ("indexer_k", self.indexer_k),
        )


    @override
    def page_schema(self) -> tuple[CachePageTensor, ...]:
        return self._page_schema_from_tensors(self._page_tensors())


    @override
    def export_pages(
        self,
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
        pin_memory: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> CachePagePayload:
        return self._export_pages_from_tensors(
            self._page_tensors(), page_indices, pin_memory, stream
        )


    @override
    def import_pages(
        self,
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
        payload: CachePagePayload,
        stream: torch.cuda.Stream | None = None,
    ):
        self._import_pages_to_tensors(
            self._page_tensors(), page_indices, payload, stream
        )


    @override
    def storage_size(self):
        indexer_size = (
            self.shape[0] * PAGE_SIZE * self.indexer_dim * torch.float.itemsize
            if self.indexer_dim else 0
        )
        qk_itemsize = torch.uint8.itemsize if self.mla_fp8 else torch.int.itemsize
        if self.mla_fp8 and self.mla_fp8_active is not True:
            cache_size = np.prod(self.shape) * torch.half.itemsize
        else:
            cache_size = np.prod(self.qshape_k) * qk_itemsize
        return (
            cache_size +
            (np.prod(self.qshape_raw) * torch.half.itemsize if self.qshape_raw else 0) +
            (np.prod(self.qshape_v) * torch.int.itemsize if self.store_v else 0) +
            ((2 if self.store_v else 1) * np.prod(self.qshape_s) * torch.half.itemsize
             if self.qshape_s else 0) +
            indexer_size
        )


    @override
    def overhead_size(self):
        return (2 if self.store_v else 1) * np.prod(self.shape[2:]) * torch.half.itemsize


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
                "store_v": self.store_v,
                "quantized_k_dim": self.quantized_k_dim,
                "mla_backend": self.mla_backend,
                "paged_indexer": self.paged_indexer,
                "indexer_dim": self.indexer_dim,
            }
        }
