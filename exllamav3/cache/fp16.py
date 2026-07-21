from __future__ import annotations
from typing_extensions import override
import torch
from ..constants import PAGE_SIZE
from .cache import CacheLayer, CachePagePayload, CachePageTensor
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..modules import Attention
    from ..model import Model, Config
import numpy as np

class CacheLayer_fp16(CacheLayer):

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        store_v: bool | None = None,
        paged_indexer: bool = False,
        indexer_dim: int = 0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."

        self.store_v = (
            bool(getattr(attention, "cache_stores_v", True))
            if store_v is None else bool(store_v)
        )
        self.shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, attention.num_kv_heads, attention.head_dim)
            if attention else None
        )
        self.k = None
        self.v = None
        # GLM DSA indexer keys are cache state, not module state. Concurrent
        # generators allocate this sidecar with the normal cache; it uses the
        # same physical page indices as K/V so prefix sharing, COW tails,
        # partial-page copies and defragmentation all preserve ownership.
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
        self.k = torch.zeros(self.shape, dtype = torch.half, device = device) if self.shape else None
        self.v = torch.zeros(self.shape, dtype = torch.half, device = device) if self.shape and self.store_v else None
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
        self.k = None
        self.v = None
        self.indexer_k = None


    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        return self.k, self.v


    @override
    def get_kv_alloc_placeholder(self):
        return None


    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        pass


    @override
    def copy_page(self, source: CacheLayer_fp16, from_page: int, to_page: int, num_tokens: int):
        assert self.shape == source.shape
        assert self.store_v == source.store_v
        self.k[to_page, :num_tokens, :, :].copy_(source.k[from_page, :num_tokens, :, :], non_blocking = True)
        if self.store_v:
            self.v[to_page, :num_tokens, :, :].copy_(source.v[from_page, :num_tokens, :, :], non_blocking = True)
        if self.indexer_k is not None:
            assert source.indexer_k is not None
            assert self.indexer_dim == source.indexer_dim
            self.indexer_k[to_page, :num_tokens, :].copy_(
                source.indexer_k[from_page, :num_tokens, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [t for t in (self.k, self.v, self.indexer_k) if t is not None]


    def _page_tensors(self):
        return (
            ("k", self.k),
            ("v", self.v),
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
        return (2 if self.store_v else 1) * np.prod(self.shape) * torch.half.itemsize + indexer_size


    @override
    def overhead_size(self):
        return 0


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_fp16,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "store_v": self.store_v,
                "paged_indexer": self.paged_indexer,
                "indexer_dim": self.indexer_dim,
            }
        }
