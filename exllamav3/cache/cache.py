from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Type
import torch
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..model import Model, Config
    from ..modules import Attention
from ..constants import PAGE_SIZE
import weakref


@dataclass(frozen = True)
class CachePageTensor:
    """Description of one canonical tensor slice stored in a physical cache page."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    num_bytes: int


@dataclass
class CachePagePayload:
    """Host-owned canonical tensors for a batch of complete physical pages."""

    schema: tuple[CachePageTensor, ...]
    page_count: int
    tensors: dict[str, torch.Tensor]

    @property
    def num_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.tensors.values())

    def release(self):
        self.tensors.clear()


class CacheLayer(ABC):
    """
    Abstract interface for one model layer's cache storage.

    Cache implementations provide the backing tensors and copy/update operations for attention KV pages or
    cache-like layer state. The higher-level Cache class owns one CacheLayer per attention layer and calls this
    interface without needing to know whether the concrete storage is unquantized, quantized, recurrent, or split
    across devices.
    """

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        **kwargs
    ):
        self.config = config
        self.attention = attention
        self.cache_id = cache_id
        self.max_num_tokens = max_num_tokens

    @abstractmethod
    def alloc(self, device: torch.device):
        pass

    @abstractmethod
    def free(self):
        pass

    @abstractmethod
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        pass

    @abstractmethod
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        pass

    @abstractmethod
    def copy_page(self, source: CacheLayer, from_page: int, to_page: int, num_tokens: int):
        pass

    @abstractmethod
    def get_tensors(self):
        pass

    def page_schema(self) -> tuple[CachePageTensor, ...]:
        """Return the complete canonical payload for one physical page."""
        raise NotImplementedError(f"{type(self).__name__} does not define a cache page schema")

    def export_pages(
        self,
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
        pin_memory: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> CachePagePayload:
        """Copy complete physical pages into an owning host payload."""
        raise NotImplementedError(f"{type(self).__name__} does not support page export")

    def import_pages(
        self,
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
        payload: CachePagePayload,
        stream: torch.cuda.Stream | None = None,
    ):
        """Restore complete pages from a host payload into physical page slots."""
        raise NotImplementedError(f"{type(self).__name__} does not support page import")

    @abstractmethod
    def storage_size(self):
        pass

    @abstractmethod
    def overhead_size(self):
        pass

    @abstractmethod
    def tp_export(self, plan):
        pass

    @abstractmethod
    def get_kv_alloc_placeholder(self):
        # Used by layersplit loader to simulate dequant overhead, if any. Returns a reference to hold while
        # inference is simulated, or None for unquantized cache
        pass

    def _page_schema_from_tensors(
        self,
        named_tensors: tuple[tuple[str, torch.Tensor | None], ...],
    ) -> tuple[CachePageTensor, ...]:
        """Build and validate a page schema against the layer's canonical tensors."""
        tensors = [(name, tensor) for name, tensor in named_tensors if tensor is not None and tensor.numel()]
        canonical = self.get_tensors()
        assert len({name for name, _ in tensors}) == len(tensors), \
            "page schema tensor names must be unique"
        assert len({id(tensor) for _, tensor in tensors}) == len(tensors), \
            "page schema must not enumerate a cache tensor more than once"
        assert len(tensors) == len(canonical) and \
            {id(tensor) for _, tensor in tensors} == {id(tensor) for tensor in canonical}, \
            "page schema must enumerate every canonical cache tensor exactly once"

        schema = []
        for name, tensor in tensors:
            assert tensor.ndim >= 1 and tensor.shape[0] == self.max_num_tokens // PAGE_SIZE, \
                f"cache tensor {name!r} is not indexed by physical page"
            shape = tuple(int(dim) for dim in tensor.shape[1:])
            num_bytes = int(tensor[0].numel() * tensor.element_size())
            schema.append(CachePageTensor(name, tensor.dtype, shape, num_bytes))
        return tuple(schema)

    def _normalize_page_indices(
        self,
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
    ) -> torch.Tensor:
        indices = torch.as_tensor(page_indices, dtype = torch.long, device = "cpu").reshape(-1)
        assert indices.numel() > 0, "at least one physical page is required"
        assert torch.unique(indices).numel() == indices.numel(), \
            "physical page indices must be unique"
        num_pages = self.max_num_tokens // PAGE_SIZE
        assert bool(torch.all((indices >= 0) & (indices < num_pages))), \
            f"physical page index outside [0, {num_pages})"
        return indices

    def _export_pages_from_tensors(
        self,
        named_tensors: tuple[tuple[str, torch.Tensor | None], ...],
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
        pin_memory: bool,
        stream: torch.cuda.Stream | None,
    ) -> CachePagePayload:
        schema = self._page_schema_from_tensors(named_tensors)
        tensors = {name: tensor for name, tensor in named_tensors if tensor is not None and tensor.numel()}
        indices_cpu = self._normalize_page_indices(page_indices)
        devices = {tensor.device for tensor in tensors.values()}
        assert len(devices) == 1, "one cache layer must reside on one device"
        device = next(iter(devices))
        use_stream = stream if device.type == "cuda" else None
        if use_stream is not None:
            assert use_stream.device == device, "transfer stream must use the cache layer device"
            use_stream.wait_stream(torch.cuda.current_stream(device))

        host_tensors = {}
        stream_context = torch.cuda.stream(use_stream) if use_stream is not None else nullcontext()
        with stream_context:
            indices = indices_cpu.to(device = device, non_blocking = pin_memory)
            for spec in schema:
                source = tensors[spec.name]
                selected = source.index_select(0, indices)
                host = torch.empty(
                    selected.shape,
                    dtype = selected.dtype,
                    device = "cpu",
                    pin_memory = pin_memory,
                )
                host.copy_(selected, non_blocking = pin_memory and device.type == "cuda")
                host_tensors[spec.name] = host

        if device.type == "cuda":
            (use_stream or torch.cuda.current_stream(device)).synchronize()
        return CachePagePayload(schema, int(indices_cpu.numel()), host_tensors)

    def _import_pages_to_tensors(
        self,
        named_tensors: tuple[tuple[str, torch.Tensor | None], ...],
        page_indices: list[int] | tuple[int, ...] | torch.Tensor,
        payload: CachePagePayload,
        stream: torch.cuda.Stream | None,
    ):
        schema = self._page_schema_from_tensors(named_tensors)
        assert payload.schema == schema, "host page schema does not match the destination cache layer"
        assert set(payload.tensors) == {spec.name for spec in schema}, \
            "host payload must contain every canonical cache tensor exactly once"
        indices_cpu = self._normalize_page_indices(page_indices)
        assert payload.page_count == indices_cpu.numel(), \
            "host payload page count does not match destination page count"

        tensors = {name: tensor for name, tensor in named_tensors if tensor is not None and tensor.numel()}
        devices = {tensor.device for tensor in tensors.values()}
        assert len(devices) == 1, "one cache layer must reside on one device"
        device = next(iter(devices))
        use_stream = stream if device.type == "cuda" else None
        if use_stream is not None:
            assert use_stream.device == device, "transfer stream must use the cache layer device"
            use_stream.wait_stream(torch.cuda.current_stream(device))

        stream_context = torch.cuda.stream(use_stream) if use_stream is not None else nullcontext()
        with stream_context:
            indices = indices_cpu.to(device = device, non_blocking = True)
            for spec in schema:
                source = payload.tensors[spec.name]
                assert source.device.type == "cpu", "page payload tensors must reside in host memory"
                assert source.dtype == spec.dtype, f"host payload dtype mismatch for {spec.name}"
                assert tuple(source.shape) == (payload.page_count, *spec.shape), \
                    f"host payload shape mismatch for {spec.name}"
                staged = source.to(
                    device = device,
                    non_blocking = source.is_pinned() and device.type == "cuda",
                )
                tensors[spec.name].index_copy_(0, indices, staged)

        if device.type == "cuda":
            (use_stream or torch.cuda.current_stream(device)).synchronize()


class Cache:

    def __init__(
        self,
        model: Model,
        max_num_tokens: int,
        layer_type: Type[CacheLayer] | None = None,
        max_batch_size: int = 16,
        max_history: int = 0,
        **kwargs
    ):
        """
        Create cache for model

        :param model:
            Model for which to create the cache. Once created, the cache is tied to the model. Loading the model
            will create cache tensors and unloading the model will destroy them. To delete the cache itself without
            deleting the reference to the model, use detach_from_model

        :param layer_type:
            Cache layer class, CacheLayer_fp16 or CacheLayer_quant. Only affects global-attn transformer cache layers

        :param max_num_tokens:
            Max number of total tokens in the cache. Must be a multiple of the page size (256). For use with the
            dynamic generator, this is the total number of tokens that can be allocated across concurrent jobs. For
            batched inference, seq_len * batch_size <= max_num_tokens

        :param max_batch_size:
            Max number of recurrent state slots (max supported batch size for recurrent models)

        :param max_history:
            For recurrent models, max number of past states to reserve space for per batch item. For speculative
            decoding on recurrent models, this should be equal to the number of draft tokens.

        :param k_bits:
            If layer_type == CacheLayer_quant, bits per element of the quantized keys tensor

        :param v_bits:
            If layer_type == CacheLayer_quant, bits per element of the quantized values tensor
        """
        self.model = model
        self.config = model.config
        self.max_num_tokens = max_num_tokens
        self.host_page_stores = weakref.WeakSet()

        from .fp16 import CacheLayer_fp16
        self.layer_type = layer_type or CacheLayer_fp16
        # self.recurrent_layer_type = recurrent_layer_type or RecurrentLayer_fp16

        # Attach transformer cache layers
        cl = self.model.get_cache_layers()
        self.num_layers = len(cl)
        self.layers = {}
        for attn in cl:
            for instance in self.model.get_layer_instances(attn.layer_idx):
                layer_kwargs = dict(kwargs)
                if self.config.architecture == "GlmMoeDsaForCausalLM":
                    layer_kwargs["paged_indexer"] = max_batch_size > 1
                self.layers[instance] = \
                    self.layer_type(
                        self.config, attn, id(self), self.max_num_tokens,
                        **layer_kwargs,
                    )

        # Attach recurrent (SWA/linear-attn) layers
        self.num_slots = max_batch_size
        self.max_history = max_history
        self.free_list = deque(range(self.num_slots))
        self.recurrent_state_cls = model.recurrent_state_cls

        rl = self.model.get_recurrent_layers()
        self.num_layers = len(rl)
        self.recurrent_layers = {}
        for layer in rl:
            for instance in self.model.get_layer_instances(layer.layer_idx):
                self.recurrent_layers[instance] = layer.layer_state_cls(layer, max_batch_size, max_history, id(self))

        # Attach
        self.recurrent_instances = {}
        self.attach_to_model()


    def attach_to_model(self, model: Model = None):
        """
        Attach cache to model. Registering the cache with the model (done automatically by the Cache constructor)
        is necessary in order to tie loading of the model to allocation of cache tensors. Multiple caches can be
        attached to the same model.
        """
        if model is None:
            model = self.model

        model.cache_weakrefs[id(self)] = weakref.ref(self)

        cl = model.get_cache_layers()
        for module in cl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.layers[instance]
                assert layer not in module.cache_layers, "Cannot attach cache twice to the same model."
                module.cache_layers.append(layer)

        rl = model.get_recurrent_layers()
        for module in rl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.recurrent_layers[instance]
                assert layer not in module.recurrent_layers, "Cannot attach cache twice to the same model."
                module.recurrent_layers.append(layer)


    def detach_from_model(self, model: Model = None):
        """
        Detach cache from model. Must be called if you want to delete a cache without deleting the model.
        """
        if model is None:
            model = self.model

        self.close_host_page_stores()

        del model.cache_weakrefs[id(self)]

        cl = model.get_cache_layers()
        for module in cl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.layers[instance]
                module.cache_layers.remove(layer)

        rl = model.get_recurrent_layers()
        for module in rl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.recurrent_layers[instance]
                module.recurrent_layers.remove(layer)
        self.recurrent_instances = {}


    def close_host_page_stores(self):
        """Drain host-cache transfers before cache tensors can be freed."""
        for store in list(self.host_page_stores):
            store.close()


    def get_layer(
        self,
        idx: int,
        cache_seqlens:
        torch.Tensor,
        block_table: torch.Tensor,
        sliding_window: int = -1,
        instance = None,
    ) -> tuple:
        """
        Return K/V tensors for cache layer, either reference to statically allocated tensors or temporary 
        tensors with dequantized keys/values in the case of a quantized cache
        """
        instance = instance or 0
        return self.layers[idx, instance].get_kv(cache_seqlens, block_table, sliding_window)


    def update_layer(
        self,
        idx: int,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
        instance: None,
    ):
        """
        Update cache layer. Quantizes updated keys/values in the case of a quantized cache, else this will
        be a no-op since attention will have updated a reference to the static paged cache.
        """
        instance = instance or 0
        return self.layers[idx, instance].update_kv(cache_seqlens, block_table, k, v, length)


    def copy_page(
        self,
        target: Cache,
        from_page: int,
        to_page: int,
        num_tokens: int,
    ):
        """
        Copy one cache page. Only used for partial page reuse in prompt caching.
        """
        assert target == self or (not target.model.loaded_tp and not self.model.loaded_tp), \
            "Cannot copy pages between TP and non-TP caches, or between distinct TP caches."
        assert target.num_layers == self.num_layers
        if not self.model.loaded_tp:
            for instance, src in self.layers.items():
                dst = target.layers[instance]
                assert type(src) is type(dst)
                dst.copy_page(src, from_page, to_page, num_tokens)
        else:
            self.model.tp_cache_page_copy(id(self), from_page, to_page, num_tokens)


    def get_all_tensors(self):
        tensors = []
        for layer in self.layers.values():
            tensors += layer.get_tensors()
        return tensors


    def page_schema(self) -> dict[tuple[int, int], tuple[CachePageTensor, ...]]:
        """Return the canonical one-page payload for every allocated cache layer."""
        return {instance: layer.page_schema() for instance, layer in self.layers.items()}


    def page_size(self) -> int:
        """Return exact canonical bytes in one full physical page across all layers."""
        return sum(
            tensor.num_bytes
            for layer_schema in self.page_schema().values()
            for tensor in layer_schema
        )


    def alloc_state(self, layer_instance, device: torch.Device):
        """
        Create recurrent state layer tensors on device
        """
        self.recurrent_layers[layer_instance].alloc()


    def free_state(self, layer_instance):
        """
        Remove recurrent state layer tensors from device
        """
        self.recurrent_layers[layer_instance].free()


    def get_new_state(self):
        """
        Allocate a new, empty state
        """
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        handle = self.free_list.popleft()
        return self.recurrent_state_cls(
            self,
            handle,
            0,
            clear = True,
        )


    def get_test_state(self, position: int):
        """
        Allocate a new state for given position, for testing/benchmarking purposes. If position > 0 this will
        not be a valid recurrent state for the model.
        """
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        handle = self.free_list.popleft()
        return self.recurrent_state_cls(
            self,
            handle,
            position,
            clear = True,
            test_state = True,
        )


    def new_from_stashed(self, stashed_state, position):
        """
        Allocate a new state from a stashed state
        """
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        handle = self.free_list.popleft()
        return self.recurrent_state_cls(
            self,
            handle,
            position,
            clear = False,
            stashed = stashed_state
        )


    def release_state(self, state):
        """
        Return state to the pool
        """
        self.free_list.appendleft(state.slot)


    def get_recurrent_layer(
        self,
        layer_instance: tuple,
    ):
        return self.recurrent_layers[layer_instance]


    def get_all_recurrent_layers(self):
        return self.recurrent_layers
