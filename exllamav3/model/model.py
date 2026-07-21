from __future__ import annotations
from functools import cached_property
from typing import Callable
import torch
from .config import Config
from ..util import parse_int_list
from ..util.memory import free_mem
from .model_tp import Model_TPMixin
from .model_ls import Model_LSMixin
from .model_segmented import Model_SegmentedMixin
from ..util.tensor import g_tensor_cache
from ..cache.recurrent_util import advance_recurrent_states

class Model(Model_SegmentedMixin, Model_TPMixin, Model_LSMixin):

    def __init__(
        self,
        config: Config,
        **kwargs,
    ):
        super().__init__()
        self.config = config

        self.modules = []
        self.fwd_modules = []
        self.caps = {
            "supports_tp": True
        }
        self.active_devices = []
        self.output_device = None
        self.cache_weakrefs = {}
        self._restored_cache_pages = {}
        self.recurrent_state_cls = None
        self.draft_verifier_params = {}

        # Index of last layer that affects KV cache, used during prefill
        self.last_kv_module_idx = None
        self.last_kv_module_idx_instance = None
        self.logit_layer_idx = None
        self.first_block_idx = None

        # Hybrid PP+TP (TP2 fast pair embedded in a layer-split pipeline). Set during load_gen.
        self.loaded_hybrid = False
        self.hybrid_boundary = None        # module-list index where the TP region ends and overflow begins
        self.tp_modules = None             # modules loaded tensor-parallel on the fast pair
        self.fwd_modules_ls = None         # fwd_modules subset for the layer-split overflow region
        self.hybrid_last_tp_kv_idx = None  # last KV module index within the TP region

        # Calibration options
        self.calibration_all_experts = False

        # Modules dict
        self.modules_dict = None

        # Check compatibility
        self.check_compat()


    def __iter__(self):
        for module in self.modules:
            yield from module


    def find_module(self, key: str):
        if self.modules_dict is None:
            self.modules_dict = {module.key: module for module in self}
        return self.modules_dict[key]


    @cached_property
    def _get_cache_layers(self):
        return [m for m in self if m.caps.get("kv_cache")]
    def get_cache_layers(self):
        return self._get_cache_layers


    @cached_property
    def _get_recurrent_layers(self):
        return [m for m in self if m.caps.get("recurrent_cache")]
    def get_recurrent_layers(self):
        return self._get_recurrent_layers


    def get_layer_instances(self, layer_idx):
        if not self.config.layer_map:
            return [(layer_idx, 0)]
        return [
            (layer_idx, instance)
            for instance in range(self.config.layer_map.count(layer_idx))
        ]


    def num_unmapped_layers(self):
        indices = set()
        for m in self.modules:
            if m.layer_idx is not None:
                assert m.layer_idx not in indices
                indices.add(m.layer_idx)
        assert len(indices) == max(indices) + 1
        return len(indices)


    def prepare_layer_map(self):
        """
        Prepare list of (module, instance_num, original_idx) for mapped layers
        """

        # Parse layer map string
        if self.config.layer_map is None and self.config.layer_map_str:
            self.config.layer_map = parse_int_list(
                self.config.layer_map_str,
                min_value = 0,
                max_value = self.num_unmapped_layers() - 1
            )

        # No layer map
        if not self.config.layer_map:
            self.fwd_modules = [(m, 0, idx) for idx, m in enumerate(self.modules)]
            self.last_kv_module_idx_instance = (self.last_kv_module_idx, 0)
            return

        # Isolate and enumerate indexed layers
        prolog = []
        inner = []
        epilog = []
        for m in self.modules:
            if m.layer_idx is None:
                if not inner:
                    prolog.append(m)
                else:
                    epilog.append(m)
            else:
                assert len(inner) == m.layer_idx, "Inner layers are not in order"
                assert not epilog, "Inner layers are not consecutive"
                inner.append(m)

        # Compile relayered list
        relayered = []
        inner_count = [0] * len(inner)
        offset = 0
        for idx, m in enumerate(prolog):
            relayered.append((m, 0, idx + offset))
        offset = len(prolog)
        for idx in self.config.layer_map:
            relayered.append((inner[idx], inner_count[idx], idx + offset))
            inner_count[idx] += 1
        offset = len(prolog) + len(inner)
        for idx, m in enumerate(epilog):
            relayered.append((m, 0, idx + offset))

        self.fwd_modules = relayered
        if self.last_kv_module_idx is not None:
            self.last_kv_module_idx_instance = (
                self.last_kv_module_idx,
                inner_count[self.last_kv_module_idx - len(prolog)] - 1
            )


    @staticmethod
    def from_config(
        config: Config,
        component: str = "text",
        **kwargs
    ):
        """
        Create model instance from config

        :param config:
            Config created with Config.from_directory()

        :param component:
            Which component model to load, for models with multiple component.
        """

        assert component in config.model_classes, \
            f"{config.architecture} does not define a '{component}' component model"

        model = config.model_classes[component](config, **kwargs)

        # Compile layer map after model is constructed (before any caches are attached)
        model.prepare_layer_map()
        return model


    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        # Overridden by model arch class
        raise NotImplementedError()


    def per_layer_quant_preamble(self, params: dict):
        pass


    def on_cache_pages_restored(
        self,
        cache_id: int,
        physical_pages: tuple[int, ...],
        logical_positions: tuple[int, ...],
    ):
        """Publish a completed host restore and invalidate derived cache state."""
        metadata = {
            "cache_id": int(cache_id),
            "physical_pages": tuple(int(page) for page in physical_pages),
            "logical_positions": tuple(int(position) for position in logical_positions),
        }
        self._restored_cache_pages[int(cache_id)] = metadata
        for module in self:
            hook = getattr(module, "on_cache_pages_restored", None)
            if hook is not None:
                hook(**metadata)

        # Outer graphs capture derived cache pointers and selected-key state.
        # The first resumed forward is eager; subsequent forwards may recapture.
        for name in tuple(vars(self)):
            if name.startswith(("_ls_graph_", "_tv_graph_", "_prefill_graph_seg_")):
                delattr(self, name)


    def _begin_restored_cache_forward(self, params: dict):
        cache = params.get("cache")
        if cache is None:
            return None
        cache_id = int(getattr(cache, "cache_id", id(cache)))
        metadata = self._restored_cache_pages.get(cache_id)
        if metadata is None:
            return None
        params["_glm_host_pages_restored"] = metadata
        params["disable_decode_segment_graph"] = True
        return cache_id


    def _finish_restored_cache_forward(self, cache_id: int | None):
        if cache_id is not None:
            self._restored_cache_pages.pop(cache_id, None)


    @torch.inference_mode
    def prefill(self, input_ids: torch.Tensor, params: dict | None = None):
        """
        Run prompt-prefill inference and update cache/recurrent state.

        Inputs are first normalized by the architecture-specific prepare_inputs() hook. If the model is loaded in
        tensor-parallel mode, execution is dispatched through prefill_tp(), which fans the work out to TP workers
        and stops at the last module that affects K/V cache state. Otherwise the layer-split path prefill_ls() runs
        directly in the current process. Both paths advance recurrent states after the forward work completes.
        """
        if params is None:
            params = {}
        restored_cache_id = self._begin_restored_cache_forward(params)
        x = self.prepare_inputs(input_ids, params)
        if self.loaded_segmented:
            y = self.prefill_segmented(x, params)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y
        elif self.loaded_hybrid:
            y = self.prefill_hybrid(x, params)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y
        elif self.loaded_tp:
            y = self.prefill_tp(x, params, self.last_kv_module_idx, self.modules)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y
        else:
            y = self.prefill_ls(x, params)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y


    @torch.inference_mode
    def prefill_pipeline(
        self,
        chunk_input_ids: list[torch.Tensor],
        chunk_params: list[dict],
        mtp_capture: bool = False,
    ):
        """
        Pipelined prompt prefill across layer-split segments (F7).

        Takes a list of per-chunk input_ids and matching per-chunk params
        (each with its own cache_seqlens, dev_cache, etc.). Runs
        prepare_inputs() per chunk to embed the tokens, then dispatches all
        chunks to prefill_segmented_pipeline(), which schedules a wavefront
        across segment streams so segment s can run chunk i+1 while segment
        s+1 runs chunk i.

        Only valid for segmented LS-only topology (the pipeline fast path
        falls back to one-chunk-at-a-time prefill otherwise). Recurrent
        state advancement runs once at the end for the final chunk's params.

        When mtp_capture is set the final segment runs the full epilog so the
        target's final RMSNorm captures the post-norm hidden in each chunk's
        params["export_states"]; the caller (GLM MTP prefill) reads those out
        to seed the draft head. The final segment runs eager in that case.
        """
        restored_cache_id = self._begin_restored_cache_forward(chunk_params[0])
        try:
            chunk_inputs = [self.prepare_inputs(ids, p) for ids, p in zip(chunk_input_ids, chunk_params)]
            y = self.prefill_segmented_pipeline(chunk_inputs, chunk_params, mtp_capture=mtp_capture)
            # advance_recurrent_states reads params that were mutated during the
            # final segment's prefill; use the last chunk's params.
            advance_recurrent_states(chunk_input_ids[-1], chunk_params[-1], self)
            return y
        finally:
            self._finish_restored_cache_forward(restored_cache_id)


    @torch.inference_mode
    def forward(self, input_ids: torch.Tensor, params: dict | None = None):
        """
        Run a normal model forward pass for generation or verification.

        After architecture-specific input preparation, tensor-parallel models dispatch through forward_tp() so each
        worker processes its shard and gathers outputs as needed. Non-TP models use the local layer-split forward
        path forward_ls(). Recurrent state advancement is shared between the two modes and runs after the selected
        forward path returns.
        """
        if params is None:
            params = {}
        restored_cache_id = self._begin_restored_cache_forward(params)
        x = self.prepare_inputs(input_ids, params)
        if self.loaded_segmented:
            y = self.forward_segmented(x, params)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y
        elif self.loaded_hybrid:
            y = self.forward_hybrid(x, params)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y
        elif self.loaded_tp:
            y = self.forward_tp(x, params, self.last_kv_module_idx, self.modules)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y
        else:
            y = self.forward_ls(x, params)
            advance_recurrent_states(input_ids, params, self)
            self._finish_restored_cache_forward(restored_cache_id)
            return y


    def unload(self):
        # Cache modules free their tensors during unload. Drain/cancel host L2
        # transfers first so no background worker retains a physical page read.
        for cache_ref in list(self.cache_weakrefs.values()):
            cache = cache_ref()
            if cache is not None:
                cache.close_host_page_stores()
        for module in self.modules:
            module.unload()
        self.active_devices = []
        if self.loaded_segmented:
            self._unload_segmented()
        else:
            self.unload_tp()
        self.output_device = None
        self.loaded_hybrid = False
        self.hybrid_boundary = None
        self.tp_modules = None
        self.fwd_modules_ls = None
        self.hybrid_last_tp_kv_idx = None


    def load_gen(
        self,
        device: torch.device | str | int | None = None,
        tp_output_device: torch.device | str | int | None = None,
        reserve_per_device: list[float] | float | None = None,
        use_per_device: list[float] | float | None = None,
        tensor_p: bool = False,
        progressbar: bool = False,
        max_chunk_size: int = 2048,
        max_output_size: int = 32,
        max_output_factor: int = 1,
        callback: Callable[[int, int], None] | None = None,
        generator: bool = True,
        tp_dev_limits: dict | None = None,
        tp_backend: str = "native",
        verbose: bool = False,
        max_batch_size: int = 1,
        tp_options: dict | None = None,
        autosplit_no_forward: bool = False,
        hybrid_pp_tp: bool = False,
        hybrid_tp_pair: list[int] | None = None,
        hybrid_tp_layers: int | None = None,
        segment_topology_yaml: str | None = None,
    ):
        """
        Load model, generator function. For regular function, call load() with the same arguments

        :param device:
            (optional) If specified, load to single device, e.g. "cuda:0"

        :param tp_output_device:
            (optional) If loading with tensor_p == True, device on which to gather output logits. Must be one of
            the active devices in the split. Default is first device in split

        :param reserve_per_device:
            (optional) Amount of memory to reserve for any device. Either a value in GB to apply on all devices
            or a list of floats giving an individual reserve per device. Negative reserve excludes device from
            split. E.g.:

            # reserve 4.5 GB on cuda:0, 1 GB on each cuda:1 and on cuda:2
            model.load(reserve_per_device = [4.5, 1, 1])

            # reserve 1 GB on cuda:0 and cuda:2, exclude cuda:1
            model.load(reserve_per_device = [1, -1, 1])

            The default reserve per device is 0.5 GB. This applies to devices not included in reserve_per_device
            as well.

        :param use_per_device:
            (optional) Amount of memory to use per device.

            Does not account for memory allocated by other processes or by the calling process up to the call
            to model.load(), i.e. if cuda:0 currently has 3 GB in use and user_per_device = [12, ...], at the
            end of loading cuda:0 will have up to 15 GB of VRAM allocated, using up to 15 GB during a forward
            pass.

            Devices not included in use_per_device, or included with a value of 0, will not be used, e.g.:

            # use up to 23 GB on cuda:0 and cuda:2, do not load on cuda:1 and cuda:3 (if present)
            model.load(use_per_device = [23, 0, 23])

        :param tensor_p:
            Load in tensor-parallel mode. By default, attempt to split model according to available VRAM.
            Allocation can be overridden with use_per_device or modified by reserve_per_device.

        :param max_chunk_size:
            The maximum number of tokens to expect in a single forward pass. Informs the layer split only, and
            makes no difference when loading on a single device.

        :param max_output_size:
            The maximum number of output tokens to expect in a single forward pass. Informs the estimate of the
            size of the output logits. Values larger than max_chunk_size have no effect.

        :param max_output_factor:
            When estimating the memory footprint of the output layer, scale the size of the output tensor by
            this factor. For instance, if the first thing you wish to do with a float16 output tensor is upcast
            to float32, a value of 3 here would (attempt to) make sure the output layer always ends up on a
            device where there is enough space for that.

        :param progressbar:
            Show rich progressbar while loading

        :param callback:
            If provided, called with (current_module, num_modules) for every module loaded. Don't specify a
            callback function when using the

        :param generator:
            Always true when using the _gen function directly

        :param tp_dev_limits:
            (optional, TP only) Dictionary of module categories and max parallelism for each. Categories are
            "mlp", "attn", "moe", "linear" (i.e. output layer). Example:
            tp_dev_limits = {
                "attn": 2,  # Each attn layer uses at most two devices for tensor parallelism
                "moe": 3,  # etc.
            }

        :param tp_backend:
            str, either "nccl" (default) or "native"

        :param verbose:
            bool, more info while loading including full TP split

        :param max_batch_size:
            Max batch size to account for when loading in autosplit mode (default: 1)

        :param tp_options:
            dict of optional values:
                "moe_tensor_split": bool - use tensor split rather than expert parallelism for MoE layers

        :param autosplit_no_forward:
            For debug purposes, skip reference forward pass during autosplit load.

        :param hybrid_pp_tp:
            Load in hybrid pipeline+tensor-parallel mode: a TP2 "fast pair" runs the first ``hybrid_tp_layers``
            inner transformer layers (plus the embedding) tensor-parallel, and the remaining layers overflow onto
            the other devices via the proven layer-split path. The full hidden state is handed off at the boundary.
            Requires ``tensor_p``-style options (``tp_options``, ``tp_backend``, etc.) and ``hybrid_tp_pair`` /
            ``hybrid_tp_layers``.

        :param hybrid_tp_pair:
            List of two CUDA device ordinals that form the TP2 fast pair, e.g. ``[0, 3]``.

        :param hybrid_tp_layers:
            Number of inner transformer layers to place in the TP2 region. The rest (plus final norm + lm_head)
            overflow to the remaining active devices via layer-split.

        :param segment_topology_yaml:
            Path to a YAML file describing a segmented pipeline+tensor-parallel topology: an arbitrary interleaving
            of whole-layer (``ls``) segments and tensor-parallel-layer (``tp``) segments, each a contiguous inner
            layer range on a disjoint device set. See HANDOVER_SEGMENTED_PP_TP_TOPOLOGY.md. Overrides hybrid_pp_tp.
        """

        free_mem()

        assert not (bool(reserve_per_device) and bool(use_per_device)), \
            "Cannot specify both memory usage and memory reserve."

        assert max_chunk_size >= 1, "max_chunk_size must be positive"
        assert max_output_size >= 1, "max_output_size must be positive"
        assert max_output_factor >= 1, "max_output_factor must be positive"

        # Load to single device
        if device is not None:
            assert not bool(reserve_per_device) and not bool(use_per_device), \
                "Cannot specify reserve_per_device or use_per_device when loading to single device."
            assert not tensor_p, \
                "Cannot use tensor_p when loading to single device."
            self._load_single(progressbar, device, self.config, self.modules, verbose)

        # Use/reserve
        else:
            rpd = reserve_per_device is not None
            upd = use_per_device is not None
            assert not (rpd and upd), \
                "Cannot specify both reserve_per_device or use_per_device."
            num_devices = torch.cuda.device_count()

            if not upd:
                if reserve_per_device is None:
                    reserve_per_device = [0.5] * num_devices
                elif any(isinstance(reserve_per_device, t) for t in [float, int]):
                    reserve_per_device = [reserve_per_device] * num_devices
                elif not isinstance(reserve_per_device, list):
                    raise ValueError("reserve_per_device must be float or list[float]")
                while len(reserve_per_device) < num_devices:
                    reserve_per_device.append(0.5)
                reserve_per_device = [int(x * 1024**3) for x in reserve_per_device]
                active_devices = [
                    i for i in range(num_devices)
                    if i >= len(reserve_per_device) or reserve_per_device[i] >= 0
                ]

            if upd:
                if any(isinstance(use_per_device, t) for t in [float, int]):
                    use_per_device = [use_per_device] * num_devices
                elif not isinstance(use_per_device, list):
                    raise ValueError("use_per_device must be float or list[float]")
                use_per_device = [int(x * 1024**3) for x in use_per_device]
                active_devices = [
                    i for i, x in enumerate(use_per_device)
                    if x > 0
                ]

            # Split load
            if not tensor_p:
                yield from self._load_autosplit(
                    progressbar,
                    reserve_per_device,
                    use_per_device,
                    active_devices,
                    max_chunk_size,
                    max_output_size,
                    max_output_factor,
                    callback,
                    generator,
                    self.config,
                    self.modules,
                    verbose,
                    max_batch_size,
                    self.cache_weakrefs,
                    autosplit_no_forward,
                )
                self.output_device = self.modules[-1].device

            # Tensor-P load:
            else:
                if not self.caps.get("supports_tp"):
                    raise NotImplementedError(f"Tensor-parallel is not currently implemented for {self.config.architecture}")
                if self.config.layer_map:
                    raise NotImplementedError(f"Tensor-parallel is not currently implemented for relayered models.")

                if tp_output_device is None:
                    tp_output_device = active_devices[0]
                else:
                    assert torch.device(tp_output_device).index in active_devices, \
                        "Output device must be part of split."

                if tp_options is None:
                    tp_options = {}

                if hybrid_pp_tp:
                    yield from self._load_hybrid(
                        progressbar,
                        reserve_per_device,
                        use_per_device,
                        active_devices,
                        max_chunk_size,
                        max_output_size,
                        max_output_factor,
                        callback,
                        generator,
                        tp_output_device,
                        tp_dev_limits,
                        tp_backend,
                        verbose,
                        tp_options,
                        max_batch_size,
                        autosplit_no_forward,
                        hybrid_tp_pair,
                        hybrid_tp_layers,
                    )
                    free_mem()
                    g_tensor_cache.drop_all()
                    return

                if segment_topology_yaml:
                    yield from self._load_segmented(
                        segment_topology_yaml,
                        progressbar,
                        reserve_per_device,
                        use_per_device,
                        active_devices,
                        max_chunk_size,
                        max_output_size,
                        max_output_factor,
                        callback,
                        generator,
                        verbose,
                        max_batch_size,
                        autosplit_no_forward,
                    )
                    free_mem()
                    g_tensor_cache.drop_all()
                    return

                yield from self._load_tp(
                    progressbar,
                    reserve_per_device,
                    use_per_device,
                    active_devices,
                    max_chunk_size,
                    max_output_size,
                    max_output_factor,
                    callback,
                    generator,
                    tp_output_device,
                    self.config,
                    self.modules,
                    tp_dev_limits,
                    tp_backend,
                    verbose,
                    tp_options,
                )
                self.output_device = tp_output_device

        free_mem()

        # Release all global shared tensors (refs still held by modules until model is unloaded)
        g_tensor_cache.drop_all()


    @torch.inference_mode
    def load(self, *args, **kwargs):
        """
        Load as a regular function, see arguments for load_gen().
        """

        kwargs["generator"] = False
        f = self.load_gen(*args, **kwargs)
        for _ in f: pass


    def _load_hybrid(
        self,
        progressbar: bool,
        reserve_per_device: list[int] | None,
        use_per_device: list[int] | None,
        active_devices: list[int],
        max_chunk_size: int,
        max_output_size: int,
        max_output_factor: int,
        callback: Callable[[int, int], None] | None,
        generator: bool,
        tp_output_device,
        tp_dev_limits: dict | None,
        tp_backend: str,
        verbose: bool,
        tp_options: dict,
        max_batch_size: int,
        autosplit_no_forward: bool,
        hybrid_tp_pair: list[int],
        hybrid_tp_layers: int,
    ):
        """
        Hybrid pipeline + tensor-parallel load.

        The first ``hybrid_tp_layers`` inner transformer layers (plus the embedding) are loaded tensor-parallel on
        the two-device fast pair via the existing ``_load_tp`` path; the remaining layers (plus final norm and
        lm_head) overflow onto the other active devices via the existing layer-split ``_load_autosplit`` path.

        Correctness holds by construction: the TP2 pair jointly owns each complete layer in the TP region (2-way
        reduce), while each overflow layer is a whole module on one device (no reduce). The boundary is a plain
        full-hidden-state handoff (``prepare_for_device`` -> ``tensor.to(device)``), identical to what layer-split
        already does between adjacent devices.
        """
        first_block = self.first_block_idx if self.first_block_idx is not None else 0
        split_idx = first_block + hybrid_tp_layers
        assert hybrid_tp_layers >= 1, "hybrid_tp_layers must be >= 1"
        assert split_idx < len(self.modules), \
            "hybrid_tp_layers leaves nothing in the overflow region; use plain tensor_p instead"
        assert len(hybrid_tp_pair) == 2, "hybrid_tp_pair must specify exactly two devices"
        for d in hybrid_tp_pair:
            assert d in active_devices, f"hybrid_tp_pair device {d} is not an active device"

        tp_modules = self.modules[:split_idx]
        ls_modules = self.modules[split_idx:]
        overflow_devices = [d for d in active_devices if d not in hybrid_tp_pair]
        assert overflow_devices, \
            "Hybrid PP+TP requires at least one overflow device outside the TP pair"

        if tp_output_device is None:
            tp_output_device = hybrid_tp_pair[0]
        else:
            tp_output_device = torch.device(tp_output_device).index
        assert tp_output_device in hybrid_tp_pair, \
            "tp_output_device must be one of the hybrid TP pair devices"

        print(
            f"[hybrid_pp_tp] TP region: {len(tp_modules)} modules on pair {hybrid_tp_pair} "
            f"(first {hybrid_tp_layers} inner layers); overflow: {len(ls_modules)} modules on {overflow_devices}",
            flush = True,
        )

        # --- TP region on the fast pair (do not close stc; overflow still needs it) ---
        yield from self._load_tp(
            progressbar,
            reserve_per_device,
            use_per_device,
            list(hybrid_tp_pair),
            max_chunk_size,
            max_output_size,
            max_output_factor,
            callback,
            generator,
            tp_output_device,
            self.config,
            tp_modules,
            tp_dev_limits,
            tp_backend,
            verbose,
            tp_options,
            close_stc = False,
        )
        # _load_tp sets self.loaded_tp = True and self.active_devices = (reordered) pair
        tp_active_devices = list(self.active_devices)

        # --- Overflow region (layer-split style) on the remaining devices ---
        # The overflow starts at an inner transformer layer, whose input is the float residual stream, so feed the
        # autosplit load a hidden-state-shaped dummy state instead of the default token-id state.
        initial_dummy_shape = (1, max_chunk_size, self.config.hidden_size)
        initial_dummy_dtype = torch.float
        yield from self._load_autosplit(
            progressbar,
            reserve_per_device,
            use_per_device,
            overflow_devices,
            max_chunk_size,
            max_output_size,
            max_output_factor,
            callback,
            generator,
            self.config,
            ls_modules,
            verbose,
            max_batch_size,
            self.cache_weakrefs,
            autosplit_no_forward,
            initial_dummy_shape,
            initial_dummy_dtype,
        )
        # _load_autosplit overwrote self.active_devices with the overflow devices; restore the pair for forward_tp.
        self.active_devices = tp_active_devices

        # --- boundary bookkeeping ---
        self.hybrid_boundary = split_idx
        self.tp_modules = tp_modules
        self.fwd_modules_ls = [entry for entry in self.fwd_modules if entry[2] >= split_idx]
        # Regional last KV module within the TP region. Informational: the TP region always runs as a full forward
        # (see forward_hybrid/prefill_hybrid) so this index is not used to trigger an early return.
        self.hybrid_last_tp_kv_idx = None
        for i in range(len(tp_modules) - 1, -1, -1):
            if tp_modules[i].all_cache_modules():
                self.hybrid_last_tp_kv_idx = i
                break
        self.loaded_hybrid = True
        self.output_device = self.modules[-1].device

        print(
            f"[hybrid_pp_tp] loaded. boundary={split_idx} tp_output_device={tp_output_device} "
            f"output_device={self.output_device}",
            flush = True,
        )

        if 'yield' in locals():
            yield


    # Params keys that the TP region (prepare_inputs_for_tp + the in-process output-device pseudo-worker) rewrites
    # in place. The hybrid snapshots them around the TP forward so the layer-split overflow pass sees the originals.
    _hybrid_ls_param_keys = (
        "cache", "block_table", "cache_seqlens", "positions", "position_ids", "indexed_embeddings",
    )

    def _forward_tp_region(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """
        Run the TP region as a full forward and return the boundary hidden state on the TP output device.

        Used for BOTH decode (forward) and prompt (prefill): attention writes K/V cache based on the sequence
        length, not on the block-level prefill flag, so running every TP layer fully still populates the cache and
        produces the correct full residual state at the boundary (including the last TP block's MLP).
        """
        saved = {k: params[k] for k in self._hybrid_ls_param_keys if k in params}
        y = self.forward_tp(
            x, params, self.hybrid_last_tp_kv_idx, self.tp_modules, return_hidden = True,
        )
        params.update(saved)
        return y


    def forward_hybrid(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        # --- TP region: layers [0, boundary) on the fast pair ---
        y = self._forward_tp_region(x, params)
        # --- overflow region: layers [boundary, N) layer-split style ---
        y = self.forward_ls(y, params, fwd_modules = self.fwd_modules_ls)
        return y


    def prefill_hybrid(self, x: torch.Tensor, params: dict | None = None):
        # --- TP region: run fully (writes its K/V caches) and return the boundary hidden state ---
        y = self._forward_tp_region(x, params)
        # --- overflow region: prefill, stopping at the global last KV module (which lives in the overflow region) ---
        self.prefill_ls(y, params, fwd_modules = self.fwd_modules_ls)
        return None


    def get_load_metrics(self):
        return self.config.stc.get_metrics()


    def get_layout_tree(self, pre_indent: int) -> str:
        def get_branch(module, b_indent) -> str:
            nonlocal pre_indent
            lines = [get_branch(m, b_indent + 4) for m in module.modules]
            dedup_lines = []
            count = 1
            for i in range(len(lines)):
                if i < len(lines) - 1 and lines[i] == lines[i + 1]:
                    count += 1
                else:
                    pref = ""
                    if count > 1:
                        pref = f"[{count}x] "
                        count = 1
                    dedup_lines.append(lines[i].replace("[]", pref))
            r = " " * (pre_indent + b_indent) + " - []" + module.get_name() + "\n"
            r += "".join(dedup_lines)
            return r

        def compact_rle(s: list[str]) -> list[tuple[int, list[str]]]:
            n = len(s)
            if n == 0:
                return []
            dp = [(0, None)] + [(float('inf'), None)] * n
            for i in range(1, n + 1):
                for j in range(i - 1, -1, -1):
                    seg = s[j:i]
                    seg_len = len(seg)
                    p = _smallest_period(seg)
                    if p is not None:
                        k = seg_len // p
                        cost = dp[j][0] + p
                        if cost < dp[i][0]:
                            dp[i] = (cost, (j, k, s[j:j + p]))
            result = []
            pos = n
            while pos > 0:
                _, (j, k, pattern) = dp[pos]
                result.append((k, pattern))
                pos = j
            result.reverse()
            return result

        def _smallest_period(seg: list[str]) -> int | None:
            n = len(seg)
            for p in range(1, n + 1):
                if n % p == 0 and all(seg[i] == seg[i % p] for i in range(p, n)):
                    return p
            return None

        br = get_branch(self, 0).replace("[]", "").rstrip()
        br = br.split("\n")
        cbr = compact_rle(br)
        br = []
        for num, span in cbr:
            if num == 1:
                br += span
            else:
                br += [" " * span[0].index("- ") + f"- [{num}x]"]
                br += ["    " + s for s in span]

        return "\n".join(br)


    def get_storage_info(self):
        from ..modules import Linear
        def get_tensor_size(tensors):
            return 8 * sum(t.element_size() * t.numel() for t in tensors.values())
        sum_bits = 0
        sum_numel = 0
        head_bpw = 0
        head_numel = 0
        for module in self:
            if module.key.endswith("lm_head"):
                if module.device is not None:
                    head_bpw = get_tensor_size(module.get_tensors()) / module.weights_numel()
                else:
                    head_bpw = sum(self.config.stc.get_tensor_sizes(module.key)) / module.weights_numel() * 8
                head_numel = module.weights_numel()
            elif isinstance(module, Linear):
                if module.device is not None:
                    sum_bits += get_tensor_size(module.get_tensors())
                else:
                    sum_bits += sum(self.config.stc.get_tensor_sizes(module.key)) * 8
                sum_numel += module.weights_numel()
        vram_bits = head_numel * head_bpw + sum_bits
        return sum_bits / sum_numel, head_bpw, vram_bits


    def get_name(self):
        return self.__class__.__name__


    @staticmethod
    def get_additional_compiled_tensors(config: Config):
        return {}


    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        """
        Convenience function for formatting a single chat request with the default template associated with the
        model's architecture, to simplify example and test scripts. Doesn't consider the model's actual Jinja template.
        """
        raise NotImplementedError()


    def batch_recurrent_states(self):
        raise NotImplementedError()


    def check_compat(self):
        """
        Decide if any model-specific requirements are met when creating Model
        """
        pass
