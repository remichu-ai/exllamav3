from __future__ import annotations
from typing import Callable
import torch
import time
import os

from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
from ..util.memory import (
    set_memory_fraction_reserve,
    set_memory_fraction_use,
    unset_memory_fraction,
    free_mem,
)
from ..util.progress import ProgressBar
from ..util.cuda_xfer import should_cpu_bounce_cuda_pair
from .config import Config
from abc import ABC, abstractmethod


class Model_LSMixin(ABC):

    def __init__(self):
        pass


    @abstractmethod
    def get_layer_instances(self, layer_idx) -> tuple:
        ...


    def _load_single(
        self,
        progressbar: bool,
        device: torch.device,
        config: Config,
        modules: list,
        verbose: bool
    ):
        with ProgressBar(f"Loading" if progressbar else None, len(modules)) as progress:
            for idx, module in enumerate(modules):
                defer = module.can_defer_load()
                if defer:
                    config.stc.begin_deferred_load()
                module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                if defer:
                    config.stc.end_deferred_load()
                progress.update(idx + 1)


    def default_load_shape_dtype(self, chunk_size):
        return (1, chunk_size), torch.long


    def default_load_params(self, chunk_size):
        return {"input_ids": torch.zeros((1, chunk_size), dtype = torch.long)}


    def _load_autosplit(
        self,
        progressbar: bool,
        reserve_per_device: list[int] | None,
        use_per_device: list[int] | None,
        active_devices: list[int],
        max_chunk_size: int,
        max_output_size: int,
        max_output_factor: int,
        callback_sync: Callable[[int, int], None],
        generator: bool,
        config: Config,
        modules: list,
        verbose: bool,
        max_batch_size: int,
        cache_weakrefs: dict,
        autosplit_no_forward: bool,
        initial_dummy_shape: tuple | None = None,
        initial_dummy_dtype: torch.dtype | None = None,
        close_stc: bool = True,
    ):
        current_device_i = 0
        if initial_dummy_shape is not None:
            backup_shape, backup_dtype = initial_dummy_shape, initial_dummy_dtype
        else:
            backup_shape, backup_dtype = self.default_load_shape_dtype(max_chunk_size)
        dummy_state = None
        prev_load_device = None
        touched_devices = []
        params = self.default_load_params(max_chunk_size)

        # Simulate cached/recurrent path while loading with cache
        cl = [m for m in self if m.caps.get("kv_cache")]
        if cl:
            c0 = cl[0].cache_layers[0] if len(cl[0].cache_layers) else None
            if c0:
                cache = cache_weakrefs[c0.cache_id]()
                params.update({
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "past_len": 0,
                    "batch_shape": (1, max_chunk_size),
                })
                prepare_for_attn(torch.zeros((1, max_chunk_size), dtype = torch.long), params)
                rl = [m for m in self if m.caps.get("recurrent_cache")]
                if rl:
                    prepare_for_recurrence(None, params, self)

        recurrent_states = params.get("recurrent_states")

        with ProgressBar(f"Loading (LS)" if progressbar else None, len(modules)) as progress:

            for idx, module in enumerate(modules):

                if callback_sync: callback_sync(idx, len(modules))
                if generator: yield idx, len(modules)

                # Narrow state to max_output_size for logit output layer
                is_logits_layer = module.caps.get("logits_output")
                if is_logits_layer and not autosplit_no_forward:
                    b, c, d = backup_shape
                    backup_shape = (b, min(max_output_size, c), d)
                    if dummy_state is not None:
                        dummy_state = dummy_state[:, :max_output_size, :]

                while True:
                    try:
                        # Select device
                        load_device = torch.device("cpu") if module.caps.get("prefer_cpu") else \
                            torch.device(active_devices[current_device_i])
                        x_device = torch.device("cpu") if module.caps.get("prefer_cpu") or module.caps.get("x_cpu") else \
                            torch.device(active_devices[current_device_i])

                        if verbose:
                            module_name = module.get_name() if hasattr(module, "get_name") else module.__class__.__name__
                            if load_device != torch.device("cpu"):
                                try:
                                    free, total = torch.cuda.mem_get_info(load_device)
                                    mem_info = f" free={free / 1024**3:.2f}GiB total={total / 1024**3:.2f}GiB"
                                except Exception as mem_e:
                                    mem_info = f" mem_info_failed={mem_e}"
                            else:
                                mem_info = ""
                            print(
                                f"[autosplit] try idx={idx}/{len(modules)} "
                                f"module={module_name} load_device={load_device} "
                                f"x_device={x_device}{mem_info}",
                                flush=True,
                            )

                        # Set VRAM limit if new device
                        if load_device != torch.device("cpu") and load_device != prev_load_device:
                            prev_load_device = load_device
                            i = active_devices[current_device_i]
                            touched_devices.append(i)
                            i = active_devices[current_device_i]
                            if reserve_per_device is not None:
                                set_memory_fraction_reserve(reserve_per_device[i], i)
                            elif use_per_device is not None:
                                set_memory_fraction_use(use_per_device[i], i)
                            else:
                                raise RuntimeError("Logic error")

                        # (Re)create or backup hidden state (metadata)
                        if dummy_state is None:
                            dummy_state = torch.zeros(backup_shape, dtype = backup_dtype, device = x_device)
                        else:
                            backup_shape = dummy_state.shape
                            backup_dtype = dummy_state.dtype

                        # Load module
                        defer = module.can_defer_load()
                        if defer:
                            config.stc.begin_deferred_load()
                        module.load(load_device, max_chunk_size = max_chunk_size)
                        if defer:
                            config.stc.end_deferred_load()

                        # Account for cache quant temporary tensors
                        qcache_overhead = []
                        for cm in module.all_cache_modules():
                            for cl in cm.cache_layers:
                                qcache_overhead.append(cl.get_kv_alloc_placeholder())

                        # Forward dummy state through module
                        if self.caps.get("autosplit_load_fwd", True) and not autosplit_no_forward:
                            dummy_state = module.prepare_for_device(dummy_state, params)
                            dummy_state = module.forward(dummy_state, params)

                        # Account for max_output_factor after last layer
                        extra_dummy_out_states = None
                        if is_logits_layer:
                            extra_dummy_out_states = [
                                torch.empty_like(dummy_state)
                                for _ in range(max_output_factor - 1)
                            ]

                        # Dereference extra dummy tensors
                        extra_dummy_out_states = None
                        qcache_overhead = None

                        # We're good
                        fail = False
                        progress.update(idx + 1)

                    # We're not good
                    except Exception as e:
                        config.stc.abort_deferred_load()
                        if e.__class__.__name__ == "OutOfMemoryError" or \
                            "CUDA out of memory" in str(e) or \
                            "HIP out of memory" in str(e):
                            # Exception object will hold references to tensors so we can't free them here
                            fail = True
                            if verbose:
                                module_name = module.get_name() if hasattr(module, "get_name") else module.__class__.__name__
                                print(
                                    f"[autosplit] OOM idx={idx}/{len(modules)} "
                                    f"module={module_name} device={load_device}: {e}",
                                    flush=True,
                                )
                        else:
                            raise

                    # Module failed to load with an OoM error, so advance to the next device if possible
                    if fail:
                        module.unload()
                        dummy_state = None
                        if "recurrent_states" in params:
                            for rs in params["recurrent_states"]:
                                rs.reset()

                        free_mem()
                        if verbose:
                            module_name = module.get_name() if hasattr(module, "get_name") else module.__class__.__name__
                            print(
                                f"[autosplit] move idx={idx}/{len(modules)} "
                                f"module={module_name} from_device={load_device} "
                                f"to_device_index={current_device_i + 1}",
                                flush=True,
                            )
                        current_device_i += 1
                        if current_device_i >= len(active_devices):
                            module_name = module.get_name() if hasattr(module, "get_name") else module.__class__.__name__
                            raise RuntimeError(
                                f"Insufficient VRAM in split for model and cache at "
                                f"idx={idx}/{len(modules)} module={module_name}"
                            )
                        continue

                    # On to next module
                    break

            if callback_sync: callback_sync(len(modules), len(modules))
            if generator: yield len(modules), len(modules)

            dummy_state = None
            unset_memory_fraction(touched_devices)

        if recurrent_states is not None:
            for rs in recurrent_states:
                rs.free()

        if close_stc:
            config.stc.close()
        self.active_devices = active_devices

        # Python will not run anything in an async function without at least one yield statement
        if 'yield' in locals():
            yield


    def prefill_ls(
        self,
        x: torch.Tensor,
        params: dict,
        fwd_modules: list | None = None,
    ):
        if fwd_modules is None:
            fwd_modules = self.fwd_modules
        for module, instance, idx in fwd_modules:
            params["layer_instance"] = instance
            pf = (idx, instance) == self.last_kv_module_idx_instance
            params["prefill"] = pf
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
            if pf:
                break
        del params["prefill"]
        return None


    def should_profile_minimax_m3_decode(self, params: dict, x: torch.Tensor) -> bool:
        profile = params.get("minimax_m3_decode_profile", False)
        return x.shape[1] == 1 and bool(profile)


    def profile_minimax_m3_decode_wall(self, params: dict, name: str, module_idx: int, x: torch.Tensor, fn):
        if not self.should_profile_minimax_m3_decode(params, x):
            return fn()

        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        start = time.perf_counter()
        result = fn()
        if isinstance(result, torch.Tensor) and result.is_cuda:
            torch.cuda.synchronize(result.device)
        elapsed_ms = 1000.0 * (time.perf_counter() - start)

        stats = params.setdefault("_minimax_m3_decode_profile_stats", {})
        phase = stats.setdefault(name, {"ms": 0.0, "count": 0, "max_ms": 0.0, "layers": {}})
        phase["ms"] += elapsed_ms
        phase["count"] += 1
        phase["max_ms"] = max(phase["max_ms"], elapsed_ms)
        layer_key = str(module_idx)
        layer = phase["layers"].setdefault(layer_key, {"ms": 0.0, "count": 0, "max_ms": 0.0})
        layer["ms"] += elapsed_ms
        layer["count"] += 1
        layer["max_ms"] = max(layer["max_ms"], elapsed_ms)
        return result


    def forward_ls(
        self,
        x: torch.Tensor,
        params: dict,
        fwd_modules: list | None = None,
    ):
        oracle_decode = x.ndim >= 2 and x.shape[1] == 1
        if fwd_modules is None:
            fwd_modules = self.fwd_modules
        # Per-segment CUDA-graph decode (GLM_DECODE_SEGMENT_GRAPH=1): capture the
        # inner transformer-layer loop as a single graph for steady-state decode
        # (seqlen==1). Falls through to the eager path for prefill, the first
        # decode token, or when the flag is off. See _forward_ls_graphed.
        # Note: GLM_MLA_DECODE_GRAPH=1 separately enables the MLA attention
        # bucketing (padded latent read + T-mask); the two flags are independent
        # so the bucketing can be validated without the graph and vice versa.
        # Target-verify segment graph: capture the seqlen>1 TB-loop as a single
        # graph for repeated MTP verify windows. Gated on GLM_MTP_TV_GRAPH=1 and
        # the target_verify forward mode. Reuses the _prefill_graph_active MLA
        # device-scalar protocol for graph-safe latent/indexer writes.
        #
        # Sparse target-verify graphing is still experimental. It is allowed
        # only with the repaired fixed-width Torch-topk path; the old custom
        # top-k replay is retained solely behind its explicit unsafe diagnostic.
        tv_verify_mode = (
            params.get("glm_forward_mode") == "target_verify"
            or bool(params.get("glm_target_verify", False))
        )
        tv_graph_allowed = True
        tv_graph_sparse = False
        tv_graph_env = os.environ.get("GLM_MTP_TV_GRAPH", "0") != "0"
        if tv_graph_env and tv_verify_mode and x.shape[1] > 1:
            from ..modules.mla import _glm_dsa_gather_min_ctx, _cache_seqlen_host
            cs_tv = _cache_seqlen_host(params)
            tv_graph_sparse = (cs_tv + x.shape[1]) >= _glm_dsa_gather_min_ctx()
            sparse_graph_allowed = (
                os.environ.get("GLM_MTP_TV_GRAPH_SPARSE", "0") != "0"
                and (
                    os.environ.get("GLM_MTP_TV_GRAPH_SPLIT", "0") != "0"
                    or
                    (
                        os.environ.get("GLM_MTP_TV_TOPK_CAPTURE_TORCH", "0") != "0"
                        and os.environ.get("GLM_IDX_TOPK_CAPTURE_TORCH", "0") != "0"
                    )
                    or os.environ.get("GLM_MTP_TV_GRAPH_SPARSE_UNSAFE_TOPK", "0") != "0"
                )
            )
            tv_graph_allowed = (
                not tv_graph_sparse
                or sparse_graph_allowed
            )
        tv_graph_requested = (
            tv_graph_env
            and tv_verify_mode
            and x.shape[1] > 1
            and tv_graph_allowed
        )
        full_segment_verify_requested = (
            os.environ.get("GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH", "0") != "0"
            and tv_verify_mode
            and x.shape[1] == 4
        )
        if (
            os.environ.get("GLM_MTP_TV_GRAPH_DEBUG", "0") != "0"
            and tv_graph_env
            and tv_verify_mode
            and x.shape[1] > 1
        ):
            counts = getattr(self, "_tv_graph_debug_counts", None)
            if counts is None:
                counts = {}
                self._tv_graph_debug_counts = counts
            counts["requested"] = counts.get("requested", 0) + 1
            if tv_graph_requested:
                counts["selected"] = counts.get("selected", 0) + 1
                if tv_graph_sparse:
                    counts["selected_sparse"] = counts.get("selected_sparse", 0) + 1
            elif tv_graph_sparse:
                counts["blocked_sparse"] = counts.get("blocked_sparse", 0) + 1
                if (
                    os.environ.get("GLM_MTP_TV_GRAPH_SPARSE", "0") != "0"
                    and not (
                        os.environ.get("GLM_MTP_TV_GRAPH_SPLIT", "0") != "0"
                        or
                        os.environ.get("GLM_MTP_TV_TOPK_CAPTURE_TORCH", "0") != "0"
                        and os.environ.get("GLM_IDX_TOPK_CAPTURE_TORCH", "0") != "0"
                    )
                ):
                    counts["blocked_sparse_topk"] = counts.get("blocked_sparse_topk", 0) + 1
        if full_segment_verify_requested:
            return self._forward_ls_graphed(x, params, fwd_modules)
        if tv_graph_requested:
            return self._forward_ls_tv_graphed(x, params, fwd_modules)
        concurrent_graph_requested = (
            os.environ.get("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "0") == "1"
            and params.get("glm_concurrent_segment_graph", False)
            and x.ndim == 3
            and x.shape[0] > 1
        )
        if (
            os.environ.get("GLM_DECODE_SEGMENT_GRAPH", "0") != "0"
            and x.shape[1] == 1
            and not self.should_profile_minimax_m3_decode(params, x)
            and not params.get("disable_decode_segment_graph", False)
            and (x.shape[0] == 1 or concurrent_graph_requested)
            and (
                id(fwd_modules) == id(self.fwd_modules)  # default (whole-model) module list
                # Segmented topologies pass per-segment subset lists
                # (model_segmented.py seg.fwd_modules, built once at load). The
                # graph cache is keyed per device and each device lives in
                # exactly one LS segment, so per-segment lists cannot collide.
                # Production default; explicit =0 is the rollback switch.
                or os.environ.get("GLM_DECODE_SEGMENT_GRAPH_SEGMENTED", "1") != "0"
            )
        ):
            return self._forward_ls_graphed(x, params, fwd_modules)
        for module, instance, idx in fwd_modules:
            params["layer_instance"] = instance
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                x = x[..., -num:, :].contiguous()
            profile_decode = self.should_profile_minimax_m3_decode(params, x)
            if profile_decode:
                x = self.profile_minimax_m3_decode_wall(
                    params,
                    "model_prepare",
                    idx,
                    x,
                    lambda: module.prepare_for_device(x, params),
                )
                x = self.profile_minimax_m3_decode_wall(
                    params,
                    "model_forward",
                    idx,
                    x,
                    lambda: module.forward(x, params),
                )
            else:
                x = module.prepare_for_device(x, params)
                x = module.forward(x, params)
        if oracle_decode:
            self._capture_glm_idx_topk_oracle(fwd_modules, params, "eager")
        return x

    # ------------------------------------------------------------------
    # Per-segment CUDA-graph decode (GLM_MLA_DECODE_GRAPH=1)
    # ------------------------------------------------------------------

    def _forward_ls_graphed(self, x: torch.Tensor, params: dict, fwd_modules: list):
        """Graph-capture the inner transformer-layer loop of one ls segment for
        steady-state decode (seqlen==1). Prolog (Embedding) and epilog (norm +
        lm_head) modules run eagerly; only the contiguous run of TransformerBlock
        modules is graphed. Inter-segment copies stay eager (each forward_ls call
        is one segment).

        Per-token-varying input (the hidden state x) lives at a fixed address
        (_ls_graph_static_x); copy x in before replay. The output is a static
        tensor owned by the graph. The T-dependent attention is handled inside
        MLA via length-bucketing + a device-side T scalar (see mla.py
        _decode_graph_latent)."""
        from ..modules.transformer import TransformerBlock

        # Preserve the caller's original position source across all LS graphs.
        # Each graph replaces params["positions"] with device-local static
        # storage; a later segment must not use that earlier device tensor as
        # its source.
        old_positions = params.get("positions", None)
        had_positions = "positions" in params
        old_position_ids = params.get("position_ids", None)
        had_position_ids = "position_ids" in params
        old_position_source = params.get("_ls_graph_positions_source", None)
        had_position_source = "_ls_graph_positions_source" in params
        old_position_ids_source = params.get("_ls_graph_position_ids_source", None)
        had_position_ids_source = "_ls_graph_position_ids_source" in params
        old_block_table = params.get("_segment_graph_block_table_long", None)
        had_block_table = "_segment_graph_block_table_long" in params
        position_source = params.get("positions", None)
        if position_source is None:
            position_source = params.get("cache_seqlens", None)
        params["_ls_graph_positions_source"] = position_source
        graph_rows = x.shape[1] if x.ndim >= 2 else 1
        if graph_rows > 1:
            params["_ls_graph_position_ids_source"] = params.get(
                "glm_verify_positions", None
            )

        # Walk the full module list and graph only contiguous TransformerBlock
        # runs that live on the same CUDA device. Exact-placement layer-split
        # runs can pass the whole model's fwd_modules here; a single CUDA graph
        # cannot capture work that crosses cuda:0 -> cuda:1, etc.
        n = len(fwd_modules)
        i = 0
        eager_devs_env = os.environ.get("GLM_DECODE_SEGMENT_GRAPH_EAGER_DEVS", "")
        eager_devs = set()
        for item in eager_devs_env.split(","):
            item = item.strip()
            if item:
                eager_devs.add(int(item))
        while i < n:
            mod, inst, idx = fwd_modules[i]
            if not isinstance(mod, TransformerBlock):
                params["layer_instance"] = inst
                x = mod.prepare_for_device(x, params)
                x = mod.forward(x, params)
                i += 1
                continue

            first_tb = i
            dev = mod.device
            last_tb = i
            while last_tb + 1 < n:
                next_mod = fwd_modules[last_tb + 1][0]
                if not isinstance(next_mod, TransformerBlock) or next_mod.device != dev:
                    break
                last_tb += 1

            if x.device != dev:
                x = self._forward_ls_transfer_hidden(x, dev)
            if dev.index in eager_devs:
                x = self._forward_ls_eager_group(x, params, fwd_modules, first_tb, last_tb)
                capture_kind = "segment_eager"
            else:
                x = self._forward_ls_graph_core(x, params, fwd_modules, first_tb, last_tb, dev)
                capture_kind = "segment_graph"
            self._capture_glm_idx_topk_oracle(
                fwd_modules[first_tb : last_tb + 1], params, capture_kind
            )
            i = last_tb + 1

        if had_position_source:
            params["_ls_graph_positions_source"] = old_position_source
        else:
            params.pop("_ls_graph_positions_source", None)
        if had_position_ids_source:
            params["_ls_graph_position_ids_source"] = old_position_ids_source
        else:
            params.pop("_ls_graph_position_ids_source", None)
        if had_positions:
            params["positions"] = old_positions
        else:
            params.pop("positions", None)
        if had_position_ids:
            params["position_ids"] = old_position_ids
        else:
            params.pop("position_ids", None)
        if had_block_table:
            params["_segment_graph_block_table_long"] = old_block_table
        else:
            params.pop("_segment_graph_block_table_long", None)
        return x

    @staticmethod
    def _capture_glm_idx_topk_oracle(fwd_modules, params, capture_kind):
        if not os.environ.get("GLM_IDX_TOPK_ORACLE_DIR"):
            return 0
        from ..modules.mla import _cache_seqlen_host
        from ..util.glm_idx_topk_oracle import capture_glm_idx_topk_oracle

        return capture_glm_idx_topk_oracle(
            fwd_modules,
            token_position=_cache_seqlen_host(params),
            capture_kind=capture_kind,
        )

    def _forward_ls_eager_group(self, x, params, fwd_modules, first_tb, last_tb):
        """Run one same-device TransformerBlock group without segment graphing."""
        from ..modules.mla import MLA, _cache_seqlen_host

        dev = torch.device(fwd_modules[first_tb][0].device)
        disable_env = os.environ.get(
            "GLM_DECODE_SEGMENT_GRAPH_EAGER_DISABLE_BC_DEVS", ""
        )
        disable_devs = {
            int(item.strip()) for item in disable_env.split(",") if item.strip()
        }
        disable_bc = dev.index in disable_devs
        old_disable_bc = params.get("disable_gated_mlp_bc", None)
        old_env_bc = os.environ.get("EXL_BSM_DISABLE_BC", None)
        debug_replays = params.get("_ls_graph_debug_replays")
        trace_layers = params.get("_ls_graph_debug_stage_layers")
        debug_stages = []
        debug_input = None
        if debug_replays is not None and trace_layers:
            debug_input = x.detach().float().cpu().clone()
            params["_ls_graph_debug_stage_refs"] = debug_stages
            params["_ls_graph_debug_allow_eager_trace"] = True
        if disable_bc:
            params["disable_gated_mlp_bc"] = True
            os.environ["EXL_BSM_DISABLE_BC"] = "1"
        try:
            for i in range(first_tb, last_tb + 1):
                module, instance, _idx = fwd_modules[i]
                params["layer_instance"] = instance
                x = module.prepare_for_device(x, params)
                x = module.forward(x, params)
        finally:
            params.pop("_ls_graph_debug_stage_refs", None)
            params.pop("_ls_graph_debug_allow_eager_trace", None)
            if disable_bc:
                if old_disable_bc is None:
                    params.pop("disable_gated_mlp_bc", None)
                else:
                    params["disable_gated_mlp_bc"] = old_disable_bc
                if old_env_bc is None:
                    os.environ.pop("EXL_BSM_DISABLE_BC", None)
                else:
                    os.environ["EXL_BSM_DISABLE_BC"] = old_env_bc
        if debug_input is not None:
            last_full_attn = next(
                (
                    getattr(module, "attn", None)
                    for module, _instance, _idx in reversed(
                        fwd_modules[first_tb : last_tb + 1]
                    )
                    if isinstance(getattr(module, "attn", None), MLA)
                    and getattr(module.attn, "glm_indexer_wq_b", None) is not None
                ),
                None,
            )
            published_topk = params.get("_glm_dsa_topk")
            last_full_topk = (
                getattr(last_full_attn, "_glm_idx_cached_topk", None)
                if last_full_attn is not None else None
            )
            debug_replays.append({
                "device": dev.index,
                "live_T": _cache_seqlen_host(params) + 1,
                "input": debug_input,
                "output": x.detach().float().cpu().clone(),
                "published_topk": (
                    published_topk.detach().cpu().clone()
                    if published_topk is not None else None
                ),
                "last_full_layer": (
                    last_full_attn.layer_idx if last_full_attn is not None else None
                ),
                "last_full_topk": (
                    last_full_topk.detach().cpu().clone()
                    if last_full_topk is not None else None
                ),
                "stages": tuple(
                    {
                        "layer": record["layer"],
                        "event": record["event"],
                        "tensor": record["tensor"].detach().float().cpu().clone(),
                    }
                    for record in debug_stages
                ),
            })
        return x

    def _forward_ls_transfer_hidden(
        self,
        x,
        dev,
        env_var: str = "GLM_DECODE_SEGMENT_GRAPH_PINNED_XFER",
        ready_event = None,
    ):
        """Move inter-segment hidden state without blocking on non-P2P links.

        ``ready_event`` is the producing segment's completion event. It is
        needed by the pipelined CPU-bounce path because the D2H copy runs on a
        source-device stream, not on the destination stream that waits before
        entering this helper.
        """
        if os.environ.get(env_var, "1") == "0":
            return x.to(dev, non_blocking = True)

        dev = torch.device(dev)
        if not x.is_cuda or dev.type != "cuda":
            return x.to(dev, non_blocking = True)

        src_idx = x.device.index
        dst_idx = dev.index
        if src_idx == dst_idx:
            return x

        cpu_bounce = should_cpu_bounce_cuda_pair(
            src_idx,
            dst_idx,
            force_env="GLM_HIDDEN_XFER_CPU_BOUNCE",
            pairs_env="GLM_HIDDEN_XFER_CPU_BOUNCE_PAIRS",
        )
        if torch.cuda.can_device_access_peer(dst_idx, src_idx) and not cpu_bounce:
            return x.to(dev, non_blocking = True)

        key = (src_idx, dst_idx, tuple(x.shape), x.dtype)
        cache = getattr(self, "_ls_graph_xfer_cache", None)
        if cache is None:
            cache = {}
            self._ls_graph_xfer_cache = cache
        entry = cache.get(key)
        if entry is None:
            # Ring avoids synchronizing when a previous staged H2D is still
            # using one slot. Decode states are tiny and keep eight slots, but
            # a 2048-token fp32 prefill hidden is ~48 MiB. Bound each shape's
            # ring near 128 MiB so long-context pipeline transfers do not reserve
            # eight huge destination and pinned-host buffers per boundary.
            slot_bytes = max(1, x.numel() * x.element_size())
            num_slots = max(1, min(8, (128 * 1024**2) // slot_bytes))
            slots = []
            for _ in range(num_slots):
                slots.append({
                    "host": torch.empty(tuple(x.shape), dtype = x.dtype, device = "cpu", pin_memory = True),
                    "dst": torch.empty(tuple(x.shape), dtype = x.dtype, device = dev),
                    "ready": torch.cuda.Event(blocking = False),
                    "done": torch.cuda.Event(blocking = False),
                    "used": False,
                })
            entry = {"slots": slots, "next": 0}
            cache[key] = entry

        slot = entry["slots"][entry["next"]]
        entry["next"] = (entry["next"] + 1) % len(entry["slots"])
        if slot["used"] and not slot["done"].query():
            slot["done"].synchronize()

        src_stream = torch.cuda.current_stream(x.device)
        dst_stream = torch.cuda.current_stream(dev)
        with torch.cuda.device(x.device), torch.cuda.stream(src_stream):
            if ready_event is not None:
                src_stream.wait_event(ready_event)
            slot["host"].copy_(x, non_blocking = True)
            x.record_stream(src_stream)
            slot["ready"].record(src_stream)
        with torch.cuda.device(dev), torch.cuda.stream(dst_stream):
            dst_stream.wait_event(slot["ready"])
            slot["dst"].copy_(slot["host"], non_blocking = True)
            slot["done"].record(dst_stream)
        slot["used"] = True
        return slot["dst"]

    def _forward_ls_eager_only(self, x, params, fwd_modules):
        """Fallback eager loop (no graphing)."""
        for mod, inst, idx in fwd_modules:
            params["layer_instance"] = inst
            if mod.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                x = x[..., -num:, :].contiguous()
            x = mod.prepare_for_device(x, params)
            x = mod.forward(x, params)
        return x

    def _forward_ls_tv_graphed(self, x: torch.Tensor, params: dict, fwd_modules: list):
        """Graph-capture the seqlen>1 target-verify TB-loop for one segment.

        Mirrors _forward_ls_graphed (the decode path) but adapted for MTP
        target-verify windows (seqlen = D+1, e.g. 3 for depth-2). The graph is
        keyed on (segment, seqlen) — cs varies per replay via device scalars
        (_prefill_graph_cs), exactly how the prefill pipeline graph works.

        Key differences from the decode graph:
        - seqlen > 1 (not 1): static_x is [1, seqlen, hidden]
        - Uses _prefill_graph_active (not _segment_graph_active) so the MLA
          latent writes use index_copy_ with device-scalar cs
        - No length bucketing (attention is gather-based, O(seqlen x k_sel),
          not a padded dense read that needs bucket-W masking)
        - MoE uses the per-token mgemm loop (EXL_BSM_F_THRESHOLD default 4),
          which is capture-safe since BC is disabled under capture
        """
        from ..modules.transformer import TransformerBlock

        from ..modules.mla import MLA, _cache_seqlen_host

        seqlen = x.shape[1]
        cs = _cache_seqlen_host(params)
        old_positions = params.get("positions", None)
        had_positions = "positions" in params
        old_position_ids = params.get("position_ids", None)
        had_position_ids = "position_ids" in params
        old_position_source = params.get("_ls_graph_positions_source", None)
        had_position_source = "_ls_graph_positions_source" in params
        old_position_ids_source = params.get("_ls_graph_position_ids_source", None)
        had_position_ids_source = "_ls_graph_position_ids_source" in params
        position_source = params.get("positions", None)
        if position_source is None:
            position_source = params.get("cache_seqlens", None)
        params["_ls_graph_positions_source"] = position_source
        params["_ls_graph_position_ids_source"] = params.get("glm_verify_positions", None)
        split_selection = os.environ.get("GLM_MTP_TV_GRAPH_SPLIT", "0") != "0"
        split_devs_env = os.environ.get("GLM_MTP_TV_GRAPH_SPLIT_DEVS", "").strip()
        split_graph_devs = (
            {int(part.strip()) for part in split_devs_env.split(",") if part.strip()}
            if split_devs_env else None
        )

        def _is_full_indexer_block(module):
            attn = getattr(module, "attn", None)
            return (
                isinstance(attn, MLA)
                and getattr(attn, "glm_indexer_wq_b", None) is not None
            )

        def _restore_eager_positions():
            if had_positions:
                params["positions"] = old_positions
            else:
                params.pop("positions", None)
            if had_position_ids:
                params["position_ids"] = old_position_ids
            else:
                params.pop("position_ids", None)

        try:
            n = len(fwd_modules)
            i = 0
            while i < n:
                mod, inst, idx = fwd_modules[i]
                if not isinstance(mod, TransformerBlock):
                    params["layer_instance"] = inst
                    x = mod.prepare_for_device(x, params)
                    x = mod.forward(x, params)
                    i += 1
                    continue

                # Split-capture fallback: selection stays entirely eager.
                # Full-indexer layers compute fresh S-row Torch top-k, while
                # only following shared-indexer runs enter CUDA graphs.
                if split_selection and _is_full_indexer_block(mod):
                    _restore_eager_positions()
                    params["layer_instance"] = inst
                    if x.device != mod.device:
                        x = self._forward_ls_transfer_hidden(x, mod.device)
                    x = mod.prepare_for_device(x, params)
                    x = mod.forward(x, params)
                    i += 1
                    continue

                first_tb = i
                dev = mod.device
                last_tb = i
                while last_tb + 1 < n:
                    next_mod = fwd_modules[last_tb + 1][0]
                    if not isinstance(next_mod, TransformerBlock) or next_mod.device != dev:
                        break
                    if split_selection and _is_full_indexer_block(next_mod):
                        break
                    last_tb += 1

                if x.device != dev:
                    x = self._forward_ls_transfer_hidden(x, dev)
                graph_this_run = (
                    not split_selection
                    or split_graph_devs is None
                    or dev.index in split_graph_devs
                )
                if graph_this_run:
                    x = self._forward_ls_tv_graph_core(
                        x, params, fwd_modules,
                        first_tb, last_tb, dev, cs, seqlen,
                    )
                else:
                    _restore_eager_positions()
                    for eager_idx in range(first_tb, last_tb + 1):
                        eager_mod, eager_inst, _ = fwd_modules[eager_idx]
                        params["layer_instance"] = eager_inst
                        x = eager_mod.prepare_for_device(x, params)
                        x = eager_mod.forward(x, params)
                i = last_tb + 1
            return x
        finally:
            if had_position_source:
                params["_ls_graph_positions_source"] = old_position_source
            else:
                params.pop("_ls_graph_positions_source", None)
            if had_position_ids_source:
                params["_ls_graph_position_ids_source"] = old_position_ids_source
            else:
                params.pop("_ls_graph_position_ids_source", None)
            if had_positions:
                params["positions"] = old_positions
            else:
                params.pop("positions", None)
            if had_position_ids:
                params["position_ids"] = old_position_ids
            else:
                params.pop("position_ids", None)

    def _forward_ls_tv_graph_core(self, x, params, fwd_modules, first_tb, last_tb,
                                   dev, cs, seqlen):
        """Capture/replay one segment's target-verify TB-loop as a CUDA graph."""
        from ..modules.mla import MLA

        tb_slice = fwd_modules[first_tb : last_tb + 1]
        boundary_topk = self._decode_graph_stage_incoming_topk(
            tb_slice, params, dev
        )

        def _run_layers(x_in):
            if boundary_topk is not None:
                self._decode_graph_restore_incoming_topk(params, boundary_topk)
            for mod, inst, idx in tb_slice:
                params["layer_instance"] = inst
                x_in = mod.prepare_for_device(x_in, params)
                x_in = mod.forward(x_in, params)
            return x_in

        def _snapshot_tv_side_state():
            snap = []
            for mod, _inst, _idx in tb_slice:
                attn = getattr(mod, "attn", None)
                if isinstance(attn, MLA):
                    snap.append((
                        attn,
                        getattr(attn, "_glm_idx_kcache_len", 0),
                        getattr(attn, "_glm_idx_cached_topk", None),
                        getattr(attn, "_glm_idx_cached_topk_pos", -1),
                        getattr(attn, "_glm_gather_cached_topk", None),
                        getattr(attn, "_glm_gather_cached_topk_pos", -1),
                        getattr(attn, "_glm_gather_cached_latent", None),
                        getattr(attn, "_glm_gather_cached_L", -1),
                    ))
            return snap

        def _restore_tv_side_state(snap):
            for (
                attn,
                idx_len,
                idx_topk,
                idx_topk_pos,
                gather_topk,
                gather_topk_pos,
                gather_latent,
                gather_L,
            ) in snap:
                attn._glm_idx_kcache_len = idx_len
                attn._glm_idx_cached_topk = idx_topk
                attn._glm_idx_cached_topk_pos = idx_topk_pos
                attn._glm_gather_cached_topk = gather_topk
                attn._glm_gather_cached_topk_pos = gather_topk_pos
                attn._glm_gather_cached_latent = gather_latent
                attn._glm_gather_cached_L = gather_L

        def _commit_tv_side_state():
            L = cs + seqlen
            for mod, _inst, _idx in tb_slice:
                attn = getattr(mod, "attn", None)
                if isinstance(attn, MLA) and getattr(attn, "_glm_idx_kcache", None) is not None:
                    attn._glm_idx_kcache_len = L

        # Disable BC under capture (same as decode graph: BC has its own internal
        # graph machinery that conflicts with outer capture).
        disable_bc = os.environ.get("GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC", "0") == "0"
        old_disable_bc = params.get("disable_gated_mlp_bc", None)
        old_env_bc = os.environ.get("EXL_BSM_DISABLE_BC", None)
        if disable_bc:
            params["disable_gated_mlp_bc"] = True
            os.environ["EXL_BSM_DISABLE_BC"] = "1"

        # Set graph-safe per-token state before graph-key selection. Dense
        # TV-extend windows also need the decode graph's length bucket because
        # the dense attention reads a padded [W,576] latent view and masks
        # stale rows [L:W] with _decode_graph_T. Sparse/b12x TV windows do not
        # use this bucket yet and return 0.
        self._tv_graph_prepare_static_params(params, dev)
        bucket_W = self._tv_graph_set_per_token(tb_slice, params, dev, cs, seqlen)
        self._decode_graph_set_static_positions(params, dev)
        self._decode_graph_set_static_position_ids(params, dev)

        # Graph cache keyed on (device, seqlen, bucket_W). cs varies per replay via the
        # device-scalar _prefill_graph_cs (the fused attention kernel reads cs
        # from a device tensor when _prefill_graph_active). One graph per
        # segment serves all decode steps within the same dense length bucket.
        cache_attr = f"_tv_graph_{dev.index}"
        graphs = getattr(self, cache_attr, None)
        if graphs is None:
            graphs = {}
            setattr(self, cache_attr, graphs)
        range_key = (first_tb, last_tb)
        graph_key = (range_key, seqlen, bucket_W, cs) \
            if os.environ.get("GLM_MTP_TV_GRAPH_KEY_CS", "0") != "0" \
            else (range_key, seqlen, bucket_W)
        gs = graphs.get(graph_key)

        # Realloc guard: if the indexer kcache was reallocated since capture,
        # the captured kernels reference a stale address. Drop and re-capture.
        cur_kcache_ptr = None
        boundary_topk_ptr = (
            boundary_topk["topk"].data_ptr()
            if boundary_topk is not None else None
        )
        for mod, _i, _d in tb_slice:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                kc = getattr(attn, "_glm_idx_kcache", None)
                if kc is not None:
                    cur_kcache_ptr = kc.data_ptr()
                    break

        if gs is not None and (
            (
                cur_kcache_ptr is not None
                and cur_kcache_ptr != gs.get("kcache_ptr")
            )
            or boundary_topk_ptr != gs.get("boundary_topk_ptr")
        ):
            graphs.pop(graph_key, None)
            gs = None

        with torch.cuda.device(dev):
            if gs is None:
                if os.environ.get("GLM_MTP_TV_GRAPH_DEBUG", "0") != "0":
                    counts = getattr(self, "_tv_graph_debug_counts", None)
                    if counts is None:
                        counts = {}
                        self._tv_graph_debug_counts = counts
                    counts[f"capture_dev{dev.index}"] = counts.get(f"capture_dev{dev.index}", 0) + 1
                # Capture: warmup 4x on side stream (forces allocations + JIT),
                # then capture on a dedicated stream.
                static_x = torch.empty_like(x)
                static_x.copy_(x)
                side_state = _snapshot_tv_side_state()
                warm = torch.cuda.Stream(device=dev)
                warm.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(warm):
                    for _ in range(4):
                        # Re-set graph-active state + cs before each warmup run
                        # (the forward may clear flags).
                        self._tv_graph_set_per_token(tb_slice, params, dev, cs, seqlen)
                        static_x.copy_(x)
                        _run_layers(static_x)
                torch.cuda.current_stream(dev).wait_stream(warm)
                _restore_tv_side_state(side_state)

                static_x.copy_(x)
                self._tv_graph_set_per_token(tb_slice, params, dev, cs, seqlen)
                cap = torch.cuda.Stream(device=dev)
                cap.wait_stream(torch.cuda.current_stream(dev))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=cap):
                    static_out = _run_layers(static_x)
                torch.cuda.current_stream(dev).wait_stream(cap)
                _restore_tv_side_state(side_state)
                gs = {"graph": graph, "static_x": static_x,
                      "static_out": static_out, "kcache_ptr": cur_kcache_ptr,
                      "boundary_topk_ptr": boundary_topk_ptr,
                      "outgoing_topk": params.get("_glm_dsa_topk")}
                graphs[graph_key] = gs
                # Run once to produce the current output.
                static_x.copy_(x)
                self._tv_graph_set_per_token(tb_slice, params, dev, cs, seqlen)
                graph.replay()
                _commit_tv_side_state()
            else:
                if os.environ.get("GLM_MTP_TV_GRAPH_DEBUG", "0") != "0":
                    counts = getattr(self, "_tv_graph_debug_counts", None)
                    if counts is None:
                        counts = {}
                        self._tv_graph_debug_counts = counts
                    counts[f"replay_dev{dev.index}"] = counts.get(f"replay_dev{dev.index}", 0) + 1
                static_x = gs["static_x"]
                static_x.copy_(x)
                self._tv_graph_set_per_token(tb_slice, params, dev, cs, seqlen)
                gs["graph"].replay()
                _commit_tv_side_state()

        # Replay bypasses the Python publication in _glm_dsa_topk. Republish
        # the graph-owned selection explicitly for a following shared-indexer
        # layer/segment, and provide an opt-in synchronous bounds tripwire for
        # the Phase-C correctness ladder.
        outgoing_topk = gs.get("outgoing_topk")
        if outgoing_topk is not None:
            params["_glm_dsa_topk"] = outgoing_topk
            params["_glm_dsa_topk_reused"] = False
            params["_glm_dsa_topk_pos"] = -1
            if os.environ.get("GLM_DSA_GATHER_BOUNDS_CHECK", "0") != "0":
                L = cs + seqlen
                invalid = (outgoing_topk < 0) | (outgoing_topk >= L)
                if invalid.any().item():
                    sel_min = int(outgoing_topk.min().item())
                    sel_max = int(outgoing_topk.max().item())
                    raise RuntimeError(
                        "GLM sparse TV graph selection out of bounds: "
                        f"device={dev} cs={cs} seqlen={seqlen} L={L} "
                        f"sel_min={sel_min} sel_max={sel_max}"
                    )

        # Clear graph-active flags so subsequent eager forward uses normal writes.
        for mod, _i, _d in tb_slice:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                attn._prefill_graph_active = False
        if old_disable_bc is None:
            params.pop("disable_gated_mlp_bc", None)
        else:
            params["disable_gated_mlp_bc"] = old_disable_bc
        if old_env_bc is None:
            os.environ.pop("EXL_BSM_DISABLE_BC", None)
        else:
            os.environ["EXL_BSM_DISABLE_BC"] = old_env_bc
        return gs["static_out"]

    def _tv_graph_prepare_static_params(self, params, dev):
        """Populate fixed-address TV graph params for this device.

        TV-extend graph capture may read or write the paged latent cache through
        block_table. The live params dict is rebuilt every forward, so capture
        must not bake in a temporary get_for_device(block_table) address. Copy
        the read-only block table into a per-device static tensor and point the
        graph-safe `_prefill_graph_block_table_long` key at it before warmup,
        capture, and replay.
        """
        bt = params.get("block_table", None)
        if bt is None:
            return
        attr = f"_tv_graph_block_table_{dev.index}"
        static_bt = getattr(self, attr, None)
        shape = bt.shape
        if static_bt is None or static_bt.device != dev or static_bt.shape != shape:
            static_bt = torch.empty(shape, dtype = torch.long, device = dev)
            setattr(self, attr, static_bt)
        static_bt.copy_(bt.to(torch.long), non_blocking = True)
        params["_prefill_graph_block_table_long"] = static_bt
        if "dev_cache" in params:
            params["dev_cache"].pop(f"_prefill_graph_block_table_long[{str(dev)}]", None)

    def _tv_graph_set_per_token(self, tb_slice, params, dev, cs, seqlen):
        """Set TV graph per-token state and return the dense length bucket W."""
        from ..modules.mla import MLA
        from ..constants import PAGE_SIZE
        L = cs + seqlen
        bt = params.get("block_table", None)
        block_table_W = int(bt.shape[1]) * PAGE_SIZE if bt is not None else None
        bucket_W = None
        for mod, _inst, _idx in tb_slice:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                attn._prefill_graph_active = True
                attn._prefill_graph_set_cs(cs)
                # Dense and sparse TV graphs both need a fixed width. Dense
                # attention masks stale latent rows with T; sparse selection
                # masks the fixed-width score bucket causally before top-k.
                attn._decode_graph_set_T(L)
                if bucket_W is None:
                    bucket_W = attn._decode_graph_bucket(L)
                    if block_table_W is not None:
                        bucket_W = min(bucket_W, block_table_W)
        return bucket_W or 0

    def _forward_ls_graph_core(self, x, params, fwd_modules, first_tb, last_tb, dev):
        """Capture/replay the transformer-layer run as a CUDA graph. Maintains
        per-(segment x length-bucket) graph state on the model via lazy dict
        attributes. The MLA attention pads the latent read to a fixed power-of-2
        bucket width W; when T crosses a bucket boundary W doubles, so a NEW
        graph (with the larger fixed shape) must be captured. Within a bucket,
        the same graph replays with T/cs updated eagerly via fixed-address device
        tensors (the mask drops stale rows [T:W] to -inf)."""
        tb_slice = fwd_modules[first_tb : last_tb + 1]
        concurrent_batch = bool(
            params.get("glm_concurrent_segment_graph", False)
            and x.shape[0] > 1
        )
        static_block_table = self._decode_graph_stage_block_table(params, dev)
        boundary_topk = self._decode_graph_stage_incoming_topk(
            tb_slice, params, dev
        )

        def _run_layers(x_in):
            if boundary_topk is not None:
                self._decode_graph_restore_incoming_topk(params, boundary_topk)
            for mod, inst, idx in tb_slice:
                params["layer_instance"] = inst
                x_in = mod.prepare_for_device(x_in, params)
                x_in = mod.forward(x_in, params)
            return x_in

        # BC_*MLP objects have their own internal graph machinery. Calling that
        # machinery while capturing an outer segment graph invalidates capture,
        # and recording the raw BC kernels directly into the outer graph was
        # measured slower on full GLM. Therefore graphed segments keep the prior
        # safe default (BC disabled). To keep the busiest MoE segment fast, run it
        # eager via GLM_DECODE_SEGMENT_GRAPH_EAGER_DEVS=0. Experimental opt-in:
        # GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1 records raw BC kernels instead.
        disable_bc_for_graph = os.environ.get("GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC", "0") == "0"
        old_disable_gated_mlp_bc = params.get("disable_gated_mlp_bc", None)
        old_exl_bsm_disable_bc = os.environ.get("EXL_BSM_DISABLE_BC", None)
        if disable_bc_for_graph:
            params["disable_gated_mlp_bc"] = True
            os.environ["EXL_BSM_DISABLE_BC"] = "1"
        else:
            params.pop("disable_gated_mlp_bc", None)
            if os.environ.get("EXL_BSM_DISABLE_BC") == "1":
                os.environ.pop("EXL_BSM_DISABLE_BC", None)

        # Eager pre-replay: stage every per-token value consumed by dense or
        # sparse MLA. These writes MUST stay outside capture; otherwise replay
        # keeps the capture-time cache row/length.
        from ..modules.mla import _cache_seqlen_host
        rows = x.shape[1]
        if concurrent_batch:
            live_T, bucket_W = self._decode_graph_set_per_batch(
                tb_slice, params, dev, x.shape[0], seqlen=rows
            )
            graph_rows = x.shape[0]
        else:
            live_T = _cache_seqlen_host(params) + rows
            bucket_W = self._decode_graph_set_per_token(
                tb_slice, params, dev, rows=rows
            )
            graph_rows = rows
        self._decode_graph_set_static_positions(params, dev)
        self._decode_graph_set_static_position_ids(params, dev)
        state_mode = "batch" if concurrent_batch else self._decode_graph_state_mode()

        # Cache addresses captured by this segment graph (realloc guard below).
        from ..modules.mla import MLA
        cur_ptrs = []
        if static_block_table is not None:
            cur_ptrs.append(static_block_table.data_ptr())
        if boundary_topk is not None:
            cur_ptrs.append(boundary_topk["topk"].data_ptr())
        # The staged positions/position_ids tensors are read inside captured
        # RoPE index ops; a realloc must invalidate, never replay (a stale
        # positions pointer is a device-side IndexKernel OOB at replay).
        staged_positions = params.get("positions")
        if isinstance(staged_positions, torch.Tensor):
            cur_ptrs.append(staged_positions.data_ptr())
        staged_position_ids = params.get("position_ids")
        if isinstance(staged_position_ids, torch.Tensor):
            cur_ptrs.append(staged_position_ids.data_ptr())
        for mod, _i, _d in tb_slice:
            attn = getattr(mod, "attn", None)
            if not isinstance(attn, MLA):
                continue
            cache_layer_tensors = (
                attn.cache_layers[0].get_tensors()
                if attn.cache_layers else ()
            )
            for cache in (
                attn._latent_contig_cache,
                attn._glm_idx_kcache,
                attn._b12x_cache,
                *cache_layer_tensors,
            ):
                if cache is not None:
                    cur_ptrs.append(cache.data_ptr())
            if state_mode == "coalesced":
                for state in (
                    attn._segment_graph_coalesced_T_all,
                    attn._segment_graph_coalesced_cs_all,
                    attn._segment_graph_coalesced_active_all,
                    attn._segment_graph_coalesced_topk_all,
                ):
                    if state is not None:
                        cur_ptrs.append(state.data_ptr())
            elif state_mode == "batch":
                for state in (
                    attn._segment_graph_batch_T_all,
                    attn._segment_graph_batch_cs_all,
                    attn._segment_graph_batch_active_all,
                    attn._segment_graph_batch_topk_all,
                ):
                    if state is not None:
                        cur_ptrs.append(state.data_ptr())
            if state_mode == "batch" or (
                state_mode == "coalesced"
                and Model_LSMixin._concurrent_graph_enabled()
            ):
                # Shared across the B1 and B>1 buckets of one generator:
                # a mode flip that reallocated any of these must invalidate
                # graphs of BOTH modes, so guard them in both. Production
                # (concurrent graphs off) keeps its legacy coalesced set.
                for state in (
                    attn._idx_score_out,
                    attn._idx_static_x,
                    attn._idx_static_qr,
                ):
                    if state is not None:
                        cur_ptrs.append(state.data_ptr())
        cur_ptrs = tuple(cur_ptrs)

        # Length-bucketed graph cache: one graph per (segment, bucket width W).
        # The bucket W determines the MLA attention's fixed [W,576] latent-read
        # shape baked into the graph; a new W needs a new capture.
        cache_attr = f"_ls_graph_{dev.index}"
        graphs = getattr(self, cache_attr, None)
        if graphs is None:
            graphs = {}
            setattr(self, cache_attr, graphs)
        graph_key = self._decode_graph_cache_key(graph_rows, bucket_W)
        gs = graphs.get(graph_key)
        transition_epoch = params.get("glm_decode_graph_epoch")
        sequence_ids = None
        if concurrent_batch:
            raw_sequence_ids = params.get("glm_concurrent_sequence_ids")
            if raw_sequence_ids is None or len(raw_sequence_ids) != graph_rows:
                raise RuntimeError(
                    "concurrent segment graph requires one owner id per row"
                )
            sequence_ids = tuple(raw_sequence_ids)

        # Realloc invalidation: a fresh sequence replaces the indexer K-cache,
        # the optional contiguous cache can grow, and concurrent graph outputs
        # retain row-local indexer/top-k ownership. Captured kernels must never
        # retain old addresses or replay for a new compact request ordering.
        if gs is not None and not self._decode_graph_state_matches(
            gs, cur_ptrs, state_mode, sequence_ids, transition_epoch
        ):
            graphs.pop(graph_key, None)
            gs = None

        seg_graph_debug = os.environ.get("GLM_DECODE_SEGMENT_GRAPH_DEBUG", "0") != "0"
        did_capture = gs is None

        # Graph capture does NOT inherit the caller's torch.cuda.device() context
        # (same reason as _b12x_decode_graphed in mla.py); pin the device.
        with torch.cuda.device(dev):
            if gs is None:
                    # First steady-state decode token for this (segment, bucket):
                    # capture. The graph's fixed shapes reflect this bucket's W.
                    static_x = torch.empty_like(x)
                    static_x.copy_(x)
                    # Warm up on a side stream (JIT/cublas algo selection). The
                    # TransformerBlock.forward does in-place residual adds (x += y)
                    # which mutate static_x, so re-copy the input before each warmup
                    # run to keep the starting state correct.
                    warm = torch.cuda.Stream(device=dev)
                    warm.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(warm):
                        # Four iterations ensure BC_*MLP bsz1 helpers reach their
                        # internal replay-ready state (call 1 eager, call 2
                        # internal capture, call 3+ graph launch) before the outer
                        # segment capture below.
                        for _ in range(4):
                            static_x.copy_(x)
                            _run_layers(static_x)
                    torch.cuda.current_stream(dev).wait_stream(warm)
                    # Capture on a dedicated capture stream. The in-place residual
                    # adds mutate static_x during capture; on replay, static_x.copy_(x)
                    # restores the input, then the graph re-runs the same ops.
                    static_x.copy_(x)
                    cap = torch.cuda.Stream(device=dev)
                    cap.wait_stream(torch.cuda.current_stream(dev))
                    graph = torch.cuda.CUDAGraph()
                    debug_stages = []
                    trace_stage_layers = params.get(
                        "_ls_graph_debug_stage_layers"
                    )
                    if trace_stage_layers:
                        params["_ls_graph_debug_stage_refs"] = debug_stages
                    try:
                        with torch.cuda.graph(graph, stream=cap):
                            static_out = _run_layers(static_x)
                    finally:
                        params.pop("_ls_graph_debug_stage_refs", None)
                    torch.cuda.current_stream(dev).wait_stream(cap)
                    if concurrent_batch:
                        outgoing_topk = None
                        outgoing_meta = {}
                        outgoing_batch_rows = tuple(
                            {
                                "topk": rp.get("_glm_dsa_topk"),
                                "reused": rp.get("_glm_dsa_topk_reused", False),
                                "pos": rp.get("_glm_dsa_topk_pos", -1),
                                "meta": dict(rp.get("_glm_dsa_topk_meta", {})),
                            }
                            for rp in params.get("_glm_concurrent_row_params", ())
                        )
                        if len(outgoing_batch_rows) != x.shape[0]:
                            raise RuntimeError(
                                "concurrent graph capture lost per-request top-k state"
                            )
                    else:
                        outgoing_topk = params.get("_glm_dsa_topk")
                        outgoing_meta = params.get("_glm_dsa_topk_meta", {})
                        outgoing_batch_rows = None
                    gs = {
                        "graph": graph,
                        "static_x": static_x,
                        "static_out": static_out,
                        "debug_stages": tuple(debug_stages),
                        "outgoing_topk": outgoing_topk,
                        "outgoing_topk_reused": params.get(
                            "_glm_dsa_topk_reused", False
                        ),
                        "outgoing_topk_pos": params.get("_glm_dsa_topk_pos", -1),
                        "outgoing_topk_meta": dict(outgoing_meta),
                        "outgoing_batch_rows": outgoing_batch_rows,
                        "full_indexer_topks": tuple(
                            (
                                mod.attn,
                                getattr(mod.attn, "_glm_idx_cached_topk", None),
                            )
                            for mod, _inst, _idx in tb_slice
                            if isinstance(getattr(mod, "attn", None), MLA)
                            and getattr(mod.attn, "glm_indexer_wq_b", None) is not None
                        ) if not concurrent_batch else (),
                        "outgoing_has_full_indexer": any(
                            isinstance(getattr(mod, "attn", None), MLA)
                            and getattr(mod.attn, "glm_indexer_wq_b", None) is not None
                            for mod, _inst, _idx in tb_slice
                        ),
                    }
                    # Sparse indexer caches are reallocated for a fresh sequence;
                    # never replay a graph that captured an old cache address.
                    gs["cache_ptrs"] = cur_ptrs
                    gs["state_mode"] = state_mode
                    gs["sequence_ids"] = sequence_ids
                    gs["transition_epoch"] = transition_epoch
                    graphs[graph_key] = gs
                    # The capture branch must also produce the current token's
                    # output through replay. Do not rely on static_out contents
                    # from stream capture itself; after capture, restore the
                    # input (TransformerBlock mutates static_x in place) and run
                    # the graph once just like steady-state decode.
                    static_x.copy_(x)
                    graph.replay()
            else:
                static_x = gs["static_x"]
                static_x.copy_(x)
                gs["graph"].replay()
        self._decode_graph_publish_outgoing_topk(params, gs, live_T)
        debug_replays = params.get("_ls_graph_debug_replays")
        if debug_replays is not None:
            last_full_attn = next(
                (
                    getattr(mod, "attn", None)
                    for mod, _inst, _idx in reversed(tb_slice)
                    if isinstance(getattr(mod, "attn", None), MLA)
                    and getattr(mod.attn, "glm_indexer_wq_b", None) is not None
                ),
                None,
            )
            published_topk = params.get("_glm_dsa_topk")
            last_full_topk = (
                getattr(last_full_attn, "_glm_idx_cached_topk", None)
                if last_full_attn is not None else None
            )
            debug_replays.append({
                "device": dev.index,
                "live_T": live_T,
                "input": x.detach().float().cpu().clone(),
                "output": gs["static_out"].detach().float().cpu().clone(),
                "published_topk": (
                    published_topk.detach().cpu().clone()
                    if published_topk is not None else None
                ),
                "last_full_layer": (
                    last_full_attn.layer_idx if last_full_attn is not None else None
                ),
                "last_full_topk": (
                    last_full_topk.detach().cpu().clone()
                    if last_full_topk is not None else None
                ),
                "stages": tuple(
                    {
                        "layer": record["layer"],
                        "event": record["event"],
                        "tensor": record["tensor"].detach().float().cpu().clone(),
                    }
                    for record in gs.get("debug_stages", ())
                ),
            })
        if seg_graph_debug:
            counts = getattr(self, "_seg_graph_debug_counts", None)
            if counts is None:
                counts = {}
                self._seg_graph_debug_counts = counts
            key = dev.index
            cap, rep = counts.get(key, (0, 0))
            if did_capture:
                cap += 1
                print(f"[seg-graph] dev={key} bucket_W={bucket_W} CAPTURE "
                      f"(captures={cap}, replays={rep})")
            else:
                rep += 1
                if rep in (1, 2, 4, 8) or rep % 16 == 0:
                    print(f"[seg-graph] dev={key} bucket_W={bucket_W} replay "
                          f"(captures={cap}, replays={rep})")
            counts[key] = (cap, rep)
        # Clear the segment-graph-active flag so the eager epilog (norm, lm_head)
        # and any subsequent eager decode use the normal slice latent-write path
        # (not index_copy_). During replay the graph bypasses Python, so the flag
        # is irrelevant there; it only mattered during warmup/capture.
        from ..modules.mla import MLA
        for mod, _i, _d in tb_slice:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                attn._segment_graph_active = False
        if old_disable_gated_mlp_bc is None:
            params.pop("disable_gated_mlp_bc", None)
        else:
            params["disable_gated_mlp_bc"] = old_disable_gated_mlp_bc
        if old_exl_bsm_disable_bc is None:
            os.environ.pop("EXL_BSM_DISABLE_BC", None)
        else:
            os.environ["EXL_BSM_DISABLE_BC"] = old_exl_bsm_disable_bc
        return gs["static_out"]

    @staticmethod
    def _decode_graph_cache_key(rows, bucket_W):
        """Keep S=1 production keys stable and isolate verifier policies."""
        if rows == 1:
            return bucket_W
        policy = (
            os.environ.get("GLM_MTP_TV_EXTEND", "0"),
            os.environ.get("GLM_MTP_TV_INDEXER_FULL_SCORE", "0"),
            os.environ.get("GLM_MTP_TV_INDEXER_SCORE_KERNEL", "0"),
            os.environ.get("GLM_IDX_TOPK_CAPTURE_TORCH", "0"),
            os.environ.get("GLM_MTP_VERIFY_MOE_BATCH", "0"),
            os.environ.get("GLM_MTP_VERIFY_MOE_BATCH_CAPTURE", "0"),
            os.environ.get("EXL_BSM_F_THRESHOLD", ""),
            os.environ.get("GLM_MLA_SINGLE_SEQ_CONTIG_CACHE", "0"),
        )
        return rows, bucket_W, policy

    @staticmethod
    def _decode_graph_state_matches(
        graph_state, cache_ptrs, state_mode, sequence_ids=None,
        transition_epoch=None,
    ):
        if cache_ptrs != graph_state.get("cache_ptrs"):
            return False
        if state_mode != graph_state.get("state_mode"):
            return False
        # Owner-agnostic reuse (2026-07-15 Phase B): with every per-request
        # input staged as CONTENT in fixed-capacity backings, a bucket graph
        # is valid for any request ordering — the generator's mandatory eager
        # transition step rehydrates slabs and restages state before the next
        # replay. Matching on owner serials / transition epoch forced ~5
        # recaptures per admission wave, which was both the steady-speed gap
        # and the unbounded graph-memory growth of the three-wave gate.
        # GLM_CONCURRENT_GRAPH_OWNER_KEY=1 restores strict matching for A/B
        # debugging.
        strict_owner = (
            not Model_LSMixin._concurrent_graph_enabled()
            or os.environ.get("GLM_CONCURRENT_GRAPH_OWNER_KEY", "0") == "1"
        )
        if strict_owner:
            if sequence_ids is not None \
                    and sequence_ids != graph_state.get("sequence_ids"):
                return False
            if transition_epoch is not None \
                    and transition_epoch != graph_state.get("transition_epoch"):
                return False
        return True

    @staticmethod
    def _concurrent_graph_enabled():
        """Concurrent (B>1-capable) segment graphs are opt-in and switch the
        staged graph inputs to fixed-capacity backings shared by all bucket
        widths. Production single-sequence serving keeps the legacy per-shape
        staging untouched."""
        return os.environ.get("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "0") == "1"

    @staticmethod
    def _seg_async_stage_enabled():
        """GLM_SEG_ASYNC_STAGE=1: boundary staging writes become non-blocking.

        The legacy blocking copies are enqueued on the destination stream
        AFTER an event-wait on the previous segment's graph, so each
        non_blocking=False copy_ parks the host for the previous segment's
        entire execution and the staging work lands as device idle at every
        segment boundary. Async staging keeps the same stream ordering (the
        consuming replay is enqueued later on the same stream) and drops only
        the host sync; the token-end sampling sync drains every staging copy,
        since each staged tensor feeds a graph upstream of the epilog logits.
        """
        return os.environ.get("GLM_SEG_ASYNC_STAGE", "0") == "1"

    def _seg_async_copy_into(self, staged, src):
        """Non-blocking write into a fixed-address graph input tensor.

        CPU sources go through a persistent pinned mirror (host-to-host copy,
        then async H2D). CUDA sources rely on copy_'s internal cross-stream
        event ordering; non_blocking=True only drops the trailing host sync.
        """
        if src.is_cuda:
            staged.copy_(src, non_blocking = True)
            return
        cache = getattr(self, "_seg_async_pinned", None)
        if cache is None:
            cache = {}
            self._seg_async_pinned = cache
        key = (staged.data_ptr(), tuple(src.shape), src.dtype)
        pinned = cache.get(key)
        if pinned is None:
            pinned = torch.empty(
                tuple(src.shape), dtype = src.dtype, device = "cpu",
                pin_memory = True,
            )
            cache[key] = pinned
        pinned.copy_(src)
        staged.copy_(pinned, non_blocking = True)

    def _seg_async_bounce_into(self, staged, src):
        """Event-ordered pinned CPU bounce into a fixed-address graph input.

        Replaces the blocking ``src.cpu()`` bounce for bad-P2P pairs: D2H on
        the producer stream, event, then async H2D on the consumer stream.
        One pinned slot per (src dev, dst tensor) suffices: the H2D feeds a
        segment graph upstream of the epilog logits, so the token-end sync
        drains it before the slot is reused.
        """
        cache = getattr(self, "_seg_async_bounce", None)
        if cache is None:
            cache = {}
            self._seg_async_bounce = cache
        key = (src.device.index, staged.data_ptr(), tuple(src.shape), src.dtype)
        entry = cache.get(key)
        if entry is None:
            entry = {
                "host": torch.empty(
                    tuple(src.shape), dtype = src.dtype, device = "cpu",
                    pin_memory = True,
                ),
                "ready": torch.cuda.Event(blocking = False),
            }
            cache[key] = entry
        src_stream = torch.cuda.current_stream(src.device)
        with torch.cuda.device(src.device):
            entry["host"].copy_(src, non_blocking = True)
            entry["ready"].record(src_stream)
        dst_stream = torch.cuda.current_stream(staged.device)
        with torch.cuda.device(staged.device):
            dst_stream.wait_event(entry["ready"])
            staged.copy_(entry["host"], non_blocking = True)

    def _decode_graph_stage_block_table(self, params, dev):
        """Copy the live request page table to graph-owned stable storage.

        Generator requests build a fresh CPU block table and ``get_for_device``
        consequently creates a fresh temporary CUDA tensor. Capturing that
        request-owned address makes a segment graph unsafe to reuse for the
        next request (including a baseline -> MTP benchmark transition). Keep
        one fixed-address table per segment device and update its contents
        before capture/replay instead.
        """
        src = params.get("block_table", None)
        if src is None:
            return None
        dev = torch.device(dev)
        attr = f"_ls_graph_block_table_{dev.index}"
        static_bt = getattr(self, attr, None)
        shape = src.shape
        if Model_LSMixin._concurrent_graph_enabled():
            # Fixed-capacity backing: one (max_rows, max_pages) table per
            # device for the process lifetime. Every B1..B4 bucket graph
            # captures views of the same base pointer, so admissions, drains
            # and request growth restage CONTENT instead of reallocating a
            # captured address (the pre-2026-07-15 per-shape realloc was a
            # silent stale-pointer source across width transitions).
            from ..constants import PAGE_SIZE
            cache = params.get("cache")
            max_rows = max(
                int(getattr(cache, "num_slots", 0) or 0), int(shape[0])
            )
            max_tokens = int(getattr(cache, "max_num_tokens", 0) or 0)
            max_pages = max(
                max_tokens // PAGE_SIZE if max_tokens else 0, int(shape[1])
            )
            if (
                static_bt is None or
                static_bt.device != dev or
                static_bt.dtype != torch.long or
                static_bt.shape[0] < max_rows or
                static_bt.shape[1] < max_pages
            ):
                static_bt = torch.zeros(
                    max_rows, max_pages, dtype = torch.long, device = dev
                )
                setattr(self, attr, static_bt)
            dst = static_bt[:shape[0], :shape[1]]
            if Model_LSMixin._seg_async_stage_enabled():
                Model_LSMixin._seg_async_copy_into(self, dst, src)
            else:
                dst.copy_(src, non_blocking = False)
            # Publish the full column width: captured index_select consumers
            # keep one fixed shape per row width, and live lookups stay
            # bounded by the row's live page count.
            static_bt = static_bt[:shape[0]]
        else:
            if (
                static_bt is None or
                static_bt.device != dev or
                static_bt.dtype != torch.long or
                static_bt.shape != shape
            ):
                static_bt = torch.empty(shape, dtype = torch.long, device = dev)
                setattr(self, attr, static_bt)
            if Model_LSMixin._seg_async_stage_enabled():
                Model_LSMixin._seg_async_copy_into(self, static_bt, src)
            else:
                static_bt.copy_(src, non_blocking = False)
        params["_segment_graph_block_table_long"] = static_bt
        if "dev_cache" in params:
            params["dev_cache"].pop(
                f"_segment_graph_block_table_long[{str(dev)}]", None
            )
        return static_bt

    def _decode_graph_stage_incoming_topk(self, tb_slice, params, dev):
        """Copy a cross-segment shared IndexCache selection to a stable tensor.

        The first layers in an LS segment can share the preceding segment's
        full-indexer selection. Outer-graph warmup mutates the Python params
        dict as later full-indexer layers run, so capture must explicitly reset
        those first shared layers to a fixed-address copy of the live incoming
        selection before every warmup/capture invocation.
        """
        from ..modules.mla import MLA

        first_attn = next(
            (
                getattr(mod, "attn", None)
                for mod, _inst, _idx in tb_slice
                if isinstance(getattr(mod, "attn", None), MLA)
            ),
            None,
        )
        row_params = params.get("_glm_concurrent_row_params")
        concurrent_rows = (
            row_params
            if params.get("glm_concurrent_segment_graph", False)
            and isinstance(row_params, list)
            and len(row_params) > 1
            else None
        )
        incoming = params.get("_glm_dsa_topk")
        incoming_shape = incoming.shape if incoming is not None else None
        if concurrent_rows is not None:
            row_topks = tuple(rp.get("_glm_dsa_topk") for rp in concurrent_rows)
            if any(topk is None for topk in row_topks):
                incoming = None
                incoming_shape = None
            else:
                shape = row_topks[0].shape
                dtype = row_topks[0].dtype
                if any(topk.shape != shape or topk.dtype != dtype
                       for topk in row_topks):
                    raise RuntimeError(
                        "concurrent segment boundary top-k rows must have one shape"
                    )
                incoming = row_topks[0]
                incoming_shape = (len(row_topks), *shape[1:])
        if (
            first_attn is None
            or getattr(first_attn, "glm_indexer_wq_b", None) is not None
            or incoming is None
        ):
            return None

        dev = torch.device(dev)
        attr = f"_ls_graph_incoming_topk_{dev.index}"
        staged = getattr(self, attr, None)
        if (
            Model_LSMixin._concurrent_graph_enabled()
            and len(incoming_shape) >= 2
        ):
            # Fixed-capacity row backing shared by every bucket width
            # (including the B1 buckets of the same generator); the per-row
            # tail shape (top-k slots) is workload-stable.
            cache = params.get("cache")
            max_rows = max(
                int(getattr(cache, "num_slots", 0) or 0), int(incoming_shape[0])
            )
            full_shape = (max_rows, *incoming_shape[1:])
            if (
                staged is None
                or staged.device != dev
                or staged.dtype != incoming.dtype
                or staged.ndim != len(full_shape)
                or staged.shape[0] < max_rows
                or staged.shape[1:] != tuple(incoming_shape[1:])
            ):
                staged = torch.zeros(full_shape, dtype=incoming.dtype, device=dev)
                setattr(self, attr, staged)
            staged = staged[:incoming_shape[0]]
        elif (
            staged is None
            or staged.device != dev
            or staged.dtype != incoming.dtype
            or staged.shape != incoming_shape
        ):
            staged = torch.empty(incoming_shape, dtype=incoming.dtype, device=dev)
            setattr(self, attr, staged)

        sources = row_topks if concurrent_rows is not None else (incoming,)
        destinations = (
            tuple(staged[row:row + 1] for row in range(len(sources)))
            if concurrent_rows is not None else (staged,)
        )
        for destination, source_topk in zip(destinations, sources):
            cpu_bounce = (
                source_topk.is_cuda
                and dev.type == "cuda"
                and source_topk.device != dev
                and should_cpu_bounce_cuda_pair(
                    source_topk.device.index,
                    dev.index,
                    force_env="GLM_DSA_TOPK_CPU_BOUNCE",
                    pairs_env="GLM_DSA_TOPK_CPU_BOUNCE_PAIRS",
                )
            )
            if Model_LSMixin._seg_async_stage_enabled():
                if cpu_bounce:
                    Model_LSMixin._seg_async_bounce_into(
                        self, destination, source_topk
                    )
                elif source_topk.is_cuda:
                    destination.copy_(source_topk, non_blocking=True)
                else:
                    Model_LSMixin._seg_async_copy_into(
                        self, destination, source_topk
                    )
            else:
                if source_topk.device != dev and source_topk.is_cuda:
                    torch.cuda.synchronize(source_topk.device)
                source = source_topk.cpu() if cpu_bounce else source_topk
                destination.copy_(source, non_blocking=False)
        if concurrent_rows is None:
            boundary = {
                "topk": staged,
                "reused": params.get("_glm_dsa_topk_reused", False),
                "pos": params.get("_glm_dsa_topk_pos", -1),
                "meta": dict(params.get("_glm_dsa_topk_meta", {})),
            }
        else:
            boundary = {
                "topk": staged,
                "rows": tuple(
                    {
                        "reused": rp.get("_glm_dsa_topk_reused", False),
                        "pos": rp.get("_glm_dsa_topk_pos", -1),
                        "meta": dict(rp.get("_glm_dsa_topk_meta", {})),
                    }
                    for rp in concurrent_rows
                ),
            }
        Model_LSMixin._decode_graph_restore_incoming_topk(params, boundary)
        return boundary

    @staticmethod
    def _decode_graph_restore_incoming_topk(params, boundary):
        rows = boundary.get("rows")
        if rows is not None:
            row_params = params.get("_glm_concurrent_row_params")
            if row_params is None or len(row_params) != len(rows):
                raise RuntimeError(
                    "concurrent segment boundary row state changed during graph use"
                )
            for row, (rp, state) in enumerate(zip(row_params, rows)):
                rp["_glm_dsa_topk"] = boundary["topk"][row:row + 1]
                rp["_glm_dsa_topk_reused"] = state["reused"]
                rp["_glm_dsa_topk_pos"] = state["pos"]
                rp["_glm_dsa_topk_meta"] = state["meta"]
            return
        params["_glm_dsa_topk"] = boundary["topk"]
        params["_glm_dsa_topk_reused"] = boundary["reused"]
        params["_glm_dsa_topk_pos"] = boundary["pos"]
        params["_glm_dsa_topk_meta"] = boundary["meta"]

    @staticmethod
    def _decode_graph_publish_outgoing_topk(params, graph_state, live_T):
        """Republish graph-produced IndexCache state for the next LS segment."""
        outgoing_rows = graph_state.get("outgoing_batch_rows")
        if outgoing_rows is not None:
            row_params = params.get("_glm_concurrent_row_params")
            if row_params is None or len(row_params) != len(outgoing_rows):
                raise RuntimeError(
                    "concurrent segment graph outgoing row state is unavailable"
                )
            has_full = graph_state.get("outgoing_has_full_indexer", False)
            for rp, state, row_T in zip(row_params, outgoing_rows, live_T):
                outgoing = state.get("topk")
                if outgoing is None:
                    continue
                reused = state.get("reused", False)
                pos = state.get("pos", -1)
                meta = dict(state.get("meta", {}))
                if has_full:
                    reused = False
                    pos = int(row_T) - 1
                    meta["producer_L"] = int(row_T)
                    meta["producer_pos"] = pos
                    meta["reused"] = False
                rp["_glm_dsa_topk"] = outgoing
                rp["_glm_dsa_topk_reused"] = reused
                rp["_glm_dsa_topk_pos"] = pos
                rp["_glm_dsa_topk_meta"] = meta
                if os.environ.get("GLM_DSA_GATHER_BOUNDS_CHECK", "0") != "0":
                    invalid = (outgoing < 0) | (outgoing >= int(row_T))
                    if invalid.any().item():
                        raise RuntimeError(
                            "concurrent segment graph top-k is out of bounds: "
                            f"live_T={int(row_T)} min={int(outgoing.min().item())} "
                            f"max={int(outgoing.max().item())}"
                        )
            return
        for attn, topk in graph_state.get("full_indexer_topks", ()):
            if topk is not None:
                attn._glm_idx_cached_topk = topk
                attn._glm_idx_cached_topk_pos = live_T - 1
        outgoing = graph_state.get("outgoing_topk")
        if outgoing is None:
            return
        reused = graph_state.get("outgoing_topk_reused", False)
        pos = graph_state.get("outgoing_topk_pos", -1)
        meta = dict(graph_state.get("outgoing_topk_meta", {}))
        if graph_state.get("outgoing_has_full_indexer", False):
            reused = False
            pos = live_T - 1
            meta["producer_L"] = live_T
            meta["producer_pos"] = pos
            meta["reused"] = False
        params["_glm_dsa_topk"] = outgoing
        params["_glm_dsa_topk_reused"] = reused
        params["_glm_dsa_topk_pos"] = pos
        params["_glm_dsa_topk_meta"] = meta

    def _decode_graph_set_static_positions(self, params, dev):
        """Make RoPE positions graph-safe for the segment graph.

        The generator builds fresh cache_seqlens/positions tensors for each
        forward. If the captured graph reads those directly, replay keeps the
        capture-time tensor address. Copy the live value into a fixed-address
        per-segment tensor and point params["positions"] at it before
        capture/replay.
        """
        src = params.get("_ls_graph_positions_source", None)
        if src is None:
            src = params.get("positions", None)
        if src is None:
            src = params.get("cache_seqlens", None)
        if src is None:
            return
        attr = f"_ls_graph_positions_{dev.index}"
        static_pos = getattr(self, attr, None)
        if Model_LSMixin._concurrent_graph_enabled() and src.ndim == 1:
            # Fixed-capacity row backing shared by every bucket width; see
            # _decode_graph_stage_block_table. The B1-return IndexKernel OOB
            # of 2026-07-15 is exactly a replay reading a freed per-shape
            # positions tensor after a width transition reallocated it.
            cache = params.get("cache")
            max_rows = max(
                int(getattr(cache, "num_slots", 0) or 0), int(src.shape[0])
            )
            if (
                static_pos is None or
                static_pos.device != dev or
                static_pos.dtype != src.dtype or
                static_pos.ndim != 1 or
                static_pos.shape[0] < max_rows
            ):
                static_pos = torch.zeros(max_rows, dtype = src.dtype, device = dev)
                setattr(self, attr, static_pos)
            dst = static_pos[:src.shape[0]]
            if Model_LSMixin._seg_async_stage_enabled():
                Model_LSMixin._seg_async_copy_into(self, dst, src)
            else:
                dst.copy_(src, non_blocking = False)
            static_pos = dst
        else:
            if (
                static_pos is None or
                static_pos.device != dev or
                static_pos.dtype != src.dtype or
                static_pos.shape != src.shape
            ):
                static_pos = torch.empty(src.shape, dtype = src.dtype, device = dev)
                setattr(self, attr, static_pos)
            if Model_LSMixin._seg_async_stage_enabled():
                Model_LSMixin._seg_async_copy_into(self, static_pos, src)
            else:
                static_pos.copy_(src, non_blocking = False)
        params["positions"] = static_pos
        if "dev_cache" in params:
            params["dev_cache"].pop(f"positions[{str(dev)}]", None)

    def _decode_graph_set_static_position_ids(self, params, dev):
        """Make RoPE position_ids graph-safe for multi-token TV windows."""
        src = params.get("_ls_graph_position_ids_source", None)
        if src is None:
            return
        attr = f"_ls_graph_position_ids_{dev.index}"
        static_pos_ids = getattr(self, attr, None)
        if (
            static_pos_ids is None or
            static_pos_ids.device != dev or
            static_pos_ids.dtype != src.dtype or
            static_pos_ids.shape != src.shape
        ):
            static_pos_ids = torch.empty(src.shape, dtype = src.dtype, device = dev)
            setattr(self, attr, static_pos_ids)
        if Model_LSMixin._seg_async_stage_enabled():
            Model_LSMixin._seg_async_copy_into(self, static_pos_ids, src)
        else:
            static_pos_ids.copy_(src, non_blocking = False)
        params["position_ids"] = static_pos_ids
        params["positions"] = None
        if "dev_cache" in params:
            params["dev_cache"].pop(f"position_ids[{str(dev)}]", None)
            params["dev_cache"].pop(f"positions[{str(dev)}]", None)

    @staticmethod
    def _decode_graph_state_mode():
        shared = os.environ.get("GLM_DECODE_SEGMENT_STATE_SHARED", "0") == "1"
        coalesced = os.environ.get("GLM_DECODE_SEGMENT_STATE_COALESCED", "0") == "1"
        if shared and coalesced:
            raise RuntimeError(
                "GLM_DECODE_SEGMENT_STATE_SHARED and "
                "GLM_DECODE_SEGMENT_STATE_COALESCED are mutually exclusive"
            )
        return "coalesced" if coalesced else "shared" if shared else "legacy"

    @staticmethod
    def _decode_graph_set_per_token(tb_slice, params, dev, rows = 1):
        """Eagerly set the per-window-varying scalars (T, cs) on every MLA module
        in the segment's transformer-block slice, before graph capture/replay.

        T (= cs + rows) drives padded attention/indexer masks and b12x active
        lengths; cs drives graph-safe latent, packed-cache, and indexer-cache
        writes. Both live in fixed-address device tensors that the graph reads
        on replay, so they must be written eagerly here.

        Returns the current bucket width W (power-of-2, clamped to cache cap) so
        the caller can key its length-bucketed graph cache."""
        from ..modules.mla import MLA, _cache_seqlen_host
        rows = int(rows)
        if rows < 1:
            raise ValueError("segment graph rows must be at least 1")
        cs = _cache_seqlen_host(params)   # sync-free host read
        T = cs + rows
        attns = []
        for mod, _inst, _idx in tb_slice:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                attns.append(attn)
        if not attns:
            # No MLA decode-graph modules in this segment (e.g. embed/norm only);
            # use a dummy key so the graph cache still works.
            return 0

        # Production keeps validated per-layer fills. Shared pointer aliasing
        # remains diagnostic-only; coalesced mode updates private layer slices
        # in one launch without changing the captured pointer topology.
        state_mode = Model_LSMixin._decode_graph_state_mode()
        if state_mode == "legacy":
            for attn in attns:
                attn._segment_graph_unbind_state()
                attn._decode_graph_set_T(T)
                attn._decode_graph_set_cs(cs)
                attn._segment_graph_set_sparse_state(T)
                attn._segment_graph_active = True
            return attns[0]._decode_graph_bucket(T)

        owner = attns[0]
        if state_mode == "coalesced":
            T_all, cs_all, active_all, topk_all = \
                owner._segment_graph_ensure_coalesced_state(attns, dev, T)
            if dev.type == "cuda":
                from ..ext import exllamav3_ext as ext
                ext.glm_decode_state_set_many(T_all, cs_all, active_all, topk_all, T)
            else:
                T_all.fill_(T)
                cs_all.fill_(cs)
                active_all.copy_(torch.minimum(topk_all, torch.full_like(topk_all, T)))
            for attn in attns:
                attn._segment_graph_active = True
            return owner._decode_graph_bucket(T)

        owner._ensure_decode_graph_T(dev)
        owner._ensure_latent_graph_idx(dev)
        active_dev = owner._segment_graph_state_active
        if active_dev is None or active_dev.device != dev:
            active_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        T_dev = owner._decode_graph_T
        cs_dev = owner._latent_graph_idx
        topk = max(attn.glm_indexer_topk for attn in attns)
        if dev.type == "cuda":
            from ..ext import exllamav3_ext as ext
            ext.glm_decode_state_set(T_dev, cs_dev, active_dev, T, topk)
        else:
            T_dev.fill_(T)
            cs_dev.fill_(cs)
            active_dev.fill_(min(T, topk))

        for attn in attns:
            attn._segment_graph_bind_shared_state(T_dev, cs_dev, active_dev, T)
            attn._segment_graph_active = True
        return owner._decode_graph_bucket(T)

    def _decode_graph_set_per_batch(
        self, tb_slice, params, dev, batch_size, *, seqlen=1
    ):
        """Stage fixed-address [layer, request] state for a B-bucket graph."""
        from ..constants import PAGE_SIZE
        from ..modules.mla import MLA

        batch_size = int(batch_size)
        if int(seqlen) != 1:
            raise RuntimeError(
                "concurrent segment graphs support decode seqlen=1 only"
            )
        cache_seqlens = params.get("cache_seqlens")
        if cache_seqlens is None or cache_seqlens.numel() != batch_size:
            raise RuntimeError(
                "concurrent segment graph requires one cache length per request"
            )
        if cache_seqlens.device.type != "cpu":
            raise RuntimeError(
                "concurrent segment graph cache lengths must remain CPU staged"
            )
        cs_values = tuple(int(value) for value in cache_seqlens.tolist())
        live_T = tuple(value + 1 for value in cs_values)
        attns = [
            getattr(mod, "attn", None)
            for mod, _inst, _idx in tb_slice
            if isinstance(getattr(mod, "attn", None), MLA)
        ]
        if not attns:
            return live_T, tuple(0 for _ in live_T)

        owner = attns[0]
        workspace_rows = int(getattr(params.get("cache"), "num_slots", batch_size))
        T_all, cs_all, active_all, topk_all = \
            owner._segment_graph_ensure_batch_state(
                attns, dev, batch_size, capacity=workspace_rows
            )
        if workspace_rows < batch_size:
            raise RuntimeError(
                "concurrent segment graph cache has fewer slots than the active "
                f"B bucket: batch={batch_size} cache_slots={workspace_rows}"
            )
        if (
            os.environ.get("GLM_IDX_SCORE_KERNEL", "0") == "1"
            or os.environ.get("GLM_IDX_TAIL_GRAPH", "0") == "1"
        ):
            raise RuntimeError(
                "concurrent segment graphs require the captured Torch indexer "
                "tail; score and tail indexer kernels are unsupported"
            )
        for attn in attns:
            kcache = getattr(attn, "_glm_idx_kcache", None)
            if kcache is None:
                continue
            slab_capacity = int(kcache.shape[0]) // workspace_rows
            if (
                attn._glm_idx_slab_rows != workspace_rows
                or attn._glm_idx_slab_capacity != slab_capacity
                or attn._glm_idx_slab_owners is None
            ):
                raise RuntimeError(
                    "concurrent segment graph requires an eager slab ownership "
                    "transition before replay"
                )
            if (
                attn._idx_score_out is None
                or attn._idx_score_out.shape[0] < slab_capacity
            ):
                # Grow-only and sized for the whole workspace so batch and
                # single-sequence modes share one stable allocation (a per-mode
                # realloc changes a pointer captured by live bucket graphs).
                attn._idx_score_out = torch.empty(
                    int(kcache.shape[0]), dtype=torch.float, device=dev
                )
                attn._idx_score_graph = None
        # The backing arrays are sized for the full row capacity; stage only
        # the live batch width. Rows past batch_size stay stale and are never
        # bound to a graph of this width.
        cs_source = cache_seqlens.to(dtype=torch.int64)
        cs_view = cs_all[:, :batch_size]
        T_view = T_all[:, :batch_size]
        active_view = active_all[:, :batch_size]
        if Model_LSMixin._seg_async_stage_enabled():
            Model_LSMixin._seg_async_copy_into(self, cs_view[0], cs_source)
        else:
            cs_view[0].copy_(cs_source, non_blocking=False)
        if cs_view.shape[0] > 1:
            cs_view[1:].copy_(cs_view[:1].expand_as(cs_view[1:]))
        T_view.copy_(cs_view)
        T_view.add_(1)
        torch.minimum(T_view, topk_all, out=active_view)
        for attn in attns:
            attn._segment_graph_active = True

        block_table = params.get("block_table")
        capacity = (
            int(block_table.shape[1]) * PAGE_SIZE
            if isinstance(block_table, torch.Tensor) and block_table.ndim == 2
            else None
        )
        for attn in attns:
            kcache = getattr(attn, "_glm_idx_kcache", None)
            if kcache is not None and workspace_rows > 1:
                slab_capacity = int(kcache.shape[0]) // workspace_rows
                capacity = slab_capacity if capacity is None else min(
                    capacity, slab_capacity
                )
        if capacity is not None and max(live_T) > capacity:
            raise RuntimeError(
                "concurrent segment graph cache capacity exceeded: "
                f"live_T={max(live_T)} capacity={capacity}"
            )
        buckets = tuple(
            owner._decode_graph_bucket(value, capacity) for value in live_T
        )
        return live_T, buckets
