from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable
import torch
import yaml

from .config import Config
from ..util.memory import free_mem
from ..util.tensor import g_tensor_cache
from .model_tp_shared import SMProducer


# Params keys that each TP forward rewrites in place (prepare_inputs_for_tp + the in-process output-device
# pseudo-worker). Segmented execution snapshots/restores them around every TP segment forward so later segments
# (TP or layer-split) see the originals. Same set as the hybrid PP+TP path.
_SEGMENT_TP_PARAM_KEYS = (
    "cache",
    "block_table",
    "cache_seqlens",
    "positions",
    "position_ids",
    "indexed_embeddings",
)


@dataclass
class SegmentSpec:
    """One parsed entry from the topology YAML, before it is compiled against a concrete model."""

    kind: str                       # "tp" | "ls"
    name: str
    layers: tuple[int, int]         # inner transformer layer range, [start, end)
    devices: list[int]
    output_device: int | None       # tp only
    include_epilog: bool | None     # None -> default to True on the last segment
    options: dict = field(default_factory=dict)  # normalized: moe_tensor_split, tp_backend, tp_dev_limits


@dataclass
class TPContext:
    """
    A captured tensor-parallel worker context.

    The current TP implementation keeps all worker state on the Model singleton (active_devices, mp_children,
    plan, ...). Segmented topology creates one such context per TP segment and swaps it back into the singleton
    fields before dispatching to that segment. This is the minimal-surgery path described in the handover; it
    avoids a full TPContext refactor while still giving every segment its own independent worker pool and
    CUDA-memory ownership.
    """

    active_devices: list
    mp_children: list
    mp_parent_conn: list
    mp_child_conn: list
    tp_output_device: int
    tp_producer: SMProducer
    plan: dict
    tp_backend: str
    modules: list


@dataclass
class ModelSegment:
    """A compiled segment: a contiguous slice of self.modules bound to a device set."""

    kind: str                       # "tp" | "ls"
    name: str
    modules: list                   # self.modules subset for this segment
    fwd_modules: list               # (module, instance, idx) subset for layer-split forward/prefill
    devices: list[int]
    output_device: int | None
    layer_range: tuple[int, int]    # inner transformer layer range, [start, end)
    is_last: bool
    last_kv_idx: int = -1           # regional last KV module index within this segment's self.modules slice
    tp_context: TPContext | None = None
    tp_dev_limits: dict | None = None
    tp_backend: str = "native"
    tp_options: dict = field(default_factory=dict)


def parse_segment_topology(path: str) -> list[SegmentSpec]:
    """
    Parse a segment topology YAML file into a list of SegmentSpec.

    Example YAML:

        segments:
          - kind: tp
            name: front
            devices: [0, 1]
            layers: [0, 40]            # inner transformer layers, [start, end)
            output_device: 0
            options:
              moe_tensor_split: true
              tp_backend: nccl
              tp_dev_limits: {attn: 2, moe: 2, mlp: 2, linear: 2}
          - kind: ls
            name: tail
            devices: [4]
            layers: [40, 60]
            include_epilog: true
    """
    with open(path, "r") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict) or "segments" not in doc:
        raise ValueError(f"Segment topology {path} must be a mapping with a top-level 'segments' list")
    raw = doc["segments"]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Segment topology {path} 'segments' must be a non-empty list")

    specs: list[SegmentSpec] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"segment #{i} in {path} must be a mapping")
        kind = entry.get("kind")
        if kind not in ("tp", "ls"):
            raise ValueError(f"segment #{i} 'kind' must be 'tp' or 'ls', got {kind!r}")
        layers = entry.get("layers")
        if not isinstance(layers, (list, tuple)) or len(layers) != 2:
            raise ValueError(f"segment #{i} 'layers' must be a [start, end) pair")
        layers = (int(layers[0]), int(layers[1]))
        devices = entry.get("devices")
        if not isinstance(devices, (list, tuple)) or not devices:
            raise ValueError(f"segment #{i} 'devices' must be a non-empty list")
        devices = [int(d) for d in devices]
        output_device = entry.get("output_device")
        if output_device is not None:
            output_device = int(output_device)

        options = entry.get("options") or {}
        norm_opts: dict = {"moe_tensor_split": bool(options.get("moe_tensor_split", False))}
        if "tp_backend" in options:
            norm_opts["tp_backend"] = str(options["tp_backend"])
        tp_dev_limits = options.get("tp_dev_limits")
        if tp_dev_limits is not None:
            tp_dev_limits = {str(k): int(v) for k, v in tp_dev_limits.items()}
            norm_opts["tp_dev_limits"] = tp_dev_limits

        specs.append(SegmentSpec(
            kind=kind,
            name=str(entry.get("name", f"seg{i}")),
            layers=layers,
            devices=devices,
            output_device=output_device,
            include_epilog=entry.get("include_epilog"),
            options=norm_opts,
        ))
    return specs


def _num_inner_layers(model) -> int:
    """Number of inner transformer layers, derived from first_block_idx + last_kv_module_idx."""
    first_block = model.first_block_idx if model.first_block_idx is not None else 0
    if model.last_kv_module_idx is not None:
        return model.last_kv_module_idx - first_block + 1
    # Fallback: count distinct inner layer indices.
    idxs = {m.layer_idx for m in model.modules if m.layer_idx is not None}
    return len(idxs)


def compile_segments(model, specs: list[SegmentSpec]) -> list[ModelSegment]:
    """
    Compile parsed specs into ModelSegments bound to model.modules / model.fwd_modules, and validate the topology.

    Layer ranges in the YAML are inner transformer layer indices. The embedding (prolog) belongs to the first
    segment; the final norm + lm_head (epilog) belong to the last segment when include_epilog is set.
    """
    modules = model.modules
    first_block = model.first_block_idx if model.first_block_idx is not None else 0
    num_inner = _num_inner_layers(model)
    n_mods = len(modules)
    n_specs = len(specs)

    # --- validate layer ranges (contiguous, complete, non-empty) ---
    prev_end = 0
    for i, spec in enumerate(specs):
        s, e = spec.layers
        if not (0 <= s < e):
            raise ValueError(f"segment '{spec.name}': layers {spec.layers} must satisfy 0 <= start < end")
        if i == 0 and s != 0:
            raise ValueError(f"first segment '{spec.name}' must start at layer 0, got {s}")
        if s != prev_end:
            raise ValueError(
                f"segment '{spec.name}': layer range {spec.layers} is not contiguous with previous end {prev_end}"
            )
        prev_end = e
    if prev_end != num_inner:
        raise ValueError(
            f"segment layer ranges cover [0, {prev_end}) but model has {num_inner} inner layers; "
            f"ranges must cover every inner layer exactly once"
        )

    # --- validate epilog placement ---
    for i, spec in enumerate(specs):
        is_last = i == n_specs - 1
        inc = spec.include_epilog
        if inc is True and not is_last:
            raise ValueError(f"segment '{spec.name}': include_epilog is only valid on the last segment")
    last_inc = specs[-1].include_epilog
    if last_inc is False:
        raise ValueError("last segment must include the epilog (final norm + lm_head); set include_epilog: true")
    if last_inc is None:
        specs[-1].include_epilog = True

    # --- multi-TP-segment support ---
    # Only a single tensor-parallel segment is currently supported. The TP output device runs in-process as a
    # pseudo-worker, which means the main process IS a rank in that segment's process group. A second TP segment
    # would need its own in-process output rank bound to a different CUDA device, which a single process cannot
    # do (one current CUDA context per process). Supporting multiple TP segments requires spawning a real worker
    # for every output device so the main process holds no rank at all; that is future work. Fail fast here so
    # the limitation is explicit rather than a silent hang.
    tp_count = sum(1 for spec in specs if spec.kind == "tp")
    if tp_count > 1:
        raise ValueError(
            "Segmented topology currently supports at most one tensor-parallel (tp) segment; "
            f"found {tp_count}. Multiple TP segments require a real spawned output worker per segment "
            "(not yet implemented)."
        )

    # --- build segments ---
    segments: list[ModelSegment] = []
    used_devices: set[int] = set()
    for i, spec in enumerate(specs):
        is_last = i == n_specs - 1
        s, e = spec.layers

        # no GPU reuse across segments
        for d in spec.devices:
            if d in used_devices:
                raise ValueError(f"segment '{spec.name}': GPU {d} is reused by an earlier segment")
            used_devices.add(d)

        if spec.kind == "tp" and spec.output_device is not None and spec.output_device not in spec.devices:
            raise ValueError(f"segment '{spec.name}': output_device {spec.output_device} not in devices {spec.devices}")

        # module slice in self.modules
        start = 0 if i == 0 else first_block + s
        end = n_mods if (is_last and spec.include_epilog) else first_block + e
        if end <= start:
            raise ValueError(f"segment '{spec.name}': empty module slice [{start}, {end})")
        seg_modules = modules[start:end]
        seg_fwd = [entry for entry in model.fwd_modules if start <= entry[2] < end]

        # regional last KV module index within this segment's self.modules slice
        last_kv = -1
        for j, m in enumerate(seg_modules):
            if m.all_cache_modules():
                last_kv = j

        seg = ModelSegment(
            kind=spec.kind,
            name=spec.name,
            modules=seg_modules,
            fwd_modules=seg_fwd,
            devices=list(spec.devices),
            output_device=spec.output_device,
            layer_range=(s, e),
            is_last=is_last,
            last_kv_idx=last_kv,
            tp_backend=spec.options.get("tp_backend", "native"),
            tp_dev_limits=spec.options.get("tp_dev_limits"),
            tp_options={k: v for k, v in spec.options.items() if k != "tp_backend" and k != "tp_dev_limits"},
        )
        segments.append(seg)

    return segments


class Model_SegmentedMixin:

    def __init__(self):
        # Segmented pipeline + tensor-parallel topology: arbitrary interleaving of whole-layer (ls) and
        # tensor-parallel-layer (tp) segments. See HANDOVER_SEGMENTED_PP_TP_TOPOLOGY.md.
        self.loaded_segmented = False
        self.segments: list[ModelSegment] = []
        self.segment_topology: str | None = None
        super().__init__()

    # ----------------------------------------------------------------------------------------------
    # TP singleton context capture / restore
    # ----------------------------------------------------------------------------------------------

    def _capture_tp_context(self, modules: list) -> TPContext:
        return TPContext(
            active_devices=list(self.active_devices),
            mp_children=self.mp_children,
            mp_parent_conn=self.mp_parent_conn,
            mp_child_conn=self.mp_child_conn,
            tp_output_device=self.tp_output_device,
            tp_producer=self.tp_producer,
            plan=self.plan,
            tp_backend=self.tp_backend,
            modules=modules,
        )

    def _clear_tp_singleton(self):
        self.active_devices = []
        self.mp_children = []
        self.mp_parent_conn = []
        self.mp_child_conn = []
        self.tp_output_device = None
        self.tp_producer = None
        self.plan = None
        self.tp_backend = None
        self.loaded_tp = False

    def _install_tp_context(self, ctx: TPContext):
        self.active_devices = ctx.active_devices
        self.mp_children = ctx.mp_children
        self.mp_parent_conn = ctx.mp_parent_conn
        self.mp_child_conn = ctx.mp_child_conn
        self.tp_output_device = ctx.tp_output_device
        self.tp_producer = ctx.tp_producer
        self.plan = ctx.plan
        self.tp_backend = ctx.tp_backend
        self.loaded_tp = True

    def _segment_tp_contexts(self) -> list[TPContext] | None:
        """Return all TP contexts when running segmented, else None (caller should use the singleton path)."""
        if not self.loaded_segmented:
            return None
        return [seg.tp_context for seg in self.segments if seg.kind == "tp" and seg.tp_context is not None]

    # ----------------------------------------------------------------------------------------------
    # Loader
    # ----------------------------------------------------------------------------------------------

    def _load_segmented(
        self,
        topology_yaml: str,
        progressbar: bool,
        reserve_per_device: list[int] | None,
        use_per_device: list[int] | None,
        active_devices: list[int],
        max_chunk_size: int,
        max_output_size: int,
        max_output_factor: int,
        callback_sync: Callable[[int, int], None] | None,
        generator: bool,
        verbose: bool,
        max_batch_size: int,
        autosplit_no_forward: bool,
    ):
        """
        Load a model in segmented pipeline+tensor-parallel topology.

        Each segment is a contiguous range of inner transformer layers. ``tp`` segments load tensor-parallel on
        their device group via the existing ``_load_tp`` path (their worker state is captured into a TPContext and
        the singleton is cleared for the next segment). ``ls`` segments load whole layers via the existing
        ``_load_autosplit`` path. GPU ownership is disjoint across segments by construction (validated up front),
        and every segment boundary is a full hidden-state handoff.

        Only the last segment closes the SafetensorsCollection so earlier segments can still read weights.
        """
        specs = parse_segment_topology(topology_yaml)

        # validate segment devices are all declared active devices
        for spec in specs:
            for d in spec.devices:
                if d not in active_devices:
                    raise ValueError(
                        f"segment '{spec.name}' device {d} is not an active device (active={active_devices})"
                    )

        segments = compile_segments(self, specs)

        print(
            f"[segmented] topology={topology_yaml} segments={len(segments)} "
            f"inner_layers=[0,{_num_inner_layers(self)})",
            flush=True,
        )
        for seg in segments:
            extra = ""
            if seg.kind == "tp":
                extra = f" output_device={seg.output_device} backend={seg.tp_backend} opts={seg.tp_options}"
            print(
                f"[segmented]   {seg.name}: kind={seg.kind} layers={seg.layer_range} "
                f"devices={seg.devices} modules={len(seg.modules)}{extra}{' +epilog' if seg.is_last and seg.kind == 'ls' else ''}",
                flush=True,
            )

        self.segments = segments
        self.segment_topology = topology_yaml

        last_i = len(segments) - 1
        for i, seg in enumerate(segments):
            is_last = i == last_i
            close_stc = is_last

            if seg.kind == "tp":
                # Temporarily install this segment's devices as the TP active set; _load_tp reorders with the
                # output device last and creates its own worker context.
                self.active_devices = list(seg.devices)
                # _load_tp requires a clean singleton (create_tp_context asserts empty mp_* fields).
                self.mp_children = []
                self.mp_parent_conn = []
                self.mp_child_conn = []
                self.loaded_tp = False

                yield from self._load_tp(
                    progressbar,
                    reserve_per_device,
                    use_per_device,
                    list(seg.devices),
                    max_chunk_size,
                    max_output_size,
                    max_output_factor,
                    callback_sync,
                    generator,
                    seg.output_device,
                    self.config,
                    seg.modules,
                    seg.tp_dev_limits,
                    seg.tp_backend,
                    verbose,
                    seg.tp_options,
                    close_stc=close_stc,
                )
                seg.tp_context = self._capture_tp_context(seg.modules)
                self._clear_tp_singleton()
            else:  # ls
                # The first segment (and only the first) starts from token IDs because it owns the embedding.
                if i == 0:
                    initial_dummy_shape = None
                    initial_dummy_dtype = None
                else:
                    initial_dummy_shape = (1, max_chunk_size, self.config.hidden_size)
                    initial_dummy_dtype = torch.float

                yield from self._load_autosplit(
                    progressbar,
                    reserve_per_device,
                    use_per_device,
                    list(seg.devices),
                    max_chunk_size,
                    max_output_size,
                    max_output_factor,
                    callback_sync,
                    generator,
                    self.config,
                    seg.modules,
                    verbose,
                    max_batch_size,
                    self.cache_weakrefs,
                    autosplit_no_forward,
                    initial_dummy_shape,
                    initial_dummy_dtype,
                    close_stc=close_stc,
                )

        self.loaded_segmented = True
        # Keep model-level loaded_tp True so cache page-copy / rotate routing goes through the TP paths, which
        # fan out to every segment's TP context.
        self.loaded_tp = True
        self.output_device = self.modules[-1].device

        # Replace the per-segment atexit registrations from create_tp_context with a single segmented destroyer.
        from .model_tp import cleanupper
        while self.destroy_tp_context in cleanupper.atexit_fns:
            cleanupper.unregister_atexit(self.destroy_tp_context)
        cleanupper.register_atexit(self._destroy_all_segment_tp_contexts)

        print(
            f"[segmented] loaded. output_device={self.output_device}",
            flush=True,
        )

        if generator:
            yield

    # ----------------------------------------------------------------------------------------------
    # Forward / prefill
    # ----------------------------------------------------------------------------------------------

    def _forward_tp_segment(self, seg: ModelSegment, x: torch.Tensor, params: dict, return_hidden: bool):
        self._install_tp_context(seg.tp_context)
        saved = {k: params[k] for k in _SEGMENT_TP_PARAM_KEYS if k in params}
        y = self.forward_tp(x, params, seg.last_kv_idx, seg.modules, return_hidden=return_hidden)
        params.update(saved)
        return y

    def forward_segmented(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        last_i = len(self.segments) - 1
        for i, seg in enumerate(self.segments):
            if seg.kind == "tp":
                # Non-last TP segments return the full hidden state on their output device; the last TP segment
                # returns gathered logits (its lm_head owns logits_output, so an OutputGather is appended).
                return_hidden = i != last_i
                x = self._forward_tp_segment(seg, x, params, return_hidden=return_hidden)
            else:
                x = self.forward_ls(x, params, fwd_modules=seg.fwd_modules)
        return x

    def prefill_segmented(self, x: torch.Tensor, params: dict | None = None):
        """
        Segmented prompt prefill.

        Any segment before the global last KV-bearing layer must run as a full forward so it returns the full
        residual stream for the next segment (and still writes its K/V cache by sequence length). Only the final
        segment contains the global last KV layer: if it is a layer-split segment it uses prefill_ls (early stop at
        the last KV module); if it is a TP segment it uses prefill_tp (same early stop). All TP segments run their
        attention fully so K/V is populated correctly regardless of the block-level prefill flag.
        """
        last_i = len(self.segments) - 1
        for i, seg in enumerate(self.segments):
            is_last = i == last_i
            if seg.kind == "tp":
                if is_last:
                    self._install_tp_context(seg.tp_context)
                    saved = {k: params[k] for k in _SEGMENT_TP_PARAM_KEYS if k in params}
                    self.prefill_tp(x, params, seg.last_kv_idx, seg.modules)
                    params.update(saved)
                else:
                    x = self._forward_tp_segment(seg, x, params, return_hidden=True)
            else:
                if is_last:
                    self.prefill_ls(x, params, fwd_modules=seg.fwd_modules)
                else:
                    x = self.forward_ls(x, params, fwd_modules=seg.fwd_modules)
            if is_last:
                break
        return None

    # ----------------------------------------------------------------------------------------------
    # Cache fanout: dispatch to every TP context, not just the singleton
    # ----------------------------------------------------------------------------------------------

    def tp_cache_page_copy(self, cache_id: int, from_page: int, to_page: int, num_tokens: int):
        ctxs = self._segment_tp_contexts()
        if ctxs is None:
            return super().tp_cache_page_copy(cache_id, from_page, to_page, num_tokens)
        for ctx in ctxs:
            self._install_tp_context(ctx)
            super().tp_cache_page_copy(cache_id, from_page, to_page, num_tokens)

    def tp_rotate_cache_pages(self, cache_id: int, all_rotations: torch.Tensor):
        ctxs = self._segment_tp_contexts()
        if ctxs is None:
            return super().tp_rotate_cache_pages(cache_id, all_rotations)
        for ctx in ctxs:
            self._install_tp_context(ctx)
            super().tp_rotate_cache_pages(cache_id, all_rotations)

    def tp_dispatch_all(self, func, args):
        ctxs = self._segment_tp_contexts()
        if ctxs is None:
            return super().tp_dispatch_all(func, args)
        for ctx in ctxs:
            self._install_tp_context(ctx)
            super().tp_dispatch_all(func, args)

    # ----------------------------------------------------------------------------------------------
    # Unload / cleanup
    # ----------------------------------------------------------------------------------------------

    def _destroy_all_segment_tp_contexts(self):
        for seg in self.segments:
            if seg.kind == "tp" and seg.tp_context is not None:
                try:
                    self._install_tp_context(seg.tp_context)
                    self.destroy_tp_context()
                except Exception as e:
                    print(f"[segmented] warning: error destroying TP context for '{seg.name}': {e}", flush=True)
                seg.tp_context = None
        self._clear_tp_singleton()

    def _unload_segmented(self):
        from .model_tp import cleanupper
        self._destroy_all_segment_tp_contexts()
        cleanupper.unregister_atexit(self._destroy_all_segment_tp_contexts)
        self.loaded_segmented = False
        self.loaded_tp = False
        self.segments = []
