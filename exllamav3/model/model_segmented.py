from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable
import os
import threading
import torch
import yaml

from .config import Config
from ..util.memory import free_mem
from ..util.cuda_xfer import should_cpu_bounce_cuda_pair
from ..util.tensor import g_tensor_cache, get_for_device
from .model_tp_shared import SMProducer


# Params keys that each TP forward rewrites in place (prepare_inputs_for_tp + the in-process output-device
# pseudo-worker). Segmented execution snapshots/restores them around every TP segment forward so later segments
# (TP or layer-split) see the originals. Same set as the hybrid PP+TP path.
_SEGMENT_TP_PARAM_KEYS = (
    "cache",
    "block_table",
    "cache_seqlens",
    "position_ids",
    "positions",
    "indexed_embeddings",
    "_glm_dsa_topk",
)


@dataclass
class SegmentSpec:
    """One parsed entry from the topology YAML, before it is compiled against a concrete model."""

    kind: str                       # "tp" | "ls" | "ep"
    name: str
    layers: tuple[int, int]         # inner transformer layer range, [start, end)
    devices: list[int]
    output_device: int | None       # tp only
    include_epilog: bool | None     # None -> default to True on the last segment
    options: dict = field(default_factory=dict)  # normalized: moe_tensor_split, tp_backend, tp_dev_limits, placement_yaml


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
    pseudo_output: bool = True
    return_consumers: dict = field(default_factory=dict)


@dataclass
class ModelSegment:
    """A compiled segment: a contiguous slice of self.modules bound to a device set."""

    kind: str                       # "tp" | "ls" | "ep"
    name: str
    modules: list                   # self.modules subset for this segment
    fwd_modules: list               # (module, instance, idx) subset for layer-split forward/prefill
    devices: list[int]
    output_device: int | None
    layer_range: tuple[int, int]    # inner transformer layer range, [start, end)
    is_last: bool
    owns_epilog: bool = False       # final norm + lm_head are loaded here
    epilog_fwd_modules: list = field(default_factory=list)
    last_kv_idx: int = -1           # regional last KV module index within this segment's self.modules slice
    tp_context: TPContext | None = None
    tp_dev_limits: dict | None = None
    tp_backend: str = "native"
    tp_options: dict = field(default_factory=dict)
    # When True the segment output device runs in-process (single-TP fast path); when False it is a real spawned
    # worker, which is mandatory whenever more than one TP segment exists so the main process holds no rank.
    pseudo_output: bool = True
    ep_runtime: object | None = None


def _pipeline_reused_devices(segments: list[ModelSegment]) -> list[int]:
    """Devices touched by more than one pipeline segment."""
    counts: dict[int, int] = {}
    for seg in segments:
        devices = set(seg.devices)
        if (
            getattr(seg, "kind", None) == "ep"
            and getattr(seg, "tp_options", {}).get("duplicate_peer") is True
            and getattr(seg, "tp_options", {}).get("reuse_peer_in_later_ls") is True
        ):
            # This topology is verifier-only. Prefill and ordinary decode do
            # not touch the duplicate bank, so the later LS owner does not
            # share a live prefill device with the EP segment.
            devices.difference_update(seg.tp_options.get("peer_devices", []))
        for device in devices:
            counts[device] = counts.get(device, 0) + 1
    return sorted(device for device, count in counts.items() if count > 1)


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
        if kind not in ("tp", "ls", "ep"):
            raise ValueError(f"segment #{i} 'kind' must be 'tp', 'ls' or 'ep', got {kind!r}")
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
        if "placement_yaml" in options and options["placement_yaml"]:
            norm_opts["placement_yaml"] = str(options["placement_yaml"])
        tp_dev_limits = options.get("tp_dev_limits")
        if tp_dev_limits is not None:
            tp_dev_limits = {str(k): int(v) for k, v in tp_dev_limits.items()}
            norm_opts["tp_dev_limits"] = tp_dev_limits
        if kind == "ep":
            if len(devices) < 2 or len(set(devices)) != len(devices):
                raise ValueError(f"EP segment #{i} requires at least two distinct devices")
            owner_device = int(options.get(
                "owner_device",
                output_device if output_device is not None else devices[0],
            ))
            raw_peer_devices = options.get("peer_devices")
            if raw_peer_devices is not None:
                if not isinstance(raw_peer_devices, (list, tuple)) or not raw_peer_devices:
                    raise ValueError("EP peer_devices must be a non-empty list")
                peer_devices = [int(device) for device in raw_peer_devices]
            elif "peer_device" in options:
                peer_devices = [int(options["peer_device"])]
            else:
                peer_devices = [device for device in devices if device != owner_device]
            if (
                owner_device not in devices
                or len(peer_devices) != len(devices) - 1
                or set(peer_devices) != set(devices) - {owner_device}
                or len(set(peer_devices)) != len(peer_devices)
            ):
                raise ValueError(
                    f"EP segment #{i} owner/peers must partition devices {devices}"
                )
            if output_device is not None and output_device != owner_device:
                raise ValueError("EP output_device must equal owner_device")
            output_device = owner_device
            norm_opts["owner_device"] = owner_device
            norm_opts["peer_devices"] = peer_devices
            if len(peer_devices) == 1:
                norm_opts["peer_device"] = peer_devices[0]
            norm_opts["force_cpu_bounce"] = bool(
                options.get("force_cpu_bounce", False)
            )
            parallel = str(options.get("parallel", "experts"))
            if parallel != "experts":
                raise ValueError("EP parallel option must be 'experts'")
            norm_opts["parallel"] = parallel
            partition_widths = options.get("expert_partition_widths")
            if partition_widths is not None:
                if not isinstance(partition_widths, (list, tuple)):
                    raise ValueError("EP expert_partition_widths must be a list")
                partition_widths = [int(width) for width in partition_widths]
                if len(partition_widths) != len(devices):
                    raise ValueError(
                        "EP expert_partition_widths must have one owner width and one width per peer"
                    )
                if partition_widths[0] < 0 or any(
                    width <= 0 for width in partition_widths[1:]
                ):
                    raise ValueError(
                        "EP owner expert width may be zero; peer expert widths must be positive"
                    )
                norm_opts["expert_partition_widths"] = partition_widths
            elif len(peer_devices) != 1:
                raise ValueError(
                    "multi-peer EP requires expert_partition_widths"
                )
            else:
                norm_opts["split_expert"] = int(options.get("split_expert", 128))
            norm_opts["duplicate_peer"] = bool(options.get("duplicate_peer", False))
            norm_opts["reuse_peer_in_later_ls"] = bool(
                options.get("reuse_peer_in_later_ls", False)
            )
            if len(peer_devices) != 1 and (
                norm_opts["duplicate_peer"] or norm_opts["reuse_peer_in_later_ls"]
            ):
                raise ValueError(
                    "multi-peer EP does not support duplicate_peer or reuse_peer_in_later_ls"
                )
            selected_layer_range = options.get("selected_layer_range")
            if selected_layer_range is not None:
                if not isinstance(selected_layer_range, (list, tuple)) or len(selected_layer_range) != 2:
                    raise ValueError("EP selected_layer_range must be a [start, end) pair")
                selected_layer_range = (
                    int(selected_layer_range[0]),
                    int(selected_layer_range[1]),
                )
                if not layers[0] <= selected_layer_range[0] < selected_layer_range[1] <= layers[1]:
                    raise ValueError(
                        f"EP selected_layer_range {selected_layer_range} must be inside segment layers {layers}"
                    )
                norm_opts["selected_layer_range"] = selected_layer_range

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
    segment. By default the final norm + lm_head (epilog) belong to the last segment, but an LS segment may claim
    them explicitly so the output head can live on a faster device without changing transformer-layer placement.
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
    epilog_owners = [i for i, spec in enumerate(specs) if spec.include_epilog is True]
    if len(epilog_owners) > 1:
        names = ", ".join(repr(specs[i].name) for i in epilog_owners)
        raise ValueError(f"exactly one segment may include the epilog; got {names}")
    if not epilog_owners:
        if specs[-1].include_epilog is False:
            raise ValueError("one segment must include the epilog (final norm + lm_head)")
        specs[-1].include_epilog = True
        epilog_owner = n_specs - 1
    else:
        epilog_owner = epilog_owners[0]
    if epilog_owner != n_specs - 1 and specs[epilog_owner].kind not in ("ls", "ep"):
        raise ValueError("a non-final epilog owner must be an ls or ep segment")

    # --- multi-TP-segment support ---
    # The TP backends form one disjoint process group per TP segment (disjoint device sets + disjoint init
    # methods), so multiple concurrent TP segments coexist as long as the MAIN PROCESS is not a rank in any of
    # them. With a single TP segment the validated fast path keeps its output device in-process as a
    # pseudo-worker (pseudo_output=True). With two or more TP segments every output device must be a real
    # spawned worker (pseudo_output=False) so the main process hosts no process-group rank at all; each output
    # worker then returns its result tensors over a dedicated shared-memory return channel.
    tp_count = sum(1 for spec in specs if spec.kind == "tp")
    tp_pseudo_output = (tp_count == 1)
    # Validation/debug knob: force every TP segment to use a real spawned output worker even with a single TP
    # segment, so the real-worker transport path can be proven byte-identical to the pseudo fast path (handover
    # step 2) without needing a second TP segment / extra GPUs.
    if os.environ.get("EXL_TP_FORCE_REAL_OUTPUT") == "1":
        tp_pseudo_output = False

    # --- build segments ---
    segments: list[ModelSegment] = []
    used_devices: dict[int, tuple[int, SegmentSpec]] = {}
    consumed_ep_peers: set[int] = set()
    for i, spec in enumerate(specs):
        is_last = i == n_specs - 1
        s, e = spec.layers

        # GPU ownership is normally disjoint. A capacity-focused no-dup EP
        # segment may explicitly borrow its peer from a later LS segment: only
        # the remote expert bank/runtime live on that peer; ordinary layers
        # remain owned by the later LS segment.
        for d in spec.devices:
            if d in used_devices:
                prev_i, prev_spec = used_devices[d]
                peer_reuse = (
                    prev_i < i
                    and prev_spec.kind == "ep"
                    and spec.kind == "ls"
                    and spec.devices == [d]
                    and prev_spec.options.get("parallel") == "experts"
                    and prev_spec.options.get("peer_device") == d
                    and prev_spec.options.get("reuse_peer_in_later_ls") is True
                    and d not in consumed_ep_peers
                )
                if not peer_reuse:
                    raise ValueError(f"segment '{spec.name}': GPU {d} is reused by an earlier segment")
                consumed_ep_peers.add(d)
            else:
                used_devices[d] = (i, spec)

        if spec.kind in ("tp", "ep") and spec.output_device is not None and spec.output_device not in spec.devices:
            raise ValueError(f"segment '{spec.name}': output_device {spec.output_device} not in devices {spec.devices}")

        # module slice in self.modules
        start = 0 if i == 0 else first_block + s
        owns_epilog = i == epilog_owner
        inner_end = first_block + e
        end = n_mods if (is_last and owns_epilog) else inner_end
        if end <= start:
            raise ValueError(f"segment '{spec.name}': empty module slice [{start}, {end})")
        seg_modules = modules[start:end]
        seg_fwd_end = end if is_last and owns_epilog else inner_end
        seg_fwd = [entry for entry in model.fwd_modules if start <= entry[2] < seg_fwd_end]
        epilog_fwd = []
        if owns_epilog and not is_last:
            epilog_start = first_block + num_inner
            seg_modules = seg_modules + modules[epilog_start:n_mods]
            epilog_fwd = [entry for entry in model.fwd_modules if epilog_start <= entry[2] < n_mods]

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
            owns_epilog=owns_epilog,
            epilog_fwd_modules=epilog_fwd,
            last_kv_idx=last_kv,
            tp_backend=spec.options.get("tp_backend", "native"),
            tp_dev_limits=spec.options.get("tp_dev_limits"),
            tp_options={k: v for k, v in spec.options.items() if k != "tp_backend" and k != "tp_dev_limits"},
            pseudo_output=(tp_pseudo_output if spec.kind == "tp" else True),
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
        self._prefill_graph_lock = threading.Lock()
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
            pseudo_output=self.pseudo_output,
            return_consumers=dict(self.return_consumers),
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
        self.pseudo_output = True
        self.return_consumers = {}

    def _install_tp_context(self, ctx: TPContext):
        self.active_devices = ctx.active_devices
        self.mp_children = ctx.mp_children
        self.mp_parent_conn = ctx.mp_parent_conn
        self.mp_child_conn = ctx.mp_child_conn
        self.tp_output_device = ctx.tp_output_device
        self.tp_producer = ctx.tp_producer
        self.plan = ctx.plan
        self.tp_backend = ctx.tp_backend
        self.pseudo_output = ctx.pseudo_output
        self.return_consumers = ctx.return_consumers
        self.loaded_tp = True

    def _segment_tp_contexts(self) -> list[TPContext] | None:
        """Return all TP contexts when running segmented, else None (caller should use the singleton path)."""
        if not self.loaded_segmented:
            return None
        return [seg.tp_context for seg in self.segments if seg.kind == "tp" and seg.tp_context is not None]

    def _configure_ep_segment(self, seg: ModelSegment, max_chunk_size: int):
        if os.environ.get("GLM_MOE_EP_ISLAND") != "1":
            raise RuntimeError(
                "EP topology requires GLM_MOE_EP_ISLAND=1; unset keeps the default runtime unchanged"
            )

        from ..modules.block_sparse_mlp import BlockSparseMLP, EPIslandRuntime

        moes = []
        seen = set()
        selected_layer_range = seg.tp_options.get("selected_layer_range")
        selected_layer_indices = []
        for top_module in seg.modules:
            top_layer_idx = getattr(top_module, "layer_idx", None)
            for module in top_module:
                if isinstance(module, BlockSparseMLP) and id(module) not in seen:
                    layer_idx = getattr(module, "layer_idx", None)
                    if layer_idx is None:
                        layer_idx = top_layer_idx
                    if selected_layer_range is not None:
                        if layer_idx is None or not selected_layer_range[0] <= layer_idx < selected_layer_range[1]:
                            continue
                    seen.add(id(module))
                    moes.append(module)
                    selected_layer_indices.append(layer_idx)
        if not moes:
            raise RuntimeError(f"EP segment '{seg.name}' contains no block-sparse MoE layers")

        owner_device = torch.device(seg.tp_options["owner_device"])
        peer_devices = [
            torch.device(device) for device in seg.tp_options["peer_devices"]
        ]
        topks = {module.num_experts_per_tok for module in moes}
        hidden_sizes = {module.hidden_size for module in moes}
        if len(topks) != 1 or len(hidden_sizes) != 1:
            raise RuntimeError("EP segment requires one hidden size and one Top-K across its MoE layers")
        topk = topks.pop()
        hidden_size = hidden_sizes.pop()

        runtimes = [
            EPIslandRuntime(
                owner_device = owner_device,
                peer_device = peer_device,
                capacity = max_chunk_size,
                hidden_size = hidden_size,
                num_experts_per_tok = topk,
                force_cpu_bounce = bool(
                    seg.tp_options.get("force_cpu_bounce", False)
                ),
            )
            for peer_device in peer_devices
        ]
        partition_widths = seg.tp_options.get("expert_partition_widths")
        if partition_widths is not None:
            if sum(partition_widths) != moes[0].num_experts:
                raise ValueError(
                    f"EP expert_partition_widths sum to {sum(partition_widths)}, "
                    f"but the MoE has {moes[0].num_experts} experts"
                )
            for module in moes:
                if module.num_experts != moes[0].num_experts:
                    raise RuntimeError(
                        "EP segment requires one expert count across its MoE layers"
                    )
                module.configure_ep_island_group(runtimes, partition_widths)
            split_text = f"expert_partition_widths={partition_widths}"
        else:
            split_value = int(seg.tp_options["split_expert"])
            runtime = runtimes[0]
            for module in moes:
                module.configure_ep_island(
                    runtime,
                    split_value,
                    duplicate_peer = bool(seg.tp_options.get("duplicate_peer", False)),
                    verifier_only = bool(
                        seg.tp_options.get("duplicate_peer", False)
                        and seg.tp_options.get("reuse_peer_in_later_ls", False)
                    ),
                )
            if seg.tp_options.get("duplicate_peer"):
                split_text = (
                    f"experts=owner[0,{moes[0].num_experts})+"
                    f"peer_duplicate[{split_value},{moes[0].num_experts})"
                )
            else:
                split_text = f"experts=[0,{split_value})+[{split_value},{moes[0].num_experts})"
        seg.ep_runtime = runtimes if len(runtimes) > 1 else runtimes[0]
        peer_text = ", ".join(
            f"{device} ({torch.cuda.get_device_name(device)})"
            for device in peer_devices
        )
        transport_text = ",".join(
            "cpu_bounce" if runtime.cpu_bounce else "direct_p2p"
            for runtime in runtimes
        )
        print(
            f"[segmented] EP island {seg.name}: owner={owner_device} "
            f"({torch.cuda.get_device_name(owner_device)}) peers=[{peer_text}] "
            f"{split_text} layers={len(moes)} "
            f"layer_indices={selected_layer_indices} "
            f"capacity={max_chunk_size} "
            f"transport=[{transport_text}]",
            flush = True,
        )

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
            elif seg.kind == "ep":
                extra = f" owner_device={seg.output_device} opts={seg.tp_options}"
            print(
                f"[segmented]   {seg.name}: kind={seg.kind} layers={seg.layer_range} "
                f"devices={seg.devices} modules={len(seg.modules)}{extra}{' +epilog' if seg.owns_epilog else ''}",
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
                    pseudo_output=seg.pseudo_output,
                )
                seg.tp_context = self._capture_tp_context(seg.modules)
                self._clear_tp_singleton()
            else:  # ls or same-process EP island
                if seg.kind == "ep":
                    self._configure_ep_segment(seg, max_chunk_size)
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
                    [seg.output_device] if seg.kind == "ep" else list(seg.devices),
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

    def _ls_segment_input_device(self, seg: ModelSegment) -> torch.device | None:
        for module, _instance, _idx in seg.fwd_modules:
            dev = getattr(module, "device", None)
            if dev is not None:
                return torch.device(dev)
        return None

    def _transfer_to_ls_segment(self, seg: ModelSegment, x: torch.Tensor, env_var: str) -> torch.Tensor:
        dev = self._ls_segment_input_device(seg)
        if dev is None or x.device == dev:
            return x
        if not x.is_cuda:
            return x
        return self._forward_ls_transfer_hidden(x, dev, env_var=env_var)

    # ----------------------------------------------------------------------------------------------

    def _forward_tp_segment(self, seg: ModelSegment, x: torch.Tensor, params: dict, return_hidden: bool):
        self._install_tp_context(seg.tp_context)
        saved = {k: params[k] for k in _SEGMENT_TP_PARAM_KEYS if k in params}
        params["_tp_return_glm_dsa_topk"] = return_hidden
        try:
            y = self.forward_tp(x, params, seg.last_kv_idx, seg.modules, return_hidden=return_hidden)
        finally:
            params.pop("_tp_return_glm_dsa_topk", None)
        topk = None
        if return_hidden and isinstance(y, tuple):
            y, topk = y
        params.update(saved)
        if topk is not None:
            params["_glm_dsa_topk"] = topk
        return y

    def forward_segmented(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        last_i = len(self.segments) - 1
        for i, seg in enumerate(self.segments):
            if seg.kind == "tp":
                # Non-last TP segments return the full hidden state on their output device; the last TP segment
                # returns gathered logits (its lm_head owns logits_output, so an OutputGather is appended).
                return_hidden = i != last_i or not seg.owns_epilog
                x = self._forward_tp_segment(seg, x, params, return_hidden=return_hidden)
            else:
                x = self._transfer_to_ls_segment(seg, x, "GLM_DECODE_SEGMENT_GRAPH_PINNED_XFER")
                x = self.forward_ls(x, params, fwd_modules=seg.fwd_modules)
        remote_epilog = next((seg for seg in self.segments if seg.epilog_fwd_modules), None)
        if remote_epilog is not None:
            x = self.forward_ls(x, params, fwd_modules=remote_epilog.epilog_fwd_modules)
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
                x = self._transfer_to_ls_segment(seg, x, "GLM_PREFILL_SEGMENT_PINNED_XFER")
                if is_last:
                    self.prefill_ls(x, params, fwd_modules=seg.fwd_modules)
                else:
                    x = self.forward_ls(x, params, fwd_modules=seg.fwd_modules)
            if is_last:
                break
        return None

    # ----------------------------------------------------------------------------------------------
    # F7: pipelined segmented prompt prefill (wavefront overlap across LS segments)
    # ----------------------------------------------------------------------------------------------

    def _pipeline_run_ls_segment(self, seg, x_chunk, params_chunk, mtp_capture=False):
        """Run one LS segment's forward/prefill for a single chunk.

        Non-final LS segments run a full forward over their fwd_modules and
        return the residual-stream hidden state for the next segment. The final
        LS segment normally runs prefill_ls (early stop at the last KV module)
        and writes cache state; it returns None. When mtp_capture is set the
        final segment instead runs forward_ls (full epilog) so the final RMSNorm
        captures the post-norm hidden in params["export_states"] for the MTP
        carry state. The hidden-state transfer across segment boundaries is
        handled by the caller (wavefront scheduler) so that it can be ordered
        with the receiving segment's stream.
        """
        if seg.is_last and not mtp_capture:
            self.prefill_ls(x_chunk, params_chunk, fwd_modules=seg.fwd_modules)
            return None
        return self.forward_ls(x_chunk, params_chunk, fwd_modules=seg.fwd_modules)

    @staticmethod
    def _prefill_graph_prepare_params_for_device(params, dev):
        """Populate params["dev_cache"] before CUDA graph capture.

        Some modules call get_for_device(params, key, dev) from prepare_for_device.
        If the first CPU->CUDA copy happens inside torch.cuda.graph(), capture
        fails. Warm every tensor-valued params key for this segment device before
        capture so the captured forward only reads already-device-resident cached
        tensors.
        """
        from ..util.tensor import get_for_device

        for key, value in list(params.items()):
            if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                get_for_device(params, key, dev)
                if key == "block_table" and value is not None:
                    params["_prefill_graph_block_table_long"] = value.long()
                    get_for_device(params, "_prefill_graph_block_table_long", dev)
        sel = params.get("_glm_dsa_topk")
        if isinstance(sel, torch.Tensor) and sel.device != dev:
            if sel.is_cuda:
                torch.cuda.synchronize(sel.device)
            cpu_bounce = sel.is_cuda and dev.type == "cuda" and should_cpu_bounce_cuda_pair(
                sel.device.index,
                dev.index,
                force_env="GLM_DSA_TOPK_CPU_BOUNCE",
                pairs_env="GLM_DSA_TOPK_CPU_BOUNCE_PAIRS",
            )
            if cpu_bounce:
                params["_glm_dsa_topk"] = sel.cpu().to(dev, non_blocking=False)
            else:
                params["_glm_dsa_topk"] = sel.to(dev, non_blocking=False)
    # ---------------------------------------------------------------------
    # F7: per-segment prefill CUDA graphs (gated: GLM_PREFILL_PIPELINE_GRAPH=1)
    # ---------------------------------------------------------------------

    def _prefill_graph_get_or_capture(self, seg, x_chunk, params_chunk):
        """Lazy capture/replay of one LS segment's forward/prefill as a CUDA graph.

        Graphs are cached per (segment, cs) so each unique chunk offset gets its
        own graph with the correct baked-in cs.  This avoids the complexity of
        device-scalar rewrites in the MLA attention path while still allowing
        multi-chunk prefill pipelines.

        On first call for a given cs: warms up on the current stream (JIT/cuBLAS),
        captures the eager forward_ls (non-final) or prefill_ls (final) loop as a
        cudaGraph, then replays to produce this chunk's output. Subsequent calls
        with the same cs replay the cached graph after copying live x into the
        static input tensor.

        Returns the hidden state output (or None for the final segment).
        """
        from ..modules.mla import _cache_seqlen_host, MLA
        # Realloc invalidation guard: if the indexer kcache buffer changed
        # address since capture (e.g. fresh-sequence realloc at cs==0),
        # the captured CUDA ops reference a stale address — drop + recapture.
        cur_kcache_ptr = None
        for mod, _inst, _idx in seg.fwd_modules:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                kc = getattr(attn, "_glm_idx_kcache", None)
                if kc is not None and kc.numel() > 0:
                    cur_kcache_ptr = kc.data_ptr()
                    break

        cs = _cache_seqlen_host(params_chunk)
        dev = torch.device(seg.devices[0])
        seq_len_key = (
            int(x_chunk.shape[1])
            if getattr(x_chunk, "dim", lambda: 0)() >= 2 else 0
        )
        # Key the graph on (segment_name, cs, seqlen) so each unique chunk offset
        # and fixed input shape gets its own capture with the correct baked-in
        # cache-position scalars.
        attr = f"_prefill_graph_seg_{seg.name}_cs{cs}_s{seq_len_key}"
        gs = getattr(self, attr, None)
        # Realloc invalidation: drop the graph if the indexer kcache buffer
        # moved (e.g. reallocated at cs==0 for a fresh sequence). Without
        # this the replay writes to a stale address.
        if gs is not None and cur_kcache_ptr is not None \
                and cur_kcache_ptr != gs.get("kcache_ptr"):
            delattr(self, attr)
            gs = None
        is_last = seg.is_last

        # Segment 0 can include CPU/prefer_cpu prefix modules (notably the token
        # embedding). CUDA graphs cannot capture CPU<->CUDA copies, so run any
        # non-TransformerBlock prefix eagerly and graph only the GPU TB stack.
        from ..modules.transformer import TransformerBlock
        graph_modules = seg.fwd_modules
        first_tb = 0
        while (
            first_tb < len(graph_modules)
            and not isinstance(graph_modules[first_tb][0], TransformerBlock)
        ):
            first_tb += 1
        if first_tb > 0:
            prefix_modules = graph_modules[:first_tb]
            graph_modules = graph_modules[first_tb:]
            for module, instance, _idx in prefix_modules:
                params_chunk["layer_instance"] = instance
                x_chunk = module.prepare_for_device(x_chunk, params_chunk)
                x_chunk = module.forward(x_chunk, params_chunk)
            if x_chunk.device != dev:
                x_chunk = x_chunk.to(dev, non_blocking=True)

        mlas: list = []
        for mod, _inst, _idx in graph_modules:
            attn = getattr(mod, "attn", None)
            if isinstance(attn, MLA):
                mlas.append(attn)
        idx_len_after = cs + (int(x_chunk.shape[1]) if getattr(x_chunk, "dim", lambda: 0)() >= 2 else 0)

        use_device_scalars = os.environ.get("GLM_PREFILL_GRAPH_DEVICE_SCALARS", "1") != "0"
        def _set_prefill_graph_cs():
            if not use_device_scalars:
                return
            for attn in mlas:
                attn._prefill_graph_set_cs(cs)

        def _set_prefill_graph_active(active: bool):
            if not use_device_scalars:
                return
            for attn in mlas:
                attn._prefill_graph_active = active

        if gs is None:

            # ---- Snapshot side-state (indexer kcache + b12x cache) ----
            # Warmup mutates cache state and may allocate/grow buffers. Restore
            # the logical state after warmup while keeping any warmed buffers so
            # capture does not allocate inside torch.cuda.graph().
            topk_present = "_glm_dsa_topk" in params_chunk
            topk_value = params_chunk.get("_glm_dsa_topk")
            side_snap: dict = {}
            for attn in mlas:
                kc = getattr(attn, "_glm_idx_kcache", None)
                idx_len = int(getattr(attn, "_glm_idx_kcache_len", 0))
                bc = getattr(attn, "_b12x_cache", None)
                side_snap[id(attn)] = {
                    "idx_len": idx_len,
                    "idx_data": kc[:idx_len].clone() if kc is not None and idx_len > 0 else None,
                    "b12x_data": bc.clone() if bc is not None else None,
                }

            def _restore_side_state():
                if topk_present:
                    params_chunk["_glm_dsa_topk"] = topk_value
                else:
                    params_chunk.pop("_glm_dsa_topk", None)
                for attn in mlas:
                    entry = side_snap[id(attn)]
                    kc = getattr(attn, "_glm_idx_kcache", None)
                    attn._glm_idx_kcache_len = entry["idx_len"]
                    data = entry["idx_data"]
                    if data is not None and data.numel() > 0:
                        if kc is None or kc.shape[0] < data.shape[0]:
                            attn._glm_idx_kcache = data.clone()
                            kc = attn._glm_idx_kcache
                        else:
                            kc[:data.shape[0]] = data
                    bc_data = entry["b12x_data"]
                    bc = getattr(attn, "_b12x_cache", None)
                    if bc_data is not None and bc is not None:
                        bc[:bc_data.shape[0]] = bc_data
                    elif bc_data is None and bc is not None:
                        bc.zero_()

            # ---- First call for this cs: warmup + capture ----
            static_x = torch.empty_like(x_chunk)

            # Warmup inline on the current stream (avoid inference-mode tensor
            # conflicts with side-stream context switching in TP mode).  Two
            # iterations JIT-compile b12x CuTeDSL + warm cuBLAS/BC.
            # Re-copy static_x each iter because residual adds inside
            # TransformerBlock.forward mutate it in-place.
            try:
                static_x.copy_(x_chunk)
                for _ in range(2):
                    static_x.copy_(x_chunk)
                    if is_last:
                        self.prefill_ls(static_x, params_chunk, fwd_modules=graph_modules)
                    else:
                        _ = self.forward_ls(static_x, params_chunk, fwd_modules=graph_modules)
                    # Each warmup appends to stateful MLA/indexer caches. Reset
                    # between passes so the next pass starts from the same chunk
                    # prefix and does not overrun the fixed-size kcache.
                    _restore_side_state()
                _restore_side_state()
                self._prefill_graph_prepare_params_for_device(params_chunk, dev)
                _set_prefill_graph_cs()

                # Capture on the current stream (the segment's pipeline stream).
                # When replaying, graph.replay() replays on this same stream so
                # subsequent ops (boundary_hidden, done events) are ordered after
                # the graph's output. Capturing on a separate cap stream would
                # require explicit sync after every replay, which is error-prone.
                #
                # capture_error_mode="thread_local" scopes capture to the current
                # CUDA device/context.  The default "global" shares one capture
                # scope across all CUDA contexts; with --tensor_p multiple CUDA
                # devices are active and a capture on one can interfere with
                # another (MoE .tolist(), cuBLAS CUBLAS_STATUS_INTERNAL_ERROR).
                #
                # Serialize captures with a lock so concurrent segment workers
                # don't enter graph capture on different devices simultaneously.
                stream = torch.cuda.current_stream(dev)
                static_x.copy_(x_chunk)
                self._prefill_graph_prepare_params_for_device(params_chunk, dev)
                graph = torch.cuda.CUDAGraph()
                _set_prefill_graph_active(True)
                try:
                    self._prefill_graph_lock.acquire()
                    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                        if is_last:
                            self.prefill_ls(static_x, params_chunk, fwd_modules=graph_modules)
                            static_out = None
                        else:
                            static_out = self.forward_ls(static_x, params_chunk, fwd_modules=graph_modules)
                finally:
                    self._prefill_graph_lock.release()
                    _set_prefill_graph_active(False)
            except Exception:
                _restore_side_state()
                torch.cuda.synchronize(dev)
                raise

            cap_kcache_ptr = None
            for attn in mlas:
                kc = getattr(attn, "_glm_idx_kcache", None)
                if kc is not None and kc.numel() > 0:
                    cap_kcache_ptr = kc.data_ptr()
                    break
            for attn in mlas:
                attn._glm_idx_kcache_len = idx_len_after
            gs = {
                "graph": graph,
                "static_x": static_x,
                "static_out": static_out,
                "is_last": is_last,
                "kcache_ptr": cap_kcache_ptr,
                "idx_len_after": idx_len_after,
            }
            setattr(self, attr, gs)

            # The capture stream both recorded and executed the ops (the Python
            # code inside `with torch.cuda.graph` executes eagerly, writing to
            # static_x/static_out). Return the capture-time output.
            if not is_last:
                return static_out.clone() if static_out is not None else None
            return None

        # ---- Subsequent calls for this cs: replay ----
        with torch.cuda.device(dev):
            gs["static_x"].copy_(x_chunk)
            _set_prefill_graph_cs()
            _set_prefill_graph_active(True)
            try:
                gs["graph"].replay()
            finally:
                _set_prefill_graph_active(False)
            for attn in mlas:
                attn._glm_idx_kcache_len = gs.get("idx_len_after", idx_len_after)
        if gs["is_last"]:
            return None
        return gs["static_out"].clone() if gs["static_out"] is not None else None
    def _pipeline_run_ls_segment_graphed(self, seg, x_chunk, params_chunk):
        """Graph-replay variant of _pipeline_run_ls_segment. The graph is lazily
        captured on first invocation and replayed thereafter."""
        try:
            max_tb = int(os.environ.get("GLM_PREFILL_GRAPH_MAX_TB", "16") or "0")
        except ValueError:
            max_tb = 16
        if max_tb > 0:
            from ..modules.transformer import TransformerBlock
            n_tb = sum(1 for mod, _inst, _idx in seg.fwd_modules if isinstance(mod, TransformerBlock))
            if n_tb > max_tb:
                return self._pipeline_run_ls_segment(seg, x_chunk, params_chunk)

        try:
            min_device_gb = float(os.environ.get("GLM_PREFILL_GRAPH_MIN_DEVICE_GB", "80") or "0")
        except ValueError:
            min_device_gb = 80.0
        if min_device_gb > 0 and seg.devices:
            dev0 = seg.devices[0]
            dev_idx = torch.device(dev0).index \
                if isinstance(dev0, torch.device) else int(dev0)
            total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / 1024**3
            if total_gb < min_device_gb:
                return self._pipeline_run_ls_segment(seg, x_chunk, params_chunk)
        # Avoid entering CUDA graph capture for segments whose MoE block is
        # known to fall back to the capture-hostile Python expert loop
        # (expert_count.tolist()). A failed capture leaves the process/GPU
        # stream poisoned, so skip up front and run the segment eagerly.
        for mod, _inst, _idx in seg.fwd_modules:
            mlp = getattr(mod, "mlp", None)
            if mlp is not None and hasattr(mlp, "fused_mode_buffers"):
                if getattr(mlp, "fused_mode_buffers", None) is None or \
                        getattr(mlp, "activation_fn_idx", -1) < 0:
                    return self._pipeline_run_ls_segment(seg, x_chunk, params_chunk)
        return self._prefill_graph_get_or_capture(seg, x_chunk, params_chunk)

    def prefill_segmented_pipeline(
        self,
        chunk_inputs: list[torch.Tensor],
        chunk_params: list[dict],
        mtp_capture: bool = False,
    ):
        """
        Pipelined prompt prefill across layer-split (LS) segments.

        Instead of running each chunk fully through all segments before
        starting the next (serialized), this overlaps chunks across segments:
        while segment s runs chunk i, segment s+1 runs chunk i-1, etc.

        Concurrency model: one Python worker thread per segment. Each worker
        processes its chunks in order on a dedicated CUDA stream, waiting on
        events for cross-segment dependencies. This is REQUIRED for real
        overlap because the per-segment forward is a long Python kernel-launch
        loop (thousands of cudaLaunchKernel calls); a single host thread cannot
        launch segment s+1's kernels while inside segment s's forward loop.

        Prereqs (enforced by the caller / fallback):
          - LS-only topology (no TP segments)
          - one active prefill sequence, batch size 1
          - page-aligned chunks (cache_seqlens already set in chunk_params)
        """
        import threading

        segments = self.segments
        num_segs = len(segments)
        num_chunks = len(chunk_inputs)
        last_i = num_segs - 1

        # One CUDA stream per LS segment device. Segments are single-GPU ls
        # slices, so seg.devices[0] is the segment's device.
        segment_streams = []
        for seg in segments:
            dev = torch.device(seg.devices[0])
            with torch.cuda.device(dev):
                s = torch.cuda.Stream(device=dev)
                # Start each segment stream after prior work on THIS device's
                # current/default stream. Without the device context, every
                # nonzero segment can accidentally wait on cuda:0 instead,
                # allowing a reused model/cache to overlap the new prefill with
                # unfinished work from the preceding sequence.
                s.wait_stream(torch.cuda.current_stream(dev))
            segment_streams.append(s)

        # done[s][c]: event recorded on segment s's stream after it finishes
        # chunk c. The next segment's worker waits on it before consuming the
        # boundary hidden state.
        done = [[torch.cuda.Event(blocking=False) for _ in range(num_chunks)]
                for _ in range(num_segs)]

        # boundary_hidden[s][c]: the hidden state that segment s produced for
        # chunk c, to be consumed by segment s+1. Filled by segment s's worker
        # thread; read by segment s+1's worker thread after waiting on done[s][c].
        boundary_hidden = [[None] * num_chunks for _ in range(num_segs - 1)]
        # Lock per (s) to protect boundary_hidden[s] writes (one writer per s,
        # but the reader is segment s+1's worker — use a lock for memory
        # visibility across threads).
        boundary_locks = [threading.Lock() for _ in range(num_segs - 1)]
        # Host-side readiness for boundary tensors. CUDA events order GPU work,
        # but they do not make the Python object assignment visible before the
        # consumer thread reaches boundary_hidden[s][c]. Without this, a later
        # segment can read None and fail before the producer records its event.
        boundary_ready = [[threading.Event() for _ in range(num_chunks)]
                          for _ in range(num_segs - 1)]

        # Capacity-focused no-dup EP may borrow a peer that also owns a later
        # LS segment. Those two workers must not concurrently use the same GPU:
        # the EP peer launches on its own stream while the later LS worker uses
        # another stream and both paths reuse persistent MoE scratch buffers.
        # Serialize only the shared device; all unrelated pipeline stages still
        # overlap normally.
        reused_devices = _pipeline_reused_devices(segments)
        reused_device_locks = {
            device: threading.Lock()
            for device in reused_devices
        }
        if reused_devices:
            print(
                f"[F7 pipeline] serializing reused devices={reused_devices}",
                flush=True,
            )

        errors: list[Exception] = []
        error_lock = threading.Lock()

        # When GLM_PREFILL_PIPELINE_GRAPH=1, replace the per-segment
        # kernel-launch loop with one cudaGraphLaunch per segment per chunk.
        # The graph is captured lazily on the first chunk and replayed
        # thereafter.  See _prefill_graph_get_or_capture.
        # Per-segment graph-enabled set. When GLM_PREFILL_PIPELINE_GRAPH=1,
        # each segment starts with graph enabled. If capture fails for a
        # specific segment (MoE .tolist(), cuBLAS hgemm assert, etc.), only
        # that segment is disabled; other segments continue to use graphs.
        graph_disabled: set[str] = set()
        graph_enabled_env = os.environ.get("GLM_PREFILL_PIPELINE_GRAPH", "0") != "0"
        if mtp_capture:
            # The final segment must run the full epilog (final RMSNorm) eagerly
            # to capture the MTP carry hidden in params["export_states"]. A CUDA
            # graph replay cannot reproduce that Python list-append side-effect,
            # so force the final segment eager; non-final segments keep graphs.
            graph_disabled.add(segments[last_i].name)

        def segment_worker(s: int):
            """Process all chunks for segment s in order on its stream.
            Runs under inference_mode so cache tensors (created under the
            main thread's inference_mode) remain writable."""
            nonlocal graph_disabled
            try:
                with torch.inference_mode():
                    seg = segments[s]
                    stream = segment_streams[s]
                    dev = torch.device(seg.devices[0])

                    for c in range(num_chunks):
                        # Do not hold a reused-device lock while waiting for an
                        # upstream boundary: an earlier segment may need that
                        # same device to produce the boundary.
                        if s != 0:
                            boundary_ready[s - 1][c].wait()
                        segment_locks = [
                            reused_device_locks[device]
                            for device in sorted(set(seg.devices))
                            if device in reused_device_locks
                        ]
                        for lock in segment_locks:
                            lock.acquire()
                        try:
                            with torch.cuda.device(dev), torch.cuda.stream(stream):
                                if s == 0:
                                    x = chunk_inputs[c]
                                    if x.device != dev:
                                        x = x.to(dev, non_blocking=True)
                                else:
                                    producer_done = done[s - 1][c]
                                    stream.wait_event(producer_done)
                                    with boundary_locks[s - 1]:
                                        x = boundary_hidden[s - 1][c]
                                    if x is None:
                                        raise RuntimeError(
                                            f"F7 pipeline boundary hidden missing for segment={s} chunk={c}"
                                        )
                                    source_x = x
                                    if x.device != dev:
                                        x = self._forward_ls_transfer_hidden(
                                            x, dev,
                                            env_var="GLM_PREFILL_SEGMENT_PINNED_XFER",
                                            ready_event=producer_done)
                                        # Keep source_x alive until the asynchronous
                                        # P2P or staged H2D transfer has completed.
                                        # Dropping the only source reference as soon
                                        # as copy_ is queued lets the caching allocator
                                        # recycle it while another device may still
                                        # be reading it.
                                        stream.synchronize()
                                    with boundary_locks[s - 1]:
                                        boundary_hidden[s - 1][c] = None

                                if graph_enabled_env and seg.name not in graph_disabled:
                                    try:
                                        out = self._pipeline_run_ls_segment_graphed(
                                            seg, x, chunk_params[c])
                                    except Exception as e:
                                        import traceback
                                        traceback.print_exc()
                                        print(f"[F7 graph capture FAILED segment={s} chunk={c}: {e}], falling back to eager")
                                        torch.cuda.synchronize(dev)
                                        graph_disabled.add(seg.name)
                                        out = self._pipeline_run_ls_segment(
                                            seg, x, chunk_params[c], mtp_capture=mtp_capture)
                                else:
                                    out = self._pipeline_run_ls_segment(
                                        seg, x, chunk_params[c], mtp_capture=mtp_capture)

                                if (
                                    os.environ.get("GLM_PREFILL_PIPELINE_SYNC_SEGMENT", "1") == "1"
                                    or segment_locks
                                ):
                                    # Production correctness default: prevent the host
                                    # worker from advancing module/static-buffer state to
                                    # chunk c+1 until chunk c has completed. Reused-device
                                    # locks additionally require completion before release.
                                    stream.synchronize()

                                if s < last_i:
                                    with boundary_locks[s]:
                                        boundary_hidden[s][c] = out
                                    done[s][c].record(stream)
                                    boundary_ready[s][c].set()
                                else:
                                    done[s][c].record(stream)
                        finally:
                            for lock in reversed(segment_locks):
                                lock.release()
            except Exception as e:
                with error_lock:
                    errors.append(e)
                # Unblock downstream workers waiting for this segment so the
                # original error can propagate instead of deadlocking.
                if s < num_segs - 1:
                    for ev in boundary_ready[s]:
                        ev.set()

        # Launch one thread per segment. Each thread independently launches its
        # segment's kernel sequence on its own stream, so segment s+1 can begin
        # launching while segment s is still in its forward_ls Python loop.
        threads = []
        for s in range(num_segs):
            t = threading.Thread(target=segment_worker, args=(s,))
            threads.append(t)
            t.start()
        for t in threads:
            t.join()

        if errors:
            raise errors[0]

        # Wait for the final segment's last chunk before returning. Only the
        # final segment writes K/V + indexer cache state; we must not return to
        # the generator (which may decode next) until that is complete.
        torch.cuda.current_stream().wait_event(done[last_i][num_chunks - 1])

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
