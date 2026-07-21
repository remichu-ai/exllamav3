from __future__ import annotations
from typing_extensions import override
import os
import time
import json
import atexit
import torch
import torch.nn.functional as F
from ..model.config import Config
from ..util.tensor import to2
from . import Module, Linear
from .multilinear import MultiLinear
from ..ext import exllamav3_ext as ext
from dataclasses import dataclass
from .mlp import MLP, GatedMLP
from .rmsnorm import RMSNorm
from .layernorm import LayerNorm
from ..model.model_tp_alloc import TPAllocation
from ..util import profile_opt
from ..util.tensor import g_tensor_cache, buffered_interleaved_arange
from ._region_profiler import _region as _bsm_region, _region_start as _bsm_region_start, _region_end as _bsm_region_end

TEMP_ROWS_FUSED = 128


def _mtp_verify_moe_temp_rows() -> int:
    rows = int(os.environ.get("GLM_MTP_VERIFY_MOE_TEMP_ROWS", "128"))
    if rows not in (32, 128):
        raise ValueError("GLM_MTP_VERIFY_MOE_TEMP_ROWS must be 32 or 128")
    return rows


TEMP_ROWS_GRAPH = _mtp_verify_moe_temp_rows()

# --- Env-gated phase profiling for expert-parallel bsz1 decode (off by default) ---
# Enabled by EXL_BSM_PHASE_PROFILE=1. Records per-device wall/CUDA-event timings for
# routing, broadcast, expert GEMMs and all-reduce so the MoE per-layer decode cost can
# be attributed across TP ranks. Aggregates are module-level globals queried via
# bsm_phase_reset/bsm_phase_summary from the TP worker dispatch loop.

_BSM_PHASE_ACC: dict | None = None


def _bsm_device_index(device) -> int:
    if device is None:
        return -1
    if isinstance(device, torch.device):
        return device.index if device.type == "cuda" and device.index is not None else -1
    return int(device)


def bsm_phase_enabled() -> bool:
    return os.environ.get("EXL_BSM_PHASE_PROFILE") == "1"


def _bsm_acc() -> dict:
    global _BSM_PHASE_ACC
    if _BSM_PHASE_ACC is None:
        _BSM_PHASE_ACC = {}
    return _BSM_PHASE_ACC


def bsm_phase_reset():
    global _BSM_PHASE_ACC
    _BSM_PHASE_ACC = {}


def bsm_phase_record_wall(phase: str, device, t0: float, t1: float):
    if not bsm_phase_enabled():
        return
    dev = _bsm_device_index(device)
    row = _bsm_acc().setdefault((phase, dev), {"count": 0, "sum_ms": 0.0, "max_ms": 0.0})
    ms = (t1 - t0) * 1000.0
    row["count"] += 1
    row["sum_ms"] += ms
    row["max_ms"] = max(row["max_ms"], ms)


def bsm_phase_record_event(phase: str, device, start_evt, end_evt):
    # CUDA events: elapsed_time resolved later in bsm_phase_summary after a sync.
    if not bsm_phase_enabled():
        return
    dev = _bsm_device_index(device)
    _bsm_acc().setdefault((phase, dev), []).append((start_evt, end_evt))


def bsm_phase_record_expert_hits(device, selected_experts, min_expert, max_expert):
    if not bsm_phase_enabled():
        return
    # `.tolist()` synchronizes the producing CUDA stream. Exposure/host
    # attribution runs need phase timings without destroying enqueue depth.
    # Preserve the historical profiler default and provide an explicit
    # diagnostic opt-out for those runs.
    if os.environ.get("EXL_BSM_PHASE_PROFILE_EXPERT_HITS", "1") == "0":
        return
    dev = _bsm_device_index(device)
    se = selected_experts.flatten().tolist()
    # global frequency (all experts)
    gf = _bsm_acc().setdefault(("__expert_freq", dev), {})
    for e in se:
        gf[e] = gf.get(e, 0) + 1
    # local hits for this device's range
    lc = _bsm_acc().setdefault(("__local_hits", dev), {"calls": 0, "hits": 0})
    lc["calls"] += 1
    lc["hits"] += sum(1 for e in se if min_expert <= e < max_expert)


def bsm_phase_summary():
    acc = _bsm_acc()
    out: dict = {}
    for (phase, dev), val in acc.items():
        if phase == "__expert_freq":
            total = sum(val.values())
            top = sorted(val.items(), key=lambda kv: kv[1], reverse=True)[:12]
            out.setdefault(dev, {})["expert_freq"] = {
                "total_selections": total,
                "distinct_experts": len(val),
                "top": [{"expert": e, "hits": h, "pct": round(100.0 * h / max(1, total), 2)} for e, h in top],
            }
            continue
        if phase == "__local_hits":
            out.setdefault(dev, {})["local_hits"] = {
                "calls": val["calls"],
                "hits": val["hits"],
                "avg_per_call": val["hits"] / max(1, val["calls"]),
            }
            continue
        if isinstance(val, list):
            # CUDA-event phase: resolve elapsed times
            count = len(val)
            sum_ms = 0.0
            max_ms = 0.0
            for s, e in val:
                ms = float(s.elapsed_time(e))
                sum_ms += ms
                max_ms = max(max_ms, ms)
            row = {"count": count, "sum_ms": sum_ms, "max_ms": max_ms}
        else:
            row = val
        out.setdefault(dev, {})[phase] = {
            "count": row["count"],
            "sum_ms": row["sum_ms"],
            "max_ms": row["max_ms"],
            "avg_ms": row["sum_ms"] / max(1, row["count"]),
        }
    return out

_MOE_PROFILE_ACC: dict | None = None
_MOE_PROFILE_REGISTERED = False


def glm_moe_profile_enabled() -> bool:
    return os.environ.get("GLM_MOE_PROFILE") == "1"


def _glm_moe_profile_layer_id(key: str | None) -> int | None:
    if not key:
        return None
    nums = []
    cur = ""
    for ch in key:
        if "0" <= ch <= "9":
            cur += ch
        elif cur:
            nums.append(int(cur))
            cur = ""
    if cur:
        nums.append(int(cur))
    return nums[-1] if nums else None


def _glm_moe_profile_acc() -> dict:
    global _MOE_PROFILE_ACC, _MOE_PROFILE_REGISTERED
    if _MOE_PROFILE_ACC is None:
        _MOE_PROFILE_ACC = {
            "meta": {
                "pid": os.getpid(),
                "created_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            },
            "layers": {},
        }
    if not _MOE_PROFILE_REGISTERED:
        atexit.register(_glm_moe_profile_dump)
        _MOE_PROFILE_REGISTERED = True
    return _MOE_PROFILE_ACC


def _glm_moe_profile_phase(bsz: int) -> str:
    if bsz == 1:
        return "decode"
    if bsz <= 4:
        return "small_batch"
    return "prefill"


def _glm_moe_profile_add(dst: list, src: list):
    for i, v in enumerate(src):
        dst[i] += v


def glm_moe_profile_record(module, selected_experts: torch.Tensor, routing_weights: torch.Tensor | None, bsz: int):
    if not glm_moe_profile_enabled():
        return
    if selected_experts is None or torch.cuda.is_current_stream_capturing():
        return
    phase = _glm_moe_profile_phase(int(bsz))
    phase_filter = os.environ.get("GLM_MOE_PROFILE_PHASES")
    if phase_filter:
        wanted = {p.strip() for p in phase_filter.split(",") if p.strip()}
        if phase not in wanted and "all" not in wanted:
            return
    try:
        num_experts = int(module.num_experts)
        flat = selected_experts.detach().reshape(-1).to("cpu")
        counts_t = torch.bincount(flat, minlength = num_experts)[:num_experts]
        counts = [int(v) for v in counts_t.tolist()]
        weight_sums = None
        if routing_weights is not None:
            weights = routing_weights.detach().reshape(-1).float().to("cpu")
            weight_t = torch.bincount(flat, weights = weights, minlength = num_experts)[:num_experts]
            weight_sums = [float(v) for v in weight_t.tolist()]

        acc = _glm_moe_profile_acc()
        layer_id = _glm_moe_profile_layer_id(getattr(module, "key", None))
        layer_key = str(layer_id) if layer_id is not None else str(getattr(module, "key", "unknown"))
        layer = acc["layers"].setdefault(layer_key, {
            "layer_id": layer_id,
            "module_key": getattr(module, "key", None),
            "num_experts": num_experts,
            "num_experts_per_tok": int(module.num_experts_per_tok),
            "phases": {},
        })
        # phase computed before GPU work so profiling can exclude decode cheaply.
        row = layer["phases"].setdefault(phase, {
            "forward_calls": 0,
            "token_rows": 0,
            "total_routed_calls": 0,
            "unique_routed_calls": 0,
            "duplicate_routed_calls": 0,
            "reused_expert_groups": 0,
            "max_expert_multiplicity": 0,
            "counts": [0] * num_experts,
            "weight_sums": [0.0] * num_experts,
        })
        unique_routed_calls = int(torch.count_nonzero(counts_t).item())
        reused_expert_groups = int(torch.count_nonzero(counts_t > 1).item())
        row["forward_calls"] += 1
        row["token_rows"] += int(bsz)
        row["total_routed_calls"] += int(flat.numel())
        row["unique_routed_calls"] += unique_routed_calls
        row["duplicate_routed_calls"] += int(flat.numel()) - unique_routed_calls
        row["reused_expert_groups"] += reused_expert_groups
        row["max_expert_multiplicity"] = max(
            row["max_expert_multiplicity"], int(counts_t.max().item())
        )
        _glm_moe_profile_add(row["counts"], counts)
        if weight_sums is not None:
            _glm_moe_profile_add(row["weight_sums"], weight_sums)
    except Exception as e:
        acc = _glm_moe_profile_acc()
        acc.setdefault("errors", []).append(repr(e))


def _glm_moe_profile_summarize_counts(counts: list[int]) -> dict:
    total = int(sum(counts))
    sorted_counts = sorted((int(c), int(i)) for i, c in enumerate(counts) if c > 0)
    sorted_counts.reverse()
    coverage = {}
    for k in (8, 16, 32, 64):
        hot = sum(c for c, _ in sorted_counts[:k])
        coverage[f"coverage_top_{k}"] = (hot / total) if total else 0.0
    return {
        "total_routed_calls": total,
        "expert_count": len(counts),
        **coverage,
        "sorted_counts": [{"expert": i, "count": c} for c, i in sorted_counts],
    }


def _glm_moe_profile_finalize(acc: dict):
    for layer in acc.get("layers", {}).values():
        phases = layer.get("phases", {})
        all_counts = [0] * int(layer.get("num_experts", 0))
        all_weights = [0.0] * int(layer.get("num_experts", 0))
        for phase_row in phases.values():
            phase_row["summary"] = _glm_moe_profile_summarize_counts(phase_row.get("counts", []))
            _glm_moe_profile_add(all_counts, phase_row.get("counts", []))
            _glm_moe_profile_add(all_weights, phase_row.get("weight_sums", []))
        if phases:
            phases["all"] = {
                "forward_calls": sum(v.get("forward_calls", 0) for k, v in phases.items() if k != "all"),
                "token_rows": sum(v.get("token_rows", 0) for k, v in phases.items() if k != "all"),
                "total_routed_calls": sum(v.get("total_routed_calls", 0) for k, v in phases.items() if k != "all"),
                "unique_routed_calls": sum(v.get("unique_routed_calls", 0) for k, v in phases.items() if k != "all"),
                "duplicate_routed_calls": sum(v.get("duplicate_routed_calls", 0) for k, v in phases.items() if k != "all"),
                "reused_expert_groups": sum(v.get("reused_expert_groups", 0) for k, v in phases.items() if k != "all"),
                "max_expert_multiplicity": max(
                    (v.get("max_expert_multiplicity", 0) for k, v in phases.items() if k != "all"),
                    default = 0,
                ),
                "counts": all_counts,
                "weight_sums": all_weights,
                "summary": _glm_moe_profile_summarize_counts(all_counts),
            }


def _glm_moe_profile_dump():
    if _MOE_PROFILE_ACC is None:
        return
    path = os.environ.get("GLM_MOE_PROFILE_PATH")
    if not path:
        return
    acc = _MOE_PROFILE_ACC
    acc["meta"]["dump_time"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    _glm_moe_profile_finalize(acc)
    os.makedirs(os.path.dirname(path) or ".", exist_ok = True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(acc, f, indent = 2)
    os.replace(tmp_path, path)

@dataclass
class RoutingCFG:
    gate_tensor: torch.Tensor
    num_experts: int
    num_experts_per_tok: int
    router_logits_bsz1: torch.Tensor
    routing_weights_bsz1: torch.Tensor
    selected_experts_bsz1: torch.Tensor
    e_score_correction_bias: torch.Tensor | None
    routed_scaling_factor: float | None
    n_group: int | None
    topk_group: int | None
    per_expert_scale: torch.Tensor | None
    router_logits_small: torch.Tensor | None = None
    routing_weights_small: torch.Tensor | None = None
    selected_experts_small: torch.Tensor | None = None
    routing_broadcast_small: torch.Tensor | None = None
    router_bias: torch.Tensor | None = None


def packed_routing_broadcast_enabled() -> bool:
    return os.environ.get("EXL_BSM_PACKED_ROUTING_BCAST") == "1"

@dataclass
class FusedBuffers:
    temp_state_g: torch.Tensor
    temp_state_u: torch.Tensor
    temp_intermediate_g: torch.Tensor
    temp_intermediate_u: torch.Tensor


class EPIslandRuntime:
    """Persistent same-process transport for one owner/peer MoE island.

    All MoE layers in an island share this object. A layer cannot advance until
    its peer contribution has returned, so one stream, one event pair and one
    set of buffers are sufficient for the eager runtime.
    """

    def __init__(
        self,
        owner_device: torch.device | int,
        peer_device: torch.device | int,
        capacity: int,
        hidden_size: int,
        num_experts_per_tok: int,
        force_cpu_bounce: bool = False,
    ):
        self.owner_device = torch.device(owner_device)
        self.peer_device = torch.device(peer_device)
        if self.owner_device.type != "cuda" or self.peer_device.type != "cuda":
            raise ValueError("EP island devices must be CUDA devices")
        if self.owner_device == self.peer_device:
            raise ValueError("EP island owner and peer must be distinct devices")
        direct_p2p = torch.cuda.can_device_access_peer(
            self.owner_device.index,
            self.peer_device.index,
        )
        self.cpu_bounce = force_cpu_bounce or not direct_p2p
        if (
            self.cpu_bounce
            and not force_cpu_bounce
            and os.environ.get("GLM_MOE_EP_CPU_BOUNCE") != "1"
        ):
            raise RuntimeError(
                f"EP island requires direct CUDA P2P between {self.owner_device} and "
                f"{self.peer_device}; set GLM_MOE_EP_CPU_BOUNCE=1 for the "
                "capacity-oriented pinned-host fallback"
            )
        if direct_p2p and os.environ.get("EXLLAMA_NO_P2P_COPY"):
            raise RuntimeError("EP island is incompatible with EXLLAMA_NO_P2P_COPY")

        self.capacity = int(capacity)
        self.hidden_size = int(hidden_size)
        self.num_experts_per_tok = int(num_experts_per_tok)
        if self.capacity < 1:
            raise ValueError("EP island capacity must be positive")

        # Keep IDs as int64 in the wire so the peer expert kernels can consume
        # an alias directly. Four FP16 lanes encode each int64 ID, followed by
        # one FP16 lane per routing weight. This is still exactly one P2P copy.
        id_lanes = self.num_experts_per_tok * 4
        weight_lanes = self.num_experts_per_tok
        self.id_lanes = id_lanes
        self.weight_lanes = weight_lanes
        self.routing_lanes = id_lanes + weight_lanes
        wire_lanes = self.capacity * (self.hidden_size + self.routing_lanes)

        self.owner_wire = torch.empty(
            wire_lanes,
            dtype = torch.half,
            device = self.owner_device,
        )
        self.peer_wire = torch.empty(
            wire_lanes,
            dtype = torch.half,
            device = self.peer_device,
        )

        self.peer_return = torch.empty(
            (self.capacity, self.hidden_size),
            dtype = torch.float,
            device = self.peer_device,
        )
        self.owner_return = torch.empty(
            (self.capacity, self.hidden_size),
            dtype = torch.float,
            device = self.owner_device,
        )
        self.host_wire = torch.empty(
            wire_lanes,
            dtype = torch.half,
            device = "cpu",
            pin_memory = True,
        ) if self.cpu_bounce else None
        self.host_return = torch.empty(
            (self.capacity, self.hidden_size),
            dtype = torch.float,
            device = "cpu",
            pin_memory = True,
        ) if self.cpu_bounce else None
        self.peer_stream = torch.cuda.Stream(device = self.peer_device)
        with torch.cuda.device(self.owner_device):
            self.input_ready = torch.cuda.Event(blocking = False)
        with torch.cuda.device(self.peer_device):
            self.peer_done = torch.cuda.Event(blocking = False)
        self.peer_params = {
            "_ep_island_local_only": True,
            "_ep_prepared_y": None,
            "_ep_preselected": None,
        }

    def check_rows(self, rows: int):
        if rows > self.capacity:
            raise RuntimeError(
                f"EP island rows {rows} exceed persistent capacity {self.capacity}; "
                "reload with a larger max_chunk_size"
            )

    def wire_views(
        self,
        rows: int,
        peer: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return contiguous SoA wire views and the exact prefix to copy."""
        self.check_rows(rows)
        wire = self.peer_wire if peer else self.owner_wire
        hidden_lanes = rows * self.hidden_size
        id_lanes = rows * self.id_lanes
        weight_lanes = rows * self.weight_lanes
        wire_lanes = hidden_lanes + id_lanes + weight_lanes
        payload = wire[:wire_lanes]
        hidden = payload[:hidden_lanes].view(rows, self.hidden_size)
        selected = payload[
            hidden_lanes:hidden_lanes + id_lanes
        ].view(rows, self.id_lanes).view(torch.long)
        weights = payload[
            hidden_lanes + id_lanes:
        ].view(rows, self.weight_lanes)
        return payload, hidden, selected, weights


_EP_PARAM_MISSING = object()


def routing_std(bsz, cfg, y, params):
    if bsz == 1:
        ext.routing_std(
            y,
            cfg.gate_tensor,
            cfg.router_logits_bsz1,
            cfg.selected_experts_bsz1,
            cfg.routing_weights_bsz1,
            cfg.per_expert_scale,
            None,
        )
        return cfg.selected_experts_bsz1, cfg.routing_weights_bsz1
    else:
        activate_all_experts = params.get("activate_all_experts")
        if activate_all_experts:
            router_logits = torch.matmul(y, cfg.gate_tensor)
            routing_weights = torch.softmax(router_logits, dim = -1)
            selected_experts = (
                torch.arange(start = 0, end = cfg.num_experts, dtype = torch.long, device = y.device)
                .repeat((bsz, 1))
            )
            if cfg.per_expert_scale is not None:
                routing_weights *= cfg.per_expert_scale.unsqueeze(0)
            return selected_experts, routing_weights
        else:
            use_small = (
                packed_routing_broadcast_enabled()
                and bsz <= cfg.router_logits_small.shape[0]
            )
            if use_small:
                router_logits = cfg.router_logits_small[:bsz]
                routing_weights = cfg.routing_weights_small[:bsz]
                selected_experts = cfg.selected_experts_small[:bsz]
            else:
                router_logits = torch.empty((bsz, cfg.num_experts), dtype = torch.half, device = y.device)
                routing_weights = torch.empty((bsz, cfg.num_experts_per_tok), dtype = torch.half, device = y.device)
                selected_experts = torch.empty((bsz, cfg.num_experts_per_tok), dtype = torch.long, device = y.device)
            ext.routing_std(
                y,
                cfg.gate_tensor,
                router_logits,
                selected_experts,
                routing_weights,
                cfg.per_expert_scale,
                None,
            )
        return selected_experts, routing_weights


def routing_std_bias(bsz, cfg, y, params):
    """Standard softmax routing with a bias on the router logits (gpt-oss): the bias enters
    before top-k selection, and the weights are the softmax over the selected biased logits
    (equivalent to renormalizing the full biased softmax over the top-k set)."""
    if bsz == 1 and not params.get("activate_all_experts"):
        ext.routing_std(
            y,
            cfg.gate_tensor,
            cfg.router_logits_bsz1,
            cfg.selected_experts_bsz1,
            cfg.routing_weights_bsz1,
            cfg.per_expert_scale,
            cfg.router_bias,
        )
        return cfg.selected_experts_bsz1, cfg.routing_weights_bsz1
    if cfg.router_bias is not None:
        router_logits = torch.addmm(cfg.router_bias, y, cfg.gate_tensor)
    else:
        router_logits = torch.matmul(y, cfg.gate_tensor)
    if params.get("activate_all_experts"):
        routing_weights = torch.softmax(router_logits.float(), dim = -1).half()
        selected_experts = (
            torch.arange(start = 0, end = cfg.num_experts, dtype = torch.long, device = y.device)
            .repeat((bsz, 1))
        )
        return selected_experts, routing_weights
    top_v, selected_experts = torch.topk(router_logits, cfg.num_experts_per_tok, dim = -1)
    routing_weights = torch.softmax(top_v.float(), dim = -1).half()
    return selected_experts, routing_weights


# TODO: Optimize top_k groups (for DS3)
def routing_ds3(bsz, cfg, y, params):
    activate_all_experts = params.get("activate_all_experts")
    router_logits = torch.matmul(y, cfg.gate_tensor)

    scores = router_logits.sigmoid()
    scores_for_choice = scores.view(-1, cfg.num_experts)
    if cfg.e_score_correction_bias is not None:
        scores_for_choice = scores_for_choice + cfg.e_score_correction_bias.unsqueeze(0)

    group_scores = (
        scores_for_choice.view(-1, cfg.n_group, cfg.num_experts // cfg.n_group)
        .topk(2, dim = -1)[0]
        .sum(dim = -1)
    )
    group_idx = torch.topk(group_scores, k = cfg.topk_group, dim = -1, sorted = False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, cfg.n_group, cfg.num_experts // cfg.n_group)
        .reshape(-1, cfg.num_experts)
    )
    scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)

    topk_indices = torch.topk(
        scores_for_choice,
        k = cfg.num_experts if activate_all_experts else cfg.num_experts_per_tok,
        dim = -1,
        sorted = False
    )[1]
    topk_weights = scores.gather(1, topk_indices)
    denominator = topk_weights.sum(dim = -1, keepdim = True) + 1e-20
    topk_weights /= denominator
    topk_weights = topk_weights * cfg.routed_scaling_factor
    return topk_indices, topk_weights


def routing_dots(bsz, cfg, y, params):

    if bsz == 1:
        ext.routing_ds3_nogroup(
            y,
            cfg.gate_tensor,
            cfg.router_logits_bsz1,
            cfg.e_score_correction_bias,
            cfg.selected_experts_bsz1,
            cfg.routing_weights_bsz1,
            cfg.routed_scaling_factor
        )
        return cfg.selected_experts_bsz1, cfg.routing_weights_bsz1

    else:
        activate_all_experts = params.get("activate_all_experts")
        if activate_all_experts:
            router_logits = torch.matmul(y, cfg.gate_tensor)
            routing_weights = router_logits.sigmoid()
            if cfg.e_score_correction_bias is not None:
                routing_weights += cfg.e_score_correction_bias.unsqueeze(0)
            factor = cfg.routed_scaling_factor / (routing_weights.sum(dim = -1, keepdim = True) + 1e-20)
            routing_weights *= factor
            selected_experts = (
                torch.arange(start = 0, end = cfg.num_experts, dtype = torch.long, device = y.device)
                .repeat((bsz, 1))
            )
        else:
            use_small = (
                packed_routing_broadcast_enabled()
                and bsz <= cfg.router_logits_small.shape[0]
            )
            if use_small:
                router_logits = cfg.router_logits_small[:bsz]
                routing_weights = cfg.routing_weights_small[:bsz]
                selected_experts = cfg.selected_experts_small[:bsz]
            else:
                router_logits = torch.empty((bsz, cfg.num_experts), dtype = torch.half, device = y.device)
                routing_weights = torch.empty((bsz, cfg.num_experts_per_tok), dtype = torch.half, device = y.device)
                selected_experts = torch.empty((bsz, cfg.num_experts_per_tok), dtype = torch.long, device = y.device)
            ext.routing_ds3_nogroup(
                y,
                cfg.gate_tensor,
                router_logits,
                cfg.e_score_correction_bias,
                selected_experts,
                routing_weights,
                cfg.routed_scaling_factor
            )
        return selected_experts, routing_weights


@dataclass
class ExpertsCFG:
    yh: torch.Tensor
    yh2: torch.Tensor
    interm_gu: torch.Tensor
    interm_g: torch.Tensor
    interm_u: torch.Tensor
    interm_a: torch.Tensor
    interm_a2: torch.Tensor
    out_d: torch.Tensor
    out_d2: torch.Tensor
    min_expert: int
    max_expert: int
    out_trim: torch.Tensor | None = None


class BlockSparseMLP(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        num_local_experts: int | None = None,
        key_up: str | None = None,
        key_gate: str | None = None,
        key_down: str | None = None,
        key_gate_split: str | None = None,
        key_up_split: str | None = None,
        key_gate_up_split: str | None = None,
        key_down_split: str | None = None,
        key_routing_gate: str | None = None,
        key_shared_gate: str | None = None,
        key_e_score_bias: str | None = "gate.e_score_correction_bias",
        key_per_expert_scale: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype = None,
        activation_fn: str = "silu",
        act_limit: float = 0.0,
        swiglu_alpha: float = 1.702,
        swiglu_beta: float = 1.0,
        interm_dtype: torch.dtype = None,
        router_type: str = "std",
        routing_gate: Linear | None = None,
        shared_gate: Linear | None = None,
        routed_scaling_factor: float | None = None,
        n_group: int | None = None,
        topk_group: int | None = None,
        shared_experts: MLP | GatedMLP | None = None,
        shared_experts_post_norm: RMSNorm | LayerNorm | None = None,
        router_pre_norm: RMSNorm | LayerNorm | None = None,
        routed_pre_norm: RMSNorm | LayerNorm | None = None,
        routed_post_norm: RMSNorm | LayerNorm | None = None,
        gates: list[Linear | Module] = None,
        ups: list[Linear | Module] = None,
        downs: list[Linear | Module] = None,
        routing_first: int | None = None,
        routing_last: int | None = None,
        routing_device: int | None = None,
        transposed_load: bool = True,
        transpose_fused_weights: bool = True,
        ftranspose_after_load: bool = True,
        frange_dim: int = 0,
        gate_up_interleaved: bool = False,
        alt_residual_channel: bool = False,
        qbits_key: str = "bits"
    ):
        super().__init__(config, key, None)

        self.interm_dtype = interm_dtype
        self.activation_fn = activation_fn
        self.intermediate_size = intermediate_size
        self.intermediate_size_padded = (intermediate_size + 127) // 128 * 128
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.ep_expert_bank = False
        self.f_threshold = self._compute_f_threshold()
        self.num_local_experts = num_local_experts if num_local_experts is not None else num_experts
        self.hidden_size = hidden_size
        self.router_type = router_type
        self.act_limit = act_limit
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.alt_residual_channel = alt_residual_channel

        self.routing_first = routing_first
        self.routing_last = routing_last
        self.routing_device = routing_device

        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group

        assert out_dtype in (torch.float, None), \
            f"BlockSparseMLP output dtype must be float"

        assert shared_experts is None or shared_experts.out_dtype in (torch.float, None), \
            f"Shared experts output dtype must be float"

        assert num_experts_per_tok <= TEMP_ROWS_GRAPH, \
            f"Too many experts per token, max supported is {TEMP_ROWS_GRAPH}"

        if routing_gate is None and key_routing_gate is None:
            self.routing_gate = None
        elif routing_gate is None:
            self.routing_gate = Linear(
                config = config,
                key = f"{key}.{key_routing_gate}",
                in_features = hidden_size,
                out_features = num_experts,
                qmap = None,
                out_dtype = torch.half,
                pad_to = 1,
            )
            self.register_submodule(self.routing_gate)
        else:
            self.routing_gate = routing_gate
            self.register_submodule(self.routing_gate)

        if shared_gate is None and key_shared_gate is None:
            self.shared_gate = None
        elif shared_gate is None:
            self.shared_gate = Linear(
                config = config,
                key = f"{key}.{key_shared_gate}",
                in_features = hidden_size,
                out_features = 1,
                qmap = None,
                out_dtype = torch.float,
                pad_to = 1,
            )
            self.register_submodule(self.shared_gate)
        else:
            self.shared_gate = shared_gate
            self.register_submodule(self.shared_gate)

        # Non-gated experts (NemotronH: up/down with relu2). The quantized fast paths all assume
        # a gate projection, so gateless configurations run the dense per-expert path at every
        # batch size until the kernels grow a gateless mode
        self.gated = (
            key_gate is not None or key_gate_split is not None or key_gate_up_split is not None or
            (gates is not None and len(gates) > 0)
        )

        if gates is not None:
            assert ups is not None and (not self.gated or len(ups) == len(gates))
            assert downs is not None and len(downs) == len(ups)
            self.num_slices = len(ups)
            self.gates = gates
            self.ups = ups
            self.downs = downs

        else:
            self.gates = []
            self.ups = []
            self.downs = []

            for idx in range(self.num_local_experts):

                fkey_gate, fkey_up, fkey_down = (
                    f"{key}.{key_gate_up_split}" if key_gate_up_split else
                    f"{key}.{key_gate_split}" if key_gate_split else
                    None,
                    f"{key}.{key_gate_up_split}" if key_gate_up_split else
                    f"{key}.{key_up_split}" if key_up_split else
                    None,
                    f"{key}.{key_down_split}" if key_down_split else
                    None
                )

                gate = None if not self.gated else Linear(
                    config = config,
                    key = f"{key}.{key_gate}".replace("{expert_idx}", str(idx)),
                    fkey = fkey_gate,
                    fidx = idx,
                    frange = (0, intermediate_size) if key_gate_up_split else None,
                    finterleaved = gate_up_interleaved,
                    in_features = hidden_size,
                    out_features = intermediate_size,
                    qmap = qmap + ".input" if qmap else None,
                    out_dtype = self.interm_dtype,
                    transposed_load = transposed_load,
                    transpose_fused_weights = transpose_fused_weights,
                    ftranspose_after_load = ftranspose_after_load,
                    frange_dim = frange_dim,
                    qgroup = key + ".block_gud",
                    qbits_key = qbits_key,
                )
                up = Linear(
                    config = config,
                    key = f"{key}.{key_up}".replace("{expert_idx}", str(idx)),
                    fkey = fkey_up,
                    fidx = idx,
                    frange = (intermediate_size, intermediate_size * 2) if key_gate_up_split else None,
                    finterleaved = gate_up_interleaved,
                    in_features = hidden_size,
                    out_features = intermediate_size,
                    qmap = qmap + ".input" if qmap else None,
                    out_dtype = self.interm_dtype,
                    transposed_load = transposed_load,
                    transpose_fused_weights = transpose_fused_weights,
                    ftranspose_after_load = ftranspose_after_load,
                    frange_dim = frange_dim,
                    qgroup = key + ".block_gud",
                    qbits_key = qbits_key,
                )
                down = Linear(
                    config = config,
                    key = f"{key}.{key_down}".replace("{expert_idx}", str(idx)),
                    fkey = fkey_down,
                    fidx = idx,
                    in_features = intermediate_size,
                    out_features = hidden_size,
                    qmap = qmap + f".{idx}.down" if qmap else None,
                    out_dtype = torch.float,
                    allow_input_padding = True,
                    transposed_load = transposed_load,
                    transpose_fused_weights = transpose_fused_weights,
                    ftranspose_after_load = ftranspose_after_load,
                    # The input dim pads to match the gate/up padded output width; padded output
                    # columns (zeros, or quantization noise over zero weights) are trimmed
                    trim_padded_out = True,
                    qgroup = key + ".block_gud",
                    qbits_key = qbits_key,
                )

                self.ups.append(up)
                if gate is not None:
                    self.gates.append(gate)
                self.downs.append(down)

                self.register_submodule(up)
                self.register_submodule(gate)
                self.register_submodule(down)

        if self.gated:
            self.gateless_act = None
            match activation_fn:
                case "silu":
                    self.activation_fn_call = ext.silu_mul
                    self.activation_fn_idx = 0
                case "gelu":
                    self.activation_fn_call = ext.gelu_mul
                    self.activation_fn_idx = 1
                case "swiglu_oai":
                    self.activation_fn_call = ext.silu_oai_mul
                    self.activation_fn_idx = 3
                case "swigluoai":
                    self.activation_fn_call = self.swigluoai_mul
                    self.activation_fn_idx = -1
                case "relu2":
                    self.activation_fn_call = ext.relu2_mul
                    self.activation_fn_idx = 2
                case _:
                    raise ValueError(f"Unknown activation function {activation_fn}")
        else:
            # Gateless relu2 rides the gated fast paths via relu(u) * u = relu2(u): the act call
            # sites pass (u, u, a) and the fused MoE kernel's MOE_ACT_RELU2_NOGATE synthesizes
            # the gate lane from u
            self.activation_fn_call = ext.relu_mul if activation_fn == "relu2" else None
            self.activation_fn_idx = 2 if activation_fn == "relu2" else -1
            match activation_fn:
                case "silu": self.gateless_act = F.silu
                case "gelu": self.gateless_act = lambda x: F.gelu(x, approximate = "tanh")
                case "relu2": self.gateless_act = lambda x: torch.square(F.relu(x))
                case _:
                    raise ValueError(f"Unknown gateless activation function {activation_fn}")

        self.is_quantized = False
        self.support_fused = False
        self.support_quant_paths = False
        self.multi_gate = None
        self.multi_up = None
        self.multi_down = None

        self.routing_cfg = None
        self.experts_cfg = None

        # Persistent broadcast targets for TP ranks without the router (see forward): the BC bsz-1
        # graph bakes the routing tensors' addresses into unpatched nodes, so they must be statics
        self.bcast_sel_bsz1 = None
        self.bcast_weights_bsz1 = None

        self.e_score_correction_bias = None
        self.e_score_correction_bias_key = key_e_score_bias
        self.per_expert_scale = None
        self.per_expert_scale_key = key_per_expert_scale

        self.shared_experts = shared_experts
        if shared_experts is not None:
            self.register_submodule(shared_experts)

        match router_type:
            case "std": self.routing_fn = routing_std
            case "std_bias": self.routing_fn = routing_std_bias
            case "ds3": self.routing_fn = routing_ds3
            case "dots": self.routing_fn = routing_dots
            case _: raise ValueError(f"Unknown router type {router_type}")

        self.tp_reduce = False
        # NCCL process group for pair-wise MoE all-reduce (moe_ep_tp); None -> global all-reduce.
        self.moe_pair_group = None

        self.shared_experts_post_norm = shared_experts_post_norm
        self.router_pre_norm = router_pre_norm
        self.routed_pre_norm = routed_pre_norm
        self.routed_post_norm = routed_post_norm
        self.register_submodule(self.shared_experts_post_norm)
        self.register_submodule(self.router_pre_norm)
        self.register_submodule(self.routed_pre_norm)
        self.register_submodule(self.routed_post_norm)

        self.bc = None
        self.bc_sh_exp = False
        self.fused_mode_buffers = None
        self.ep_peer: BlockSparseMLP | None = None
        self.ep_runtime: EPIslandRuntime | None = None
        self.ep_peers: list[BlockSparseMLP] = []
        self.ep_runtimes: list[EPIslandRuntime] = []
        self.ep_split_expert: int | None = None
        self.ep_peer_duplicate = False
        self.ep_verifier_only = False


    @staticmethod
    def _use_gemv_bsz1():
        return os.environ.get("EXL3_GEMV_BSZ1", "0") != "0"


    @staticmethod
    def _use_mtp_verify_moe_batch():
        return os.environ.get("GLM_MTP_VERIFY_MOE_BATCH") == "1"


    @staticmethod
    def _use_mtp_verify_moe_batch_capture():
        return (
            not torch.cuda.is_current_stream_capturing()
            or os.environ.get("GLM_MTP_VERIFY_MOE_BATCH_CAPTURE", "0") == "1"
        )


    def _should_use_ep_island(self, rows: int, params: dict) -> bool:
        if (
            (self.ep_peer is None and not getattr(self, "ep_peers", []))
            or params.get("_ep_island_local_only")
        ):
            return False
        if getattr(self, "ep_verifier_only", False) and not (
            params.get("glm_forward_mode") == "target_verify"
            or bool(params.get("glm_target_verify", False))
        ):
            return False
        if self.ep_peer_duplicate:
            return 1 < rows <= TEMP_ROWS_GRAPH // self.num_experts_per_tok
        return True


    @staticmethod
    def _run_expert_mgemm_bsz1(
        A,
        ptrs_trellis,
        C,
        ptrs_suh,
        A_had,
        ptrs_svh,
        selected_experts,
        routing_weights,
        K,
        mcg,
        mul1,
        min_expert,
        max_expert,
    ):
        if BlockSparseMLP._use_gemv_bsz1():
            ext.exl3_gemv_mgemm_gr(
                A,
                ptrs_trellis,
                C,
                ptrs_suh,
                A_had,
                ptrs_svh,
                selected_experts,
                routing_weights,
                K,
                mcg,
                mul1,
                min_expert,
                max_expert,
            )
        else:
            ext.exl3_mgemm(
                A,
                ptrs_trellis,
                C,
                ptrs_suh,
                A_had,
                ptrs_svh,
                selected_experts,
                routing_weights,
                K,
                -1,
                mcg,
                mul1,
                min_expert,
                max_expert,
                0,
            )


    @staticmethod
    def _run_expert_mgemm_grouped(
        A,
        ptrs_trellis,
        C,
        ptrs_suh,
        A_had,
        ptrs_svh,
        selected_experts,
        routing_weights,
        K,
        mcg,
        mul1,
        min_expert,
        max_expert,
        input_per_token,
        slots_per_token,
    ):
        ext.exl3_gemv_mgemm_gr_grouped(
            A,
            ptrs_trellis,
            C,
            ptrs_suh,
            A_had,
            ptrs_svh,
            selected_experts,
            routing_weights,
            K,
            mcg,
            mul1,
            min_expert,
            max_expert,
            input_per_token,
            slots_per_token,
        )


    @override
    def optimizer_targets(self):
        g, u, d = [], [], []
        for m in self.gates: g += m.optimizer_targets()
        for m in self.ups: u += m.optimizer_targets()
        for m in self.downs: d += m.optimizer_targets()
        if self.shared_experts:
            s = self.shared_experts.optimizer_targets()
            return [s, [g + u, d]]
        else:
            return [[g + u, d]]


    def _compute_f_threshold(self) -> int:
        """Compute the minimum batch size that selects the fused batched MoE path
        (Arm 1: ``bsz >= f_threshold``) instead of the per-token mgemm loop.

        Default is ``min(num_experts // num_experts_per_tok, 4)``. Override with
        ``EXL_BSM_F_THRESHOLD=<int>`` to route small-batch forward (e.g. the 3-4
        token MTP target-verify window) through the fused kernel for fewer
        Python-driven launches and CUDA-graph compatibility.
        """
        if self.ep_expert_bank:
            return TEMP_ROWS_GRAPH // self.num_experts_per_tok + 1
        default = min(self.num_experts // self.num_experts_per_tok, 4)
        env_val = os.environ.get("EXL_BSM_F_THRESHOLD")
        if env_val is not None:
            try:
                return max(1, int(env_val))
            except ValueError:
                pass
        return default


    def configure_ep_island(
        self,
        runtime: EPIslandRuntime,
        split_expert: int,
        duplicate_peer: bool = False,
        verifier_only: bool = False,
    ):
        """Configure an unloaded MoE for whole-expert island parallelism."""
        if self.device is not None:
            raise RuntimeError(f"Cannot configure loaded EP module {self.key}")
        if self.ep_runtime is not None:
            raise RuntimeError(f"EP module {self.key} is already configured")
        if self.num_local_experts != self.num_experts:
            raise RuntimeError(f"EP module {self.key} is already expert-sharded")
        if runtime.hidden_size != self.hidden_size:
            raise ValueError("EP island hidden size does not match MoE module")
        if runtime.num_experts_per_tok != self.num_experts_per_tok:
            raise ValueError("EP island Top-K does not match MoE module")
        if self.routed_post_norm is not None:
            raise NotImplementedError("EP island does not yet support routed_post_norm")

        if not 0 < split_expert < self.num_experts:
            raise ValueError(
                f"split_expert must be inside (0, {self.num_experts}), got {split_expert}"
            )

        if duplicate_peer:
            self.ep_runtime = runtime
            self.ep_split_expert = split_expert
            self.ep_peer_duplicate = True
            self.ep_verifier_only = verifier_only
            return

        peer_gates = self.gates[split_expert:]
        peer_ups = self.ups[split_expert:]
        peer_downs = self.downs[split_expert:]
        peer_module_ids = {
            id(module)
            for module in peer_gates + peer_ups + peer_downs
        }

        peer = BlockSparseMLP(
            config = self.config,
            key = self.key,
            hidden_size = self.hidden_size,
            intermediate_size = self.intermediate_size,
            num_experts = self.num_experts,
            num_experts_per_tok = self.num_experts_per_tok,
            num_local_experts = self.num_experts - split_expert,
            out_dtype = torch.float,
            activation_fn = self.activation_fn,
            act_limit = self.act_limit,
            swiglu_alpha = self.swiglu_alpha,
            swiglu_beta = self.swiglu_beta,
            interm_dtype = self.interm_dtype,
            router_type = self.router_type,
            routed_scaling_factor = self.routed_scaling_factor,
            n_group = self.n_group,
            topk_group = self.topk_group,
            gates = peer_gates,
            ups = peer_ups,
            downs = peer_downs,
            routing_first = split_expert,
            routing_last = self.num_experts,
            routing_device = runtime.owner_device,
            key_e_score_bias = None,
        )
        for up, gate, down in zip(peer_ups, peer_gates, peer_downs):
            peer.register_submodule(up)
            peer.register_submodule(gate)
            peer.register_submodule(down)

        self.gates = self.gates[:split_expert]
        self.ups = self.ups[:split_expert]
        self.downs = self.downs[:split_expert]
        self.modules = [
            module for module in self.modules
            if id(module) not in peer_module_ids
        ]
        self.num_local_experts = split_expert
        self.num_slices = split_expert
        self.routing_first = 0
        self.routing_last = split_expert
        self.routing_device = runtime.owner_device
        self.ep_expert_bank = True
        peer.ep_expert_bank = True
        self.ep_peer = peer
        self.ep_runtime = runtime
        self.ep_split_expert = split_expert


    def configure_ep_island_group(
        self,
        runtimes: list[EPIslandRuntime],
        partition_widths: list[int],
    ):
        """Configure an unloaded whole-expert island with multiple peer banks."""
        if self.device is not None:
            raise RuntimeError(f"Cannot configure loaded EP module {self.key}")
        if self.ep_runtime is not None:
            raise RuntimeError(f"EP module {self.key} is already configured")
        if self.num_local_experts != self.num_experts:
            raise RuntimeError(f"EP module {self.key} is already expert-sharded")
        if not runtimes:
            raise ValueError("multi-peer EP requires at least one runtime")
        if len(partition_widths) != len(runtimes) + 1:
            raise ValueError(
                "EP partition widths must contain one owner width plus one per peer"
            )
        if partition_widths[0] < 0 or any(
            width <= 0 for width in partition_widths[1:]
        ):
            raise ValueError("EP owner width may be zero; peer widths must be positive")
        if sum(partition_widths) != self.num_experts:
            raise ValueError(
                f"EP partition widths sum to {sum(partition_widths)}, expected {self.num_experts}"
            )
        owner_device = runtimes[0].owner_device
        peer_devices = [runtime.peer_device for runtime in runtimes]
        if len(set(peer_devices)) != len(peer_devices):
            raise ValueError("EP peer devices must be distinct")
        for runtime in runtimes:
            if runtime.owner_device != owner_device:
                raise ValueError("EP runtimes must share one owner device")
            if runtime.hidden_size != self.hidden_size:
                raise ValueError("EP island hidden size does not match MoE module")
            if runtime.num_experts_per_tok != self.num_experts_per_tok:
                raise ValueError("EP island Top-K does not match MoE module")
        if self.routed_post_norm is not None:
            raise NotImplementedError("EP island does not yet support routed_post_norm")

        original_gates = self.gates
        original_ups = self.ups
        original_downs = self.downs
        peer_modules = []
        first = partition_widths[0]
        for runtime, width in zip(runtimes, partition_widths[1:]):
            last = first + width
            peer_gates = original_gates[first:last]
            peer_ups = original_ups[first:last]
            peer_downs = original_downs[first:last]
            peer = BlockSparseMLP(
                config = self.config,
                key = self.key,
                hidden_size = self.hidden_size,
                intermediate_size = self.intermediate_size,
                num_experts = self.num_experts,
                num_experts_per_tok = self.num_experts_per_tok,
                num_local_experts = width,
                out_dtype = torch.float,
                activation_fn = self.activation_fn,
                act_limit = self.act_limit,
                swiglu_alpha = self.swiglu_alpha,
                swiglu_beta = self.swiglu_beta,
                interm_dtype = self.interm_dtype,
                router_type = self.router_type,
                routed_scaling_factor = self.routed_scaling_factor,
                n_group = self.n_group,
                topk_group = self.topk_group,
                gates = peer_gates,
                ups = peer_ups,
                downs = peer_downs,
                routing_first = first,
                routing_last = last,
                routing_device = owner_device,
                key_e_score_bias = None,
            )
            for up, gate, down in zip(peer_ups, peer_gates, peer_downs):
                peer.register_submodule(up)
                peer.register_submodule(gate)
                peer.register_submodule(down)
            peer.ep_expert_bank = True
            peer_modules.append(peer)
            first = last

        owner_width = partition_widths[0]
        remote_ids = {
            id(module)
            for module in (
                original_gates[owner_width:]
                + original_ups[owner_width:]
                + original_downs[owner_width:]
            )
        }
        self.gates = original_gates[:owner_width]
        self.ups = original_ups[:owner_width]
        self.downs = original_downs[:owner_width]
        self.modules = [module for module in self.modules if id(module) not in remote_ids]
        self.num_local_experts = owner_width
        self.num_slices = owner_width
        self.routing_first = 0
        self.routing_last = owner_width
        self.routing_device = owner_device
        self.ep_expert_bank = True
        self.ep_peers = peer_modules
        self.ep_runtimes = list(runtimes)
        self.ep_runtime = runtimes[0]
        self.ep_split_expert = owner_width


    def load_local(self, **kwargs):

        # Test if experts can be fused
        num_exl3_tensors = 0
        num_nonexl3_tensors = 0
        for l in self.gates + self.ups + self.downs:
            if l.quant_type == "exl3":
                num_exl3_tensors += 1
            else:
                num_nonexl3_tensors += 1
        if num_exl3_tensors and num_nonexl3_tensors:
            print(f" !! Warning, partially quantized block-sparse MLP layer: {self.key}")
        self.is_quantized = (num_exl3_tensors > 0 and num_nonexl3_tensors == 0)

        # The quantized fast paths (mgemm/BC/fused kernels) don't yet support per-expert biases,
        # activations other than silu/gelu (or gateless relu2), or trimmed (padded) down
        # projections; configurations with any of those run every batch size through the dense
        # per-expert path, which handles all of them (gpt-oss)
        self.support_quant_paths = (
            self.is_quantized and
            (self.activation_fn in ("silu", "gelu") if self.gated else self.activation_fn == "relu2") and
            all(l.inner.bias is None for l in self.gates + self.ups + self.downs) and
            all(not l.trim_padded_out or l.out_features == l.out_features_unpadded for l in self.downs)
        )

        # The BC bsz-1 graph additionally supports the gpt-oss activation, per-expert biases
        # (all-or-nothing per projection) and padded dims (zero-padded input staging + trimmed
        # output); the raw mgemm and dense BC paths do not, so those configurations run the
        # dense per-expert path for every other batch shape
        def _uniform_bias(ls):
            has = [l.inner.bias is not None for l in ls]
            return all(has) or not any(has)
        self.support_bc_bsz1 = (
            self.is_quantized and
            (self.activation_fn in ("silu", "gelu", "swiglu_oai") if self.gated else self.activation_fn == "relu2") and
            _uniform_bias(self.gates) and _uniform_bias(self.ups) and _uniform_bias(self.downs) and
            self.shared_experts is None
        )

        # Make fused modules (only used by the quantized fast paths). Gateless experts have no
        # gate MultiLinear; the up module doubles as a placeholder wherever the fast paths want
        # gate pointer tables (never dereferenced, the gate GEMMs are skipped)
        if (self.support_quant_paths or self.support_bc_bsz1) and not self.config.infer_params.no_reconstruct:
            self.multi_gate = MultiLinear(self.device, self.gates, allow_bias = True) if self.gated else None
            self.multi_up = MultiLinear(self.device, self.ups, allow_bias = True)
            self.multi_down = MultiLinear(self.device, self.downs, allow_bias = True)

            # Enable fully fused kernel if possible (uniform mcg or mul1 codebook across gate/up/down,
            # and an activation the fused kernel implements)
            cbs = (
                self.multi_gate.q_cb() if self.gated else self.multi_up.q_cb(),
                self.multi_up.q_cb(),
                self.multi_down.q_cb(),
            )
            self.support_fused = (
                cbs[0] == cbs[1] == cbs[2] and cbs[0] in ((True, False), (False, True)) and
                self.support_quant_paths
            )

        # Temp buffers for graph, dq and fused-bsz1 paths
        numex = self.num_experts_per_tok
        H = self.hidden_size
        # The gate/up input width and the down output width are the (possibly 128-padded)
        # quantized dims; both equal H for aligned models
        Hi = self.ups[0].in_features
        Ho = self.downs[0].out_features
        I = self.intermediate_size_padded
        device = self.device

        temp_hidden = g_tensor_cache.get(device, (TEMP_ROWS_GRAPH * 2, Hi), torch.half, "moe1_temp_hidden")
        temp_interm = g_tensor_cache.get(device, (TEMP_ROWS_GRAPH * 2, I), self.interm_dtype, "moe1_temp_interm")
        temp_activa = g_tensor_cache.get(device, (TEMP_ROWS_GRAPH, I), torch.half, "moe1_temp_activa")
        temp_output = g_tensor_cache.get(device, (TEMP_ROWS_GRAPH, Ho), torch.float, "moe1_temp_output")

        yh = temp_hidden[:numex].view(numex, 1, Hi)
        interm_g = temp_interm[:numex].view(numex, 1, I)
        interm_u = temp_interm[numex:numex*2].view(numex, 1, I)
        interm_a = temp_activa[:numex].view(numex, 1, I)
        yh2 = temp_hidden
        interm_gu = temp_interm
        interm_a2 = temp_activa
        out_d = temp_output[:numex].view(numex, 1, Ho)
        out_d2 = temp_output

        # Expert interval for split module (-1, -1) indicate no split
        mine, maxe = self.routing_first, self.routing_last
        if mine is None or maxe - mine == self.num_experts:
            mine, maxe = -1, -1

        # Exact-width bsz-1 output when the down projection is padded (the BC graph copies the
        # trimmed columns out of the padded reduction)
        out_trim = None
        if Ho != H:
            out_trim = g_tensor_cache.get(device, (1, H), torch.float, "moe1_out_trim")

        cfg = ExpertsCFG(
            yh = yh,
            yh2 = yh2,
            interm_gu = interm_gu,
            interm_g = interm_g,
            interm_u = interm_u,
            interm_a = interm_a,
            interm_a2 = interm_a2,
            out_d = out_d,
            out_d2 = out_d2,
            min_expert = mine,
            max_expert = maxe,
            out_trim = out_trim,
        )
        self.experts_cfg = cfg

        if self.support_quant_paths or self.support_bc_bsz1:

            # Embed bound classes for shared experts and shared gate
            sh_exp_bc = None
            sh_exp_t = None
            sh_gate_bc = None
            sh_gate_t = None
            self.bc_sh_exp = False
            if (
                self.shared_experts
                and isinstance(self.shared_experts, GatedMLP)
                and self.shared_experts.bc is not None
                and self.shared_experts_post_norm is None   # TODO: embed post_norm in BC
                and not self.alt_residual_channel  # TODO: allow residual channel switching in BC (Gemma4)
            ):
                self.bc_sh_exp = True
                sh_exp_bc = self.shared_experts.bc
                sh_exp_t = torch.empty((1, 1, H), dtype = torch.float, device = self.device)
                if self.shared_gate:
                    assert self.shared_gate.quant_type == "fp16"
                    sh_gate_bc = self.shared_gate.inner.bc
                    sh_gate_t = torch.empty((1, 1, 1), dtype = self.shared_gate.out_dtype, device = self.device)

            # Pointer lists for fused modes. Gateless experts reuse the up tables as gate
            # placeholders: valid memory for the (uniform) table loads, never dereferenced
            u_trellis_ptr = torch.tensor([l.inner.trellis.data_ptr() for l in self.ups])
            u_suh_ptr = torch.tensor([l.inner.suh.data_ptr() for l in self.ups])
            u_svh_ptr = torch.tensor([l.inner.svh.data_ptr() for l in self.ups])
            if self.gated:
                g_trellis_ptr = torch.tensor([l.inner.trellis.data_ptr() for l in self.gates])
                g_suh_ptr = torch.tensor([l.inner.suh.data_ptr() for l in self.gates])
                g_svh_ptr = torch.tensor([l.inner.svh.data_ptr() for l in self.gates])
            else:
                g_trellis_ptr, g_suh_ptr, g_svh_ptr = u_trellis_ptr, u_suh_ptr, u_svh_ptr
            gu_trellis_ptr = torch.stack((g_trellis_ptr, u_trellis_ptr), dim = 0).T.contiguous().to(self.device)
            gu_suh_ptr = torch.stack((g_suh_ptr, u_suh_ptr), dim = 0).T.contiguous().to(self.device)
            gu_svh_ptr = torch.stack((g_svh_ptr, u_svh_ptr), dim = 0).T.contiguous().to(self.device)

            dq_temp_up = g_tensor_cache.get(device, (Hi, I), torch.half, "dq_temp")
            dq_temp_down = dq_temp_up.view(I, Ho)

            # Per-expert bias pointer tables and padded-input staging for the bsz-1 graph
            def _bias_ptrs(ls):
                if ls[0].inner.bias is None:
                    return None
                return torch.tensor([l.inner.bias.data_ptr() for l in ls],
                                    dtype = torch.long, device = device)
            gate_bias_ptrs = _bias_ptrs(self.gates) if self.gated else None
            up_bias_ptrs = _bias_ptrs(self.ups)
            down_bias_ptrs = _bias_ptrs(self.downs)
            y_pad = None
            if Hi != H:
                y_pad = g_tensor_cache.get(device, (1, Hi), torch.half, "moe1_y_pad")
                y_pad.zero_()

            # Bound class for graph, dq and fused-bsz1 paths (gateless: the up module stands in
            # for the unused gate pointer args, and the gates list is empty)
            multi_gate = self.multi_gate if self.gated else self.multi_up
            self.bc = ext.BC_BlockSparseMLP(
                yh2,
                cfg.yh,
                interm_gu,
                cfg.interm_g,
                cfg.interm_u,
                cfg.interm_a,
                interm_a2,
                cfg.out_d,
                cfg.out_d2,
                sh_exp_t,
                sh_gate_t,
                dq_temp_up,
                dq_temp_down,
                cfg.min_expert,
                cfg.max_expert,
                multi_gate.ptrs_trellis,
                multi_gate.ptrs_suh,
                multi_gate.ptrs_svh,
                multi_gate.K,
                multi_gate.mcg,
                multi_gate.mul1,
                self.multi_up.ptrs_trellis,
                self.multi_up.ptrs_suh,
                self.multi_up.ptrs_svh,
                self.multi_up.K,
                self.multi_up.mcg,
                self.multi_up.mul1,
                self.multi_down.ptrs_trellis,
                self.multi_down.ptrs_suh,
                self.multi_down.ptrs_svh,
                self.multi_down.K,
                self.multi_down.mcg,
                self.multi_down.mul1,
                self.activation_fn == "silu",
                self.activation_fn == "gelu",
                self.activation_fn == "swiglu_oai",
                sh_exp_bc,
                sh_gate_bc,
                self.act_limit,
                [x.inner.bc for x in self.gates],
                [x.inner.bc for x in self.ups],
                [x.inner.bc for x in self.downs],
                gu_trellis_ptr,
                gu_suh_ptr,
                gu_svh_ptr,
                gate_bias_ptrs,
                up_bias_ptrs,
                down_bias_ptrs,
                y_pad,
                cfg.out_trim,
                act_relu2 = self.activation_fn == "relu2",
            )

            # Larger buffers for fused path, if supported
            if self.support_fused:
                C = ext.exl3_moe_max_concurrency(torch.device(device).index)
                self.fused_mode_buffers = FusedBuffers(
                    temp_state_g = g_tensor_cache.get(device, (C, TEMP_ROWS_FUSED, H), torch.half, "moe2_temp_state_g"),
                    temp_state_u = g_tensor_cache.get(device, (C, TEMP_ROWS_FUSED, H), torch.half, "moe2_temp_state_u"),
                    temp_intermediate_g = g_tensor_cache.get(device, (C, TEMP_ROWS_FUSED, I), torch.half, "moe2_temp_intermediate_g"),
                    temp_intermediate_u = g_tensor_cache.get(device, (C, TEMP_ROWS_FUSED, I), torch.half, "moe2_temp_intermediate_u"),
                )
                self.f_threshold = self._compute_f_threshold()


    def load_routing(self, **kwargs):

        max_small_rows = 4
        selected_bytes = max_small_rows * self.num_experts_per_tok * torch.tensor([], dtype = torch.long).element_size()
        weights_bytes = max_small_rows * self.num_experts_per_tok * torch.tensor([], dtype = torch.half).element_size()
        routing_broadcast_small = torch.empty(
            selected_bytes + weights_bytes,
            dtype = torch.uint8,
            device = self.device,
        )
        selected_experts_small = (
            routing_broadcast_small[:selected_bytes]
            .view(torch.long)
            .view(max_small_rows, self.num_experts_per_tok)
        )
        routing_weights_small = (
            routing_broadcast_small[selected_bytes:]
            .view(torch.half)
            .view(max_small_rows, self.num_experts_per_tok)
        )
        router_logits_small = torch.empty(
            (max_small_rows, self.num_experts),
            dtype = torch.half,
            device = self.device,
        )
        router_logits_bsz1 = router_logits_small[:1]
        routing_weights_bsz1 = routing_weights_small[:1]
        selected_experts_bsz1 = selected_experts_small[:1]

        self.routing_cfg = RoutingCFG(
            gate_tensor = self.routing_gate.inner.weight,
            router_bias = getattr(self.routing_gate.inner, "bias", None),
            num_experts = self.num_experts,
            num_experts_per_tok = self.num_experts_per_tok,
            router_logits_bsz1 = router_logits_bsz1,
            routing_weights_bsz1 = routing_weights_bsz1,
            selected_experts_bsz1 = selected_experts_bsz1,
            e_score_correction_bias = self.e_score_correction_bias,
            routed_scaling_factor = self.routed_scaling_factor,
            n_group = self.n_group,
            topk_group = self.topk_group,
            per_expert_scale = self.per_expert_scale,
            router_logits_small = router_logits_small,
            routing_weights_small = routing_weights_small,
            selected_experts_small = selected_experts_small,
            routing_broadcast_small = routing_broadcast_small,
        )


    def _routing_receive_buffers(self, bsz: int) -> tuple[torch.Tensor, torch.Tensor]:
        # The batch-1 BC path captures these pointers in its internal CUDA graph.
        # TP channel splits route on one rank and broadcast to the others, so the
        # receive ranks must reuse their preallocated routing buffers as well.
        if (
            packed_routing_broadcast_enabled()
            and self.router_type in ("std", "dots")
            and self.routing_cfg is not None
            and self.routing_cfg.selected_experts_small is not None
            and bsz <= self.routing_cfg.selected_experts_small.shape[0]
        ):
            return (
                self.routing_cfg.selected_experts_small[:bsz],
                self.routing_cfg.routing_weights_small[:bsz],
            )
        if bsz == 1:
            if self.routing_cfg is not None:
                return (
                    self.routing_cfg.selected_experts_bsz1,
                    self.routing_cfg.routing_weights_bsz1,
                )
            if self.bcast_sel_bsz1 is None:
                self.bcast_sel_bsz1 = torch.empty(
                    (1, self.num_experts_per_tok),
                    dtype = torch.long,
                    device = self.device,
                )
                self.bcast_weights_bsz1 = torch.empty(
                    (1, self.num_experts_per_tok),
                    dtype = torch.half,
                    device = self.device,
                )
            return self.bcast_sel_bsz1, self.bcast_weights_bsz1
        return (
            torch.empty(
                (bsz, self.num_experts_per_tok),
                dtype = torch.long,
                device = self.device,
            ),
            torch.empty(
                (bsz, self.num_experts_per_tok),
                dtype = torch.half,
                device = self.device,
            ),
        )


    def _materialize_ep_expert_duplicate(self):
        """Keep the native full owner bank and duplicate the peer expert range."""
        runtime = self.ep_runtime
        split = self.ep_split_expert
        if (
            runtime is None
            or split is None
            or not self.ep_peer_duplicate
        ):
            raise RuntimeError("MoE peer-duplicate expert island is not configured")

        peer_device = runtime.peer_device
        full_intermediate = self.intermediate_size
        peer_gates = [
            self._ep_slice_loaded_linear(module, True, 0, full_intermediate, peer_device)
            for module in self.gates[split:]
        ]
        peer_ups = [
            self._ep_slice_loaded_linear(module, True, 0, full_intermediate, peer_device)
            for module in self.ups[split:]
        ]
        peer_downs = [
            self._ep_slice_loaded_linear(module, False, 0, full_intermediate, peer_device)
            for module in self.downs[split:]
        ]
        peer = BlockSparseMLP(
            config = self.config,
            key = self.key,
            hidden_size = self.hidden_size,
            intermediate_size = full_intermediate,
            num_experts = self.num_experts,
            num_experts_per_tok = self.num_experts_per_tok,
            num_local_experts = self.num_experts - split,
            out_dtype = torch.float,
            activation_fn = self.activation_fn,
            act_limit = self.act_limit,
            swiglu_alpha = self.swiglu_alpha,
            swiglu_beta = self.swiglu_beta,
            interm_dtype = self.interm_dtype,
            router_type = self.router_type,
            routed_scaling_factor = self.routed_scaling_factor,
            n_group = self.n_group,
            topk_group = self.topk_group,
            gates = peer_gates,
            ups = peer_ups,
            downs = peer_downs,
            routing_first = split,
            routing_last = self.num_experts,
            routing_device = runtime.owner_device,
            key_e_score_bias = None,
        )
        for up, gate, down in zip(peer_ups, peer_gates, peer_downs):
            peer.register_submodule(up)
            peer.register_submodule(gate)
            peer.register_submodule(down)
        peer.device = peer_device
        peer.ep_expert_bank = True
        self.ep_peer = peer


    @override
    def load(self, device: torch.Device, **kwargs):
        if self.ep_runtime is not None and torch.device(device) != self.ep_runtime.owner_device:
            raise RuntimeError(
                f"EP owner module {self.key} must load on {self.ep_runtime.owner_device}, "
                f"got {device}"
            )
        super().load(device, **kwargs)

        if self.e_score_correction_bias_key:
            for k in [self.e_score_correction_bias_key, "gate.e_score_correction_bias"]:
                self.e_score_correction_bias = self.config.stc.get_tensor(
                    f"{self.key}.{k}",
                    self.device,
                    optional = True,
                    float2half = True,
                )
                if self.e_score_correction_bias is not None:
                    break
        if self.per_expert_scale_key:
            self.per_expert_scale = self.config.stc.get_tensor(
                f"{self.key}.{self.per_expert_scale_key}",
                self.device,
                optional = True,
                allow_bf16 = True,
            )
        if device is not None and torch.device(device).type == "cuda":
            if self.ep_peer_duplicate:
                self._materialize_ep_expert_duplicate()
            if self.num_local_experts:
                self.load_local(**kwargs)
            if self.routing_gate is not None:
                self.load_routing(**kwargs)
            if self.ep_peer is not None:
                if self.ep_peer_duplicate:
                    self.ep_peer.load_local(**kwargs)
                else:
                    self.ep_peer.load(self.ep_runtime.peer_device, **kwargs)
            for peer, runtime in zip(self.ep_peers, self.ep_runtimes):
                peer.load(runtime.peer_device, **kwargs)


    @override
    def unload(self):
        if self.ep_peer is not None:
            self.ep_peer.unload()
        for peer in self.ep_peers:
            peer.unload()
        self.bc = None
        self.fused_mode_buffers = None
        if self.multi_gate is not None:
            self.multi_gate.unload()
            self.multi_gate = None
        if self.multi_up is not None:
            self.multi_up.unload()
            self.multi_up = None
        if self.multi_down is not None:
            self.multi_down.unload()
            self.multi_down = None
        self.routing_cfg = None
        self.experts_cfg = None
        self.e_score_correction_bias = None
        self.per_expert_scale = None
        self.bcast_sel_bsz1 = None
        self.bcast_weights_bsz1 = None
        super().unload()


    def _forward_ep_grouped_experts(
        self,
        y: torch.Tensor,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        output_shape: torch.Size,
        routing_first: int | None = None,
        routing_last: int | None = None,
    ) -> torch.Tensor:
        """Allocation-free grouped expert contribution for an EP small window."""
        cfg = self.experts_cfg
        rows = y.shape[0]
        top_k = selected_experts.shape[1]
        num_slots = rows * top_k
        if not (
            self.is_quantized
            and self._use_gemv_bsz1()
            and hasattr(ext, "exl3_gemv_mgemm_gr_grouped")
            and num_slots <= cfg.out_d2.shape[0]
            and num_slots * 2 <= cfg.interm_gu.shape[0]
            and num_slots <= cfg.interm_a2.shape[0]
            and num_slots <= cfg.yh2.shape[0]
        ):
            raise RuntimeError("EP grouped expert window exceeds persistent small-row buffers")

        if (routing_first is None) != (routing_last is None):
            raise ValueError("routing_first and routing_last overrides must be provided together")
        mine = self.routing_first if routing_first is None else routing_first
        maxe = self.routing_last if routing_last is None else routing_last
        if mine is None or maxe - mine == self.num_experts:
            mine, maxe = -1, -1

        y_group = y.unsqueeze(1)
        yh = cfg.yh2[:num_slots].view(num_slots, 1, self.hidden_size)
        interm_g = cfg.interm_gu[:num_slots].view(
            num_slots, 1, self.intermediate_size_padded
        )
        interm_u = cfg.interm_gu[num_slots:num_slots * 2].view(
            num_slots, 1, self.intermediate_size_padded
        )
        interm_a = cfg.interm_a2[:num_slots].view(
            num_slots, 1, self.intermediate_size_padded
        )
        out_d = cfg.out_d2[:num_slots].view(num_slots, 1, self.hidden_size)

        self._run_expert_mgemm_grouped(
            y_group,
            self.multi_gate.ptrs_trellis,
            interm_g,
            self.multi_gate.ptrs_suh,
            yh,
            self.multi_gate.ptrs_svh,
            selected_experts,
            None,
            self.multi_gate.K,
            self.multi_gate.mcg,
            self.multi_gate.mul1,
            mine,
            maxe,
            True,
            top_k,
        )
        self._run_expert_mgemm_grouped(
            y_group,
            self.multi_up.ptrs_trellis,
            interm_u,
            self.multi_up.ptrs_suh,
            yh,
            self.multi_up.ptrs_svh,
            selected_experts,
            None,
            self.multi_up.K,
            self.multi_up.mcg,
            self.multi_up.mul1,
            mine,
            maxe,
            True,
            top_k,
        )
        self.activation_fn_call(interm_g, interm_u, interm_a, self.act_limit)
        self._run_expert_mgemm_grouped(
            interm_a,
            self.multi_down.ptrs_trellis,
            out_d,
            self.multi_down.ptrs_suh,
            interm_a,
            self.multi_down.ptrs_svh,
            selected_experts,
            routing_weights,
            self.multi_down.K,
            self.multi_down.mcg,
            self.multi_down.mul1,
            mine,
            maxe,
            False,
            top_k,
        )
        return out_d[0:num_slots:top_k, 0, :].view(output_shape)


    def _forward_ep_owner_shared(
        self,
        x: torch.Tensor,
        final_hidden_states: torch.Tensor,
        params: dict,
        rows: int,
    ):
        if self.shared_experts:
            shared = self.shared_experts.forward(x, params)
            if self.shared_experts_post_norm:
                shared = self.shared_experts_post_norm.forward(shared, params)
            if self.shared_gate:
                if rows > 32:
                    gate = self.shared_gate.forward(x, params)
                    ext.add_sigmoid_gate(shared, gate, final_hidden_states)
                else:
                    ext.add_sigmoid_gate_proj(
                        shared,
                        x,
                        final_hidden_states,
                        self.shared_gate.inner.weight,
                    )
            else:
                final_hidden_states += shared


    def _forward_ep_island(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        if self.ep_peers:
            return self._forward_ep_island_group(
                x,
                y,
                selected_experts,
                routing_weights,
                params,
                out_dtype,
            )
        runtime = self.ep_runtime
        peer = self.ep_peer
        if runtime is None or peer is None:
            raise RuntimeError("EP island runtime is not configured")
        local = self
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("EP island currently requires eager execution")

        # P0 exposure attribution for PLAN_ISLAND_BEAT_LS_V3_2026-07-14.md.
        # These are host/enqueue durations, not CUDA execution times. Keep the
        # brackets inside the existing opt-in BSM profiler so production pays
        # no perf_counter or aggregation cost.
        _ep_prof = bsm_phase_enabled()
        _ep_total_t0 = time.perf_counter() if _ep_prof else 0.0
        _ep_phase_t0 = _ep_total_t0
        rows = y.shape[0]
        runtime.check_rows(rows)

        owner_stream = torch.cuda.current_stream(runtime.owner_device)
        owner_wire, owner_hidden, owner_selected, owner_weights = runtime.wire_views(rows)
        peer_wire, peer_hidden, peer_selected, peer_weights = runtime.wire_views(rows, peer = True)

        # Pack hidden rows, global expert IDs and routing weights on the owner.
        # The peer receives the complete payload through direct P2P or the
        # capacity-oriented pinned-host fallback selected by the runtime.
        owner_hidden.copy_(y)
        owner_selected.copy_(selected_experts)
        owner_weights.copy_(routing_weights)
        if runtime.cpu_bounce:
            runtime.host_wire[:owner_wire.numel()].copy_(
                owner_wire,
                non_blocking = True,
            )
        runtime.input_ready.record(owner_stream)
        if _ep_prof:
            _ep_now = time.perf_counter()
            bsm_phase_record_wall("ep_pack_host", runtime.owner_device, _ep_phase_t0, _ep_now)
            _ep_phase_t0 = _ep_now

        with torch.cuda.stream(runtime.peer_stream):
            runtime.peer_stream.wait_event(runtime.input_ready)
            peer_wire.copy_(
                runtime.host_wire[:owner_wire.numel()]
                if runtime.cpu_bounce else owner_wire,
                non_blocking = True,
            )
            if rows <= TEMP_ROWS_GRAPH // self.num_experts_per_tok:
                peer_output = peer._forward_ep_grouped_experts(
                    peer_hidden,
                    peer_selected,
                    peer_weights,
                    x.shape,
                )
            else:
                peer_params = runtime.peer_params
                peer_params["_ep_prepared_y"] = peer_hidden
                peer_params["_ep_preselected"] = (
                    peer_selected,
                    peer_weights,
                )
                peer_output = peer.forward(
                    peer_hidden.view(x.shape),
                    peer_params,
                    out_dtype = None,
                )
            runtime.peer_return[:rows].copy_(
                peer_output.view(rows, self.hidden_size)
            )
            if runtime.cpu_bounce:
                runtime.host_return[:rows].copy_(
                    runtime.peer_return[:rows],
                    non_blocking = True,
                )
            runtime.peer_done.record(runtime.peer_stream)
        if _ep_prof:
            _ep_now = time.perf_counter()
            bsm_phase_record_wall("ep_peer_enqueue_host", runtime.owner_device, _ep_phase_t0, _ep_now)
            _ep_phase_t0 = _ep_now

        if rows <= TEMP_ROWS_GRAPH // self.num_experts_per_tok:
            local_output = local._forward_ep_grouped_experts(
                y,
                selected_experts,
                routing_weights,
                x.shape,
                routing_first = 0,
                routing_last = self.ep_split_expert,
            )
            self._forward_ep_owner_shared(x, local_output, params, rows)
        else:
            saved_local_only = params.get("_ep_island_local_only", _EP_PARAM_MISSING)
            saved_prepared = params.get("_ep_prepared_y", _EP_PARAM_MISSING)
            saved_preselected = params.get("_ep_preselected", _EP_PARAM_MISSING)
            params["_ep_island_local_only"] = True
            params["_ep_prepared_y"] = y
            params["_ep_preselected"] = (selected_experts, routing_weights)
            try:
                local_output = self.forward(x, params, out_dtype = None)
            finally:
                for key, previous in (
                    ("_ep_island_local_only", saved_local_only),
                    ("_ep_prepared_y", saved_prepared),
                    ("_ep_preselected", saved_preselected),
                ):
                    if previous is _EP_PARAM_MISSING:
                        params.pop(key, None)
                    else:
                        params[key] = previous
        if _ep_prof:
            _ep_now = time.perf_counter()
            bsm_phase_record_wall("ep_owner_enqueue_host", runtime.owner_device, _ep_phase_t0, _ep_now)
            _ep_phase_t0 = _ep_now

        owner_stream.wait_event(runtime.peer_done)
        runtime.owner_return[:rows].copy_(
            runtime.host_return[:rows]
            if runtime.cpu_bounce else runtime.peer_return[:rows],
            non_blocking = True,
        )
        local_output.view(rows, self.hidden_size).add_(runtime.owner_return[:rows])
        if out_dtype is not None:
            local_output = local_output.to(out_dtype)
        if _ep_prof:
            _ep_now = time.perf_counter()
            bsm_phase_record_wall("ep_finish_enqueue_host", runtime.owner_device, _ep_phase_t0, _ep_now)
            bsm_phase_record_wall("ep_island_host_total", runtime.owner_device, _ep_total_t0, _ep_now)
        return local_output


    def _forward_ep_island_group(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Run one owner expert bank and multiple whole-expert peer banks."""
        runtimes = self.ep_runtimes
        peers = self.ep_peers
        if not runtimes or len(runtimes) != len(peers):
            raise RuntimeError("EP island peer group is not configured")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("EP island currently requires eager execution")

        _ep_prof = bsm_phase_enabled()
        _ep_total_t0 = time.perf_counter() if _ep_prof else 0.0
        rows = y.shape[0]
        owner_stream = torch.cuda.current_stream(runtimes[0].owner_device)
        if runtimes[0].cpu_bounce:
            owner_pack_region = "ep.owner_pack.cpu_bounce"
            peer_input_region = "ep.peer_input.cpu_bounce"
            peer_compute_region = "ep.peer_compute.cpu_bounce"
            peer_return_region = "ep.peer_return.cpu_bounce"
            owner_compute_region = "ep.owner_compute.cpu_bounce"
            owner_collect_region = "ep.owner_collect.cpu_bounce"
        else:
            owner_pack_region = "ep.owner_pack.p2p"
            peer_input_region = "ep.peer_input.p2p"
            peer_compute_region = "ep.peer_compute.p2p"
            peer_return_region = "ep.peer_return.p2p"
            owner_compute_region = "ep.owner_compute.p2p"
            owner_collect_region = "ep.owner_collect.p2p"

        for runtime, peer in zip(runtimes, peers):
            runtime.check_rows(rows)
            (
                owner_wire,
                owner_hidden,
                owner_selected,
                owner_weights,
            ) = runtime.wire_views(rows)
            peer_wire, peer_hidden, peer_selected, peer_weights = runtime.wire_views(
                rows,
                peer = True,
            )
            with _bsm_region(owner_pack_region):
                owner_hidden.copy_(y)
                owner_selected.copy_(selected_experts)
                owner_weights.copy_(routing_weights)
                if runtime.cpu_bounce:
                    runtime.host_wire[:owner_wire.numel()].copy_(
                        owner_wire,
                        non_blocking = True,
                    )
            runtime.input_ready.record(owner_stream)

            with torch.cuda.stream(runtime.peer_stream):
                runtime.peer_stream.wait_event(runtime.input_ready)
                with _bsm_region(peer_input_region):
                    peer_wire.copy_(
                        runtime.host_wire[:owner_wire.numel()]
                        if runtime.cpu_bounce else owner_wire,
                        non_blocking = True,
                    )
                with _bsm_region(peer_compute_region):
                    if rows <= TEMP_ROWS_GRAPH // self.num_experts_per_tok:
                        peer_output = peer._forward_ep_grouped_experts(
                            peer_hidden,
                            peer_selected,
                            peer_weights,
                            x.shape,
                        )
                    else:
                        peer_params = runtime.peer_params
                        peer_params["_ep_prepared_y"] = peer_hidden
                        peer_params["_ep_preselected"] = (
                            peer_selected,
                            peer_weights,
                        )
                        peer_output = peer.forward(
                            peer_hidden.view(x.shape),
                            peer_params,
                            out_dtype = None,
                        )
                with _bsm_region(peer_return_region):
                    runtime.peer_return[:rows].copy_(
                        peer_output.view(rows, self.hidden_size)
                    )
                    if runtime.cpu_bounce:
                        runtime.host_return[:rows].copy_(
                            runtime.peer_return[:rows],
                            non_blocking = True,
                        )
                runtime.peer_done.record(runtime.peer_stream)

        with _bsm_region(owner_compute_region):
            if rows <= TEMP_ROWS_GRAPH // self.num_experts_per_tok:
                if self.num_local_experts:
                    local_output = self._forward_ep_grouped_experts(
                        y,
                        selected_experts,
                        routing_weights,
                        x.shape,
                        routing_first = 0,
                        routing_last = self.ep_split_expert,
                    )
                else:
                    local_output = torch.zeros_like(x, dtype = torch.float)
                self._forward_ep_owner_shared(x, local_output, params, rows)
            else:
                saved_local_only = params.get("_ep_island_local_only", _EP_PARAM_MISSING)
                saved_prepared = params.get("_ep_prepared_y", _EP_PARAM_MISSING)
                saved_preselected = params.get("_ep_preselected", _EP_PARAM_MISSING)
                params["_ep_island_local_only"] = True
                params["_ep_prepared_y"] = y
                params["_ep_preselected"] = (selected_experts, routing_weights)
                try:
                    local_output = self.forward(x, params, out_dtype = None)
                finally:
                    for key, previous in (
                        ("_ep_island_local_only", saved_local_only),
                        ("_ep_prepared_y", saved_prepared),
                        ("_ep_preselected", saved_preselected),
                    ):
                        if previous is _EP_PARAM_MISSING:
                            params.pop(key, None)
                        else:
                            params[key] = previous

        with _bsm_region(owner_collect_region):
            for runtime in runtimes:
                owner_stream.wait_event(runtime.peer_done)
                runtime.owner_return[:rows].copy_(
                    runtime.host_return[:rows]
                    if runtime.cpu_bounce else runtime.peer_return[:rows],
                    non_blocking = True,
                )
                local_output.view(rows, self.hidden_size).add_(
                    runtime.owner_return[:rows]
                )
        if out_dtype is not None:
            local_output = local_output.to(out_dtype)
        if _ep_prof:
            _ep_now = time.perf_counter()
            bsm_phase_record_wall(
                "ep_group_host_total",
                runtimes[0].owner_device,
                _ep_total_t0,
                _ep_now,
            )
        return local_output


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        prepared_y = params.get("_ep_prepared_y")
        preselected = params.get("_ep_preselected")
        if prepared_y is not None:
            y = prepared_y
        elif self.alt_residual_channel:
            y = params["residual"].view(-1, self.hidden_size)
        else:
            y = x.view(-1, self.hidden_size)
        bsz = y.shape[0]
        bc_sh_exp = False
        _prof = bsm_phase_enabled()
        _t0 = time.perf_counter() if _prof else 0.0

        # Routing
        if _prof: _t_route0 = time.perf_counter()
        if preselected is not None:
            selected_experts, routing_weights = preselected
            route_bsz1_locally = False
            route_locally = False
        else:
            if self.router_pre_norm:
                z = self.router_pre_norm.forward(y, params, out_dtype = torch.half)
            else:
                z = y

            force_bcast_routing = os.environ.get("EXL_BSM_FORCE_BCAST_ROUTING") == "1"
            has_full_expert_range = self.routing_first == 0 and self.routing_last == self.num_experts
            # Channel-split MoE gives every rank the full expert range. Keep upstream-style single-rank
            # routing+broadcast there; independently recomputing routing on every rank can drift enough to flip
            # low-margin greedy tokens. Expert-split ranks may still route locally for bsz=1.
            route_bsz1_locally = bsz == 1 and not force_bcast_routing and not has_full_expert_range
            route_locally = self.routing_gate is not None and (
                self.routing_device is None or self.device == self.routing_device or route_bsz1_locally
            )
            if route_locally:
                with _bsm_region("tb_moe_route"), _bsm_region("moe.route"):
                    selected_experts, routing_weights = self.routing_fn(bsz, self.routing_cfg, z, params)
            else:
                selected_experts, routing_weights = self._routing_receive_buffers(bsz)
        if _prof: bsm_phase_record_wall("route", self.device, _t_route0, time.perf_counter())

        # Extra norm (Gemma4)
        if self.routed_pre_norm and prepared_y is None:
            y = self.routed_pre_norm.forward(y, params, out_dtype = torch.half)

        # Broadcast routing indices and weights
        if _prof: _t_bcast0 = time.perf_counter()
        if (
            preselected is None
            and self.ep_peer is None
            and not getattr(self, "ep_peers", [])
            and self.routing_device is not None
            and not (self.routing_gate is not None and route_bsz1_locally)
        ):
            packed_broadcast = (
                packed_routing_broadcast_enabled()
                and self.router_type in ("std", "dots")
                and not params.get("activate_all_experts")
                and bsz <= self.routing_cfg.selected_experts_small.shape[0]
            )
            if packed_broadcast:
                params["backend"].broadcast(
                    self.routing_cfg.routing_broadcast_small,
                    src_device = self.routing_device,
                )
            else:
                params["backend"].broadcast(selected_experts, src_device = self.routing_device)
                params["backend"].broadcast(routing_weights, src_device = self.routing_device)
        if _prof:
            if self.routing_gate is not None:
                bsm_phase_record_expert_hits(-1, selected_experts, 0, self.num_experts)
            bsm_phase_record_expert_hits(self.device, selected_experts, self.routing_first or 0, self.routing_last or self.num_experts)
        if _prof: bsm_phase_record_wall("bcast", self.device, _t_bcast0, time.perf_counter())

        if glm_moe_profile_enabled() and self.routing_gate is not None and \
                (self.routing_first is None or self.routing_first == 0) and \
                (self.routing_last is None or
                 self.routing_last == self.num_experts or
                 self.ep_peer is not None or
                 getattr(self, "ep_peers", [])) and \
                not params.get("_ep_island_local_only"):
            glm_moe_profile_record(self, selected_experts, routing_weights, bsz)

        use_ep_island = self._should_use_ep_island(bsz, params)
        if use_ep_island:
            result = self._forward_ep_island(
                x,
                y,
                selected_experts,
                routing_weights,
                params,
                out_dtype,
            )
            if _prof:
                bsm_phase_record_wall("total", self.device, _t0, time.perf_counter())
            return result

        # Empty slice
        if self.intermediate_size == 0 or self.num_local_experts == 0:
            final_hidden_states = torch.zeros_like(x, dtype = torch.float)

        # Torch/C++/fused path
        elif (
            bsz >= self.f_threshold or not self.is_quantized or
            self.config.infer_params.no_reconstruct or
            not (self.support_quant_paths or (bsz == 1 and self.bc is not None))
        ):
            final_hidden_states = torch.zeros_like(y, dtype = torch.float)

            # if self.routing_device is None or self.num_local_experts == self.num_experts:
            #     expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes = self.num_local_experts)
            # else:
            #     selected_experts -= self.routing_first
            #     invalid = (selected_experts < 0) | (selected_experts >= self.num_local_experts)
            #     shifted = torch.where(invalid, torch.zeros_like(selected_experts), selected_experts + 1)
            #     expert_mask = F.one_hot(shifted, num_classes = self.num_local_experts + 1)[..., 1:]

            # --- expert forward region start ---
            _bsm_re_experts = _bsm_region_start("tb_moe_experts")
            if self.num_local_experts is None or self.num_local_experts > 0:

                num_ex = self.num_local_experts or self.num_experts

                num_tokens, top_k = selected_experts.shape
                E = self.num_local_experts

                # Flatten assignments
                flat_expert_global = selected_experts.reshape(-1)               # [num_tokens * top_k]
                flat_weight = routing_weights.reshape(-1)                       # [num_tokens * top_k]

                # Token indices corresponding to each flattened assignment
                flat_token = buffered_interleaved_arange(num_tokens, top_k, device = y.device)

                if self.routing_device is None or self.num_local_experts == self.num_experts:
                    flat_expert_local = flat_expert_global
                else:
                    flat_expert_local = flat_expert_global - self.routing_first
                    valid = (flat_expert_local >= 0) & (flat_expert_local < E)
                    flat_expert_local = torch.where(valid, flat_expert_local, torch.full_like(flat_expert_local, E))

                # Group once by local expert id (including sentinel for expert-P mode)
                order = flat_expert_local.argsort()
                token_sorted = flat_token[order]
                weight_sorted = flat_weight[order]

                # Count how many assignments per expert. Use a fixed-size
                # scatter_add_ instead of torch.bincount: bincount on a CUDA
                # tensor reads input.max() (a D2H sync) to size its output,
                # which breaks CUDA graph capture. scatter_add_ into a fixed
                # E+1 output is a pure GPU op (capture-safe) and the last slot
                # holds the sentinel count, matching the kernel's expectation.
                expert_count = torch.zeros(E + 1, dtype = torch.int64, device = flat_expert_local.device)
                expert_count.scatter_add_(
                    0, flat_expert_local,
                    torch.ones_like(flat_expert_local),
                )

                # Fused C++ kernel path. Two modes selected by tile_overflow:
                #
                #  * Eager (tile_overflow=0): the kernel skips experts with more
                #    than TEMP_ROWS_FUSED tokens; the eager Python BC/DQ loop
                #    below handles overflow with large-M-tuned GEMMs. This is the
                #    fast prefill path (BC/DQ hgemm beats the fused trellis GEMM
                #    at M=800-2000).
                #
                #  * Capture (tile_overflow=1): the kernel tiles over ALL experts
                #    in-kernel (handles arbitrary per-expert counts in one launch,
                #    no host readback). The Python overflow loop is skipped, so
                #    the path has ZERO host syncs (.tolist / Python loop) and is
                #    CUDA-graph-capturable. Used automatically when a graph is
                #    being captured (F7_graph / F7_moe_kernel unblock).
                if self.fused_mode_buffers is not None and self.activation_fn_idx >= 0:
                    _capturing = torch.cuda.is_current_stream_capturing()
                    multi_gate = self.multi_gate if self.gated else self.multi_up
                    with _bsm_region("moe.expert_fused_batch"):
                        ext.exl3_moe(
                            y,
                            final_hidden_states,
                            expert_count,
                            token_sorted,
                            weight_sorted,
                            self.fused_mode_buffers.temp_state_g,
                            self.fused_mode_buffers.temp_state_u,
                            self.fused_mode_buffers.temp_intermediate_g,
                            self.fused_mode_buffers.temp_intermediate_u,
                            self.activation_fn_idx,
                            multi_gate.K,
                            self.multi_up.K,
                            self.multi_down.K,
                            multi_gate.ptrs_trellis,
                            multi_gate.ptrs_suh,
                            multi_gate.ptrs_svh,
                            self.multi_up.ptrs_trellis,
                            self.multi_up.ptrs_suh,
                            self.multi_up.ptrs_svh,
                            self.multi_down.ptrs_trellis,
                            self.multi_down.ptrs_suh,
                            self.multi_down.ptrs_svh,
                            multi_gate.mcg,
                            multi_gate.mul1,
                            self.multi_up.mcg,
                            self.multi_up.mul1,
                            self.multi_down.mcg,
                            self.multi_down.mul1,
                            self.act_limit,
                            1 if _capturing else 0,
                        )

                    # In capture mode the fused kernel handled all experts; skip
                    # the capture-hostile Python overflow loop entirely. The
                    # shared reshape + region_end below (after the loop) still
                    # runs, which is correct.
                    if _capturing:
                        _skip_eager_overflow = True
                    else:
                        min_rows = TEMP_ROWS_FUSED
                        _skip_eager_overflow = False
                else:
                    min_rows = 0
                    _skip_eager_overflow = False

                if not _skip_eager_overflow:
                    # Non-capture path: need expert_count on the host to drive the
                    # Python per-expert loop (either the eager overflow handling
                    # for the fused path, or the full dispatch when fused is off).
                    expert_count_list = expert_count.tolist()

                    out_state = None
                    interm = None
                    interm_a = None
                    max_count = 0
                    start = 0

                    for expert_idx in range(num_ex):
                        count = expert_count_list[expert_idx]
                        end = start + count
                        if count <= min_rows:
                            start = end
                            continue

                        top_x = token_sorted[start:end]
                        w = weight_sorted[start:end].unsqueeze(1)

                        current_state = y.index_select(0, top_x)

                        if self.bc is not None and self.support_quant_paths:
                            # Graph path
                            if count <= TEMP_ROWS_GRAPH:
                                self.bc.run_single_expert(current_state, expert_idx)
                                current_state = self.experts_cfg.out_d2[:count]

                            # DQ path
                            else:
                                if count > max_count:
                                    out_state = torch.empty((count, self.hidden_size), dtype = torch.float, device = self.device)
                                    interm = torch.empty((count * 2, self.intermediate_size_padded), dtype = self.interm_dtype, device = self.device)
                                    interm_a = interm[:count] if self.interm_dtype == torch.half else \
                                        torch.empty_like(interm[:count], dtype = torch.half)
                                    out_state_ = out_state
                                    interm_ = interm
                                    interm_a_ = interm_a
                                    max_count = count
                                elif count == max_count:
                                    out_state_ = out_state
                                    interm_ = interm
                                    interm_a_ = interm_a
                                else:
                                    out_state_ = out_state[:count]
                                    interm_ = interm[:count * 2]
                                    interm_a_ = interm_a[:count]

                                yh = torch.empty((count * 2, self.hidden_size), dtype = torch.half, device = self.device)
                                self.bc.run_single_expert_dq(current_state, expert_idx, yh, interm_, interm_a_, out_state)
                                current_state = out_state_
                        else:

                            # Torch path
                            def mlp(exp_i, xc):
                                with _bsm_region("moe.expert_gate_up"):
                                    u = self.ups[exp_i].forward(xc, params)
                                    if self.gated:
                                        g = self.gates[exp_i].forward(xc, params)
                                if self.gated:
                                    with _bsm_region("moe.act"):
                                        a = u if self.interm_dtype == torch.half else torch.empty_like(u, dtype = torch.half)
                                        self.activation_fn_call(g, u, a, self.act_limit)
                                else:
                                    a = self.gateless_act(u)
                                    if a.dtype != torch.half:
                                        a = a.half()
                                with _bsm_region("moe.expert_down"):
                                    return self.downs[exp_i].forward(a, params)

                            current_state = mlp(expert_idx, current_state)

                        with _bsm_region("moe.combine"):
                            current_state.mul_(w)
                            final_hidden_states.index_add_(0, top_x, current_state)
                        start = end

            final_hidden_states = final_hidden_states.reshape(x.shape)
            _bsm_region_end("tb_moe_experts", _bsm_re_experts)

        # Fused path, few tokens
        elif bsz > 1:

            final_hidden_states = torch.empty_like(y, dtype = torch.float)

            cfg = self.experts_cfg
            top_k = selected_experts.shape[1]
            num_slots = bsz * top_k

            mine, maxe = self.routing_first, self.routing_last
            if mine is None or maxe - mine == self.num_experts:
                mine, maxe = -1, -1

            use_grouped = (
                (self.ep_expert_bank or self._use_mtp_verify_moe_batch())
                and self._use_gemv_bsz1()
                and self._use_mtp_verify_moe_batch_capture()
                and hasattr(ext, "exl3_gemv_mgemm_gr_grouped")
                and num_slots <= cfg.out_d2.shape[0]
                and num_slots * 2 <= cfg.interm_gu.shape[0]
                and num_slots <= cfg.interm_a2.shape[0]
                and num_slots <= cfg.yh2.shape[0]
            )

            if use_grouped:
                y_group = y.unsqueeze(1)
                sel_group = selected_experts.contiguous()
                rw_group = routing_weights.contiguous()

                yh = cfg.yh2[:num_slots].view(num_slots, 1, self.hidden_size)
                interm_g = cfg.interm_gu[:num_slots].view(num_slots, 1, self.intermediate_size_padded)
                interm_u = cfg.interm_gu[num_slots:num_slots * 2].view(num_slots, 1, self.intermediate_size_padded)
                interm_a = cfg.interm_a2[:num_slots].view(num_slots, 1, self.intermediate_size_padded)
                out_d = cfg.out_d2[:num_slots].view(num_slots, 1, self.hidden_size)

                # Gate
                if self.gated:
                    self._run_expert_mgemm_grouped(
                        y_group,
                        self.multi_gate.ptrs_trellis,
                        interm_g,
                        self.multi_gate.ptrs_suh,
                        yh,
                        self.multi_gate.ptrs_svh,
                        sel_group,
                        None,
                        self.multi_gate.K,
                        self.multi_gate.mcg,
                        self.multi_gate.mul1,
                        mine,
                        maxe,
                        True,
                        top_k,
                    )

                # Up
                self._run_expert_mgemm_grouped(
                    y_group,
                    self.multi_up.ptrs_trellis,
                    interm_u,
                    self.multi_up.ptrs_suh,
                    yh,
                    self.multi_up.ptrs_svh,
                    sel_group,
                    None,
                    self.multi_up.K,
                    self.multi_up.mcg,
                    self.multi_up.mul1,
                    mine,
                    maxe,
                    True,
                    top_k,
                )

                # Activation
                act_g = interm_g if self.gated else interm_u
                self.activation_fn_call(act_g, interm_u, interm_a, self.act_limit)

                # Down
                self._run_expert_mgemm_grouped(
                    interm_a,
                    self.multi_down.ptrs_trellis,
                    out_d,
                    self.multi_down.ptrs_suh,
                    interm_a,
                    self.multi_down.ptrs_svh,
                    sel_group,
                    rw_group,
                    self.multi_down.K,
                    self.multi_down.mcg,
                    self.multi_down.mul1,
                    mine,
                    maxe,
                    False,
                    top_k,
                )

                final_hidden_states.copy_(out_d[0:num_slots:top_k, 0, :])

            else:
                y = y.unsqueeze(1).unsqueeze(1)
                selected_experts = selected_experts.unsqueeze(1)
                routing_weights = routing_weights.unsqueeze(1)

                for i in range(bsz):

                    # Gate
                    if self.gated:
                        self._run_expert_mgemm_bsz1(
                            y[i],
                            self.multi_gate.ptrs_trellis,
                            cfg.interm_g,
                            self.multi_gate.ptrs_suh,
                            cfg.yh,
                            self.multi_gate.ptrs_svh,
                            selected_experts[i],
                            None,
                            self.multi_gate.K,
                            self.multi_gate.mcg,
                            self.multi_gate.mul1,
                            mine,
                            maxe,
                        )

                    # Up
                    self._run_expert_mgemm_bsz1(
                        y[i],
                        self.multi_up.ptrs_trellis,
                        cfg.interm_u,
                        self.multi_up.ptrs_suh,
                        cfg.yh,
                        self.multi_up.ptrs_svh,
                        selected_experts[i],
                        None,
                        self.multi_up.K,
                        self.multi_up.mcg,
                        self.multi_up.mul1,
                        mine,
                        maxe,
                    )

                    # Activation
                    act_g = cfg.interm_g if self.gated else cfg.interm_u
                    self.activation_fn_call(act_g, cfg.interm_u, cfg.interm_a, self.act_limit)

                    # Down
                    self._run_expert_mgemm_bsz1(
                        cfg.interm_a,
                        self.multi_down.ptrs_trellis,
                        cfg.out_d,
                        self.multi_down.ptrs_suh,
                        cfg.interm_a,
                        self.multi_down.ptrs_svh,
                        selected_experts[i],
                        routing_weights[i],
                        self.multi_down.K,
                        self.multi_down.mcg,
                        self.multi_down.mul1,
                        mine,
                        maxe,
                    )

                    t = cfg.out_d[0]
                    final_hidden_states[i:i+1] = t

            final_hidden_states = final_hidden_states.view(x.shape)

        # Bsz 1
        elif self.bc is not None and os.environ.get("EXL_BSM_DISABLE_BC") != "1":
            if _prof:
                _g_s = torch.cuda.Event(enable_timing = True); _g_e = torch.cuda.Event(enable_timing = True)
                _g_s.record()
            _bsm_re_experts = _bsm_region_start("tb_moe_experts")
            with _bsm_region("moe.expert_fused_bsz1"):
                if torch.cuda.is_current_stream_capturing() and hasattr(self.bc, "run_bsz1_capture"):
                    self.bc.run_bsz1_capture(y, selected_experts, routing_weights)
                else:
                    self.bc.run_bsz1(y, selected_experts, routing_weights)
            _bsm_region_end("tb_moe_experts", _bsm_re_experts)
            if _prof:
                _g_e.record()
                bsm_phase_record_event("gemm", self.device, _g_s, _g_e)
            with _bsm_region("moe.combine"):
                if self.experts_cfg.out_trim is not None:
                    final_hidden_states = self.experts_cfg.out_trim.view(x.shape)
                else:
                    final_hidden_states = self.experts_cfg.out_d[:1, ...].view(x.shape)
            bc_sh_exp = self.bc_sh_exp

        else:
            if _prof:
                _g_s = torch.cuda.Event(enable_timing = True); _g_e = torch.cuda.Event(enable_timing = True)
                _g_s.record()
            _bsm_re_experts = _bsm_region_start("tb_moe_experts")
            y = y.unsqueeze(0)
            cfg = self.experts_cfg

            # Gate + up
            with _bsm_region("moe.expert_gate_up"):
                if self.gated:
                    self._run_expert_mgemm_bsz1(
                        y,
                        self.multi_gate.ptrs_trellis,
                        cfg.interm_g,
                        self.multi_gate.ptrs_suh,
                        cfg.yh,
                        self.multi_gate.ptrs_svh,
                        selected_experts,
                        None,
                        self.multi_gate.K,
                        self.multi_gate.mcg,
                        self.multi_gate.mul1,
                        cfg.min_expert,
                        cfg.max_expert,
                    )

                self._run_expert_mgemm_bsz1(
                    y,
                    self.multi_up.ptrs_trellis,
                    cfg.interm_u,
                    self.multi_up.ptrs_suh,
                    cfg.yh,
                    self.multi_up.ptrs_svh,
                    selected_experts,
                    None,
                    self.multi_up.K,
                    self.multi_up.mcg,
                    self.multi_up.mul1,
                    cfg.min_expert,
                    cfg.max_expert,
                )

            # Activation
            with _bsm_region("moe.act"):
                act_g = cfg.interm_g if self.gated else cfg.interm_u
                self.activation_fn_call(act_g, cfg.interm_u, cfg.interm_a, self.act_limit)

            # Down
            with _bsm_region("moe.expert_down"):
                self._run_expert_mgemm_bsz1(
                    cfg.interm_a,
                    self.multi_down.ptrs_trellis,
                    cfg.out_d,
                    self.multi_down.ptrs_suh,
                    # Legacy unbiased/aligned path uses the activation buffer
                    # in place; biased/padded GPT-OSS never reaches this raw
                    # quantized fallback.
                    cfg.interm_a,
                    self.multi_down.ptrs_svh,
                    selected_experts,
                    routing_weights,
                    self.multi_down.K,
                    self.multi_down.mcg,
                    self.multi_down.mul1,
                    cfg.min_expert,
                    cfg.max_expert,
                )

            _bsm_region_end("tb_moe_experts", _bsm_re_experts)
            with _bsm_region("moe.combine"):
                if cfg.out_trim is not None:
                    final_hidden_states = cfg.out_trim.view(x.shape)
                else:
                    final_hidden_states = cfg.out_d[:1, ...].view(x.shape)
            if _prof:
                _g_e.record()
                bsm_phase_record_event("gemm", self.device, _g_s, _g_e)

        # The post norms are nonlinear, so under TP their inputs must be complete sums, not
        # per-rank partials: reduce the routed and shared contributions separately before the
        # norms (Gemma4 MoE), after which every rank holds identical complete tensors and the
        # final reduction is skipped
        pre_norm_reduce = self.tp_reduce and (
            self.routed_post_norm is not None or
            (self.shared_experts is not None and self.shared_experts_post_norm is not None and not bc_sh_exp)
        )
        if pre_norm_reduce:
            params["backend"].all_reduce(
                final_hidden_states,
                self.intermediate_size > 0 and self.num_local_experts > 0
            )

        # Extra norm (Gemma4)
        if self.routed_post_norm:
            final_hidden_states = self.routed_post_norm.forward(final_hidden_states, params)

        # Shared experts
        if _prof: _t_shared0 = time.perf_counter()
        _bsm_re_shared = _bsm_region_start("tb_moe_shared")
        _bsm_re_shared_alias = _bsm_region_start("moe.shared")
        if self.shared_experts and not bc_sh_exp:
            y = self.shared_experts.forward(x, params)
            if pre_norm_reduce:
                params["backend"].all_reduce(y, True)
            if self.shared_experts_post_norm:
                y = self.shared_experts_post_norm.forward(y, params)
            if self.shared_gate:
                if bsz > 32:
                    z = self.shared_gate.forward(x, params)
                    ext.add_sigmoid_gate(y, z, final_hidden_states)
                else:
                    ext.add_sigmoid_gate_proj(y, x, final_hidden_states, self.shared_gate.inner.weight)
            else:
                final_hidden_states += y
        _bsm_region_end("moe.shared", _bsm_re_shared_alias)
        _bsm_region_end("tb_moe_shared", _bsm_re_shared)
        if _prof: bsm_phase_record_wall("shared", self.device, _t_shared0, time.perf_counter())

        # Output reduction
        if self.tp_reduce and not pre_norm_reduce:
            if _prof:
                _ar_s = torch.cuda.Event(enable_timing = True); _ar_e = torch.cuda.Event(enable_timing = True)
                _ar_s.record()
            params["backend"].all_reduce(
                final_hidden_states,
                (self.intermediate_size > 0 and self.num_local_experts > 0) or bool(self.shared_experts),
                tag = "moe",
                group = self.moe_pair_group,
            )
            if _prof:
                _ar_e.record()
                bsm_phase_record_event("allreduce", self.device, _ar_s, _ar_e)

        if _prof:
            bsm_phase_record_wall("total", self.device, _t0, time.perf_counter())

        if out_dtype is not None:
            final_hidden_states = final_hidden_states.to(out_dtype)
        return final_hidden_states


    def swigluoai_mul(self, gate: torch.Tensor, up: torch.Tensor, out: torch.Tensor, act_limit: float):
        gate_f = gate.float()
        up_f = up.float()
        if act_limit:
            gate_f = torch.clamp(gate_f, max = act_limit)
            up_f = torch.clamp(up_f, min = -act_limit, max = act_limit)
        out.copy_((gate_f * torch.sigmoid(self.swiglu_alpha * gate_f) * (up_f + self.swiglu_beta)).to(out.dtype))


    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.e_score_correction_bias is not None:
            t[f"{self.key}.{self.e_score_correction_bias_key}"] = self.e_score_correction_bias.contiguous()
        if self.per_expert_scale is not None:
            t[f"{self.key}.{self.per_expert_scale_key}"] = self.per_expert_scale.contiguous()
        return t


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage = 0
        storage += self.routing_gate.storage_size()
        if self.shared_gate:
            storage += self.shared_gate.storage_size()
        for g in self.gates: storage += g.storage_size()
        for u in self.ups: storage += u.storage_size()
        for d in self.downs: storage += d.storage_size()
        # TODO: More precise overhead estimate accounting for gate etc.
        overhead_d = self.hidden_size * torch.float.itemsize
        overhead_s = 4 * self.intermediate_size * (self.interm_dtype or torch.half).itemsize
        if self.interm_dtype != torch.half:
            overhead_s += self.intermediate_size * torch.half.itemsize
        recons = max(
            self.gates[0].recons_size() if self.gated else 0,
            self.ups[0].recons_size(),
            self.downs[0].recons_size()
        )
        use_tp_split = options.get("moe_tensor_split", False)
        tpa = TPAllocation(
            key = self.key,
            channel_width = 128 if use_tp_split else 1,
            channel_unit = "channels" if use_tp_split else "experts",
            storage_per_device = 0,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = self.ups[0].out_features // 128 if use_tp_split else self.num_experts,
            limit_key = "moe",
            moe_num_experts = self.num_experts,
            moe_intermediate_size = self.intermediate_size,
        )
        tpa_list = [tpa]
        if self.shared_experts:
            tpa_list += self.shared_experts.make_tp_allocation(options)
        return tpa_list


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": BlockSparseMLP,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "activation_fn": self.activation_fn,
                "num_experts": self.num_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "interm_dtype": self.interm_dtype,
                "router_type": self.router_type,
                "routed_scaling_factor": self.routed_scaling_factor,
                "n_group": self.n_group,
                "topk_group": self.topk_group,
                "act_limit": self.act_limit,
                "swiglu_alpha": self.swiglu_alpha,
                "swiglu_beta": self.swiglu_beta,
                "alt_residual_channel": self.alt_residual_channel,
            },
            "routing_gate": _export(self.routing_gate),
            "shared_gate": _export(self.shared_gate),
            "e_score_correction_bias": producer.send(self.e_score_correction_bias),
            "per_expert_scale": producer.send(self.per_expert_scale),
            "gates": [_export(self.gates[i]) for i in range(self.num_experts)] if self.gated else None,
            "ups": [_export(self.ups[i]) for i in range(self.num_experts)],
            "downs": [_export(self.downs[i]) for i in range(self.num_experts)],
            "shared_experts": self.shared_experts.tp_export(plan, producer) \
                if self.shared_experts is not None else None,
            "shared_experts_post_norm": _export(self.shared_experts_post_norm),
            "router_pre_norm": _export(self.router_pre_norm),
            "routed_pre_norm": _export(self.routed_pre_norm),
            "routed_post_norm": _export(self.routed_post_norm),
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        consumer = local_context["consumer"]
        key = exported["kwargs"]["key"]
        device = local_context["device"]
        output_device = local_context["output_device"]
        entry = plan[key]
        if len(entry) >= 5:
            # 2D (experts x channels) MoE placement, e.g. moe_ep_tp. A 6th element, when present, is
            # the per-pair NCCL ranks tuple attached by detect_moe_pairs().
            expert_first, expert_last, channel_first, channel_last, unit = entry[:5]
            pair_ranks = entry[5] if len(entry) >= 6 else None
            first = last = None
        else:
            first, last, unit = entry
            expert_first = expert_last = channel_first = channel_last = None
            pair_ranks = None

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_no_reduce(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan, skip_reduction = True) \
                if exported.get(name) else None

        def _import_i(name, i):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import(local_context, exported[name][i], plan) \
                if exported.get(name) else None

        def _import_i_split(name, i, split):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import_split(local_context, exported[name][i], plan, split) \
                if exported.get(name) else None

        # Gateless experts (NemotronH) export gates as None; the local module gets an empty
        # gates list so the ctor derives gated = False
        gated = exported.get("gates") is not None

        # Tensor parallel
        if unit == "channels":
            num_local_experts = exported["kwargs"]["num_experts"]
            gu_split = (True, first, last)
            d_split = (False, first, last)
            exported["kwargs"]["intermediate_size"] = last - first
            gates = [_import_i_split("gates", i, gu_split) for i in range(num_local_experts)] if gated else []
            ups = [_import_i_split("ups", i, gu_split) for i in range(num_local_experts)]
            downs = [_import_i_split("downs", i, d_split) for i in range(num_local_experts)]
            routing_first = 0
            routing_last = num_local_experts

        # Expert parallel
        elif unit == "experts":
            num_local_experts = last - first
            gates = [_import_i("gates", i) for i in range(first, last)] if gated else []
            ups = [_import_i("ups", i) for i in range(first, last)]
            downs = [_import_i("downs", i) for i in range(first, last)]
            routing_first = first
            routing_last = last

        # Expert x channel 2D parallel (moe_ep_tp): each rank owns an expert subset AND a channel slice
        # inside those experts. Gate/up are split along intermediate output channels, down along
        # intermediate input channels; the existing global all_reduce sums each device's partial
        # down-projection contribution.
        elif unit == "experts_channels":
            num_local_experts = expert_last - expert_first
            gu_split = (True, channel_first, channel_last)
            d_split = (False, channel_first, channel_last)
            exported["kwargs"]["intermediate_size"] = channel_last - channel_first
            gates = [_import_i_split("gates", i, gu_split) for i in range(expert_first, expert_last)]
            ups = [_import_i_split("ups", i, gu_split) for i in range(expert_first, expert_last)]
            downs = [_import_i_split("downs", i, d_split) for i in range(expert_first, expert_last)]
            routing_first = expert_first
            routing_last = expert_last

        else:
            assert False

        module = BlockSparseMLP(
            config = None,
            **exported["kwargs"],
            num_local_experts = num_local_experts,
            gates = gates,
            ups = ups,
            downs = downs,
            shared_experts = _import_no_reduce("shared_experts"),
            shared_gate = _import("shared_gate"),
            routing_gate = _import("routing_gate"),
            routing_first = routing_first,
            routing_last = routing_last,
            routing_device = output_device,
            shared_experts_post_norm = _import("shared_experts_post_norm"),
            router_pre_norm = _import("router_pre_norm"),
            routed_pre_norm = _import("routed_pre_norm"),
            routed_post_norm = _import("routed_post_norm"),
        )

        module.device = device
        module.e_score_correction_bias = consumer.recv(exported["e_score_correction_bias"], cuda = True)
        module.per_expert_scale = consumer.recv(exported["per_expert_scale"], cuda = True)
        if unit == "channels":
            module.load_local()
        elif unit == "experts_channels":
            if num_local_experts > 0 and channel_last > channel_first:
                module.load_local()
        elif num_local_experts > 0:
            module.load_local()
        if module.routing_gate is not None:
            module.load_routing()
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            if pair_ranks is not None:
                module.moe_pair_group = local_context.get("moe_pair_groups", {}).get(pair_ranks)
        return module
