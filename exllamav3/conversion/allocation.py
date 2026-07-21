from __future__ import annotations
import math
import bisect
from dataclasses import dataclass
from typing import TYPE_CHECKING
import re
import os
if TYPE_CHECKING:
    from ..model import Model, Config

@dataclass
class QTarget:
    numel: int
    target_bpw: int
    min_bpw: int
    priority: int

    def total_bits(self):
        return self.numel * self.target_bpw

    def delta_1(self):
        delta = (min(8, self.target_bpw + 1) - self.target_bpw) * self.numel
        return delta

    def increase_1(self):
        self.target_bpw = min(8, self.target_bpw + 1)

    def clamp_min(self):
        self.target_bpw = max(self.target_bpw, self.min_bpw)


def _classify_force_key(key: str, dense_re) -> str | None:
    """Classify a Linear tensor key into attn/shared/dense/moe for group overrides."""
    if ".self_attn." in key and ".indexer." not in key:
        return "attn"
    if ".shared_experts." in key:
        return "shared"
    if ".mlp.experts." in key:
        return "moe"
    if dense_re.search(key) and ".shared_experts." not in key:
        return "dense"
    return None


def _parse_force_bpw_groups(value: str) -> list[tuple[int, set[str]]]:
    """Parse fixed-bitrate class overrides from the environment."""
    allowed_classes = {"attn", "shared", "dense", "moe"}
    overrides = []
    assigned_classes = set()
    for clause in value.split(";"):
        clause = clause.strip()
        if not clause:
            continue
        try:
            bpw_str, classes_str = clause.split(":", 1)
            bpw = int(bpw_str)
            classes = {c.strip() for c in classes_str.split(",") if c.strip()}
        except Exception as exc:
            raise ValueError(
                "GLM_FORCE_BPW_GROUPS must contain '<bpw>:<classes>' clauses, "
                "e.g. '6:attn,shared;8:dense'"
            ) from exc
        if not 1 <= bpw <= 8:
            raise ValueError("GLM_FORCE_BPW_GROUPS bpw must be between 1 and 8")
        unknown_classes = classes - allowed_classes
        if not classes or unknown_classes:
            raise ValueError(
                "GLM_FORCE_BPW_GROUPS classes must be selected from "
                "attn,shared,dense,moe"
            )
        duplicate_classes = classes & assigned_classes
        if duplicate_classes:
            duplicates = ",".join(sorted(duplicate_classes))
            raise ValueError(
                "GLM_FORCE_BPW_GROUPS assigns classes more than once: "
                f"{duplicates}"
            )
        assigned_classes.update(classes)
        overrides.append((bpw, classes))
    if not overrides:
        raise ValueError(
            "GLM_FORCE_BPW_GROUPS must contain at least one bitrate override"
        )
    return overrides


def create_q_strategy(
    model: Model,
    mtp_model: Model,
    config: Config,
    bpw: float,
    head_bpw: int,
    mtp_bpw: int,
    indexer_bpw: int,
    hq: bool,
) -> (dict, float):
    """
    Build the per-module quantization bitrate strategy for a converted model.

    Quantizable modules declare their quantization role in the model architecture, primarily through their qmap,
    qbits_key, qgroup, q_priority and select_hq_bits attributes. This function walks the module tree, aggregates
    all eligible Linear layers into qgroups, assigns an initial integer bitrate from the requested average bpw and
    then spends the remaining bit budget one bit at a time according to group priority. Auxiliary targets, such as
    output heads using head_bits, are collected alongside the main budgeted weights and merged into the returned
    strategy.
    """
    from ..modules.module import Module
    from ..modules.linear import Linear

    base_bpw = int(math.floor(bpw))
    sum_numel = 0
    sum_bits = 0
    targets = {}
    aux_targets = {}
    target_groups = {}

    # Collect and initialize targets
    def _add(module: Module, priority: int):
        priority = max(priority, module.q_priority)
        nonlocal sum_numel, sum_bits, targets, aux_targets
        if isinstance(module, Linear) and module.qmap is not None:
            if module.qbits_key == "bits":
                numel = module.weights_numel()
                sum_numel += numel
                sum_bits += numel * base_bpw
                qt = QTarget(
                    numel = numel,
                    target_bpw = base_bpw,
                    min_bpw = min(base_bpw + module.select_hq_bits, 8),
                    priority = priority
                )
                targets[module.key] = qt
                if module.qgroup not in target_groups:
                    target_groups[module.qgroup] = []
                target_groups[module.qgroup].append(qt)

            elif module.qbits_key == "head_bits":
                numel = module.weights_numel()
                aux_targets[module.key] = QTarget(
                    numel = numel,
                    target_bpw = head_bpw,
                    min_bpw = head_bpw,
                    priority = priority
                )

            elif module.qbits_key == "mtp_bits":
                numel = module.weights_numel()
                aux_targets[module.key] = QTarget(
                    numel = numel,
                    target_bpw = mtp_bpw,
                    min_bpw = mtp_bpw,
                    priority = priority
                )

            elif module.qbits_key == "indexer_bits":
                numel = module.weights_numel()
                aux_targets[module.key] = QTarget(
                    numel = numel,
                    target_bpw = indexer_bpw,
                    min_bpw = indexer_bpw,
                    priority = priority
                )

            else:
                raise ValueError("Logic error in create_q_strategy")
        for sm in module.modules:
            _add(sm, priority)

    modules = model.modules
    if mtp_model:
        modules = modules + mtp_model.modules
    for m in modules:
        _add(m, 0)

    # Target
    max_bits = int(bpw * float(sum_numel))
    order = sorted(target_groups.values(), key = lambda x: max(y.priority for y in x), reverse = True)

    # Bump with priorities target met
    while sum_bits < max_bits:
        updates = False
        for target_list in order:
            cost = sum(t.delta_1() for t in target_list)
            if cost > 0 and sum_bits + cost <= max_bits:
                for t in target_list:
                    t.increase_1()
                updates = True
                sum_bits += cost
        if not updates:
            break

    # Apply constraint from --hq:
    final_bits = 0
    for t in targets.values():
        if hq:
            t.clamp_min()
        final_bits += t.total_bits()
    # ---- Optional per-class bitrate override (near-lossless source quants) ----
    # Env GLM_FORCE_BPW_GROUPS="<bpw>:<classes>[;<bpw>:<classes>]",
    # classes in {attn,shared,dense,moe}.
    # Off by default -> identical behavior. Pushes the named small sensitive
    # groups to a fixed high bpw (e.g. 8) while the MoE mass stays at the base
    # rate, to build high-precision *source* models for measure/optimize mixing.
    _ov_env = os.environ.get("GLM_FORCE_BPW_GROUPS", "")
    _bits_keys = set(targets.keys())  # bits-bucket only (aux merged below)
    if _ov_env:
        _overrides = _parse_force_bpw_groups(_ov_env)
        _dense_re = re.compile(r"\.mlp\.(gate_proj|up_proj|down_proj)(\.|$)")
        _forced = []
        for _ov_bpw, _ov_cls in _overrides:
            _forced_count = 0
            for _k, _t in targets.items():
                if _classify_force_key(_k, _dense_re) in _ov_cls:
                    _t.target_bpw = _ov_bpw
                    _forced_count += 1
            _forced.append((_ov_bpw, _ov_cls, _forced_count))
        final_bits = sum(t.total_bits() for k, t in targets.items() if k in _bits_keys)
        _all_bits = sum(t.total_bits() for t in targets.values())
        _all_numel = sum(t.numel for t in targets.values())
        _forced_summary = "; ".join(
            f"{count} tensors to {bpw} bpw (classes={sorted(classes)})"
            for bpw, classes, count in _forced
        )
        print(
            f" -- GLM_FORCE_BPW_GROUPS: forced {_forced_summary}; "
            f"est {_all_bits / _all_numel:.3f} avg bpw, "
            f"{_all_bits / 8e9:.1f} GB quantized",
            flush=True,
        )
    # ---- end override ----

    # Combined with head layer
    targets.update(aux_targets)

    # Keep only bitrate
    f_targets = {k: v.target_bpw for k, v in targets.items()}

    return f_targets, float(final_bits) / sum_numel if sum_numel else 0


def print_strategy(
    strategy: dict
) -> str:
    pattern = re.compile(r'(?<=\.)\d+(?=\.)')
    output = {}
    max_length = 0
    for target_key, target_bpw in strategy.items():
        if target_bpw not in output:
            output[target_bpw] = {}
        mkey = pattern.sub("*", target_key)
        max_length = max(len(mkey), max_length)
        if mkey not in output[target_bpw]:
            output[target_bpw][mkey] = 0
        output[target_bpw][mkey] += 1

    r = ""
    for bpw, tensors in sorted(output.items()):
        r += f"     - {bpw} bpw:\n"
        for key, count in sorted(tensors.items()):
            r += f"        {key:{max_length}}   {count:8,} " + ("tensors\n" if count > 1 else "tensor\n")
    return r.rstrip()
