from ..util.misc import ratio_split
import heapq
import os


def top_k_mask_(lst, k):
    assert 0 < k <= len(lst)
    idx_k_largest = [i for i, _ in heapq.nlargest(k, enumerate(lst), key=lambda t: t[1])]
    keep = set(idx_k_largest)
    for i in range(len(lst)):
        if i not in keep:
            lst[i] = 0


class TPAllocation:

    def __init__(
        self,
        key: str,
        channel_width: int = None,
        channel_unit: str = None,
        storage_per_device: int = 0,
        storage_to_split: int = 0,
        overhead_per_device: int = 0,  # per token
        overhead_to_split: int = 0,  # per token
        recons_temp: int = 0,
        channels_to_split: int = 1,
        limit_key: str = None,
        max_devices: int = None,
        moe_num_experts: int = None,
        moe_intermediate_size: int = None,
    ):
        self.key = key
        self.channel_width = channel_width
        self.channel_unit = channel_unit
        self.limit_key = limit_key

        self.storage_per_device = storage_per_device
        self.storage_to_split = storage_to_split
        self.overhead_per_device = overhead_per_device
        self.overhead_to_split = overhead_to_split
        self.recons_temp = recons_temp
        self.channels_to_split = channels_to_split
        self.max_devices = max_devices

        # Routed-MoE metadata used only by the 2D moe_ep_tp placement validator. These describe the
        # full (pre-split) expert count and routed-expert intermediate width so coverage of a 2D
        # (experts x channels) placement can be checked per BlockSparseMLP allocation.
        self.moe_num_experts = moe_num_experts
        self.moe_intermediate_size = moe_intermediate_size

        self.current_split = []


class TPAllocator:

    def __init__(
        self,
        components: list[TPAllocation],
        num_tokens: int,
        output_num_tokens: int,
        dev_limits: dict = None,
    ):
        """
        Estimate and plan a tensor-parallel split across devices with uneven capacity.

        Components describe storage that must be replicated, storage that can be divided by channel, and temporary
        per-token overhead. initial_split() allocates each splittable component by the remaining memory ratios on
        the devices, so larger GPUs or less-loaded GPUs receive more channels while smaller devices can receive
        fewer or zero. The allocator tracks persistent storage as a sum and temporary overhead as a per-device max,
        allowing irregular splits when model shards and runtime buffers do not scale uniformly.
        """
        self.components = components
        self.current_split = None
        self.current_usage = None
        self.num_tokens = num_tokens
        self.output_num_tokens = output_num_tokens
        self.dev_limits = dev_limits or {}
        self.estimate_total = None
        self.estimate_storage = None
        self.estimate_overhead = None
        self.num_devices = None
        self.plan = None


    def initial_split(
        self,
        max_mem: list[int],
    ):
        self.num_devices = len(max_mem)
        active_devices = [i for i in range(self.num_devices) if max_mem[i] > 0]
        storage_sum = [0] * self.num_devices
        overhead_max = [0] * self.num_devices

        for c in self.components:

            # Remaining computed space per device. If space runs out completely, increase maximum by 10%
            while True:
                rem_mem_s = [max(0, mm - ss - om) for mm, ss, om in zip(max_mem, storage_sum, overhead_max)]
                if sum(rem_mem_s) == 0:
                    max_mem = [m * 11 // 10 for m in max_mem]
                else:
                    break

            # Mask out devices to satisy max split per component type
            if c.max_devices is not None or c.limit_key:
                dev_limit = self.dev_limits.get(c.limit_key, c.max_devices)
                if dev_limit is not None:
                    dev_limit = min(dev_limit, len(active_devices))
                if dev_limit is not None:
                    top_k_mask_(rem_mem_s, dev_limit)

            # Active devices on layer
            mask = [m > 0 for m in rem_mem_s]

            # Perform split
            channels = c.channels_to_split
            split = ratio_split(channels, rem_mem_s, chunk_size = 1)
            c.current_split = split

            # Compute storage and overhead given layer and split
            tokens = self.output_num_tokens if c is self.components[-1] else self.num_tokens
            storage = [
                (c.storage_per_device if m else 0)
                + c.storage_to_split * s // channels
                for s, m in zip(split, mask)
            ]
            overhead = [
                (c.overhead_per_device if m else 0)
                + tokens * c.overhead_to_split * s // channels
                + c.recons_temp * s // channels
                for s, m in zip(split, mask)
            ]

            # Compute overall usage
            storage_sum = [ss + s for ss, s in zip(storage_sum, storage)]
            overhead_max = [max(om, o) for om, o in zip(overhead_max, overhead)]

        self.estimate_storage = [ss for ss, om in zip(storage_sum, overhead_max)]
        self.estimate_overhead = [om for ss, om in zip(storage_sum, overhead_max)]
        self.estimate_total = [ss + om for ss, om in zip(storage_sum, overhead_max)]
        return self.estimate_total, self.estimate_storage, self.estimate_overhead


    def print_split(self):
        n_columns = len(self.estimate_total)
        def _divider():
            nonlocal n_columns
            print("    " + "-" * (62 + 10 * n_columns))
        def _columns(t, u, d):
            print(f"    {t:<50}{u:<12}" + "".join([f"{d_:>10}" for d_ in d]))

        print(" -- Model split:")
        _divider()
        _columns("", "Units", [f"CUDA:{i}" for i in range(n_columns)])
        _divider()
        for c in (c for c in self.components if c.channel_unit):
            _columns(c.key, c.channel_unit, [f"{s * c.channel_width}" for s in c.current_split])
        _divider()
        _columns("Storage", "GB", [f"{e / 1024**3:10.2f}" for e in self.estimate_storage])
        _columns("Overhead", "GB", [f"{e / 1024**3:10.2f}" for e in self.estimate_overhead])
        _columns("Total", "GB", [f"{e / 1024**3:10.2f}" for e in self.estimate_total])


    def compile_tp_plan(self):
        """
        Convert per-device channel counts into explicit slice ranges for each allocation key.

        The returned plan is indexed by device and maps each component key to (begin, end, unit), with channel_width
        applied so worker import code can slice tensors in the original channel units.
        """
        plan = []
        for _ in range(self.num_devices):
            plan.append({})
        for c in self.components:
            key = c.key
            idx_end = 0
            cw = c.channel_width or 1
            for dev in range(self.num_devices):
                idx_beg = idx_end
                idx_end += c.current_split[dev]
                plan[dev][key] = (idx_beg * cw, idx_end * cw, c.channel_unit)
        self.plan = plan
        return self.plan


AUTO_PLACEMENT_VALUES = {"auto", "default", "none"}


def load_tp_placement_yaml(path: str) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Tensor-parallel placement YAML requires PyYAML") from exc

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"TP placement YAML must contain a mapping, got {type(data).__name__}")
    return data


def _normalize_placement_entries(
    selector: str,
    raw_entries,
    num_devices: int,
    expected_devices: list[int] | None = None,
) -> list[tuple[int, int, int]] | None:
    if raw_entries is None:
        return None
    if isinstance(raw_entries, str):
        if raw_entries.strip().lower() in AUTO_PLACEMENT_VALUES:
            return None
        raise ValueError(f"TP placement key {selector!r} must be 'auto' or a list of slices")
    if not isinstance(raw_entries, list):
        raise ValueError(f"TP placement key {selector!r} must be a list of slices")

    seen_devices = set()
    entries = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"TP placement key {selector!r} entry {idx} must be a mapping")
        missing = [key for key in ("device", "first", "last") if key not in item]
        if missing:
            raise ValueError(f"TP placement key {selector!r} entry {idx} missing: {', '.join(missing)}")
        device = int(item["device"])
        first = int(item["first"])
        last = int(item["last"])
        if device < 0 or device >= num_devices:
            raise ValueError(f"TP placement key {selector!r} device {device} outside plan range 0..{num_devices - 1}")
        if device in seen_devices:
            raise ValueError(f"TP placement key {selector!r} duplicates device {device}")
        if first < 0 or last < first:
            raise ValueError(f"TP placement key {selector!r} has invalid slice [{first}, {last}) on device {device}")
        seen_devices.add(device)
        entries.append((device, first, last))

    expected = set(expected_devices if expected_devices is not None else range(num_devices))
    if seen_devices != expected:
        missing = sorted(expected - seen_devices)
        extra = sorted(seen_devices - expected)
        details = []
        if missing:
            details.append(f"missing devices {missing}")
        if extra:
            details.append(f"extra devices {extra}")
        raise ValueError(f"TP placement key {selector!r} must specify every active plan device ({'; '.join(details)})")

    return entries


def _validate_placement_entries(selector: str, entries: list[tuple[int, int, int]], total: int):
    non_empty = sorted((first, last, device) for device, first, last in entries if first != last)
    cursor = 0
    for first, last, device in non_empty:
        if last > total:
            raise ValueError(
                f"TP placement key {selector!r} slice [{first}, {last}) on device {device} exceeds total {total}"
            )
        if first != cursor:
            raise ValueError(
                f"TP placement key {selector!r} must cover [0, {total}) contiguously; "
                f"expected next first={cursor}, got [{first}, {last}) on device {device}"
            )
        cursor = last
    if cursor != total:
        raise ValueError(
            f"TP placement key {selector!r} must cover [0, {total}) contiguously; stopped at {cursor}"
        )


# EXL3 routed-expert GEMMs require intermediate-channel splits aligned to this width (each gate/up/down
# Linear shard is sliced in multiples of 128 channels). Used by the moe_ep_tp 2D validator.
MOE_EP_TP_CHANNEL_ALIGN = 128


def _normalize_placement_entries_2d(
    selector: str,
    raw_entries,
    num_devices: int,
    expected_devices: list[int] | None = None,
) -> list[tuple[int, int, int, int, int]] | None:
    """Normalize moe_ep_tp entries into (device, expert_first, expert_last, channel_first, channel_last)."""
    if raw_entries is None:
        return None
    if isinstance(raw_entries, str):
        if raw_entries.strip().lower() in AUTO_PLACEMENT_VALUES:
            return None
        raise ValueError(f"TP placement key {selector!r} must be 'auto' or a list of 2D slices")
    if not isinstance(raw_entries, list):
        raise ValueError(f"TP placement key {selector!r} must be a list of 2D slices")

    required = ("device", "expert_first", "expert_last", "channel_first", "channel_last")
    seen_devices = set()
    entries = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"TP placement key {selector!r} entry {idx} must be a mapping")
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"TP placement key {selector!r} entry {idx} missing: {', '.join(missing)}")
        device = int(item["device"])
        expert_first = int(item["expert_first"])
        expert_last = int(item["expert_last"])
        channel_first = int(item["channel_first"])
        channel_last = int(item["channel_last"])
        if device < 0 or device >= num_devices:
            raise ValueError(f"TP placement key {selector!r} device {device} outside plan range 0..{num_devices - 1}")
        if device in seen_devices:
            raise ValueError(f"TP placement key {selector!r} duplicates device {device}")
        if expert_first < 0 or expert_last < expert_first:
            raise ValueError(
                f"TP placement key {selector!r} has invalid expert range [{expert_first}, {expert_last}) on device {device}"
            )
        if channel_first < 0 or channel_last < channel_first:
            raise ValueError(
                f"TP placement key {selector!r} has invalid channel range [{channel_first}, {channel_last}) on device {device}"
            )
        seen_devices.add(device)
        entries.append((device, expert_first, expert_last, channel_first, channel_last))

    expected = set(expected_devices if expected_devices is not None else range(num_devices))
    if seen_devices != expected:
        missing = sorted(expected - seen_devices)
        extra = sorted(seen_devices - expected)
        details = []
        if missing:
            details.append(f"missing devices {missing}")
        if extra:
            details.append(f"extra devices {extra}")
        raise ValueError(f"TP placement key {selector!r} must specify every active plan device ({'; '.join(details)})")

    return entries


def _validate_placement_entries_2d(
    selector: str,
    entries: list[tuple[int, int, int, int, int]],
    num_experts: int,
    intermediate_size: int,
    channel_align: int = MOE_EP_TP_CHANNEL_ALIGN,
):
    """Validate a 2D (experts x channels) MoE placement for full, non-overlapping coverage."""
    # Per-entry bounds and channel alignment.
    for device, expert_first, expert_last, channel_first, channel_last in entries:
        if not (0 <= expert_first <= expert_last <= num_experts):
            raise ValueError(
                f"TP placement key {selector!r} expert range [{expert_first}, {expert_last}) on device {device} "
                f"outside [0, {num_experts}]"
            )
        if not (0 <= channel_first <= channel_last <= intermediate_size):
            raise ValueError(
                f"TP placement key {selector!r} channel range [{channel_first}, {channel_last}) on device {device} "
                f"outside [0, {intermediate_size}]"
            )
        if channel_align > 1 and (channel_first % channel_align != 0 or channel_last % channel_align != 0):
            raise ValueError(
                f"TP placement key {selector!r} channel range [{channel_first}, {channel_last}) on device {device} "
                f"must be aligned to {channel_align}"
            )

    # An entry is "active" only when both its expert and channel ranges are non-empty; the rest are idle
    # (they will contribute zeros via the forward empty-slice path) and excluded from coverage checks.
    active = [(d, ef, el, cf, cl) for (d, ef, el, cf, cl) in entries if ef < el and cf < cl]

    # Expert coverage: the distinct expert ranges must tile [0, num_experts) with no gaps/overlaps.
    expert_ranges = sorted({(ef, el) for (_d, ef, el, _cf, _cl) in active})
    cursor = 0
    for expert_first, expert_last in expert_ranges:
        if expert_first != cursor:
            raise ValueError(
                f"TP placement key {selector!r} expert ranges must tile [0, {num_experts}); "
                f"expected next first={cursor}, got [{expert_first}, {expert_last})"
            )
        cursor = expert_last
    if cursor != num_experts:
        raise ValueError(
            f"TP placement key {selector!r} expert ranges must tile [0, {num_experts}); stopped at {cursor}"
        )

    # Channel coverage: within each expert-range group, the channel slices must tile [0, intermediate_size).
    by_range: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for (device, ef, el, cf, cl) in active:
        by_range.setdefault((ef, el), []).append((device, cf, cl))
    for (ef, el), slices in by_range.items():
        slices.sort(key=lambda s: s[1])
        cursor = 0
        for (device, cf, cl) in slices:
            if cf != cursor:
                raise ValueError(
                    f"TP placement key {selector!r} expert range [{ef}, {el}) channels must tile "
                    f"[0, {intermediate_size}); expected next first={cursor}, got [{cf}, {cl}) on device {device}"
                )
            cursor = cl
        if cursor != intermediate_size:
            raise ValueError(
                f"TP placement key {selector!r} expert range [{ef}, {el}) channels must tile "
                f"[0, {intermediate_size}); stopped at {cursor}"
            )

def _component_total_units(component: TPAllocation) -> int:
    return component.channels_to_split * (component.channel_width or 1)


def _component_matches_selector(component: TPAllocation, selector: str) -> bool:
    return component.key == selector or component.limit_key == selector


def apply_tp_placement_overrides(
    allocator: TPAllocator,
    plan: list[dict],
    placement: str | dict | None,
    active_devices: list[int] | None = None,
) -> list[dict]:
    if placement is None:
        return plan
    if isinstance(placement, str):
        placement_path = os.path.expanduser(placement)
        placement_data = load_tp_placement_yaml(placement_path)
        placement_label = placement_path
    else:
        placement_data = placement
        placement_label = "<dict>"

    if not placement_data:
        return plan

    num_devices = len(plan)
    overrides = {}
    overrides_2d = {}
    for selector, raw_entries in placement_data.items():
        if selector == "moe_ep_tp":
            entries = _normalize_placement_entries_2d(selector, raw_entries, num_devices, active_devices)
            if entries is not None:
                overrides_2d[selector] = entries
        else:
            entries = _normalize_placement_entries(selector, raw_entries, num_devices, active_devices)
            if entries is not None:
                overrides[selector] = entries

    if not overrides and not overrides_2d:
        return plan

    matched_selectors = set()
    summary = {}
    for component in allocator.components:
        for selector, entries in overrides.items():
            if not _component_matches_selector(component, selector):
                continue
            total = _component_total_units(component)
            _validate_placement_entries(selector, entries, total)
            for device, first, last in entries:
                plan[device][component.key] = (first, last, component.channel_unit)
            matched_selectors.add(selector)
            counts = tuple((device, last - first) for device, first, last in sorted(entries))
            group_key = (selector, component.channel_unit, total, counts)
            row = summary.setdefault(group_key, {"count": 0, "sample_key": component.key})
            row["count"] += 1
            break

    # 2D MoE EP x TP overrides: match routed-MoE allocations (limit_key == "moe") and write 5-tuple plans.
    summary_2d = {}
    for selector, entries in overrides_2d.items():
        matched_any = False
        for component in allocator.components:
            if component.limit_key != "moe":
                continue
            if component.moe_num_experts is None or component.moe_intermediate_size is None:
                continue
            _validate_placement_entries_2d(
                selector, entries, component.moe_num_experts, component.moe_intermediate_size
            )
            for device, expert_first, expert_last, channel_first, channel_last in entries:
                plan[device][component.key] = (expert_first, expert_last, channel_first, channel_last, "experts_channels")
            matched_any = True
            matched_selectors.add(selector)
            counts = tuple(sorted(entries))
            group_key = (selector, component.moe_num_experts, component.moe_intermediate_size, counts)
            row = summary_2d.setdefault(group_key, {"count": 0, "sample_key": component.key})
            row["count"] += 1
        if not matched_any:
            raise ValueError(
                f"TP placement YAML selector {selector!r} did not match any routed MoE allocation"
            )

    unmatched = sorted((set(overrides) | set(overrides_2d)) - matched_selectors)
    if unmatched:
        raise ValueError(f"TP placement YAML selectors did not match any TP allocation: {unmatched}")

    print(f" -- TP placement overrides from {placement_label}:", flush=True)
    for (selector, unit, total, counts), row in sorted(
        summary.items(), key=lambda item: (item[0][0], item[1]["sample_key"])
    ):
        count_text = "".join(f" cuda:{device}={count}" for device, count in counts)
        print(
            f"    {selector}: {row['count']} allocation(s), sample={row['sample_key']}, "
            f"total={total} {unit}{count_text}",
            flush=True,
        )
    for (selector, num_experts, intermediate_size, counts), row in sorted(
        summary_2d.items(), key=lambda item: (item[0][0], item[1]["sample_key"])
    ):
        count_text = "".join(
            f" cuda:{d}:experts={ef}..{el},channels={cf}..{cl}" for (d, ef, el, cf, cl) in counts
        )
        print(
            f"    {selector}: {row['count']} allocation(s), sample={row['sample_key']}, "
            f"experts={num_experts} intermediate={intermediate_size}{count_text}",
            flush=True,
        )

    return plan


def detect_moe_pairs(
    allocator: TPAllocator,
    plan: list[dict],
    active_devices: list[int],
):
    """Detect routed-MoE expert pairs from a moe_ep_tp placement and augment plan entries with pair ranks.

    For each routed-MoE component (limit_key == "moe"), active devices are grouped by their
    (expert_first, expert_last) range. A group of two or more devices sharing one expert range forms a
    pair; the pair key is the sorted tuple of those devices' global NCCL ranks (their indices into
    active_devices). Each affected 5-tuple plan entry is extended to a 6-tuple whose last element is
    this ranks tuple, so BlockSparseMLP.tp_import can look up the NCCL sub-group for its pair.

    Returns {ranks_tuple: [device, ...]} for every pair with 2+ devices, or None when no such pairs
    exist (e.g. a flat moe_tensor_split with no moe_ep_tp placement).
    """
    moe_pair_groups = {}
    for component in allocator.components:
        if component.limit_key != "moe":
            continue
        range_to_devices: dict[tuple[int, int], list[int]] = {}
        for device in active_devices:
            entry = plan[device].get(component.key)
            if entry is None or len(entry) < 5:
                continue  # not a 2D moe_ep_tp entry
            expert_range = (entry[0], entry[1])
            range_to_devices.setdefault(expert_range, []).append(device)
        for devices in range_to_devices.values():
            if len(devices) < 2:
                continue  # single device owns the whole channel range; no pair group needed
            ranks = tuple(sorted(active_devices.index(d) for d in devices))
            moe_pair_groups.setdefault(ranks, list(devices))
            for device in devices:
                plan[device][component.key] = (*plan[device][component.key], ranks)
    return moe_pair_groups or None
