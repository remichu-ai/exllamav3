"""
Shared profiling utility: exclusive per-region GPU timing via cuda.Event pairs.

Used by both MLA (mla.py) and TransformerBlock (transformer.py) to profile
prefill/decode work. Toggled by GLM_PROFILE_REGIONS=1; recording gated by
_REGION_RECORDING (set by the profiling harness around the profiled window).

Usage:
    from ._region_profiler import _region, _REGION_EVENTS, _REGION_RECORDING
    ...
    with _region("my_region"):
        ... work ...
"""
from __future__ import annotations
import os
from contextlib import contextmanager
import torch
from torch.profiler import record_function

_REGION_TIMING = os.environ.get("GLM_PROFILE_REGIONS", "0") != "0"
_REGION_RECORDING = False   # toggled on by the profiler harness around the window
_REGION_EVENTS: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}


@contextmanager
def _region(name: str):
    """record_function region + (optional) exclusive cuda.Event timing.

    Event timing only accrues while _REGION_RECORDING is True (set by the
    profiling harness around the profiled decode window) so prefill and warmup
    calls do not contaminate the per-decode-token breakdown."""
    if _REGION_TIMING and _REGION_RECORDING:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        try:
            with record_function(name):
                yield
        finally:
            e.record()
            _REGION_EVENTS.setdefault(name, []).append((s, e))
    else:
        with record_function(name):
            yield


def _region_start(name: str) -> torch.cuda.Event | None:
    """Explicit start marker for regions that can't use context managers.
    Returns a start Event, or None if profiling is inactive. Pair with _region_end."""
    if _REGION_TIMING and _REGION_RECORDING:
        s = torch.cuda.Event(enable_timing=True)
        s.record()
        return s
    return None


def _region_end(name: str, s: torch.cuda.Event | None, extra: dict | None = None):
    """Explicit end marker. Records an end Event and appends the pair.
    Extra metadata (e.g. device) is stored alongside the event pair."""
    if s is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        entry = (s, e)
        if extra:
            entry = (s, e, extra)
        _REGION_EVENTS.setdefault(name, []).append(entry)
