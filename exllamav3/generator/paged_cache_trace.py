from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import json
import os
import time

from ..constants import PAGE_SIZE


TRACE_PREFIX = "[exl3_paged_cache_trace]"


@dataclass
class _EvictedPage:
    admission_serial: int
    wall_time: float
    access_serial: int
    provisional: bool = False


class PageTableTrace:
    """Opt-in shadow instrumentation for evaluating a future host cache tier."""

    @classmethod
    def from_env(cls, max_pages: int) -> PageTableTrace | None:
        if os.environ.get("EXL3_PAGED_CACHE_TRACE", "0") != "1":
            return None
        default_history = max(4096, max_pages * 64)
        max_history = int(os.environ.get("EXL3_PAGED_CACHE_TRACE_MAX_HASHES", default_history))
        return cls(max_history=max_history)

    def __init__(self, max_history: int, emit=None):
        assert max_history > 0
        self.max_history = max_history
        self.emit = emit or self._print_event
        self.reset()

    @staticmethod
    def _print_event(event: dict):
        print(f"{TRACE_PREFIX} {json.dumps(event, sort_keys=True)}", flush=True)

    @staticmethod
    def _stable_page(page) -> bool:
        return page.kv_position == PAGE_SIZE and page.phash[:8] != b"\x00" * 8

    def reset(self):
        self.admission_serial = 0
        self.eviction_count = 0
        self.eviction_reverted_count = 0
        self.hypothetical_l2_hit_pages = 0
        self.history_drops = 0
        self.distinct_page_hashes = 0
        self.shared_page_hash_requests = 0
        self.evicted_pages: OrderedDict[bytes, _EvictedPage] = OrderedDict()
        self.seen_hashes: OrderedDict[bytes, int] = OrderedDict()
        self.provisional_evictions = {}
        self.request_admissions = defaultdict(list)

    def _remember(self, mapping: OrderedDict, key, value):
        mapping.pop(key, None)
        mapping[key] = value
        while len(mapping) > self.max_history:
            mapping.popitem(last=False)
            self.history_drops += 1

    def begin_admission(
        self,
        request_id: int | str | None,
        page_hashes: list[bytes],
        referenced_pages: dict,
        unreferenced_pages: dict,
    ) -> dict:
        """Classify a request against L1 and the shadow history before allocation mutates either."""
        self.admission_serial += 1
        serial = self.admission_serial
        request_key = request_id if request_id is not None else f"admission-{serial}"

        statuses = []
        reuse_by_page = []
        new_hashes = 0
        shared_hashes = 0
        now = time.monotonic()
        for phash in page_hashes:
            if phash in self.seen_hashes:
                shared_hashes += 1
            else:
                new_hashes += 1
                self.distinct_page_hashes += 1
            self._remember(self.seen_hashes, phash, serial)

            if phash in referenced_pages:
                statuses.append("l1_referenced")
            elif phash in unreferenced_pages:
                statuses.append("l1_unreferenced")
            else:
                evicted = self.evicted_pages.get(phash)
                if evicted is None:
                    statuses.append("cold")
                    reuse_by_page.append(None)
                else:
                    statuses.append("shadow_l2")
                    reuse_by_page.append((
                        serial - evicted.admission_serial,
                        now - evicted.wall_time,
                    ))
                continue
            reuse_by_page.append(None)

        l1_prefix_pages = 0
        for status in statuses:
            if status.startswith("l1_"):
                l1_prefix_pages += 1
            else:
                break

        reusable_prefix_pages = 0
        hypothetical_l2_pages = 0
        reuse_admissions = []
        reuse_seconds = []
        for status, reuse in zip(statuses, reuse_by_page):
            if status == "cold":
                break
            reusable_prefix_pages += 1
            if status == "shadow_l2":
                hypothetical_l2_pages += 1
                reuse_admissions.append(reuse[0])
                reuse_seconds.append(reuse[1])

        self.shared_page_hash_requests += shared_hashes
        self.hypothetical_l2_hit_pages += hypothetical_l2_pages
        record = {
            "event": "admission",
            "request_id": request_key,
            "admission_serial": serial,
            "requested_full_pages": len(page_hashes),
            "l1_referenced_pages": statuses.count("l1_referenced"),
            "l1_unreferenced_pages": statuses.count("l1_unreferenced"),
            "l1_prefix_pages": l1_prefix_pages,
            "hypothetical_l2_pages": hypothetical_l2_pages,
            "reusable_l1_l2_prefix_pages": reusable_prefix_pages,
            "cold_pages": statuses.count("cold"),
            "new_page_hashes": new_hashes,
            "shared_page_hashes": shared_hashes,
            "reuse_distance_admissions_min": min(reuse_admissions) if reuse_admissions else None,
            "reuse_distance_admissions_max": max(reuse_admissions) if reuse_admissions else None,
            "reuse_distance_seconds_min": min(reuse_seconds) if reuse_seconds else None,
            "reuse_distance_seconds_max": max(reuse_seconds) if reuse_seconds else None,
            "cumulative_evictions": self.eviction_count,
            "cumulative_distinct_page_hashes": self.distinct_page_hashes,
            "history_drops": self.history_drops,
        }
        self.request_admissions[request_key].append(record)
        self.emit(record)
        return record

    def record_eviction(self, page, provisional: bool = False):
        if not self._stable_page(page):
            return
        entry = _EvictedPage(
            admission_serial=self.admission_serial,
            wall_time=time.monotonic(),
            access_serial=page.access_serial,
            provisional=provisional,
        )
        previous = self.evicted_pages.get(page.phash)
        self._remember(self.evicted_pages, page.phash, entry)
        if provisional:
            self.provisional_evictions[id(page)] = (page.phash, entry, previous)
        else:
            self.eviction_count += 1

    def commit_provisional_eviction(self, page):
        provisional = self.provisional_evictions.pop(id(page), None)
        if provisional is None:
            return
        phash, entry, _ = provisional
        if self.evicted_pages.get(phash) is entry:
            entry.provisional = False
        self.eviction_count += 1

    def cancel_provisional_eviction(self, page):
        provisional = self.provisional_evictions.pop(id(page), None)
        if provisional is None:
            return
        phash, entry, previous = provisional
        if self.evicted_pages.get(phash) is entry:
            if previous is None:
                del self.evicted_pages[phash]
            else:
                self._remember(self.evicted_pages, phash, previous)
        self.eviction_reverted_count += 1

    def finish_request(
        self,
        request_id: int | str,
        prompt_tokens: int,
        cached_tokens: int,
        prefill_seconds: float,
    ) -> dict:
        records = self.request_admissions.pop(request_id, [])
        hypothetical_l2_pages = sum(record["hypothetical_l2_pages"] for record in records)
        hypothetical_l2_tokens = hypothetical_l2_pages * PAGE_SIZE
        computed_tokens = max(prompt_tokens - cached_tokens, 0)
        avoidable_tokens = min(hypothetical_l2_tokens, computed_tokens)
        estimated_seconds = (
            prefill_seconds * avoidable_tokens / computed_tokens
            if computed_tokens else 0.0
        )
        exact_seconds = (
            prefill_seconds
            if computed_tokens > 0 and avoidable_tokens == computed_tokens else None
        )
        event = {
            "event": "request_complete",
            "request_id": request_id,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "computed_tokens": computed_tokens,
            "prefill_seconds": prefill_seconds,
            "hypothetical_l2_pages": hypothetical_l2_pages,
            "hypothetical_l2_tokens": hypothetical_l2_tokens,
            "hypothetical_l2_avoidable_tokens": avoidable_tokens,
            "hypothetical_l2_avoided_prefill_seconds_exact": exact_seconds,
            "hypothetical_l2_avoided_prefill_seconds_estimate": estimated_seconds,
            "cumulative_evictions": self.eviction_count,
            "cumulative_hypothetical_l2_hit_pages": self.hypothetical_l2_hit_pages,
            "cumulative_distinct_page_hashes": self.distinct_page_hashes,
            "cumulative_shared_page_hash_requests": self.shared_page_hash_requests,
            "history_drops": self.history_drops,
        }
        self.emit(event)
        return event

    def snapshot(self) -> dict:
        return {
            "admissions": self.admission_serial,
            "evictions": self.eviction_count,
            "evictions_reverted": self.eviction_reverted_count,
            "hypothetical_l2_hit_pages": self.hypothetical_l2_hit_pages,
            "distinct_page_hashes": self.distinct_page_hashes,
            "shared_page_hash_requests": self.shared_page_hash_requests,
            "history_drops": self.history_drops,
        }
