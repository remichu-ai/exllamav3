from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import threading
import time
from typing import TYPE_CHECKING, Callable, Hashable

import torch

from ..constants import PAGE_SIZE
from .cache import Cache, CachePagePayload, CachePageTensor

if TYPE_CHECKING:
    from ..generator.pagetable import CachePage


@dataclass
class HostPageRecord:
    """One complete immutable cache page owned by a pageable host slab slot."""

    phash: bytes
    prev_hash: bytes | None
    sequence: torch.Tensor
    payloads: dict[Hashable, CachePagePayload]
    last_access_serial: int
    slot: int
    lock_count: int = 0
    l2_hits: int = 0
    wasted_counted: bool = False

    @property
    def num_bytes(self) -> int:
        return sum(payload.num_bytes for payload in self.payloads.values())

    def release(self):
        for payload in self.payloads.values():
            payload.release()
        self.payloads.clear()


@dataclass
class _SpillTicket:
    phash: bytes
    prev_hash: bytes | None
    sequence: torch.Tensor
    page_index: int
    slot: int = -1
    state: str = "queued"
    cancel_requested: bool = False
    cancelled_counted: bool = False
    wasted_counted: bool = False
    done: threading.Event = field(default_factory=threading.Event)


class HostPageStore:
    """Bounded pageable host cache with asynchronous, staged GPU spill."""

    def __init__(
        self,
        cache: Cache,
        *,
        max_pages: int | None = None,
        max_bytes: int | None = None,
        pin_memory: bool = True,
        max_staging_pages: int = 16,
        max_pending_pages: int | None = None,
    ):
        if (max_pages is None) == (max_bytes is None):
            raise ValueError("specify exactly one of max_pages or max_bytes")

        model = cache.model
        parent_owned_segmented_ls = (
            getattr(model, "loaded_segmented", False)
            and not getattr(model, "loaded_hybrid", False)
            and all(segment.kind == "ls" for segment in model.segments)
        )
        if getattr(model, "loaded_hybrid", False) or (
            getattr(model, "loaded_tp", False) and not parent_owned_segmented_ls
        ):
            raise ValueError(
                "the host page store supports parent-owned layer splits but not TP worker caches"
            )

        device_layers = {}
        for instance, layer in cache.layers.items():
            tensors = layer.get_tensors()
            if not tensors:
                raise ValueError(f"cache layer {instance!r} has no allocated tensors")
            layer_devices = {tensor.device for tensor in tensors}
            if len(layer_devices) != 1:
                raise ValueError(f"cache layer {instance!r} spans multiple devices")
            device = next(iter(layer_devices))
            device_layers.setdefault(device, []).append((instance, layer))

        self.cache = cache
        self.devices = tuple(sorted(device_layers, key=str))
        self.device = self.devices[0]
        self._device_layers = {
            device: tuple(device_layers[device])
            for device in self.devices
        }
        self._transfer_streams = {
            device: torch.cuda.Stream(device=device) if device.type == "cuda" else None
            for device in self.devices
        }
        self._transfer_executor = (
            ThreadPoolExecutor(
                max_workers=len(self.devices),
                thread_name_prefix=f"host-page-xfer-{id(cache):x}",
            )
            if len(self.devices) > 1
            else None
        )
        self.page_bytes = cache.page_size()
        if self.page_bytes <= 0:
            raise ValueError("cache page schema is empty")
        if max_pages is None:
            max_pages = int(max_bytes) // self.page_bytes
        if max_pages <= 0:
            raise ValueError("host page capacity is smaller than one cache page")
        if max_staging_pages <= 0:
            raise ValueError("max_staging_pages must be positive")

        self.max_pages = int(max_pages)
        self.max_bytes = self.max_pages * self.page_bytes
        self.pin_memory = bool(pin_memory)
        self.max_staging_pages = min(int(max_staging_pages), self.max_pages)
        self.max_pending_pages = min(
            int(max_pending_pages) if max_pending_pages is not None else self.max_pages,
            self.max_pages,
        )
        if self.max_pending_pages <= 0:
            raise ValueError("max_pending_pages must be positive")

        self.records: OrderedDict[bytes, HostPageRecord] = OrderedDict()
        self.access_serial = 0
        self._free_slots = deque(range(self.max_pages))
        self._pending: dict[bytes, _SpillTicket] = {}
        self._pending_by_page: dict[int, _SpillTicket] = {}
        self._queue: deque[_SpillTicket] = deque()
        self._condition = threading.Condition(threading.RLock())
        self._manual_pause = False
        self._activity_predicate: Callable[[], bool] | None = None
        self._closing = False
        self._closed = False

        # Durable storage is pageable and layer-first. Chunks are allocated on
        # first use so a large configured L2 does not commit all host RAM at
        # construction time. Only one worker allocates/writes slab slots.
        self._slab_chunk_pages = min(max(self.max_staging_pages, 16), 64)
        self._slab_chunks: dict[
            Hashable,
            dict[str, list[torch.Tensor | None]],
        ] = {}
        self._schemas = {
            instance: layer.page_schema()
            for instance, layer in self.cache.layers.items()
        }
        self._page_bytes_by_device = {
            device: sum(
                spec.num_bytes
                for instance, _ in layers
                for spec in self._schemas[instance]
            )
            for device, layers in self._device_layers.items()
        }
        assert sum(self._page_bytes_by_device.values()) == self.page_bytes

        self.pages_stored = 0
        self.pages_evicted = 0
        self.pages_restored = 0
        self.pages_skipped = 0
        self.wasted_spills = 0
        self.cancelled_transfers = 0
        self.export_failures = 0
        self.import_failures = 0
        self.d2h_transfer_batches = 0
        self.d2h_bytes = 0
        self.d2h_wall_seconds = 0.0
        self.h2d_transfer_batches = 0
        self.h2d_bytes = 0
        self.h2d_wall_seconds = 0.0
        self.peak_queue_depth = 0
        self.peak_staging_bytes = 0
        self.last_error: str | None = None
        self._d2h_by_device: dict[str, dict[str, float | int]] = {}
        self._h2d_by_device: dict[str, dict[str, float | int]] = {}

        stores = getattr(cache, "host_page_stores", None)
        if stores is not None:
            stores.add(self)
        self._worker = threading.Thread(
            target=self._spill_worker,
            name=f"host-page-spill-{id(cache):x}",
            daemon=True,
        )
        self._worker.start()

    @property
    def bytes_used(self) -> int:
        with self._condition:
            return len(self.records) * self.page_bytes

    @property
    def bytes_reserved(self) -> int:
        with self._condition:
            copying = sum(ticket.slot >= 0 for ticket in self._pending.values())
            return (len(self.records) + copying) * self.page_bytes

    def __contains__(self, phash: bytes) -> bool:
        return self.contains(phash)

    def contains(self, phash: bytes) -> bool:
        with self._condition:
            return phash in self.records

    @staticmethod
    def _page_hash(sequence: torch.Tensor, prev_hash: bytes | None) -> bytes:
        hasher = hashlib.blake2b(digest_size=16)
        if prev_hash is not None:
            hasher.update(prev_hash)
        hasher.update(sequence.numpy().tobytes())
        return hasher.digest()

    def _touch_locked(self, record: HostPageRecord):
        self.access_serial += 1
        record.last_access_serial = self.access_serial
        self.records.move_to_end(record.phash)

    def _drop_record_locked(self, phash: bytes, *, count_eviction: bool):
        record = self.records.pop(phash)
        if record.lock_count:
            self.records[phash] = record
            raise RuntimeError("cannot evict a locked host cache page")
        record.release()
        self._free_slots.append(record.slot)
        if count_eviction:
            self.pages_evicted += 1

    def _reserve_slot_locked(self) -> int | None:
        if self._free_slots:
            return self._free_slots.popleft()
        victim = next(
            (record for record in self.records.values() if not record.lock_count),
            None,
        )
        if victim is None:
            return None
        self._drop_record_locked(victim.phash, count_eviction=True)
        return self._free_slots.popleft()

    def _release_ticket_slot_locked(self, ticket: _SpillTicket):
        if ticket.slot >= 0:
            self._free_slots.append(ticket.slot)
            ticket.slot = -1

    def _cancel_ticket_locked(self, ticket: _SpillTicket) -> bool:
        if ticket.state == "queued":
            ticket.state = "cancelled"
            self._pending.pop(ticket.phash, None)
            self._pending_by_page.pop(ticket.page_index, None)
            self._release_ticket_slot_locked(ticket)
            ticket.done.set()
            if not ticket.cancelled_counted:
                self.cancelled_transfers += 1
                ticket.cancelled_counted = True
            self._condition.notify_all()
            return True
        if ticket.state == "copying":
            ticket.cancel_requested = True
            if not ticket.cancelled_counted:
                self.cancelled_transfers += 1
                ticket.cancelled_counted = True
        return False

    def set_activity_predicate(self, predicate: Callable[[], bool] | None):
        """Pause starting new D2H batches while active inference owns PCIe."""
        with self._condition:
            self._activity_predicate = predicate
            self._condition.notify_all()

    def set_spill_paused(self, paused: bool):
        """Diagnostic/serving interlock for prefill or verifier windows."""
        with self._condition:
            self._manual_pause = bool(paused)
            self._condition.notify_all()

    def notify_activity_change(self):
        with self._condition:
            self._condition.notify_all()

    def _spill_paused_locked(self) -> bool:
        if self._manual_pause:
            return True
        predicate = self._activity_predicate
        return bool(predicate is not None and predicate())

    def queue_pages(self, pages: list[CachePage]) -> int:
        """Queue eligible last-reference pages without waiting for D2H."""
        candidates = []
        seen = set()
        for page in pages:
            if page.phash in seen:
                continue
            if page.ref_count != 0 or page.kv_position != PAGE_SIZE:
                continue
            if self._page_hash(page.sequence, page.prev_hash) != page.phash:
                continue
            seen.add(page.phash)
            candidates.append(
                (
                    page.phash,
                    page.prev_hash,
                    page.sequence.clone(),
                    int(page.page_index),
                )
            )

        accepted = 0
        with self._condition:
            if self._closed or self._closing:
                self.pages_skipped += len(candidates)
                return 0
            for phash, prev_hash, sequence, page_index in candidates:
                if phash in self.records or phash in self._pending:
                    continue
                if len(self._pending) >= self.max_pending_pages:
                    self.pages_skipped += 1
                    continue
                ticket = _SpillTicket(
                    phash=phash,
                    prev_hash=prev_hash,
                    sequence=sequence,
                    page_index=page_index,
                )
                self._pending[phash] = ticket
                self._pending_by_page[page_index] = ticket
                self._queue.append(ticket)
                accepted += 1
            self.peak_queue_depth = max(self.peak_queue_depth, len(self._pending))
            assert len(self._pending) <= self.max_pending_pages
            self._condition.notify_all()
        return accepted

    def spill_pages(self, pages: list[CachePage]) -> int:
        """Compatibility helper: queue eligible pages and wait for publication."""
        phashes = [page.phash for page in pages]
        with self._condition:
            before = set(self.records)
        self.queue_pages(pages)
        self.wait_for_phashes(phashes)
        with self._condition:
            return sum(phash in self.records and phash not in before for phash in phashes)

    def _next_spill_batch_locked(self) -> list[_SpillTicket]:
        batch = []
        while self._queue and len(batch) < self.max_staging_pages:
            ticket = self._queue.popleft()
            if ticket.state != "queued" or self._pending.get(ticket.phash) is not ticket:
                continue
            slot = self._reserve_slot_locked()
            if slot is None:
                ticket.state = "skipped"
                self._pending.pop(ticket.phash, None)
                self._pending_by_page.pop(ticket.page_index, None)
                self.pages_skipped += 1
                ticket.done.set()
                continue
            ticket.slot = slot
            ticket.state = "copying"
            batch.append(ticket)
        return batch

    def _slab_view(
        self,
        instance: Hashable,
        spec: CachePageTensor,
        slot: int,
    ) -> torch.Tensor:
        chunk_index = slot // self._slab_chunk_pages
        chunk_offset = slot % self._slab_chunk_pages
        instance_chunks = self._slab_chunks.setdefault(instance, {})
        chunks = instance_chunks.get(spec.name)
        num_chunks = (self.max_pages + self._slab_chunk_pages - 1) // self._slab_chunk_pages
        if chunks is None:
            chunks = [None] * num_chunks
            instance_chunks[spec.name] = chunks
        chunk = chunks[chunk_index]
        if chunk is None:
            chunk_pages = min(
                self._slab_chunk_pages,
                self.max_pages - chunk_index * self._slab_chunk_pages,
            )
            chunk = torch.empty(
                (chunk_pages, *spec.shape),
                dtype=spec.dtype,
                device="cpu",
                pin_memory=False,
            )
            chunks[chunk_index] = chunk
        return chunk[chunk_offset:chunk_offset + 1]

    def _record_payloads(self, slot: int) -> dict[Hashable, CachePagePayload]:
        payloads = {}
        for instance, schema in self._schemas.items():
            tensors = {
                spec.name: self._slab_view(instance, spec, slot)
                for spec in schema
            }
            payloads[instance] = CachePagePayload(schema, 1, tensors)
        return payloads

    def _run_device_fanout(self, fn) -> dict[torch.device, tuple[float, int]]:
        """Run one transfer task per device and wait for every task before returning."""
        def run(device):
            # Cache tensors are allocated while the model loads under inference
            # mode. PyTorch thread-local state is not inherited by executor
            # workers, so H2D index_copy_ must re-enter inference mode here.
            with torch.inference_mode():
                return fn(device)

        if self._transfer_executor is None:
            device = self.devices[0]
            return {device: run(device)}

        futures = {
            device: self._transfer_executor.submit(run, device)
            for device in self.devices
        }
        results = {}
        error = None
        error_device = None
        for device, future in futures.items():
            try:
                results[device] = future.result()
            except Exception as exc:
                if error is None:
                    error = exc
                    error_device = device
        if error is not None:
            raise RuntimeError(f"cache transfer failed on {error_device}: {error}") from error
        return results

    def _copy_spill_device(
        self,
        device: torch.device,
        page_indices: list[int],
        batch: list[_SpillTicket],
    ) -> tuple[float, int]:
        started = time.perf_counter()
        staging_peak = 0
        for instance, layer in self._device_layers[device]:
            payload = layer.export_pages(
                page_indices,
                pin_memory=self.pin_memory,
                stream=self._transfer_streams[device],
            )
            try:
                staging_peak = max(staging_peak, payload.num_bytes)
                for page_offset, ticket in enumerate(batch):
                    for spec in payload.schema:
                        self._slab_view(instance, spec, ticket.slot).copy_(
                            payload.tensors[spec.name][page_offset:page_offset + 1]
                        )
            finally:
                payload.release()
        return time.perf_counter() - started, staging_peak

    def _copy_spill_batch(
        self,
        batch: list[_SpillTicket],
    ) -> tuple[float, int, dict[torch.device, tuple[float, int]]]:
        page_indices = [ticket.page_index for ticket in batch]
        started = time.perf_counter()
        by_device = self._run_device_fanout(
            lambda device: self._copy_spill_device(device, page_indices, batch)
        )
        staging_peak = sum(device_result[1] for device_result in by_device.values())
        return time.perf_counter() - started, staging_peak, by_device

    def _spill_worker(self):
        while True:
            with self._condition:
                while True:
                    if self._closing and not self._pending:
                        self._closed = True
                        self._condition.notify_all()
                        return
                    if self._queue and not self._spill_paused_locked():
                        batch = self._next_spill_batch_locked()
                        if batch:
                            break
                    self._condition.wait(timeout=0.01)

            error = None
            wall_seconds = 0.0
            staging_peak = 0
            by_device = {}
            try:
                wall_seconds, staging_peak, by_device = self._copy_spill_batch(batch)
            except Exception as exc:
                error = exc

            with self._condition:
                if error is None:
                    batch_bytes = len(batch) * self.page_bytes
                    self.d2h_transfer_batches += 1
                    self.d2h_bytes += batch_bytes
                    self.d2h_wall_seconds += wall_seconds
                    self.peak_staging_bytes = max(self.peak_staging_bytes, staging_peak)
                    for device, (device_wall, _) in by_device.items():
                        device_metrics = self._d2h_by_device.setdefault(
                            str(device),
                            {"bytes": 0, "wall_seconds": 0.0, "batches": 0},
                        )
                        device_metrics["bytes"] += (
                            len(batch) * self._page_bytes_by_device[device]
                        )
                        device_metrics["wall_seconds"] += device_wall
                        device_metrics["batches"] += 1
                else:
                    self.export_failures += len(batch)
                    self.last_error = repr(error)

                for ticket in batch:
                    publish = error is None and not ticket.cancel_requested and not self._closing
                    if publish:
                        self.access_serial += 1
                        record = HostPageRecord(
                            phash=ticket.phash,
                            prev_hash=ticket.prev_hash,
                            sequence=ticket.sequence,
                            payloads=self._record_payloads(ticket.slot),
                            last_access_serial=self.access_serial,
                            slot=ticket.slot,
                        )
                        if record.num_bytes != self.page_bytes:
                            record.release()
                            self.export_failures += 1
                            self.last_error = "exported host page size does not match cache schema"
                            self._release_ticket_slot_locked(ticket)
                        else:
                            self.records[ticket.phash] = record
                            self.pages_stored += 1
                    else:
                        self._release_ticket_slot_locked(ticket)
                    ticket.state = "done" if publish else "cancelled"
                    self._pending.pop(ticket.phash, None)
                    self._pending_by_page.pop(ticket.page_index, None)
                    ticket.done.set()
                copying = sum(ticket.slot >= 0 for ticket in self._pending.values())
                assert len(self.records) + copying <= self.max_pages
                self._condition.notify_all()

    def page_referenced(self, page: CachePage):
        """Cancel queued work or count a completed/in-flight spill reused in L1."""
        with self._condition:
            ticket = self._pending.get(page.phash)
            if ticket is not None:
                if ticket.state == "queued":
                    self._cancel_ticket_locked(ticket)
                elif ticket.state == "copying" and not ticket.wasted_counted:
                    self.wasted_spills += 1
                    ticket.wasted_counted = True
            record = self.records.get(page.phash)
            if record is not None and record.l2_hits == 0 and not record.wasted_counted:
                record.wasted_counted = True
                self.wasted_spills += 1

    def prepare_gpu_reuse(
        self,
        candidates: list[CachePage],
        requested: int,
    ) -> tuple[list[CachePage], int, float]:
        """Choose victims without rotating pages under active D2H copies."""
        if requested == 0:
            return [], 0, 0.0
        started = time.perf_counter()
        cancelled = 0
        with self._condition:
            while True:
                copying_indices = {
                    ticket.page_index
                    for ticket in self._pending.values()
                    if ticket.state == "copying"
                }
                available = [
                    page for page in candidates
                    if page.ref_count == 0 and page.page_index not in copying_indices
                ]
                if len(available) >= requested:
                    selected = available[:requested]
                    for page in selected:
                        ticket = self._pending_by_page.get(page.page_index)
                        if ticket is not None and self._cancel_ticket_locked(ticket):
                            cancelled += 1
                    return selected, cancelled, time.perf_counter() - started
                if self._closed:
                    raise RuntimeError("host page store closed while reserving GPU victims")
                self._condition.wait(timeout=0.01)

    def acquire(self, phashes: list[bytes]) -> bool:
        """Lock a complete set of published host records for one planned restore."""
        with self._condition:
            if any(phash not in self.records for phash in phashes):
                return False
            for phash in phashes:
                record = self.records[phash]
                record.lock_count += 1
                self._touch_locked(record)
            return True

    def release(self, phashes: list[bytes]):
        with self._condition:
            for phash in phashes:
                record = self.records.get(phash)
                if record is None:
                    continue
                if record.lock_count <= 0:
                    raise RuntimeError("host page lock underflow")
                record.lock_count -= 1
            self._condition.notify_all()

    def restore_pages(
        self,
        phashes: list[bytes],
        page_indices: list[int],
    ) -> list[HostPageRecord]:
        """Restore a locked page batch through bounded pinned staging."""
        if len(phashes) != len(page_indices) or not phashes:
            raise ValueError("restore source and destination counts must match and be nonzero")
        if len(set(page_indices)) != len(page_indices):
            raise ValueError("restore destinations must be unique")

        with self._condition:
            records = []
            for phash in phashes:
                record = self.records.get(phash)
                if record is None or record.lock_count <= 0:
                    raise RuntimeError("host page must be present and locked before restore")
                if self._page_hash(record.sequence, record.prev_hash) != phash:
                    raise RuntimeError("host page token/hash verification failed")
                records.append(record)

        restore_started = time.perf_counter()
        transfer_batches = 0
        staging_peak = 0
        by_device_totals = {
            device: {"wall_seconds": 0.0, "batches": 0}
            for device in self.devices
        }
        try:
            for start in range(0, len(records), self.max_staging_pages):
                end = min(start + self.max_staging_pages, len(records))
                chunk_records = records[start:end]
                chunk_indices = page_indices[start:end]
                by_device = self._run_device_fanout(
                    lambda device: self._restore_device_chunk(
                        device,
                        chunk_records,
                        chunk_indices,
                    )
                )
                staging_peak = max(
                    staging_peak,
                    sum(device_result[1] for device_result in by_device.values()),
                )
                for device, (device_wall, _) in by_device.items():
                    by_device_totals[device]["wall_seconds"] += device_wall
                    by_device_totals[device]["batches"] += 1
                transfer_batches += 1
        except Exception as exc:
            with self._condition:
                self.import_failures += 1
                self.last_error = repr(exc)
            raise

        wall_seconds = time.perf_counter() - restore_started
        with self._condition:
            self.h2d_transfer_batches += transfer_batches
            self.h2d_bytes += len(records) * self.page_bytes
            self.h2d_wall_seconds += wall_seconds
            self.peak_staging_bytes = max(self.peak_staging_bytes, staging_peak)
            for device, totals in by_device_totals.items():
                device_metrics = self._h2d_by_device.setdefault(
                    str(device),
                    {"bytes": 0, "wall_seconds": 0.0, "batches": 0},
                )
                device_metrics["bytes"] += (
                    len(records) * self._page_bytes_by_device[device]
                )
                device_metrics["wall_seconds"] += totals["wall_seconds"]
                device_metrics["batches"] += totals["batches"]
            for record in records:
                record.l2_hits += 1
                self._touch_locked(record)
            self.pages_restored += len(records)
        return records

    def _restore_device_chunk(
        self,
        device: torch.device,
        records: list[HostPageRecord],
        page_indices: list[int],
    ) -> tuple[float, int]:
        started = time.perf_counter()
        staging_peak = 0
        for instance, layer in self._device_layers[device]:
            schema = layer.page_schema()
            tensors = {}
            for spec in schema:
                destination = torch.empty(
                    (len(records), *spec.shape),
                    dtype=spec.dtype,
                    device="cpu",
                    pin_memory=self.pin_memory,
                )
                for page_offset, record in enumerate(records):
                    source_payload = record.payloads.get(instance)
                    if source_payload is None or source_payload.schema != schema:
                        raise RuntimeError("host page schema does not match cache layer")
                    destination[page_offset:page_offset + 1].copy_(
                        source_payload.tensors[spec.name]
                    )
                tensors[spec.name] = destination
            combined = CachePagePayload(schema, len(records), tensors)
            try:
                staging_peak = max(staging_peak, combined.num_bytes)
                layer.import_pages(
                    page_indices,
                    combined,
                    stream=self._transfer_streams[device],
                )
            finally:
                combined.release()
        return time.perf_counter() - started, staging_peak

    def wait_for_phashes(self, phashes: list[bytes], timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while any(phash in self._pending for phash in phashes):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return all(phash in self.records for phash in phashes)

    def wait_for_idle(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._pending:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def cancel_and_drain(self):
        """Cancel queued work and wait for already-issued D2H before mutation."""
        with self._condition:
            for ticket in list(self._pending.values()):
                self._cancel_ticket_locked(ticket)
            while self._pending:
                self._condition.wait(timeout=0.01)

    def drop_pages(self, phashes: list[bytes]):
        with self._condition:
            for phash in phashes:
                record = self.records.get(phash)
                if record is not None and not record.lock_count:
                    self._drop_record_locked(phash, count_eviction=False)

    def clear(self):
        self.cancel_and_drain()
        with self._condition:
            if any(record.lock_count for record in self.records.values()):
                raise RuntimeError("cannot clear host page store with locked records")
            for record in self.records.values():
                record.release()
                self._free_slots.append(record.slot)
            self.records.clear()
            self._slab_chunks.clear()
            self._condition.notify_all()

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closing = True
        self.cancel_and_drain()
        with self._condition:
            self._condition.notify_all()
        self._worker.join()
        if self._transfer_executor is not None:
            self._transfer_executor.shutdown(wait=True)
        self.clear()
        stores = getattr(self.cache, "host_page_stores", None)
        if stores is not None:
            stores.discard(self)

    def snapshot(self) -> dict:
        with self._condition:
            d2h_gib_s = (
                self.d2h_bytes / self.d2h_wall_seconds / 1024**3
                if self.d2h_wall_seconds else 0.0
            )
            h2d_gib_s = (
                self.h2d_bytes / self.h2d_wall_seconds / 1024**3
                if self.h2d_wall_seconds else 0.0
            )
            by_device = {}
            for device, metrics in self._d2h_by_device.items():
                wall = float(metrics["wall_seconds"])
                by_device[device] = {
                    **metrics,
                    "gib_per_second": metrics["bytes"] / wall / 1024**3 if wall else 0.0,
                }
            h2d_by_device = {}
            for device, metrics in self._h2d_by_device.items():
                wall = float(metrics["wall_seconds"])
                h2d_by_device[device] = {
                    **metrics,
                    "gib_per_second": metrics["bytes"] / wall / 1024**3 if wall else 0.0,
                }
            return {
                "pages": len(self.records),
                "pending_pages": len(self._pending),
                "bytes_used": len(self.records) * self.page_bytes,
                "bytes_reserved": (
                    len(self.records) +
                    sum(ticket.slot >= 0 for ticket in self._pending.values())
                ) * self.page_bytes,
                "max_pages": self.max_pages,
                "max_bytes": self.max_bytes,
                "max_staging_pages": self.max_staging_pages,
                "max_pending_pages": self.max_pending_pages,
                "devices": tuple(str(device) for device in self.devices),
                "page_bytes_by_device": {
                    str(device): num_bytes
                    for device, num_bytes in self._page_bytes_by_device.items()
                },
                "pages_stored": self.pages_stored,
                "pages_evicted": self.pages_evicted,
                "pages_restored": self.pages_restored,
                "pages_skipped": self.pages_skipped,
                "wasted_spills": self.wasted_spills,
                "cancelled_transfers": self.cancelled_transfers,
                "export_failures": self.export_failures,
                "import_failures": self.import_failures,
                "d2h_transfer_batches": self.d2h_transfer_batches,
                "d2h_bytes": self.d2h_bytes,
                "d2h_wall_seconds": self.d2h_wall_seconds,
                "d2h_gib_per_second": d2h_gib_s,
                "d2h_by_device": by_device,
                "h2d_transfer_batches": self.h2d_transfer_batches,
                "h2d_bytes": self.h2d_bytes,
                "h2d_wall_seconds": self.h2d_wall_seconds,
                "h2d_gib_per_second": h2d_gib_s,
                "h2d_by_device": h2d_by_device,
                "peak_queue_depth": self.peak_queue_depth,
                "peak_staging_bytes": self.peak_staging_bytes,
                "spill_paused": self._spill_paused_locked(),
                "closed": self._closed,
                "last_error": self.last_error,
            }
