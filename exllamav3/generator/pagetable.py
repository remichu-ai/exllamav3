from __future__ import annotations
from functools import lru_cache
import torch
import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING
from ..cache.cache import Cache
if TYPE_CHECKING:
    from ..cache.host_page_store import HostPageStore
    from .generator import Generator
from ..constants import PAGE_SIZE
from collections import deque, defaultdict
from itertools import pairwise
from ..util.tensor import SeqTensor
from exllamav3.ext import exllamav3_ext as ext
import time
from ..cache import RecurrentCache
from ..tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX
from ..util import profile_opt
from .paged_cache_trace import PageTableTrace


def _tensor_blake2b_checksum(tensor: torch.Tensor, prev_hash: bytes | None) -> bytes:
    hasher = hashlib.blake2b(digest_size = 16)
    if prev_hash is not None:
        hasher.update(prev_hash)
    hasher.update(tensor.numpy().tobytes())
    return hasher.digest()

_uniquehash = 0
def _randomhash():
    global _uniquehash
    _uniquehash += 1
    return _uniquehash.to_bytes(16, byteorder = 'big')

tensor_hash_checksum = _tensor_blake2b_checksum
random_hash = _randomhash


class PageReservationError(RuntimeError):
    """The complete request cannot reserve GPU cache pages without waiting."""


@dataclass
class CachePage:

    pagetable: PageTable
    page_index: int

    # Hash of this page if kv_position == PAGE_SIZE, else random hash. Also used to index (un)referenced_pages
    phash: bytes
    phash_revert: bytes

    # Hash of previous page in chain
    prev_hash: bytes | None
    prev_hash_revert: bytes | None

    # Number of active jobs referencing page
    ref_count: int

    # Last time this page was assigned to a job
    access_serial: int
    access_serial_revert: int

    # Number of tokens in page for which KV is valid assuming prev_hash
    kv_position: int
    kv_position_revert: int

    # Specific tokens for which KV is valid assuming prev_hash
    sequence: torch.Tensor
    can_revert: bool

    # Used by defragmenter
    new_page_index: int
    children: list[CachePage]
    longest_chain: int

    def __repr__(self):
        return (
            f"CachePage: idx = {self.page_index}, ref_count = {self.ref_count}, "
            f"phash: ..{str(self.phash)[8:24]}.., prev_hash: ..{str(self.prev_hash)[8:24]}.., "
            f"kvp {self.kv_position}"
        )

    # Copy page state so page can be reverted
    def backup(self):
        self.phash_revert = self.phash
        self.prev_hash_revert = self.prev_hash
        self.access_serial_revert = self.access_serial
        self.kv_position_revert = self.kv_position
        self.can_revert = True

    # Reuse unreferenced page
    def revert(self):
        assert self.can_revert
        if self.pagetable.trace is not None:
            self.pagetable.trace.cancel_provisional_eviction(self)
        self.phash = self.phash_revert
        self.prev_hash = self.prev_hash_revert
        self.access_serial = self.access_serial_revert
        self.kv_position = self.kv_position_revert
        self.can_revert = False

    # Increase reference count
    def add_ref(self, serial):
        if self.ref_count == 0:
            store = self.pagetable.host_page_store
            if store is not None:
                store.page_referenced(self)
            del self.pagetable.unreferenced_pages[self.phash]
            assert self.phash not in self.pagetable.referenced_pages
            self.pagetable.referenced_pages[self.phash] = self
        self.ref_count += 1
        self.access_serial = max(serial, self.access_serial)
        self.can_revert = False

    # Increase reference count and clear page
    def add_ref_clear(self, serial, newhash):
        assert self.ref_count == 0
        if self.pagetable.trace is not None:
            self.pagetable.trace.record_eviction(self)
        del self.pagetable.unreferenced_pages[self.phash]
        self.phash = newhash
        assert self.phash not in self.pagetable.referenced_pages
        self.pagetable.referenced_pages[self.phash] = self
        self.ref_count += 1
        self.access_serial = serial
        self.prev_hash = None
        self.can_revert = False
        self.kv_position = 0

    # Add reference to (currently) unique page
    def add_ref_unique(self, serial):
        self.backup()
        assert self.ref_count == 0
        if self.pagetable.trace is not None:
            self.pagetable.trace.record_eviction(self, provisional=True)
        del self.pagetable.unreferenced_pages[self.phash]
        self.phash = _randomhash()
        assert self.phash not in self.pagetable.referenced_pages
        self.pagetable.referenced_pages[self.phash] = self
        self.ref_count += 1
        self.access_serial = serial
        self.prev_hash = None
        self.kv_position = 0

    # Decrease reference count
    def sub_ref(self):
        self.ref_count -= 1
        if self.ref_count == 0:
            del self.pagetable.referenced_pages[self.phash]
            if self.can_revert:
                self.revert()
            elif self.pagetable.trace is not None:
                self.pagetable.trace.commit_provisional_eviction(self)
            if self.phash in self.pagetable.referenced_pages or self.phash in self.pagetable.unreferenced_pages:
                self.phash = _randomhash()
                self.prev_hash = None
            assert self.phash not in self.pagetable.unreferenced_pages
            self.pagetable.unreferenced_pages[self.phash] = self

    # Clear page
    def clear(self):
        assert self.ref_count == 0
        del self.pagetable.unreferenced_pages[self.phash]
        self.phash = _randomhash()
        self.prev_hash = None
        self.kv_position = 0
        self.can_revert = False
        self.sequence[:, :] = 0
        assert self.phash not in self.pagetable.unreferenced_pages
        self.pagetable.unreferenced_pages[self.phash] = self

    # Update hash
    def update_hash(self, newhash = None):
        if newhash is None:
            newhash = tensor_hash_checksum(self.sequence, self.prev_hash)
        assert self.ref_count > 0
        assert self.kv_position == PAGE_SIZE
        if self.pagetable.trace is not None:
            self.pagetable.trace.commit_provisional_eviction(self)
        del self.pagetable.referenced_pages[self.phash]
        self.phash = newhash
        self.can_revert = False
        assert self.phash not in self.pagetable.referenced_pages
        self.pagetable.referenced_pages[self.phash] = self

    # Clear allocated page to repeat prefill
    def make_unique(self):
        assert self.ref_count > 0
        del self.pagetable.referenced_pages[self.phash]
        self.phash = _randomhash()
        assert self.phash not in self.pagetable.referenced_pages
        self.pagetable.referenced_pages[self.phash] = self
        self.prev_hash = None
        self.kv_position = 0


class Sequence:

    def __init__(self, ids: torch.Tensor, seq_ids: torch.Tensor):
        self.input_ids = SeqTensor.from_tensor(ids, seq_dim = -1)
        self.sequence_ids = SeqTensor.from_tensor(seq_ids, seq_dim = -1)
        self.kv_position = 0
        self.page_hashes = None
        self.max_cached_pages = None
        self.new_unique_pages = 0
        self.allocated_pages = None
        self.block_index_tensor = None
        self.live = True
        self.prefill_complete = False

        # Multimodal token spans
        self.multimodal_mask = ids[0] >= FIRST_MM_EMBEDDING_INDEX

        # MTP carry hidden — last hidden state of the previous prefill chunk, used to seed
        # the prev_hidden shift in update_kv_from_target. None until first prefill chunk runs.
        self.mtp_carry_hidden = None


    def prepare(self, has_prefix_token: bool, max_new_tokens: int):
        self.page_hashes = []
        unique_hashes = set()

        max_len = len(self.sequence_ids) + max_new_tokens
        if has_prefix_token: max_len += 1
        context_pages = (len(self.sequence_ids) - 1) // PAGE_SIZE
        total_pages = (max_len + PAGE_SIZE - 1) // PAGE_SIZE

        r_hash = None
        for i in range(context_pages):
            # TODO: profile/optimize hash function
            page_ids = self.sequence_ids.torch_slice(i * PAGE_SIZE, (i + 1) * PAGE_SIZE)
            assert page_ids.shape[-1] == PAGE_SIZE
            r_hash = tensor_hash_checksum(page_ids, r_hash)
            self.page_hashes.append(r_hash)
            unique_hashes.add(r_hash)

        self.new_unique_pages = total_pages - context_pages
        return unique_hashes, self.new_unique_pages

    def build_block_index_tensor(self):
        self.block_index_tensor = torch.tensor(
            [[page.page_index for page in self.allocated_pages]],
            dtype = torch.int32,
        )

    def allocate_pages(
        self,
        pagetable: PageTable,
        recurrent_cache: None | RecurrentCache,
        trace_request_id: int | str | None = None,
    ):
        if self.max_cached_pages is None:
            page_hashes = self.page_hashes
        else:
            page_hashes = self.page_hashes[:self.max_cached_pages]
        new_unique_pages = self.new_unique_pages + len(self.page_hashes) - len(page_hashes)

        # If recurrent model, find logest recurrent prefix
        recurrent_pages = None
        if recurrent_cache is not None:
            recurrent_pages = []
            for pi, ph in enumerate(page_hashes):
                rs = recurrent_cache.get(ph)
                if rs:
                    recurrent_pages.append(pi)

        # Allocate pages in KV cache, limit prefix caching to available recurrent states
        self.allocated_pages, self.kv_position, cached_pages, non_sequential_pages = \
            pagetable.allocate_pages(
                page_hashes,
                new_unique_pages,
                recurrent_pages,
                trace_request_id=trace_request_id,
            )

        # Prepare block index
        self.build_block_index_tensor()

        # If recurrent model, grab cached state for prefix length
        stashed_recurrent_state = None
        if recurrent_cache is not None:
            if cached_pages > 0:
                stashed_recurrent_state = recurrent_cache.get_stashed(page_hashes[cached_pages - 1])
                assert stashed_recurrent_state is not None, "Failed to get cached recurrent state"

        return len(self.allocated_pages), cached_pages, non_sequential_pages, stashed_recurrent_state


class PageTable:

    def __init__(
        self,
        generator: Generator,
        cache: Cache
    ):
        """
        Manage the physical cache pages backing prompt and generation state.

        Completed pages are keyed by a chained hash of their token contents and previous page hash, forming an
        implicit prefix tree: sequences with the same prefix resolve to the same chain of CachePage objects and can
        share K/V storage during batched inference. Hash collisions are deliberately treated as impossible in
        practice for this purpose; checking full token contents on every lookup would cost more than the vanishing
        collision risk justifies. When a page becomes unreferenced after inference it remains indexed by its hash,
        so later jobs can revive it for prompt-cache reuse until eviction or defragmentation overwrites it. Current
        eviction is based on page age/access order, which keeps the bookkeeping simple but is the main place to
        improve if future work needs a higher cache hit ratio.
        """
        self.generator = generator
        self.cache = cache
        self.max_pages = cache.max_num_tokens // PAGE_SIZE
        self.trace = PageTableTrace.from_env(self.max_pages)
        self.host_page_store: HostPageStore | None = None
        self.last_host_admission = None

        self.access_serial = self.max_pages
        self.referenced_pages = {}
        self.unreferenced_pages = {}
        self.all_pages = []
        self.reset_page_table()
        self.last_defrag_serial = self.max_pages


    def reset_page_table(self):
        """
        Reset the page table.
        """
        if self.host_page_store is not None:
            self.host_page_store.clear()
        if self.trace is not None:
            self.trace.reset()
        self.referenced_pages = {}
        self.unreferenced_pages = {}
        self.all_pages = []
        for idx in range(self.max_pages):
            h = _randomhash()
            cp = CachePage(
                pagetable = self,
                page_index = idx,
                phash = h,
                phash_revert = h,
                prev_hash = None,
                prev_hash_revert = None,
                sequence = torch.empty((1, PAGE_SIZE), dtype = torch.long),
                ref_count = 0,
                access_serial = idx,
                access_serial_revert = idx,
                kv_position = 0,
                kv_position_revert = 0,
                can_revert = False,
                new_page_index = 0,
                children = [],
                longest_chain = 1,
            )
            self.all_pages.append(cp)
            self.unreferenced_pages[h] = cp
        self.access_serial = self.max_pages
        self.last_defrag_serial = self.access_serial


    def set_host_page_store(self, store: HostPageStore | None):
        """Install or remove the opt-in background host cache."""
        if self.referenced_pages:
            raise RuntimeError("host page store can only change while no jobs are active")
        if self.host_page_store is not None and self.host_page_store is not store:
            self.host_page_store.close()
        if store is not None and store.cache is not self.cache:
            raise ValueError("host page store belongs to a different cache instance")
        self.host_page_store = store
        self.last_host_admission = None


    def print_page_list(self, short: bool = True):
        for cp in self.all_pages:
            if cp.phash in self.referenced_pages:
                assert cp.ref_count > 0
                ref = str(cp.ref_count) if cp.ref_count < 10 else "+"
            elif cp.phash in self.unreferenced_pages:
                assert cp.ref_count == 0
                ref = "."
            else:
                ref = "#"
            if short: print(ref, end = "")
            else: print(str(cp) + f", ref {ref}")
        print()


    def allocate_pages(
        self,
        page_hashes: list,
        new_unique_pages: int,
        recurrent_pages: list[int] | None,
        trace_request_id: int | str | None = None,
    ):
        """
        Allocate physical cache pages for one sequence.

        Existing full prompt pages are resolved by hash first, reusing referenced pages for shared prefixes or
        unreferenced pages for prompt-cache hits. Missing pages, plus unique pages needed for new generation, are
        taken from the oldest unreferenced pages. For hybrid recurrent/KV models, recurrent_pages marks which
        hashed pages also have stashed recurrent checkpoints; the usable cached prefix is capped to the longest
        page prefix that has both valid K/V pages and the matching recurrent state.
        """
        allocated_pages = []
        available_pages = None
        if self.trace is not None:
            self.trace.begin_admission(
                trace_request_id,
                page_hashes,
                self.referenced_pages,
                self.unreferenced_pages,
            )
        if self.host_page_store is not None:
            return self._allocate_pages_host_l2(
                page_hashes,
                new_unique_pages,
                recurrent_pages,
            )
        self.last_host_admission = None

        # Allocate whole pages
        for lp, h in enumerate(page_hashes):
            self.access_serial += 1

            # Find matching referenced page
            rp = self.referenced_pages.get(h)
            if rp:
                rp.add_ref(self.access_serial)
                allocated_pages.append(rp)

            # If possible, reuse an unreferenced page with matching hash
            else:
                up = self.unreferenced_pages.get(h)
                if up:
                    up.add_ref(self.access_serial)
                    allocated_pages.append(up)

                # No matching pages
                else:

                    # Get list of unreferenced pages in order of oldest to newest
                    if available_pages is None:
                        available_pages = list(self.unreferenced_pages.values())
                        available_pages.sort(key = lambda x: x.access_serial)
                        available_pages = deque(available_pages)
                    else:
                        while available_pages[0].ref_count:
                            available_pages.popleft()

                    # Allocate oldest unreferenced page
                    op = available_pages.popleft()
                    op.add_ref_clear(self.access_serial, h)
                    allocated_pages.append(op)

        # Allocate unique pages
        for npi in range(new_unique_pages):
            self.access_serial += 1

            # Get list of unreferenced pages in order of oldest to newest
            if available_pages is None:
                available_pages = list(self.unreferenced_pages.values())
                available_pages.sort(key = lambda x: x.access_serial)
                available_pages = deque(available_pages)
            else:
                while available_pages[0].ref_count:
                    available_pages.popleft()

            op = available_pages.popleft()
            op.add_ref_unique(self.access_serial)
            allocated_pages.append(op)

        # List prefilled pages
        cached_pages = 0
        for page in allocated_pages:
            if page.kv_position == PAGE_SIZE:
                cached_pages += 1
            else:
                break

        # If recurrent cache used, roll back to longest prefix, clear subsequent pages
        if recurrent_pages is not None:
            max_recur = 0
            for rp in recurrent_pages:
                if rp < cached_pages:
                    max_recur = rp + 1
            # for cpi in range(max_recur, cached_pages):
            #     allocated_pages[cpi].make_unique()
            cached_pages = max_recur

        # Advance cache over prefilled pages
        kv_position = cached_pages * PAGE_SIZE

        non_sequential_pages = 0
        for page_a, page_b in pairwise(allocated_pages):
            if page_b.page_index != page_a.page_index + 1:
                non_sequential_pages += 1

        return allocated_pages, kv_position, cached_pages, non_sequential_pages


    def _allocate_pages_host_l2(
        self,
        page_hashes: list[bytes],
        new_unique_pages: int,
        recurrent_pages: list[int] | None,
    ):
        """Plan, reserve and restore one request atomically across all cache devices."""
        store = self.host_page_store
        assert store is not None

        plans = []
        continuous_prefix = True
        prefix_pages = 0
        prefix_l1_pages = 0
        prefix_l2_pages = 0
        for phash in page_hashes:
            page = self.referenced_pages.get(phash)
            if page is None:
                page = self.unreferenced_pages.get(phash)
            if page is not None:
                status = "l1" if continuous_prefix else "l1_after_gap"
                if continuous_prefix:
                    prefix_pages += 1
                    prefix_l1_pages += 1
            elif continuous_prefix and store.contains(phash):
                status = "l2"
                prefix_pages += 1
                prefix_l2_pages += 1
            else:
                status = "cold"
                continuous_prefix = False
            plans.append([phash, status, page, None])

        l1_unreferenced = {
            id(page)
            for _, status, page, _ in plans
            if status.startswith("l1") and page.ref_count == 0
        }
        destination_count = (
            sum(status in {"l2", "cold"} for _, status, _, _ in plans)
            + new_unique_pages
        )
        unreferenced_required = len(l1_unreferenced) + destination_count
        self.last_host_admission = {
            "preflight_l1_pages": sum(status.startswith("l1") for _, status, _, _ in plans),
            "preflight_l2_pages": sum(status == "l2" for _, status, _, _ in plans),
            "preflight_cold_pages": sum(status == "cold" for _, status, _, _ in plans),
            "l1_prefix_pages": prefix_l1_pages,
            "l2_prefix_pages": prefix_l2_pages,
            "reusable_prefix_pages": prefix_pages,
            "cold_prompt_pages": len(page_hashes) - prefix_pages,
            "destination_pages": destination_count,
            "unique_pages": new_unique_pages,
            "requested_suffix_output_pages": new_unique_pages,
            "reserved_suffix_output_pages": 0,
            "reserved_destination_pages": 0,
            "reservation_failed": False,
            "restore_attempted": False,
            "restore_succeeded": False,
            "restore_error": None,
            "restored_pages": 0,
            "spilled_pages": 0,
            "spill_wall_seconds": 0.0,
            "spill_cancelled_pages": 0,
            "restore_wall_seconds": 0.0,
        }
        if unreferenced_required > len(self.unreferenced_pages):
            self.last_host_admission["reservation_failed"] = True
            raise PageReservationError(
                f"request requires {unreferenced_required} unreferenced pages, "
                f"only {len(self.unreferenced_pages)} are available"
            )

        l2_hashes = [phash for phash, status, _, _ in plans if status == "l2"]
        acquired = store.acquire(l2_hashes) if l2_hashes else True
        if not acquired:
            for plan in plans:
                if plan[1] == "l2":
                    plan[1] = "cold"
            reusable_pages = 0
            reusable_l1_pages = 0
            for _, status, _, _ in plans:
                if status != "l1":
                    break
                reusable_pages += 1
                reusable_l1_pages += 1
            self.last_host_admission["l1_prefix_pages"] = reusable_l1_pages
            self.last_host_admission["l2_prefix_pages"] = 0
            self.last_host_admission["reusable_prefix_pages"] = reusable_pages
            self.last_host_admission["cold_prompt_pages"] = len(page_hashes) - reusable_pages
            l2_hashes = []

        for plan in plans:
            self.access_serial += 1
            plan[3] = self.access_serial
        unique_serials = []
        for _ in range(new_unique_pages):
            self.access_serial += 1
            unique_serials.append(self.access_serial)

        # Pin every L1 page before victim selection. This includes later pages
        # after an ancestor gap, preserving the GPU-only allocator's overwrite
        # behavior without allowing an earlier restore to chase them from L1.
        for _, status, page, serial in plans:
            if status.startswith("l1"):
                page.add_ref(serial)

        available_pages = sorted(
            self.unreferenced_pages.values(),
            key=lambda page: page.access_serial,
        )
        destinations, cancelled, spill_wait = store.prepare_gpu_reuse(
            available_pages,
            destination_count,
        )
        self.last_host_admission["spill_cancelled_pages"] = cancelled
        self.last_host_admission["spill_wall_seconds"] = spill_wait
        self.last_host_admission["reserved_destination_pages"] = len(destinations)
        self.last_host_admission["reserved_suffix_output_pages"] = new_unique_pages

        destination_iter = iter(destinations)
        allocated_pages = []
        l2_destinations = []
        for phash, status, page, serial in plans:
            if status.startswith("l1"):
                allocated_pages.append(page)
                continue
            destination = next(destination_iter)
            destination.add_ref_clear(serial, phash)
            allocated_pages.append(destination)
            if status == "l2":
                l2_destinations.append(destination)

        for serial in unique_serials:
            destination = next(destination_iter)
            destination.add_ref_unique(serial)
            allocated_pages.append(destination)

        restore_failed = False
        if l2_hashes:
            self.last_host_admission["restore_attempted"] = True
            restore_started = time.perf_counter()
            try:
                records = store.restore_pages(
                    l2_hashes,
                    [page.page_index for page in l2_destinations],
                )
                for phash, destination, record in zip(l2_hashes, l2_destinations, records):
                    if tensor_hash_checksum(record.sequence, record.prev_hash) != phash:
                        raise RuntimeError("restored page token/hash verification failed")
                    destination.sequence.copy_(record.sequence)
                    destination.prev_hash = record.prev_hash
                    destination.kv_position = PAGE_SIZE
                self.last_host_admission["restore_succeeded"] = True
                self.last_host_admission["restored_pages"] = len(l2_destinations)
            except Exception as exc:
                restore_failed = True
                self.last_host_admission["restore_error"] = repr(exc)
                for destination in l2_destinations:
                    destination.sequence.zero_()
                    destination.prev_hash = None
                    destination.kv_position = 0
            finally:
                self.last_host_admission["restore_wall_seconds"] = \
                    time.perf_counter() - restore_started
                store.release(l2_hashes)
            if restore_failed:
                store.drop_pages(l2_hashes)

        cached_pages = 0
        for page in allocated_pages:
            if page.kv_position != PAGE_SIZE:
                break
            cached_pages += 1

        # The module-global GLM indexer workspace belongs to the previously
        # active sequence. Rehydrate it from the canonical paged sidecar on the
        # first forward for every host-enabled cached prefix, including a pure
        # GPU-L1 hit after another resident request ran in between.
        if cached_pages:
            restore_hook = getattr(
                getattr(self.generator, "model", None),
                "on_cache_pages_restored",
                None,
            )
            if restore_hook is not None:
                restore_hook(
                    id(self.cache),
                    tuple(page.page_index for page in allocated_pages[:cached_pages]),
                    tuple(range(0, cached_pages * PAGE_SIZE, PAGE_SIZE)),
                )

        if recurrent_pages is not None:
            max_recur = 0
            for recurrent_page in recurrent_pages:
                if recurrent_page < cached_pages:
                    max_recur = recurrent_page + 1
            cached_pages = max_recur

        kv_position = cached_pages * PAGE_SIZE
        non_sequential_pages = sum(
            page_b.page_index != page_a.page_index + 1
            for page_a, page_b in pairwise(allocated_pages)
        )
        return allocated_pages, kv_position, cached_pages, non_sequential_pages


    def deallocate_pages(self, allocated_pages: list):
        released = []
        for page in allocated_pages:
            was_referenced = page.ref_count > 0
            page.sub_ref()
            if was_referenced and page.ref_count == 0:
                released.append(page)
        if self.host_page_store is not None and released:
            self.host_page_store.queue_pages(released)


    def num_unreferenced_pages(self):
        return len(self.unreferenced_pages)


    def validate_pagetable(self, active_jobs):

        def p_assert(exp):
            # assert exp
            if not exp:
                xx = 0

        # Check page collections
        ids = set()
        for p in self.referenced_pages.values():
            p_assert(p.ref_count > 0)
            ids.add(id(p))
        for p in self.unreferenced_pages.values():
            p_assert(p.ref_count == 0)
            ids.add(id(p))
        p_assert(len(ids) == self.max_pages)
        p_assert(len(self.all_pages) == self.max_pages)

        # Check job reference counts
        refcounts = [0] * self.max_pages
        for job in active_jobs:
            for seq in job.sequences:
                for page in seq.allocated_pages:
                    refcounts[page.page_index] += 1

        for page in self.all_pages:
            p_assert(page.ref_count == refcounts[page.page_index])

        # Check that all hashes are unique
        hashes = set()
        for page in self.all_pages:
            p_assert(page.phash not in hashes)
            hashes.add(page.phash)
        p_assert(len(hashes) == self.max_pages)

        # Check individual hashes
        for page in self.all_pages:
            if page.kv_position == PAGE_SIZE and page.phash[:8] != b'\x00\x00\x00\x00\x00\x00\x00\x00':
                h = tensor_hash_checksum(page.sequence, page.prev_hash)
                p_assert(page.phash == h)

        # Check job sequences
        for job in active_jobs:
            for seq in job.sequences:
                k, j = 0, 0
                while j < seq.kv_position:
                    i, j = j, min(j + PAGE_SIZE, seq.kv_position)
                    jobt = seq.sequence_ids.torch()[:, i : j]
                    paget = seq.allocated_pages[k].sequence[:, 0 : j - i]
                    p_assert(torch.equal(jobt, paget))
                    k += 1


    def defrag(self, debug = False):

        if not self.generator.enable_defrag:
            return

        # Defragment once job queue is empty and all pages have been touched at least once
        if self.access_serial < self.last_defrag_serial + self.max_pages * 8:
            return
        self.last_defrag_serial = self.access_serial

        assert not self.referenced_pages

        # GPU page rotations cannot race a D2H read from the old physical
        # index. Queued copies are optional and cancelled; already-issued
        # copies drain before the defragmenter mutates cache tensors.
        if self.host_page_store is not None:
            self.host_page_store.cancel_and_drain()

        if debug:
            torch.cuda.synchronize()
            time_begin = time.time()

        # Build page index
        page_index = {}
        def build_page_index():
            nonlocal page_index
            page_index = {}
            for page in self.all_pages:
                page_index[page.phash] = page
                page.children = []
                page.longest_chain = 1
        build_page_index()

        # Find cached sequences that can be recovered
        root_pages = []
        def build_root_pages():
            nonlocal root_pages
            root_pages = []
            for page in self.all_pages:
                if page.prev_hash is None:
                    root_pages.append(page)
                else:
                    parent = page_index.get(page.prev_hash)
                    if parent is not None:
                        parent.children.append(page)
        build_root_pages()

        # Measure recoverable sequence length
        def measure(p):
            p.longest_chain = 1
            if p.children:
                p.longest_chain += max([measure(pc) for pc in p.children])
            return p.longest_chain

        def measure_iterative(root):
            stack = [(root, False)]
            while stack:
                node, visited = stack.pop()
                if not visited:
                    stack.append((node, True))
                    for child in node.children:
                        stack.append((child, False))
                else:
                    if node.children:
                        node.longest_chain = 1 + max(child.longest_chain for child in node.children)
                    else:
                        node.longest_chain = 1
            return root.longest_chain

        for page in root_pages:
            measure_iterative(page)

        # Recursively sort branches by length
        def sort_seq(p):
            if len(p.children) > 1:
                p.children = sorted(p.children, key = lambda x: x.longest_chain, reverse = True)
            for pc in p.children:
                sort_seq(pc)

        def sort_seq_iterative(root):
            stack = [root]
            while stack:
                node = stack.pop()
                if len(node.children) > 1:
                    node.children = sorted(node.children, key = lambda x: x.longest_chain, reverse = True)
                stack.extend(node.children)

        for page in root_pages:
            sort_seq_iterative(page)

        # Process roots in order of increasing age
        root_pages = sorted(root_pages, key = lambda x: x.access_serial)

        # Maintain the longest sequence for each tree and create new root nodes from trimmed branches
        index = 0
        while index < len(root_pages):
            page = root_pages[index]
            while page.children:
                root_pages += page.children[1:]
                page.children = page.children[:1]
                page = page.children[0]
            index += 1

        # Reorder partial sequences into the longest possible contiguous strings
        new_page_index = 0
        shift_counts = defaultdict(int)
        non_orphaned_pages = []
        orphans = page_index
        for page in root_pages:
            while True:
                non_orphaned_pages.append(page)
                del orphans[page.phash]
                page.new_page_index = new_page_index
                shift = page.new_page_index - page.page_index
                shift_counts[shift] += 1
                new_page_index += 1
                if not page.children:
                    break
                page = page.children[0]

        # Move orphans to end of cache, ordered by last access
        if orphans:
            orphans = list(orphans.values())
            orphans = sorted(orphans, key = lambda x: x.page_index)
            access_serials = [page.access_serial for page in orphans]
            access_serials = sorted(access_serials)
            for page, access_serial in zip(orphans, access_serials):
                page.access_serial = access_serial
                page.new_page_index = new_page_index
                shift = page.new_page_index - page.page_index
                shift_counts[shift] += 1
                new_page_index += 1

        assert new_page_index == self.max_pages

        # Adjust overall shift to minimize page copies
        shift_adjust = max(shift_counts, key = shift_counts.get)

        # Order of operations
        if debug:
            print("Page shifts")

        defrag_map = {}
        for page in self.all_pages:
            page.new_page_index = (page.new_page_index - shift_adjust + self.max_pages) % self.max_pages
            if page.page_index != page.new_page_index:
                defrag_map[page.new_page_index] = page.page_index
                if debug:
                    print(f"{page.new_page_index:2} ← {page.page_index:2}")

        # Don't bother if less than 10% of cache is fragmented
        if len(defrag_map) <= max(self.max_pages // 10, 2):
            return

        # Find page rotations
        if debug:
            print("Page rotations")

        all_rotations = []
        while defrag_map:

            # Get first dst,src pair in new loop
            dst = next(iter(defrag_map))
            src = defrag_map[dst]
            del defrag_map[dst]
            rotation = [dst, src]

            # Walk around loop
            while True:
                if src == rotation[0]:
                    rotation = [-1, src] + rotation[:-1] + [-1]
                    all_rotations += rotation
                    break
                dst = src
                src = defrag_map[dst]
                del defrag_map[dst]
                rotation += [dst, src]

            if debug:
                print(" ← ".join([".."] + [f"{rotation[i + 1]:2}" for i in range(0, len(rotation) - 2, 2)] + [".."]))

        # Rotate pages
        all_rotations_cpu = torch.tensor(all_rotations, dtype = torch.int)
        @lru_cache
        def get_all_rotations(device):
            nonlocal all_rotations_cpu
            return all_rotations_cpu.to(device)

        @lru_cache
        def get_buffer(shape, device, dtype):
            return torch.empty(shape, device = device, dtype = dtype)

        if self.generator.model.loaded_tp:
            self.generator.model.tp_rotate_cache_pages(id(self.cache), all_rotations_cpu)
        else:
            cache_tensors = self.cache.get_all_tensors()
            for cache in cache_tensors:
                buffer = get_buffer(cache[0].shape, cache.device, cache.dtype)
                all_rotations = get_all_rotations(cache.device)
                ext.cache_rotate(cache, all_rotations, buffer)

        # Write new page indices
        for page in self.all_pages:
            page.page_index = page.new_page_index

        # Debug stuff
        if debug:
            build_page_index()
            build_root_pages()

            def dbg_walk(l, p):
                nonlocal walks
                l = l + [p]
                if not p.children:
                    walks.append(l)
                else:
                    for p in p.children:
                        dbg_walk(l, p)

            print("Cache seqs")
            for page in root_pages:
                walks = []
                dbg_walk([], page)
                for pp in walks:
                    print(" → ".join([f"{p.page_index:2}" for p in pp]))

            torch.cuda.synchronize()
            elapsed = time.time() - time_begin
            print(f"Defrag latency: {elapsed:.5f} s")
