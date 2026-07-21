from __future__ import annotations
import multiprocessing
from multiprocessing import Process, Pipe
from multiprocessing.reduction import ForkingPickler
from ..util import find_free_port
from .model_tp_alloc import TPAllocator, apply_tp_placement_overrides, detect_moe_pairs
import os
from typing import Callable
from ..util.memory import touch_device_measure_vram
from ..util.progress import ProgressBar
from .config import Config
from ..util.misc import Cleanupper
from .model_tp_fn import *
from .model_tp_fn import _import_result
import uuid
from ..util import log_tp, global_t0
from ..tokenizer.mm_embedding import send_embeddings

cleanupper = Cleanupper()
DISPATCH_TIMEOUT = 20


def _debug_cuda_tensor_paths(obj, path="root", seen=None):
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return []
    seen.add(obj_id)
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            return [f"{path}: shape={tuple(obj.shape)} dtype={obj.dtype} device={obj.device}"]
        return []
    if isinstance(obj, dict):
        out = []
        for key, value in obj.items():
            out.extend(_debug_cuda_tensor_paths(value, f"{path}.{key!r}", seen))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for idx, value in enumerate(obj):
            out.extend(_debug_cuda_tensor_paths(value, f"{path}[{idx}]", seen))
        return out
    return []


def _maybe_log_cuda_tensor_payload(fn, args):
    if os.environ.get("EXL_TP_DEBUG_CUDA_IPC") != "1":
        return
    paths = _debug_cuda_tensor_paths(args, "args")
    if paths:
        print(f"[tp-debug] CUDA tensors in dispatch payload for {getattr(fn, '__name__', fn)}:", flush=True)
        for line in paths[:64]:
            print(f"[tp-debug]   {line}", flush=True)
        if len(paths) > 64:
            print(f"[tp-debug]   ... {len(paths) - 64} more", flush=True)

class Model_TPMixin:

    def __init__(self):
        self.mp_children = []
        self.mp_parent_conn = []
        self.mp_child_conn = []
        self.loaded_tp = False
        self.tp_output_device = None
        self.tp_producer = None
        self.tp_backend = None
        # pseudo_output=True (default, validated fast path): the segment output device runs in-process as a
        # PseudoParentConn. pseudo_output=False: the output device is a real spawned worker whose CUDA result
        # tensors come back over a dedicated return channel. Multiple concurrent TP segments require the latter.
        self.pseudo_output = True
        self.return_consumers: dict = {}
        # Devices whose per-forward None acks are still in flight (see forward_tp), and a strong
        # reference to the dispatched args for that pass: pickling CPU tensors (e.g. exported
        # recurrent-state handles) moves their storages into torch shared-memory segments that
        # only live as long as the sender-side objects, and the children may not have read the
        # command yet when forward_tp returns
        self.tp_pending_acks = []
        self.tp_pending_refs = None

    def create_tp_context(self, tp_backend: str, pseudo_output: bool = True):
        """
        Create the tensor-parallel worker context.

        TP runs one Python process per participating CUDA device so each worker can own its CUDA context, loaded
        module shards and cache tensors independently. A final CPU worker slot uses device -1 for backend helper
        work such as native CPU-based reductions. All workers receive the same backend description and
        shared-memory producer metadata, allowing large tensors and collectives to move through shared memory
        instead of being pickled over pipes.

        The output device is the TP "master". When ``pseudo_output`` is True (the validated single-TP fast path)
        it runs synchronously in the main process through PseudoParentConn; _load_tp() keeps that device last in
        active_devices so fan-out dispatch reaches spawned workers before invoking the blocking pseudo-worker.
        When ``pseudo_output`` is False the output device is a real spawned worker process, and its CUDA result
        tensors return to the main process over a dedicated shared-memory return channel. This is what allows
        multiple disjoint TP segments to coexist: the main process then holds no process-group rank at all.
        """
        log_tp(None, "Creating TP context")
        self.pseudo_output = pseudo_output

        # Must use spawn method to avoid CUDA errors. Docs say this should always be set by __main__ but seems
        # to work okay here
        multiprocessing.set_start_method("spawn", force = True)
        torch.multiprocessing.set_sharing_strategy("file_system")

        # Backend args
        self.tp_backend = tp_backend
        master_addr = os.environ.get("EXLLAMA_MASTER_ADDR", "127.0.0.1")
        master_port = os.environ.get("EXLLAMA_MASTER_PORT", find_free_port())
        match tp_backend:
            case "nccl" | "b12x_oneshot":
                # Master address and port for the process group. The b12x one-shot backend still uses an NCCL
                # process group for rank setup, IPC metadata exchange, broadcast/gather, and subgroup fallbacks.
                backend_args = {
                    "type": tp_backend,
                    "init_method": f"tcp://{master_addr}:{master_port}",
                    "uuid": uuid.uuid4().hex,
                }
            case "native":
                backend_args = {
                    "type": tp_backend,
                    "init_method": f"tcp://{master_addr}:{master_port}",
                    "uuid": uuid.uuid4().hex,
                }
            case _:
                raise ValueError(f"Unkwown backend type: {tp_backend}")

        # Spawn child processes, each running the mp_model_worker function
        num_devices = max(self.active_devices) + 1
        assert not self.mp_children
        assert not self.mp_parent_conn
        assert not self.mp_child_conn
        self.mp_children: list = [None] * (num_devices + 1)
        self.mp_parent_conn: list = [None] * (num_devices + 1)
        self.mp_child_conn: list = [None] * (num_devices + 1)
        # Transfer arena for dispatching per-forward inputs (token embeddings / boundary hidden states) to workers.
        # Sized for long-context prefill: a 4096-token bf16 boundary hidden ([4096, ~6144]) is ~50 MB, so 64 MB
        # overflowed and triggered the CUDA-IPC share_memory_() fallback (blocked by pidfd_getfd in this env).
        self.tp_producer = SMProducer(buffer_size = 256 * 1024**2)
        self.return_consumers = {}

        for rank, device in enumerate(self.active_devices + [-1]):
            log_tp(None, f"Spawning child process: {device}")
            if self.tp_output_device == device and self.pseudo_output:
                # Pseudo-worker fast path: output device runs synchronously in the main process.
                self.mp_parent_conn[device] = PseudoParentConn(
                    device,
                    self.active_devices,
                    self.tp_output_device,
                    backend_args,
                    self.tp_producer,
                    global_t0
                )
                self.mp_child_conn[device] = PseudoChildConn()
                self.mp_children[device] = PseudoChild()
            else:
                # Real spawned worker: all non-output devices, plus the output device when pseudo_output=False.
                self.mp_parent_conn[device], self.mp_child_conn[device] = Pipe()
                self.mp_children[device] = Process(
                    target = mp_model_worker, args = (
                        self.mp_child_conn[device],
                        device,
                        self.active_devices,
                        self.tp_output_device,
                        backend_args,
                        self.tp_producer.export(),
                        global_t0
                    )
                )
                self.mp_children[device].start()

        # When the output device is a real worker, wait for it to publish its return-channel arena, then open the
        # matching consumer. This is a one-time per-segment handshake that also waits for the worker to finish
        # process-group initialization before any dispatch begins.
        if not self.pseudo_output:
            log_tp(self.tp_output_device, "Waiting for output worker return_init")
            msg = self.mp_parent_conn[self.tp_output_device].recv()
            assert isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "return_init", \
                f"Expected ('return_init', export) from output worker, got {msg!r}"
            self.return_consumers[self.tp_output_device] = SMConsumer(
                msg[1], device = self.tp_output_device, pin_memory = True
            )
            log_tp(self.tp_output_device, "Return consumer ready")

        # Install exit hook to avoid child processes hanging if main process exits before unloading model
        cleanupper.register_atexit(self.destroy_tp_context)

        log_tp(None, "TP context created")


    def destroy_tp_context(self):
        """
        Destroy child processes (when unloading TP model or atexit)
        """
        # Idempotent: an atexit/weakref hook can fire after the segmented loader has already cleared the
        # singleton (tp_output_device=None, empty mp_*). In that state there is nothing to tear down.
        if not self.mp_parent_conn or self.tp_output_device is None:
            return
        log_tp(None, "Destroying TP context")
        pseudo = self.pseudo_output
        output_dev = self.tp_output_device

        # Collect any deferred forward acks so quit commands aren't interleaved with stale results
        try:
            self.tp_drain_acks()
        except Exception:
            log_tp(None, "Exception draining deferred acks during destroy")

        # Send quit to all real spawned workers. Only the in-process pseudo output worker (pseudo_output=True)
        # is skipped here, because it is torn down directly below.
        for device, (parent_conn, child) in \
                zip(list(range(len(self.mp_parent_conn))) + [-1], zip(self.mp_parent_conn, self.mp_children)):
            if child is None:
                continue
            if pseudo and device == output_dev:
                continue
            if child.is_alive():
                try:
                    log_tp(device, f"Closing backend, device {device}")
                    parent_conn.send("quit")
                except Exception:
                    log_tp(device, f"Exception while closing backend, device {device}")
                    pass

        # Tear down the in-process pseudo output worker last (it blocks the main process). Only when pseudo_output.
        if pseudo and output_dev is not None and self.mp_parent_conn[output_dev] is not None:
            self.mp_parent_conn[output_dev].quit()

        # Join child processes (terminate if hung), close connections
        for device, (parent_conn, child_conn, child) in \
            enumerate(zip(self.mp_parent_conn, self.mp_child_conn, self.mp_children)):
            if child is None:
                continue
            if pseudo and device == output_dev:
                continue
            log_tp(None, f"Attempting to destroy child, device {device}")
            child.join(timeout = 2)
            if child.is_alive():
                log_tp(None, f"Terminating child, device {device}")
                child.terminate()
            child_conn.close()
            parent_conn.close()
            log_tp(None, f"Closed connections, device {device}")

        self.mp_children = []
        self.mp_parent_conn = []
        self.mp_child_conn = []

        # Close the return consumer owned by a real output worker (only exists when not pseudo_output).
        rc = self.return_consumers.pop(output_dev, None)
        if rc is not None:
            rc.close()

        self.tp_producer.close()
        self.tp_producer = None

        # Unregister exit hook
        cleanupper.unregister_atexit(self.destroy_tp_context)
        log_tp(None, "Destroyed TP context")


    def _recv_output_result(self, device, msg):
        """
        Reconstruct a result that arrived from the real spawned output worker over its return channel.

        ``msg`` is the ("result", descriptor) tuple sent by mp_model_worker. CUDA tensors are materialized onto
        the segment output device via the segment's return SMConsumer.
        """
        assert isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "result", \
            f"Expected ('result', descriptor) from output worker, got {msg!r}"
        return _import_result(self.return_consumers[device], msg[1])

    def tp_drain_acks(self):
        """
        Collect deferred per-forward acks from child workers before touching the pipes or the shared
        input arena again. forward_tp/prefill_tp leave the child ranks' end-of-pass None results in
        flight so the main process can launch sampling work on the output device while the children
        finish their module walks; the acks must be in before the next dispatch reuses the pipes and
        before prepare_inputs_for_tp resets the arena the stragglers may still be reading from.
        Child exceptions from the deferred pass surface here.
        """
        pending, self.tp_pending_acks = self.tp_pending_acks, []
        for device in pending:
            r = self.tp_worker_result(device)
            assert r is None, "TP logic error"
        # All children have consumed the deferred pass's command; shared storages may be released
        self.tp_pending_refs = None


    def tp_worker_dispatch_single(self, device, fn, args):
        """
        Dispatch single function call to child and get return value
        """
        self.tp_drain_acks()
        conn = self.mp_parent_conn[device]
        _maybe_log_cuda_tensor_payload(fn, args)
        conn.send((fn, args))
        if conn.poll(DISPATCH_TIMEOUT):
            result = conn.recv()
        else:
            raise TimeoutError("Timed out waiting for worker")
        if isinstance(result, Exception):
            raise result
        # A real spawned output worker routes CUDA result tensors back through the return arena.
        if device == self.tp_output_device and not self.pseudo_output:
            return self._recv_output_result(device, result)
        return result


    def tp_worker_dispatch(self, device, fn, args):
        """
        Dispatch function call to child
        """
        self.tp_drain_acks()
        conn = self.mp_parent_conn[device]
        _maybe_log_cuda_tensor_payload(fn, args)
        conn.send((fn, args))


    def tp_worker_result(self, device):
        """
        Await and return result from child function, and propagate any exceptions to main process
        """
        conn = self.mp_parent_conn[device]
        if conn.poll(DISPATCH_TIMEOUT):
            result = conn.recv()
        else:
            raise TimeoutError("Timed out waiting for worker")
        if isinstance(result, Exception):
            raise result
        # A real spawned output worker routes CUDA result tensors back through the return arena.
        if device == self.tp_output_device and not self.pseudo_output:
            return self._recv_output_result(device, result)
        return result


    def tp_worker_dispatch_multi(self, active_devices: list[int], fn, args, dev_args: list | None = None):
        """
        Dispatch one function call to multiple workers without waiting for results.

        args are shared across devices; dev_args, when provided, supplies per-device argument suffixes matched by
        active_devices order. Callers normally pass self.active_devices, whose last entry is the in-process output
        device. That ordering matters because dispatching to the pseudo-worker executes the function immediately and
        can block on TP collectives; spawned workers must already have received the same command before that happens.
        """
        self.tp_drain_acks()
        for idx, device in enumerate(active_devices):
            d_args = args
            if dev_args is not None:
                d_args = d_args + dev_args[idx]
            conn = self.mp_parent_conn[device]
            _maybe_log_cuda_tensor_payload(fn, d_args)
            conn.send((fn, d_args))


    def tp_worker_wait_multi(self, active_devices: list[int]):
        """
        Wait for a previously dispatched multi-worker call and return results in device order.

        With the standard self.active_devices ordering this waits on child-process results before the in-process
        output device result. This mirrors dispatch order and avoids treating the synchronous pseudo-worker as an
        early rendezvous point while child workers are still undispatched or unread.
        """
        r = []
        for device in active_devices:
            r.append(self.tp_worker_result(device))
        return r


    def tp_worker_dispatch_wait_multi(self, active_devices: list[int], fn, args, dev_args: list | None = None):
        """
        Dispatch a function to multiple workers and wait for all corresponding results.

        For TP-wide calls, pass devices in self.active_devices order so the output-device pseudo-worker remains
        last for both dispatch and result collection.
        """
        self.tp_worker_dispatch_multi(active_devices, fn, args, dev_args)
        return self.tp_worker_wait_multi(active_devices)


    def tp_cache_page_copy(self, cache_id: int, from_page: int, to_page: int, num_tokens: int):
        # active_devices is ordered with the output-device pseudo-worker last, so all spawned workers receive the
        # copy command before the main process enters the synchronous pseudo-worker call.
        for device in self.active_devices:
            self.tp_worker_dispatch(device, mp_cache_page_copy, (
                cache_id,
                from_page,
                to_page,
                num_tokens
            ))
        for device in self.active_devices:
            self.tp_worker_result(device)


    def tp_dispatch_all(self, func, args):
        """
        Run the same worker function on every active TP device and require all workers to complete.

        self.active_devices keeps the output device last. Since that device is executed synchronously in the main
        process, this order gives child workers a chance to enter any collective/barrier before the main process
        does.
        """
        for device in self.active_devices:
            self.tp_worker_dispatch(device, func, args)
        for device in self.active_devices:
            self.tp_worker_result(device)


    def tp_dispatch_master(self, func, args):
        """
        Run a worker function only on the TP output device and return its result.
        """
        self.tp_worker_dispatch(self.tp_output_device, func, args)
        r = self.tp_worker_result(self.tp_output_device)
        return r


    def tp_dispatch_lm_head_argmax(self, args):
        """
        Compute argmax over a tensor-parallel sharded LM head.

        Each device that owns a non-empty LM-head slice computes local maximum values and vocabulary indices for
        its shard. The partial maxima are gathered to the output device, where the final winner is selected and the
        global token index is returned.

        Dispatch follows self.active_devices order so the output-device pseudo-worker, if participating, runs after
        the spawned workers have been sent their local argmax command.
        """
        ad = {}
        for device in self.active_devices:
            a, b, _ = self.plan[device]["lm_head"]
            if b > a:
                ad[device] = a

        if len(ad) == 1 and self.tp_output_device in ad:
            v, i = self.tp_worker_dispatch_single(
                self.tp_output_device,
                mp_model_forward_lm_head_argmax,
                args + (ad[self.tp_output_device], None, None)
            )
            return i

        gd = sorted(set(ad.keys()) | {self.tp_output_device})
        ldims = [1 if d in ad else 0 for d in gd]

        dispatched = []
        for device in self.active_devices:
            if device in gd:
                self.tp_worker_dispatch(
                    device,
                    mp_model_forward_lm_head_argmax,
                    args + (ad.get(device, -1), gd, ldims)
                )
                dispatched.append(device)

        results = []
        for device in dispatched:
            r = self.tp_worker_result(device)
            if r is not None:
                results.append((device, r))

        assert len(results) == 1 and results[0][0] == self.tp_output_device, \
            "TP logic error"

        device = self.tp_output_device
        vals, inds = [], []
        all_vals, all_inds = results[0][1]
        p = 0
        for d, ldim in zip(gd, ldims):
            if d in ad:
                vals.append(all_vals[..., p].to(device))
                inds.append(all_inds[..., p].to(device))
            p += ldim
        vals = torch.stack(vals, dim = -1)
        inds = torch.stack(inds, dim = -1)
        winner = vals.argmax(dim = -1)
        argmax = inds.gather(-1, winner.unsqueeze(-1)).squeeze(-1)
        return argmax


    # def tp_dispatch_lm_head_argmax_old(self, args):
    #     ad = []
    #     for device in self.active_devices:
    #         a, b, _ = self.plan[device]["lm_head"]
    #         if b > a:
    #             self.tp_worker_dispatch(device, mp_model_forward_lm_head_argmax_old, args + (a,))
    #             ad.append(device)
    #     results = []
    #     for device in ad:
    #         r = self.tp_worker_result(device)
    #         results.append((device, r))
    #
    #     device = self.tp_output_device
    #     vals, inds = [], []
    #     for (_, result) in sorted(results):
    #         v, i = result
    #         vals.append(v.to(device))
    #         inds.append(i.to(device))
    #     vals = torch.stack(vals, dim = -1)
    #     inds = torch.stack(inds, dim = -1)
    #     winner = vals.argmax(dim = -1)
    #     argmax = inds.gather(-1, winner.unsqueeze(-1)).squeeze(-1)
    #     return argmax


    def _load_tp(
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
        tp_output_device: torch.device | int | str,
        config: Config,
        modules: list,
        dev_limits: dict | None,
        tp_backend: str,
        verbose: bool,
        tp_options: dict,
        close_stc: bool = True,
        pseudo_output: bool = True,
    ):
        assert use_per_device is None or reserve_per_device is None
        if dev_limits is None: dev_limits = {}

        # Set output device
        if tp_output_device is None:
            tp_output_device = active_devices[0]
        self.tp_output_device = torch.device(tp_output_device).index

        # Move output device to end of active device list. This device is the TP "master": it runs synchronously
        # in the main process via PseudoParentConn when pseudo_output=True, or is a real spawned worker when
        # pseudo_output=False. Keeping it last keeps fan-out dispatch order deterministic so spawned workers
        # receive commands before the (previously synchronous) output rank entered any collective.
        active_devices.remove(self.tp_output_device)
        active_devices.append(self.tp_output_device)

        # Create TP context
        self.active_devices = active_devices
        self.create_tp_context(tp_backend, pseudo_output = pseudo_output)

        # Split model
        num_devices = max(self.active_devices) + 1
        max_mem = [0] * num_devices
        free_total = self.tp_worker_dispatch_wait_multi(self.active_devices, touch_device_measure_vram, ())
        for device, (free, total) in zip(self.active_devices, free_total):
            # print(free / 1024**3)  snip
            if reserve_per_device is not None:
                free -= reserve_per_device[device]
            if use_per_device is not None:
                free = use_per_device[device]
            max_mem[device] = free

        # Define TP split
        components = []
        for m in modules:
            components += m.make_tp_allocation(tp_options)
        allocator = TPAllocator(
            components,
            num_tokens = max_chunk_size,
            output_num_tokens = max_output_size,
            dev_limits = dev_limits,
        )
        allocator.initial_split(max_mem)
        if verbose:
            allocator.print_split()
        self.plan = allocator.compile_tp_plan()
        tp_placement_yaml = tp_options.get("placement_yaml") or os.environ.get("EXL_TP_PLACEMENT_YAML")
        if tp_placement_yaml:
            self.plan = apply_tp_placement_overrides(allocator, self.plan, tp_placement_yaml, active_devices)
        moe_pair_groups = detect_moe_pairs(allocator, self.plan, active_devices)
        if moe_pair_groups:
            self.tp_worker_dispatch_wait_multi(
                self.active_devices, mp_create_moe_pair_groups, (moe_pair_groups,)
            )
        self.tp_worker_dispatch_wait_multi(self.active_devices, mp_set_plan, (self.plan, self.active_devices))

        # Distribution pipeline
        producer = SMProducer()
        # The output device consumes the input producer locally (in-process) only when it is the pseudo-worker;
        # a real spawned output worker (pseudo_output=False) is in a different process and must open the arena by
        # export descriptor like every other worker.
        self.tp_worker_dispatch_wait_multi(
            self.active_devices,
            mp_set_consumer,
            (),
            [(producer,) if (d == tp_output_device and pseudo_output) else (producer.export(),) for d in active_devices]
        )

        # Begin loading modules
        with (ProgressBar(f"Loading (TP)" if progressbar else None, len(modules)) as progress):
            for idx, module in enumerate(modules):
                last_module = module

                if callback_sync: callback_sync(idx, len(modules))
                if generator: yield idx, len(modules)

                # Load module to CPU
                defer = module.can_defer_load()
                if defer:
                    config.stc.begin_deferred_load()
                module.load(torch.device("cpu"))
                if defer:
                    config.stc.end_deferred_load()

                # Do module-specific device/process split
                exported = module.tp_export(self.plan, producer)
                self.tp_worker_dispatch_wait_multi(self.active_devices, mp_model_append, (exported,))
                producer.clear()

                # Release loaded module
                module.unload()

                # Progress and callbacks per fully loaded module
                progress.update(idx + 1)

            # Append final gather layer
            if last_module.caps.get("logits_output"):
                self.tp_worker_dispatch_wait_multi(self.active_devices, mp_model_append_gather, ())

            # Final callback, 100% loaded
            if callback_sync: callback_sync(len(modules), len(modules))
            if generator: yield len(modules), len(modules)

        # Distribution pipeline
        self.tp_worker_dispatch_wait_multi(self.active_devices, mp_close_consumer, ())
        producer.close()

        if close_stc:
            config.stc.close()
        self.loaded_tp = True

        if 'yield' in locals():
            yield


    def unload_tp(self):
        if not self.loaded_tp:
            return
        self.destroy_tp_context()
        self.loaded_tp = False
        self.tp_output_device = None
        cleanupper.unregister_atexit(self.destroy_tp_context)


    def restore_tp_params(self, params: dict, reserve: dict):
        # Read back state the forward pass wrote into the exported recurrent-state handles (the
        # output device's pseudo worker runs in this process, so its mutations are visible), then
        # restore the reserved originals. For the real-output-worker path the readback is a no-op
        # (the handles were not mutated in this process), but restoring the reserved originals is
        # still required so the caller sees the pre-dispatch params dict.
        exported_rs = params.get("recurrent_states")
        params.update(reserve)
        if "recurrent_states" in reserve and exported_rs is not None:
            for exp, orig in zip(exported_rs, reserve["recurrent_states"]):
                if exp is not None and orig is not None and hasattr(orig, "tp_readback"):
                    orig.tp_readback(exp)


    def prepare_inputs_for_tp(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        self.tp_producer.clear()
        reserve = {}
        # Device-local tensor cache entries are only valid in the process that
        # created them. If an LS segment populated params["dev_cache"] before an
        # LS->TP handoff, leaving it in the dispatch payload makes multiprocessing
        # try to pickle nested CUDA tensors via CUDA IPC. Drop it for TP workers;
        # they rebuild their own per-device cache as needed.
        if "dev_cache" in params:
            reserve["dev_cache"] = params.pop("dev_cache")
        # Use ID of Cache object as reference to avoid having to pickle it
        if "cache" in params:
            params["cache"] = id(params["cache"])
        # Share memory of any additional CPU tensors. Everything tensor-shaped must go through
        # the arena: CPU tensors pickled over the pipes become torch shared-memory segments with
        # fragile cross-process lifetimes (the recurrent_slots tensor used to crash GDN models
        # this way once forward acks became deferred)
        for tensor_param in [
            "block_table",
            "cache_seqlens",
            "positions",
            "position_ids",
            "_glm_dsa_topk",
            "recurrent_slots",
            "inv_freq",
        ]:
            p = params.get(tensor_param)
            if p is not None:
                params[tensor_param] = self.tp_producer.send(p)

        p = params.get("indexed_embeddings")
        if p is not None:
            params["indexed_embeddings"] = send_embeddings(self.tp_producer, p)

        # Multi-segment TP can carry GLM side-channel tensors (for example
        # reused DSA top-k selections) across LS->TP boundaries. Avoid CUDA IPC
        # pickling by routing any remaining tensor params through the shared
        # producer as well.
        for key, p in list(params.items()):
            if isinstance(p, torch.Tensor):
                reserve[key] = p
                params[key] = self.tp_producer.send(p)

        p = params.get("recurrent_states")
        if p is not None:
            reserve["recurrent_states"] = params["recurrent_states"]
            params["recurrent_states"] = [(rs.tp_export() if rs is not None else None) for rs in p]

        return self.tp_producer.send(x), reserve


    def prefill_tp(
        self,
        x: torch.Tensor,
        params: dict,
        last_kv_module_idx: int,
        modules: list,
    ):
        self.tp_worker_dispatch(-1, mp_cpu_reduce, ())

        x, reserve = self.prepare_inputs_for_tp(x, params)
        # active_devices order sends work to spawned CUDA workers first and the main-process output device last.
        # mp_model_forward enters backend barriers, so dispatching the synchronous pseudo-worker early would block
        # before the other ranks had even received this forward command. Child ranks all receive the same
        # command, pickled once and sent as raw bytes (Connection.send is dumps + send_bytes, so this is
        # wire-identical) — per-rank pickling of the params dict was part of the dispatch stagger.
        args = (x, params, last_kv_module_idx, True, None)
        msg = ForkingPickler.dumps((mp_model_forward, args))
        for device in self.active_devices:
            if self.pseudo_output and device == self.tp_output_device:
                self.tp_worker_dispatch(device, mp_model_forward, args)
            elif self.pseudo_output:
                self.mp_parent_conn[device].send_bytes(msg)
            else:
                # Real spawned output worker: every device (incl. output) is a real worker; none runs inline.
                self.tp_worker_dispatch(device, mp_model_forward, args)
        if self.pseudo_output:
            # Same deferred-ack scheme as forward_tp: only the inline pseudo-worker's result is
            # consumed here, child acks drain at the next dispatch
            r = self.tp_worker_result(self.tp_output_device)
            assert r is None, "TP logic error"
            self.tp_pending_acks = [d for d in self.active_devices if d != self.tp_output_device]
            self.tp_pending_acks.append(-1)
            # See forward_tp: the exported recurrent-state handles must outlive the deferred acks
            self.tp_pending_refs = (args, params.get("recurrent_states"))
            self.restore_tp_params(params, reserve)
        else:
            for device in self.active_devices:
                r = self.tp_worker_result(device)
                assert r is None, "TP logic error"
            self.tp_worker_result(-1)
            self.restore_tp_params(params, reserve)
        return None


    def forward_tp(
        self,
        x: torch.Tensor,
        params: dict,
        last_kv_module_idx: int,
        modules: list,
        return_hidden: bool = False,
    ):
        self.tp_worker_dispatch(-1, mp_cpu_reduce, ())

        x, reserve = self.prepare_inputs_for_tp(x, params)
        # Keep the output-device pseudo-worker last for the same reason as prefill_tp(): its send() path executes
        # immediately in the main process and may block inside TP collectives until child workers arrive.
        # Shared pre-pickled command bytes for child ranks, as in prefill_tp
        args = (x, params, last_kv_module_idx, False, None, return_hidden)
        msg = ForkingPickler.dumps((mp_model_forward, args))
        for device in self.active_devices:
            if self.pseudo_output and device == self.tp_output_device:
                self.tp_worker_dispatch(device, mp_model_forward, args)
            elif self.pseudo_output:
                self.mp_parent_conn[device].send_bytes(msg)
            else:
                # Real spawned output worker: every device (incl. output) is a real worker; none runs inline.
                self.tp_worker_dispatch(device, mp_model_forward, args)
        if self.pseudo_output:
            # The output-device pseudo-worker ran inline during the dispatch loop above, so its result
            # is already buffered. The child ranks' None acks (and the CPU helper's) are left in flight
            # and drained at the next dispatch, letting the caller queue sampling work on the output
            # device while the child processes finish their module walks
            out = self.tp_worker_result(self.tp_output_device)
            assert out is not None, "TP logic error"
            self.tp_pending_acks = [d for d in self.active_devices if d != self.tp_output_device]
            self.tp_pending_acks.append(-1)
            # Pin the exported recurrent-state handles too: restore_tp_params swaps them out of the
            # params dict in place, so holding args alone would not keep their shared storages alive
            self.tp_pending_refs = (args, params.get("recurrent_states"))
            self.restore_tp_params(params, reserve)
            return out
        else:
            # Real output worker: results come back over the return arena; collect the single non-None result.
            return_tensors = []
            for device in self.active_devices:
                r = self.tp_worker_result(device)
                if r is not None:
                    return_tensors.append(r)
            assert len(return_tensors) == 1, "TP logic error"
            self.tp_worker_result(-1)
            self.restore_tp_params(params, reserve)
            return return_tensors[0]


    def tp_rotate_cache_pages(self, cache_id: int, all_rotations: torch.Tensor):
        all_rotations = self.tp_producer.send(all_rotations)
        self.tp_worker_dispatch_wait_multi(self.active_devices, mp_rotate_cache_pages, (
            cache_id,
            all_rotations
        ))
