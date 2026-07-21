"""Diagnostic: confirm whether the MAIN process can host two NCCL default process groups.

This simulates the multi-TP-segment case where the main process hosts a pseudo-worker
(output device) for each TP segment. Each requires its own NCCL communicator created via
dist.init_process_group (the global default PG).
"""
import torch
import torch.distributed as dist
import multiprocessing as mp
from exllamav3.util import find_free_port


def worker(rank, port, world_size):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method=f"tcp://127.0.0.1:{port}")
    dist.barrier()
    print(f"  spawned worker rank {rank} OK", flush=True)
    dist.destroy_process_group()


def main():
    mp.set_start_method("spawn", force=True)

    # Group 1: main process = rank 0 (output device 0, pseudo-worker)
    p1 = find_free_port()
    w0 = mp.Process(target=worker, args=(1, p1, 2)); w0.start()
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=2,
                            init_method=f"tcp://127.0.0.1:{p1}")
    dist.barrier()
    w0.join()
    print("Group 1 (dev0, rank0) OK", flush=True)

    # Group 2: main process = rank 0 again (output device 2, second pseudo-worker)
    p2 = find_free_port()
    torch.cuda.set_device(2)
    try:
        dist.init_process_group("nccl", rank=0, world_size=1,
                                init_method=f"tcp://127.0.0.1:{p2}")
        print("Group 2 (dev2, rank0) init OK -- multi-TP default PG would work", flush=True)
    except Exception as e:
        print(f"Group 2 (dev2, rank0) FAILED: {type(e).__name__}: {e}", flush=True)
        print("--> MAIN PROCESS CANNOT HOST A SECOND NCCL DEFAULT PROCESS GROUP", flush=True)
        print("--> This is why multiple concurrent TP segments hang/fail.", flush=True)

    try:
        dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()
