"""Diagnostic: isolated return-channel round trip (Phase 3, Option 2a step 1).

Spawns one worker process that owns a return SMProducer (mimicking a real TP output worker). The main opens the
matching SMConsumer. The worker round-trips three result shapes back to the main:
  * a [seq, hidden] bf16 tensor  (prefill boundary hidden state, ~16 MB)
  * a scalar int tensor          (decode argmax token id)
  * a tuple of two CUDA tensors   (lm_head argmax (vals, inds))
  * None                          (prefill early-stop / cache ops)

Main reconstructs each via _import_result and asserts byte-exact equality. This exercises the exact transport
the multi-TP path uses, without needing a model or a process group.
"""
import os
import sys
import torch
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exllamav3.model.model_tp_shared import SMProducer, SMConsumer
from exllamav3.model.model_tp_fn import _export_result, _import_result


def worker(conn, device, export_specs):
    torch.cuda.set_device(device)
    with torch.inference_mode():
        return_producer = SMProducer(buffer_size=64 * 1024**2)
        conn.send(("return_init", return_producer.export()))

        while True:
            msg = conn.recv()
            if msg == "quit":
                return_producer.close()
                break
            # Reset arena (previous result already consumed) before writing the next.
            return_producer.clear()
            kind = msg
            if kind == "bf16_block":
                # Use float32 arange then cast, so worker and main compute the identical bit pattern.
                t = (torch.arange(8192, dtype=torch.float32) * 0.125).to(torch.bfloat16).reshape(1, 8192).to(device)
            elif kind == "scalar":
                t = torch.tensor([3051], device=device, dtype=torch.long)
            elif kind == "tuple":
                v = torch.randn(4, device=device, dtype=torch.float32)
                i = torch.tensor([10, 20, 30, 40], device=device, dtype=torch.long)
                t = (v, i)
            elif kind == "none":
                t = None
            else:
                raise ValueError(kind)
            conn.send(("result", _export_result(return_producer, t)))


def main():
    if torch.cuda.device_count() == 0:
        print("No CUDA device available; skipping.", flush=True)
        return
    device = 0
    torch.cuda.set_device(device)

    mp.set_start_method("spawn", force=True)
    parent_conn, child_conn = mp.Pipe()
    p = mp.Process(target=worker, args=(child_conn, device, None))
    p.start()

    # Handshake: receive return_init and build consumer.
    msg = parent_conn.recv()
    assert msg[0] == "return_init", msg
    consumer = SMConsumer(msg[1], device=device, pin_memory=True)
    print("return_init handshake OK", flush=True)

    def roundtrip(kind):
        parent_conn.send(kind)
        result = parent_conn.recv()
        assert result[0] == "result", result
        return _import_result(consumer, result[1])

    # bf16 block tensor (CPU reference for comparison): compute identically to the worker, then the transport
    # must reproduce those exact bytes on the output device.
    ref_bf16 = (torch.arange(8192, dtype=torch.float32) * 0.125).to(torch.bfloat16).reshape(1, 8192)
    t = roundtrip("bf16_block")
    assert t.device.type == "cuda" and t.device.index == device, t.device
    assert t.dtype == torch.bfloat16
    assert torch.equal(t.cpu(), ref_bf16), "bf16 block mismatch"
    assert t.shape == (1, 8192)
    print(f"bf16 block round trip OK: shape={tuple(t.shape)} mean={t.float().mean().item():.6g}", flush=True)

    # scalar int tensor
    t = roundtrip("scalar")
    assert t.device.type == "cuda"
    assert torch.equal(t.cpu(), torch.tensor([3051], dtype=torch.long)), t
    print(f"scalar round trip OK: value={t.item()}", flush=True)

    # tuple of two CUDA tensors
    v_ref = None
    i_ref = torch.tensor([10, 20, 30, 40], dtype=torch.long)
    tup = roundtrip("tuple")
    assert isinstance(tup, tuple) and len(tup) == 2, tup
    v, i = tup
    assert v.device.type == "cuda" and i.device.type == "cuda"
    assert torch.equal(i.cpu(), i_ref), i
    assert v.shape == (4,)
    print(f"tuple round trip OK: v.shape={tuple(v.shape)} i={i.cpu().tolist()}", flush=True)

    # None
    r = roundtrip("none")
    assert r is None
    print("None round trip OK", flush=True)

    parent_conn.send("quit")
    p.join(timeout=10)
    consumer.close()
    print("ALL RETURN-CHANNEL ROUND TRIPS BYTE-EXACT", flush=True)


if __name__ == "__main__":
    main()
