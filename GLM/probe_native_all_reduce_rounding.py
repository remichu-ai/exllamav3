#!/usr/bin/env python3
"""Exercise native TP BF16 reduction rounding on two CUDA devices."""

from __future__ import annotations

import torch

from exllamav3.ext import exllamav3_ext
from exllamav3.model.model_tp import Model_TPMixin
from exllamav3.model.model_tp_fn import mp_cpu_reduce


VALUES = (
    [1.0, 1.0078125, -1.0, -1.0078125] * 16,
    [2**-8, 2**-8, -(2**-8), -(2**-8)] * 16,
)
DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def mp_probe_rounding(local_context: dict, values: tuple[list[float], list[float]]):
    rank = local_context["rank"]
    backend = local_context["backend"]
    outputs = []
    for dtype in DTYPES:
        tensor = torch.tensor(values[rank], dtype=dtype, device=local_context["device"])
        backend.all_reduce(tensor, tag=f"rounding_{dtype}")
        outputs.append(tensor.cpu())
    backend.end_cpu_reduce_jobs()
    return tuple(outputs)


class _NativeTPHarness(Model_TPMixin):
    def __init__(self):
        super().__init__()
        self.active_devices = [0, 1]
        self.tp_output_device = 1


def expected(dtype: torch.dtype) -> torch.Tensor:
    a = torch.tensor(VALUES[0], dtype=dtype).to(torch.bfloat16)
    b = torch.tensor(VALUES[1], dtype=dtype).to(torch.bfloat16)
    return (a.float() + b.float()).to(torch.bfloat16).to(dtype)


def main():
    assert torch.cuda.device_count() >= 2, "probe requires two visible CUDA devices"
    print(f"extension={exllamav3_ext.__file__}")
    harness = _NativeTPHarness()
    harness.create_tp_context("native")
    try:
        harness.tp_worker_dispatch(-1, mp_cpu_reduce, ())
        for device in harness.active_devices:
            harness.tp_worker_dispatch(device, mp_probe_rounding, (VALUES,))
        results = [harness.tp_worker_result(device) for device in harness.active_devices]
        harness.tp_worker_result(-1)

        for device, device_results in zip(harness.active_devices, results):
            for dtype, actual in zip(DTYPES, device_results):
                reference = expected(dtype)
                print(
                    f"device={device} dtype={dtype} "
                    f"actual={actual[:4].float().tolist()} "
                    f"expected={reference[:4].float().tolist()}"
                )
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        print("PASS: native TP all-reduce matches BF16 round-to-nearest-even")
    finally:
        harness.destroy_tp_context()


if __name__ == "__main__":
    main()
