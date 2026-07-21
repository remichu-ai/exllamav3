"""
Standalone MTP (NextN) layer quantization for GLM-5.2.

Quantizes only the `mtp` component (model.layers.78) uncalibrated (RTN) at the
requested bitrate, writing the output to a single .safetensors file that can be
patched into the body quant dir later (see GLM/MTP_Quant.md §5).

Supports single-device and multi-device (parallel) modes. In parallel mode the
780 linears are split across the listed GPUs (even by numel), each thread
quantizing its share on its own device.

Usage (single device):
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/quantize_mtp_parallel.py \
    -m /home/remichu/gallama/models/GLM-5.2-Full \
    -o GLM/mtp_out/model.layers.78.safetensors --mtp_bits 4 --devices 0

Usage (2 GPUs):
  CUDA_VISIBLE_DEVICES=0,5 ... --devices 0,1

Note: --devices are ordinals WITHIN the CUDA_VISIBLE_DEVICES set (0-based).
We do NOT call mtp_model.load() (bulk autosplit of the 18 GB BF16 module won't
fit one GPU's "cache" headroom); instead each module is loaded individually to
the GPU, then weights are swapped to system RAM and streamed back one linear at
a time during quantization.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import argparse
import time
from pathlib import Path

from exllamav3 import Config, Model
from exllamav3.modules.quant import LinearEXL3, LinearFP16
from exllamav3.modules import Linear
from exllamav3.loader.safetensors_alt import save_file
from exllamav3.conversion.compile import dsize

from exllamav3.conversion.convert_model import \
    quantize_linears_single, quantize_linears_parallel


def feedback_module(module, config, final_bpw, module_time):
    print(
        f" -- Quantized: {module.key:{config.stc.max_key_len() + 8}}" +
        (f"  bpw: {final_bpw:5.2f}" if final_bpw else f"  no_weights") +
        f"  [{module_time:.2f} s]",
        flush = True
    )


def quantize_linears_single_rtn(mtp_bits, device, linears, config):
    """Single-device RTN quant, mirroring util/convert_mtp.quantize_linears_single."""
    for linear in linears:
        quant_args = {
            "seed": 0,
            "mcg": True,
            "K": mtp_bits,
            "devices": [device],
            "device_ratios": None,
            "apply_out_scales": "always",
        }
        with time_context(linear, mtp_bits, config) as _:
            proxy_err = linear.convert_exl3(
                linear.init_H_data(False),
                quant_args = quant_args,
                progress_str = f" -- <step>: {linear.key}",
                verbose = False,
                save_reg = None,
            )
            assert isinstance(linear.inner, LinearEXL3)
            linear.inner.swap_cpu()


class time_context:
    def __init__(self, linear, mtp_bits, config):
        self.linear = linear; self.mtp_bits = mtp_bits; self.config = config; self.t = 0
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a):
        dt = time.time() - self.t
        k = self.linear.key
        print(f" -- Quantized: {k:{self.config.stc.max_key_len() + 8}}"
              f"  bpw: {self.mtp_bits:5.2f}  [{dt:4.2f} s]", flush = True)


def main(args):

    print(f" -- Loading MTP component from: {args.model_dir}")
    config = Config.from_directory(args.model_dir)
    print(f"    Architecture: {config.architecture}")
    print(f"    num_nextn_predict_layers: {config.num_nextn_predict_layers}")
    assert "mtp" in config.model_classes, \
        "Config does not define an 'mtp' component (num_nextn_predict_layers == 0?)"

    mtp_model = Model.from_config(config, component = "mtp")
    print(f" -- MTP model: {len(mtp_model.modules)} top-level modules")

    devices = [int(d) for d in args.devices.split(",")]
    parallel = len(devices) >= 2
    print(f" -- Mode: {'parallel' if parallel else 'single'}, devices: {devices}")
    primary_device = torch.device(devices[0])

    # Strategy: every MTP linear at the requested mtp_bits
    linears_all = []
    for module in mtp_model.modules:
        for m in module:
            if isinstance(m, Linear) and m.qmap:
                linears_all.append(m)
    strategy = {l.key: args.mtp_bits for l in linears_all}
    print(f" -- {len(linears_all)} quantizable linears, all at {args.mtp_bits} bpw")

    qa = {
        "apply_out_scales": "always",
        "codebook": "mcg",
        "image_dump": False,
        "verbose": False,
    }

    q_tensors = {}
    out_path = Path(args.out_file).resolve()
    os.makedirs(out_path.parent, exist_ok = True)

    for idx, module in enumerate(mtp_model.modules):
        assert module.num_slices <= 1
        start_module_time = time.time()

        # Load to the primary GPU so each linear's .device is set correctly
        # (init_H_data records .device; convert_exl3 uses it as the swap target).
        print(f" -- Loading unquantized module: {module.key}")
        module.load(primary_device)
        for m in module:
            if m.used_alt_key:
                print(f"     - Cloned {m.key} from {m.alt_key}")
        module.config.stc.close()

        linears = [m for m in module if isinstance(m, Linear) and m.qmap]
        if not linears:
            print(f" -- (no quantizable linears in {module.key})")
            # Still collect passthrough tensors (RMSNorm weights, biases, etc.)
            for m in module:
                q_tensors.update(m.get_tensors())
            module.unload()
            config.stc.close()
            continue

        assert all(isinstance(linear.inner, LinearFP16) for linear in linears)

        # Move original tensors to system RAM (streamed back one-by-one during quant)
        for linear in linears:
            linear.inner.swap_cpu()

        if parallel:
            quantize_linears_parallel(
                qa, linears, config, strategy, idx,
                devices, None,   # device_ratios=None -> even numel split
                None, None       # capture_H=None, state=None -> uncalibrated RTN
            )
        else:
            quantize_linears_single_rtn(args.mtp_bits, primary_device, linears, config)

        # Collect converted module tensors
        for m in module:
            q_tensors.update(m.get_tensors())

        module.unload()
        config.stc.close()

        num_bytes = dsize(q_tensors)
        num_bits = num_bytes * 8
        final_bpw = num_bits / module.weights_numel() if module.weights_numel() else None
        module_time = time.time() - start_module_time
        feedback_module(module, config, final_bpw, module_time)
        module.unload()

    # Save collected output
    print(f" -- Writing {len(q_tensors)} tensors to {out_path}")
    save_file(q_tensors, str(out_path))
    num_bytes = dsize(q_tensors)
    print(f" -- Output size: {num_bytes / 1024**3:.3f} GiB ({num_bytes / 1024**2:.0f} MiB)")
    print(" -- All done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_dir", type = str, help = "Input (HF source) model directory", required = True)
    parser.add_argument("-mb", "--mtp_bits", type = int, help = "MTP bitrate, default: 4", default = 4)
    parser.add_argument("-o", "--out_file", type = str, help = "Output .safetensors file", required = True)
    parser.add_argument("--devices", type = str, help = "Comma-separated GPU ordinals (within CUDA_VISIBLE_DEVICES), e.g. 0,1", default = "0")
    _args = parser.parse_args()
    main(_args)
