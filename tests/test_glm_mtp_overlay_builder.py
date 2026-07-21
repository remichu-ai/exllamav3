import argparse
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from GLM.build_mtp_mul1_overlay import main


def _write_index(directory, weight_map):
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )


def test_mtp_overlay_extracts_layer_from_mixed_final_shard(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    output = tmp_path / "output"
    source.mkdir()
    target.mkdir()

    prefix = "model.layers.2."
    fusion = {
        prefix + "eh_proj.weight": torch.arange(
            8, dtype=torch.float32
        ).reshape(2, 4),
        prefix + "enorm.weight": torch.ones(4, dtype=torch.bfloat16),
        prefix + "hnorm.weight": torch.full((4,), 2, dtype=torch.bfloat16),
    }
    save_file(fusion, source / "source.safetensors")
    _write_index(source, {key: "source.safetensors" for key in fusion})

    layer_key = prefix + "mlp.experts.0.down_proj.q_weight"
    lm_head_key = "lm_head.q_weight"
    target_tensors = {
        layer_key: torch.arange(12, dtype=torch.int16).reshape(3, 4),
        lm_head_key: torch.arange(8, dtype=torch.int16).reshape(2, 4),
    }
    save_file(target_tensors, target / "mixed.safetensors")
    _write_index(
        target,
        {key: "mixed.safetensors" for key in target_tensors},
    )
    (target / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    (target / "quantization_config.json").write_text("{}")

    main(
        argparse.Namespace(
            source_model=str(source),
            target_model=str(target),
            output_dir=str(output),
        )
    )

    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {layer_key, *fusion}
    assert lm_head_key not in index["weight_map"]
    with safe_open(
        output / "model.layers.2.mul1.safetensors",
        framework="pt",
        device="cpu",
    ) as f:
        assert f.keys() == [layer_key]
        assert torch.equal(f.get_tensor(layer_key), target_tensors[layer_key])
    with safe_open(
        output / "model.layers.2.fusion-fp16.safetensors",
        framework="pt",
        device="cpu",
    ) as f:
        assert f.get_tensor(prefix + "eh_proj.weight").dtype == torch.float16
        assert f.get_tensor(prefix + "enorm.weight").dtype == torch.bfloat16
        assert f.get_tensor(prefix + "hnorm.weight").dtype == torch.bfloat16
