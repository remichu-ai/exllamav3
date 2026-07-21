import torch
from safetensors.torch import save_file

from exllamav3.loader.safetensors import (
    SafetensorsCollection,
    VariantSafetensorsCollection,
)


def test_variant_collection_allows_different_quant_subkeys(tmp_path):
    base_dir = tmp_path / "base"
    alt_dir = tmp_path / "alt"
    base_dir.mkdir()
    alt_dir.mkdir()

    common = {
        "layer.suh": torch.ones(2, dtype=torch.float16),
        "layer.svh": torch.ones(3, dtype=torch.float16),
        "layer.trellis": torch.ones(4, dtype=torch.int16),
    }
    save_file({**common, "layer.mcg": torch.ones(1, dtype=torch.int16)}, base_dir / "model.safetensors")
    save_file({**common, "layer.mul1": torch.ones(5, dtype=torch.int16)}, alt_dir / "model.safetensors")

    base = SafetensorsCollection(str(base_dir), load_method="python")
    alt = SafetensorsCollection(str(alt_dir), load_method="python")
    variants = VariantSafetensorsCollection(base)
    variants.add_stc(["layer.*"], alt)

    expected_keys = {"layer.suh", "layer.svh", "layer.trellis", "layer.mul1"}
    assert set(variants.list_tensors("layer")) == expected_keys
    assert set(variants.get_tensors("layer")) == expected_keys
    assert sum(variants.get_tensor_sizes("layer")) == sum(
        alt.get_tensor_size(key) for key in expected_keys
    )
