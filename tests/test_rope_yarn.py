import math

import torch

from exllamav3.util.rope import RoPE, RopeSettings


def _make_yarn_rope(truncate: bool | None) -> RoPE:
    rope_scaling = {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32,
        "beta_slow": 1,
    }
    if truncate is not None:
        rope_scaling["truncate"] = truncate
    return RoPE(
        device="cpu",
        rope_settings=RopeSettings(
            head_dim=128,
            rope_theta=10000.0,
            rope_scaling=rope_scaling,
            max_position_embeddings=16384,
        ),
    )


def _expected_yarn_inv_freq(truncate: bool) -> torch.Tensor:
    dim = 128
    base = 10000.0
    factor = 4.0
    original_max_position_embeddings = 4096

    def correction_dim(num_rotations: float) -> float:
        return (
            dim
            * math.log(original_max_position_embeddings / (num_rotations * 2 * math.pi))
            / (2 * math.log(base))
        )

    low = correction_dim(32)
    high = correction_dim(1)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0)
    high = min(high, dim - 1)

    pos_freqs = base ** (torch.arange(0, dim, 2).float() / dim)
    ramp = torch.clamp((torch.arange(dim // 2).float() - low) / (high - low), 0, 1)
    extrapolation_factor = 1 - ramp
    return (
        1 / (factor * pos_freqs) * (1 - extrapolation_factor)
        + 1 / pos_freqs * extrapolation_factor
    )


def test_yarn_truncate_defaults_to_true():
    default = _make_yarn_rope(None)
    explicit = _make_yarn_rope(True)

    torch.testing.assert_close(default.inv_freq, explicit.inv_freq, rtol=0, atol=0)
    torch.testing.assert_close(
        default.inv_freq,
        _expected_yarn_inv_freq(True),
        rtol=0,
        atol=0,
    )


def test_yarn_truncate_false_preserves_fractional_correction_range():
    untruncated = _make_yarn_rope(False)
    truncated = _make_yarn_rope(True)

    torch.testing.assert_close(
        untruncated.inv_freq,
        _expected_yarn_inv_freq(False),
        rtol=0,
        atol=0,
    )
    assert not torch.equal(untruncated.inv_freq, truncated.inv_freq)
