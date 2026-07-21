import torch

from exllamav3.modules.linear import Linear, _mxfp4_dequant


def test_mxfp4_dequant_uses_low_nibble_first_and_block_scale():
    blocks = torch.tensor(
        [
            [[0x21] * 16],
            [[0x9F] * 16],
        ],
        dtype=torch.uint8,
    )
    scales = torch.tensor([[127], [128]], dtype=torch.uint8)

    result = _mxfp4_dequant(blocks, scales)

    torch.testing.assert_close(
        result[0],
        torch.tensor([0.5, 1.0] * 16, dtype=torch.float16),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        result[1],
        torch.tensor([-12.0, -1.0] * 16, dtype=torch.float16),
        rtol=0,
        atol=0,
    )


def test_pad_out_zero_pads_input_and_output_dimensions_together():
    linear = Linear(None, "linear", in_features=3, out_features=5, pad_to=4)
    weight = torch.arange(15, dtype=torch.float16).reshape(3, 5)
    bias = torch.arange(5, dtype=torch.float16)

    padded_weight = linear.pad_out(weight)
    padded_bias = linear.pad_out(bias)

    assert padded_weight.shape == (4, 8)
    assert padded_bias.shape == (8,)
    torch.testing.assert_close(padded_weight[:3, :5], weight)
    torch.testing.assert_close(padded_weight[3], torch.zeros(8, dtype=torch.float16))
    torch.testing.assert_close(padded_weight[:, 5:], torch.zeros((4, 3), dtype=torch.float16))
    torch.testing.assert_close(padded_bias[:5], bias)
    torch.testing.assert_close(padded_bias[5:], torch.zeros(3, dtype=torch.float16))


class _Inner:
    def __init__(self):
        self.input = None

    def forward(self, x, params, out_dtype):
        self.input = x
        shape = (*x.shape[:-1], 8)
        return torch.arange(8, dtype=torch.float16).expand(shape).clone()


def test_forward_zero_extends_input_and_trims_contiguous_output():
    linear = Linear(
        None,
        "linear",
        in_features=3,
        out_features=5,
        pad_to=4,
        trim_padded_out=True,
    )
    linear.inner = _Inner()
    x = torch.tensor([[[1.0, 2.0, 3.0]]], dtype=torch.float16)

    output = linear.forward(x, {})

    assert linear.inner.input.shape == (1, 1, 4)
    torch.testing.assert_close(
        linear.inner.input,
        torch.tensor([[[1.0, 2.0, 3.0, 0.0]]], dtype=torch.float16),
    )
    assert output.shape == (1, 1, 5)
    assert output.is_contiguous()
    torch.testing.assert_close(output, torch.arange(5, dtype=torch.float16).reshape(1, 1, 5))


def test_aligned_or_already_padded_inputs_skip_runtime_padding(monkeypatch):
    aligned = Linear(None, "aligned", in_features=4, out_features=4, pad_to=4)
    already_padded = Linear(
        None,
        "already_padded",
        in_features=3,
        out_features=4,
        pad_to=4,
        allow_input_padding=True,
    )
    aligned.inner = _Inner()
    already_padded.inner = _Inner()

    def fail_pad(*args, **kwargs):
        raise AssertionError("padding should be unreachable")

    monkeypatch.setattr(torch.nn.functional, "pad", fail_pad)

    aligned.forward(torch.ones((1, 1, 4)), {})
    already_padded.forward(torch.ones((1, 1, 4)), {})
    assert not aligned.needs_input_padding
    assert not already_padded.needs_input_padding
