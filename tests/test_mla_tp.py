import torch

from exllamav3.modules.mla import MLA


class _RecordingBackend:

    def __init__(self):
        self.calls = []


    def all_reduce(self, tensor, tag = None):
        self.calls.append((tensor.shape, tensor.dtype, tag))
        tensor.fill_(1.25)


def test_zero_head_tp_contribution_matches_fp32_attention_wire():
    module = object.__new__(MLA)
    module.tp_reduce = True
    module.num_heads = 0
    module.out_dtype = torch.float16
    backend = _RecordingBackend()
    x = torch.randn(2, 4, 16, dtype = torch.float16)

    output = module.forward(x, {"backend": backend})

    assert backend.calls == [(x.shape, torch.float32, "attn")]
    assert output.dtype == torch.float16
    assert torch.equal(output, torch.full_like(x, 1.25))
