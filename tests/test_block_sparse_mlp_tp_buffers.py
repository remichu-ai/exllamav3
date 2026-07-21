import pytest
import torch

from exllamav3.modules.block_sparse_mlp import BlockSparseMLP


class _BroadcastComplete(Exception):
    pass


class _Backend:
    def __init__(self):
        self.round = 0
        self.ptrs = []

    def broadcast(self, tensor, src_device):
        assert src_device == 1
        self.ptrs.append(tensor.data_ptr())
        if tensor.dtype == torch.long:
            tensor.copy_(torch.tensor([[self.round, self.round + 1]]))
        else:
            tensor.copy_(torch.tensor([[self.round + 0.25, self.round + 0.5]]))
            self.round += 1
            raise _BroadcastComplete


def _non_router_rank() -> BlockSparseMLP:
    module = object.__new__(BlockSparseMLP)
    module.hidden_size = 4
    module.alt_residual_channel = False
    module.router_pre_norm = None
    module.routed_pre_norm = None
    module.routing_gate = object()
    module.routing_device = 1
    module.device = torch.device("cpu")
    module.routing_first = 0
    module.routing_last = 8
    module.num_experts = 8
    module.num_experts_per_tok = 2
    module.routing_cfg = None
    module.ep_peer = None
    module.bcast_sel_bsz1 = None
    module.bcast_weights_bsz1 = None
    return module


def test_non_router_bsz1_broadcast_buffers_keep_addresses_and_refresh_contents():
    module = _non_router_rank()
    backend = _Backend()
    x = torch.zeros((1, 1, module.hidden_size))

    for _ in range(2):
        with pytest.raises(_BroadcastComplete):
            module.forward(x, {"backend": backend})

    assert backend.ptrs[0] == backend.ptrs[2] == module.bcast_sel_bsz1.data_ptr()
    assert backend.ptrs[1] == backend.ptrs[3] == module.bcast_weights_bsz1.data_ptr()
    torch.testing.assert_close(module.bcast_sel_bsz1, torch.tensor([[1, 2]]))
    torch.testing.assert_close(module.bcast_weights_bsz1, torch.tensor([[1.25, 1.5]], dtype=torch.float16))
