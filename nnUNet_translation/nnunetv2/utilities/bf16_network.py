"""Wrapper that runs a network under bfloat16 autocast on CUDA and returns float32 (used by the E9 generators).

bfloat16 has the exponent range of float32, so activations cannot overflow as they can under float16; the losses
around the wrapped network keep the trainer's float16 autocast (ISBI 2027 recipe: precision.generator_autocast =
bfloat16, precision.train_autocast = float16). The inner autocast overrides the outer one, also at inference.
"""
import torch
from torch import nn


class BF16Network(nn.Module):
    """Runs the wrapped network under bfloat16 autocast (on CUDA) and returns float32."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        if x.is_cuda:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return self.net(x).float()
        return self.net(x)
