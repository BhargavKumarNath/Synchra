"""Sender: draws a private 16-bit message x and squeezes it into 4 numbers m."""

import torch
from torch import nn

MESSAGE_BITS = 16
BOTTLENECK = 4


def make_messages(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Return n random binary vectors, shape (n, 16), values 0.0 or 1.0."""
    return torch.randint(0, 2, (n, MESSAGE_BITS), generator=generator).float()


class Sender(nn.Module):
    """A single linear layer: x (16 bits) -> m (4 numbers in [-1, 1])."""

    def __init__(
        self,
        noise_std: float = 0.01,
        out_dim: int = BOTTLENECK,
        in_dim: int = MESSAGE_BITS,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Map bits {0, 1} to {-1, +1} so the input is zero-centred.
        # tanh bounds the channel. Without a bound, the sender could scale up
        # its weights until the noise no longer mattered.
        m = torch.tanh(self.linear(2 * x - 1))
        # Channel noise, applied during training only.
        if self.training:
            m = m + self.noise_std * torch.randn_like(m)
        return m
