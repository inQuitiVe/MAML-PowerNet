"""The PowerNet of Xie et al. (ASP-DAC 2020), for one or more input maps."""

import torch
from torch import nn


class MaxPool(nn.Module):
    """2 x 2 maximum. Unlike nn.MaxPool2d it can be differentiated twice on every
    device, which MAML needs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2
        x = torch.maximum(x[..., 0:h:2, :w], x[..., 1:h:2, :w])
        return torch.maximum(x[..., 0::2], x[..., 1::2])


class PowerNet(nn.Module):
    """Predicts the IR drop of the tile in the middle of a K x K window.

    The original network runs once for each time step and takes the maximum. A
    static analysis has no time steps, so this one runs once, with the maps as
    channels. It has no normalization layers: they would hide the size of the
    current, and the IR drop is proportional to it.
    """

    def __init__(self, channels: int, window: int = 31):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, 3), nn.ReLU(), MaxPool(),
            nn.Conv2d(16, 16, 3), nn.ReLU(), MaxPool(),
            nn.Conv2d(16, 8, 3), nn.ReLU(),
            nn.Conv2d(8, 8, 3), nn.ReLU(),
        )
        with torch.no_grad():
            size = self.features(torch.zeros(1, channels, window, window)).numel()
        self.head = nn.Sequential(nn.Linear(size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1)).squeeze(1)
