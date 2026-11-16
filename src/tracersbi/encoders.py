"""Encoders that turn the data into a context vector for the flow."""

import torch
from torch import nn


class SpectraEncoder(nn.Module):
    """MLP on the binned spectra features."""

    def __init__(self, n_in: int, width: int = 128, out: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, out),
        )

    def forward(self, x):
        return self.net(x)


class MapEncoder(nn.Module):
    """CNN with circular padding; the spatial mean of every stage feeds an MLP."""

    def __init__(self, in_channels: int, widths=(16, 32, 64, 64), hidden=128, out=64):
        super().__init__()
        stages, previous = [], in_channels
        for i, width in enumerate(widths):
            conv = nn.Conv2d(
                previous,
                width,
                kernel_size=3,
                stride=1 if i == 0 else 2,
                padding=1,
                padding_mode="circular",
            )
            stages.append(nn.Sequential(conv, nn.GELU()))
            previous = width
        self.stages = nn.ModuleList(stages)
        self.head = nn.Sequential(
            nn.Linear(sum(widths), hidden), nn.GELU(), nn.Linear(hidden, out)
        )

    def forward(self, x):
        pooled = []
        for stage in self.stages:
            x = stage(x)
            pooled.append(x.mean(dim=(-2, -1)))
        return self.head(torch.cat(pooled, dim=1))
