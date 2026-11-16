"""Prior draws and two-tracer maps."""

import math

import torch

from .config import Problem
from .fields import gaussian_field, lognormal_field, power_law
from .lattice import Lattice


class Simulator:
    """Draws (A, n) from the prior and simulates the maps of both tracers.

    Maps have shape (batch, 2, N, N): channel 0 is the galaxy-like tracer, channel 1
    the intensity-mapping-like tracer. The random numbers are consumed in a fixed
    order, so a run that only changes the foreground amplitude shares everything else.
    """

    def __init__(self, problem: Problem | None = None, kind="gaussian", device="cpu"):
        if kind not in ("gaussian", "lognormal"):
            raise ValueError(f"unknown field kind {kind!r}")
        self.problem = problem or Problem()
        self.kind = kind
        self.device = torch.device(device)
        self.lat = Lattice(self.problem.n_pix, self.device)
        self.lo = torch.tensor(self.problem.lo, dtype=torch.float64, device=self.device)
        self.hi = torch.tensor(self.problem.hi, dtype=torch.float64, device=self.device)

    def sample_prior(self, n: int, generator=None) -> torch.Tensor:
        """Uniform draws of (A, n), shape (n, 2)."""
        u = torch.rand(
            n, 2, generator=generator, dtype=torch.float64, device=self.device
        )
        return self.from_unit(u)

    def to_unit(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta - self.lo) / (self.hi - self.lo)

    def from_unit(self, u: torch.Tensor) -> torch.Tensor:
        return self.lo + u * (self.hi - self.lo)

    def matter_power(self, theta: torch.Tensor) -> torch.Tensor:
        return power_law(self.lat, theta[:, 0], theta[:, 1], self.problem.pivot)

    def foreground_power(self, fg_amp: float, batch: int) -> torch.Tensor:
        p = self.problem
        power = power_law(self.lat, fg_amp**2, -p.fg_slope, p.pivot)
        return power.expand(batch, -1, -1)

    def simulate(self, theta: torch.Tensor, generator=None, fg_amp=None):
        """Mean-free maps of both tracers for each row of theta."""
        p = self.problem
        fg_amp = p.fg_amp if fg_amp is None else fg_amp
        theta = theta.to(self.device, torch.float64)
        power = self.matter_power(theta)
        make = lognormal_field if self.kind == "lognormal" else gaussian_field
        shared = make(power, generator)
        other = make(power, generator)

        def white(variance):
            z = torch.randn(
                shared.shape,
                generator=generator,
                dtype=shared.dtype,
                device=self.device,
            )
            return math.sqrt(variance) * z

        shot, thermal = white(p.shot), white(p.thermal)
        foreground = gaussian_field(
            self.foreground_power(fg_amp, len(theta)), generator
        )
        mix = p.corr * shared + math.sqrt(1.0 - p.corr**2) * other
        maps = torch.stack(
            [p.bias1 * shared + shot, p.bias2 * mix + thermal + foreground], dim=1
        )
        return maps - maps.mean(dim=(-2, -1), keepdim=True)
