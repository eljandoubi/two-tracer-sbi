"""Exact Gaussian likelihood on shell statistics."""

from dataclasses import dataclass

import torch

from .config import Problem
from .fisher import covariance_entries, fiducial
from .lattice import Lattice


@dataclass
class ShellStats:
    """Weighted sums over each shell of |z1|^2, Re(z1 z2*) and |z2|^2 (batch, S)."""

    s11: torch.Tensor
    s12: torch.Tensor
    s22: torch.Tensor

    @classmethod
    def from_maps(cls, lat: Lattice, maps: torch.Tensor) -> "ShellStats":
        z = lat.modes(maps)
        return cls(
            lat.shell_sum(z[:, 0].abs() ** 2),
            lat.shell_sum((z[:, 0] * z[:, 1].conj()).real),
            lat.shell_sum(z[:, 1].abs() ** 2),
        )

    def __getitem__(self, i) -> "ShellStats":
        return ShellStats(self.s11[i], self.s12[i], self.s22[i])


def log_likelihood(
    problem: Problem, lat: Lattice, stats: ShellStats, theta: dict, tracers=(0, 1)
) -> torch.Tensor:
    """Log likelihood up to a constant; theta values broadcast against (..., S)."""
    c11, c12, c22 = covariance_entries(problem, lat.shell_kappa, theta)
    count = lat.shell_weight
    tracers = tuple(tracers)
    if tracers == (0,):
        terms = count * torch.log(c11) + stats.s11 / c11
    elif tracers == (1,):
        terms = count * torch.log(c22) + stats.s22 / c22
    else:
        det = c11 * c22 - c12**2
        quad = (c22 * stats.s11 - 2 * c12 * stats.s12 + c11 * stats.s22) / det
        terms = count * torch.log(det) + quad
    return -terms.sum(-1)


def log_likelihood_grid(
    problem, lat, stats, a, n, tracers=(0, 1), values=None, chunk=8
) -> torch.Tensor:
    """Log likelihood on the product grid of the 1D arrays a and n: (len(a), len(n))."""
    out = torch.empty(len(a), len(n), dtype=torch.float64, device=a.device)
    base = {**fiducial(problem), **(values or {})}
    for i in range(0, len(a), chunk):
        theta = {**base, "A": a[i : i + chunk, None, None], "n": n[None, :, None]}
        out[i : i + chunk] = log_likelihood(problem, lat, stats, theta, tracers)
    return out
