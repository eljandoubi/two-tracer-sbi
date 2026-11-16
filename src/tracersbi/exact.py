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


def _cdf(edges: torch.Tensor, cum: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Piecewise linear cumulative distribution through the points (edges, cum)."""
    idx = torch.searchsorted(edges, x.contiguous()).clamp(1, len(edges) - 1)
    t = (x - edges[idx - 1]) / (edges[idx] - edges[idx - 1])
    return (cum[idx - 1] + t.clamp(0, 1) * (cum[idx] - cum[idx - 1])).clamp(0, 1)


class GridPosterior:
    """Normalised posterior density on a regular grid of cell centres (A, n)."""

    def __init__(self, a: torch.Tensor, n: torch.Tensor, log_post: torch.Tensor):
        self.a, self.n = a, n
        self.da, self.dn = (a[1] - a[0]).item(), (n[1] - n[0]).item()
        density = (log_post - log_post.max()).exp()
        self.density = density / (density.sum() * self.da * self.dn)
        self.mass = self.density * self.da * self.dn

    def mean(self) -> torch.Tensor:
        pa, pn = self.mass.sum(1), self.mass.sum(0)
        return torch.stack([(pa * self.a).sum(), (pn * self.n).sum()])

    def cov(self) -> torch.Tensor:
        m = self.mean()
        da, dn = self.a - m[0], self.n - m[1]
        va = (self.mass.sum(1) * da**2).sum()
        vn = (self.mass.sum(0) * dn**2).sum()
        cross = (self.mass * da[:, None] * dn[None, :]).sum()
        return torch.stack([torch.stack([va, cross]), torch.stack([cross, vn])])

    def std(self) -> torch.Tensor:
        return self.cov().diagonal().sqrt()

    def cells(self):
        """Cell centres (cells, 2) and the posterior mass of each cell."""
        aa, nn = torch.meshgrid(self.a, self.n, indexing="ij")
        return torch.stack([aa.reshape(-1), nn.reshape(-1)], 1), self.mass.reshape(-1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        """Log density at points (bilinear in the density, floor 1e-300)."""
        na, nn = len(self.a), len(self.n)
        fa = (theta[:, 0] - self.a[0]) / self.da
        fn = (theta[:, 1] - self.n[0]) / self.dn
        inside = (fa >= -0.5) & (fa <= na - 0.5) & (fn >= -0.5) & (fn <= nn - 0.5)
        fa, fn = fa.clamp(0, na - 1), fn.clamp(0, nn - 1)
        i0 = fa.floor().long().clamp(max=na - 2)
        j0 = fn.floor().long().clamp(max=nn - 2)
        ta, tn = fa - i0, fn - j0
        d = self.density
        value = (
            (1 - ta) * (1 - tn) * d[i0, j0]
            + ta * (1 - tn) * d[i0 + 1, j0]
            + (1 - ta) * tn * d[i0, j0 + 1]
            + ta * tn * d[i0 + 1, j0 + 1]
        )
        value = torch.where(inside, value, torch.zeros_like(value))
        return torch.log(value.clamp_min(1e-300))

    def cdf(self, theta: torch.Tensor) -> torch.Tensor:
        """Marginal cumulative distributions at the points, (K, 2)."""
        out = []
        for axis, centres, step in ((0, self.a, self.da), (1, self.n, self.dn)):
            marginal = self.mass.sum(1 - axis)
            index = torch.arange(len(centres) + 1, dtype=centres.dtype)
            edges = centres[0] - step / 2 + step * index.to(centres.device)
            cum = torch.cat([marginal.new_zeros(1), marginal.cumsum(0)])
            out.append(_cdf(edges, cum / cum[-1], theta[:, axis]))
        return torch.stack(out, 1)

    def sample(self, count: int, generator=None) -> torch.Tensor:
        """Draw samples: choose a cell by its mass, then jitter inside the cell."""
        cell, mass = self.cells()
        pick = torch.multinomial(mass, count, replacement=True, generator=generator)
        jitter = torch.rand(
            count, 2, generator=generator, dtype=cell.dtype, device=cell.device
        )
        step = torch.tensor([self.da, self.dn], dtype=cell.dtype, device=cell.device)
        return cell[pick] + (jitter - 0.5) * step


def _window(post: GridPosterior, lo, hi, width: float, min_frac: float):
    """Limits of the fine grid: mean +/- width deviations, clipped to the box."""
    centre, std = post.mean(), post.std()
    limits = []
    for k in range(2):
        half = max(width * std[k].item(), min_frac * (hi[k] - lo[k]) / 2)
        limits.append(
            (max(centre[k].item() - half, lo[k]), min(centre[k].item() + half, hi[k]))
        )
    return limits


def _axes(limits, count: int, device):
    axes = []
    for low, high in limits:
        step = (high - low) / count
        cells = torch.arange(count, dtype=torch.float64, device=device) + 0.5
        axes.append(low + step * cells)
    return axes


def grid_posterior(
    problem: Problem,
    lat: Lattice,
    stats: ShellStats,
    tracers=(0, 1),
    values=None,
    coarse: int = 96,
    fine: int = 160,
    width: float = 6.0,
    min_frac: float = 0.02,
) -> GridPosterior:
    """Exact posterior of one map: a coarse pass over the box, then a fine window."""
    device = lat.kappa.device
    lo, hi = problem.lo, problem.hi
    a, n = _axes(list(zip(lo, hi, strict=True)), coarse, device)
    first = GridPosterior(
        a, n, log_likelihood_grid(problem, lat, stats, a, n, tracers, values)
    )
    a, n = _axes(_window(first, lo, hi, width, min_frac), fine, device)
    return GridPosterior(
        a, n, log_likelihood_grid(problem, lat, stats, a, n, tracers, values)
    )
