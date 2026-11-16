"""Network inputs: binned auto and cross spectra, or normalised maps."""

import math

import torch

from .config import Problem
from .fisher import covariance_entries, fiducial
from .lattice import Lattice


class Binning:
    """Log-spaced bins in kappa and the binned spectra P11, P12, P22 of a map pair."""

    def __init__(self, problem: Problem, lat: Lattice, n_bins: int):
        self.problem, self.lat, self.n_bins = problem, lat, n_bins
        edges = torch.logspace(
            0, math.log10(lat.mode_kappa.max().item()), n_bins + 1, dtype=torch.float64
        ).to(lat.kappa.device)
        self.bin_of_mode = torch.bucketize(lat.mode_kappa, edges[1:-1])
        self.weight = torch.zeros(n_bins, dtype=torch.float64, device=lat.kappa.device)
        self.weight.index_add_(0, self.bin_of_mode, lat.mode_weight)
        if (self.weight == 0).any():
            raise ValueError("a spectrum bin holds no mode: use fewer bins")

    def _average(self, values: torch.Tensor) -> torch.Tensor:
        """Weighted mean over the modes of each bin: (..., M) to (..., bins)."""
        weighted = values * self.lat.mode_weight
        out = torch.zeros(
            *values.shape[:-1], self.n_bins, dtype=values.dtype, device=values.device
        )
        out.index_add_(values.dim() - 1, self.bin_of_mode, weighted)
        return out / self.weight

    def spectra(self, maps: torch.Tensor) -> torch.Tensor:
        """Estimates (batch, 3, bins) of P11, Re P12 and P22 from the maps."""
        z = self.lat.modes(maps)
        products = torch.stack(
            [z[:, 0].abs() ** 2, (z[:, 0] * z[:, 1].conj()).real, z[:, 1].abs() ** 2], 1
        )
        return self._average(products)

    def expected(self, values: dict | None = None) -> torch.Tensor:
        """Binned model values (3, bins) at the given parameters (default fiducial)."""
        theta = {**fiducial(self.problem), **(values or {})}
        entries = covariance_entries(self.problem, self.lat.mode_kappa, theta)
        return self._average(torch.stack(entries, 0))


def pixel_rms(problem: Problem, lat: Lattice) -> torch.Tensor:
    """Fiducial rms of the two tracer maps (matter, noise and foreground)."""
    c11, _, c22 = covariance_entries(problem, lat.mode_kappa, fiducial(problem))
    power = torch.stack([c11, c22]) * lat.mode_weight
    return (2.0 * power.sum(-1) / problem.n_pix**2).sqrt()


class Features:
    """Turns a batch of two-tracer maps into the input of one network."""

    def __init__(
        self, problem: Problem, lat: Lattice, kind: str, tracers: str, n_bins=16
    ):
        if kind not in ("spectra", "maps") or tracers not in ("1", "2", "12"):
            raise ValueError(f"unknown input {kind!r} or tracers {tracers!r}")
        self.kind, self.tracers = kind, tracers
        self.channels = [int(c) - 1 for c in tracers]
        if kind == "spectra":
            self.bins = Binning(problem, lat, n_bins)
            self.fid = self.bins.expected()
            self.n_in = n_bins * (3 if tracers == "12" else 1)
        else:
            self.scale = pixel_rms(problem, lat)[self.channels]
            self.n_in = len(self.channels)

    def __call__(self, maps: torch.Tensor) -> torch.Tensor:
        if self.kind == "maps":
            x = maps[:, self.channels] / self.scale[None, :, None, None]
            return x.float()
        p = self.bins.spectra(maps)
        auto1 = torch.log(p[:, 0] / self.fid[0])
        auto2 = torch.log(p[:, 2] / self.fid[2])
        if self.tracers == "1":
            out = auto1
        elif self.tracers == "2":
            out = auto2
        else:
            corr = p[:, 1] / (p[:, 0] * p[:, 2]).sqrt()
            out = torch.cat([auto1, auto2, corr], dim=1)
        return out.float()
