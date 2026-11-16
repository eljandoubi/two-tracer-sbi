"""Mode covariance of the two tracers and the Fisher matrix of the power spectrum."""

import torch

from .config import Problem
from .lattice import Lattice

PARAMS = ("A", "n", "b1", "b2", "r", "F")


def fiducial(problem: Problem) -> dict:
    return dict(
        A=problem.fid_a,
        n=problem.fid_n,
        b1=problem.bias1,
        b2=problem.bias2,
        r=problem.corr,
        F=problem.fg_amp,
    )


def covariance_entries(problem: Problem, kappa, theta: dict):
    """Entries (C11, C12, C22) of the real symmetric covariance at each kappa."""
    amp, index, b1, b2, r, fg = (theta[k] for k in PARAMS)
    x = kappa / problem.pivot
    power = amp * x**index
    foreground = fg**2 * x ** (-problem.fg_slope)
    c11 = b1**2 * power + problem.shot
    c12 = r * b1 * b2 * power
    c22 = b2**2 * power + problem.thermal + foreground
    return c11, c12, c22


def covariance_derivative(problem: Problem, kappa, theta: dict, name: str):
    """Derivative of (C11, C12, C22) with respect to one parameter."""
    amp, index, b1, b2, r, fg = (theta[k] for k in PARAMS)
    x = kappa / problem.pivot
    power = amp * x**index
    zero = torch.zeros_like(power)
    if name in ("A", "n"):
        scale = power / amp if name == "A" else power * torch.log(x)
        return b1**2 * scale, r * b1 * b2 * scale, b2**2 * scale
    if name == "b1":
        return 2 * b1 * power, r * b2 * power, zero
    if name == "b2":
        return zero, r * b1 * power, 2 * b2 * power
    if name == "r":
        return zero, b1 * b2 * power, zero
    if name == "F":
        return zero, zero, 2 * fg * x ** (-problem.fg_slope)
    raise ValueError(f"unknown parameter {name!r}")


def as_matrix(c11, c12, c22, tracers=(0, 1)) -> torch.Tensor:
    """Covariance matrices (..., T, T) restricted to the chosen tracers."""
    rows = torch.stack([torch.stack([c11, c12], -1), torch.stack([c12, c22], -1)], -2)
    idx = list(tracers)
    return rows[..., idx, :][..., idx]


def fisher_matrix(
    problem: Problem,
    lat: Lattice,
    free=("A", "n"),
    tracers=(0, 1),
    theta: dict | None = None,
) -> torch.Tensor:
    """F_ij = sum over independent modes of w tr(C^-1 dC_i C^-1 dC_j)."""
    theta = {**fiducial(problem), **(theta or {})}
    kappa = lat.shell_kappa
    cov = as_matrix(*covariance_entries(problem, kappa, theta), tracers)
    inverse = torch.linalg.inv(cov)
    steps = {
        p: inverse
        @ as_matrix(*covariance_derivative(problem, kappa, theta, p), tracers)
        for p in free
    }
    out = torch.zeros(len(free), len(free), dtype=torch.float64)
    for i, p in enumerate(free):
        for j, q in enumerate(free):
            trace = (steps[p] @ steps[q]).diagonal(dim1=-2, dim2=-1).sum(-1)
            out[i, j] = (lat.shell_weight * trace).sum()
    return out


def expected_nll(
    problem: Problem, lat: Lattice, tested: dict, truth: dict, tracers=(0, 1)
) -> torch.Tensor:
    """-E[log L(tested)] over data drawn at truth, up to a constant."""
    kappa = lat.shell_kappa
    c_test = as_matrix(*covariance_entries(problem, kappa, tested), tracers)
    c_true = as_matrix(*covariance_entries(problem, kappa, truth), tracers)
    trace = (torch.linalg.inv(c_test) @ c_true).diagonal(dim1=-2, dim2=-1).sum(-1)
    return (lat.shell_weight * (torch.logdet(c_test) + trace)).sum()


def forecast(fisher: torch.Tensor, free, keep=("A", "n")):
    """Marginal standard deviations and correlation of the kept parameters.

    Returns None when the matrix is degenerate (scaled condition number above 1e10).
    """
    scale = fisher.diagonal().clamp_min(1e-300).sqrt()
    normed = fisher / scale[:, None] / scale[None, :]
    eig = torch.linalg.eigvalsh(normed)
    if eig[0] <= 1e-10 * eig[-1]:
        return None
    cov = torch.linalg.inv(fisher)
    idx = [list(free).index(k) for k in keep]
    sub = cov[idx][:, idx]
    sigma = sub.diagonal().sqrt()
    out = {f"sigma_{k}": s.item() for k, s in zip(keep, sigma, strict=True)}
    out["corr"] = (sub[0, 1] / (sigma[0] * sigma[1])).item() if len(keep) == 2 else None
    return out
