"""Gaussian random fields on the periodic box, drawn mode by mode."""

import torch

from .lattice import Lattice


def power_law(lat: Lattice, amp, index, pivot: float) -> torch.Tensor:
    """P(kappa) = amp (kappa / pivot)^index on the full grid, zero at kappa = 0."""
    amp, index = torch.as_tensor(amp).double(), torch.as_tensor(index).double()
    amp = amp.to(lat.kappa.device).reshape(-1, 1, 1)
    index = index.to(lat.kappa.device).reshape(-1, 1, 1)
    positive = lat.kappa > 0
    safe = torch.where(positive, lat.kappa, torch.ones_like(lat.kappa))
    power = amp * (safe / pivot) ** index
    return torch.where(positive, power, torch.zeros_like(power))


def gaussian_field(power: torch.Tensor, generator=None) -> torch.Tensor:
    """Real Gaussian fields whose Fourier modes have <|x_k|^2> = power, batch first."""
    white = torch.randn(
        power.shape, generator=generator, dtype=power.dtype, device=power.device
    )
    modes = torch.fft.fft2(white, norm="ortho") * power.sqrt()
    return torch.fft.ifft2(modes, norm="ortho").real


def lognormal_parent(power: torch.Tensor):
    """Spectrum and lattice variance of the Gaussian parent of a log-normal field.

    The log-normal field has two-point function xi, the parent has ln(1 + xi). Negative
    parent power is clipped and the mean is dropped, which changes the power of the
    log-normal field by a factor 1 + O(1e-3) (see lognormal_power_error).
    """
    xi = torch.fft.ifft2(power).real
    if (xi <= -1).any():
        raise ValueError("a log-normal field needs xi > -1 at every lattice lag")
    parent = torch.fft.fft2(torch.log1p(xi)).real.clamp_min(0.0)
    parent[..., 0, 0] = 0.0
    variance = parent.sum(dim=(-2, -1)) / power.shape[-1] ** 2
    return parent, variance


def lognormal_field(power: torch.Tensor, generator=None) -> torch.Tensor:
    """Log-normal overdensity whose two-point function matches a Gaussian one."""
    parent, variance = lognormal_parent(power)
    g = gaussian_field(parent, generator)
    return torch.expm1(g - variance[..., None, None] / 2)


def lognormal_power_error(power: torch.Tensor) -> torch.Tensor:
    """Per batch member, the largest relative gap between the exact power of the
    log-normal field and the requested power over the modes with power."""
    parent, _ = lognormal_parent(power)
    xi_ln = torch.expm1(torch.fft.ifft2(parent).real)
    got = torch.fft.fft2(xi_ln).real
    keep = power > 0
    ratio = torch.where(keep, got / torch.where(keep, power, 1.0), 1.0)
    return (ratio - 1.0).abs().amax(dim=(-2, -1))
