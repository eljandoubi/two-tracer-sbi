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
