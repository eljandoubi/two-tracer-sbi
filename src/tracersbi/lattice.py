"""Fourier modes of a periodic square box and their statistical weights."""

import torch


class Lattice:
    """Independent Fourier modes of a real N x N field, grouped into shells.

    A real field has x_{-k} = conj(x_k), so only one of each pair is independent.
    Complex modes weigh 1 (two real degrees of freedom), the self-conjugate modes
    (Nyquist corner and edges) weigh 1/2, and the mean (k = 0) is left out.
    """

    def __init__(self, n_pix: int, device="cpu"):
        if n_pix % 2:
            raise ValueError("n_pix must be even")
        self.n_pix = n_pix
        a = torch.arange(n_pix)
        freq = torch.where(a < n_pix // 2, a, a - n_pix)
        ky, kx = torch.meshgrid(freq, freq, indexing="ij")
        kappa2 = kx**2 + ky**2
        flat = torch.arange(n_pix * n_pix).reshape(n_pix, n_pix)
        neg = (-a) % n_pix
        conj = neg[:, None] * n_pix + neg[None, :]
        weight = torch.where(
            flat < conj, 1.0, torch.where(flat == conj, 0.5, 0.0)
        ).double()
        weight[0, 0] = 0.0
        mask = weight > 0
        shells, inverse = torch.unique(kappa2[mask], return_inverse=True)
        shell_weight = torch.zeros(len(shells), dtype=torch.float64)
        shell_weight.index_add_(0, inverse, weight[mask])
        self.kappa = kappa2.double().sqrt().to(device)
        self.mask = mask.to(device)
        self.weight = weight.to(device)
        self.mode_kappa = self.kappa[self.mask]
        self.mode_weight = self.weight[self.mask]
        self.shell_of_mode = inverse.to(device)
        self.shell_kappa = shells.double().sqrt().to(device)
        self.shell_weight = shell_weight.to(device)

    @property
    def n_modes(self) -> int:
        return int(self.mask.sum())

    @property
    def n_shells(self) -> int:
        return len(self.shell_kappa)

    def modes(self, maps: torch.Tensor) -> torch.Tensor:
        """Fourier coefficients (orthonormal transform) at the independent modes."""
        return torch.fft.fft2(maps, norm="ortho")[..., self.mask]

    def shell_sum(self, values: torch.Tensor) -> torch.Tensor:
        """Weighted sum over the modes of each shell: (..., M) to (..., S)."""
        flat = (values * self.mode_weight).reshape(-1, values.shape[-1])
        out = torch.zeros(
            flat.shape[0], self.n_shells, dtype=flat.dtype, device=flat.device
        )
        out.index_add_(1, self.shell_of_mode, flat)
        return out.reshape(*values.shape[:-1], self.n_shells)
