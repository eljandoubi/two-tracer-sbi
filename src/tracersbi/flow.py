"""Conditional spline flow on the unit square and the posterior wrapper."""

import torch
from torch import nn

from .splines import identity_raw, n_params, rq_forward, rq_inverse


class Coupling(nn.Module):
    """Spline transform of one coordinate given the other one and the context."""

    def __init__(self, target: int, context_dim: int, hidden: int, n_bins: int):
        super().__init__()
        self.target, self.n_bins = target, n_bins
        self.net = nn.Sequential(
            nn.Linear(1 + context_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_params(n_bins)),
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(identity_raw(n_bins))

    def _transform(self, u, context, spline):
        other = u[:, 1 - self.target : 2 - self.target]
        raw = self.net(torch.cat([other, context], dim=1))
        y, logdet = spline(u[:, self.target], raw, self.n_bins)
        out = u.clone()
        out[:, self.target] = y
        return out, logdet

    def forward(self, u, context):
        return self._transform(u, context, rq_forward)

    def inverse(self, u, context):
        return self._transform(u, context, rq_inverse)


class ConditionalFlow(nn.Module):
    """q(u | context) on [0, 1]^2 with a uniform base density.

    Layers alternate between the two coordinates, so log q is the sum of the log
    determinants of the spline layers.
    """

    def __init__(
        self, context_dim: int, layers: int = 6, n_bins: int = 16, hidden: int = 128
    ):
        super().__init__()
        self.config = dict(
            context_dim=context_dim, layers=layers, n_bins=n_bins, hidden=hidden
        )
        self.layers = nn.ModuleList(
            Coupling(i % 2, context_dim, hidden, n_bins) for i in range(layers)
        )

    def log_prob(self, u: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(u.shape[0], dtype=u.dtype, device=u.device)
        for layer in self.layers:
            u, logdet = layer(u, context)
            total = total + logdet
        return total

    def sample(self, context: torch.Tensor, generator=None):
        """One sample and its log density for each row of context."""
        z = torch.rand(
            context.shape[0],
            2,
            generator=generator,
            dtype=context.dtype,
            device=context.device,
        )
        total = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
        for layer in reversed(self.layers):
            z, logdet = layer.inverse(z, context)
            total = total + logdet
        return z, -total


class Posterior(nn.Module):
    """An encoder of the data followed by the conditional flow: q(u | x)."""

    def __init__(self, encoder: nn.Module, flow: ConditionalFlow):
        super().__init__()
        self.encoder, self.flow = encoder, flow

    def log_prob(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.flow.log_prob(u, self.encoder(x))

    @torch.no_grad()
    def sample(self, x: torch.Tensor, count: int, generator=None):
        """Samples (batch, count, 2) in unit coordinates and their log density."""
        context = self.encoder(x).repeat_interleave(count, dim=0)
        u, log_q = self.flow.sample(context, generator)
        return u.reshape(len(x), count, 2), log_q.reshape(len(x), count)
