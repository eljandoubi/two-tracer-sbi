"""Model sizes and the neural posterior q(u | maps) of each input and tracer set."""

import torch

from .config import Problem
from .encoders import MapEncoder, SpectraEncoder
from .flow import ConditionalFlow, Posterior
from .lattice import Lattice
from .summaries import Features

SIZES = {
    "smoke": dict(
        n_pix=16,
        bins=6,
        layers=2,
        n_bins=6,
        hidden=32,
        width=32,
        out=16,
        widths=(8, 16, 16, 16),
    ),
    "full": dict(
        n_pix=64,
        bins=16,
        layers=6,
        n_bins=16,
        hidden=128,
        width=128,
        out=64,
        widths=(16, 32, 64, 64),
    ),
}


def problem_for(size: str, **changes) -> Problem:
    """The problem on the box of a size preset, with optional parameter changes."""
    return Problem(n_pix=SIZES[size]["n_pix"]).with_(**changes)


class NeuralPosterior:
    """Features of the maps, then the encoder and the flow: q(u | maps)."""

    def __init__(self, features: Features, network: Posterior, config: dict):
        self.features, self.network, self.config = features, network, config

    def to(self, device) -> "NeuralPosterior":
        self.network.to(device)
        return self

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.network.parameters())

    @property
    def device(self) -> torch.device:
        return next(self.network.parameters()).device

    def log_prob(self, u: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
        return self.network.log_prob(u, self.features(maps))

    def log_prob_at(self, maps: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """log q at many points u (K, 2) given the first map of maps (1, 2, N, N)."""
        context = self.network.encoder(self.features(maps[:1]))
        return self.network.flow.log_prob(u, context.expand(len(u), -1))

    def sample(self, maps: torch.Tensor, count: int, generator=None):
        """Samples (batch, count, 2) in unit coordinates and their log density."""
        return self.network.sample(self.features(maps), count, generator)


def build_posterior(
    problem: Problem, lat: Lattice, kind: str, tracers: str, size: str = "full"
) -> NeuralPosterior:
    """An untrained posterior for maps or spectra of the chosen tracers."""
    s = SIZES[size]
    features = Features(problem, lat, kind, tracers, s["bins"])
    if kind == "maps":
        encoder = MapEncoder(features.n_in, s["widths"], s["hidden"], s["out"])
    else:
        encoder = SpectraEncoder(features.n_in, s["width"], s["out"])
    flow = ConditionalFlow(s["out"], s["layers"], s["n_bins"], s["hidden"])
    config = dict(kind=kind, tracers=tracers, size=size)
    return NeuralPosterior(features, Posterior(encoder, flow), config)


def save_checkpoint(path, model: NeuralPosterior, **meta) -> None:
    state = {k: v.cpu() for k, v in model.network.state_dict().items()}
    torch.save(dict(config=model.config, state=state, meta=meta), path)


def load_checkpoint(path, problem: Problem, lat: Lattice, device="cpu"):
    """Rebuild a saved posterior on a device: returns (model, meta)."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_posterior(problem, lat, **saved["config"])
    model.network.load_state_dict(saved["state"])
    return model.to(device), saved["meta"]
