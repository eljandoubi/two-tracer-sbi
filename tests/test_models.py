import pytest
import torch

from tracersbi.lattice import Lattice
from tracersbi.models import (
    SIZES,
    build_posterior,
    load_checkpoint,
    problem_for,
    save_checkpoint,
)
from tracersbi.simulator import Simulator

PROBLEM = problem_for("smoke")
LAT = Lattice(PROBLEM.n_pix)


@pytest.fixture(scope="module")
def maps():
    sim = Simulator(PROBLEM)
    gen = torch.Generator().manual_seed(0)
    return sim.simulate(sim.sample_prior(4, gen), gen)


def test_size_presets_set_the_box():
    assert problem_for("smoke").n_pix == SIZES["smoke"]["n_pix"] == 16
    assert problem_for("full", noise_scale=0.1).n_pix == 64
    assert problem_for("full", noise_scale=0.1).noise_scale == 0.1


@pytest.mark.parametrize("kind", ["maps", "spectra"])
@pytest.mark.parametrize("tracers", ["1", "2", "12"])
def test_a_new_posterior_is_flat_and_samples_stay_in_the_unit_square(
    kind, tracers, maps
):
    model = build_posterior(PROBLEM, LAT, kind, tracers, "smoke")
    u = torch.rand(len(maps), 2)
    assert model.log_prob(u, maps).abs().max() < 1e-4
    samples, log_q = model.sample(maps, 7, torch.Generator().manual_seed(1))
    assert samples.shape == (len(maps), 7, 2) and log_q.shape == (len(maps), 7)
    assert samples.min() >= 0 and samples.max() <= 1


def test_density_at_many_points_equals_the_density_given_repeated_maps(maps):
    model = build_posterior(PROBLEM, LAT, "maps", "12", "smoke")
    with torch.no_grad():
        for p in model.network.parameters():
            p.add_(0.2 * torch.randn_like(p))
        u = torch.rand(9, 2)
        many = model.log_prob_at(maps[:1], u)
        repeated = model.log_prob(u, maps[:1].expand(9, -1, -1, -1))
    assert torch.allclose(many, repeated, atol=1e-5)
    assert model.device == torch.device("cpu")


def test_the_full_size_has_the_documented_network():
    model = build_posterior(problem_for("full"), Lattice(64), "maps", "12", "full")
    assert len(model.network.flow.layers) == 6
    assert model.network.flow.config["n_bins"] == 16
    assert model.n_parameters > 100_000


def test_a_checkpoint_restores_the_same_density(tmp_path, maps):
    model = build_posterior(PROBLEM, LAT, "spectra", "12", "smoke")
    with torch.no_grad():
        for p in model.network.parameters():
            p.add_(0.2 * torch.randn_like(p))
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, steps=3)
    again, meta = load_checkpoint(path, PROBLEM, LAT)
    u = torch.rand(len(maps), 2)
    assert meta == dict(steps=3)
    assert again.config == model.config
    assert torch.allclose(again.log_prob(u, maps), model.log_prob(u, maps))
