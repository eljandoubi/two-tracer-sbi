import pytest
import torch

from tracersbi.config import Problem
from tracersbi.simulator import Simulator


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_prior_draws_fill_the_box_and_round_trip():
    sim = Simulator(Problem(n_pix=16))
    theta = sim.sample_prior(2000, gen(1))
    assert theta.shape == (2000, 2) and theta.dtype == torch.float64
    assert (theta[:, 0] >= 0.6).all() and (theta[:, 0] <= 1.4).all()
    assert (theta[:, 1] >= -1.75).all() and (theta[:, 1] <= -0.25).all()
    assert abs(theta[:, 0].mean() - 1.0) < 0.03 and abs(theta[:, 1].mean() + 1.0) < 0.05
    u = sim.to_unit(theta)
    assert u.min() >= 0 and u.max() <= 1
    assert torch.allclose(sim.from_unit(u), theta)


@pytest.mark.parametrize("kind", ["gaussian", "lognormal"])
def test_maps_have_two_channels_zero_mean_and_are_reproducible(kind):
    sim = Simulator(Problem(n_pix=16), kind)
    theta = sim.sample_prior(5, gen(2))
    a = sim.simulate(theta, gen(3))
    b = sim.simulate(theta, gen(3))
    assert a.shape == (5, 2, 16, 16) and a.dtype == torch.float64
    assert torch.equal(a, b)
    assert a.mean(dim=(-2, -1)).abs().max() < 1e-12


def test_unknown_field_kind_is_refused():
    with pytest.raises(ValueError):
        Simulator(Problem(n_pix=16), "cubic")


def test_foreground_shift_changes_only_the_foreground_of_tracer_two():
    sim = Simulator(Problem(n_pix=16))
    theta = sim.sample_prior(4, gen(1))
    m0 = sim.simulate(theta, gen(2), fg_amp=0.0)
    m1 = sim.simulate(theta, gen(2), fg_amp=0.5)
    m2 = sim.simulate(theta, gen(2), fg_amp=1.0)
    assert torch.equal(m0[:, 0], m1[:, 0]) and torch.equal(m0[:, 0], m2[:, 0])
    assert torch.allclose(m2[:, 1] - m0[:, 1], 2 * (m1[:, 1] - m0[:, 1]), atol=1e-12)
    assert (m1[:, 1] - m0[:, 1]).abs().max() > 0.1


@pytest.mark.parametrize("kind", ["gaussian", "lognormal"])
@pytest.mark.parametrize("corr", [0.3, 0.8])
def test_noise_free_tracers_have_the_exact_cross_correlation(kind, corr):
    n_maps = 500
    problem = Problem(n_pix=16, corr=corr, noise_scale=0.0, fg_amp=0.0)
    sim = Simulator(problem, kind)
    theta = torch.tensor([[1.0, -1.0]]).repeat(n_maps, 1)
    z = sim.lat.modes(sim.simulate(theta, gen(7)))
    w = sim.lat.mode_weight
    cross = (z[:, 0] * z[:, 1].conj()).real
    auto1, auto2 = z[:, 0].abs() ** 2, z[:, 1].abs() ** 2
    total = (w * cross).sum() / ((w * auto1).sum() * (w * auto2).sum()).sqrt()
    assert abs(total - corr) < 0.01
    cross_s = sim.lat.shell_sum(cross).sum(0)
    auto1_s = sim.lat.shell_sum(auto1).sum(0)
    auto2_s = sim.lat.shell_sum(auto2).sum(0)
    per_shell = cross_s / (auto1_s * auto2_s).sqrt()
    n_eff = n_maps * sim.lat.shell_weight
    tolerance = 6 * (1 - corr**2) / n_eff.sqrt() + 2e-3
    assert ((per_shell - corr).abs() < tolerance).all()


def test_noise_only_maps_have_the_requested_pixel_variance():
    problem = Problem(n_pix=16, fg_amp=0.0)
    sim = Simulator(problem)
    theta = torch.tensor([[1e-9, -1.0]]).repeat(300, 1)
    var = sim.simulate(theta, gen(3)).pow(2).mean(dim=(0, 2, 3))
    factor = (16**2 - 1) / 16**2
    assert abs(var[0] / (problem.shot * factor) - 1) < 0.03
    assert abs(var[1] / (problem.thermal * factor) - 1) < 0.03


def test_foreground_only_maps_follow_the_steep_power_law():
    n_maps = 400
    problem = Problem(n_pix=16, noise_scale=0.0, fg_amp=0.7)
    sim = Simulator(problem)
    theta = torch.tensor([[1e-9, -1.0]]).repeat(n_maps, 1)
    z = sim.lat.modes(sim.simulate(theta, gen(5)))[:, 1]
    est = sim.lat.shell_sum(z.abs() ** 2).sum(0) / (n_maps * sim.lat.shell_weight)
    target = 0.7**2 * (sim.lat.shell_kappa / problem.pivot) ** (-problem.fg_slope)
    sigma = 1 / (n_maps * sim.lat.shell_weight).sqrt()
    assert ((est / target - 1).abs() < 5 * sigma).all()
