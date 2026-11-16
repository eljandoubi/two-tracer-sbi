import math

import pytest
import torch

from tracersbi.config import Problem
from tracersbi.exact import GridPosterior, ShellStats, grid_posterior
from tracersbi.fisher import fisher_matrix, forecast
from tracersbi.simulator import Simulator

MEAN = torch.tensor([0.3, -0.2], dtype=torch.float64)
COV = torch.tensor([[0.25, 0.05], [0.05, 0.16]], dtype=torch.float64)


def gaussian_grid(count=321, lo=-4.0, hi=4.0):
    step = (hi - lo) / count
    axis = lo + step * (torch.arange(count, dtype=torch.float64) + 0.5)
    aa, nn = torch.meshgrid(axis, axis, indexing="ij")
    d = torch.stack([aa - MEAN[0], nn - MEAN[1]], -1)
    quad = torch.einsum("...i,ij,...j->...", d, torch.linalg.inv(COV), d)
    return GridPosterior(axis, axis, -0.5 * quad)


def log_pdf(points):
    d = points - MEAN
    quad = torch.einsum("ki,ij,kj->k", d, torch.linalg.inv(COV), d)
    return -0.5 * quad - math.log(2 * math.pi) - 0.5 * torch.logdet(COV)


def test_moments_density_and_cdf_of_a_gaussian_on_the_grid():
    post = gaussian_grid()
    assert abs(post.mass.sum() - 1) < 1e-12
    assert torch.allclose(post.mean(), MEAN, atol=1e-4)
    assert torch.allclose(post.cov(), COV, atol=1e-4)
    assert torch.allclose(post.std(), COV.diagonal().sqrt(), atol=1e-4)
    points = MEAN + 0.4 * torch.randn(
        500, 2, generator=torch.Generator().manual_seed(1)
    )
    points = points.double()
    assert (post.log_prob(points) - log_pdf(points)).abs().max() < 5e-3
    cdf = post.cdf(points)
    for k in range(2):
        z = (points[:, k] - MEAN[k]) / COV[k, k].sqrt()
        assert (cdf[:, k] - 0.5 * (1 + torch.erf(z / math.sqrt(2)))).abs().max() < 2e-3


def test_density_is_floored_outside_the_grid_and_cdf_saturates():
    post = gaussian_grid()
    far = torch.tensor([[5.0, 0.0], [0.0, -5.0]], dtype=torch.float64)
    assert (post.log_prob(far) < -600).all()
    cdf = post.cdf(torch.tensor([[-9.0, 9.0]], dtype=torch.float64))
    assert cdf[0, 0] == 0.0 and cdf[0, 1] == 1.0


def test_samples_follow_the_grid_distribution():
    post = gaussian_grid()
    x = post.sample(40000, torch.Generator().manual_seed(2))
    assert x.shape == (40000, 2)
    assert (x.mean(0) - MEAN).abs().max() < 0.01
    assert torch.allclose(torch.cov(x.T), COV, atol=0.01)


def test_fine_window_lies_inside_the_prior_box():
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    gen = torch.Generator().manual_seed(4)
    theta = torch.tensor([[1.38, -1.7]], dtype=torch.float64)
    stats = ShellStats.from_maps(sim.lat, sim.simulate(theta, gen))
    post = grid_posterior(problem, sim.lat, stats[0], coarse=24, fine=32)
    assert post.a[0] - post.da / 2 >= problem.a_range[0] - 1e-9
    assert post.a[-1] + post.da / 2 <= problem.a_range[1] + 1e-9
    assert post.n[0] - post.dn / 2 >= problem.n_range[0] - 1e-9
    assert post.n[-1] + post.dn / 2 <= problem.n_range[1] + 1e-9
    assert abs(post.mass.sum() - 1) < 1e-12


def test_window_has_a_minimum_width_even_for_a_sharp_posterior():
    problem = Problem(n_pix=32, noise_scale=0.0, fg_amp=0.0)
    sim = Simulator(problem)
    theta = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    stats = ShellStats.from_maps(
        sim.lat, sim.simulate(theta, torch.Generator().manual_seed(5))
    )
    post = grid_posterior(problem, sim.lat, stats[0], (0, 1), coarse=24, fine=32)
    width = post.a[-1] - post.a[0] + post.da
    assert width >= 0.02 * (problem.a_range[1] - problem.a_range[0]) - 1e-9


@pytest.mark.parametrize("tracers", [(0,), (1,), (0, 1)])
def test_grid_width_agrees_with_the_fisher_forecast_on_a_wide_prior(tracers):
    problem = Problem(a_range=(0.2, 1.8), n_range=(-2.2, 0.2))
    sim = Simulator(problem)
    n_maps = 30
    truth = torch.tensor([problem.fid_a, problem.fid_n], dtype=torch.float64)
    maps = sim.simulate(truth.repeat(n_maps, 1), torch.Generator().manual_seed(6))
    stats = ShellStats.from_maps(sim.lat, maps)
    widths = torch.stack(
        [
            grid_posterior(
                problem, sim.lat, stats[i], tracers, coarse=48, fine=64, width=7.0
            ).std()
            for i in range(n_maps)
        ]
    )
    fisher = fisher_matrix(problem, sim.lat, ("A", "n"), tracers)
    expect = forecast(fisher, ("A", "n"))
    assert abs(widths[:, 0].mean() / expect["sigma_A"] - 1) < 0.05
    assert abs(widths[:, 1].mean() / expect["sigma_n"] - 1) < 0.05
