from functools import partial

import pytest
import torch

from tracersbi.config import Problem
from tracersbi.exact import ShellStats, log_likelihood, log_likelihood_grid
from tracersbi.fisher import covariance_entries, fiducial, fisher_matrix
from tracersbi.simulator import Simulator


def brute_force(problem, lat, maps, theta, tracers):
    """Sum over every independent mode, no shell grouping."""
    z = lat.modes(maps)[0]
    c11, c12, c22 = covariance_entries(problem, lat.mode_kappa, theta)
    idx = list(tracers)
    total = 0.0
    for k in range(lat.n_modes):
        cov = torch.tensor([[c11[k], c12[k]], [c12[k], c22[k]]], dtype=torch.float64)
        cov = cov[idx][:, idx]
        zk = z[idx, k]
        quad = (zk.conj() @ torch.linalg.solve(cov.to(zk.dtype), zk)).real
        total += lat.mode_weight[k] * (torch.logdet(cov) + quad)
    return -total


@pytest.mark.parametrize("tracers", [(0,), (1,), (0, 1)])
def test_shell_statistics_reproduce_the_sum_over_modes(tracers):
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    gen = torch.Generator().manual_seed(2)
    maps = sim.simulate(sim.sample_prior(1, gen), gen)
    stats = ShellStats.from_maps(sim.lat, maps)
    theta = {**fiducial(problem), "A": 1.2, "n": -0.7}
    fast = log_likelihood(problem, sim.lat, stats[0], theta, tracers)
    slow = brute_force(problem, sim.lat, maps, theta, tracers)
    assert abs(fast.item() - slow.item()) < 1e-9 * abs(slow.item())


def test_grid_values_equal_pointwise_values_and_a_list_of_tracers_works():
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    gen = torch.Generator().manual_seed(3)
    stats = ShellStats.from_maps(sim.lat, sim.simulate(sim.sample_prior(1, gen), gen))
    a = torch.tensor([0.8, 1.0, 1.3], dtype=torch.float64)
    n = torch.tensor([-1.5, -0.5], dtype=torch.float64)
    grid = log_likelihood_grid(problem, sim.lat, stats[0], a, n, [0, 1], chunk=2)
    for i in range(3):
        for j in range(2):
            theta = {**fiducial(problem), "A": a[i], "n": n[j]}
            point = log_likelihood(problem, sim.lat, stats[0], theta, (0, 1))
            assert abs(grid[i, j] - point) < 1e-9


def test_score_has_zero_mean_and_observed_information_matches_the_fisher_matrix():
    n_maps = 60
    problem = Problem(n_pix=32)
    sim = Simulator(problem)
    truth = torch.tensor([problem.fid_a, problem.fid_n], dtype=torch.float64)
    maps = sim.simulate(truth.repeat(n_maps, 1), torch.Generator().manual_seed(8))
    stats = ShellStats.from_maps(sim.lat, maps)

    def nll(v, i):
        theta = {**fiducial(problem), "A": v[0], "n": v[1]}
        return -log_likelihood(problem, sim.lat, stats[i], theta)

    scores, infos = [], []
    for i in range(n_maps):
        one = partial(nll, i=i)
        scores.append(torch.autograd.functional.jacobian(one, truth))
        infos.append(torch.autograd.functional.hessian(one, truth))
    scores, mean_info = torch.stack(scores), torch.stack(infos).mean(0)
    stderr = scores.std(0) / n_maps**0.5
    assert (scores.mean(0).abs() < 4 * stderr).all()
    fisher = fisher_matrix(problem, sim.lat, ("A", "n"), (0, 1))
    assert torch.linalg.norm(mean_info - fisher) < 0.04 * torch.linalg.norm(fisher)
