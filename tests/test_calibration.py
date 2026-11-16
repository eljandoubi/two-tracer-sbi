import pytest
import torch

from tracersbi.config import Problem
from tracersbi.exact import GridPosterior, ShellStats, grid_posterior
from tracersbi.metrics import hpd_coverage, joint_ranks, pit_ks, rank_ks, sbc_ranks
from tracersbi.simulator import Simulator

PROBLEM = Problem(n_pix=32, noise_scale=0.02)  # sharp posteriors: a test with power
N_MAPS = 200
TRACERS = {"1": (0,), "2": (1,), "12": (0, 1)}


@pytest.fixture(scope="module", params=list(TRACERS))
def exact(request):
    """Prior draws, and the exact grid posterior of the maps drawn from each."""
    sim = Simulator(PROBLEM)
    gen = torch.Generator().manual_seed(11)
    theta = sim.sample_prior(N_MAPS, gen)
    stats = ShellStats.from_maps(sim.lat, sim.simulate(theta, gen))
    tracers = TRACERS[request.param]
    posts = [
        grid_posterior(PROBLEM, sim.lat, stats[i], tracers, coarse=48, fine=48)
        for i in range(N_MAPS)
    ]
    return theta, posts


def tempered(post, power):
    """The same posterior to a power: below 1 it is too wide, above 1 too narrow."""
    log_post = power * post.density.clamp_min(1e-300).log()
    return GridPosterior(post.a, post.n, log_post)


def pit(theta, posts):
    return torch.cat([p.cdf(theta[i : i + 1]) for i, p in enumerate(posts)])


def test_the_exact_posterior_passes_the_calibration_test(exact):
    theta, posts = exact
    values = pit(theta, posts)
    assert pit_ks(values[:, 0])["p_value"] > 0.01
    assert pit_ks(values[:, 1])["p_value"] > 0.01


def test_ranks_and_coverage_of_samples_from_the_exact_posterior(exact):
    theta, posts = exact
    gen = torch.Generator().manual_seed(12)
    n_samples = 200
    ranks, lq_true, lq_samples = [], [], []
    for i, post in enumerate(posts):
        x = post.sample(n_samples, gen)
        ranks.append(sbc_ranks(theta[i : i + 1], x[None]))
        lq_true.append(post.log_prob(theta[i : i + 1]))
        lq_samples.append(post.log_prob(x)[None])
    ranks = torch.cat(ranks)
    lq_true, lq_samples = torch.cat(lq_true), torch.cat(lq_samples)
    for k in range(2):
        assert rank_ks(ranks[:, k], n_samples)["p_value"] > 0.01
    assert rank_ks(joint_ranks(lq_true, lq_samples), n_samples)["p_value"] > 0.01
    for level, share in hpd_coverage(lq_true, lq_samples).items():
        assert abs(share - level) < 0.1


@pytest.mark.parametrize("power", [0.1, 10.0], ids=["too_wide", "too_narrow"])
def test_a_posterior_that_is_too_wide_or_too_narrow_fails_it(exact, power):
    theta, posts = exact
    fill = torch.stack([p.std()[0] for p in posts]).median() / 0.8
    if power < 1 and fill > 0.12:
        pytest.skip("the posterior fills the prior box: a wider one looks the same")
    values = pit(theta, [tempered(p, power) for p in posts])
    assert pit_ks(values[:, 0])["p_value"] < 0.01
    assert pit_ks(values[:, 1])["p_value"] < 0.01
