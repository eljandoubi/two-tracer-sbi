import math

import pytest
import torch

from tracersbi.exact import GridPosterior
from tracersbi.metrics import (
    LEVELS,
    area_ratio,
    bootstrap,
    hpd_coverage,
    joint_ranks,
    kl_to_exact,
    kolmogorov_pvalue,
    paired_difference,
    pit_ks,
    rank_histogram,
    rank_ks,
    sbc_ranks,
    std_ratio,
)

MEAN = torch.tensor([0.3, -0.2], dtype=torch.float64)
COV = torch.tensor([[0.25, 0.05], [0.05, 0.16]], dtype=torch.float64)


def log_pdf(points, mean, cov):
    d = points - mean
    quad = torch.einsum("ki,ij,kj->k", d, torch.linalg.inv(cov), d)
    return -0.5 * quad - math.log(2 * math.pi) - 0.5 * torch.logdet(cov)


def gaussian_grid(count=321, lo=-4.0, hi=4.0):
    step = (hi - lo) / count
    axis = lo + step * (torch.arange(count, dtype=torch.float64) + 0.5)
    aa, nn = torch.meshgrid(axis, axis, indexing="ij")
    d = torch.stack([aa - MEAN[0], nn - MEAN[1]], -1)
    quad = torch.einsum("...i,ij,...j->...", d, torch.linalg.inv(COV), d)
    return GridPosterior(axis, axis, -0.5 * quad)


def cases(scale=1.0, shift=0.0, count=600, n_samples=200, seed=0):
    """Truths from N(0, I) and a sampler N(shift, scale^2 I) that ignores the data."""
    gen = torch.Generator().manual_seed(seed)
    truth = torch.randn(count, 2, generator=gen, dtype=torch.float64)
    samples = shift + scale * torch.randn(
        count, n_samples, 2, generator=gen, dtype=torch.float64
    )

    def log_q(z):
        quad = (((z - shift) / scale) ** 2).sum(-1)
        return -0.5 * quad - 2 * math.log(scale) - math.log(2 * math.pi)

    return truth, samples, log_q(truth), log_q(samples)


def test_the_kolmogorov_p_value_is_five_percent_at_the_usual_distance():
    assert kolmogorov_pvalue(1.3581 / 1000, 10**6) == pytest.approx(0.05, abs=0.002)
    assert kolmogorov_pvalue(0.0, 100) == 1.0


def test_pit_values_that_are_uniform_pass_and_a_hump_fails():
    gen = torch.Generator().manual_seed(1)
    uniform = torch.rand(500, generator=gen, dtype=torch.float64)
    hump = (torch.rand(500, generator=gen) + torch.rand(500, generator=gen)) / 2
    assert pit_ks(uniform)["p_value"] > 0.01
    assert pit_ks(hump)["p_value"] < 1e-6
    assert pit_ks(torch.zeros(50))["ks"] == pytest.approx(1.0)


def test_ranks_of_a_calibrated_sampler_are_uniform_and_the_coverage_is_nominal():
    truth, samples, lq_truth, lq_samples = cases()
    ranks = sbc_ranks(truth, samples)
    assert ranks.shape == (600, 2) and ranks.max() <= 200
    for k in range(2):
        assert rank_ks(ranks[:, k], 200)["p_value"] > 0.01
    assert rank_ks(joint_ranks(lq_truth, lq_samples), 200)["p_value"] > 0.01
    cover = hpd_coverage(lq_truth, lq_samples)
    assert list(cover) == list(LEVELS)
    for level, share in cover.items():
        assert abs(share - level) < 0.05


def test_the_rank_histogram_counts_every_rank_once_and_is_flat_when_calibrated():
    truth, samples, _, _ = cases()
    hist = rank_histogram(sbc_ranks(truth, samples)[:, 0], 200)
    assert len(hist) == 20 and sum(hist) == 600
    assert 5 < min(hist) and max(hist) < 60
    assert rank_histogram(torch.tensor([0, 200]), 200) == [1] + [0] * 18 + [1]
    wide = rank_histogram(sbc_ranks(*cases(2.0)[:2])[:, 0], 200)
    assert wide[0] < 10 and wide[10] > 40


@pytest.mark.parametrize(
    "scale, shift", [(0.5, 0.0), (2.0, 0.0), (1.0, 1.0)], ids=["narrow", "wide", "bias"]
)
def test_a_wrong_sampler_fails_the_rank_test(scale, shift):
    truth, samples, lq_truth, lq_samples = cases(scale, shift)
    ranks = sbc_ranks(truth, samples)
    assert rank_ks(ranks[:, 0], 200)["p_value"] < 1e-3
    assert rank_ks(joint_ranks(lq_truth, lq_samples), 200)["p_value"] < 1e-3


def test_the_hpd_coverage_falls_for_a_narrow_sampler_and_rises_for_a_wide_one():
    narrow = hpd_coverage(*cases(0.5)[2:])
    wide = hpd_coverage(*cases(2.0)[2:])
    assert narrow[0.9] < 0.6 and wide[0.9] > 0.99
    assert narrow[0.5] < narrow[0.9] < narrow[0.95]


def test_kl_to_the_exact_posterior_matches_the_gaussian_formula():
    post = gaussian_grid()
    cells, _ = post.cells()
    assert abs(kl_to_exact(post, log_pdf(cells, MEAN, COV))) < 1e-4
    mean2 = torch.tensor([0.5, 0.1], dtype=torch.float64)
    cov2 = torch.tensor([[0.4, 0.0], [0.0, 0.3]], dtype=torch.float64)
    inv2 = torch.linalg.inv(cov2)
    gap = mean2 - MEAN
    exact = 0.5 * (
        torch.trace(inv2 @ COV)
        + gap @ inv2 @ gap
        - 2
        + torch.logdet(cov2)
        - torch.logdet(COV)
    )
    got = kl_to_exact(post, log_pdf(cells, mean2, cov2))
    assert got == pytest.approx(exact.item(), abs=2e-3)


def test_width_ratios_of_wider_samples():
    post = gaussian_grid()
    gen = torch.Generator().manual_seed(3)
    z = torch.randn(40000, 2, generator=gen, dtype=torch.float64)
    samples = MEAN + 2.0 * z @ torch.linalg.cholesky(COV).T
    ratio = std_ratio(samples, post)
    assert torch.allclose(ratio, torch.full((2,), 2.0, dtype=ratio.dtype), rtol=0.03)
    assert area_ratio(samples, post) == pytest.approx(4.0, rel=0.05)


def test_bootstrap_interval_of_a_mean_and_a_median():
    x = torch.randn(400, generator=torch.Generator().manual_seed(4))
    mean = bootstrap(x, "mean", generator=torch.Generator().manual_seed(0))
    median = bootstrap(x, "median", generator=torch.Generator().manual_seed(0))
    assert mean["low"] < mean["value"] < mean["high"]
    assert 0.15 < mean["high"] - mean["low"] < 0.25
    assert median["low"] < median["value"] < median["high"]
    assert 0.18 < median["high"] - median["low"] < 0.32
    again = bootstrap(x, "mean", generator=torch.Generator().manual_seed(0))
    assert again == mean


def test_a_paired_difference_is_tighter_than_the_two_spreads_suggest():
    gen = torch.Generator().manual_seed(5)
    shared = 3.0 * torch.randn(300, generator=gen)
    a = shared + 0.1 * torch.randn(300, generator=gen) + 0.2
    b = shared + 0.1 * torch.randn(300, generator=gen)
    out = paired_difference(a, b, generator=torch.Generator().manual_seed(0))
    assert out["low"] > 0.15 and out["high"] < 0.25
    assert out["share_a_larger"] > 0.9
    with pytest.raises(ValueError):
        paired_difference(a, b[:-1])
