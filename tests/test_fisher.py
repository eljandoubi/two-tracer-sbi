import pytest
import torch

from tracersbi.config import Problem
from tracersbi.fisher import (
    PARAMS,
    covariance_entries,
    expected_nll,
    fiducial,
    fisher_matrix,
    forecast,
)
from tracersbi.lattice import Lattice
from tracersbi.simulator import Simulator

TRACER_SETS = [(0,), (1,), (0, 1)]


def hessian(fn, theta, names, h=2e-4):
    n = len(names)
    out = torch.zeros(n, n, dtype=torch.float64)

    def at(shifts):
        return fn({**theta, **{k: theta[k] + s for k, s in shifts.items()}})

    for i, p in enumerate(names):
        for j, q in enumerate(names):
            if i == j:
                out[i, j] = (at({p: h}) - 2 * fn(theta) + at({p: -h})) / h**2
            else:
                out[i, j] = (
                    at({p: h, q: h})
                    - at({p: h, q: -h})
                    - at({p: -h, q: h})
                    + at({p: -h, q: -h})
                ) / (4 * h**2)
    return out


@pytest.mark.parametrize("tracers", TRACER_SETS)
def test_fisher_matrix_equals_the_numerical_hessian_of_the_expected_nll(tracers):
    problem = Problem(n_pix=32)
    lat = Lattice(32)
    truth = fiducial(problem)
    exact = fisher_matrix(problem, lat, PARAMS, tracers)

    def nll(theta):
        return expected_nll(problem, lat, theta, truth, tracers)

    numeric = hessian(nll, truth, PARAMS)
    assert exact.abs().max() > 0
    assert torch.allclose(exact, numeric, rtol=1e-5, atol=1e-6 * exact.abs().max())


def test_fisher_matrix_is_symmetric_and_positive_semidefinite():
    problem = Problem(n_pix=16)
    lat = Lattice(16)
    f = fisher_matrix(problem, lat, PARAMS, (0, 1))
    assert torch.allclose(f, f.T)
    assert torch.linalg.eigvalsh(f).min() > -1e-8 * f.abs().max()


def test_noise_free_single_tracer_amplitude_error_is_one_over_root_of_mode_count():
    problem = Problem(n_pix=32, noise_scale=0.0, fg_amp=0.0)
    lat = Lattice(32)
    f = fisher_matrix(problem, lat, ("A",), (0,))
    expected = (32**2 - 1) / 2 / problem.fid_a**2
    assert abs(f[0, 0].item() / expected - 1) < 1e-12


def test_forecast_on_known_matrices():
    out = forecast(
        torch.tensor([[4.0, 0.0], [0.0, 1.0]], dtype=torch.float64), ("A", "n")
    )
    assert abs(out["sigma_A"] - 0.5) < 1e-12 and abs(out["sigma_n"] - 1.0) < 1e-12
    assert abs(out["corr"]) < 1e-12
    assert forecast(torch.ones(2, 2, dtype=torch.float64), ("A", "n")) is None


def test_forecast_of_two_tracers_matches_an_independent_implementation():
    problem = Problem()
    lat = Lattice(64)
    # reference values from a separate numpy implementation over all 2049 modes
    known = {(0,): (0.105, 0.112), (1,): (0.112, 0.112), (0, 1): (0.077, 0.076)}
    for tracers, (sig_a, sig_n) in known.items():
        out = forecast(fisher_matrix(problem, lat, ("A", "n"), tracers), ("A", "n"))
        assert abs(out["sigma_A"] / sig_a - 1) < 0.015
        assert abs(out["sigma_n"] / sig_n - 1) < 0.015
    both = forecast(fisher_matrix(problem, lat, ("A", "n"), (0, 1)), ("A", "n"))
    assert both["sigma_A"] < 0.8 * 0.105 and both["sigma_n"] < 0.8 * 0.112


def test_free_bias_is_degenerate_for_one_tracer_and_not_for_two():
    problem = Problem(n_pix=32)
    lat = Lattice(32)
    free = ("A", "n", "b1")
    assert forecast(fisher_matrix(problem, lat, free, (0,)), free) is None
    assert forecast(fisher_matrix(problem, lat, free, (1,)), free) is None
    nuisance = forecast(fisher_matrix(problem, lat, free, (0, 1)), free)
    known = forecast(fisher_matrix(problem, lat, ("A", "n"), (0, 1)), ("A", "n"))
    assert nuisance is not None and nuisance["sigma_A"] > 1.05 * known["sigma_A"]


def shell_means(lat, z, n_maps):
    n_eff = n_maps * lat.shell_weight
    s11 = lat.shell_sum(z[:, 0].abs() ** 2).sum(0) / n_eff
    s22 = lat.shell_sum(z[:, 1].abs() ** 2).sum(0) / n_eff
    s12 = lat.shell_sum((z[:, 0] * z[:, 1].conj()).real).sum(0) / n_eff
    return s11, s22, s12, n_eff


def test_gaussian_maps_follow_the_covariance_used_by_the_likelihood():
    n_maps = 400
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    theta = torch.tensor([[problem.fid_a, problem.fid_n]]).repeat(n_maps, 1)
    z = sim.lat.modes(sim.simulate(theta, torch.Generator().manual_seed(11)))
    s11, s22, s12, n_eff = shell_means(sim.lat, z, n_maps)
    c11, c12, c22 = covariance_entries(problem, sim.lat.shell_kappa, fiducial(problem))
    for got, want, var in (
        (s11, c11, c11**2),
        (s22, c22, c22**2),
        (s12, c12, (c11 * c22 + c12**2) / 2),
    ):
        assert ((got - want).abs() < 5 * (var / n_eff).sqrt()).all()


def test_lognormal_maps_follow_the_same_covariance_on_average():
    n_maps = 400
    problem = Problem(n_pix=16)
    sim = Simulator(problem, "lognormal")
    theta = torch.tensor([[problem.fid_a, problem.fid_n]]).repeat(n_maps, 1)
    z = sim.lat.modes(sim.simulate(theta, torch.Generator().manual_seed(12)))
    s11, s22, s12, _ = shell_means(sim.lat, z, n_maps)
    c11, c12, c22 = covariance_entries(problem, sim.lat.shell_kappa, fiducial(problem))
    bins = torch.bucketize(sim.lat.shell_kappa, torch.tensor([2.5, 4.0, 6.0]))
    w = sim.lat.shell_weight
    for got, want in ((s11, c11), (s22, c22), (s12, c12)):
        for b in range(4):
            sel = bins == b
            ratio = (got[sel] * w[sel]).sum() / (want[sel] * w[sel]).sum()
            assert abs(ratio - 1) < 0.06
