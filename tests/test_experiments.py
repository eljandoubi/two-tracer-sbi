import math

import pytest
import torch

from tracersbi.config import Problem
from tracersbi.experiments import (
    box,
    calibrate,
    compare_input_types,
    compare_with_exact,
    draw_test_set,
    exact_grids,
    fisher_table,
    foreground_shift,
    grid_vs_fisher,
    hessian_check,
    load_grids,
    save_grids,
    timing,
)
from tracersbi.lattice import Lattice
from tracersbi.models import build_posterior, problem_for

PROBLEM = problem_for("smoke")
LAT = Lattice(PROBLEM.n_pix)


def flat_model(kind="spectra"):
    return build_posterior(PROBLEM, LAT, kind, "12", "smoke")


class ExactModel:
    """A perfect flow: its density is the exact grid posterior of each map in turn."""

    device = torch.device("cpu")

    def __init__(self, posts):
        self.lo, self.width = box(PROBLEM)
        self.posts, self.i = posts, 0

    def physical(self, u):
        return self.lo + u.double() * self.width

    def log_prob_at(self, maps, u):
        return self.posts[self.i].log_prob(self.physical(u)) + self.width.log().sum()

    def sample(self, maps, count, generator=None):
        x = self.posts[self.i].sample(count, generator)
        return ((x - self.lo) / self.width).float()[None], torch.zeros(1, count)

    def log_prob(self, u, maps):
        out = self.posts[self.i].log_prob(self.physical(u)) + self.width.log().sum()
        self.i += 1
        return out


def test_the_fisher_table_shows_the_degeneracy_the_second_tracer_breaks():
    table = fisher_table(Problem(), Lattice(64))
    assert table["known/12"]["sigma_A"] == pytest.approx(0.077, abs=0.002)
    assert table["known/12"]["sigma_A"] < min(
        table["known/1"]["sigma_A"], table["known/2"]["sigma_A"]
    )
    assert table["b1_free/1"]["degenerate"] and "sigma_A" not in table["b1_free/1"]
    assert not table["b1_free/12"]["degenerate"]
    assert table["b1_free/12"]["sigma_A"] > table["known/12"]["sigma_A"]
    assert table["b1_free/2"]["sigma_A"] == pytest.approx(table["known/2"]["sigma_A"])
    assert all(table[f"both_biases_free/{k}"]["degenerate"] for k in ("1", "2", "12"))
    assert table["foreground_free/1"]["sigma_A"] == table["known/1"]["sigma_A"]
    assert table["foreground_free/2"]["sigma_A"] > table["known/2"]["sigma_A"]
    assert table["known/12"]["sigma_A_over_A"] == table["known/12"]["sigma_A"]


def test_the_fisher_matrix_equals_the_numerical_hessian_for_every_tracer_set():
    out = hessian_check(Problem(n_pix=32), Lattice(32))
    assert set(out) == {"1", "2", "12"}
    assert all(v["max_relative_gap"] < 1e-5 for v in out.values())


def test_the_grid_width_agrees_with_the_fisher_forecast_in_the_check_function():
    out = grid_vs_fisher(Problem(), (0, 1), n_maps=8, seed=0, coarse=32, fine=48)
    assert abs(out["ratio_A"] - 1) < 0.06 and abs(out["ratio_n"] - 1) < 0.06


def test_test_sets_are_fixed_and_a_foreground_shift_changes_only_the_foreground():
    t1, m1 = draw_test_set(PROBLEM, "gaussian", 6, seed=0, chunk=4)
    t2, m2 = draw_test_set(PROBLEM, "gaussian", 6, seed=0, chunk=4)
    t3, _ = draw_test_set(PROBLEM, "gaussian", 6, seed=1, chunk=4)
    assert torch.equal(t1, t2) and torch.equal(m1, m2) and not torch.equal(t1, t3)
    shifted = {
        amp: draw_test_set(PROBLEM, "gaussian", 6, 0, amp, chunk=4)[1]
        for amp in (0.0, 0.5, 1.0)
    }
    assert torch.equal(shifted[0.5], m1)
    assert torch.equal(shifted[0.0][:, 0], m1[:, 0])
    assert not torch.equal(shifted[0.0][:, 1], m1[:, 1])
    step_up, step_down = shifted[1.0] - shifted[0.5], shifted[0.5] - shifted[0.0]
    assert torch.allclose(step_up, step_down, atol=1e-12)


def test_a_flat_posterior_is_calibrated_and_as_wide_as_the_prior():
    theta, maps = draw_test_set(PROBLEM, "gaussian", 300, seed=0)
    out = calibrate(flat_model(), PROBLEM, theta, maps, 100, seed=0)
    assert out["n_maps"] == 300 and out["n_samples"] == 100
    assert out["sbc_A"]["p_value"] > 0.01 and out["sbc_n"]["p_value"] > 0.01
    assert sum(out["rank_hist_A"]) == sum(out["rank_hist_n"]) == 300
    assert len(out["rank_hist_A"]) == 20
    assert out["median_std_A"] == pytest.approx(0.8 / math.sqrt(12), rel=0.05)
    assert out["median_std_n"] == pytest.approx(1.5 / math.sqrt(12), rel=0.05)
    assert out["mean_log_q_truth"] == pytest.approx(0.0, abs=1e-4)
    assert set(out["hpd"]) == {0.5, 0.68, 0.9, 0.95}


def test_a_model_equal_to_the_exact_posterior_has_no_kl_and_unit_ratios():
    theta, maps = draw_test_set(PROBLEM, "gaussian", 6, seed=0)
    posts = exact_grids(PROBLEM, LAT, maps, (0, 1), 24, 32)
    out = compare_with_exact(
        ExactModel(posts),
        PROBLEM,
        posts,
        theta,
        maps,
        4000,
        seed=0,
        n_boot=100,
        per_map=True,
    )
    assert out["mean_kl"] < 1e-4 and abs(out["mean_log_density_gap"]) < 1e-4
    assert out["kl"]["low"] <= out["kl"]["value"] <= out["kl"]["high"]
    each = out["per_map"]
    assert len(each["kl"]) == len(each["exact_std"]) == len(each["flow_std"]) == 6
    assert max(abs(v) for v in each["kl"]) < 1e-3
    for exact, flow in zip(each["exact_std"], each["flow_std"], strict=True):
        assert flow == pytest.approx(exact, rel=0.1)
    for name in ("std_ratio_A", "std_ratio_n", "area_ratio"):
        assert out[name]["value"] == pytest.approx(1.0, abs=0.05)
    assert out["median_flow_std_A"] == pytest.approx(
        out["median_exact_std_A"], rel=0.05
    )


def test_a_flat_model_is_far_from_the_exact_posterior_by_the_known_amount():
    theta, maps = draw_test_set(PROBLEM, "gaussian", 6, seed=0)
    posts = exact_grids(PROBLEM, LAT, maps, (0, 1), 24, 32)
    out = compare_with_exact(flat_model(), PROBLEM, posts, theta, maps, 500, 0, 100)
    assert "per_map" not in out
    log_area = box(PROBLEM)[1].log().sum()
    entropy_gap = [
        (p.mass * (p.density.clamp_min(1e-300).log() + log_area)).sum() for p in posts
    ]
    assert out["mean_kl"] == pytest.approx(sum(entropy_gap).item() / 6, abs=1e-4)
    assert out["std_ratio_A"]["value"] > 1 and out["area_ratio"]["value"] > 1


def test_two_flat_models_do_not_differ_on_the_same_maps():
    theta, maps = draw_test_set(PROBLEM, "lognormal", 20, seed=0)
    out = compare_input_types(
        flat_model("maps"), flat_model("spectra"), PROBLEM, theta, maps, 100, 0, 100
    )
    assert abs(out["elpd_difference"]["value"]) < 1e-4
    assert out["width_ratio_A"]["value"] == pytest.approx(1.0, abs=0.1)
    assert out["maps"]["n_maps"] == out["spectra"]["n_maps"] == 20


def test_the_foreground_shift_reports_each_amplitude_and_both_exact_references():
    amps, grids = (0.0, 0.5, 1.0), {}
    for amp in amps:
        theta, maps = draw_test_set(PROBLEM, "gaussian", 5, seed=0, fg_amp=amp)
        grids[(amp, "oracle")] = exact_grids(
            PROBLEM, LAT, maps, (0, 1), 16, 24, {"F": amp}
        )
        grids[(amp, "fixed")] = exact_grids(PROBLEM, LAT, maps, (0, 1), 16, 24)
    out = foreground_shift(flat_model(), PROBLEM, amps, 5, 0, 20, 30, grids, 20)
    assert list(out) == ["0.0", "0.5", "1.0"]
    names = ("oracle", "fixed")
    kl = {a: {n: out[a][n]["flow_vs_exact"]["mean_kl"] for n in names} for a in out}
    assert kl["0.5"]["oracle"] == pytest.approx(kl["0.5"]["fixed"])
    assert kl["1.0"]["oracle"] != pytest.approx(kl["1.0"]["fixed"])
    assert set(out["1.0"]["fixed"]["exact"]) == {"pit_A", "pit_n", "hpd"}


def test_saved_grids_come_back_with_the_same_moments(tmp_path):
    _, maps = draw_test_set(PROBLEM, "gaussian", 3, seed=0)
    posts = exact_grids(PROBLEM, LAT, maps, (0, 1), 16, 24)
    save_grids(tmp_path / "g.pt", posts)
    again = load_grids(tmp_path / "g.pt")
    for a, b in zip(posts, again, strict=True):
        assert torch.allclose(a.mean(), b.mean(), atol=1e-6)
        assert torch.allclose(a.std(), b.std(), rtol=1e-5)


def test_timing_reports_every_cost_on_a_tiny_problem():
    out = timing(
        PROBLEM, "smoke", "cpu", batch=8, repeats=2, n_samples=20, grid=(16, 24)
    )
    assert out["device"] == "cpu" and out["exact_grid_seconds"] > 0
    for kind in ("maps", "spectra"):
        row = out[kind]
        assert row["train_seconds_per_step"] >= row["simulate_seconds_per_batch"] > 0
        assert row["seconds_per_1000_samples"] > 0 and row["parameters"] > 0
