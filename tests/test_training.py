import math

import pytest
import torch

from tracersbi.models import build_posterior, problem_for
from tracersbi.simulator import Simulator
from tracersbi.training import learning_rate, mean_nll, train, validation_set

PROBLEM = problem_for("smoke")


def setup(kind="spectra", tracers="12", seed=0):
    torch.manual_seed(seed)
    sim = Simulator(PROBLEM)
    return sim, build_posterior(PROBLEM, sim.lat, kind, tracers, "smoke")


def test_learning_rate_warms_up_then_follows_a_cosine():
    lr, end, total, warmup = 1e-3, 1e-5, 1000, 100
    rates = [learning_rate(s, total, lr, end, warmup) for s in range(total)]
    assert rates[0] == pytest.approx(lr / warmup)
    up = zip(rates[: warmup - 1], rates[1:warmup], strict=True)
    down = zip(rates[warmup - 1 : -1], rates[warmup:], strict=True)
    assert all(b > a for a, b in up)
    assert all(b < a for a, b in down)
    assert rates[-1] == pytest.approx(end, rel=1e-3)


def test_the_validation_set_is_fixed_by_its_seed():
    sim, model = setup()
    a = validation_set(sim, model, 40, seed=7, chunk=16)
    b = validation_set(sim, model, 40, seed=7, chunk=16)
    c = validation_set(sim, model, 40, seed=8, chunk=16)
    assert a[0].shape == (40, 2) and a[1].shape == (40, model.features.n_in)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


def test_training_on_spectra_beats_the_flat_posterior():
    sim, model = setup()
    out = train(
        sim, model, steps=150, batch=64, lr=3e-3, val_size=256, val_every=50, warmup=20
    )
    assert out["summary"]["best_val_nll"] < -0.3
    assert out["summary"]["skipped_steps"] == 0
    assert [h["step"] for h in out["history"]] == [50, 100, 150]
    assert out["summary"]["parameters"] == model.n_parameters


def test_a_step_with_a_non_finite_loss_is_skipped_and_counted():
    sim, model = setup()
    real, calls = model.network.log_prob, []

    def flaky(u, x):
        calls.append(1)
        out = real(u, x)
        return out * math.nan if len(calls) == 4 else out

    model.network.log_prob = flaky
    out = train(sim, model, steps=10, batch=16, val_size=32, val_every=100, warmup=2)
    assert out["summary"]["skipped_steps"] == 1 and out["summary"]["steps"] == 10
    assert all(torch.isfinite(p).all() for p in model.network.parameters())


def test_the_best_validation_weights_are_restored():
    sim, model = setup(seed=3)
    out = train(
        sim, model, steps=60, batch=32, val_size=128, val_every=20, warmup=5, seed=3
    )
    val = validation_set(sim, model, 128, seed=3 + 20_000)
    best = min(h["val_nll"] for h in out["history"])
    assert out["summary"]["best_val_nll"] == best
    assert mean_nll(model, val) == pytest.approx(best, abs=1e-5)


def test_the_minutes_budget_sets_the_number_of_steps():
    sim, model = setup()
    logged = []
    out = train(
        sim,
        model,
        steps=5,
        batch=32,
        val_size=64,
        val_every=1000,
        warmup=5,
        minutes=0.03,
        log=logged.append,
    )
    planned = [r["planned_steps"] for r in logged if "planned_steps" in r]
    assert len(planned) == 1 and planned[0] >= 31
    assert out["summary"]["steps"] == planned[0]
    assert out["summary"]["seconds"] < 30


def test_training_runs_on_maps_too():
    sim, model = setup("maps", "12")
    out = train(sim, model, steps=4, batch=8, val_size=16, val_every=4, warmup=2)
    assert math.isfinite(out["summary"]["best_val_nll"])
