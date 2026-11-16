import torch

from tracersbi.splines import identity_raw, n_params, rq_forward, rq_inverse

F64 = torch.float64
K = 6


def random_raw(batch, seed=0, scale=1.0, dtype=F64):
    gen = torch.Generator().manual_seed(seed)
    return scale * torch.randn(batch, n_params(K), generator=gen, dtype=dtype)


def test_identity_raw_gives_the_identity_map():
    raw = identity_raw(K).to(F64).expand(5, -1)
    x = torch.rand(5, dtype=F64)
    y, logdet = rq_forward(x, raw, K)
    assert (y - x).abs().max() < 1e-6 and logdet.abs().max() < 1e-6


def test_forward_and_inverse_round_trip_with_opposite_log_determinants():
    x = torch.rand(500, dtype=F64)
    raw = random_raw(500, scale=1.5)
    y, ld = rq_forward(x, raw, K)
    back, ld_back = rq_inverse(y, raw, K)
    assert (back - x).abs().max() < 1e-7
    assert (ld + ld_back).abs().max() < 1e-7


def test_float32_round_trip():
    x = torch.rand(500)
    raw = random_raw(500, dtype=torch.float32)
    y, _ = rq_forward(x, raw, K)
    back, _ = rq_inverse(y, raw, K)
    assert (back - x).abs().max() < 2e-4


def test_log_determinant_matches_a_finite_difference():
    h = 1e-6
    x = 0.02 + 0.96 * torch.rand(300, dtype=F64)
    raw = random_raw(300, seed=1)
    _, ld = rq_forward(x, raw, K)
    up, _ = rq_forward(x + h, raw, K)
    dn, _ = rq_forward(x - h, raw, K)
    assert (torch.log((up - dn) / (2 * h)) - ld).abs().max() < 1e-5


def test_spline_is_monotone_fixes_the_ends_and_integrates_to_one():
    raw = random_raw(1, seed=3, scale=2.0).expand(4001, -1)
    x = torch.linspace(0, 1, 4001, dtype=F64)
    y, ld = rq_forward(x, raw, K)
    assert y[0] == 0 and abs(y[-1] - 1) < 1e-12
    assert (y[1:] >= y[:-1]).all()
    assert abs(torch.trapezoid(torch.exp(ld), x) - 1.0) < 1e-3


def test_inverse_clamps_values_just_outside_the_interval():
    raw = random_raw(2, seed=4)
    x, _ = rq_inverse(torch.tensor([-1e-9, 1.0 + 1e-9], dtype=F64), raw, K)
    assert x[0] == 0.0 and abs(x[1] - 1.0) < 1e-9


def test_bins_of_different_rows_use_their_own_parameters():
    raw = random_raw(2, seed=5, scale=2.0)
    x = torch.tensor([0.4, 0.4], dtype=F64)
    y, _ = rq_forward(x, raw, K)
    single = [rq_forward(x[i : i + 1], raw[i : i + 1], K)[0] for i in range(2)]
    assert torch.allclose(y, torch.cat(single))
    assert abs(y[0] - y[1]) > 1e-3
