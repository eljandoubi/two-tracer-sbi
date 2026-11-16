import pytest
import torch

from tracersbi.fields import (
    gaussian_field,
    lognormal_field,
    lognormal_parent,
    lognormal_power_error,
    power_law,
)
from tracersbi.lattice import Lattice

CORNERS = [(1.4, -0.25), (1.4, -1.75), (0.6, -1.75), (0.6, -0.25), (1.0, -1.0)]


@pytest.mark.parametrize("n_pix", [16, 32])
@pytest.mark.parametrize("amp,index", CORNERS)
def test_lognormal_lattice_power_matches_the_target(n_pix, amp, index):
    lat = Lattice(n_pix)
    power = power_law(lat, amp, index, n_pix / 8)
    assert lognormal_power_error(power).item() < 2e-3


@pytest.mark.parametrize("amp,index", CORNERS)
def test_only_the_mean_mode_of_the_parent_needs_clipping(amp, index):
    lat = Lattice(16)
    power = power_law(lat, amp, index, 2.0)
    raw = torch.fft.fft2(torch.log1p(torch.fft.ifft2(power).real)).real
    negative = raw < 0
    assert negative[0, 0, 0] and negative.sum() == 1
    parent, variance = lognormal_parent(power)
    assert (parent >= 0).all() and parent[0, 0, 0] == 0
    assert abs(variance.item() - parent.sum().item() / 16**2) < 1e-12


def test_lognormal_two_point_function_follows_the_usual_mapping():
    lat = Lattice(16)
    power = power_law(lat, 1.2, -1.0, 2.0)
    xi = torch.fft.ifft2(power).real
    parent, _ = lognormal_parent(power)
    xi_ln = torch.expm1(torch.fft.ifft2(parent).real)
    mean_log = torch.log1p(xi).mean()
    assert torch.allclose(xi_ln, (1 + xi) * torch.exp(-mean_log) - 1, atol=1e-10)
    assert abs(mean_log) < 5e-3
    assert (xi_ln - xi).abs().max() < 5e-3 * xi[0, 0, 0]


def test_simulated_lognormal_maps_have_the_target_spectrum():
    n_maps = 500
    lat = Lattice(16)
    power = power_law(lat, torch.full((n_maps,), 1.1), torch.full((n_maps,), -1.0), 2.0)
    x = lognormal_field(power, torch.Generator().manual_seed(3))
    z = lat.modes(x)
    est = torch.zeros(lat.n_shells, dtype=torch.float64)
    est.index_add_(0, lat.shell_of_mode, (z.abs() ** 2 * lat.mode_weight).sum(0))
    est = est / (n_maps * lat.shell_weight)
    target = power_law(lat, 1.1, -1.0, 2.0)[0][lat.mask]
    shell_power = torch.zeros(lat.n_shells, dtype=torch.float64)
    shell_power.index_add_(0, lat.shell_of_mode, target * lat.mode_weight)
    shell_power = shell_power / lat.shell_weight
    bins = torch.bucketize(lat.shell_kappa, torch.tensor([2.5, 4.0, 6.0]))
    for b in range(4):
        w = lat.shell_weight[bins == b]
        got = (est[bins == b] * w).sum() / w.sum()
        want = (shell_power[bins == b] * w).sum() / w.sum()
        assert abs(got / want - 1) < 0.05


def test_lognormal_field_is_positive_skewed_and_gaussian_one_is_not():
    n_maps = 300
    lat = Lattice(16)
    power = power_law(lat, torch.full((n_maps,), 1.2), torch.full((n_maps,), -1.0), 2.0)
    gen = torch.Generator().manual_seed(4)
    ln = lognormal_field(power, gen)
    ga = gaussian_field(power, gen)

    def skew(x):
        d = x - x.mean()
        return (d**3).mean() / (d**2).mean() ** 1.5

    assert (ln > -1).all()
    assert abs(ln.mean()) < 0.05
    assert skew(ln) > 0.8
    assert abs(skew(ga)) < 0.2


def test_lognormal_refuses_an_impossible_spectrum():
    lat = Lattice(16)
    with pytest.raises(ValueError):
        lognormal_field(power_law(lat, 500.0, -0.5, 2.0))
