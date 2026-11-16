import pytest
import torch

from tracersbi.fields import gaussian_field, power_law
from tracersbi.lattice import Lattice


@pytest.mark.parametrize("n_pix", [8, 16, 64])
def test_independent_modes_carry_n_squared_minus_one_degrees_of_freedom(n_pix):
    lat = Lattice(n_pix)
    assert 2 * lat.weight.sum().item() == n_pix**2 - 1
    assert (lat.weight[lat.mask] == lat.mode_weight).all()
    assert lat.shell_weight.sum().item() == lat.weight.sum().item()


def test_real_modes_are_the_three_nyquist_modes():
    lat = Lattice(16)
    assert int((lat.weight == 0.5).sum()) == 3
    assert lat.weight[8, 0] == lat.weight[0, 8] == lat.weight[8, 8] == 0.5
    assert lat.weight[0, 0] == 0.0


def test_each_conjugate_pair_is_counted_once():
    lat = Lattice(16)
    neg = (-torch.arange(16)) % 16
    twin = lat.weight[neg][:, neg]
    counted = (lat.weight == 1.0).int() + (twin == 1.0).int()
    assert (counted <= 1).all()
    assert int((counted == 1).sum()) == 16**2 - 4
    assert int((lat.weight == 1.0).sum()) == (16**2 - 4) // 2


def test_power_law_has_no_mean_and_the_right_shape():
    lat = Lattice(16)
    p = power_law(lat, torch.tensor([2.0]), torch.tensor([-1.0]), pivot=2.0)[0]
    assert p[0, 0] == 0.0
    assert abs(p[2, 0].item() - 2.0) < 1e-12
    assert abs(p[4, 0].item() - 1.0) < 1e-12


def test_field_is_real_with_zero_mean_and_reproducible():
    lat = Lattice(16)
    p = power_law(lat, torch.ones(3), -torch.ones(3), 2.0)
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    x1, x2 = gaussian_field(p, g1), gaussian_field(p, g2)
    assert torch.equal(x1, x2)
    assert x1.dtype == torch.float64
    assert x1.mean(dim=(-2, -1)).abs().max() < 1e-12


@pytest.mark.parametrize("index", [-2.0, -0.5])
def test_drawn_field_recovers_its_spectrum_shell_by_shell(index):
    n_maps = 600
    lat = Lattice(16)
    p = power_law(lat, torch.full((n_maps,), 1.3), torch.full((n_maps,), index), 2.0)
    x = gaussian_field(p, torch.Generator().manual_seed(1))
    z = lat.modes(x)
    est = torch.zeros(lat.n_shells, dtype=torch.float64)
    est.index_add_(0, lat.shell_of_mode, (z.abs() ** 2 * lat.mode_weight).sum(0))
    est = est / (n_maps * lat.shell_weight)
    expect = power_law(lat, 1.3, index, 2.0)[0][lat.mask]
    target = torch.zeros(lat.n_shells, dtype=torch.float64)
    target.index_add_(0, lat.shell_of_mode, expect * lat.mode_weight)
    target = target / lat.shell_weight
    sigma = 1.0 / (n_maps * lat.shell_weight).sqrt()
    assert ((est / target - 1).abs() < 5 * sigma).all()
