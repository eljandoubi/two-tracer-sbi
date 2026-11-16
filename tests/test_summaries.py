import pytest
import torch

from tracersbi.config import Problem
from tracersbi.encoders import MapEncoder, SpectraEncoder
from tracersbi.lattice import Lattice
from tracersbi.simulator import Simulator
from tracersbi.summaries import Binning, Features, pixel_rms


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_every_bin_holds_modes_and_too_many_bins_are_refused():
    lat = Lattice(16)
    bins = Binning(Problem(n_pix=16), lat, 6)
    assert (bins.weight > 0).all()
    assert abs(bins.weight.sum() - lat.mode_weight.sum()) < 1e-12
    with pytest.raises(ValueError):
        Binning(Problem(n_pix=16), lat, 40)


def test_binned_spectra_match_a_loop_over_modes():
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    maps = sim.simulate(sim.sample_prior(2, gen(1)), gen(2))
    bins = Binning(problem, sim.lat, 6)
    got = bins.spectra(maps)
    z = sim.lat.modes(maps)
    for b in range(2):
        for k in range(6):
            sel = bins.bin_of_mode == k
            w = sim.lat.mode_weight[sel]
            want = [
                (w * z[b, 0, sel].abs() ** 2).sum() / w.sum(),
                (w * (z[b, 0, sel] * z[b, 1, sel].conj()).real).sum() / w.sum(),
                (w * z[b, 1, sel].abs() ** 2).sum() / w.sum(),
            ]
            assert torch.allclose(got[b, :, k], torch.stack(want))


def test_binned_spectra_average_to_the_model_values():
    n_maps = 300
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    bins = Binning(problem, sim.lat, 6)
    theta = torch.tensor([[problem.fid_a, problem.fid_n]]).repeat(n_maps, 1)
    est = bins.spectra(sim.simulate(theta, gen(3))).mean(0)
    c11, c12, c22 = model = bins.expected()
    variance = torch.stack([c11**2, (c11 * c22 + c12**2) / 2, c22**2])
    sigma = (variance / (n_maps * bins.weight)).sqrt()
    assert ((est - model).abs() < 5 * sigma).all()


@pytest.mark.parametrize("tracers,width", [("1", 6), ("2", 6), ("12", 18)])
def test_spectra_features_have_the_expected_width_and_are_finite(tracers, width):
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    feats = Features(problem, sim.lat, "spectra", tracers, n_bins=6)
    x = feats(sim.simulate(sim.sample_prior(8, gen(4)), gen(5)))
    assert x.shape == (8, width) and x.dtype == torch.float32
    assert feats.n_in == width and torch.isfinite(x).all()
    assert x.abs().max() < 6


def test_correlation_features_stay_between_minus_one_and_one():
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    feats = Features(problem, sim.lat, "spectra", "12", n_bins=6)
    x = feats(sim.simulate(sim.sample_prior(20, gen(6)), gen(7)))
    assert x[:, 12:].abs().max() <= 1.0


def test_map_features_select_channels_and_have_unit_scale():
    problem = Problem(n_pix=16)
    sim = Simulator(problem)
    maps = sim.simulate(sim.sample_prior(300, gen(8)), gen(9))
    one = Features(problem, sim.lat, "maps", "2", 6)(maps)
    both = Features(problem, sim.lat, "maps", "12", 6)(maps)
    assert one.shape == (300, 1, 16, 16) and both.shape == (300, 2, 16, 16)
    assert torch.equal(both[:, 1:], one)
    rms = both.pow(2).mean(dim=(0, 2, 3)).sqrt()
    assert ((rms - 1).abs() < 0.25).all()
    assert pixel_rms(problem, sim.lat).shape == (2,)


def test_unknown_input_is_refused():
    problem = Problem(n_pix=16)
    with pytest.raises(ValueError):
        Features(problem, Lattice(16), "images", "12")
    with pytest.raises(ValueError):
        Features(problem, Lattice(16), "maps", "3")


def test_encoders_give_one_context_row_per_example():
    spectra = SpectraEncoder(18, width=16, out=7)(torch.randn(5, 18))
    maps = MapEncoder(2, widths=(4, 8, 8, 8), hidden=16, out=7)(
        torch.randn(5, 2, 16, 16)
    )
    assert spectra.shape == (5, 7) and maps.shape == (5, 7)


def test_map_encoder_ignores_a_shift_of_the_periodic_box():
    torch.manual_seed(0)
    enc = MapEncoder(2, widths=(4, 8, 8, 8), hidden=16, out=7).eval()
    x = torch.randn(3, 2, 16, 16)
    shifted = torch.roll(x, shifts=(8, 8), dims=(-2, -1))
    assert torch.allclose(enc(x), enc(shifted), atol=1e-5)
    other = torch.roll(x, shifts=(1, 0), dims=(-2, -1))
    assert (enc(x) - enc(other)).abs().max() > 0
