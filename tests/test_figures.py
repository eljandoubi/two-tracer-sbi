import json

import pytest

pytest.importorskip("matplotlib")


def write(folder, name, data):
    (folder / name).write_text(json.dumps(data))


def test_figures_are_drawn_from_the_result_files(scripts):
    import figures

    folder = scripts / "results" / "smoke"
    folder.mkdir(parents=True)
    for kind in ("maps", "spectra"):
        calibration = dict(
            sbc_A=dict(ks=0.04, p_value=0.4),
            sbc_n=dict(ks=0.08, p_value=0.1),
            rank_hist_A=[5] * 20,
            rank_hist_n=[4] * 10 + [6] * 10,
        )
        write(folder, f"calibration_gaussian_{kind}_12_seed0.json", calibration)
        each = dict(
            exact_std=[[0.05, 0.1], [0.06, 0.12], [0.07, 0.2]],
            flow_std=[[0.06, 0.1], [0.07, 0.15], [0.08, 0.2]],
        )
        write(folder, f"exact_gaussian_{kind}_12_seed0.json", dict(per_map=each))
    figures.main(["--smoke"])
    for name in ("ranks_gaussian.png", "widths_gaussian.png"):
        assert (folder / name).stat().st_size > 5000


def test_nothing_is_drawn_when_a_result_file_is_missing(scripts, capsys):
    import figures

    (scripts / "results" / "smoke").mkdir(parents=True)
    figures.main(["--smoke"])
    assert capsys.readouterr().out == ""
    assert not list((scripts / "results" / "smoke").iterdir())
