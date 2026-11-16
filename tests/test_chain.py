import pytest


def test_the_smoke_chain_runs_from_forecast_to_report(scripts, capsys):
    import evaluate
    import forecast
    import report
    import train

    forecast.main(["--smoke"])
    for field in ("gaussian", "lognormal"):
        for kind in ("maps", "spectra"):
            options = ["--field", field, "--input", kind, "--steps", "10"]
            train.main(["--smoke", "--batch", "8", "--device", "cpu", *options])
    evaluate.main(["--smoke", "--device", "cpu"])
    evaluate.main(["--smoke", "--device", "cpu", "--part", "timing"])
    report.main(["--smoke"])
    out = capsys.readouterr().out
    for title in (
        "Fisher forecast, 16 x 16",
        "Checks of the Fisher matrix",
        "### Training",
        "Calibration on the test maps",
        "Flow against the exact posterior",
        "Foreground shift, gaussian_maps_12",
        "Foreground shift, gaussian_spectra_12",
        "Log-normal maps: maps against spectra",
        "### Cost",
    ):
        assert title in out
    done = {p.name for p in (scripts / "results" / "smoke").iterdir()}
    assert "exact_gaussian_spectra_12_seed0.json" in done
    assert "lognormal_ns1_seed0.json" in done and "timing_cpu.json" in done
    assert not (scripts / "results" / "exact_gaussian_spectra_12_seed0.json").exists()


def test_report_prints_nothing_for_an_empty_folder(scripts, capsys):
    import report

    report.main(["--smoke"])
    assert capsys.readouterr().out == ""


def test_evaluate_skips_a_model_that_was_not_trained(scripts, capsys):
    import evaluate

    evaluate.main(["--smoke", "--device", "cpu", "--part", "calibration"])
    assert "skipped" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        evaluate.main(["--smoke", "--part", "everything"])
