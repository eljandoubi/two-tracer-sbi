import pytest


def test_model_names_carry_field_input_tracers_and_noise(scripts):
    import common

    assert common.model_name("gaussian", "maps", "12") == "gaussian_maps_12"
    name = common.model_name("lognormal", "spectra", "12", 0.1)
    assert name == "lognormal_spectra_12_ns0.1"


def test_smoke_runs_write_below_results_smoke_and_full_runs_below_results(scripts):
    import common

    smoke = common.parser("x").parse_args(["--smoke"])
    full = common.parser("x").parse_args(["--full"])
    assert common.results_dir(smoke) == scripts / "results" / "smoke"
    assert common.results_dir(full) == scripts / "results"
    assert common.checkpoint_path(smoke, "m").parent.name == "smoke"
    with pytest.raises(SystemExit):
        common.parser("x").parse_args([])
    with pytest.raises(SystemExit):
        common.parser("x").parse_args(["--smoke", "--full"])


def test_train_takes_the_model_and_budget_options(scripts):
    import train

    args = train.parse(
        ["--smoke", "--field", "lognormal", "--input", "spectra"]
        + ["--noise-scale", "0.1", "--minutes", "2", "--lr", "1e-4"]
    )
    assert (args.field, args.input, args.tracers) == ("lognormal", "spectra", "12")
    assert (args.noise_scale, args.minutes, args.lr) == (0.1, 2.0, 1e-4)
    assert (
        train.PRESETS["full"]["lr"] == 3e-4 and train.PRESETS["full"]["warmup"] == 200
    )


def test_the_train_script_saves_a_model_and_its_log(scripts):
    import train

    train.main(["--smoke", "--device", "cpu", "--input", "spectra", "--steps", "20"])
    log = scripts / "results" / "smoke" / "train_gaussian_spectra_12_seed0.json"
    assert log.exists()
    assert (scripts / "checkpoints" / "smoke" / "gaussian_spectra_12_seed0.pt").exists()
    assert '"steps": 20' in log.read_text()


def test_train_can_start_from_the_weights_of_a_saved_model(scripts):
    import json

    import torch
    import train

    base = ["--smoke", "--device", "cpu", "--input", "spectra", "--steps", "20"]
    train.main(base)
    folder = scripts / "checkpoints" / "smoke"
    first = folder / "gaussian_spectra_12_seed0.pt"
    train.main([*base, "--seed", "1", "--lr", "1e-12", "--init", str(first)])
    again = folder / "gaussian_spectra_12_seed1.pt"
    state = torch.load(first, weights_only=True)["state"]
    # the rate never falls below 1e-5, so 20 steps move a weight by at most 2e-4
    for name, value in torch.load(again, weights_only=True)["state"].items():
        assert torch.allclose(value, state[name], atol=1e-3)
    log = scripts / "results" / "smoke" / "train_gaussian_spectra_12_seed1.json"
    assert json.loads(log.read_text())["init"] == str(first)


def test_the_report_names_the_seed_and_the_start_of_each_run(scripts, capsys):
    import json

    import report

    folder = scripts / "results" / "smoke"
    folder.mkdir(parents=True)
    run = dict(
        name="gaussian_spectra_12",
        config=dict(kind="spectra", tracers="12"),
        field="gaussian",
        noise_scale=1.0,
        learning_rate=0.001,
        steps=10,
        seconds=60.0,
        best_val_nll=-1.0,
        parameters=5,
        skipped_steps=0,
        device="cuda",
    )
    again = dict(run, init="checkpoints/full/gaussian_spectra_12_seed0.pt")
    (folder / "train_gaussian_spectra_12_seed0.json").write_text(json.dumps(run))
    (folder / "train_gaussian_spectra_12_seed1.json").write_text(json.dumps(again))
    report.main(["--smoke"])
    out = capsys.readouterr().out
    rows = [line.split(" | ") for line in out.splitlines() if "spectra_12" in line]
    assert rows[0][0] == "| gaussian_spectra_12" and rows[0][5:7] == ["random", "0.001"]
    assert rows[1][0] == "| gaussian_spectra_12 (seed 1)"
    assert rows[1][5] == "seed 0 weights"


def test_the_forecast_script_writes_the_tables_and_checks(scripts):
    import json

    import forecast

    forecast.main(["--smoke"])
    folder = scripts / "results" / "smoke"
    assert {p.name for p in folder.iterdir()} == {"fisher.json", "checks.json"}
    checks = json.loads((folder / "checks.json").read_text())
    for key in ("1", "2", "12"):
        row = checks["exact_calibration"][key]
        assert 0 < row["median_std_A"] < 0.8 and 0 < row["median_std_n"] < 1.5
    both = checks["exact_calibration"]["12"]["median_std_A"]
    assert both < checks["exact_calibration"]["2"]["median_std_A"]
