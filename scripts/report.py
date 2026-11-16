"""Print the markdown tables of the README from the files in results/."""

import json
import re
from pathlib import Path

from common import parser, results_dir

LEVELS = ("0.5", "0.68", "0.9", "0.95")


def read(directory, pattern):
    """The result files that match, each with the seed taken from its file name."""
    out = []
    for path in sorted(Path(directory).glob(pattern)):
        data = json.loads(path.read_text())
        found = re.search(r"seed(\d+)\.json$", path.name)
        data["seed"] = int(found.group(1)) if found else 0
        out.append(data)
    return out


def label(d):
    """The model name, followed by the seed when it is not 0."""
    return d["name"] if d["seed"] == 0 else f"{d['name']} (seed {d['seed']})"


def show(title, header, rows):
    if not rows:
        return
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def interval(d, digits=3):
    return f"{d['value']:.{digits}f} [{d['low']:.{digits}f}, {d['high']:.{digits}f}]"


def ks(d):
    return f"{d['ks']:.3f} ({d['p_value']:.2f})"


def pair(a, b):
    return f"{a:.3f} / {b:.3f}"


def fisher_tables(directory):
    for data in read(directory, "fisher.json"):
        rows = []
        for key, row in data["table"].items():
            case, tracers = key.split("/")
            head = (case, tracers, ", ".join(row["free"]))
            if row["degenerate"]:
                rows.append((*head, "degenerate", "", "", ""))
                continue
            numbers = (row["sigma_A"], row["sigma_A_over_A"], row["sigma_n"])
            rows.append((*head, *(f"{v:.3f}" for v in numbers), f"{row['corr']:.2f}"))
        header = (
            "case",
            "tracers",
            "free parameters",
            "sigma(A)",
            "sigma(A)/A",
            "sigma(n)",
            "corr(A, n)",
        )
        show(f"Fisher forecast, {data['n_pix']} x {data['n_pix']} pixels", header, rows)


def check_table(directory):
    for data in read(directory, "checks.json"):
        rows = []
        for key, hess in data["hessian"].items():
            grid, cal = data["grid_vs_fisher"][key], data["exact_calibration"][key]
            rows.append(
                (
                    key,
                    f"{hess['max_relative_gap']:.1e}",
                    f"{grid['ratio_A']:.3f}",
                    f"{grid['ratio_n']:.3f}",
                    f"{cal['pit_A']['p_value']:.2f}",
                    f"{cal['pit_n']['p_value']:.2f}",
                    f"{cal['hpd']['0.68']:.3f}",
                    pair(cal["median_std_A"], cal["median_std_n"]),
                )
            )
        header = (
            "tracers",
            "Fisher vs Hessian",
            "grid / Fisher A",
            "grid / Fisher n",
            "SBC p A",
            "SBC p n",
            "HPD 0.68",
            "exact median sigma A / n",
        )
        show("Checks of the Fisher matrix and of the exact posterior", header, rows)


def start_of(d):
    """Where the weights of a run began: random, or the weights of another seed."""
    if not d.get("init"):
        return "random"
    seed = re.search(r"seed(\d+)", d["init"]).group(1)
    return f"seed {seed} weights"


def training_table(directory):
    rows = []
    for d in read(directory, "train_*_seed*.json"):
        rows.append(
            (
                label(d),
                d["config"]["kind"],
                d["config"]["tracers"],
                d["field"],
                d["noise_scale"],
                start_of(d),
                f"{d['learning_rate']:g}",
                d["steps"],
                f"{d['seconds'] / 60:.1f}",
                f"{d['best_val_nll']:.3f}",
                d["parameters"],
                d["skipped_steps"],
                d["device"],
            )
        )
    header = (
        "model",
        "input",
        "tracers",
        "field",
        "noise scale",
        "start",
        "peak rate",
        "steps",
        "minutes",
        "best validation NLL",
        "parameters",
        "skipped steps",
        "device",
    )
    show("Training", header, rows)


def calibration_table(directory):
    rows = []
    for d in read(directory, "calibration_*_seed*.json"):
        gaps = [f"{d['hpd_gap'][c]:+.3f}" for c in LEVELS]
        tests = (ks(d["sbc_A"]), ks(d["sbc_n"]), ks(d["sbc_joint"]))
        rows.append((label(d), *tests, *gaps))
    header = ("model", "KS A (p)", "KS n (p)", "KS joint (p)")
    show(
        "Calibration on the test maps",
        (*header, *(f"HPD {c} minus level" for c in LEVELS)),
        rows,
    )


def exact_table(directory):
    fisher = {}
    for data in read(directory, "fisher.json"):
        fisher = data["table"]
    rows = []
    for d in read(directory, "exact_*_seed*.json"):
        known = fisher.get(f"known/{d['name'].split('_')[2]}", {})
        ref = pair(known["sigma_A"], known["sigma_n"]) if "sigma_A" in known else ""
        rows.append(
            (
                label(d),
                interval(d["kl"]),
                f"{d['mean_kl']:.3f}",
                f"{d['mean_log_density_gap']:+.3f}",
                interval(d["std_ratio_A"]),
                interval(d["std_ratio_n"]),
                interval(d["area_ratio"]),
                pair(d["median_exact_std_A"], d["median_exact_std_n"]),
                pair(d["median_flow_std_A"], d["median_flow_std_n"]),
                ref,
            )
        )
    header = (
        "model",
        "median KL(exact, flow)",
        "mean KL",
        "mean log density gap",
        "std ratio A",
        "std ratio n",
        "area ratio",
        "exact sigma A / n",
        "flow sigma A / n",
        "Fisher sigma A / n",
    )
    show("Flow against the exact posterior (Gaussian maps)", header, rows)


def foreground_table(directory):
    for d in read(directory, "foreground_*_seed*.json"):
        rows = []
        for amp, row in d["shift"].items():
            oracle, fixed = row["oracle"], row["fixed"]
            rows.append(
                (
                    amp,
                    f"{row['flow']['hpd']['0.68']:.3f}",
                    interval(oracle["flow_vs_exact"]["kl"]),
                    interval(fixed["flow_vs_exact"]["kl"]),
                    f"{oracle['exact']['hpd']['0.68']:.3f}",
                    f"{fixed['exact']['hpd']['0.68']:.3f}",
                )
            )
        header = (
            "F at test time",
            "flow HPD 0.68",
            "KL to oracle",
            "KL to fixed analysis",
            "oracle HPD 0.68",
            "fixed analysis HPD 0.68",
        )
        show(f"Foreground shift, {label(d)}", header, rows)


def lognormal_table(directory):
    rows = []
    for d in read(directory, "lognormal_ns*_seed*.json"):
        cover = pair(d["maps"]["hpd"]["0.68"], d["spectra"]["hpd"]["0.68"])
        rows.append(
            (
                d["noise_scale"],
                f"{d['maps']['mean_log_q_truth']:.3f}",
                f"{d['spectra']['mean_log_q_truth']:.3f}",
                interval(d["elpd_difference"]),
                interval(d["width_ratio_A"]),
                interval(d["width_ratio_n"]),
                cover,
            )
        )
    header = (
        "noise scale",
        "ELPD maps",
        "ELPD spectra",
        "maps minus spectra",
        "width ratio A",
        "width ratio n",
        "HPD 0.68 maps / spectra",
    )
    show("Log-normal maps: maps against spectra", header, rows)


def cost_table(directory):
    rows = []
    for d in read(directory, "timing_*.json"):
        for kind in ("maps", "spectra"):
            r = d[kind]
            rows.append(
                (
                    d["device"],
                    kind,
                    d["batch"],
                    f"{r['train_seconds_per_step']:.3f}",
                    f"{r['simulate_seconds_per_batch']:.3f}",
                    f"{r['seconds_per_1000_samples']:.3f}",
                    f"{d['exact_grid_seconds']:.2f}",
                    f"{d['load_average']:.1f}",
                )
            )
    header = (
        "device",
        "input",
        "batch",
        "seconds per step",
        "of which simulation",
        "seconds per 1000 samples",
        "exact grid seconds per map",
        "load average",
    )
    show("Cost", header, rows)


TABLES = (
    fisher_tables,
    check_table,
    training_table,
    calibration_table,
    exact_table,
    foreground_table,
    lognormal_table,
    cost_table,
)


def main(argv=None):
    args = parser(__doc__).parse_args(argv)
    for table in TABLES:
        table(results_dir(args))


if __name__ == "__main__":
    main()
