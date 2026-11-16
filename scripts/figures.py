"""Draw the two figures of the README from the result files (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from common import parser, results_dir

KINDS = ("maps", "spectra")
COLOURS = {"maps": "tab:blue", "spectra": "tab:orange"}


def load(directory, name):
    path = Path(directory) / name
    return json.loads(path.read_text()) if path.exists() else None


def ranks_figure(directory, seed):
    """Rank histograms of the truth among the posterior samples, one panel each."""
    data = {
        k: load(directory, f"calibration_gaussian_{k}_12_seed{seed}.json")
        for k in KINDS
    }
    if None in data.values():
        return None
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), sharex=True)
    for row, kind in zip(axes, KINDS, strict=True):
        for ax, name in zip(row, ("A", "n"), strict=True):
            counts = data[kind][f"rank_hist_{name}"]
            ks = data[kind][f"sbc_{name}"]
            ax.bar(range(len(counts)), counts, width=0.9, color=COLOURS[kind])
            ax.axhline(
                sum(counts) / len(counts), color="k", linestyle="--", linewidth=1
            )
            ax.set_title(
                f"{kind}, {name}: KS {ks['ks']:.3f}, p {ks['p_value']:.2f}", fontsize=9
            )
            ax.set_ylabel("test maps")
    for ax in axes[1]:
        ax.set_xlabel("rank of the truth among the samples (20 bins)")
    fig.tight_layout()
    path = Path(directory) / "ranks_gaussian.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def widths_figure(directory, seed):
    """Standard deviation of the flow against the exact one, one point per test map."""
    data = {k: load(directory, f"exact_gaussian_{k}_12_seed{seed}.json") for k in KINDS}
    if None in data.values():
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    for index, (ax, name) in enumerate(zip(axes, ("A", "n"), strict=True)):
        top = 0.0
        for kind in KINDS:
            each = data[kind]["per_map"]
            exact = [s[index] for s in each["exact_std"]]
            flow = [s[index] for s in each["flow_std"]]
            ax.scatter(exact, flow, s=6, alpha=0.5, color=COLOURS[kind], label=kind)
            top = max(top, *exact, *flow)
        ax.plot([0, top], [0, top], color="k", linestyle="--", linewidth=1)
        ax.set_xlabel(f"exact posterior standard deviation of {name}")
        ax.set_ylabel(f"flow standard deviation of {name}")
    axes[0].legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    path = Path(directory) / "widths_gaussian.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main(argv=None):
    args = parser(__doc__).parse_args(argv)
    plt.switch_backend("Agg")
    for draw in (ranks_figure, widths_figure):
        path = draw(results_dir(args), args.seed)
        if path:
            print(path)


if __name__ == "__main__":
    main()
