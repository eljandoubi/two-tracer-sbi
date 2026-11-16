"""Evaluate trained posteriors: calibration, exact comparison, foreground, cost."""

import torch
from common import checkpoint_path, model_name, parser, results_dir, size, work_dir

from tracersbi.experiments import (
    TRACER_SETS,
    calibrate,
    compare_input_types,
    compare_with_exact,
    draw_test_set,
    exact_grids,
    foreground_shift,
    load_grids,
    save_grids,
    timing,
)
from tracersbi.lattice import Lattice
from tracersbi.models import load_checkpoint, problem_for
from tracersbi.util import write_json

PRESETS = {
    "smoke": dict(
        n_test=40,
        n_exact=6,
        coarse=24,
        fine=32,
        fg_count=6,
        fg_coarse=16,
        fg_fine=24,
        n_calib=50,
        n_ratio=100,
        n_boot=100,
        batch=16,
        repeats=2,
        time_samples=100,
        grid=(24, 32),
    ),
    "full": dict(
        n_test=1000,
        n_exact=300,
        coarse=96,
        fine=160,
        fg_count=100,
        fg_coarse=64,
        fg_fine=96,
        n_calib=500,
        n_ratio=1000,
        n_boot=2000,
        batch=512,
        repeats=5,
        time_samples=1000,
        grid=(96, 160),
    ),
}
AMPS = (0.0, 0.5, 1.0, 2.0)
KINDS = ("maps", "spectra")
GAUSSIAN = [("gaussian", k, t, 1.0) for k in KINDS for t in TRACER_SETS]
LOGNORMAL = [("lognormal", k, "12", ns) for ns in (1.0, 0.1) for k in KINDS]


def load(args, spec):
    """Problem and posterior of a saved model, or None when it was not trained."""
    scale = spec[3]
    name = model_name(*spec)
    if args.models and name not in args.models:
        return None
    path = checkpoint_path(args, name)
    if not path.exists():
        print(f"no checkpoint {path.name}: skipped")
        return None
    problem = problem_for(size(args), noise_scale=scale)
    lat = Lattice(problem.n_pix, args.device)
    model, _ = load_checkpoint(path, problem, lat, args.device)
    return problem, model


def grids_for(args, tag, problem, maps, tracers, coarse, fine, values=None):
    """Exact grid posteriors of a test set, cached on disk: they are slow on a CPU."""
    path = work_dir(args, "cache") / f"grids_{tag}_seed{args.seed}.pt"
    if path.exists():
        return load_grids(path)
    lat, posts = Lattice(problem.n_pix), []
    for i in range(0, len(maps), 50):
        part = maps[i : i + 50]
        posts += exact_grids(problem, lat, part, tracers, coarse, fine, values)
        print(f"grids {tag}: {len(posts)} of {len(maps)}", flush=True)
    save_grids(path, posts)
    return posts


def exact_set(args, cfg, problem, key):
    theta, maps = draw_test_set(problem, "gaussian", cfg["n_test"], args.seed)
    n = cfg["n_exact"]
    posts = grids_for(
        args,
        f"gaussian_{key}",
        problem,
        maps[:n],
        TRACER_SETS[key],
        cfg["coarse"],
        cfg["fine"],
    )
    return theta[:n], maps[:n], posts


def foreground_grids(args, cfg, problem):
    """Exact posteriors that know the amplitude (oracle) or assume the fiducial one."""
    grids = {}
    for amp in AMPS:
        theta, maps = draw_test_set(
            problem, "gaussian", cfg["fg_count"], args.seed, amp
        )
        for name, values in (("oracle", dict(F=amp)), ("fixed", None)):
            tag = "oracle" if amp == problem.fg_amp else name
            grids[(amp, name)] = grids_for(
                args,
                f"fg{amp:g}_{tag}",
                problem,
                maps,
                (0, 1),
                cfg["fg_coarse"],
                cfg["fg_fine"],
                values,
            )
    return grids


def part_grids(args, cfg):
    problem = problem_for(size(args))
    for key in TRACER_SETS:
        exact_set(args, cfg, problem, key)
    foreground_grids(args, cfg, problem)
    print("grids cached in", work_dir(args, "cache"))


def part_calibration(args, cfg):
    for spec in GAUSSIAN + LOGNORMAL:
        loaded = load(args, spec)
        if loaded is None:
            continue
        problem, model = loaded
        theta, maps = draw_test_set(problem, spec[0], cfg["n_test"], args.seed)
        res = calibrate(model, problem, theta, maps, cfg["n_calib"], args.seed)
        name = model_name(*spec)
        res.update(name=name, test_seed=10_000 + args.seed)
        print(
            write_json(
                results_dir(args) / f"calibration_{name}_seed{args.seed}.json", res
            )
        )


def part_exact(args, cfg):
    problem = problem_for(size(args))
    for spec in GAUSSIAN:
        loaded = load(args, spec)
        if loaded is None:
            continue
        _, model = loaded
        theta, maps, posts = exact_set(args, cfg, problem, spec[2])
        res = compare_with_exact(
            model,
            problem,
            posts,
            theta,
            maps,
            cfg["n_ratio"],
            args.seed,
            cfg["n_boot"],
            per_map=True,
        )
        res.update(
            name=model_name(*spec), grid=dict(coarse=cfg["coarse"], fine=cfg["fine"])
        )
        print(
            write_json(
                results_dir(args) / f"exact_{res['name']}_seed{args.seed}.json", res
            )
        )


def part_foreground(args, cfg):
    problem = problem_for(size(args))
    grids = None
    for kind in KINDS:
        spec = ("gaussian", kind, "12", 1.0)
        loaded = load(args, spec)
        if loaded is None:
            continue
        grids = grids or foreground_grids(args, cfg, problem)
        res = foreground_shift(
            loaded[1],
            problem,
            AMPS,
            cfg["fg_count"],
            args.seed,
            cfg["n_ratio"],
            cfg["n_boot"],
            grids,
            cfg["n_calib"],
        )
        name = model_name(*spec)
        res = dict(
            name=name,
            amps=AMPS,
            grid=dict(coarse=cfg["fg_coarse"], fine=cfg["fg_fine"]),
            shift=res,
        )
        print(
            write_json(
                results_dir(args) / f"foreground_{name}_seed{args.seed}.json", res
            )
        )


def part_lognormal(args, cfg):
    for scale in (1.0, 0.1):
        pair = [load(args, ("lognormal", k, "12", scale)) for k in KINDS]
        if None in pair:
            continue
        problem = pair[0][0]
        theta, maps = draw_test_set(problem, "lognormal", cfg["n_test"], args.seed)
        res = compare_input_types(
            pair[0][1],
            pair[1][1],
            problem,
            theta,
            maps,
            cfg["n_calib"],
            args.seed,
            cfg["n_boot"],
        )
        res.update(noise_scale=scale, test_seed=10_000 + args.seed)
        print(
            write_json(
                results_dir(args) / f"lognormal_ns{scale:g}_seed{args.seed}.json", res
            )
        )


def part_timing(args, cfg):
    problem = problem_for(size(args))
    res = timing(
        problem,
        size(args),
        args.device,
        cfg["batch"],
        cfg["repeats"],
        cfg["time_samples"],
        cfg["grid"],
    )
    kind = torch.device(args.device).type
    print(write_json(results_dir(args) / f"timing_{kind}.json", res))


PARTS = dict(
    grids=part_grids,
    calibration=part_calibration,
    exact=part_exact,
    foreground=part_foreground,
    lognormal=part_lognormal,
    timing=part_timing,
)
EVALUATIONS = ("calibration", "exact", "foreground", "lognormal")


def main(argv=None):
    p = parser(__doc__)
    p.add_argument(
        "--part",
        choices=(*PARTS, "all"),
        default="all",
        help="all = calibration, exact, foreground and lognormal",
    )
    p.add_argument("--models", nargs="*", default=None, help="only these model names")
    args = p.parse_args(argv)
    cfg = PRESETS[size(args)]
    for name in EVALUATIONS if args.part == "all" else (args.part,):
        PARTS[name](args, cfg)


if __name__ == "__main__":
    main()
