"""Fisher forecasts, their checks, and the calibration of the exact posterior."""

import torch
from common import parser, results_dir, size

from tracersbi.experiments import (
    TRACER_SETS,
    draw_test_set,
    exact_grids,
    fisher_table,
    grid_calibration,
    grid_vs_fisher,
    hessian_check,
)
from tracersbi.lattice import Lattice
from tracersbi.models import problem_for
from tracersbi.util import make_generator, write_json

PRESETS = {
    "smoke": dict(n_maps=6, coarse=24, fine=32, n_calibration=30, n_samples=50),
    "full": dict(n_maps=40, coarse=64, fine=96, n_calibration=200, n_samples=500),
}


def main(argv=None):
    args = parser(__doc__).parse_args(argv)
    cfg = PRESETS[size(args)]
    problem = problem_for(size(args))
    lat = Lattice(problem.n_pix)
    out = results_dir(args)
    table = fisher_table(problem, lat)
    print(write_json(out / "fisher.json", dict(n_pix=problem.n_pix, table=table)))
    checks = dict(n_pix=problem.n_pix, hessian=hessian_check(problem, lat))
    checks["grid_vs_fisher"], checks["exact_calibration"] = {}, {}
    for key, tracers in TRACER_SETS.items():
        checks["grid_vs_fisher"][key] = grid_vs_fisher(
            problem, tracers, cfg["n_maps"], args.seed, cfg["coarse"], cfg["fine"]
        )
        theta, maps = draw_test_set(
            problem, "gaussian", cfg["n_calibration"], args.seed
        )
        posts = exact_grids(problem, lat, maps, tracers, cfg["coarse"], cfg["fine"])
        gen = make_generator(args.seed)
        res = grid_calibration(posts, theta, cfg["n_samples"], gen)
        std = torch.stack([p.std() for p in posts]).median(dim=0).values
        res.update(median_std_A=std[0].item(), median_std_n=std[1].item())
        checks["exact_calibration"][key] = dict(n_maps=len(posts), **res)
    checks["grid"] = dict(coarse=cfg["coarse"], fine=cfg["fine"])
    print(write_json(out / "checks.json", checks))


if __name__ == "__main__":
    main()
