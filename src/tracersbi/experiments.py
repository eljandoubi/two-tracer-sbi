"""The experiments behind the scripts: forecasts, checks, calibration, comparisons."""

import time

import torch

from .config import Problem
from .exact import GridPosterior, ShellStats, grid_posterior
from .fisher import PARAMS, expected_nll, fiducial, fisher_matrix, forecast
from .lattice import Lattice
from .metrics import (
    area_ratio,
    bootstrap,
    hpd_coverage,
    joint_ranks,
    kl_to_exact,
    paired_difference,
    pit_ks,
    rank_histogram,
    rank_ks,
    sbc_ranks,
    std_ratio,
)
from .models import NeuralPosterior, build_posterior
from .simulator import Simulator
from .training import training_batch
from .util import load_average, make_generator

TRACER_SETS = {"1": (0,), "2": (1,), "12": (0, 1)}
FREE_SETS = {
    "known": ("A", "n"),
    "b1_free": ("A", "n", "b1"),
    "both_biases_free": ("A", "n", "b1", "b2"),
    "foreground_free": ("A", "n", "F"),
}


def seen(name: str, tracers: tuple) -> bool:
    """Whether the maps of a tracer set depend on the parameter at all."""
    sees = {"b1": 0 in tracers, "b2": 1 in tracers, "F": 1 in tracers}
    sees["r"] = len(tracers) == 2
    return sees.get(name, True)


def box(problem: Problem):
    """Lower corner and widths of the prior box, float64."""
    lo = torch.tensor(problem.lo, dtype=torch.float64)
    return lo, torch.tensor(problem.hi, dtype=torch.float64) - lo


def fisher_table(problem: Problem, lat: Lattice) -> dict:
    """sigma(A), sigma(n) and their correlation, per case and tracer set.

    A parameter that a tracer set cannot see is left out of its matrix. A singular
    matrix (a degeneracy) is reported as such, without numbers.
    """
    table = {}
    for case, free in FREE_SETS.items():
        for key, tracers in TRACER_SETS.items():
            used = tuple(p for p in free if seen(p, tracers))
            result = forecast(fisher_matrix(problem, lat, used, tracers), used)
            row = dict(free=used, degenerate=result is None)
            if result:
                row.update(result, sigma_A_over_A=result["sigma_A"] / problem.fid_a)
            table[f"{case}/{key}"] = row
    return table


def numerical_hessian(problem, lat, free, tracers, step=1e-4) -> torch.Tensor:
    """Central-difference Hessian of the expected negative log likelihood."""
    base = fiducial(problem)

    def nll(shift: dict) -> float:
        tested = {k: v * (1 + shift.get(k, 0.0)) for k, v in base.items()}
        return expected_nll(problem, lat, tested, base, tracers).item()

    h = torch.zeros(len(free), len(free), dtype=torch.float64)
    centre = nll({})
    for i, p in enumerate(free):
        for j, q in enumerate(free):
            di, dj = step * base[p], step * base[q]
            if i == j:
                h[i, i] = (nll({p: step}) - 2 * centre + nll({p: -step})) / di**2
            else:
                both = nll({p: step, q: step}) - nll({p: step, q: -step})
                both -= nll({p: -step, q: step}) - nll({p: -step, q: -step})
                h[i, j] = both / (4 * di * dj)
    return h


def hessian_check(problem: Problem, lat: Lattice) -> dict:
    """Largest gap between the Fisher matrix and the Hessian, relative to its size."""
    out = {}
    for key, tracers in TRACER_SETS.items():
        free = tuple(p for p in PARAMS if seen(p, tracers))
        fisher = fisher_matrix(problem, lat, free, tracers)
        hessian = numerical_hessian(problem, lat, free, tracers)
        gap = (fisher - hessian).abs().max() / fisher.abs().max()
        out[key] = dict(free=free, max_relative_gap=gap.item())
    return out


def grid_vs_fisher(problem, tracers, n_maps, seed, coarse, fine) -> dict:
    """Mean grid standard deviation over maps at the fiducial point, wide prior."""
    wide = problem.with_(a_range=(0.2, 1.8), n_range=(-2.2, 0.2))
    sim = Simulator(wide)
    truth = torch.tensor([wide.fid_a, wide.fid_n], dtype=torch.float64)
    maps = sim.simulate(truth.repeat(n_maps, 1), make_generator(seed))
    stats = ShellStats.from_maps(sim.lat, maps)
    std = torch.stack(
        [
            grid_posterior(
                wide, sim.lat, stats[i], tracers, coarse=coarse, fine=fine, width=7.0
            ).std()
            for i in range(n_maps)
        ]
    )
    fisher = forecast(fisher_matrix(wide, sim.lat, ("A", "n"), tracers), ("A", "n"))
    return dict(
        n_maps=n_maps,
        grid_sigma_A=std[:, 0].mean().item(),
        grid_sigma_n=std[:, 1].mean().item(),
        fisher_sigma_A=fisher["sigma_A"],
        fisher_sigma_n=fisher["sigma_n"],
        ratio_A=std[:, 0].mean().item() / fisher["sigma_A"],
        ratio_n=std[:, 1].mean().item() / fisher["sigma_n"],
    )


def grid_calibration(posts, theta, n_samples, generator) -> dict:
    """PIT Kolmogorov tests and HPD coverage of exact grid posteriors."""
    pit = torch.cat([p.cdf(theta[i : i + 1]) for i, p in enumerate(posts)])
    truth, samples = [], []
    for i, post in enumerate(posts):
        x = post.sample(n_samples, generator)
        truth.append(post.log_prob(theta[i : i + 1]))
        samples.append(post.log_prob(x)[None])
    hpd = hpd_coverage(torch.cat(truth), torch.cat(samples))
    return dict(pit_A=pit_ks(pit[:, 0]), pit_n=pit_ks(pit[:, 1]), hpd=hpd)


def exact_grids(problem, lat, maps, tracers, coarse, fine, values=None) -> list:
    """Exact grid posterior of every map, for a tracer set and fixed nuisance values."""
    stats = ShellStats.from_maps(lat, maps)
    return [
        grid_posterior(problem, lat, stats[i], tracers, values, coarse, fine)
        for i in range(len(maps))
    ]


def save_grids(path, posts) -> None:
    """Keep the exact grids: axes in float64, log density in float32."""
    items = [(p.a, p.n, p.density.clamp_min(1e-300).log().float()) for p in posts]
    torch.save(items, path)


def load_grids(path) -> list:
    saved = torch.load(path, weights_only=True)
    return [GridPosterior(a, n, log_post.double()) for a, n, log_post in saved]


def draw_test_set(problem, kind, count, seed, fg_amp=None, chunk=250):
    """Prior draws and maps of a fixed test set, always drawn on the CPU.

    The same seed gives the same maps on every device. A different fg_amp changes
    the foreground field only: all other random numbers are shared.
    """
    sim = Simulator(problem, kind)
    gen = make_generator(10_000 + seed)
    thetas, maps = [], []
    for i in range(0, count, chunk):
        theta = sim.sample_prior(min(chunk, count - i), gen)
        thetas.append(theta)
        maps.append(sim.simulate(theta, gen, fg_amp))
    return torch.cat(thetas), torch.cat(maps)


@torch.no_grad()
def model_outputs(model: NeuralPosterior, problem, theta, maps, n_samples, seed):
    """log q at the truth and samples with their log q, for every map (unit square)."""
    lo, width = box(problem)
    device = model.device
    gen = make_generator(seed, device)
    u_true = ((theta - lo) / width).float()
    truth, samples, log_q = [], [], []
    for i in range(0, len(maps), 50):
        m = maps[i : i + 50].to(device)
        truth.append(model.log_prob(u_true[i : i + 50].to(device), m).cpu())
        u, lq = model.sample(m, n_samples, gen)
        samples.append(u.cpu())
        log_q.append(lq.cpu())
    return u_true, torch.cat(truth), torch.cat(samples), torch.cat(log_q)


def calibration_summary(problem, u_true, log_q_true, samples, log_q) -> dict:
    """SBC rank tests, HPD coverage, mean log density at the truth, widths."""
    _, width = box(problem)
    n_samples = samples.shape[1]
    ranks = sbc_ranks(u_true, samples)
    std = (samples.double() * width).std(dim=1)
    hpd = hpd_coverage(log_q_true, log_q)
    return dict(
        n_maps=len(u_true),
        n_samples=n_samples,
        sbc_A=rank_ks(ranks[:, 0], n_samples),
        sbc_n=rank_ks(ranks[:, 1], n_samples),
        sbc_joint=rank_ks(joint_ranks(log_q_true, log_q), n_samples),
        rank_hist_A=rank_histogram(ranks[:, 0], n_samples),
        rank_hist_n=rank_histogram(ranks[:, 1], n_samples),
        hpd=hpd,
        hpd_gap={c: v - c for c, v in hpd.items()},
        mean_log_q_truth=log_q_true.double().mean().item(),
        median_std_A=std[:, 0].median().item(),
        median_std_n=std[:, 1].median().item(),
    )


def calibrate(model, problem, theta, maps, n_samples, seed) -> dict:
    out = model_outputs(model, problem, theta, maps, n_samples, seed)
    return calibration_summary(problem, *out)


@torch.no_grad()
def compare_with_exact(
    model, problem, posts, theta, maps, n_samples, seed, n_boot, per_map=False
):
    """Per map KL(exact || flow), width ratios and the exact widths, over test maps.

    With per_map, the KL and the two standard deviations of every map are kept.
    """
    lo, width = box(problem)
    log_area = width.log().sum()
    device = model.device
    gen, boot = make_generator(seed, device), make_generator(seed + 1)
    kl, ratio, area, gap, flow_std, exact_std = [], [], [], [], [], []
    for i, post in enumerate(posts):
        m = maps[i : i + 1].to(device)
        cells, _ = post.cells()
        u_cells = ((cells - lo) / width).float().to(device)
        log_q = model.log_prob_at(m, u_cells).double().cpu() - log_area
        kl.append(kl_to_exact(post, log_q))
        u, _ = model.sample(m, n_samples, gen)
        samples = lo + u[0].cpu().double() * width
        ratio.append(std_ratio(samples, post))
        area.append(area_ratio(samples, post))
        flow_std.append(samples.std(0))
        exact_std.append(post.std())
        u_true = ((theta[i : i + 1] - lo) / width).float().to(device)
        flow_truth = model.log_prob(u_true, m).double().cpu() - log_area
        gap.append((post.log_prob(theta[i : i + 1]) - flow_truth).item())
    kl, area = torch.tensor(kl), torch.tensor(area)
    ratio, flow_std, exact_std = (torch.stack(x) for x in (ratio, flow_std, exact_std))

    def interval(values):
        return bootstrap(values, "median", n_boot, generator=boot)

    out = dict(
        n_maps=len(posts),
        n_samples=n_samples,
        kl=interval(kl),
        mean_kl=kl.mean().item(),
        mean_log_density_gap=sum(gap) / len(gap),
        std_ratio_A=interval(ratio[:, 0]),
        std_ratio_n=interval(ratio[:, 1]),
        area_ratio=interval(area),
        median_exact_std_A=exact_std[:, 0].median().item(),
        median_exact_std_n=exact_std[:, 1].median().item(),
        median_flow_std_A=flow_std[:, 0].median().item(),
        median_flow_std_n=flow_std[:, 1].median().item(),
    )
    if per_map:
        out["per_map"] = dict(
            kl=kl.round(decimals=5).tolist(),
            exact_std=exact_std.round(decimals=5).tolist(),
            flow_std=flow_std.round(decimals=5).tolist(),
        )
    return out


def foreground_shift(
    model, problem, amps, count, seed, n_samples, n_boot, grids, calib_samples
) -> dict:
    """The flow and the exact posteriors on maps whose foreground amplitude is shifted.

    grids[(amp, "oracle")] holds the exact posteriors that know the true amplitude,
    grids[(amp, "fixed")] those that assume the fiducial one. The prior draws and all
    random numbers except the foreground scale are the same for every amplitude.
    """
    out = {}
    for amp in amps:
        theta, maps = draw_test_set(problem, "gaussian", count, seed, fg_amp=amp)
        entry = dict(flow=calibrate(model, problem, theta, maps, calib_samples, seed))
        for name in ("oracle", "fixed"):
            posts = grids[(amp, name)]
            gen = make_generator(seed + 2)
            entry[name] = dict(
                flow_vs_exact=compare_with_exact(
                    model, problem, posts, theta, maps, n_samples, seed, n_boot
                ),
                exact=grid_calibration(posts, theta, calib_samples, gen),
            )
        out[str(amp)] = entry
    return out


def compare_input_types(
    maps_model, spectra_model, problem, theta, maps, n_samples, seed, n_boot
) -> dict:
    """Maps against spectra on the same maps: log density at the truth and widths.

    Differences are maps minus spectra, paired over the test maps and bootstrapped.
    """
    _, width = box(problem)
    run = {
        "maps": model_outputs(maps_model, problem, theta, maps, n_samples, seed),
        "spectra": model_outputs(spectra_model, problem, theta, maps, n_samples, seed),
    }
    out = {name: calibration_summary(problem, *r) for name, r in run.items()}
    boot = make_generator(seed + 1)
    out["elpd_difference"] = paired_difference(
        run["maps"][1], run["spectra"][1], n_boot, generator=boot
    )
    std = {k: (r[2].double() * width).std(dim=1) for k, r in run.items()}
    ratio = std["maps"] / std["spectra"]
    for k, name in enumerate(("A", "n")):
        out[f"width_ratio_{name}"] = bootstrap(
            ratio[:, k], "median", n_boot, generator=boot
        )
    return out


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timing(problem, size, device, batch, repeats, n_samples, grid=(96, 160)) -> dict:
    """Seconds per training step, per batch of simulations, per posterior samples."""
    sim = Simulator(problem, "gaussian", device)
    cpu = Simulator(problem)
    stats = ShellStats.from_maps(
        cpu.lat, cpu.simulate(cpu.sample_prior(2, make_generator(0)), make_generator(1))
    )
    start = time.perf_counter()
    for i in range(2):
        grid_posterior(problem, cpu.lat, stats[i], (0, 1), None, *grid)
    out = dict(
        device=torch.cuda.get_device_name(0) if sim.device.type == "cuda" else "cpu",
        n_pix=problem.n_pix,
        batch=batch,
        exact_grid_seconds=(time.perf_counter() - start) / 2,
        exact_grid=dict(coarse=grid[0], fine=grid[1]),
    )
    for kind in ("maps", "spectra"):
        model = build_posterior(problem, sim.lat, kind, "12", size).to(sim.device)
        opt = torch.optim.Adam(model.network.parameters(), lr=3e-4)
        gen = make_generator(0, sim.device)
        batch_time = step_time = 0.0
        for i in range(repeats + 2):
            if i == 2:
                _sync(sim.device)
                batch_time = step_time = 0.0
            t0 = time.perf_counter()
            u, x = training_batch(sim, model, batch, gen)
            _sync(sim.device)
            t1 = time.perf_counter()
            loss = -model.network.log_prob(u, x).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            _sync(sim.device)
            batch_time += t1 - t0
            step_time += time.perf_counter() - t0
        theta = sim.sample_prior(1, gen)
        one = sim.simulate(theta, gen)
        t0 = time.perf_counter()
        for _ in range(2):
            model.sample(one, n_samples, gen)
        _sync(sim.device)
        out[kind] = dict(
            parameters=model.n_parameters,
            simulate_seconds_per_batch=batch_time / repeats,
            train_seconds_per_step=step_time / repeats,
            seconds_per_1000_samples=(time.perf_counter() - t0) / 2 * 1000 / n_samples,
        )
    out["load_average"] = load_average()
    return out
