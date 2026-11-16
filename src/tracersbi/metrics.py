"""Calibration, agreement with the exact posterior and bootstrap intervals."""

import math

import torch

from .exact import GridPosterior

LEVELS = (0.5, 0.68, 0.9, 0.95)


def kolmogorov_pvalue(d: float, n: int) -> float:
    """Asymptotic p value of the Kolmogorov distance d for n observations."""
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    if lam < 0.2:
        return 1.0
    total = sum(
        2 * (-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101)
    )
    return min(1.0, max(0.0, total))


def pit_ks(values: torch.Tensor) -> dict:
    """Kolmogorov distance of values in [0, 1] to the uniform law, and its p value."""
    x = values.double().flatten().sort().values
    n = len(x)
    i = torch.arange(1, n + 1, dtype=x.dtype, device=x.device)
    d = torch.maximum((i / n - x).max(), (x - (i - 1) / n).max()).item()
    return dict(ks=d, p_value=kolmogorov_pvalue(d, n))


def rank_ks(ranks: torch.Tensor, n_samples: int) -> dict:
    """Kolmogorov distance of ranks (0 to L) to the discrete uniform law, p value."""
    counts = torch.bincount(ranks.long().cpu(), minlength=n_samples + 1).double()
    ecdf = counts.cumsum(0) / counts.sum()
    ideal = torch.arange(1, n_samples + 2, dtype=torch.float64) / (n_samples + 1)
    d = (ecdf - ideal).abs().max().item()
    return dict(ks=d, p_value=kolmogorov_pvalue(d, int(counts.sum().item())))


def sbc_ranks(truth: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
    """Rank of the truth (B, 2) among the samples (B, L, 2), per parameter: 0 to L."""
    return (samples < truth[:, None, :]).sum(1)


def rank_histogram(ranks: torch.Tensor, n_samples: int, bins: int = 20) -> list:
    """Counts of the ranks (0 to L) in equal bins: flat for a calibrated posterior."""
    pick = ranks.long().cpu() * bins // (n_samples + 1)
    return torch.bincount(pick, minlength=bins).tolist()


def joint_ranks(log_q_truth: torch.Tensor, log_q_samples: torch.Tensor) -> torch.Tensor:
    """Rank of log q at the truth (B,) among log q at the samples (B, L): 0 to L."""
    return (log_q_samples < log_q_truth[:, None]).sum(1)


def hpd_coverage(log_q_truth, log_q_samples, levels=LEVELS) -> dict:
    """Share of cases whose truth lies in the highest density region of mass c.

    The region of mass c holds the points whose log density is at least the
    (1 - c) quantile of the log density of the samples.
    """
    out = {}
    for c in levels:
        floor = torch.quantile(log_q_samples.double(), 1 - c, dim=1)
        out[c] = (log_q_truth.double() >= floor).double().mean().item()
    return out


def kl_to_exact(post: GridPosterior, log_q: torch.Tensor) -> float:
    """KL(exact || q) summed over the cells of the exact grid.

    log_q is the log density of q at the cell centres, in the units of the grid.
    """
    _, mass = post.cells()
    log_p = (mass / (post.da * post.dn)).clamp_min(1e-300).log()
    terms = torch.where(mass > 0, mass * (log_p - log_q.double()), 0.0)
    return terms.sum().item()


def std_ratio(samples: torch.Tensor, post: GridPosterior) -> torch.Tensor:
    """Standard deviation of the samples (L, 2) over that of the exact posterior."""
    return samples.double().std(dim=0) / post.std()


def area_ratio(samples: torch.Tensor, post: GridPosterior) -> float:
    """sqrt(det Cov of the samples / det Cov of the exact posterior)."""
    cov = torch.cov(samples.double().T)
    return (torch.det(cov) / torch.det(post.cov())).sqrt().item()


def bootstrap(values, stat="median", n_boot=2000, level=0.95, generator=None) -> dict:
    """Bootstrap interval of the median or mean of per-map values, resampling maps."""
    x = values.double().flatten()
    pick = torch.randint(len(x), (n_boot, len(x)), generator=generator)
    draws = x[pick]
    if stat == "median":
        boot, value = draws.quantile(0.5, dim=1), x.quantile(0.5)
    else:
        boot, value = draws.mean(dim=1), x.mean()
    edge = torch.tensor([(1 - level) / 2, (1 + level) / 2], dtype=torch.float64)
    low, high = boot.quantile(edge)
    return dict(value=value.item(), low=low.item(), high=high.item())


def paired_difference(a, b, n_boot=2000, level=0.95, generator=None) -> dict:
    """Mean of a - b over the same maps, with a bootstrap interval over maps."""
    if a.shape != b.shape:
        raise ValueError("a paired comparison needs one value per map for each method")
    out = bootstrap(a.double() - b.double(), "mean", n_boot, level, generator)
    out["share_a_larger"] = (a > b).double().mean().item()
    return out
