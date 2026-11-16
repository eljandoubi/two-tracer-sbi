"""Monotone rational-quadratic splines on the unit interval (Durkan et al., 2019)."""

import math

import torch
import torch.nn.functional as F

MIN_BIN = 1e-3
MIN_SLOPE = 1e-3


def n_params(n_bins: int) -> int:
    """Raw numbers per spline: bin widths, bin heights, and one slope per knot."""
    return 3 * n_bins + 1


def identity_raw(n_bins: int) -> torch.Tensor:
    """Raw numbers for which the spline is the identity map."""
    raw = torch.zeros(n_params(n_bins))
    raw[2 * n_bins :] = math.log(math.expm1(1.0 - MIN_SLOPE))
    return raw


def _unpack(raw: torch.Tensor, n_bins: int):
    room = 1.0 - MIN_BIN * n_bins
    widths = MIN_BIN + room * F.softmax(raw[..., :n_bins], dim=-1)
    heights = MIN_BIN + room * F.softmax(raw[..., n_bins : 2 * n_bins], dim=-1)
    slopes = MIN_SLOPE + F.softplus(raw[..., 2 * n_bins :])
    start = torch.zeros_like(widths[..., :1])
    knots_x = torch.cat([start, widths.cumsum(-1)], dim=-1)
    knots_y = torch.cat([start, heights.cumsum(-1)], dim=-1)
    return widths, heights, slopes, knots_x, knots_y


def _bin_of(value: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    inner = knots[..., 1:-1].contiguous()
    return torch.searchsorted(inner, value[..., None].contiguous()).squeeze(-1)


def _take(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return table.gather(-1, index[..., None]).squeeze(-1)


def _bin_terms(raw, n_bins, value, use_x):
    w, h, d, kx, ky = _unpack(raw, n_bins)
    k = _bin_of(value, kx if use_x else ky)
    return (
        _take(w, k),
        _take(h, k),
        _take(kx, k),
        _take(ky, k),
        _take(d, k),
        _take(d[..., 1:], k),
    )


def _slope_term(s, d0, d1, t):
    """d y / d x of the spline inside a bin, at relative position t."""
    u = t * (1.0 - t)
    denom = s + (d1 + d0 - 2.0 * s) * u
    return s**2 * (d1 * t**2 + 2.0 * s * u + d0 * (1.0 - t) ** 2) / denom**2


def rq_forward(x: torch.Tensor, raw: torch.Tensor, n_bins: int):
    """Map x in [0, 1] and return (y, log dy/dx); raw has n_params(n_bins) entries."""
    x = x.clamp(0.0, 1.0)
    w, h, kx, ky, d0, d1 = _bin_terms(raw, n_bins, x, True)
    s = h / w
    t = (x - kx) / w
    u = t * (1.0 - t)
    y = ky + h * (s * t**2 + d0 * u) / (s + (d1 + d0 - 2.0 * s) * u)
    return y, torch.log(_slope_term(s, d0, d1, t))


def rq_inverse(y: torch.Tensor, raw: torch.Tensor, n_bins: int):
    """Inverse of rq_forward: returns (x, log dx/dy)."""
    y = y.clamp(0.0, 1.0)
    w, h, kx, ky, d0, d1 = _bin_terms(raw, n_bins, y, False)
    s = h / w
    dy = y - ky
    g = d1 + d0 - 2.0 * s
    a = dy * g + h * (s - d0)
    b = h * d0 - dy * g
    c = -s * dy
    root = (b**2 - 4.0 * a * c).clamp_min(0.0).sqrt()
    t = 2.0 * c / (-b - root)
    return kx + t * w, -torch.log(_slope_term(s, d0, d1, t))
