"""Online training of the posterior: fresh simulations at every step."""

import math
import time

import torch

from .models import NeuralPosterior
from .simulator import Simulator
from .util import load_average, make_generator

WARMUP = 200


def learning_rate(step, total, lr, lr_end, warmup=WARMUP) -> float:
    """Linear warm-up, then a cosine from lr down to lr_end."""
    cosine = lr_end + 0.5 * (lr - lr_end) * (1 + math.cos(math.pi * step / total))
    return cosine * min(1.0, (step + 1) / warmup)


def training_batch(sim: Simulator, model: NeuralPosterior, batch, generator=None):
    """Prior draws and the features of their maps: (u, x), float32."""
    theta = sim.sample_prior(batch, generator)
    x = model.features(sim.simulate(theta, generator))
    return sim.to_unit(theta).float(), x


def validation_set(sim, model, size, seed, chunk=256):
    """A fixed set of simulations (u, x), drawn in chunks to bound the memory."""
    gen = make_generator(seed, sim.device)
    parts = [
        training_batch(sim, model, min(chunk, size - i), gen)
        for i in range(0, size, chunk)
    ]
    return tuple(torch.cat(p) for p in zip(*parts, strict=True))


@torch.no_grad()
def mean_nll(model: NeuralPosterior, data, chunk=1024) -> float:
    """Mean negative log density of the truth over a set (u, x), unit square."""
    u, x = data
    total = 0.0
    for i in range(0, len(u), chunk):
        total -= model.network.log_prob(u[i : i + chunk], x[i : i + chunk]).sum().item()
    return total / len(u)


def train(
    sim: Simulator,
    model: NeuralPosterior,
    steps: int,
    batch: int = 512,
    lr: float = 3e-4,
    lr_end: float = 1e-5,
    seed: int = 0,
    val_size: int = 2048,
    val_every: int = 500,
    minutes: float | None = None,
    log=None,
    warmup: int = WARMUP,
    clip: float = 1.0,
) -> dict:
    """Minimise the mean of -log q(u | x) on fresh simulations, keep the best weights.

    The weights with the lowest loss on a fixed validation set (seed + 20000) are
    restored at the end. Steps whose gradient is not finite are skipped and counted.
    With minutes set, the first 30 steps are timed and the number of steps is chosen
    to fill that budget. Returns the history and a summary.
    """
    model.to(sim.device)
    network = model.network
    opt = torch.optim.Adam(network.parameters(), lr=lr)
    gen = make_generator(seed, sim.device)
    val = validation_set(sim, model, val_size, seed + 20_000)
    total = max(steps, 31) if minutes else steps
    history, best, best_state, run, skipped = [], math.inf, None, 0.0, 0
    t0 = time.perf_counter()
    step = 0
    while step < total:
        if minutes and step == 30:
            per_step = (time.perf_counter() - t0) / 30
            total = max(31, int(0.95 * minutes * 60 / per_step))
            if log:
                log(dict(step=30, planned_steps=total, seconds_per_step=per_step))
        rate = learning_rate(step, total, lr, lr_end, warmup)
        for group in opt.param_groups:
            group["lr"] = rate
        u, x = training_batch(sim, model, batch, gen)
        loss = -network.log_prob(u, x).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), clip)
        if torch.isfinite(norm) and torch.isfinite(loss):
            opt.step()
            run = loss.item() if step == 0 else 0.98 * run + 0.02 * loss.item()
        else:
            skipped += 1
        step += 1
        if step % val_every == 0 or step == total:
            nll = mean_nll(model, val)
            history.append(
                dict(
                    step=step,
                    train_nll=run,
                    val_nll=nll,
                    lr=rate,
                    seconds=time.perf_counter() - t0,
                )
            )
            if log:
                log(history[-1])
            if nll < best:
                best = nll
                best_state = {
                    k: v.detach().clone() for k, v in network.state_dict().items()
                }
    if best_state is not None:
        network.load_state_dict(best_state)
    seconds = time.perf_counter() - t0
    summary = dict(
        steps=step,
        skipped_steps=skipped,
        batch=batch,
        learning_rate=lr,
        seconds=seconds,
        seconds_per_step=seconds / max(step, 1),
        best_val_nll=best,
        parameters=model.n_parameters,
        load_average=load_average(),
        device=str(sim.device),
    )
    return dict(history=history, summary=summary)
