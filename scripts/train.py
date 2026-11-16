"""Train a posterior on online simulations (fresh maps at every step)."""

import torch
from common import checkpoint_path, model_name, parser, results_dir, size

from tracersbi.models import build_posterior, problem_for, save_checkpoint
from tracersbi.simulator import Simulator
from tracersbi.training import train
from tracersbi.util import write_json

PRESETS = {
    "smoke": dict(steps=300, batch=64, val_size=256, val_every=100, warmup=20, lr=3e-3),
    "full": dict(
        steps=20000, batch=512, val_size=2048, val_every=500, warmup=200, lr=3e-4
    ),
}


def parse(argv=None):
    p = parser(__doc__)
    p.add_argument("--field", choices=("gaussian", "lognormal"), default="gaussian")
    p.add_argument("--input", choices=("maps", "spectra"), default="maps")
    p.add_argument("--tracers", choices=("1", "2", "12"), default="12")
    p.add_argument("--noise-scale", type=float, default=1.0, help="times both noises")
    p.add_argument("--minutes", type=float, default=None, help="fill this time budget")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="default 512 (smoke 64)")
    p.add_argument("--lr", type=float, default=None, help="peak rate (default 3e-4)")
    p.add_argument("--init", default=None, help="start from the weights of a model")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    cfg = PRESETS[size(args)]
    problem = problem_for(size(args), noise_scale=args.noise_scale)
    sim = Simulator(problem, args.field, args.device)
    torch.manual_seed(args.seed)
    model = build_posterior(problem, sim.lat, args.input, args.tracers, size(args))
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=True)
        model.network.load_state_dict(saved["state"])
    name = model_name(args.field, args.input, args.tracers, args.noise_scale)
    out = train(
        sim,
        model,
        steps=args.steps or cfg["steps"],
        batch=args.batch or cfg["batch"],
        lr=args.lr or cfg["lr"],
        seed=args.seed,
        val_size=cfg["val_size"],
        val_every=cfg["val_every"],
        warmup=cfg["warmup"],
        minutes=args.minutes,
        log=print,
    )
    meta = dict(
        name=name,
        seed=args.seed,
        noise_scale=args.noise_scale,
        init=args.init,
        **out["summary"],
    )
    save_checkpoint(checkpoint_path(args, name), model, **meta)
    log = dict(meta, minutes_requested=args.minutes, history=out["history"])
    log.update(config=model.config, field=args.field, size=size(args))
    print(write_json(results_dir(args) / f"train_{name}_seed{args.seed}.json", log))


if __name__ == "__main__":
    main()
