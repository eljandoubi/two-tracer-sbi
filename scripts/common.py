"""Command line handling, paths and names shared by the scripts."""

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="tiny CPU run")
    mode.add_argument("--full", action="store_true", help="full sizes, writes results/")
    default = "cuda" if torch.cuda.is_available() else "cpu"
    p.add_argument("--device", default=default)
    p.add_argument("--seed", type=int, default=0, help="training and test seed")
    return p


def size(args) -> str:
    return "smoke" if args.smoke else "full"


def results_dir(args) -> Path:
    """results/ for full runs, results/smoke/ (ignored by git) for smoke runs."""
    return ROOT / "results" / "smoke" if args.smoke else ROOT / "results"


def work_dir(args, name: str) -> Path:
    """Checkpoints and cached grids: not results, never committed."""
    path = ROOT / name / size(args)
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_name(field: str, kind: str, tracers: str, noise_scale: float = 1.0) -> str:
    name = f"{field}_{kind}_{tracers}"
    return name if noise_scale == 1.0 else f"{name}_ns{noise_scale:g}"


def checkpoint_path(args, name: str) -> Path:
    return work_dir(args, "checkpoints") / f"{name}_seed{args.seed}.pt"
