"""Seeds, JSON output and the load average, shared by modules and scripts."""

import json
import math
import os
from pathlib import Path

import torch


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def clean(x):
    """Make a result tree valid JSON: string keys, lists, no NaN or infinity."""
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path: str | os.PathLike, data: dict) -> str:
    """Write a result file with sorted keys and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=1, sort_keys=True) + "\n")
    return str(path)


def load_average() -> float:
    return os.getloadavg()[0]
