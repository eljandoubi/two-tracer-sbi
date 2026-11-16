import json
import math

import torch

from tracersbi.util import clean, make_generator, write_json


def test_generators_with_one_seed_agree():
    a = torch.rand(3, generator=make_generator(5))
    b = torch.rand(3, generator=make_generator(5))
    assert torch.equal(a, b)


def test_results_are_valid_json_without_nan(tmp_path):
    data = {2: torch.tensor([1.0, 2.0]), "b": (math.nan, math.inf, 3), "a": 1.5}
    path = write_json(tmp_path / "out" / "r.json", data)
    text = open(path).read()
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"2": [1.0, 2.0], "a": 1.5, "b": [None, None, 3]}
    assert list(json.loads(text)) == ["2", "a", "b"]
    assert clean(torch.tensor(1.0)) == 1.0
