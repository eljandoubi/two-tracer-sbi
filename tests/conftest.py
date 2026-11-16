from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture
def scripts(monkeypatch, tmp_path):
    """The scripts, with their output folders redirected to a temporary root."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import common

    monkeypatch.setattr(common, "ROOT", tmp_path)
    return tmp_path
