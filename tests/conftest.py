from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """The path of a family of files so small that a test can ask all of its questions."""
    from io_harness import data, speed

    monkeypatch.setattr(speed, "LOCK", str(tmp_path / "lock"))  # these times mean nothing, so nobody has to wait
    monkeypatch.setenv("IO_HARNESS_DATA", str(tmp_path / "data"))
    family = str(Path(__file__).parent / "toy")
    for file in data.files(family):
        data.fetch(file)
    return family
