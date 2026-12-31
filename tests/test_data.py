import dataclasses
import hashlib
import io
import random
import urllib.error

import numpy as np
import pytest

from io_harness import data
from io_harness.asdf import trees
from io_harness.damage import _concerned
from io_harness.hats import tables
from io_harness.pulsar import sigproc
from io_harness.question import Draw, Question


def test_names_of_parts():
    assert data.names(["zarr.json", "t/{9..11}.0"]) == ["zarr.json", "t/9.0", "t/10.0", "t/11.0"]
    assert data.names(["{0..1}/{5..6}"]) == ["0/5", "0/6", "1/5", "1/6"]


class Archive:
    """What stands in for all servers: names, their contents, and how often each is busy at first."""

    def __init__(self, files, busy=0):
        self.files, self.busy, self.asked = files, dict.fromkeys(files, busy), []

    def __call__(self, address, byte_range=None):
        name = address.split("://archive/")[1]
        self.asked.append(name)
        if self.busy[name]:
            self.busy[name] -= 1
            raise urllib.error.HTTPError(address, 429, "slowly", {"Retry-After": "0"}, None)
        answer = io.BytesIO(self.files[name])
        answer.status, answer.headers = 200, {}
        return answer


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A file of a family that is a folder, with some of the files that an archive has."""
    monkeypatch.setenv("IO_HARNESS_DATA", str(tmp_path))
    files = {"a/meta.json": b"{}", "a/c/0": b"zero", "a/c/1": b"one"}
    lines = "".join(f"{name[2:]} {hashlib.sha256(files[name]).hexdigest()}\n" for name in sorted(files))
    whole = hashlib.sha256(lines.encode()).hexdigest()
    more = {"address": "https://archive/a", "size": 9, "sha256": whole, "parts": ("meta.json", "c/{0..1}")}
    return data.File("toy", "A", "A", tests="", **more), files


def test_fetches_the_parts_of_a_folder(folder, monkeypatch):
    file, files = folder
    archive = Archive(files, busy=1)
    monkeypatch.setattr(data, "_open", archive)
    data.fetch(file)
    assert sorted(archive.asked) == sorted([*files] * 2)
    assert {str(one.relative_to(file.local)) for one in file.local.rglob("*") if one.is_file()} == set(
        data.names(file.parts)
    )
    data.check(file)
    (file.local / "c/1").write_bytes(b"two")
    with pytest.raises(OSError, match="not the file"):
        data.check(file)


def test_refuses_parts_that_changed(folder, monkeypatch):
    file, files = folder
    monkeypatch.setattr(data, "_open", Archive(files | {"a/c/1": b"two"}))
    with pytest.raises(OSError, match="does not send the file"):
        data.fetch(file)
    assert not file.is_here


def test_adds_a_file_to_the_list(tmp_path, monkeypatch):
    monkeypatch.setenv("IO_HARNESS_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(data, "_open", Archive({"b/one.npy": b"four"}))
    family = tmp_path / "small"
    family.mkdir()
    asked = ["add", str(family), "One", "https://archive/b/one.npy", 'it has a "name"']
    assert not data.main(asked)
    (file,) = data.files(str(family), listed="more.toml")
    assert (file.size, file.path, file.tests) == (4, "more/one.npy", 'it has a "name"')
    assert file.is_here
    data.check(file)
    data.remove(file)
    assert not file.is_here
    with pytest.raises(ValueError, match="has a file One already"):
        data.main(asked)


def test_takes_http_only_with_a_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("IO_HARNESS_DATA", str(tmp_path))
    monkeypatch.setattr(data, "_open", Archive({"a": b"four"}))
    file = data.File("small", "A", "a", "", "http://archive/a", 4)
    with pytest.raises(ValueError, match="no hash"):
        data.fetch(file)
    file = dataclasses.replace(file, sha256=hashlib.sha256(b"four").hexdigest())
    data.fetch(file)
    data.check(file)


def test_new_paths_are_free(tmp_path):
    draw = Draw(None, tmp_path)
    (tmp_path / "a.zarr").mkdir()
    (tmp_path / "a.zarr/zarr.json").write_text("{}")
    (tmp_path / "b").write_text("")
    assert not any((tmp_path / name).exists() for name in ("a.zarr", "b") if draw.new(name))


def test_damages_what_a_question_is_about(tmp_path):
    store = tmp_path / "store"
    for name in ("one", "two"):
        (store / name).mkdir(parents=True)
        (store / name / "0").write_text(name)
    by_name = Question("a", "a", "array", lambda draw: {"path": draw.file("A"), "name": "two"}, files=("A",))
    by_path = Question("b", "a", "array", lambda draw: {"path": f"{draw.file('A')}/two/0"}, files=("A",))
    for question in (by_name, by_path):
        some = [_concerned(question, store, random.Random(i)) for i in range(50)]
        assert sum(files == [store / "two/0"] for files in some) > 30
        assert max(map(len, some)) == 2


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16])
def test_samples_of_sigproc(tmp_path, bits):
    numbers = np.random.default_rng(bits).integers(0, 1 << bits, (30, 2, 16)).astype("u2" if bits == 16 else "u1")
    sigproc.write(tmp_path / "a.fil", numbers, bits, {"tsamp": 0.5, "source_name": "J0000"})
    header, start = sigproc.header(tmp_path / "a.fil")
    assert header == {"nchans": 16, "nbits": bits, "nifs": 2, "tsamp": 0.5, "source_name": "J0000"}
    content = np.fromfile(tmp_path / "a.fil", "u1", offset=start)
    if bits < 8:  # the first number is in the lowest bits
        found = [(byte >> shift) & (1 << bits) - 1 for byte in content.tolist() for shift in range(0, 8, bits)]
    else:
        found = content.view(numbers.dtype)
    assert np.array_equal(np.reshape(found, numbers.shape), numbers)


def test_the_first_bit_of_psrfits_is_the_highest():
    assert sigproc.packed(np.array([1, 0, 0, 0, 0, 0, 1, 1]), 1, "big").tolist() == [0b10000011]
    assert sigproc.packed(np.array([3, 0, 1, 2]), 2, "big").tolist() == [0b11000110]
    assert sigproc.packed(np.array([3, 0, 1, 2]), 2, "little").tolist() == [0b10010011]


def test_rows_in_any_order_are_the_same_table():
    one = {"id": np.array([3, 1, 2]), "word": ["c", "a", None], "flux": tables.Lists(np.arange(6), [1, 2, 3])}
    batches = [{"id": np.array([2]), "word": [None], "flux": tables.Lists(np.array([3, 4, 5]), [3])}]
    batches += [{"id": np.array([1, 3]), "word": ["a", "c"], "flux": tables.Lists(np.array([1, 2, 0]), [2, 1])}]
    for found in (tables.in_order(one), tables.in_order(tables.together(batches))):
        assert found["id"].tolist() == [1, 2, 3] and found["word"] == ["a", None, "c"]
        assert found["flux"]["values"].tolist() == [1, 2, 3, 4, 5, 0]
        assert found["flux"]["lengths"].tolist() == [2, 3, 1]


def test_paths_in_a_tree():
    tree = {"a": [{"b": 1}, 2], "c": {"d": None}}
    assert dict(trees.everything(tree)) == {"a": tree["a"], "a/0": {"b": 1}, "a/0/b": 1, "a/1": 2, "c": {"d": None}} | {
        "c/d": None
    }
    assert trees.at(tree, "a/0/b") == 1
