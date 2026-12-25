import re
import sys

import numpy as np
import pytest

from io_harness import names, stats
from io_harness.question import cached, drop


def test_speedup_ignores_what_hits_both():
    noise = np.random.default_rng(0).uniform(1, 3, 40)
    ratio, low, high = stats.speedup([[2 * x] for x in noise], [[x] for x in noise])
    assert ratio == pytest.approx(2) and low == pytest.approx(2, rel=0.5) and high == pytest.approx(2, rel=0.5)


def test_a_dropped_file_is_cold(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(bytes(1 << 20))
    if not sys.platform.startswith("linux"):
        pytest.skip("only Linux can drop a file, and tells what it holds")
    assert cached(path) == 1
    drop([tmp_path])
    assert cached(tmp_path) == 0
    with open(path, "rb") as file:
        file.read(1)
    assert 0 < cached(path) <= 1


def takes(function):
    return names._takes(function)


@pytest.mark.parametrize(
    ("old", "new", "what"),
    [
        (lambda a, b=1: 0, lambda a, b=1, c=2: 0, None),
        (lambda a, *, b=1: 0, lambda a, b=1: 0, None),
        (lambda a, *, b=1: 0, lambda a, **rest: 0, None),
        (lambda a, b=1: 0, lambda a: 0, "no longer takes b"),
        (lambda a, b=1: 0, lambda a, b=2: 0, "b is 2 by default, and not 1"),
        (lambda a, b=1: 0, lambda a, *, b=1: 0, "takes b as keyword_only"),
        (lambda a, b: 0, lambda b, a: 0, "another order"),
        (lambda a: 0, lambda a, b: 0, "needs b"),
        (lambda *a: 0, lambda a: 0, r"no longer takes \*a"),
    ],
)
def test_arguments(old, new, what):
    found = list(names._arguments(takes(old), takes(new)))
    assert bool(found) == bool(what)
    assert not what or re.search(what, found[0])


def test_known_failures(pytester):
    pytester.makepyfile("def test_a(): assert 0\ndef test_b(): pass\ndef test_c(): assert 0")
    known = pytester.makefile(".txt", known="# remark\ntest_known_failures.py::test_a\ntest_known_failures.py::test_b")
    run = pytester.runpytest("-p", "io_harness.known", "--known", known)
    assert run.ret == 1
    run.stdout.fnmatch_lines(["PASSES test_known_failures.py::test_b", "NEW FAILURE test_known_failures.py::test_c"])
    run = pytester.runpytest("-p", "io_harness.known", "--known", known, "-k", "not test_c")
    assert run.ret == 0
