import ast
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from io_harness import names, reader, report, stats, worker
from io_harness.question import cached, drop, fill
from io_harness.scratch import HELD, scratch


def test_speedup_ignores_what_hits_both():
    noise = np.random.default_rng(0).uniform(1, 3, 40)
    ratio, low, high = stats.speedup([[2 * x] for x in noise], [[x] for x in noise])
    assert ratio == pytest.approx(2) and low == pytest.approx(2, rel=0.5) and high == pytest.approx(2, rel=0.5)


def result(**seconds):
    """What `speed` saves, with times of 10 rounds that scatter by 1 %."""

    def entries(question, reader, took):
        rounds = [[took * (1 + i / 1000)] for i in range(10)]
        return {"question": question, "reader": reader, "times": rounds, "cpu": rounds}

    readers = dict.fromkeys(("mine", "theirs"))
    times = [entries(q, r, took) for q, pair in seconds.items() for r, took in zip(readers, pair, strict=True)]
    return {"readers": readers, "questions": {q: {"share": 1, "threads": 1} for q in seconds}, "times": times}


def test_changes_do_not_blame_the_machine():
    before = result(steady=(1, 4), slower=(1, 4), quicker=(1, 4))
    now = result(steady=(2, 8), slower=(3, 8), quicker=(1, 8), new=(1, 1))  # the machine takes twice as long
    _, _, _, *rows = report.changes(before, now)
    assert [(row.split(" | ")[0], row.split(" | ")[-1]) for row in rows] == [
        ("| slower", "0.67 |"),
        ("| quicker", "2.00 |"),
    ]


def test_a_dropped_file_is_cold(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(bytes(1 << 20))
    if not sys.platform.startswith("linux"):
        pytest.skip("only Linux can drop a file, and tells what it holds")
    assert cached(path) == 1
    drop([tmp_path])
    assert cached(tmp_path) == 0
    fill(tmp_path)
    assert cached(path) == 1
    drop([tmp_path])
    with open(path, "rb") as file:
        file.read(1)
    assert 0 < cached(path) <= 1


def takes(function):
    return names._takes(function)


def test_a_cold_file_gets_more_than_one_try(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(bytes(5000))
    arrives = iter([0.5, 0.01, 0])  # as when a server answers late to what was read ahead
    monkeypatch.setattr(worker, "cached", lambda _: next(arrives))
    worker._cool([path], timed=True)
    assert next(arrives, None) is None
    monkeypatch.setattr(worker, "cached", lambda _: 0.5)
    with pytest.raises(RuntimeError, match=r"50.0% of .*file stays"):
        worker._cool([path], timed=True, tries=2)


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


def test_the_report_tells_builds_apart(tmp_path, monkeypatch):
    class Reader(reader.Reader):
        libraries, builds = ("a_package_of_mine",), ("a_package_of_mine", "nothing_like_this")

    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "a_package_of_mine").mkdir()
    code = tmp_path / "a_package_of_mine" / "__init__.py"
    found = []
    for text in ("a = 1", "a = 2", "a = 1"):
        code.write_text(text)
        found.append(Reader().versions()["a_package_of_mine"])
    assert found[0] == found[2] != found[1] and found[0].startswith("unknown (build ")
    installed = tmp_path / "a_package_of_mine-1.2.dist-info"
    installed.mkdir()
    (installed / "METADATA").write_text("Metadata-Version: 2.1\nName: a_package_of_mine\nVersion: 1.2\n")
    assert Reader().versions()["a_package_of_mine"].startswith("1.2 (build ")
    (installed / "direct_url.json").write_text('{"url": "file:///a", "vcs_info": {"commit_id": "0123456789abcdef"}}')
    assert Reader().versions()["a_package_of_mine"].startswith("1.2 at 01234567 (build ")


def test_a_run_removes_what_killed_runs_left(tmp_path):
    left, other = tmp_path / "io-harness-left", tmp_path / "io-harness-other"
    left.mkdir(), other.mkdir()
    (left / HELD).touch(), (left / "large").touch()
    with scratch(tmp_path) as first, scratch(tmp_path) as second:
        assert first.is_dir() and second.is_dir() and first != second
        assert other.is_dir() and not left.exists()
    assert list(tmp_path.iterdir()) == [other]


def _start_often(folder):
    for _ in range(200):
        with scratch(folder) as mine:
            assert (mine / HELD).exists()


def test_runs_that_start_together_leave_each_other_alone(tmp_path):
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(_start_often, [tmp_path] * 4))
    assert not list(tmp_path.iterdir())


def test_no_function_replaces_another():
    """Python takes the last one of two functions with the same name, and the linter does not mind if both are used."""
    for path in Path(names.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for part in (tree, *(one for one in tree.body if isinstance(one, ast.ClassDef))):
            found = Counter(one.name for one in part.body if isinstance(one, ast.FunctionDef | ast.ClassDef))
            assert max(found.values(), default=1) == 1, (path, found.most_common(1))
