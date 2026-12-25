"""What a question is, and what it can draw on. This module runs in the environment of every reader, so it needs
nothing but Python.
"""

import contextlib
import functools
import os
import random
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

RULES = ("exact", "values", "close")


class NotOffered(Exception):
    """A reader raises this when its library has no such function. That is no mistake, but it is no answer either."""


@dataclass(frozen=True)
class Question:
    """One thing that a user asks of a library, with the arguments for real files.

    name     unique in its family, for example "DES: 1000 cutouts"
    group    questions of a group are asked together, and a command can name it
    ask      the method of the reader. The contract of the family says what it has to return
    given    makes the arguments of one call from a `Draw`, before the clock starts. It is called again for every call,
             so that a library cannot live on what it remembers. The same draw gives the same arguments to all readers
    opened   the method that opens something once, before the clock starts, and what it is given. The result is the
             first argument of every call
    files    the data that must be there, by the names in data.toml
    rule     how an answer is compared with the truth: one of RULES, or a number, which is the largest distance between
             a value and the true one. answers.py has the details
    look     for calls that write: what the truth reader reads from the written file. The same is read from the file
             that the truth reader wrote itself, and compared
    share    how many things one call delivers. Times are divided by it
    threads  how many threads a reader may use
    cold     drop the files from the page cache before each call
    draws    how many different draws the answers are compared for
    timed    False for questions that are only about the answer
    """

    name: str
    group: str
    ask: str
    given: Callable[["Draw"], dict]
    opened: tuple[str, Callable[["Draw"], dict]] | None = None
    files: tuple[str, ...] = ()
    rule: str | float = "exact"
    look: Callable | None = None
    share: int = 1
    threads: int = 1
    cold: bool = False
    draws: int = 1
    timed: bool = True

    def __post_init__(self):
        if isinstance(self.rule, str) and self.rule not in RULES:
            raise ValueError(f"{self.name}: no rule {self.rule!r}")


@dataclass
class Draw:
    """Where the arguments of one call come from: files, a place to write, and random numbers that all readers share."""

    find: Callable[[str], Path]
    folder: Path
    seed: object = 0
    paths: list = field(default_factory=list)  # that were handed out, to drop them from the page cache

    def __post_init__(self):
        self.random = random.Random(repr(self.seed))

    def file(self, name):
        """The path of a file of the family's data."""
        path = str(self.find(name))
        self.paths.append(path)
        return path

    def arrays(self, name):
        """The array or the dictionary of arrays in a .npy or .npz file of the data. The caller gets it again and again,
        and must not change it.
        """
        return _arrays(str(self.find(name)))

    def copies(self, name, n=1):
        """Paths of `n` copies of a file that no reader has seen, because they were made just now."""
        source, folder = self.find(name), self.folder / "copies"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        made = [folder / f"{i}{source.suffix}" for i in range(n)]
        for path in made:
            shutil.copytree(source, path) if source.is_dir() else shutil.copyfile(source, path)
        self.paths += map(str, made)
        return [str(path) for path in made]

    def copy(self, name):
        return self.copies(name)[0]

    def new(self, name):
        """A path to write to, where nothing is."""
        path = self.folder / name
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        return str(path)


@functools.cache
def _arrays(path):
    import numpy as np

    found = np.load(path)
    return found if path.endswith(".npy") else dict(found)


def corners(draw, shape, size, n):
    """`n` random places [(y, x), ...] for boxes of `size` x `size` in an image. They are the lowest pixels, from 0."""
    return [tuple(draw.random.randrange(length - size + 1) for length in shape[-2:]) for _ in range(n)]


def _files(path):
    """The file itself, or all files in a folder."""
    path = Path(path)
    return [one for one in path.rglob("*") if one.is_file()] if path.is_dir() else [path]


def is_cached(path, probes=64):
    """Whether any of some pages of a file, or of the files in a folder, is in the page cache. None where the system
    cannot tell.
    """
    if not hasattr(os, "RWF_NOWAIT"):
        return None
    found = [_is_cached(file, probes) for file in _files(path)]
    return None if None in found else any(found)


def _is_cached(path, probes):
    with open(path, "rb", buffering=0) as file:
        size = os.fstat(file.fileno()).st_size
        for i in range(min(probes, size // 4096 + 1)):
            offset = size * i // probes // 4096 * 4096
            try:
                if os.preadv(file.fileno(), [bytearray(1)], offset, os.RWF_NOWAIT):
                    return True
            except BlockingIOError:
                pass
            except OSError:  # the file system does not know this flag
                return None
    return False


def drop(paths):
    """Drop files, and all files in folders, from the page cache. Only Linux can do that, and only for files that nobody
    has mapped.
    """
    for path in paths:
        for one in _files(path):
            with open(one, "rb") as file:
                os.fsync(file.fileno())
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
