"""What a question is, and what it can draw on. This module runs in the environment of every reader, so it needs
nothing but Python.
"""

import ctypes
import functools
import itertools
import mmap
import os
import random
import shutil
import sys
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from io_harness import data, server

RULES = ("exact", "named", "values", "close", "near")
PAGE = mmap.PAGESIZE
PLANNED = "planned"  # the name of whatever question of plan.py is asked just now
THREADS = int(os.environ.get("IO_HARNESS_THREADS", 4))  # for the questions about several threads


class Silent:
    """What a reader returns that did the work for a question, but has no answer to compare, as the machine alone."""


@dataclass(frozen=True, eq=False)
class Rows:
    """An argument with an array for each row: all of their values, and how many each row has. A reader gets it as a
    list of such arrays as its library is for, or as an array of Arrow.
    """

    values: object
    lengths: object
    arrow: bool = False


@dataclass(frozen=True, eq=False)
class Listed:
    """An argument that every reader gets as a list of Python, with the numbers or texts of this array."""

    values: object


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
    before   how many times the same is asked before the clock starts, but after the files were made or dropped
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
    before: int = 0
    draws: int = 1
    timed: bool = True

    def __post_init__(self):
        if isinstance(self.rule, str) and self.rule not in RULES:
            raise ValueError(f"{self.name}: no rule {self.rule!r}")


@dataclass(frozen=True)
class Planned(Question):
    """A question about one file that a plan.py has made, see sweep.py: also what it said, and where the file is."""

    said: dict | None = None
    path: str = ""


def planned(said, name, file="file", path=""):
    """What plan.py `said` as a question, see sweep.py. With `look`, the reader gets the path `new` to write to."""
    given, opened, look = said.get("given") or {}, said.get("opened"), said.get("look")

    def whole(draw):
        path = str(draw.file(file))
        first = {} if opened else {"paths": [path]} if said.get("several") else {"path": path}
        return first | given | ({"new": draw.new("written")} if look else {})

    first = opened and (opened[0], lambda draw: {"path": draw.file(file)} | opened[1])
    more = {"files": (file,), "rule": said.get("rule", "exact"), "said": said, "path": str(path)}
    if look:
        more["look"] = lambda truth, written: getattr(truth, look[0])(written, **look[1])
    return Planned(name, "", said["ask"], whole, first, **more)


def in_three_ways(name, group, ask, **more):
    """A question for one thread, for several, and for one with a cold disk."""
    yield Question(name, group, ask, **more)
    yield Question(f"{name}, {THREADS} threads", group, ask, threads=THREADS, **more)
    yield Question(f"{name}, cold", group, ask, cold=True, **more)


@dataclass
class Draw:
    """Where the arguments of one call come from: files, a place to write, and random numbers that all readers share."""

    find: Callable[[str], Path]
    folder: Path
    seed: object = 0
    paths: list = field(default_factory=list)  # that were handed out, to drop them from the page cache
    made: list = field(default_factory=list)  # paths of new files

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
        return arrays(str(self.find(name)))

    def copies(self, name, n=1, again=False):
        """Paths of `n` copies of a file that no reader has seen, because they were made just now. Nor has it seen the
        paths, unless they should be the same `again`. Some libraries remember what a path was.
        """
        source, folder = self.find(name), self.folder / "copies"
        shutil.rmtree(folder, ignore_errors=True)
        folder = folder / ("again" if again else str(next(_numbers)))
        folder.mkdir(parents=True)
        made = [folder / f"{i}{''.join(source.suffixes)}" for i in range(n)]
        for path in made:
            shutil.copytree(source, path) if source.is_dir() else shutil.copyfile(source, path)
        self.paths += map(str, made)
        return [str(path) for path in made]

    def copy(self, name):
        return self.copies(name)[0]

    def one_of(self, *names):
        """The path of a copy of one of these files, which is the same path in every draw. So a library that remembers
        what was there gives an old answer.
        """
        return self.copies(self.random.choice(names), again=True)[0]

    def served(self, name, way, scheme="http"):
        """The address of a file on a server that behaves in one of the ways of server.py. Nobody has asked for this
        address before. For "s3" the environment says where the server is, and has a name for libraries that want one.
        """
        path = Path(self.file(name)).relative_to(data.folder())
        bucket = {"http": f"{server.address()}/{way}", "s3": f"s3://{way}"}[scheme]
        if scheme == "s3":
            os.environ |= {"AWS_ENDPOINT_URL": server.address(), "AWS_REGION": "us-east-1"}
            os.environ |= {"AWS_ALLOW_HTTP": "true", "AWS_SKIP_SIGNATURE": "true"}
            os.environ |= {"AWS_ACCESS_KEY_ID": "nobody", "AWS_SECRET_ACCESS_KEY": "nothing"}  # s3fs has to sign
        return f"{bucket}/{next(_numbers)}/{urllib.parse.quote(str(path))}"

    def new(self, name):
        """A path to write to, where nothing is."""
        path = self.folder / name
        shutil.rmtree(path, ignore_errors=True)  # some formats are folders
        path.unlink(missing_ok=True)
        self.made.append(str(path))
        return str(path)

    def own(self, name):
        """A path for a file that a reader writes once, in its own format, and then reads for several questions. It is
        the only one that a cold question drops from the page cache.
        """
        self.paths[:] = [str(self.folder / name)]
        return self.paths[0]


_numbers = itertools.count()


@functools.cache
def arrays(path):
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


def cached(path):
    """How much of a file, or of a folder, is in the page cache, from 0 to 1. None where the system does not tell."""
    found = [_pages(file) for file in _files(path)]
    if None in found:
        return None
    return sum(inside for inside, _ in found) / (sum(pages for _, pages in found) or 1)


def _pages(path):
    """(pages in the cache, all pages) of a file. mincore takes a mapping, but nothing is read. Python has a function of
    its own for a flag of preadv that could tell the same, but many builds lack it, and Ceph and NFS do not know it.
    """
    size = os.path.getsize(path)
    if not size:
        return 0, 0
    if not sys.platform.startswith("linux") or not os.access(path, os.W_OK):  # it says yes for the files of others
        return None
    library = _library()
    with open(path, "rb") as file:
        start = library.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, file.fileno(), 0)
    if start == ctypes.c_void_p(-1).value:
        return None
    pages = ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
    failed = library.mincore(start, size, pages)
    library.munmap(start, size)
    return None if failed else (len(pages) - pages.raw.count(b"\0"), len(pages))


@functools.cache
def _library():
    library = ctypes.CDLL(None)
    library.mmap.restype = ctypes.c_void_p
    library.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, *[ctypes.c_int] * 3, ctypes.c_long]
    library.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    library.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return library


def fill(path):
    """Have all of a file, or of a folder, in the page cache."""
    for one in _files(path):
        found = _pages(one)
        if not found or found[0] < found[1]:
            with open(one, "rb", buffering=0) as file:
                while file.read(1 << 22):
                    pass


def drop(paths):
    """Drop files, and all files in folders, from the page cache. Only Linux can do that, and only for files that nobody
    has mapped.
    """
    for path in paths:
        for one in _files(path):
            with open(one, "rb") as file:
                os.fsync(file.fileno())
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
