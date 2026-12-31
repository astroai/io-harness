"""The least work for plain numbers, in C: what the machine needs when a library adds nothing. See least.c.

It is right about the numbers, so its answers are compared like all others. There are several ways to do the work, and
none of them is the quickest for all sizes and machines. The first request of a kind, which nobody should time, tries
all of them, and later ones take the best. Large answers go into the memory of an earlier answer, if nobody holds that
any more, because new memory costs time. A reader that is about as fast as this has no way to become much faster.
"""

import ctypes
import functools
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from io_harness import data
from io_harness.question import cached, drop

SOURCE = Path(__file__).with_name("least.c")
FLAGS = ["-std=gnu17", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra", "-shared", "-fPIC", "-pthread"]
if platform.machine() == "x86_64":  # compilers take half of the widest registers unless one asks for all
    FLAGS.append("-mprefer-vector-width=512")
MAP, STREAM, WHOLE, HELP, BLOCKS, LARGE = 1, 2, 4, 8, 16, 32  # as in least.c
# A mapping saves a copy. It takes care when another program cuts the file off: see examples/safe_map.c.
WAYS = (0, MAP) if int(os.environ.get("IO_HARNESS_MAPS", 1)) else (0,)
TRIES = 3  # of each way
ENOUGH = 20  # seconds of trying, from which on each way is tried only once
KEEP = 1 << 20  # bytes of an answer from which on its memory is used again
KEPT = 8  # pieces of such memory

_best, _memory = {}, []


class Field(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_int64) for name in ("offset", "items", "size")),
        ("to", ctypes.c_void_p),
        *((name, ctypes.c_double) for name in ("times", "plus")),
    ]


@functools.cache
def _library():
    version = hashlib.sha256(SOURCE.read_bytes() + repr(FLAGS).encode()).hexdigest()[:12]
    built = data.folder() / f"least-{version}.so"
    if not built.exists():
        built.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=built.parent) as folder:
            part = Path(folder) / "least.so"
            subprocess.run([os.environ.get("CC", "cc"), *FLAGS, "-o", part, SOURCE], check=True)
            part.replace(built)
    library = ctypes.CDLL(str(built))
    text, long, number, address = ctypes.c_char_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p
    for name, takes, gives in (
        ("least_open", [text, long, number, number], address),
        ("least_warm", [address], None),
        ("least_close", [address], None),
        ("least_rows", [address, long, long, long, address, number, number, number], number),
        ("least_where", [address, long, long, long, long, ctypes.c_double, address, number], long),
        ("least_boxes", [address, long, long, number, address, long, long, long, number, address], number),
        ("least_pieces", [address, address, long, number, address], number),
        ("least_files", [address, long, long, long, number, address], number),
        ("least_write", [text, text, long, address, long, number, long], number),
        ("least_put", [text, long, long, long, address, number], number),
        ("least_shift", [text, long, long, long], number),
        ("least_sum", [address, long, long, address], number),
    ):
        function = getattr(library, name)
        function.argtypes, function.restype = takes, gives
    return library


def _checked(failed, path):
    if failed:
        raise OSError(f"cannot read or write {path}")


def _new(shape, dtype):
    """An array with arbitrary values."""
    dtype = np.dtype(dtype)
    size = int(np.prod(shape, dtype=int)) * dtype.itemsize
    if size < KEEP:
        return np.empty(shape, dtype)
    for memory in _memory:
        if memory.nbytes == size and sys.getrefcount(memory) == 3:  # the list, the loop and the question itself
            return memory.view(dtype).reshape(shape)
    memory = np.empty(size, "u1")
    _memory[:] = [memory, *_memory[: KEPT - 1]]
    return memory.view(dtype).reshape(shape)


class Source:
    """An open file. It stays open and mapped between requests, as in the best library."""

    def __init__(self, path):
        self.path, self.cold, self.ways = path, (cached(path) or 0) < 0.5, {}
        self.size = os.stat(path).st_size

    def way(self, way):
        way &= MAP
        if way not in self.ways:
            self.ways[way] = _library().least_open(os.fsencode(self.path), self.size, way, self.cold)
            _checked(self.ways[way] is None, self.path)
        return self.ways[way]

    def warm(self):
        """The disk need not be asked any more."""
        self.cold = False
        for one in self.ways.values():
            _library().least_warm(one)

    def close(self):
        for one in self.ways.values():
            _library().least_close(one)
        self.ways = {}

    __del__ = close


def state(path):
    """What is different after another program has written a file."""
    now = os.stat(path)
    return now.st_ino, now.st_size, now.st_mtime_ns


class Sources:
    """The files that were asked for last, open for as long as no other program puts something else in their place."""

    def __init__(self, most=8):
        self._most, self._found = most, {}

    def __getitem__(self, path):
        now = state(path)
        was, source = self._found.pop(path, (None, None))
        self._found[path] = now, source if was == now else Source(path)
        if len(self._found) > self._most:
            del self._found[next(iter(self._found))]
        return self._found[path][1]

    def clear(self):
        self._found.clear()


def _quickest(source, kind, ways, work):
    """The answer of `work(way)` in the way that is the best for requests of this kind."""
    kind = (*kind, source.size, source.cold)
    if (*kind, True) not in _best:
        _try(source, kind, ways, work)
    try:
        return work(_best[*kind, MAP in source.ways])
    finally:
        source.warm()


def _try(source, kind, ways, work):
    """Find the best way for a file that is not mapped yet, and for one that is: to map it can take longer than to read
    it. A cold file is never mapped.
    """
    cold, mapped = source.cold, MAP in source.ways
    states = (False,) if cold else (False, True)
    took = {state: dict.fromkeys(ways, float("inf")) for state in states}
    begin = time.perf_counter()
    for number, way in enumerate(ways * TRIES if len(ways) > 1 else ()):
        if number >= len(ways) and time.perf_counter() - begin > ENOUGH:
            break
        if cold:
            _drop(source)
        source.close()
        for state in states:
            start = time.perf_counter()
            work(way)
            took[state][way] = min(took[state][way], time.perf_counter() - start)
    for state in (False, True):
        found = took[state and not cold]
        best = min(found, key=found.get)
        if cold:  # the disk is never the same twice, and a mapping helps whoever reads the file again
            best = min(
                (way for way in ways if way & MAP and found[way] < 1.1 * found[best]), key=found.get, default=best
            )
        _best[*kind, state] = best
    if cold:
        _drop(source)
    elif not mapped:
        source.close()


def _drop(source):
    source.close()
    drop([source.path])
    source.cold = True


def _described(fields, arrays, sign=1, scale=(0, 0)):
    """`fields`, (offset in the row, dtype, shape in a row), with the arrays that they go to, for C."""
    described = []
    for (offset, dtype, shape), array in zip(fields, arrays, strict=True):
        dtype, items = np.dtype(dtype), int(np.prod(shape, dtype=int))
        items, size = (items * dtype.itemsize, 1) if dtype.kind == "S" else (items, sign * dtype.itemsize)
        described.append(Field(offset, items, size, array.ctypes.data, *scale))
    return (Field * len(described))(*described)


def rows(source, start, stride, n, fields, threads=1, big_endian=True, scale=None):
    """[array of n rows, ...] of fields (offset in the row, dtype, shape of a row) in `n` rows of `stride` bytes. With
    `scale` (times, plus) the only field are integers of 16 bits, and they become floats.
    """
    sign = 1 if big_endian else -1

    def work(way):
        answer = [_new((n, *shape), "f4" if scale else dtype) for _, dtype, shape in fields]
        described = _described(fields, answer, sign, scale or (0, 0))
        failed = _library().least_rows(source.way(way), start, stride, n, described, len(fields), way, threads)
        _checked(failed, source.path)
        return answer

    stores, waits = (0, STREAM, BLOCKS), (0,)
    if source.cold:  # the disk takes so long that it does not matter how the last numbers get to memory
        stores, waits = (0, STREAM), (0, HELP)
    ways = [a | b | c for a in WAYS for b in stores for c in waits]
    if source.cold:
        ways += [LARGE | b for b in stores]
    return _quickest(source, ("rows", stride, n, threads, bool(scale), *map(str, fields)), ways, work)


def where(source, start, stride, n, fields, offset, least):
    """The same for those rows whose big-endian double at `offset` is greater than `least`."""

    def work(way):
        answer = [_new((n, *shape), dtype) for _, dtype, shape in fields]
        place = start, stride, n, offset, least, _described(fields, answer), len(fields)
        found = _library().least_where(source.way(way), *place)
        _checked(found < 0, source.path)
        return [one[:found] for one in answer]

    return _quickest(source, ("where", stride, n, *map(str, fields)), WAYS, work)


def numbers(source, start, shape, dtype, threads=1, big_endian=True, scale=None):
    """One array of neighbouring numbers. With `scale` see `rows`."""
    dtype = np.dtype(dtype)
    n = int(np.prod(shape, dtype=int))
    (answer,) = rows(source, start, dtype.itemsize, n, [(0, dtype, ())], threads, big_endian, scale)
    return answer.reshape(shape)


def boxes(source, start, shape, dtype, corners, size, big_endian=True):
    """Boxes [n, *size] at `corners` (y, x) from an image of numbers with `shape`."""
    sign = 1 if big_endian else -1
    corners = np.asarray(corners, "i8")

    def work(way):
        answer = _new((len(corners), *size), dtype)
        place = corners.ctypes.data, len(corners), *size, way, answer.ctypes.data
        _checked(_library().least_boxes(source.way(way), start, shape[1], sign * answer.itemsize, *place), source.path)
        return answer

    ways = [a | b for a in WAYS for b in ((0, WHOLE) if source.cold else (0,))]
    return _quickest(source, ("boxes", len(corners), size), ways, work)


def pieces(source, start, ranges, dtype, big_endian=True):
    """The numbers from `first` to before `stop` for all (first, stop) in `ranges`, one array for each."""
    ranges = np.asarray(ranges, "i8").reshape(-1, 2)
    ends = np.cumsum(ranges[:, 1] - ranges[:, 0]).tolist()
    answer = together(source, start, ranges, dtype, big_endian)
    return [answer[first:end] for first, end in zip([0, *ends], ends, strict=False)]


def together(source, start, ranges, dtype, big_endian=True):
    """The same in one array."""
    dtype = np.dtype(dtype)
    ranges = np.asarray(ranges, "i8").reshape(-1, 2)
    lengths = ranges[:, 1] - ranges[:, 0]
    places = np.stack([start + ranges[:, 0] * dtype.itemsize, lengths], axis=1)
    size = -dtype.itemsize if not big_endian else dtype.itemsize

    def work(way):
        answer = np.empty(lengths.sum(), dtype)
        failed = _library().least_pieces(source.way(way), places.ctypes.data, len(places), size, answer.ctypes.data)
        _checked(failed, source.path)
        return answer

    return _quickest(source, ("pieces", len(ranges)), WAYS, work)


def files(paths, start, shape, dtype):
    """The numbers [n, *shape] at one place in each of `n` small files, which are opened for it and closed again."""
    answer = _new((len(paths), *shape), dtype)
    names, items = (ctypes.c_char_p * len(paths))(*map(os.fsencode, paths)), int(np.prod(shape, dtype=int))
    failed = _library().least_files(names, len(paths), start, items, answer.itemsize, answer.ctypes.data)
    _checked(failed, f"one of {paths[0]}, ...")
    return answer


def write(path, header, array, padding):
    """A new file with a header, big-endian numbers, and some zeros."""
    place = array.ctypes.data, array.size, array.itemsize, padding
    _checked(_library().least_write(os.fsencode(path), header, len(header), *place), path)


def put(path, start, stride, columns, fields):
    """Write `columns` as big-endian rows of `stride` bytes into a file. Each has a field, as for `rows`."""
    place = start, stride, len(columns[0]), _described(fields, columns), len(fields)
    _checked(_library().least_put(os.fsencode(path), *place), path)


def shift(path, start, end, by):
    """Move the bytes from `start` to `end` in a file by so many towards its end."""
    _checked(_library().least_shift(os.fsencode(path), start, end, by), path)


def total(source, start, size):
    """The sum of the big-endian words of 32 bits in `size` bytes."""

    def work(way):
        answer = ctypes.c_uint64()
        _checked(_library().least_sum(source.way(way), start, size, ctypes.byref(answer)), source.path)
        return answer.value

    return _quickest(source, ("total",), WAYS, work)
