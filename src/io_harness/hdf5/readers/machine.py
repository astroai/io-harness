"""No library, but the least that the machine has to do, for datasets that lie in the file in one piece.

It learns with h5py where the numbers are, in the first call for a file, which is not timed. Where chunks have to be
decoded, it has no answer.
"""

import functools
import shutil
from pathlib import Path

import h5py
import numpy as np

from io_harness import least
from io_harness.hdf5 import contract
from io_harness.question import Silent


class Reader(contract.Reader):
    def __init__(self):
        self._sources, self._threads = least.Sources(), 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear()

    def array(self, path, name):
        start, shape, dtype = _place(path, name)
        return least.numbers(self._sources[path], start, shape, dtype, self._threads, big_endian=False)

    def fields(self, path, name, names):
        start, (n,), dtype = _place(path, name)
        some = [(dtype.fields[name][1], dtype[name].base, dtype[name].shape) for name in names]
        found = least.rows(self._sources[path], start, dtype.itemsize, n, some, self._threads, big_endian=False)
        return dict(zip(names, found, strict=True))

    def open(self, path, name):
        return path, *_place(path, name)

    def rows(self, dataset, rows):
        path, start, shape, dtype = dataset
        across = int(np.prod(shape[1:], dtype=int))
        corners = [(row, 0) for row in rows]
        found = least.boxes(
            self._sources[path], start, (shape[0], across), dtype, corners, (1, across), big_endian=False
        )
        return found.reshape(len(rows), *shape[1:])

    def pieces(self, dataset, ranges):
        path, start, _, dtype = dataset
        return least.pieces(self._sources[path], start, ranges, dtype, big_endian=False)

    # ---- models: a file of safetensors has all numbers in one piece already, and nobody can do with less ----

    def state(self, path):
        return np.fromfile(path, "u1")

    def save(self, state, path):
        least.write(path, b"", state, 0)
        return path

    def saved(self, source, place):
        return place if Path(place).exists() else shutil.copyfile(source, place)

    empty = saved

    def largest(self, saved):
        source = self._sources[saved]
        least.numbers(source, 0, (source.size,), "u1", self._threads)
        return Silent()

    fill = largest


@functools.cache
def _place(path, name):
    """(where the numbers begin, their shape and dtype)"""
    with h5py.File(path) as file:
        data = file[name]
        start = data.id.get_offset()
        if start is None or data.dtype.byteorder == ">":
            raise NotImplementedError("only numbers in one piece, in the byte order of the machine")
        return start, data.shape, data.dtype
