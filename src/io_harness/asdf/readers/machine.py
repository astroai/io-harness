"""No library, but the least that the machine has to do, for arrays in blocks without compression.

It looks for the array in the text of the tree, in the first call for a file, which is not timed. Where blocks have to
be unpacked, it has no answer.
"""

import functools
import re
import struct

import numpy as np

from io_harness import least
from io_harness.asdf import contract
from io_harness.question import Silent

MAGIC = b"\xd3BLK"
HEADER = struct.Struct(">HI4sQQQ")  # length of what follows, flags, compression, and bytes: allocated, used, unpacked


class Reader(contract.Reader):
    def __init__(self):
        self._sources, self._threads = least.Sources(), 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear()

    def arrays(self, path, names):
        source, state = self._sources[path], least.state(path)
        return {name: least.numbers(source, *_place(path, state, name), self._threads, False) for name in names}

    def open(self, path, names, keep):
        return path, {name: _place(path, least.state(path), name) for name in names}

    def boxes(self, arrays, starts, size):
        path, places = arrays
        source = self._sources[path]
        return {name: least.boxes(source, *place, starts, tuple(size), False) for name, place in places.items()}

    def epoch(self, path, names, batches, size, keep):
        arrays = self.open(path, names, keep)
        return [self.boxes(arrays, starts, size) for starts in batches]

    def write(self, path, tree, codec):
        if codec:
            raise NotImplementedError("only blocks without compression")
        (array,) = (value for value in tree.values() if isinstance(value, np.ndarray))
        least.write(path, b"\0" * 1000, array, 0)
        return Silent()


@functools.cache
def _place(path, state, name):
    """(where the numbers begin, their shape and dtype)"""
    with open(path, "rb") as file:
        content = file.read(1 << 20)
    end = content.find(MAGIC)
    found = re.search(rf"^{name}: !core/ndarray-[\d.]+\n((?:  .*\n)+)", content[: max(end, 0)].decode("latin1"), re.M)
    about = dict(re.findall(r"  (\w+): (.*)\n", found[1])) if found else {}
    if about.keys() != {"source", "datatype", "byteorder", "shape"} or about["byteorder"] != "little":
        raise NotImplementedError("only blocks with numbers of this machine, one after the other")
    with open(path, "rb") as file:
        for _ in range(int(about["source"]) + 1):
            file.seek(end + len(MAGIC))
            length, _, compression, allocated, _, _ = HEADER.unpack(file.read(HEADER.size))
            start = end + len(MAGIC) + 2 + length
            end = start + allocated
    if compression.strip(b"\0"):
        raise NotImplementedError("only blocks without compression")
    return start, tuple(map(int, re.findall(r"\d+", about["shape"]))), np.dtype(about["datatype"])
