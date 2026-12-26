"""No library, but the least that the machine has to do for a Measurement Set of version 2: read the bytes that hold the
numbers, one after the other. It does not put the numbers into the order of the rows, so it has no answer that could be
compared, but nobody can be quicker than that.

It learns in the first call for a part where they lie, which is not timed. python-casacore tells it.
"""

import functools
from pathlib import Path

import casacore.tables
import numpy as np

from io_harness import least
from io_harness.question import Silent
from io_harness.visibilities import contract

COLUMNS = {"vis": ("DATA",), "flags": ("FLAG",), "weights": ("WEIGHT_SPECTRUM", "WEIGHT"), "uvw": ("UVW",)}
HOLE = 1 << 18  # bytes that a disk reads in less time than it needs for another request


class Reader(contract.Reader):
    libraries = ("python-casacore", "numpy")

    def __init__(self):
        self._sources, self._threads = {}, 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear()

    def read(self, path, part, quantities):
        self._bytes(path, part, tuple(quantities))
        return Silent()

    def channels(self, path, part, start, stop):
        # From a cold disk come whole pages. Otherwise one can copy less than that, and this would not be the least.
        if not self._source(next(iter(_places(path, part, ("vis",), None)))).cold:
            raise NotImplementedError("only for a cold disk")
        self._bytes(path, part, ("vis",), (start, stop))
        return Silent()

    def _bytes(self, path, part, quantities, channels=None):
        for file, (exact, near) in _places(path, part, quantities, channels).items():
            source = self._source(file)
            ranges = near if source.cold else exact
            if len(ranges) == 1:
                first, end = ranges[0]
                least.numbers(source, int(first), (int(end - first),), "u1", self._threads)
            else:
                least.together(source, 0, ranges, "u1")

    def _source(self, file):
        if file not in self._sources:
            self._sources[file] = least.Source(file)
        return self._sources[file]


@functools.lru_cache
def _places(path, part, quantities, channels):
    """{file: (ranges, ranges for a cold disk)} of the bytes with something of a part, except for the few numbers that
    are not in tiles, as the flags of whole rows.
    """
    if not Path(path, "table.dat").exists():
        raise NotImplementedError("only Measurement Sets of version 2")
    main = casacore.tables.table(str(path), ack=False)
    kind_of = main.getcol("DATA_DESC_ID")
    kinds, firsts = np.unique(kind_of, return_index=True)
    found = {}
    for quantity in quantities:
        column = next(name for name in COLUMNS[quantity] if name in main.colnames() and main.iscelldefined(name, 0))
        manager = next(one for one in main.getdminfo().values() if column in one["COLUMNS"])
        if "HYPERCUBES" not in manager["SPEC"]:
            continue
        # The rows whose cells have the same shape lie in one cube, in their order.
        shapes = {kind: main.getcell(column, first).shape[::-1] for kind, first in zip(kinds, firsts, strict=True)}
        together = np.isin(kind_of, [kind for kind, shape in shapes.items() if shape == shapes[kinds[part]]])
        rows = (np.cumsum(together) - 1)[kind_of == kinds[part]]
        cubes = manager["SPEC"]["HYPERCUBES"].values()
        cube = next(one for one in cubes if tuple(one["CellShape"]) == shapes[kinds[part]])
        tile, size = cube["TileShape"], int(cube["BucketSize"])
        *across, along = (-(-cube["CubeShape"] // tile)).tolist()
        tiles = int(np.prod(across))  # for the same rows
        whole = along * tiles * size
        files = Path(path).glob(f"table.f{manager['SEQNR']}_TSM*")
        file = next((file for file in files if file.stat().st_size == whole), None)
        if file is None:
            raise NotImplementedError(f"the tiles of {column} are not in one file")
        if tiles == 1:  # and the cells of a tile lie one after the other
            bits = size * 8 // int(np.prod(tile)) * int(np.prod(tile[:-1]))
            starts, inside = rows // tile[-1] * size, rows % tile[-1]
            ends = starts + -(-(inside + 1) * bits // 8)
            starts += inside * bits // 8
        else:
            first, end = 0, tiles
            if channels:
                first, end = (across[0] * n for n in (channels[0] // tile[1], (channels[1] - 1) // tile[1] + 1))
            bands = np.unique(rows // tile[-1]) * tiles
            starts, ends = (bands + first) * size, (bands + end) * size
        found[str(file)] = _joined(starts, ends), _joined(starts, ends, HOLE)
    return found


def _joined(starts, ends, hole=0):
    """The ranges of bytes, (first, end) in each row, with those in one that have no more than a hole between them."""
    new = np.flatnonzero(starts[1:] > ends[:-1] + hole)
    return np.stack([starts[np.r_[0, new + 1]], ends[np.r_[new, len(ends) - 1]]], axis=1)
