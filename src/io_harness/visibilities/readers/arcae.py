"""arcae, which reads the tables of casacore into arrays with several threads."""

import contextlib

import arcae
import numpy as np
import pyarrow as pa

from io_harness.visibilities import contract

ALL = ("vis", "flags", "weights", "uvw")


class Reader(contract.Reader):
    libraries = ("arcae", "numpy", "pyarrow")

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def _open(self, path, part):
        if not path.endswith(".ms"):
            raise NotImplementedError("only Measurement Sets of version 2")
        table = arcae.table(str(path), ninstances=self._threads, readonly=True)
        kinds = table.getcol("DATA_DESC_ID")
        one = np.unique(kinds)[part]
        if (kinds == one).all():
            return table, slice(None)
        rows = np.flatnonzero(kinds == one)
        first, last = int(rows[0]), int(rows[-1]) + 1
        return table, slice(first, last) if last - first == len(rows) else rows

    def open(self, path, part):
        return self._open(path, part)

    def read(self, path, part, quantities):
        return _read(*self._open(path, part), quantities)

    def channels(self, path, part, start, stop):
        table, rows = self._open(path, part)
        return table.getcol("DATA", (rows, slice(start, stop)))

    def block(self, part, start, stop):
        table, rows = part
        if isinstance(rows, slice):
            first = rows.start or 0
            return _read(table, slice(first + start, first + stop), ALL)
        return _read(table, rows[start:stop], ALL)

    def rows(self, part, rows):
        table, known = part
        rows, back = np.unique(rows, return_inverse=True)  # it refuses rows that are asked for twice
        found = _read(table, rows + (known.start or 0) if isinstance(known, slice) else known[rows], ALL)
        return {quantity: array[back] for quantity, array in found.items()}


def _read(table, rows, quantities):
    found, index = {}, (rows,)
    for quantity in quantities:
        if quantity == "vis":
            found[quantity] = table.getcol("DATA", index)
        elif quantity == "flags":
            found[quantity] = (table.getcol("FLAG", index) | table.getcol("FLAG_ROW", index)[:, None, None]) != 0
        elif quantity == "weights":
            if "WEIGHT_SPECTRUM" in table.columns():
                with contextlib.suppress(pa.ArrowInvalid):  # its cells may be empty
                    found[quantity] = table.getcol("WEIGHT_SPECTRUM", index)
            if quantity not in found:
                first = (rows.start or 0) if isinstance(rows, slice) else int(rows[0])
                channels = table.getcol("FLAG", (slice(first, first + 1),)).shape[1]
                found[quantity] = np.repeat(table.getcol("WEIGHT", index)[:, None], channels, axis=1)
        else:
            found[quantity] = table.getcol(quantity.upper(), index)
    return found
