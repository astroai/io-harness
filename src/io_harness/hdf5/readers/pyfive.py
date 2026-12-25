"""pyfive, a reader in Python alone."""

import numpy as np
import pyfive

from io_harness.arrays import native
from io_harness.hdf5 import contract


class Reader(contract.Reader):
    libraries = ("pyfive", "numpy")

    def array(self, path, name):
        with pyfive.File(path) as file:
            return native(file[name][()])

    def fields(self, path, name, names):
        with pyfive.File(path) as file:
            table = file[name][()]
        return {name: native(table[name]) for name in names}

    def open(self, path, name):
        return pyfive.File(path)[name]

    def box(self, dataset, start, stop, step=None):
        return native(dataset[tuple(map(slice, start, stop, step or [None] * len(start)))])

    def boxes(self, dataset, starts, size):
        return np.stack([self.box(dataset, start, np.add(start, size)) for start in starts])

    def rows(self, dataset, rows):
        return np.stack([native(dataset[row]) for row in rows])

    def pieces(self, dataset, ranges):
        return [native(dataset[start:stop]) for start, stop in ranges]
