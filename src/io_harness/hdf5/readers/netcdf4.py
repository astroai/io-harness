"""netCDF4, the usual library for HDF5 files of weather and climate, over the HDF5 library."""

import netCDF4
import numpy as np

from io_harness.arrays import native
from io_harness.hdf5 import contract

CACHE = 1 << 28  # bytes of chunks that stay decoded while a dataset is open


class Reader(contract.Reader):
    libraries = ("netCDF4", "numpy")

    def versions(self):
        return super().versions() | {"hdf5": netCDF4.__hdf5libversion__}

    def _variable(self, path, name):
        file = netCDF4.Dataset(path, auto_complex=True)
        file.set_auto_maskandscale(False)
        *groups, name = name.split("/")
        for group in groups:
            file = file[group]
        return file[name]

    def array(self, path, name):
        return native(self._variable(path, name)[...])

    def open(self, path, name):
        variable = self._variable(path, name)
        if variable.chunking() != "contiguous":
            variable.set_var_chunk_cache(size=CACHE, nelems=100_003)
        return variable

    def box(self, dataset, start, stop, step=None):
        return native(dataset[tuple(map(slice, start, stop, step or [None] * len(start)))])

    def boxes(self, dataset, starts, size):
        return np.stack([self.box(dataset, start, np.add(start, size)) for start in starts])

    def rows(self, dataset, rows):
        return np.stack([native(dataset[row]) for row in rows])

    def pieces(self, dataset, ranges):
        return [native(dataset[start:stop]) for start, stop in ranges]
