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

    def _variable(self, path, name, mode="r", decoded=False):
        file = netCDF4.Dataset(path, mode, auto_complex=True)
        file.set_auto_maskandscale(decoded)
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

    def decoded(self, path, name):
        return np.ma.filled(self._variable(path, name, decoded=True)[...], np.nan)

    def open_decoded(self, path, name):
        variable = self._variable(path, name, decoded=True)
        variable.set_var_chunk_cache(size=CACHE, nelems=100_003)
        return variable

    def decoded_boxes(self, dataset, starts, size):
        places = [tuple(map(slice, start, np.add(start, size))) for start in starts]
        return np.stack([np.ma.filled(dataset[place], np.nan) for place in places])

    # A variable can have the attribute least_significant_digit. Then netCDF4 rounds what it writes, and h5py does not.

    def append(self, path, name, piece):
        variable = self._variable(path, name, "a")
        n = len(variable)
        variable[n : n + len(piece)] = piece
        variable.group().close()
        return path

    def replace(self, path, name, rows, piece):
        variable = self._variable(path, name, "a")
        variable[rows] = piece
        variable.group().close()
        return path
