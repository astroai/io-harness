"""The HDF5 library through h5py, read in the plainest way, so that nothing clever can go wrong."""

import h5py
import numpy as np

from io_harness.arrays import native
from io_harness.hdf5.readers.h5py import Reader as H5py


class Reader(H5py):
    def open(self, path, name):
        with h5py.File(path) as file:
            return native(file[name][()])

    def box(self, dataset, start, stop, step=None):
        return dataset[tuple(map(slice, start, stop, step or [None] * len(start)))]

    def boxes(self, dataset, starts, size):
        return np.stack([self.box(dataset, start, np.add(start, size)) for start in starts])

    def rows(self, dataset, rows):
        return dataset[rows]

    def pieces(self, dataset, ranges):
        return [dataset[start:stop] for start, stop in ranges]
