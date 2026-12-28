"""xarray, which most people use for weather and climate. It reads through netCDF4."""

import numpy as np
import xarray

from io_harness.hdf5 import contract


class Reader(contract.Reader):
    libraries = ("xarray", "netCDF4", "numpy")

    def decoded(self, path, name):
        with xarray.open_dataset(path) as file:
            return file[name].values

    def open_decoded(self, path, name):
        return xarray.open_dataset(path)[name].variable

    def decoded_boxes(self, dataset, starts, size):
        return np.stack([dataset[tuple(map(slice, start, np.add(start, size)))].values for start in starts])
