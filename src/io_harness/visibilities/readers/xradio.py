"""xradio, for Measurement Sets of version 4, over xarray, Dask and Zarr."""

import re

import dask
import numpy as np
from xradio.measurement_set import open_processing_set

from io_harness.visibilities import contract

NAMES = {"vis": "correlated_data", "flags": "flag", "weights": "weight", "uvw": "uvw"}
ALL = tuple(NAMES)


class Reader(contract.Reader):
    libraries = ("xradio", "xarray", "zarr", "dask", "numpy")

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def open(self, path, part):
        if not path.endswith(".zarr"):
            raise NotImplementedError("only Measurement Sets of version 4")
        members = open_processing_set(path)
        names = sorted(members, key=lambda name: [int(w) if w.isdigit() else w for w in re.split(r"(\d+)", name)])
        return members[names[part]].ds

    def _load(self, part, quantities):
        group = part.attrs["data_groups"]["base"]
        lazy = {quantity: part[group[NAMES[quantity]]].data for quantity in quantities}
        if "flags" in lazy:
            lazy["flags"] = lazy["flags"] | np.isnan(part.EFFECTIVE_INTEGRATION_TIME.data)[..., None, None]
        return dask.compute(lazy, scheduler="threads", num_workers=self._threads)[0]

    def read(self, path, part, quantities):
        return self._load(self.open(path, part), quantities)

    def channels(self, path, part, start, stop):
        return self._load(self.open(path, part).isel(frequency=slice(start, stop)), ["vis"])["vis"]

    def finish(self, ask, answer):
        """Times and baselines are two axes here."""
        if ask == "channels":
            return answer.reshape(-1, *answer.shape[2:])
        return {quantity: array.reshape(-1, *array.shape[2:]) for quantity, array in answer.items()}
