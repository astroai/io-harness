"""One library for each format: casacore, pyuvdata, and zarr-python for Measurement Sets of version 4."""

import re

import numpy as np
import zarr

from io_harness.visibilities import contract
from io_harness.visibilities.readers import casacore, pyuvdata

ALL = ("vis", "flags", "weights", "uvw")


class Reader(contract.Reader):
    libraries = ("python-casacore", "pyuvdata", "zarr", "numpy")

    def __init__(self):
        self._readers = {".ms": casacore.Reader(), ".uvh5": pyuvdata.Reader(), ".uvfits": pyuvdata.Reader()}

    def _reader(self, path):
        return self._readers[path[path.rindex(".") :]]

    def about(self, path):
        if path.endswith(".zarr"):
            parts = [
                {
                    "rows": int(np.prod(member["VISIBILITY"].shape[:2])),
                    "frequencies": member["frequency"][...],
                    "polarizations": member["polarization"][...].tolist(),
                }
                for member in _members(path)
            ]
            names = {name for member in _members(path) for name in member["antenna_xds/antenna_name"][...].tolist()}
            return {"antennas": sorted(names), "parts": parts}
        return self._reader(path).about(path)

    def read(self, path, part, quantities):
        if path.endswith(".zarr"):
            whole = _whole(_members(path)[part])
            return {quantity: whole[quantity] for quantity in quantities}
        reader = self._reader(path)
        return reader.finish("read", reader.read(path, part, quantities))

    def channels(self, path, part, start, stop):
        return self.read(path, part, ["vis"])["vis"][:, start:stop]

    def open(self, path, part):
        return self.read(path, part, ALL)

    def block(self, part, start, stop):
        return {quantity: array[start:stop] for quantity, array in part.items()}

    def rows(self, part, rows):
        return {quantity: array[rows] for quantity, array in part.items()}


def _members(path):
    store = zarr.open_group(path, mode="r")
    names = sorted(
        store.group_keys(), key=lambda name: [int(w) if w.isdigit() else w for w in re.split(r"(\d+)", name)]
    )
    return [store[name] for name in names]


def _whole(member):
    group = member.attrs["data_groups"]["base"]
    flags = member[group["flag"]][...] != 0
    flags |= np.isnan(member["EFFECTIVE_INTEGRATION_TIME"][...])[..., None, None]  # nothing was recorded there
    found = {
        "vis": member[group["correlated_data"]][...],
        "flags": flags,
        "weights": member[group["weight"]][...],
        "uvw": member[group["uvw"]][...],
    }
    return {quantity: array.reshape(-1, *array.shape[2:]) for quantity, array in found.items()}
