"""xradio, for Measurement Sets of version 4, over xarray, Dask and Zarr."""

import re

import dask
import dask.array as da
import numpy as np
import xarray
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
        if "://" in path:  # xradio itself takes no http, and wants to list what is on S3
            how = {"storage_options": {"anon": True}} if path.startswith("s3") else {}
            members = xarray.open_datatree(path, engine="zarr", chunks={}, **how)
        else:
            members = open_processing_set(path)
        names = sorted(members, key=lambda name: [int(w) if w.isdigit() else w for w in re.split(r"(\d+)", name)])
        return members[names[part]].dataset

    def _load(self, part, quantities, kind="base"):
        group = part.attrs["data_groups"][kind]
        lazy = {quantity: part[group[NAMES[quantity]]].data for quantity in quantities}
        if "weights" in lazy and lazy["weights"].ndim < len(part[group["flag"]].dims):
            lazy["weights"] = da.repeat(lazy["weights"][..., None], part.sizes["polarization"], axis=-1)
        if "flags" in lazy:
            lazy["flags"] = lazy["flags"] | np.isnan(part.EFFECTIVE_INTEGRATION_TIME.data)[..., None, None]
        return dask.compute(lazy, scheduler="threads", num_workers=self._threads)[0]

    def read(self, path, part, quantities):
        return self._load(self.open(path, part), quantities)

    def kinds(self, path, part):
        return sorted(self.open(path, part).attrs["data_groups"])

    def kind(self, path, part, name, quantities):
        return self._load(self.open(path, part), quantities, name)

    def block(self, part, start, stop):
        """The times that have these rows, and then the rows."""
        across = part.sizes[_second(part)]
        first = start // across
        found = self._load(part.isel(time=slice(first, -(-stop // across))), ALL)
        rows = slice(start - first * across, stop - first * across)
        return {quantity: array[rows] for quantity, array in _flat(found).items()}

    def rows(self, part, rows):
        time, other = np.divmod(np.asarray(rows), part.sizes[_second(part)])
        return self._load(part.isel({"time": ("row", time), _second(part): ("row", other)}), ALL)

    def channels(self, path, part, start, stop):
        return self._load(self.open(path, part).isel(frequency=slice(start, stop)), ["vis"])["vis"]

    def distant(self, url, ask, given):
        return ask, getattr(self, ask)(url, **given)

    def finish(self, ask, answer):
        """Times and baselines are two axes here."""
        if ask == "distant":
            return self.finish(*answer)
        if ask == "channels":
            return answer.reshape(-1, *answer.shape[2:])
        return _flat(answer) if ask in ("read", "kind") else answer


def _second(part):
    """The other axis of the rows."""
    return "baseline_id" if "baseline_id" in part.sizes else "antenna_name"


def _flat(found):
    return {quantity: array.reshape(-1, *array.shape[2:]) for quantity, array in found.items()}
