"""One library for each format: casacore, Astropy, pyuvdata, and zarr-python for Measurement Sets of version 4."""

import re

import numpy as np
import zarr

from io_harness import server
from io_harness.visibilities import contract
from io_harness.visibilities.readers import casacore, pyuvdata, uvfits

ALL = ("vis", "flags", "weights", "uvw")
UNIX = 40_587 * 86_400  # seconds from the Modified Julian Day 0 to 1970


class Reader(contract.Reader):
    libraries = ("python-casacore", "pyuvdata", "astropy", "zarr", "numpy")

    def __init__(self):
        self._readers = {".ms": casacore.Reader(), ".uvh5": pyuvdata.Reader(), ".uvfits": uvfits.Reader()}

    def _reader(self, path):
        return self._readers[path[path.rindex(".") :]]

    def about(self, path):
        if path.endswith(".zarr"):
            parts = [
                {
                    "rows": int(np.prod(member[member.attrs["data_groups"]["base"]["correlated_data"]].shape[:2])),
                    "frequencies": member["frequency"][...],
                    "polarizations": member["polarization"][...].tolist(),
                }
                for member in _members(path)
            ]
            names = {name for member in _members(path) for name in _antennas(member)}
            return {"antennas": sorted(names), "parts": parts}
        return self._reader(path).about(path)

    def read(self, path, part, quantities):
        if path.endswith(".zarr"):
            whole = _whole(_members(path)[part])
            return {quantity: whole[quantity] for quantity in quantities}
        reader = self._reader(path)
        return reader.finish("read", reader.read(path, part, quantities))

    def pairs(self, path, part):
        if not path.endswith(".zarr"):
            return self._reader(path).pairs(path, part)
        member = _members(path)[part]
        times, about = member["time"][...], member["time"].attrs
        if about["format"].lower() != "unix" or np.atleast_1d(about["units"]).tolist() != ["s"]:
            raise ValueError("this reader only knows seconds since 1970")
        if "antenna_name" in member:  # single dishes
            first = second = member["antenna_name"][...].tolist()
        else:
            first, second = (member[f"baseline_antenna{i}_name"][...].tolist() for i in (1, 2))
        return {
            "time": np.repeat(times + UNIX, len(first)),
            "antenna1": first * len(times),
            "antenna2": second * len(times),
        }

    def kinds(self, path, part):
        if path.endswith(".zarr"):
            return sorted(_members(path)[part].attrs["data_groups"])
        return sorted(self._reader(path).kinds(path, part))

    def kind(self, path, part, name, quantities):
        if not path.endswith(".zarr"):
            return self._reader(path).kind(path, part, name, quantities)
        whole = _whole(_members(path)[part], name)
        return {quantity: whole[quantity] for quantity in quantities}

    def beside(self, path, part, name):
        found = {key: array[...] for key, array in sorted(_members(path)[part][name].arrays())}
        return {key: array.tolist() if array.dtype.kind in "TUO" else array for key, array in found.items()}

    def directions(self, path, part):
        if not path.endswith(".zarr"):
            return self._reader(path).directions(path, part)
        member = _members(path)[part]
        source = member[member.attrs["data_groups"]["base"]["field_and_source"]]
        names = "FIELD_PHASE_CENTER_DIRECTION", "FIELD_REFERENCE_CENTER_DIRECTION"
        centre = next(source[name] for name in names if name in source)
        times, rows = member["time"].shape[0], self.about(path)["parts"][part]["rows"]
        found = centre[...]
        axes = centre.attrs.get("_ARRAY_DIMENSIONS") or centre.metadata.dimension_names  # of versions 2 and 3 of Zarr
        if "time" not in axes:
            places = source["field_name"][...].tolist()
            found = found[[places.index(name) for name in member["field_name"][...].tolist()]]
        return np.repeat(found, rows // times, axis=0)

    def distant(self, url, ask, given):
        return ask, getattr(self, ask)(server.local(url), **given)

    def channels(self, path, part, start, stop):
        return self.read(path, part, ["vis"])["vis"][:, start:stop]

    def open(self, path, part):
        return self.read(path, part, ALL)

    def block(self, part, start, stop):
        return {quantity: array[start:stop] for quantity, array in part.items()}

    def rows(self, part, rows):
        return {quantity: array[rows] for quantity, array in part.items()}

    def rewrite(self, path, new, ending, part):
        return path

    def look(self, path, part, what):
        """The numbers of a part, or of what somebody has made of it, without the rows and numbers that are flagged. The
        rows are in the order of their times and antennas, as formats have orders of their own.
        """
        part = 0 if "/copy." in path else part
        about, pairs = self.about(path)["parts"][part], self.pairs(path, part)
        found = {name: np.asarray(one) for name, one in self.read(path, part, ["vis", "flags", "weights"]).items()}
        names = [np.asarray(pairs[f"antenna{i}"]) for i in (1, 2)]
        time = np.asarray(pairs["time"])
        order = np.lexsort([names[1], names[0], np.round(time, 3)])
        order = order[~found["flags"][order].all(axis=(1, 2))]
        if what == "numbers":
            across = np.argsort(about["polarizations"])
            found = {name: one[order][:, :, across] for name, one in found.items()}
            blank = {name: np.where(found["flags"], 0, found[name]) for name in ("vis", "weights")}
            return found | blank | {"polarizations": sorted(about["polarizations"])}
        if what == "places":
            return {"uvw": np.asarray(self.read(path, part, ["uvw"])["uvw"])[order].astype("f8")}
        rows = {"antenna1": names[0][order].tolist(), "antenna2": names[1][order].tolist(), "time": time[order]}
        return rows | {"frequencies": np.asarray(about["frequencies"], "f8")}


def _members(path):
    store = zarr.open_group(path, mode="r")
    names = sorted(
        store.group_keys(), key=lambda name: [int(w) if w.isdigit() else w for w in re.split(r"(\d+)", name)]
    )
    return [store[name] for name in names]


def _antennas(member):
    """Single dishes have their names on an axis of the spectra, and not beside them."""
    return member["antenna_name" if "antenna_name" in member else "antenna_xds/antenna_name"][...].tolist()


def _whole(member, kind="base"):
    group = member.attrs["data_groups"][kind]
    flags = member[group["flag"]][...] != 0
    flags |= np.isnan(member["EFFECTIVE_INTEGRATION_TIME"][...])[..., None, None]  # nothing was recorded there
    found = {
        "vis": member[group["correlated_data"]][...],
        "flags": flags,
        "weights": member[group["weight"]][...],
    }
    if found["weights"].ndim < found["vis"].ndim:
        found["weights"] = np.repeat(found["weights"][..., None], found["vis"].shape[-1], axis=-1)
    if "uvw" in group:
        found["uvw"] = member[group["uvw"]][...]
    return {quantity: array.reshape(-1, *array.shape[2:]) for quantity, array in found.items()}
