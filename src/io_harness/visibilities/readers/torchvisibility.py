"""torchvisibility, which reads visibilities in Rust, straight into tensors of PyTorch."""

import re
from pathlib import Path

import torchvisibility as tv

from io_harness.visibilities import contract

ALL = ("vis", "flags", "weights", "uvw")


class Reader(contract.Reader):
    libraries = ("torchvisibility", "torch")
    builds = ("torchvisibility",)

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def about(self, path):
        observation = tv.open(path)
        parts = [
            {"rows": part.shape[0], "frequencies": part.frequencies, "polarizations": part.polarizations}
            for part in observation.parts
        ]
        names = observation.antenna_names
        return {"antennas": sorted(names) if path.endswith(".zarr") else names, "parts": parts}

    def open(self, path, part):
        return tv.open(path).parts[part]

    def read(self, path, part, quantities):
        return self.open(path, part).read(quantities=quantities, threads=self._threads)

    def pairs(self, path, part):
        observation = tv.open(path)
        found = observation.parts[part].read(quantities=["time", "antenna1", "antenna2"], threads=self._threads)
        names = observation.antenna_names
        return {"time": found["time"], **{key: [names[i] for i in found[key].tolist()] for key in list(found)[1:]}}

    def kinds(self, path, part):
        return sorted(self.open(path, part).data)

    def kind(self, path, part, name, quantities):
        return self.open(path, part).read(quantities=quantities, data=name, threads=self._threads)

    def beside(self, path, part, name):
        whole = tv.Group(path)
        members = sorted(
            whole.groups, key=lambda name: [int(w) if w.isdigit() else w for w in re.split(r"(\d+)", name)]
        )
        folder = f"{members[part]}/{name}"
        return {key: whole[f"{folder}/{key}"][...] for key in sorted(tv.Group(f"{path}/{folder}").variables)}

    def directions(self, path, part):
        return self.open(path, part).read(quantities=["direction"], threads=self._threads)["direction"]

    def rewrite(self, path, new, ending, part):
        observation, place = tv.open(path), f"{new}/copy{ending}"
        Path(new).mkdir()
        one = observation.parts[part]
        if "integration_time" not in one.quantities:  # every new file has one, and GILDAS writes none
            one = one.replace({"integration_time": 1.0})
        observation.with_parts([one]).write(place, data=next(iter(one.data)), threads=self._threads)
        return place

    def distant(self, url, ask, given):
        return ask, getattr(self, ask)(url, **given)

    def channels(self, path, part, start, stop):
        found = self.open(path, part).read(channels=slice(start, stop), quantities=["vis"], threads=self._threads)
        return found["vis"]

    def block(self, part, start, stop):
        return part.read(slice(start, stop), quantities=ALL, threads=self._threads)

    def rows(self, part, rows):
        return part.read(rows, quantities=ALL, threads=self._threads)
