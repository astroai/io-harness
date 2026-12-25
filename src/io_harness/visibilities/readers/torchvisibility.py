"""torchvisibility, which reads visibilities in Rust, straight into tensors of PyTorch."""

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
        return {"antennas": observation.antenna_names, "parts": parts}

    def open(self, path, part):
        return tv.open(path).parts[part]

    def read(self, path, part, quantities):
        return self.open(path, part).read(quantities=quantities, threads=self._threads)

    def channels(self, path, part, start, stop):
        found = self.open(path, part).read(channels=slice(start, stop), quantities=["vis"], threads=self._threads)
        return found["vis"]

    def block(self, part, start, stop):
        return part.read(slice(start, stop), quantities=ALL, threads=self._threads)

    def rows(self, part, rows):
        return part.read(rows, quantities=ALL, threads=self._threads)
