"""No library, but the least that the machine has to do, for arrays of Zarr 3 whose chunks are maps without a codec.

Where chunks have to be unpacked, it has no answer.
"""

import json
from pathlib import Path

import numpy as np

from io_harness import least
from io_harness.zarr import contract

OPEN = 64  # files
CODECS = [{"name": "bytes", "configuration": {"endian": "little"}}]


class Reader(contract.Reader):
    def __init__(self):
        self._sources, self._threads = least.Sources(OPEN), 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear()

    def open(self, path, name, keep):
        place = Path(path, name)
        about = json.loads((place / "zarr.json").read_text()) if (place / "zarr.json").exists() else {}
        chunk = about.get("chunk_grid", {}).get("configuration", {}).get("chunk_shape")
        if about.get("codecs") != CODECS or chunk != [1, *about["shape"][1:]]:
            raise NotImplementedError("only maps without a codec")
        return place, about["shape"], np.dtype(about["data_type"])

    def array(self, path, name):
        place, (n, *shape), dtype = self.open(path, name, 0)
        return self._maps(place, range(n), shape, dtype)

    def _maps(self, place, numbers, shape, dtype):
        if len(numbers) > 1 and not self._sources[str(place / "c/0/0/0")].cold and self._threads == 1:
            paths = [str(place / f"c/{n}/0/0") for n in numbers]
            size = int(np.prod(shape)) * dtype.itemsize
            return least.files(paths, 0, (size,), "u1").reshape(-1).view(dtype).reshape(len(numbers), *shape)
        found = np.empty((len(numbers), *shape), dtype)
        for one, n in zip(found, numbers, strict=True):
            one[...] = least.numbers(self._sources[str(place / f"c/{n}/0/0")], 0, shape, dtype, self._threads, False)
        return found

    def boxes(self, array, starts, size):
        place, (_, *shape), dtype = array
        if list(size) != [1, *shape]:
            raise NotImplementedError("only whole maps")
        return self._maps(place, [start[0] for start in starts], shape, dtype)[:, None]

    def rows(self, array, rows):
        place, (_, *shape), dtype = array
        return self._maps(place, rows, shape, dtype)

    def epoch(self, path, name, batches, keep):
        array = self.open(path, name, keep)
        return [self.rows(array, rows) for rows in batches]
