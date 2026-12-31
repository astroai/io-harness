"""zarr-python, read in the plainest way: always whole chunks, and from them the part that somebody wants."""

import numpy as np

from io_harness import server
from io_harness.zarr.readers.zarr import Reader as Zarr
from io_harness.zarr.readers.zarr import _plain


class Reader(Zarr):
    def boxes(self, array, starts, size):
        least = np.min(starts, axis=0)
        stops = np.max(starts, axis=0) + np.asarray(size)
        if np.prod(stops - least, dtype=float) > 1e9:  # numbers
            return np.stack([self.box(array, start, np.add(start, size)) for start in starts])
        around = self.box(array, least, stops)
        return np.stack([around[tuple(map(slice, start, np.add(start, size)))] for start in np.subtract(starts, least)])

    def rows(self, array, rows):
        return np.stack([_plain(array[row]) for row in rows])

    def points(self, array, places):
        least, most = np.min(places, axis=0), np.max(places, axis=0) + 1
        return self.box(array, least, most)[tuple((np.asarray(places) - least).T)]

    def distant(self, url, name, ask, given):
        return super().distant(server.local(url), name, ask, given)
