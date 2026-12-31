"""zarr-python, read in the plainest way: always whole chunks, and from them the part that somebody wants."""

import numpy as np
import zarr

from io_harness import server
from io_harness.zarr.readers.zarr import Reader as Zarr
from io_harness.zarr.readers.zarr import _named, _plain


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

    def look(self, path):
        """All of the array that `rewrite` has made."""
        array = zarr.open_array(path, path="deep/copy", mode="r")
        numbers = self.texts(path, "deep/copy") if _named(array.dtype) == "text" else _plain(array[...])
        said = {"chunks": list(array.chunks), "shards": array.shards and list(array.shards)}
        said |= {
            "axes": getattr(array.metadata, "dimension_names", None),
            "fill": repr(np.asarray(array.fill_value).tolist()),
        }
        return {"numbers": numbers, "attributes": dict(array.attrs), "type": _named(array.dtype)} | said


def _fill(value):
    """A fill value in words. An array of texts can have texts or bytes, and an empty one is the same in both."""
    value = np.asarray(value).tolist()
    return value.decode() if isinstance(value, bytes) else str(value)
