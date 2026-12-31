"""asdf, which unpacks all of an array for every part of it. No other library reads the format as a whole.

Of ASDF inside FITS, as the files of Webb are, astropy reads the HDUs, and the arrays that the tree names there take the
place of those names.
"""

import contextlib
import io
import re

import numpy as np
from asdf.tags.core.ndarray import NDArrayType

from io_harness import server
from io_harness.asdf import trees
from io_harness.asdf.readers.asdf import Reader as Asdf
from io_harness.asdf.readers.asdf import _named

OF_THE_WRITER = ("asdf_library", "history")


class Reader(Asdf):
    libraries = ("asdf", "asdf-compression", "astropy", "numpy")

    @contextlib.contextmanager
    def _opened(self, path, is_mapped=False):
        if not path.endswith(".fits"):
            with super()._opened(path) as file:
                yield file
            return
        with _hdus(path) as hdus, super()._opened(_inside(hdus)) as file:
            yield _InFits(file, hdus)

    def _all(self, file):
        found = {name: one for name, one in trees.everything(file.tree) if isinstance(one, NDArrayType | np.ndarray)}
        return dict(sorted(found.items()))

    def _yaml(self, path):
        if not path.endswith(".fits"):
            return super()._yaml(path)
        with _hdus(path) as hdus:
            return super()._yaml(_inside(hdus))

    def rewrite(self, path, new, codec, is_inline):
        return path  # what is written has the same in it

    def look(self, path):
        """All that is in a file, without what its writer says about itself."""
        with self._opened(path) as file:
            shapes = {name: [list(one.shape), _named(one.dtype)] for name, one in self._all(file).items()}
        found = {ask: self.finish(ask, getattr(self, ask)(path)) for ask in ("tree", "tags", "everything")}
        for one in ("tree", "tags"):
            found[one] = {n: what for n, what in found[one].items() if n.split("/")[0] not in OF_THE_WRITER}
        return {"arrays": shapes} | found

    def distant(self, url, ask, given):
        return super().distant(server.local(url), ask, given)


class _InFits:
    """A file of asdf, with arrays of FITS in its tree."""

    def __init__(self, file, hdus):
        self._file = file
        self.tree = _filled(file.tree, hdus)

    def get_array_compression(self, array):
        return self._file.get_array_compression(array) if isinstance(array, NDArrayType) else None


def _hdus(path):
    from astropy.io import fits

    return fits.open(path, memmap=False)


def _inside(hdus):
    return io.BytesIO(hdus["ASDF"].data[0][0].tobytes())


def _filled(tree, hdus):
    if isinstance(tree, dict):
        return {key: _filled(value, hdus) for key, value in tree.items()}
    if isinstance(tree, list | tuple):
        return [_filled(value, hdus) for value in tree]
    if isinstance(tree, NDArrayType) and isinstance(tree._source, str):
        name, number = re.fullmatch(r"fits:(?:(.*),)?(\d+)", tree._source).groups()
        found = hdus[(name, int(number)) if name else int(number)].data
        return _records(found) if found.dtype.kind == "V" else found
    return tree


def _records(table):
    """The table with its texts as texts, and with numbers that are scaled."""
    columns = {name: np.asarray(table[name]) for name in table.names}
    found = np.empty(len(table), [(name, one.dtype, one.shape[1:]) for name, one in columns.items()])
    for name, one in columns.items():
        found[name] = one
    return found
