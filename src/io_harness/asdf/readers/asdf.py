"""asdf, the library of those who define the format."""

import asdf
import numpy as np
from asdf.tags.core.ndarray import NDArrayType

from io_harness.arrays import native
from io_harness.asdf import contract, trees

ARRAY = "tag:stsci.edu:asdf/core/ndarray-"


class Reader(contract.Reader):
    libraries = ("asdf", "asdf-compression", "numpy")

    # Maps of the file make parts of arrays without compression fast. What the tags mean is not asked for, and packages
    # for it are missing, of which the library would warn.
    def _opened(self, path, is_mapped=False):
        _refuse_fits(path)
        return asdf.open(path, memmap=is_mapped, ignore_unrecognized_tag=True, ignore_missing_extensions=True)

    def _at(self, file, name):
        return trees.at(file.tree, name)

    def _all(self, file):
        found = {name: one for name, one in trees.everything(file.tree) if isinstance(one, NDArrayType)}
        return dict(sorted(found.items()))

    def about(self, path):
        with self._opened(path) as file:
            return {
                name: [list(one.shape), _named(one.dtype), file.get_array_compression(one)]
                for name, one in self._all(file).items()
            }

    def _yaml(self, path):
        _refuse_fits(path)
        return asdf.util.load_yaml(path, tagged=True)

    def tree(self, path):
        return self._yaml(path)

    def tags(self, path):
        found = trees.everything(self._yaml(path))
        return {name: one._tag for name, one in sorted(found, key=lambda pair: pair[0]) if getattr(one, "_tag", None)}

    def values(self, path, names):
        with self._opened(path) as file:
            return {name: self._at(file, name) for name in names}

    def arrays(self, path, names):
        with self._opened(path) as file:
            return {name: _plain(self._at(file, name)) for name in names}

    def everything(self, path):
        with self._opened(path) as file:
            return {name: _any(one) for name, one in self._all(file).items()}

    def texts(self, path, name):
        with self._opened(path) as file:
            return _texts(self._at(file, name)[...])

    def records(self, path, name):
        with self._opened(path) as file:
            return _columns(self._at(file, name)[...])

    def mask(self, path, name):
        with self._opened(path) as file:
            return np.ma.getmaskarray(self._at(file, name)[...])

    def part(self, path, name, start, stop):
        with self._opened(path, True) as file:
            return _plain(self._at(file, name)[tuple(map(slice, start, stop))])

    # The library keeps a block that it has unpacked for as long as the file is open, and has no limit for that.
    def open(self, path, names, keep):
        file = self._opened(path, True) if keep else None
        return path, file, {name: self._at(file, name) for name in names} if keep else names

    def _parts(self, arrays, read):
        path, file, found = arrays
        if file:
            return {name: read(one) for name, one in found.items()}
        with self._opened(path, True) as file:
            return {name: read(self._at(file, name)) for name in found}

    def box(self, arrays, start, stop, step=None):
        places = tuple(map(slice, start, stop, step or [None] * len(start)))
        return self._parts(arrays, lambda one: _plain(one[places]))

    def boxes(self, arrays, starts, size):
        def read(one):
            numbers = one[...]
            found = np.empty((len(starts), *size), one.dtype.newbyteorder("="))
            for box, start in zip(found, starts, strict=True):
                box[...] = numbers[tuple(slice(a, a + b) for a, b in zip(start, size, strict=True))]
            return found

        return self._parts(arrays, read)

    def rows(self, arrays, rows):
        return self._parts(arrays, lambda one: _plain(one[np.asarray(rows)]))

    def epoch(self, path, names, batches, size, keep):
        arrays = self.open(path, names, keep)
        try:
            return [self.boxes(arrays, starts, size) for starts in batches]
        finally:
            if arrays[1]:
                arrays[1].close()

    def distant(self, url, ask, given):
        if ask in contract.OPENED:
            given = dict(given)
            return getattr(self, ask)(self.open(url, given.pop("names"), 0), **given)
        return getattr(self, ask)(url, **given)

    def write(self, path, tree, codec):
        asdf.AsdfFile(tree).write_to(path, all_array_compression=codec)
        return path

    def rewrite(self, path, new, codec, is_inline):
        with self._opened(path) as file:
            storage = {"all_array_storage": "inline"} if is_inline else {"all_array_compression": codec}
            asdf.AsdfFile(file.tree).write_to(new, **storage)
        return new

    def finish(self, ask, answer):
        """The tree of the library has arrays as dictionaries with a tag, and days as those of Python."""
        if ask == "tree":
            return trees.plain(answer, _is_array)
        if ask == "tags":  # and what is in an array is no object of its own
            inside = tuple(f"{name}/" for name, tag in answer.items() if tag.startswith(ARRAY))
            return {n: t for n, t in answer.items() if not t.startswith(ARRAY) and not n.startswith(inside or "\0")}
        return answer


def _refuse_fits(path):
    if isinstance(path, str) and path.endswith(".fits"):
        raise NotImplementedError("ASDF inside FITS")


def _is_array(thing):
    return str(getattr(thing, "_tag", "")).startswith(ARRAY)


def _named(dtype):
    return "records" if dtype.kind == "V" else "text" if dtype.kind in "SU" else str(dtype.newbyteorder("="))


def _plain(found):
    return native(np.ma.getdata(found[...] if isinstance(found, NDArrayType) else found))


def _any(array):
    kind = array.dtype
    return _columns(array[...]) if kind.kind == "V" else _texts(array[...]) if kind.kind in "SU" else _plain(array)


def _texts(found):
    return (np.strings.decode(found, "ascii") if found.dtype.kind == "S" else found).tolist()


def _columns(found):
    return {name: _any(found[name]) for name in found.dtype.names}
