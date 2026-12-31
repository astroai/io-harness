"""torchzarr, which reads Zarr in Rust, straight into tensors of PyTorch."""

from pathlib import Path

import numpy as np
import torch  # noqa: F401  # torchzarr imports it for the first tensor, which would count as time and memory of that
import torchzarr as tz

from io_harness.question import NotOffered
from io_harness.zarr import contract

CODECS = {
    None: [],
    "zstd": [{"name": "zstd", "configuration": {"level": 3}}],
    "blosc": [{"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5, "shuffle": "shuffle"}}],
}


class Reader(contract.Reader):
    libraries = ("torchzarr", "torch")
    builds = ("torchzarr",)

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def about(self, path):
        found = dict(_all(_open(path)))
        arrays = {name: one for name, one in found.items() if isinstance(one, tz.Dataset)}
        return {name: [list(one.shape), _named(one), list(one.chunks)] for name, one in sorted(arrays.items())}

    def attributes(self, path):
        store = _open(path)
        return {"": store.attributes} | {name: one.attributes for name, one in sorted(_all(store))}

    def open(self, path, name, keep):
        tz.keep_unpacked(keep)  # this is for all of the process
        return _open(path)[name]

    def array(self, path, name):
        return self.open(path, name, 0).read(threads=self._threads)

    def texts(self, path, name):
        return self.open(path, name, 0)[...]

    def part(self, path, name, start, stop):
        return self.box(self.open(path, name, 0), start, stop)

    def together(self, path, names, rows):
        tz.keep_unpacked(0)
        return _open(path).read(names, rows, threads=self._threads)

    def box(self, array, start, stop, step=None):
        return array.read(tuple(map(slice, start, stop, step or [None] * len(start))), threads=self._threads)

    def boxes(self, array, starts, size):
        return array.crops(starts, size, threads=self._threads)

    def rows(self, array, rows):
        return array.read(rows, threads=self._threads)

    def points(self, array, places):
        return array.crops(places, (1,), threads=self._threads)[:, 0]

    def epoch(self, path, name, batches, keep):
        tz.keep_unpacked(0)  # what is left of the last epoch
        array = self.open(path, name, keep)
        return [self.rows(array, rows) for rows in batches]

    def distant(self, url, name, ask, given):
        array = self.open(url, name, 0)
        return array.read(threads=self._threads) if ask == "array" else getattr(self, ask)(array, **given)

    def write(self, path, arrays, chunks, shards, codec):
        if not hasattr(tz, "create"):  # as in the first builds
            raise NotOffered
        store, how = tz.create(path), {"chunks": chunks, "shards": shards, "codecs": CODECS[codec]}
        for name, numbers in arrays.items():
            store.create_array(name, numbers, **how, threads=self._threads)
        return path

    def update(self, path, name, start, numbers):
        if not hasattr(tz, "create"):
            raise NotOffered
        box = tuple(slice(a, a + b) for a, b in zip(start, numbers.shape, strict=True))
        tz.open(path, mode="r+")[name].write(box, numbers, threads=self._threads)
        return path

    def rewrite(self, path, new, name, version, how, start, stop, more):
        array, threads = self.open(path, name, 0), {"threads": self._threads}
        numbers = np.array(array[...], object) if array.dtype == "str" else array.read(**threads)
        said = {"attributes": array.attributes, "fill_value": array.fill_value}
        said |= {"dimensions": array.dimensions or None} if version == 3 else {"order": how["order"]}
        codecs = [*how["codecs"][0], how["codecs"][1]] if version == 2 else how["codecs"]
        said |= {"chunks": how["chunks"], "shards": how["shards"], "codecs": [one for one in codecs if one]}
        group = tz.create(new, version=version).create_group("deep")
        made = group.create_array("copy", numbers, dtype=array.time_type, **said, **threads)
        first = tuple(slice(b - a) for a, b in zip(start, stop, strict=True))
        made.write(tuple(map(slice, start, stop)), numbers[first], **threads)
        if more:
            made.append(numbers[:more], **threads)
        return new


def _all(group, above=""):
    """Everything in a group and in the groups in it, with the names from the top."""
    for name in group.keys():  # noqa: SIM118  # it is no dictionary
        one = group[name]
        yield above + name, one
        if isinstance(one, tz.Group):
            yield from _all(one, f"{above}{name}/")


def _named(array):
    return "text" if array.dtype == "str" else array.time_type or array.dtype


def _open(path):
    """A store of Icechunk can say that its chunks are in other files. The harness has them in the folder next to it."""
    if Path(f"{path}/snapshots").is_dir():  # an address is none
        return tz.open(path, elsewhere=f"{Path(path).resolve().parent}/files/")
    return tz.open(path)
