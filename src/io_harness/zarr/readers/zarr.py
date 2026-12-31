"""zarr-python, the library of those who define the format."""

from pathlib import Path

import numcodecs.blosc
import numpy as np
import zarr
from zarr.codecs import BloscCodec, ZstdCodec
from zarr.registry import get_codec_class
from zarr.storage import ZipStore

from io_harness.arrays import native
from io_harness.zarr import contract

CODECS = {
    None: None,
    "zstd": ZstdCodec(level=3),
    "blosc": BloscCodec(cname="lz4", clevel=5, shuffle="shuffle"),
}


def store_of(path):
    """What the library opens: it does not know by itself that a file with this ending is a zip file, or that a folder
    is a store of Icechunk.
    """
    if str(path).endswith(".zip"):
        return ZipStore(path, mode="r")
    if (Path(path) / "snapshots").is_dir():
        import icechunk

        place = icechunk.local_filesystem_storage(str(path))
        config = icechunk.Repository.fetch_config(place)
        others = dict.fromkeys((config and config.virtual_chunk_containers) or ())  # files that it may read
        repository = icechunk.Repository.open(place, authorize_virtual_chunk_access=others)
        return repository.readonly_session("main").store
    return path


class Reader(contract.Reader):
    libraries = ("zarr", "numcodecs", "numpy")

    def __init__(self):
        zarr.config.set({"array.rectilinear_chunks": True})  # chunks of different sizes, which are still an experiment

    def threads(self, n):
        zarr.config.set({"threading.max_workers": n})
        numcodecs.blosc.set_nthreads(n)

    def about(self, path):
        found = zarr.open_group(store_of(path), mode="r").members(max_depth=None)
        arrays = {name: one for name, one in found if isinstance(one, zarr.Array)}
        return {name: [list(one.shape), _named(one.dtype), _chunk(one)] for name, one in sorted(arrays.items())}

    def attributes(self, path):
        store = zarr.open_group(store_of(path), mode="r")
        return {"": dict(store.attrs)} | {name: dict(one.attrs) for name, one in sorted(store.members(max_depth=None))}

    def open(self, path, name, keep):
        return zarr.open_array(store_of(path), path=name, mode="r")

    def array(self, path, name):
        return _plain(self.open(path, name, 0)[...])

    def texts(self, path, name):
        found = self.open(path, name, 0)[...]
        return (found.astype("U") if found.dtype.kind == "S" else found).tolist()

    def part(self, path, name, start, stop):
        return self.box(self.open(path, name, 0), start, stop)

    def together(self, path, names, rows):
        store = zarr.open_group(store_of(path), mode="r")
        return {name: self.rows(store[name], rows) for name in names}

    def box(self, array, start, stop, step=None):
        return _plain(array[tuple(map(slice, start, stop, step or [None] * len(start)))])

    def boxes(self, array, starts, size):
        found = np.empty((len(starts), *size), array.dtype.newbyteorder("="))
        for box, start in zip(found, starts, strict=True):
            box[...] = array[tuple(slice(a, a + b) for a, b in zip(start, size, strict=True))]
        return found

    def rows(self, array, rows):
        return _plain(array.oindex[np.asarray(rows)])

    def points(self, array, places):
        return _plain(array.vindex[tuple(np.asarray(places).T)])

    def epoch(self, path, name, batches, keep):
        array = self.open(path, name, keep)
        return [self.rows(array, rows) for rows in batches]

    def distant(self, url, name, ask, given):
        array = zarr.open_array(url, path=name, mode="r")
        return _plain(array[...]) if ask == "array" else getattr(self, ask)(array, **given)

    def write(self, path, arrays, chunks, shards, codec):
        store = zarr.create_group(path)
        for name, numbers in arrays.items():
            store.create_array(name, data=numbers, chunks=chunks, shards=shards, compressors=CODECS[codec])
        return path

    def update(self, path, name, start, numbers):
        array = zarr.open_array(path, path=name, mode="r+")
        array[tuple(slice(a, a + b) for a, b in zip(start, numbers.shape, strict=True))] = numbers
        return path

    def rewrite(self, path, new, name, version, how, start, stop, more):
        array = self.open(path, name, 0)
        numbers, kinds = array[...], _codecs(version, how["codecs"])
        dimensions = _axes(array) if version == 3 else None
        said = {"attributes": dict(array.attrs), "fill_value": array.fill_value, "dimension_names": dimensions}
        said |= {key: how[key] for key in ("chunks", "shards")} | ({"order": how["order"]} if version == 2 else {})
        group = zarr.create_group(new, zarr_format=version).create_group("deep")
        made = group.create_array("copy", shape=array.shape, dtype=array.dtype, **said, **kinds)
        made[...] = numbers
        made[tuple(map(slice, start, stop))] = numbers[tuple(slice(b - a) for a, b in zip(start, stop, strict=True))]
        if more:
            made.append(numbers[:more])
        return new


def _axes(array):
    """The names of the axes. In version 2, xarray keeps them in an attribute, which some writers have left empty."""
    if array.metadata.zarr_format == 3:
        return array.metadata.dimension_names
    names = array.attrs.get("_ARRAY_DIMENSIONS")
    return names if names and len(names) == array.ndim else None


def _codecs(version, codecs):
    """What the files say as arguments of `create_array`."""
    if version == 2:
        filters, compressor = codecs
        made = [numcodecs.get_codec(one) for one in filters]
        return {"filters": made, "compressors": numcodecs.get_codec(compressor) if compressor else None}
    found = {"filters": [], "compressors": []}
    for one in codecs:
        made = get_codec_class(one["name"]).from_dict(one)
        if one["name"] == "bytes":
            found["serializer"] = made
        else:
            found["filters" if one["name"] == "transpose" else "compressors"].append(made)
    return found


def _plain(found):
    """Numbers as the contract wants them. An array without axes comes as a number."""
    found = np.asarray(found)
    return native(found).view("i8") if found.dtype.kind in "mM" else native(found)


def _named(dtype):
    return "text" if dtype.kind in "OTUS" else str(dtype.newbyteorder("="))


def _chunk(array):
    try:
        return list(array.chunks)
    except NotImplementedError:  # they have different sizes
        return [list(sizes) for sizes in array.read_chunk_sizes]
