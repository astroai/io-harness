"""TensorStore of Google, in C++. It asks for many things at once, and can keep unpacked chunks in memory."""

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import tensorstore as ts

from io_harness.arrays import native
from io_harness.zarr import contract

BLOSC = {"cname": "lz4", "clevel": 5, "shuffle": "shuffle", "typesize": 4, "blocksize": 0}
CODECS = {
    None: [],
    "zstd": [{"name": "zstd", "configuration": {"level": 3, "checksum": False}}],
    "blosc": [{"name": "blosc", "configuration": BLOSC}],
}
LITTLE = {"name": "bytes", "configuration": {"endian": "little"}}


class Reader(contract.Reader):
    libraries = ("tensorstore", "numpy")

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def _context(self, keep=0):
        limits = {"limit": self._threads}
        return ts.Context({"cache_pool": {"total_bytes_limit": keep}, "data_copy_concurrency": limits})

    def open(self, path, name, keep):
        if Path(path, "snapshots").is_dir():
            raise NotImplementedError("Icechunk")
        is_zip = str(path).endswith(".zip")
        folder = zipfile.Path(path) / name if is_zip else Path(path, name)
        version = "zarr3" if (folder / "zarr.json").exists() else "zarr"
        if version == "zarr" and not (folder / ".zarray").exists():
            raise FileNotFoundError(str(folder))
        place = {"driver": "file", "path": f"{path}/{name}/"}
        if is_zip:
            place = {"driver": "zip", "base": {"driver": "file", "path": str(path)}, "path": f"{name}/"}
        return self._opened(version, place, keep)

    def _opened(self, version, place, keep=0):
        spec = {"driver": version, "kvstore": place}
        try:
            return ts.open(spec, read=True, context=self._context(keep)).result()
        except ValueError as error:
            if "Error parsing object member" in str(error):  # a codec or a type that it does not know
                raise NotImplementedError(str(error)) from None
            raise

    def array(self, path, name):
        return _plain(self.open(path, name, 0).read().result())

    def part(self, path, name, start, stop):
        return self.box(self.open(path, name, 0), start, stop)

    def together(self, path, names, rows):
        asked = {name: self.open(path, name, 0).oindex[rows].read() for name in names}
        return {name: _plain(one.result()) for name, one in asked.items()}

    def box(self, array, start, stop, step=None):
        return _plain(array[tuple(map(slice, start, stop, step or [None] * len(start)))].read().result())

    def boxes(self, array, starts, size):
        found = np.empty((len(starts), *size), array.dtype.numpy_dtype)
        with ts.Batch() as batch:
            some = []
            for box, start in zip(found, starts, strict=True):
                part = array[tuple(slice(a, a + b) for a, b in zip(start, size, strict=True))]
                some.append(ts.array(box).write(part, batch=batch))
        for one in some:
            one.result()
        return found

    def rows(self, array, rows):
        return _plain(array.oindex[rows].read().result())

    def points(self, array, places):
        return _plain(array.vindex[tuple(np.asarray(places).T.tolist())].read().result())

    def epoch(self, path, name, batches, keep):
        array = self.open(path, name, keep)
        return [self.rows(array, rows) for rows in batches]

    def distant(self, url, name, ask, given):
        if url.startswith("s3://"):
            bucket, _, path = url.removeprefix("s3://").partition("/")
            place = {"driver": "s3", "bucket": bucket, "path": f"{path}/{name}/"}
            place |= {
                "endpoint": os.environ["AWS_ENDPOINT_URL"],
                "aws_region": "us-east-1",
                "aws_credentials": {"type": "anonymous"},
            }
        else:
            place = {"driver": "http", "base_url": f"{url}/{name}/"}
        try:
            array = self._opened("zarr3", place)
        except ValueError:
            array = self._opened("zarr", place)
        return _plain(array.read().result()) if ask == "array" else getattr(self, ask)(array, **given)

    def write(self, path, arrays, chunks, shards, codec):
        Path(path).mkdir()
        Path(path, "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}}))
        for name, numbers in arrays.items():
            packing = [LITTLE, *CODECS[codec]]
            if shards:
                index = [LITTLE, {"name": "crc32c"}]
                inner = {"chunk_shape": list(chunks), "codecs": packing, "index_codecs": index}
                packing = [{"name": "sharding_indexed", "configuration": inner}]
            about = {
                "shape": list(numbers.shape),
                "data_type": str(numbers.dtype),
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(shards or chunks)}},
                "codecs": packing,
                "fill_value": 0,
            }
            spec = {"driver": "zarr3", "kvstore": {"driver": "file", "path": f"{path}/{name}/"}, "metadata": about}
            ts.open(spec, create=True, context=self._context()).result().write(numbers).result()
        return path

    def update(self, path, name, start, numbers):
        spec = {"driver": "zarr3", "kvstore": {"driver": "file", "path": f"{path}/{name}/"}}
        array = ts.open(spec, context=self._context()).result()
        array[tuple(slice(a, a + b) for a, b in zip(start, numbers.shape, strict=True))].write(numbers).result()
        return path


def _plain(found):
    if found.dtype.kind in "OSUV":
        raise NotImplementedError("texts")
    return native(found)
