"""h5py, which is a thin layer over the HDF5 library."""

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  adds the filters that many files need, such as Blosc and bitshuffle
import numpy as np

from io_harness.arrays import native
from io_harness.hdf5 import contract, weights

CACHE = 1 << 28  # bytes of chunks that stay decoded while a dataset is open. The default is 1 or 8 MB


class Reader(contract.Reader):
    libraries = ("h5py", "hdf5plugin", "numpy")

    def versions(self):
        return super().versions() | {"hdf5": h5py.version.hdf5_version}

    def about(self, path):
        with h5py.File(path) as file:
            return {name: [_shape(dataset), _named(dataset.dtype)] for name, dataset in _datasets(file)}

    def attributes(self, path):
        found = {}

        def visit(name, thing):
            if isinstance(thing, h5py.Datatype):
                return
            found[name] = {key: _value(thing.attrs[key]) for key in thing.attrs if not _points(thing.attrs, key)}

        with h5py.File(path) as file:
            visit("", file)
            file.visititems(visit)
        return dict(sorted(found.items()))

    def array(self, path, name):
        with h5py.File(path) as file:
            return native(file[name][()])

    def tree(self, path, group):
        with h5py.File(path) as file:
            below = f"{group}/" if group else ""
            return {below + name: native(data[()]) for name, data in _datasets(file[group or "/"]) if _is_number(data)}

    def texts(self, path, name):
        with h5py.File(path) as file:
            return file[name].asstr()[()].tolist()

    def fields(self, path, name, names):
        with h5py.File(path) as file:
            table = file[name].fields(names)[()]
        return {name: native(table[name]) for name in names}

    def open(self, path, name):
        return h5py.File(path, rdcc_nbytes=CACHE, rdcc_nslots=100_003)[name]

    def box(self, dataset, start, stop, step=None):
        return native(dataset[tuple(map(slice, start, stop, step or [None] * len(start)))])

    def boxes(self, dataset, starts, size):
        answer = np.empty((len(starts), *size), dataset.dtype.newbyteorder("="))
        for box, start in zip(answer, starts, strict=True):
            place = tuple(slice(first, first + length) for first, length in zip(start, size, strict=True))
            dataset.read_direct(box, place)
        return answer

    def rows(self, dataset, rows):
        # It takes a list of rows only in ascending order and without repeats, and is slow with long lists.
        answer = np.empty((len(rows), *dataset.shape[1:]), dataset.dtype.newbyteorder("="))
        for one, row in zip(answer, rows, strict=True):
            dataset.read_direct(one, np.s_[row])
        return answer

    def pieces(self, dataset, ranges):
        return [native(dataset[start:stop]) for start, stop in ranges]

    def write(self, path, arrays, codec, chunks):
        how = {"compression": "gzip", "compression_opts": 4, "shuffle": True} if codec else {}
        with h5py.File(path, "w") as file:
            for name, array in arrays.items():
                if codec:
                    how["chunks"] = (min(chunks, len(array)), *array.shape[1:])
                file.create_dataset(name, data=array, **how)
        return path

    def state(self, path):
        found = weights.read(path)
        if any(isinstance(one, tuple) for one in found.values()):
            raise NotImplementedError("NumPy has no such numbers")
        return found

    def save(self, state, path):
        return self.write(path, state, None, None)

    def saved(self, source, place):
        return place if Path(place).exists() else self.save(self.state(source), place)

    def load(self, saved):
        return self.tree(saved, "")

    def largest(self, saved):
        return {name: np.asarray(array.max()) for name, array in self.load(saved).items()}

    def one(self, saved, name):
        return self.array(saved, name)

    def empty(self, source, place):
        return {name: np.zeros_like(array) for name, array in self.state(source).items()}, self.saved(source, place)

    def fill(self, empty):
        model, saved = empty
        with h5py.File(saved) as file:
            for name, array in model.items():
                if array.ndim:
                    file[name].read_direct(array)
                else:
                    array[...] = file[name][()]
        return model


def _datasets(group):
    found = []

    def visit(name, thing):
        if isinstance(thing, h5py.Dataset):
            found.append((name, thing))

    group.visititems(visit)
    return sorted(found, key=lambda one: one[0])


def _is_number(dataset):
    return dataset.dtype.kind in "biufc" and dataset.shape is not None


def _shape(dataset):
    return None if dataset.shape is None else list(dataset.shape)


def _named(dtype):
    if h5py.check_string_dtype(dtype):
        return "text"
    if dtype.names:
        return {name: _named(dtype[name]) for name in dtype.names}
    if h5py.check_ref_dtype(dtype):
        return "reference"
    if h5py.check_vlen_dtype(dtype):
        return "list"
    if dtype.subdtype:  # a field with several numbers in each compound
        return _named(dtype.base)
    return dtype.newbyteorder("=").name


def _points(attributes, key):
    """Whether an attribute refers to objects of the file, as those do that tie the axes of netCDF together."""
    dtype = attributes.get_id(key).dtype
    inner = h5py.check_vlen_dtype(dtype)
    kinds = [
        dtype,
        np.dtype(inner) if inner and inner is not str else None,
        *(dtype[name] for name in dtype.names or ()),
    ]
    return any(kind is not None and h5py.check_ref_dtype(kind) for kind in kinds)


def _value(value):
    """Plain values of Python."""
    if isinstance(value, h5py.Empty):
        return None
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return np.vectorize(_value, otypes="O")(value).tolist() if value.dtype.kind in "SO" else value.tolist()
    return value.item() if isinstance(value, np.generic) else value
