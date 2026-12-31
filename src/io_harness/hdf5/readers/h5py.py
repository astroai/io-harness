"""h5py, which is a thin layer over the HDF5 library."""

import shutil
from pathlib import Path

import fsspec
import h5py
import hdf5plugin  # noqa: F401  adds the filters that many files need, such as Blosc and bitshuffle
import numpy as np
import vbz_h5py_plugin  # noqa: F401  adds that of nanopores

from io_harness.arrays import native
from io_harness.hdf5 import changes, contract, weights

BUFFER = 256 << 20  # bytes of rows to mix
PAIRS = ("re", "im"), ("real", "imag")  # what Julia and MATLAB call the two parts of a complex number
CACHE = 1 << 28  # bytes of chunks that stay decoded while a dataset is open. The default is 1 or 8 MB


class Reader(contract.Reader):
    libraries = ("h5py", "hdf5plugin", "numpy")

    def versions(self):
        return super().versions() | {"hdf5": h5py.version.hdf5_version}

    def about(self, path):
        with h5py.File(path) as file:
            return {name: [_shape(dataset), _named(dataset.dtype)] for name, dataset in datasets(file)}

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
            return plain(file[name][()])

    def tree(self, path, group):
        with h5py.File(path) as file:
            below = f"{group}/" if group else ""
            return {below + name: plain(data[()]) for name, data in datasets(file[group or "/"]) if _is_number(data)}

    def texts(self, path, name):
        with h5py.File(path) as file:
            found = file[name].asstr()[()]
        return found if isinstance(found, str) else found.tolist()

    def fields(self, path, name, names):
        with h5py.File(path) as file:
            table = file[name].fields(names)[()]
        return {name: native(table[name]) for name in names}

    def lists(self, path, name, field=None):
        with h5py.File(path) as file:
            found = file[name].fields(field)[()] if field else file[name][()]
        return [native(one) for one in found]

    def frame(self, path, key):
        with h5py.File(path) as file:
            table = file[key]
            levels = range(table.attrs["axis1_nlevels"])
            return {
                "columns": np.char.decode(table["axis0"][()]).tolist(),
                "index": [native(table[f"axis1_level{i}"][()])[native(table[f"axis1_label{i}"][()])] for i in levels],
                "values": native(table["block0_values"][()]),
            }

    def open(self, path, name):
        return h5py.File(path, rdcc_nbytes=CACHE, rdcc_nslots=100_003)[name]

    def box(self, dataset, start, stop, step=None):
        return plain(dataset[tuple(map(slice, start, stop, step or [None] * len(start)))])

    def boxes(self, dataset, starts, size):
        answer = np.empty((len(starts), *size), dataset.dtype.newbyteorder("="))
        for box, start in zip(answer, starts, strict=True):
            place = tuple(slice(first, first + length) for first, length in zip(start, size, strict=True))
            dataset.read_direct(box, place)
        return plain(answer)

    def rows(self, dataset, rows):
        # It takes a list of rows only in ascending order and without repeats, and is slow with long lists.
        answer = np.empty((len(rows), *dataset.shape[1:]), dataset.dtype.newbyteorder("="))
        for i, row in enumerate(rows):
            dataset.read_direct(answer, np.s_[row], np.s_[i])
        return plain(answer)

    def some_lists(self, dataset, rows):
        return [native(dataset[row]) for row in rows]

    def pieces(self, dataset, ranges):
        return [native(dataset[start:stop]) for start, stop in ranges]

    def grow(self, path, name, pieces, chunks):
        shape = pieces[0].shape[1:]
        with h5py.File(path, "w") as file:
            dataset = file.create_dataset(
                name, (0, *shape), pieces[0].dtype, maxshape=(None, *shape), chunks=(chunks, *shape)
            )
            for piece in pieces:
                n = len(dataset)
                dataset.resize(n + len(piece), axis=0)
                dataset[n:] = piece
        return path

    def follow(self, path, name):
        with h5py.File(path) as file:
            return [sorted(file[one]) for one in file[name][()]]

    def distant(self, url, ask, name, given):
        with fsspec.open(url, **({"anon": True} if url.startswith("s3") else {})) as source, h5py.File(source) as file:
            return native(file[name][()]) if ask == "array" else getattr(self, ask)(file[name], **given)

    def epoch(self, path, names, size, seed):
        """Random chunks, as many as fit into a buffer, and then random rows of them. To read every batch from the file
        would unpack the chunks again and again, which takes minutes.
        """
        random, batches = np.random.default_rng(seed), []
        with h5py.File(path) as file:
            datasets = {name: file[name] for name in names}
            most = max(datasets.values(), key=lambda dataset: dataset.nbytes)
            n, step = len(most), most.chunks[0] if most.chunks else size
            many = max(1, BUFFER // (step * (most.nbytes // n)))
            starts, left = random.permutation(np.arange(0, n, step)), None
            for at in range(0, len(starts), many):
                pieces = [slice(start, start + step) for start in starts[at : at + many]]
                rows = {name: [dataset[piece] for piece in pieces] for name, dataset in datasets.items()}
                rows = {name: np.concatenate(([left[name]] if left else []) + some) for name, some in rows.items()}
                order = random.permutation(len(rows[names[0]]))
                full = len(order) if at + many >= len(starts) else len(order) // size * size
                for first in range(0, full, size):
                    batches.append({name: some[order[first : first + size]] for name, some in rows.items()})
                left = {name: some[order[full:]] for name, some in rows.items()}
        return batches

    def epoch_of_windows(self, path, groups, names, length, size, seed):
        """From memory, where all rows find room. To read each piece from the file takes seconds."""
        with h5py.File(path) as file:
            rows = {name: np.concatenate([file[f"{group}/{name}"][()] for group in groups]) for name in names}
            ends = np.cumsum([len(file[f"{group}/{names[0]}"]) for group in groups])
        starts = [np.arange(first, end - length + 1) for first, end in zip([0, *ends[:-1]], ends, strict=True)]
        order = np.random.default_rng(seed).permutation(np.concatenate(starts))
        places = [order[at : at + size, None] + np.arange(length) for at in range(0, len(order), size)]
        return [{name: some[place] for name, some in rows.items()} for place in places]

    def join(self, paths, name):
        datasets = [h5py.File(path)[name] for path in paths]
        return datasets, np.cumsum([0, *map(len, datasets)])

    def joined(self, dataset, rows):
        datasets, starts = dataset
        rows = np.asarray(rows)
        answer = np.empty((len(rows), *datasets[0].shape[1:]), datasets[0].dtype)
        for one, row, file in zip(answer, rows, np.searchsorted(starts, rows, "right") - 1, strict=True):
            datasets[file].read_direct(one, np.s_[row - starts[file]])
        return answer

    def open_windows(self, path, groups, names, length):
        file = h5py.File(path)
        starts = np.cumsum([0, *(len(file[f"{group}/{names[0]}"]) - length + 1 for group in groups)])
        return {name: [file[f"{group}/{name}"] for group in groups] for name in names}, starts, length

    def windows(self, samples, numbers):
        datasets, starts, length = samples
        groups = np.searchsorted(starts, numbers, "right") - 1
        places = [(group, number - starts[group]) for group, number in zip(groups, numbers, strict=True)]
        return {
            name: np.stack([some[group][first : first + length] for group, first in places])
            for name, some in datasets.items()
        }

    def open_each(self, path, inner=None):
        file = h5py.File(path)
        return file, [f"{name}/{inner}" if inner else name for name in sorted(file)]

    def each(self, samples, numbers):
        file, names = samples
        return [file[names[number]][()] for number in numbers]

    def write(self, path, arrays, codec, chunks):
        how = {"compression": "gzip", "compression_opts": 4, "shuffle": True} if codec else {}
        with h5py.File(path, "w") as file:
            for name, array in arrays.items():
                if codec:
                    how["chunks"] = (min(chunks, len(array)), *array.shape[1:])
                file.create_dataset(name, data=array, **how)
        return path

    def change(self, path, new, steps):
        shutil.copyfile(path, new)
        with h5py.File(new, "r+") as file:
            changes.make(file, steps)
        return new

    def open_sparse(self, path, name):
        """The positions of all rows are kept in memory, the rest stays in the file."""
        group = h5py.File(path, rdcc_nbytes=CACHE, rdcc_nslots=100_003)[name]
        width = group.attrs["shape"][1] if "shape" in group.attrs else group["shape"][0]
        return group["indptr"][()], group["indices"], group["data"], int(width)

    def dense_rows(self, matrix, rows):
        ends, inside, values, width = matrix
        answer = np.zeros((len(rows), width), "f4")
        for one, row in zip(answer, rows, strict=True):
            some = slice(ends[row], ends[row + 1])
            one[inside[some]] = values[some]
        return answer

    def append(self, path, name, piece):
        with h5py.File(path, "r+") as file:
            dataset = file[name]
            n = len(dataset)
            dataset.resize(n + len(piece), axis=0)
            dataset[n:] = piece
        return path

    def replace(self, path, name, rows, piece):
        with h5py.File(path, "r+") as file:
            file[name][rows] = piece
        return path

    def add(self, path, arrays):
        with h5py.File(path, "r+") as file:
            for name, array in arrays.items():
                file[name] = array
        return path

    def overwrite(self, path, numbers, arrays):
        with h5py.File(path, "r+") as file:
            names = sorted(file)
            for number, array in zip(numbers, arrays, strict=True):
                file[names[number]][...] = array
        return path

    def remove(self, path, numbers):
        with h5py.File(path, "r+") as file:
            names = sorted(file)
            for number in numbers:
                del file[names[number]]
        return path

    def describe(self, path, numbers, attributes):
        with h5py.File(path, "r+") as file:
            names = sorted(file)
            for number, some in zip(numbers, attributes, strict=True):
                file[names[number]].attrs.update(some)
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


def datasets(group):
    found = []

    def visit(name, thing):
        if isinstance(thing, h5py.Dataset):
            found.append((name, thing))

    group.visititems(visit)
    return sorted(found, key=lambda one: one[0])


def plain(found):
    """Numbers in the order of the machine, and complex ones as such."""
    return native(found.view(kind) if (kind := _number(found.dtype)) != found.dtype else found)


def _number(dtype):
    """The type itself, or complex numbers for two parts of one. h5py knows only those that it calls r and i."""
    if dtype.names in PAIRS and dtype[0] == dtype[1] and dtype[0].kind == "f" and dtype.itemsize in (8, 16):
        return np.dtype(f"c{dtype.itemsize}").newbyteorder(dtype[0].byteorder)
    return dtype


def _is_number(dataset):
    return _number(dataset.dtype).kind in "biufc" and dataset.shape is not None


def _shape(dataset):
    return None if dataset.shape is None else list(dataset.shape)


def _named(dtype):
    dtype = _number(dtype)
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
