"""torchhdf5, which reads HDF5 in Rust, straight into tensors of PyTorch."""

import shutil

import torch  # noqa: F401  # torchhdf5 imports it for the first tensor, which would count as time and memory of that
import torchhdf5 as h5

from io_harness.hdf5 import changes, contract, models

CACHE = 1 << 28  # bytes of chunks that stay decoded, as for h5py


class Reader(models.Checkpoints, contract.Reader):
    libraries = ("torchhdf5", "torch")
    builds = ("torchhdf5",)

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def about(self, path):
        found = h5.File(path).walk()
        return {name: [_shape(thing), _named(thing.dtype)] for name, thing in sorted(found) if _is_dataset(thing)}

    def attributes(self, path):
        file = h5.File(path)
        kinds = h5.Dataset, h5.Group
        things = [("", file), *(one for one in file.walk() if isinstance(one[1], kinds))]
        found = {
            name: {key: value for key, value in thing.attrs.items() if not _points(value)} for name, thing in things
        }
        return dict(sorted(found.items()))

    def array(self, path, name):
        return h5.File(path)[name].read(threads=self._threads)

    def tree(self, path, group):
        file = h5.File(path)
        below = f"{group}/" if group else ""
        found = [(below + name, thing) for name, thing in (file[group] if group else file).walk() if _is_dataset(thing)]
        numbers = [(name, data) for name, data in sorted(found) if str(data.dtype).startswith("torch.")]
        read = ((name, data.read(threads=self._threads)) for name, data in numbers)
        return {name: values for name, values in read if values is not None}

    def texts(self, path, name):
        return h5.File(path)[name][...]

    def fields(self, path, name, names):
        return h5.File(path)[name].read(names, threads=self._threads)

    def lists(self, path, name, field=None):
        dataset = h5.File(path)[name]
        return list(dataset.read([field] if field else None, threads=self._threads))

    def frame(self, path, key):
        table = _new("load_frame")(path, key, threads=self._threads)
        levels = table.index.values() if isinstance(table.index, dict) else [table.index]
        return {"columns": list(table), "index": list(map(_level, levels)), "values": table.tensor(dtype="float64")}

    def open(self, path, name):
        return h5.File(path, cache=CACHE)[name]

    def box(self, dataset, start, stop, step=None):
        return dataset.read(tuple(map(slice, start, stop, step or [None] * len(start))), threads=self._threads)

    def boxes(self, dataset, starts, size):
        return dataset.crops(starts, size, threads=self._threads)

    def rows(self, dataset, rows):
        return dataset.read(rows, threads=self._threads)

    def some_lists(self, dataset, rows):
        return list(dataset.read(rows, threads=self._threads))

    def pieces(self, dataset, ranges):
        starts, stops = zip(*ranges, strict=True)
        return list(dataset.ranges(starts, stops, threads=self._threads))

    def grow(self, path, name, pieces, chunks):
        with h5.Writer(path, threads=self._threads) as file:
            for piece in pieces:
                file.append(name, piece, chunks=chunks)
        return path

    def follow(self, path, name):
        return [sorted(one.open().keys()) for one in h5.File(path)[name][...]]

    def distant(self, url, ask, name, given):
        dataset = h5.File(url)[name]
        return dataset.read(threads=self._threads) if ask == "array" else getattr(self, ask)(dataset, **given)

    def epoch(self, path, names, size, seed):
        file = h5.File(path)
        samples = h5.Samples({name: file[name] for name in names})
        return list(samples.batches(size, shuffle=True, seed=seed))

    def epoch_of_windows(self, path, groups, names, length, size, seed):
        return list(self.open_windows(path, groups, names, length).batches(size, shuffle=True, seed=seed))

    def join(self, paths, name):
        return h5.join(paths, name)

    joined = rows

    def open_windows(self, path, groups, names, length):
        file = h5.File(path)
        return h5.Samples({name: [file[f"{group}/{name}"] for group in groups] for name in names}, window=length)

    def windows(self, samples, numbers):
        return samples[numbers]

    def open_each(self, path, inner=None):
        file = h5.File(path)
        return h5.Each(file, [f"{name}/{inner}" for name in sorted(file.keys())]) if inner else h5.Each(file)

    def each(self, samples, numbers):
        return samples[numbers]

    def decoded(self, path, name):
        return self.open_decoded(path, name)[...]

    def open_decoded(self, path, name):
        return _new("Decoded")(h5.File(path, cache=CACHE, threads=self._threads)[name])

    def decoded_boxes(self, dataset, starts, size):
        return dataset.crops(starts, size)

    def matlab_table(self, path, name, names):
        table = _new("load_matlab")(path, name, threads=self._threads)
        return {name: table[name] for name in names}

    def open_sparse(self, path, name):
        return _new("SparseRows")(h5.File(path, cache=CACHE, threads=self._threads)[name])

    def dense_rows(self, matrix, rows):
        return matrix.read(rows, dtype="float32")

    def append(self, path, name, piece):
        with self._changed(path) as file:
            file[name].append(piece)
        return path

    def replace(self, path, name, rows, piece):
        with self._changed(path) as file:
            file[name][rows] = piece
        return path

    def add(self, path, arrays):
        with self._changed(path) as file:
            for name, array in arrays.items():
                file[name] = array
        return path

    def overwrite(self, path, numbers, arrays):
        with self._changed(path) as file:
            names = sorted(file.keys())
            for number, array in zip(numbers, arrays, strict=True):
                file[names[number]][...] = array
        return path

    def remove(self, path, numbers):
        with self._changed(path) as file:
            names = sorted(file.keys())
            for number in numbers:
                del file[names[number]]
        return path

    def describe(self, path, numbers, attributes):
        with self._changed(path) as file:
            names = sorted(file.keys())
            for number, some in zip(numbers, attributes, strict=True):
                file[names[number]].attrs.update(some)
        return path

    def _changed(self, path):
        _new("Decoded")  # as old as changes are
        return h5.File(path, "r+", threads=self._threads)

    def change(self, path, new, steps):
        shutil.copyfile(path, new)
        with h5.File(new, "r+", threads=self._threads) as file:
            changes.make(file, steps)
        return new

    def write(self, path, arrays, codec, chunks):
        how = {"compression": codec, "level": 4, "shuffle": True} if codec else {}
        with h5.Writer(path, threads=self._threads) as file:
            for name, array in arrays.items():
                if codec:
                    how["chunks"] = min(chunks, len(array))
                file.write(name, array, **how)
        return path

    def save(self, state, path):
        if not hasattr(h5, "save"):  # before it knew of models
            return self.write(path, state, None, None)
        h5.save(path, state)
        return path

    def load(self, saved):
        return h5.load(saved) if hasattr(h5, "load") else self.tree(saved, "")

    def one(self, saved, name):
        return self.array(saved, name)

    def fill(self, empty):
        model, saved = empty
        if hasattr(h5, "load_model"):
            h5.load_model(model, saved)
        else:
            model.load_state_dict(self.tree(saved, ""))
        return model.state_dict()

    def save_checkpoint(self, checkpoint, path):
        if not hasattr(h5, "save"):
            raise NotImplementedError
        return self.save(checkpoint, path)

    def load_checkpoint(self, saved):
        return h5.load(saved)

    def tied(self, state, path):
        if not hasattr(h5, "save"):
            raise NotImplementedError
        return super().tied(state, path)

    def save_module(self, model, path):
        h5.save_model(model, path)
        return path

    def empty_layers(self, source, keras):
        return models.layers(self.state(source)), keras

    def fill_from_keras(self, empty):
        model, keras = empty
        h5.load_keras(model, keras)
        return model.state_dict()


def _level(index):
    """What each row is called. An index with several levels has the names of each once, and which one a row has."""
    if not hasattr(index, "codes"):
        return index
    names = index.names
    return [names[i] for i in index.codes.tolist()] if isinstance(names, list) else names[index.codes.long()]


def _new(name):
    """A function of torchhdf5 that its first versions do not have."""
    if not hasattr(h5, name):
        raise NotImplementedError
    return getattr(h5, name)


def _shape(dataset):
    return None if dataset.shape is None else list(dataset.shape)


def _is_dataset(thing):
    return isinstance(thing, h5.Dataset)


def _named(dtype):
    if isinstance(dtype, dict):
        return {name: _named(one) for name, one in dtype.items()}
    return str(dtype).removeprefix("torch.")


def _points(value):
    if isinstance(value, list | tuple):
        return any(map(_points, value))
    if isinstance(value, dict):
        return any(map(_points, value.values()))
    return isinstance(value, h5.Reference)
