"""torchhdf5, which reads HDF5 in Rust, straight into tensors of PyTorch."""

import torch  # noqa: F401  # torchhdf5 imports it for the first tensor, which would count as time and memory of that
import torchhdf5 as h5

from io_harness.hdf5 import contract, models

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
        things = [("", file), *file.walk()]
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
        table = h5.File(path)[key]
        levels = range(table.attrs["axis1_nlevels"])
        return {
            "columns": table["axis0"][...],
            "index": [_level(table[f"axis1_level{i}"][...], table[f"axis1_label{i}"][...]) for i in levels],
            "values": table["block0_values"].read(threads=self._threads),
        }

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


def _level(values, places):
    """The value of an index in each row. Texts are a list."""
    return [values[i] for i in places.tolist()] if isinstance(values, list) else values[places.long()]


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
