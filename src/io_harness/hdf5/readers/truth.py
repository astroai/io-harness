"""The HDF5 library through h5py, read in the plainest way, so that nothing clever can go wrong."""

import hashlib
import shutil
import zipfile

import h5py
import matio
import numpy as np
import torch

from io_harness import server
from io_harness.arrays import native
from io_harness.hdf5 import models
from io_harness.hdf5.readers.h5py import Reader as H5py
from io_harness.hdf5.readers.h5py import datasets, plain
from io_harness.hdf5.readers.matio import column


class Reader(H5py):
    def open(self, path, name):
        with h5py.File(path) as file:
            return plain(file[name][()])

    def box(self, dataset, start, stop, step=None):
        return dataset[tuple(map(slice, start, stop, step or [None] * len(start)))]

    def boxes(self, dataset, starts, size):
        return np.stack([self.box(dataset, start, np.add(start, size)) for start in starts])

    def rows(self, dataset, rows):
        return dataset[rows]

    def some_lists(self, dataset, rows):
        return [dataset[row] for row in rows]

    def epoch_of_windows(self, path, groups, names, length, size, seed):
        pieces = []
        with h5py.File(path) as file:
            for group in groups:
                rows = {name: file[f"{group}/{name}"][()] for name in names}
                for start in range(len(rows[names[0]]) - length + 1):
                    pieces.append({name: some[start : start + length] for name, some in rows.items()})
        batches = [pieces[at : at + size] for at in range(0, len(pieces), size)]
        return [{name: np.stack([one[name] for one in batch]) for name in names} for batch in batches]

    def pieces(self, dataset, ranges):
        return [dataset[start:stop] for start, stop in ranges]

    def grow(self, path, name, pieces, chunks):
        with h5py.File(path, "w") as file:
            file[name] = np.concatenate(pieces)
        return path

    def follow(self, path, name):
        with h5py.File(path) as file:
            return [sorted(file[one]) for one in file[name][()]]

    def distant(self, url, ask, name, given):
        dataset = self.open(server.local(url), name)
        return dataset if ask == "array" else getattr(self, ask)(dataset, **given)

    def epoch(self, path, names, size, seed):
        with h5py.File(path) as file:
            columns = {name: native(file[name][()]) for name in names}
        n = len(columns[names[0]])
        return [{name: column[at : at + size] for name, column in columns.items()} for at in range(0, n, size)]

    def join(self, paths, name):
        return np.concatenate([self.array(path, name) for path in paths])

    joined = rows

    def open_windows(self, path, groups, names, length):
        with h5py.File(path) as file:
            found = {name: [file[f"{group}/{name}"][()] for group in groups] for name in names}
        return {
            name: np.concatenate(
                [np.stack([one[i : i + length] for i in range(len(one) - length + 1)]) for one in some]
            )
            for name, some in found.items()
        }

    def windows(self, samples, numbers):
        return {name: some[numbers] for name, some in samples.items()}

    def open_each(self, path, inner=None):
        with h5py.File(path) as file:
            return [(file[name][inner] if inner else file[name])[()] for name in sorted(file)]

    def each(self, samples, numbers):
        return [samples[number] for number in numbers]

    # ---- what files of other programs mean ----

    def decoded(self, path, name):
        with h5py.File(path) as file:
            dataset = file[name]
            about = {key: dataset.attrs[key][0] for key in ("scale_factor", "add_offset", "_FillValue")}
            numbers, about["type"] = native(dataset[()]), "i2"
            if dataset.attrs.get("_Unsigned") == b"true":
                numbers = numbers.astype("u2")
                about["_FillValue"] = about["_FillValue"].astype("u2")
            limits = [dataset.attrs.get(key, one) for key, one in (("valid_min", -np.inf), ("valid_max", np.inf))]
            least, most = np.ravel(dataset.attrs.get("valid_range", limits))
        found = numbers * about["scale_factor"].astype("f8") + about["add_offset"]
        found[(numbers == about["_FillValue"]) | (numbers < least) | (numbers > most)] = np.nan
        return found.astype("f4")

    open_decoded = decoded
    decoded_boxes = boxes

    def matlab_table(self, path, name, names):
        found = matio.load_from_mat(path, variable_names=[name])[name]
        return {name: column(found[name]) for name in names}

    def open_sparse(self, path, name):
        with h5py.File(path) as file:
            group = file[name]
            return [group[part][()] for part in ("indptr", "indices", "data")], (
                group.attrs["shape"][1] if "shape" in group.attrs else group["shape"][0]
            )

    def dense_rows(self, matrix, rows):
        (ends, inside, values), width = matrix
        found = np.zeros((len(rows), width), "f4")
        for i, row in enumerate(rows):
            for at in range(ends[row], ends[row + 1]):
                found[i, inside[at]] += values[at]
        return found

    # ---- models: the truth is what was there before anybody wrote it ----

    def state(self, path):
        return models.tensors(path)

    def save(self, state, path):
        torch.save(state, path)
        return path

    save_checkpoint = save

    def saved(self, source, place):
        return shutil.copyfile(source, place)

    empty = saved_checkpoint = saved

    def there_and_back(self, state, path):
        return models.tied(state).state_dict()

    def empty_layers(self, source, keras):
        return source

    def fill_from_keras(self, empty):
        found = models.tensors(empty)
        return {name: tensor for name, tensor in found.items() if name.endswith(("weight", "bias"))}  # no buffers

    def load(self, saved):
        """The weights in any of the formats that the readers write."""
        if h5py.is_hdf5(saved):
            with h5py.File(saved) as file:
                kinds = {name: data.id.get_type() for name, data in datasets(file)}
            return {name: _brain(array, kinds[name]) for name, array in self.tree(saved, "").items()}
        return torch.load(saved, weights_only=True) if zipfile.is_zipfile(saved) else models.tensors(saved)

    fill = load

    def largest(self, saved):
        return {name: torch.as_tensor(tensor).max() for name, tensor in self.load(saved).items()}

    def one(self, saved, name):
        return self.load(saved)[name]

    def checkpoint(self, path):
        return models.checkpoint(models.tensors(path))

    def load_checkpoint(self, saved):
        return self.checkpoint(saved)

    def tied(self, state, path):
        return True

    def tensors(self, path):
        """What is known of the tensors in a checkpoint without knowing how the format nests them: type, shape and hash
        of each that is not tiny. Integers may be a list that the format keeps as an array.
        """
        return sorted(_known(one) for one in _leaves(self.load(path)) if one.size > 100 and one.dtype != "i8")


def _brain(array, kind):
    """An array as what it is in the file. h5py has no name for bfloat16 and makes float32 of it, with nothing lost."""
    if array.dtype != "f4" or kind.get_size() != 2:
        return array
    return torch.from_numpy(array).bfloat16()


def _leaves(thing):
    if isinstance(thing, dict | list | tuple):
        for one in thing.values() if isinstance(thing, dict) else thing:
            yield from _leaves(one)
    elif isinstance(thing, torch.Tensor | np.ndarray):
        yield np.asarray(thing)


def _known(array):
    return f"{array.dtype} {array.shape} {hashlib.sha256(array.tobytes()).hexdigest()}"
