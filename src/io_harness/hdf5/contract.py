"""What a library for HDF5 can be asked, and what its answers have to be.

A dataset is named by its path without the slash at the beginning, "group/dataset". Numbers come in the type of the file
and in the byte order of the machine. The booleans of h5py and pandas, which are enumerations of FALSE and TRUE, are
truth values, and compounds of the numbers r and i, re and im, or real and imag are complex numbers. Nothing is scaled,
also not what the conventions of netCDF ask to scale. Only the questions about what files of other programs mean want
more. Text comes without the zeros or blanks that fill it up.
"""

import hashlib

import numpy as np

from io_harness import reader

IN_STEPS = (  # several requests, between which a file may change
    "each",
    "epoch",
    "epoch_of_windows",
    "attributes",
    "tree",
    "frame",
)


class Reader(reader.Reader):
    def finish(self, ask, answer):
        """An epoch may come in any order, but every row has to be there, with what belongs to it."""
        if not ask.startswith("epoch"):
            return super().finish(ask, answer)
        found = []
        for batch in answer:
            columns = [np.asarray(batch[name]) for name in sorted(batch)]
            for row in zip(*columns, strict=True):
                found.append(hashlib.sha256(b"".join(one.tobytes() for one in row)).hexdigest())
        return {"sizes": [len(next(iter(batch.values()))) for batch in answer], "rows": sorted(found)}

    # ---- what is in a file ----

    def about(self, path):
        """All datasets, {name: [shape, type]}, in the order of the alphabet. The types are those of NumPy, for example
        "float32", or "text", "reference", "list" for arrays of different lengths, and a dictionary for compounds. A
        field with several numbers has their type. The shape of a dataset without a value is None. What has several
        names comes under the first of them.
        """
        raise NotImplementedError

    def attributes(self, path):
        """The attributes of the file, which has the name "", of all groups and of all datasets, {name: {key: value}}.
        The values are numbers, truth values, strings, and lists of them. Those that point to objects are left out.
        """
        raise NotImplementedError

    # ---- whole datasets ----

    def array(self, path, name):
        """All numbers of a dataset."""
        raise NotImplementedError

    def tree(self, path, group):
        """All numbers in all datasets in a group and in the groups inside of it, {name in the file: array}, in the
        order of the alphabet. The group "" is the whole file. Datasets of anything else are left out, also compounds.
        """
        raise NotImplementedError

    def texts(self, path, name):
        """All of a dataset of text, as strings, in as many lists as there are axes."""
        raise NotImplementedError

    def fields(self, path, name, names):
        """Some fields of a dataset with one axis of compounds, {name: array}."""
        raise NotImplementedError

    def lists(self, path, name, field=None):
        """All of a dataset whose items are arrays of different lengths, or of one such field of compounds, as a list of
        arrays.
        """
        raise NotImplementedError

    def frame(self, path, key):
        """A table of pandas in its fixed format, whose columns are all numbers of one type: the names of the columns,
        the levels of the index as one array for each, and the numbers, {"columns", "index", "values"}.
        """
        raise NotImplementedError

    # ---- parts of datasets ----

    def open(self, path, name):
        """The dataset, ready for many reads. What it is stays with the library."""
        raise NotImplementedError

    def box(self, dataset, start, stop, step=None):
        """The items from `start` to before `stop` on each axis, or every `step`-th of them."""
        raise NotImplementedError

    def boxes(self, dataset, starts, size):
        """Several boxes of the same size, [len(starts), *size]."""
        raise NotImplementedError

    def rows(self, dataset, rows):
        """Items of the first axis, in the order of `rows`, in which one can be there twice, [len(rows), ...]."""
        raise NotImplementedError

    def some_lists(self, dataset, rows):
        """Some items of a dataset as `lists` has them, in the order of `rows`, as a list of arrays."""
        raise NotImplementedError

    def pieces(self, dataset, ranges):
        """Ranges (start, stop) of a dataset with one axis, [array, ...]."""
        raise NotImplementedError

    # ---- writing ----

    def write(self, path, arrays, codec, chunks):
        """Write a new file with arrays, {name: array}, and return its path. `codec` is None, in which case they are
        written in one piece, or "gzip" with level 4 after a shuffle, in chunks of so many rows.
        """
        raise NotImplementedError

    def grow(self, path, name, pieces, chunks):
        """Write a new file whose only dataset becomes longer with every one of `pieces`, as a recording does, in chunks
        of so many rows and without compression. Return the path.
        """
        raise NotImplementedError

    def change(self, path, new, steps):
        """Copy the file to a new path, make some changes there, which changes.py explains, and return that path."""
        raise NotImplementedError

    def follow(self, path, name):
        """What is in the group that each reference in a dataset points to, as a list of sorted names."""
        raise NotImplementedError

    def distant(self, url, ask, name, given):
        """The answer to `ask`, one of the methods for an open dataset or `array`, for the dataset `name` of a file at
        http:// or s3://. Nothing of it has been read before.
        """
        raise NotImplementedError

    # ---- training ----

    def epoch(self, path, names, size, seed):
        """All rows of some datasets once, in batches [{name: [size, ...]}, ...] that belong together, in an order for
        this seed. It may be less random than by chance: rows that are packed together may come close to each other.
        """
        raise NotImplementedError

    def epoch_of_windows(self, path, groups, names, length, size, seed):
        """The same for all pieces of `length` neighbouring rows of the datasets GROUP/NAME, each from one group."""
        raise NotImplementedError

    def join(self, paths, name):
        """An open dataset for the next one, whose rows are those of this dataset in many files."""
        raise NotImplementedError

    def joined(self, dataset, rows):
        """Some of these rows, in the order of `rows`."""
        raise NotImplementedError

    def open_windows(self, path, groups, names, length):
        """For the next one: all pieces of `length` neighbouring rows of the datasets GROUP/NAME, where the first one of
        each group follows the last one of the group before it.
        """
        raise NotImplementedError

    def windows(self, samples, numbers):
        """Some of these pieces, {name: [len(numbers), length, ...]}."""
        raise NotImplementedError

    def open_each(self, path, inner=None):
        """For the next one: a file in which every dataset is a sample, in the order of their names. Or every group is
        one, with its dataset `inner`.
        """
        raise NotImplementedError

    def each(self, samples, numbers):
        """Some of these datasets, as a list."""
        raise NotImplementedError

    # ---- what files of other programs mean ----

    def decoded(self, path, name):
        """What the numbers of a dataset of netCDF stand for, with their scale and offset, and NaN where there is
        nothing. For whole numbers of two bytes with a scale of float32 that is float32.
        """
        raise NotImplementedError

    def open_decoded(self, path, name):
        """Whatever the library wants to keep for the next one."""
        raise NotImplementedError

    def decoded_boxes(self, dataset, starts, size):
        """Boxes of such a dataset, one array [box, ...]."""
        raise NotImplementedError

    def matlab_table(self, path, name, names):
        """Some columns of a table of MATLAB, {name: column}. A column of numbers is an array with one axis, one of
        texts a list, and one of cells a list of arrays, which have two axes as everything in MATLAB.
        """
        raise NotImplementedError

    def open_sparse(self, path, name):
        """For the next one: a matrix with a row for each cell, stored by rows without the zeros, as AnnData or 10x
        Genomics do it.
        """
        raise NotImplementedError

    def dense_rows(self, matrix, rows):
        """Some of its rows as float32, with all zeros."""
        raise NotImplementedError

    # ---- changes in a file that is there. All of them return its path ----

    def append(self, path, name, piece):
        """Put rows behind those of a dataset."""
        raise NotImplementedError

    def replace(self, path, name, rows, piece):
        """Write other numbers into some rows. Their places ascend."""
        raise NotImplementedError

    def add(self, path, arrays):
        """Write new datasets, {name: array}."""
        raise NotImplementedError

    def overwrite(self, path, numbers, arrays):
        """Write other numbers into some of the datasets of a file. These are their places in the alphabet, from 0."""
        raise NotImplementedError

    def remove(self, path, numbers):
        """Delete some of the datasets, which are named in the same way."""
        raise NotImplementedError

    def describe(self, path, numbers, attributes):
        """Write attributes of some of the datasets, a dictionary for each."""
        raise NotImplementedError

    # ---- models of PyTorch, for which torch.save and safetensors have formats of their own ----

    def state(self, path):
        """The weights of a model from a file of safetensors, {name: tensor}, as the library takes them. The harness
        asks for them before the clock starts, like all that is `opened` for a question.
        """
        raise NotImplementedError

    def save(self, state, path):
        """Write such weights into a new file, in the format that the library has for them, and return its path."""
        raise NotImplementedError

    def saved(self, source, place):
        """The path of a file with the weights in `source`, which the library itself has written to `place`."""
        raise NotImplementedError

    def load(self, saved):
        """All weights, {name: tensor}."""
        raise NotImplementedError

    def largest(self, saved):
        """The largest number in each of the tensors, {name: number}. A library that only maps the file into memory has
        not read anything after `load`, and with this it has to.
        """
        raise NotImplementedError

    def one(self, saved, name):
        """One of the tensors, in memory of its own."""
        raise NotImplementedError

    def empty(self, source, place):
        """(a model without its weights, the path of a file with them)"""
        raise NotImplementedError

    def fill(self, empty):
        """Read the weights right into the model that is there, and return its state_dict."""
        raise NotImplementedError

    def checkpoint(self, path):
        """What a training keeps, made from the weights in a file: nested dictionaries and lists of tensors, numbers,
        texts and None. models.py has it.
        """
        raise NotImplementedError

    def save_checkpoint(self, checkpoint, path):
        """Write that into a new file, and return its path."""
        raise NotImplementedError

    def saved_checkpoint(self, source, place):
        """The path of a file with the checkpoint for the weights in `source`, written to `place` by the library."""
        raise NotImplementedError

    def load_checkpoint(self, saved):
        """All of it as it was."""
        raise NotImplementedError

    def tied(self, state, path):
        """Save the weights with one tensor under two names, load them, and say whether the two still share memory."""
        raise NotImplementedError

    def there_and_back(self, state, path):
        """Save a model of PyTorch, in which the first weight has a second name, with the function for models, load it
        into another one, and return the state_dict of that.
        """
        raise NotImplementedError

    def empty_layers(self, source, keras):
        """(a model with layers of PyTorch, without weights, for the shapes in `source`, a file of Keras with them)"""
        raise NotImplementedError

    def fill_from_keras(self, empty):
        """Read weights that Keras has stored into a model of PyTorch, turned as its layers want them, and return its
        state_dict.
        """
        raise NotImplementedError
