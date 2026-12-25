"""What a library for HDF5 can be asked, and what its answers have to be.

A dataset is named by its path without the slash at the beginning, "group/dataset". Numbers come in the type of the file
and in the byte order of the machine. The booleans of h5py and pandas, which are enumerations of FALSE and TRUE, are
truth values, and compounds of the numbers r and i are complex numbers. Nothing is scaled, also not what the conventions
of netCDF ask to scale. Text comes without the zeros or blanks that fill it up.
"""

from io_harness import reader


class Reader(reader.Reader):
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

    def pieces(self, dataset, ranges):
        """Ranges (start, stop) of a dataset with one axis, [array, ...]."""
        raise NotImplementedError

    # ---- writing ----

    def write(self, path, arrays, codec, chunks):
        """Write a new file with arrays, {name: array}, and return its path. `codec` is None, in which case they are
        written in one piece, or "gzip" with level 4 after a shuffle, in chunks of so many rows.
        """
        raise NotImplementedError
