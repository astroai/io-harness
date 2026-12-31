"""What a library for Zarr can be asked, and what its answers have to be.

A store is a folder with a group. An array in it is named by its path without the slash at the beginning, "group/array".
Numbers come in the type of the file and in the byte order of the machine. Nothing is scaled or masked. Days, times and
durations are whole numbers of 64 bits, in the unit of the file. A chunk without a file has the fill value.
"""

from io_harness import reader


class Reader(reader.Reader):
    # ---- what is in a store ----

    def about(self, path):
        """All arrays in all groups, {name: [shape, type, shape of a chunk]}, in the order of the alphabet. The types
        are those of NumPy, for example "float32", or "text". In a shard, a chunk is what is compressed on its own.
        """
        raise NotImplementedError

    def attributes(self, path):
        """The attributes of the store, which has the name "", of all groups and of all arrays, {name: {key: value}}, in
        the order of the alphabet.
        """
        raise NotImplementedError

    # ---- whole arrays, and parts of them, from a store that nobody has open ----

    def array(self, path, name):
        """All numbers of an array. Nothing of it may be left in memory from an earlier call."""
        raise NotImplementedError

    def texts(self, path, name):
        """All of an array of texts, as strings, in as many lists as there are axes."""
        raise NotImplementedError

    def part(self, path, name, start, stop):
        """The numbers from `start` to before `stop` on each axis, on the same terms as `array`."""
        raise NotImplementedError

    def together(self, path, names, rows):
        """The same items of the first axis of several arrays, {name: array}, also on these terms."""
        raise NotImplementedError

    # ---- parts of an open array ----

    def open(self, path, name, keep):
        """The array, ready for many reads. The library may keep `keep` bytes of unpacked chunks from one read for the
        next, if it can do that. What it returns stays with the library.
        """
        raise NotImplementedError

    def box(self, array, start, stop, step=None):
        """The numbers from `start` to before `stop` on each axis, or every `step`-th of them."""
        raise NotImplementedError

    def boxes(self, array, starts, size):
        """Several boxes of the same size, [len(starts), *size]."""
        raise NotImplementedError

    def rows(self, array, rows):
        """Items of the first axis, in the order of `rows`, in which one can be there twice, [len(rows), ...]."""
        raise NotImplementedError

    def points(self, array, places):
        """Single numbers, [len(places)]. A place has an index for each axis."""
        raise NotImplementedError

    def epoch(self, path, name, batches, keep):
        """The items of the first axis for each list in `batches`, [array, ...]. The array is opened for it, and `keep`
        is that of `open`.
        """
        raise NotImplementedError

    def distant(self, url, name, ask, given):
        """The answer to `ask`, one of the methods for an open array or `array`, for the array `name` of a store at
        http:// or s3://. Nothing of it has been read before.
        """
        raise NotImplementedError

    # ---- writing ----

    def write(self, path, arrays, chunks, shards, codec):
        """Write a new store of version 3 with arrays, {name: array}, and return its path. `codec` is None, "zstd" with
        level 3, or "blosc" with LZ4, level 5 and shuffled bytes. `shards` is None or the shape of a shard.
        """
        raise NotImplementedError

    def update(self, path, name, start, numbers):
        """Write numbers over a part of an array that is there, from `start` on, and return the path."""
        raise NotImplementedError

    def rewrite(self, path, new, name, version, how, start, stop, more):
        """Copy the array `name` with its attributes, names of axes and fill value into the group "deep" of a new store
        of this version of the format, under the name "copy", and return its path. `how` has the keys "chunks", "shards"
        and "codecs", of which the last has them as the files do, and "order", which is None for version 3.

        Then write the first numbers of the copy over the part from `start` to `stop` of it as well. After that, append
        `more` items to the first axis, which are the first ones of the array.
        """
        raise NotImplementedError
