"""What a library for ASDF can be asked, and what its answers have to be.

What a file has is named by its path in the tree, "roman/meta/exposure/type", where an item of a list has its number.
Arrays come in the type of the file and in the byte order of the machine. Nothing is masked, and what a tag means, such
as a time or a change of coordinates, is not made of it: such an object is the dictionary, list or text of the file.
"""

from io_harness import reader

OPENED = ("box", "boxes", "rows")  # the methods for arrays of an open file


class Reader(reader.Reader):
    # ---- what is in a file ----

    def about(self, path):
        """All arrays, {path: [shape, type, compression]}, in the order of the alphabet. The types are those of NumPy,
        for example "float32", or "text", or "records". The compression is that of the file, for example "lz4", or None.
        """
        raise NotImplementedError

    def tree(self, path):
        """All that the file says, as dictionaries, lists, texts and numbers. In the place of an array is None, and days
        and times are texts as those of `isoformat`.
        """
        raise NotImplementedError

    def tags(self, path):
        """What the objects are, {path: tag}, in the order of the alphabet, for all but the arrays, as in
        "tag:stsci.edu:asdf/time/time-1.4.0".
        """
        raise NotImplementedError

    def values(self, path, names):
        """A few values from the tree, {name: value}, as a program looks at them that chooses files."""
        raise NotImplementedError

    # ---- whole arrays, and parts of them, from a file that nobody has open ----

    def arrays(self, path, names):
        """All numbers of some arrays, {name: array}. Nothing may be left in memory from an earlier call."""
        raise NotImplementedError

    def everything(self, path):
        """All arrays of a file, on the same terms. Texts are lists, and records are {column: array}."""
        raise NotImplementedError

    def texts(self, path, name):
        """All of an array of texts, as strings, in as many lists as there are axes."""
        raise NotImplementedError

    def records(self, path, name):
        """An array whose items have fields, {column: array}, where texts are lists."""
        raise NotImplementedError

    def mask(self, path, name):
        """Where the mask of the file says that an array has no value, as an array of True and False."""
        raise NotImplementedError

    def part(self, path, name, start, stop):
        """The numbers from `start` to before `stop` on each axis, on the same terms as `arrays`."""
        raise NotImplementedError

    # ---- parts of open arrays ----

    def open(self, path, names, keep):
        """Some arrays of the same shape, ready for many reads. The library may keep `keep` bytes of unpacked data from
        one read for the next. If it can only keep all or nothing, then 0 is nothing. What it returns stays with the
        library.
        """
        raise NotImplementedError

    def box(self, arrays, start, stop, step=None):
        """The numbers from `start` to before `stop` on each axis, or every `step`-th of them, {name: array}."""
        raise NotImplementedError

    def boxes(self, arrays, starts, size):
        """Several boxes of the same size, {name: array}, each with the shape [len(starts), *size]."""
        raise NotImplementedError

    def rows(self, arrays, rows):
        """Items of the first axis, in the order of `rows`, in which one can be there twice, {name: array}."""
        raise NotImplementedError

    def epoch(self, path, names, batches, size, keep):
        """`boxes` for each list of starts in `batches`, [{name: array}, ...]. The file is opened for it, and `keep` is
        that of `open`.
        """
        raise NotImplementedError

    def distant(self, url, ask, given):
        """The answer to `ask`, one of the methods, for a file at http:// or s3://. For a method for open arrays,
        `given` has the names of them as well. Nothing of the file has been read before.
        """
        raise NotImplementedError

    # ---- writing ----

    def write(self, path, tree, codec):
        """Write a new file with a tree of dictionaries, texts, numbers and arrays, and return its path. `codec` is that
        of all arrays, "lz4", "zlib" or None.
        """
        raise NotImplementedError

    def rewrite(self, path, new, codec, is_inline):
        """Write all that a file has to a new one, and return the path of it. `codec` is that of all arrays, None for
        none, and "input" for what each of them had. `is_inline` puts all arrays into the tree, as texts.
        """
        raise NotImplementedError
