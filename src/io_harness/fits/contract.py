"""What a FITS reader can be asked, and what the answer has to be. HDUs, rows and pixels are counted from 0.

Arrays may come as tensors, as arrays of NumPy or JAX, or as Arrow data, in memory that the caller owns. A reader leaves
out what its library cannot do.

Pixels have the type that CFITSIO calls equivalent: that of the file, or the unsigned one that BZERO makes of it, or
float32 (8 and 16 bits) and float64 (32 and 64 bits) after other scaling. Scaling is done in float64, and then
rounded once. Missing pixels are NaN.
"""

import numpy as np

from io_harness import reader

NO_VALUE = ("COMMENT", "HISTORY", "CONTINUE", "", None)


class OneByOne:
    """An epoch with a library that has nothing for it: read the images one by one, and put them together."""

    def open_training(self, paths, hdu, size):
        return [(paths[at : at + size], hdu) for at in range(0, len(paths), size)]

    def epoch(self, training):
        return [np.stack([self.image(path, hdu) for path in paths]) for paths, hdu in training]


class Reader(reader.Reader):
    def finish(self, ask, answer):
        """Methods for headers may return all cards as pairs, as the libraries give them."""
        if ask == "distant":
            return self.finish(*answer)
        if ask in ("headers", "all_headers"):
            return [self.finish("header", header) for header in answer]
        return [list(card) for card in answer if card[0] not in NO_VALUE] if ask == "header" else answer

    def read(self, path, hdu):
        """What is in an HDU, by the one call that is there for everything: an image, or a table with all columns. Text
        may keep its blanks. The table has no vectors of bytes, because they could be taken for text.
        """
        raise NotImplementedError

    # ---- images ----

    def image(self, path, hdu):
        """The whole image."""
        raise NotImplementedError

    def images(self, paths, hdu):
        """The images of many files, as a list."""
        raise NotImplementedError

    def cutouts(self, path, hdu, corners, size):
        """Open the file and read boxes of `size` x `size`, whose lowest pixels are `corners`, as [n, size, size]."""
        raise NotImplementedError

    def cutout_from(self, paths, hdu, corners, size):
        """One box from each file, which is opened for that, as a list of [size, size]."""
        raise NotImplementedError

    def open_image(self, path, hdu):
        """An open image for the next two."""
        raise NotImplementedError

    def cutout_of(self, image, corners, size):
        """One box after the other from an open image, each with a call of its own, as a list of [size, size]."""
        raise NotImplementedError

    def cutouts_of(self, image, corners, size):
        """All boxes at once, as [n, size, size]."""
        raise NotImplementedError

    def open_training(self, paths, hdu, size):
        """What gives the images of many files in batches of `size`, without other processes, for the next one."""
        raise NotImplementedError

    def epoch(self, training):
        """All images once and in their order, as a list of batches [size, height, width]."""
        raise NotImplementedError

    # ---- files that are on a server ----

    def distant(self, url, ask, given):
        """The answer to another question, `ask` with the arguments `given`, about a file at http:// or s3://. Nothing
        of it has been read before. This returns `ask` as well, (ask, answer).
        """
        raise NotImplementedError

    # ---- headers ----

    def header(self, path, hdu):
        """[[keyword, value], ...] of all cards with a value, in their order. Numbers are int or float, as written."""
        raise NotImplementedError

    def headers(self, paths, hdu):
        """The same for many files, as a list."""
        raise NotImplementedError

    def all_headers(self, path):
        """The same for all HDUs of one file, as a list."""
        raise NotImplementedError

    def values(self, paths, hdu, keywords):
        """For each file the values of some keywords, as a list of lists."""
        raise NotImplementedError

    def count(self, path):
        """How many HDUs there are."""
        raise NotImplementedError

    def shape(self, path, hdu):
        """The lengths of the axes of an image as a list, the longest step in memory first."""
        raise NotImplementedError

    def verify(self, path, hdu):
        """Whether both checksums of an HDU are there and right."""
        raise NotImplementedError

    # ---- tables ----

    def columns(self, path, hdu, names):
        """Columns with numbers or truth values as arrays, {name: [rows, ...]}, scaled as pixels are."""
        raise NotImplementedError

    def table(self, path, hdu):
        """The whole table with all columns: numbers, truth values, bits, and text without the blanks at its end.
        Integers that are missing (TNULL) are marked, as nulls of Arrow or in a masked array.
        """
        raise NotImplementedError

    def rows(self, path, hdu, names, rows):
        """Columns with numbers of some rows, in the order of `rows`, {name: [len(rows), ...]}."""
        raise NotImplementedError

    def slice(self, path, hdu, names, start, stop):
        """Columns with numbers of neighbouring rows."""
        raise NotImplementedError

    def where(self, path, hdu, names, column, least):
        """Columns with numbers of those rows in which `column` is greater than `least`."""
        raise NotImplementedError

    def batches(self, path, hdu, names, size):
        """Columns with numbers of a whole table, `size` rows at a time, as a list of {name: [size, ...]}."""
        raise NotImplementedError

    # The same for tables whose columns are compressed, as "fpack -table" makes them.

    def packed_columns(self, path, hdu, names):
        raise NotImplementedError

    def packed_table(self, path, hdu):
        raise NotImplementedError

    def packed_slice(self, path, hdu, names, start, stop):
        raise NotImplementedError

    def packed_rows(self, path, hdu, names, rows):
        raise NotImplementedError

    def ragged(self, path, hdu, name):
        """A column whose rows are arrays of different lengths, as a list of arrays or as an Arrow list."""
        raise NotImplementedError

    def ragged_arrays(self, path, hdu, name):
        """The same as a list with an array for every row, in the caller's kind of array."""
        raise NotImplementedError

    # ---- writing. All return the path. ----

    def write_image(self, path, pixels, codec):
        """A new file with one image, plain in HDU 0, or with a codec such as "RICE_1" in HDU 1. If the path ends with
        ".gz", the whole file is a gzip stream. Codecs lose nothing,
        except that RICE_1 and HCOMPRESS_1 store floats in steps of a quarter of the noise, as CFITSIO does.
        """
        raise NotImplementedError

    def write_images(self, paths, pixels):
        """The same small image in many new files, each complete under its name."""
        raise NotImplementedError

    def write_table(self, path, columns):
        """A new file with a table of these columns in HDU 1."""
        raise NotImplementedError

    def write_lists(self, path, columns):
        """The same from columns that are lists of Python, with numbers or texts."""
        raise NotImplementedError

    def write_batches(self, path, batches):
        """The same where the rows come in batches, a list of what `write_table` gets, without joining them first."""
        raise NotImplementedError

    def write_ragged(self, path, columns):
        """The same where a column has rows of different lengths: a list with an array for each of them."""
        raise NotImplementedError

    def write_arrow(self, path, columns):
        """The same where that column is an array of Arrow."""
        raise NotImplementedError

    def set_values(self, path, hdu, values):
        """Change or add keywords in a file."""
        raise NotImplementedError

    def append(self, path, hdu, columns):
        """Add rows at the end of a table."""
        raise NotImplementedError

    def append_ragged(self, path, hdu, columns):
        """The same for a table as `write_ragged` makes it."""
        raise NotImplementedError

    def replace_column(self, path, hdu, name, values):
        """Give a column new values."""
        raise NotImplementedError

    def delete_rows(self, path, hdu, start, stop):
        """Take neighbouring rows out of a table."""
        raise NotImplementedError

    def write_box(self, path, hdu, corner, pixels):
        """Replace the pixels of a box in an image. `corner` holds its lowest pixels (y, x)."""
        raise NotImplementedError

    def insert_image(self, path, hdu, pixels):
        """Add an image before HDU `hdu`."""
        raise NotImplementedError

    def replace_image(self, path, hdu, pixels):
        """Put an image of another shape in the place of one."""
        raise NotImplementedError

    def delete_hdu(self, path, hdu):
        """Take an HDU out of a file."""
        raise NotImplementedError

    def add_checksums(self, path, hdu):
        """Write both checksums of an HDU."""
        raise NotImplementedError

    def update_rows(self, path, hdu, start, columns):
        """Give the rows of a table from `start` on new values."""
        raise NotImplementedError

    def insert_rows(self, path, hdu, start, columns):
        """Add rows before row `start`."""
        raise NotImplementedError

    def insert_column(self, path, hdu, name, values):
        """Add a column behind the others."""
        raise NotImplementedError

    def drop_column(self, path, hdu, name):
        """Take a column out of a table."""
        raise NotImplementedError
