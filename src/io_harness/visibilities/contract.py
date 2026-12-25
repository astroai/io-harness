"""What a library for visibilities can be asked, and what its answers have to be.

An observation has parts, which are numbered from 0. The rows of a part have the same frequencies and polarizations: a
part of a Measurement Set of version 2 is one DATA_DESC_ID, one of version 4 is one of its members, where every time has
a row for every baseline, and the other formats have one part. A row is one pair of antennas at one time.

The quantities, in the convention of CASA whatever the format does:

vis        complex64  [rows, channels, polarizations]  the first kind of data that the file has
flags      bool       the same shape                   true means do not use. FLAG_ROW flags all of its row
weights    float32    the same shape                   one for each channel, or that of the row repeated
uvw        float64    [rows, 3]                        in metres, from the first antenna to the second
"""

from io_harness import reader


class Reader(reader.Reader):
    def about(self, path):
        """{"antennas": [name, ...], "parts": [{"rows": n, "frequencies": array, "polarizations": [name, ...]}, ...]}"""
        raise NotImplementedError

    def read(self, path, part, quantities):
        """All rows of a part, {quantity: array}."""
        raise NotImplementedError

    def channels(self, path, part, start, stop):
        """The visibilities of all rows in the channels from `start` to before `stop`."""
        raise NotImplementedError

    def open(self, path, part):
        """A part, ready for many reads. What it is stays with the library."""
        raise NotImplementedError

    def block(self, part, start, stop):
        """All four quantities of neighbouring rows, {quantity: array}."""
        raise NotImplementedError

    def rows(self, part, rows):
        """All four quantities of some rows, in the order of `rows`, {quantity: array}."""
        raise NotImplementedError
