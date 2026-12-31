"""What a library for visibilities can be asked, and what its answers have to be.

An observation has parts, which are numbered from 0. The rows of a part have the same frequencies and polarizations: a
part of a Measurement Set of version 2 is one DATA_DESC_ID, one of version 4 is one of its members, where every time has
a row for every baseline, and one of UVFITS is a band (IF). UVH5 has one part. A row is one pair of antennas at one
time.

The quantities, in the convention of CASA whatever the format does:

vis        complex64  [rows, channels, polarizations]  the first kind of data that the file has. Spectra of single
                                                       dishes are float32, and a row is one antenna at one time
flags      bool       the same shape                   true means do not use. FLAG_ROW flags all of its row
weights    float32    the same shape                   one for each channel, or that of the row repeated. So are those
                                                       that a program for images wrote for all polarizations together
uvw        float64    [rows, 3]                        in metres, from the first antenna to the second. Single dishes
                                                       have none, and are not asked for it
"""

from io_harness import reader


class Reader(reader.Reader):
    def finish(self, ask, answer):
        return self.finish(*answer) if ask == "distant" else super().finish(ask, answer)

    def about(self, path):
        """{"antennas": [name, ...], "parts": [{"rows": n, "frequencies": array, "polarizations": [name, ...]}, ...]}.

        Antennas come in the order of their table in version 2, and sorted in version 4.
        """
        raise NotImplementedError

    def read(self, path, part, quantities):
        """All rows of a part, {quantity: array}."""
        raise NotImplementedError

    def pairs(self, path, part):
        """Whose rows they are, {"time": seconds since the Modified Julian Day 0, "antenna1": [name, ...], "antenna2":
        [name, ...]}. For single dishes both are the antenna. The names are those that the format has for them.
        """
        raise NotImplementedError

    def kinds(self, path, part):
        """The names of the data in a part, sorted: columns such as CORRECTED_DATA in version 2, data groups in 4."""
        raise NotImplementedError

    def kind(self, path, part, name, quantities):
        """The same as `read` for one of these."""
        raise NotImplementedError

    def beside(self, path, part, name):
        """A dataset beside the visibilities in version 4, such as "weather_xds", {name: array or texts}. Times stay as
        they are in the file.
        """
        raise NotImplementedError

    def directions(self, path, part):
        """The two angles in radians to where each row looks, float64 [rows, 2], in the frame of the file: the centre of
        phases of its field, or where the field is at that time if the file says so.
        """
        raise NotImplementedError

    def distant(self, url, ask, given):
        """The answer to another question, `ask` with the arguments `given`, about files at http:// or s3://. Nothing of
        them has been read before. This returns `ask` as well, (ask, answer).
        """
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

    # ---- writing ----

    def rewrite(self, path, new, ending, part):
        """Write one part as an observation of its own, and return the path of it: a file in the new folder `new` whose
        name has this ending, ".ms", ".zarr", ".uvh5" or ".uvfits", which says in which format. It has the first kind of
        data that the part has.
        """
        raise NotImplementedError
