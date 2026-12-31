"""The formats as their descriptions have them, in a few lines of NumPy, with astropy for the headers of PSRFITS.

SIGPROC puts the first of several numbers in a byte into its lowest bits, and PSRFITS into its highest.
"""

import re
from pathlib import Path

import numpy as np
from astropy.io import fits

from io_harness import server
from io_harness.arrays import native
from io_harness.pulsar import contract, sigproc, voltages

NUMBERS = {8: "u1", 16: "<u2", 32: "<f4"}
KINDS = {"L": "S1", "A": "S1", "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}
DELAY = 4148.808  # seconds at 1 MHz for a dispersion measure of 1


class Reader(contract.Reader):
    libraries = ("astropy", "numpy")

    def about(self, path):
        if one := plain(path):
            return one.about()
        if sigproc.is_one(path):
            header, start = sigproc.header(path)
            across = header["nchans"] * header.get("nifs", 1) * header["nbits"] // 8
            n = (Path(path).stat().st_size - start) // across
            return {
                "shape": [n, header.get("nifs", 1), header["nchans"]],
                "bits": header["nbits"],
                "step": header["tsamp"],
                "frequencies": header["fch1"] + header["foff"] * np.arange(header["nchans"]),
            }
        table = Table(path)
        rows, *shape = table.shape
        return {
            "shape": [table.samples, *shape[1:]] if table.is_search else [rows, *shape],
            "bits": table.bits,
            "step": table.step if table.is_search else None,
            "frequencies": table.rows["DAT_FREQ"][0].astype("f8"),
        }

    def begin(self, path):
        if one := plain(path):
            return one.begin
        if sigproc.is_one(path):
            return _date(sigproc.header(path)[0].get("tstart"))
        table = Table(path)
        if "STT_IMJD" not in table.first:
            return None
        before = 0
        if table.is_search:
            before = float(_number(table.header.get("NSUBOFFS")) * table.shape[1] * table.step)
        seconds = _number(table.first.get("STT_SMJD")) + _number(table.first.get("STT_OFFS"))
        return voltages.moment(table.first["STT_IMJD"], seconds + before)

    def samples(self, path):
        if one := plain(path):
            return native(one.window(0, one.shape[0]))
        if sigproc.is_one(path):
            return self.window(path, 0, None)
        table = Table(path)
        found = table.numbers()
        return native(found.reshape(-1, *found.shape[2:])[: table.samples] if table.is_search else found)

    def window(self, path, start, n):
        if one := plain(path):
            return native(one.window(start, n))
        if not sigproc.is_one(path):
            table = Table(path)
            return native(table.window(start, n, table.numbers))
        header, begin = sigproc.header(path)
        shape = header.get("nifs", 1), header["nchans"]
        across = shape[0] * shape[1] * header["nbits"] // 8
        content = np.memmap(path, "u1", "r", begin)
        content = content[start * across : None if n is None else (start + n) * across]
        content = content[: len(content) // across * across]
        if header["nbits"] < 8:
            found = np.unpackbits(content, bitorder="little").reshape(-1, header["nbits"])
            found = found @ (1 << np.arange(header["nbits"], dtype="u1"))
        else:
            found = content.view("i1" if header.get("signed") else NUMBERS[header["nbits"]])
        return native(found.reshape(-1, *shape))

    def scaled(self, path, start, n, weighted):
        if one := plain(path):
            return one.scaled(start, n)
        if sigproc.is_one(path):
            return self.window(path, start, n).astype("f4")
        table = Table(path)
        return table.window(start, n, lambda first, last: table.scaled(first, last, weighted)).astype("f4")

    def folded(self, paths):
        return [Table(path).scaled().astype("f4") for path in paths]

    def column(self, path, name):
        found = native(Table(path).rows[name])
        return found[:, 0] if found.shape[1] == 1 else found

    def dedispersed(self, path, dm):
        about = self.about(path)
        frequencies = about["frequencies"]
        delays = np.rint(DELAY * dm * (frequencies**-2 - frequencies[0] ** -2) / about["step"]).astype(int)
        samples = self.samples(path)[:, 0]
        n = len(samples) - delays.max()
        found = np.zeros(n, "f8")
        for channel, delay in enumerate(delays):
            found += samples[delay : delay + n, channel]
        return found.astype("f4")

    def open(self, path):
        return path

    def windows(self, file, starts, n, scaled):
        ask = (
            (lambda start: self.scaled(file, start, n, False)) if scaled else lambda start: self.window(file, start, n)
        )
        return np.stack([ask(start) for start in starts])

    def band(self, file, first, last):
        return native(self.samples(file)[:, :, first:last])

    def epoch(self, path, batches, n, scaled):
        return [self.windows(path, starts, n, scaled) for starts in batches]

    def distant(self, url, ask, given):
        return getattr(self, ask)([server.local(url)] if ask == "folded" else server.local(url), **given)

    def write(self, path, numbers, bits, about):
        sigproc.write(path, numbers, bits, about)
        return path

    def rewrite(self, path, new, ending, start, n):
        return path

    def look(self, path, start, n):
        """All of the file that somebody has written, or that part of the recording that it should have."""
        about, begin = self.about(path), self.begin(path)
        first = start if about["shape"][0] != n else 0
        about |= {"shape": [n, *about["shape"][1:]], "samples": self.window(path, first, n).astype("f8")}
        return about | {"begin": begin if begin is None else np.add(begin, [0, first * about["step"]])}


def _date(date):
    return None if date is None else voltages.moment(date // 1, date % 1 * voltages.DAY)


def _number(value):
    """0 for what is not there, and for the "*" of PSRFITS that says that nobody knows."""
    return value if isinstance(value, int | float) else 0


# ---- files whose numbers only have to be found ----


def plain(path):
    """Voltages, a filterbank in HDF5, or a time series, or None for the other formats."""
    if Path(path).is_dir():
        return Series(path)
    if voltages.kind(path):
        return voltages.open_(path)
    with open(path, "rb") as file:
        return Filterbank(path) if file.read(4) == b"\x89HDF" else None


class Filterbank(voltages.Voltages):
    """What Breakthrough Listen writes in HDF5: the header of SIGPROC as attributes of the dataset `data`."""

    def __init__(self, path):
        import h5py
        import hdf5plugin  # noqa: F401

        self.numbers = h5py.File(path)["data"]
        said = self.numbers.attrs
        self.shape, self.bits, self.step = list(self.numbers.shape), int(said["nbits"]), float(said["tsamp"])
        self.frequencies = said["fch1"] + said["foff"] * np.arange(self.shape[2])

        self.begin = _date(said.get("tstart"))

    def window(self, start, n):
        return self.numbers[start : start + n]


class Series(voltages.Voltages):
    """A time series of PRESTO, which are two files in a folder: floats, and lines that say what they are."""

    bits = 32

    def __init__(self, folder):
        (lines,) = Path(folder).glob("*.inf")
        found = [line.split("=", 1) for line in lines.read_text().splitlines() if "=" in line[40:]]
        said = {name.split("(")[0].strip(): value.strip() for name, value in found}
        numbers = lines.with_suffix(".dat")
        n = numbers.stat().st_size // 4
        self.numbers = np.memmap(numbers, "<f4", "r", shape=(n, 1, 1)) if n else np.zeros((0, 1, 1), "f4")
        self.shape, self.step = [n, 1, 1], float(said["Width of each time series bin"])
        low, width = float(said["Central freq of low channel"]), float(said["Channel bandwidth"])
        self.frequencies = np.array([low + (int(said["Number of channels"]) - 1) / 2 * width])
        day, part = said["Epoch of observation"].split(".")
        self.begin = voltages.moment(int(day), float(f"0.{part}") * voltages.DAY)

    def window(self, start, n):
        return self.numbers[start : start + n]


# ---- PSRFITS ----


class Table:
    """The table SUBINT. Only its header comes from astropy, which takes a byte for each bit of a column of bits that
    has a TDIM, as the recordings of Parkes have, and does not find the rows then.
    """

    def __init__(self, path, mode="r"):
        with fits.open(path) as file:
            self.first = file[0].header
            self.is_search = file[0].header.get("OBS_MODE", "SEARCH").strip() == "SEARCH"
            self.header, start = file["SUBINT"].header, file["SUBINT"].fileinfo()["datLoc"]
        fields = []
        for i in range(1, self.header["TFIELDS"] + 1):
            n, kind = re.match(r"(\d*)([A-Z])", self.header[f"TFORM{i}"]).groups()
            n = int(n or 1)
            shape, kind = (-(-n // 8), "u1") if kind == "X" else (n, KINDS[kind])
            fields.append((self.header[f"TTYPE{i}"].strip(), kind, (shape,)))
        self.rows = np.memmap(path, np.dtype(fields), mode, start, self.header["NAXIS2"])
        names = ("NSBLK", "NPOL", "NCHAN") if self.is_search else ("NPOL", "NCHAN", "NBIN")
        self.shape = self.header["NAXIS2"], *(int(self.header[name]) for name in names)
        self.step = float(self.header["TBIN"]) if self.is_search else None
        full, said = self.shape[0] * self.shape[1], _number(self.header.get("NSTOT"))
        self.samples = said if 0 < full - said < self.shape[1] else full  # the last row can have some that mean nothing
        self.bits = int(self.header["NBITS"]) if self.is_search else 8 * self.rows.dtype["DATA"].base.itemsize

    def numbers(self, first=0, last=None):
        """[rows, samples, polarizations, channels], or for folded pulses [rows, polarizations, channels, bins]"""
        found, bits = np.asarray(self.rows["DATA"][first:last]), self.bits
        if bits < 8:
            found = np.unpackbits(found.reshape(-1)).reshape(-1, bits) @ (1 << np.arange(bits, dtype="u1")[::-1])
        if self.is_search and str(self.header.get("SIGNINT", 0)).strip() == "1" and bits <= 8:
            found = found.astype("i1") if bits == 8 else (found ^ (1 << bits - 1)).astype("i1") - (1 << bits - 1)
        return found.reshape(-1, *self.shape[1:])

    def scaled(self, first=0, last=None, weighted=False):
        def column(name, *across):
            found = np.asarray(self.rows[name][first:last], "f8").reshape(-1, *across)
            return found[:, None] if self.is_search else found[..., None]

        try:
            zero = float(self.header.get("ZERO_OFF", 0)) if self.is_search else 0
        except ValueError:  # "*" says that nobody knows
            zero = 0
        pols, channels = self.shape[2:] if self.is_search else self.shape[1:3]
        found = self.numbers(first, last).astype("f8") - zero
        found = found * column("DAT_SCL", pols, channels) + column("DAT_OFFS", pols, channels)
        return found * column("DAT_WTS", 1, channels) if weighted else found

    def window(self, start, n, read):
        """`n` samples from what `read` gives of the rows that have them."""
        size = self.shape[1]
        first = start // size
        found = read(first, -(-(start + n) // size))
        return found.reshape(-1, *found.shape[2:])[start - first * size :][:n]
