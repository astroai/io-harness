"""Voltages of telescopes, as the descriptions of raw files of GUPPI and of files of PSRDADA have them, in NumPy. Those
of VDIF, Mark 5B and Mark 4 come from the library baseband. Numbers are [samples, polarizations, channels, 2] with the
real and the imaginary part, or [samples, polarizations, channels] if they have only one.
"""

from pathlib import Path

import numpy as np

from io_harness.question import NotOffered

KINDS = {8: "i1", 16: "<i2", 32: "<f4"}
TWO_BITS = np.array([3.335875, 1, -1, -3.335875], "f4")  # what the recorders of Breakthrough Listen mean by 0 to 3
DAY = 86400

# What recordings of Mark 5B and Mark 4 leave out, and whoever reads them has to know. `near` is a day less than half a
# decade away.
UNSAID = {
    "sample.m5b": {"channels": 8, "bits": 2, "step": 1 / 32e6, "near": 56821},
    "sample.m4": {"tracks": 64, "near": 56824},
    "sample_16track.m4": {"tracks": 16, "near": 56599},
    "sample_32track.m4": {"tracks": 32, "near": 57033},
    "sample_32track_fanout2.m4": {"tracks": 32, "near": 57816},
    "sample_64track_fanout2_ft.m4": {"tracks": 64, "near": 58611},
}


def kind(path):
    """ "guppi", "dada", "vdif", "mark5b", "mark4", or None for a file without voltages."""
    if Path(path).suffix in (".m4", ".m5b"):  # these can begin anywhere
        return "mark4" if path.endswith("4") else "mark5b"
    with open(path, "rb") as file:
        head = file.read(4096)
    if head[:6] == b"SIMPLE" or head[:4] == b"\x89HDF" or head[4:16] == b"HEADER_START":
        return None
    if head[8:9] == b"=" and head[88:89] == b"=":
        return "guppi"
    return "dada" if b"HDR_SIZE" in head else "vdif"


def is_other(path):
    """Whether it is neither SIGPROC nor PSRFITS, which most libraries are for alone."""
    if Path(path).is_dir() or kind(path):
        return True
    with open(path, "rb") as file:
        return file.read(4) == b"\x89HDF"


def open_(path):
    found = kind(path)
    return {"guppi": Guppi, "dada": Dada}[found](path) if found in ("guppi", "dada") else Frames(path, found)


def stream(path, kind):
    """What baseband opens, with all that the file does not say itself."""
    import baseband
    from astropy import units

    given, said = {}, UNSAID.get(Path(path).name, {})
    if kind == "mark5b":
        given = {"nchan": said["channels"], "bps": said["bits"], "sample_rate": 1 / said["step"] * units.Hz}
        given["kday"] = said["near"] // 1000 * 1000
    elif kind == "mark4":
        from astropy.time import Time

        given = {"ntrack": said["tracks"], "ref_time": Time(said["near"], format="mjd")}
    return baseband.open(path, "rs", format=kind, squeeze=False, **given)


def moment(day, seconds):
    """[day, seconds since it began], from any number of them."""
    return np.array([day + seconds // DAY, seconds % DAY], "f8")


class Voltages:
    """`shape`, `bits`, `step`, `frequencies` and `begin` as in the contract, and `window(start, n)`."""

    begin = None  # where nobody knows
    has_numbers = True  # and not only the voltages that they stand for

    def about(self):
        return {name: getattr(self, name) for name in ("shape", "bits", "step", "frequencies")}

    def scaled(self, start, n):
        found = self.window(start, n)
        return complex_(found) if len(self.shape) == 4 else found.astype("f4")


def complex_(numbers):
    return numbers[..., 0].astype("f4") + 1j * numbers[..., 1].astype("f4")


class Guppi(Voltages):
    """Blocks with a header each. A channel has all its samples of a block together. The first samples of a block are
    the last `OVERLAP` of the one before, and PKTIDX tells where blocks were lost, whose samples are 0 here.
    """

    def __init__(self, path):
        self.content = np.memmap(path, "u1", "r")
        self.blocks, at = [], 0
        while (one := self._header(at)) and (end := one[1] + one[0]["BLOCSIZE"]) <= len(self.content):
            self.blocks.append(one)
            at = end
        first = self.blocks[0][0]
        self.bits = first.get("NBITS", 8)
        self.has_numbers = self.bits >= 8
        channels, pols = first["OBSNCHAN"], 1 if first["NPOL"] == 1 else 2
        self.each = first["BLOCSIZE"] * 8 // (channels * pols * 2 * self.bits)
        self.overlap = first.get("OVERLAP", 0)
        self.apart = self.each - self.overlap
        numbers = [header.get("PKTIDX", i) for i, (header, _) in enumerate(self.blocks)]
        least = min(np.diff(numbers), default=0)
        self.places = [(number - numbers[0]) // (least or 1) * self.apart for number in numbers]
        self.shape = [self.places[-1] + self.each, pols, channels, 2]
        self.step = first["TBIN"]
        if least and "STT_IMJD" in first:  # which is when the block 0 began
            before = numbers[0] / least * self.apart * self.step
            self.begin = moment(first["STT_IMJD"], first["STT_SMJD"] + first.get("STT_OFFS", 0) + before)
        width = first["OBSBW"] / channels
        self.frequencies = first["OBSFREQ"] - first["OBSBW"] / 2 + width * (np.arange(channels) + 0.5)

    def _header(self, at):
        found, start = {}, at
        while at + 80 <= len(self.content):
            card = bytes(self.content[at : at + 80]).decode("latin1")
            at += 80
            if card[:8].strip() == "END":
                if found.get("DIRECTIO", 0):
                    at = start + -(-(at - start) // 512) * 512
                return found, at
            found[card[:8].strip()] = _value(card[9:].split(" /")[0])
        return None

    def window(self, start, n):
        found = np.zeros((n, *self.shape[1:]), KINDS.get(self.bits, "f4"))
        _, pols, channels, _ = self.shape
        for place, (header, at) in zip(self.places, self.blocks, strict=True):
            first, last = max(start, place), min(start + n, place + self.each)
            if first >= last:
                continue
            block = self.content[at : at + header["BLOCSIZE"]]
            if self.bits == 2:  # the first number is in the lowest bits, or GPS would be at a wrong frequency
                block = TWO_BITS[(block[:, None] >> np.arange(0, 8, 2, "u1") & 3).reshape(-1)]
            else:
                block = block.view(KINDS[self.bits])
            block = block.reshape(channels, self.each, pols, 2)[:, first - place : last - place]
            found[first - start : last - start] = block.transpose(1, 2, 0, 3)
        return found


class Dada(Voltages):
    """One header of text, and then sample after sample, each with its channels, and those with their polarizations.
    MeerKAT writes heaps of 256 samples instead, in which each channel of a polarization is together.
    """

    def __init__(self, path):
        with open(path, "rb") as file:
            header = _texts(file.read(4096))
            size = int(header["HDR_SIZE"])
            file.seek(0)
            header = _texts(file.read(size))
        self.bits = abs(int(header["NBIT"]))
        numbers = np.memmap(path, "u1", "r", size)
        numbers = numbers[: len(numbers) // (self.bits // 8) * (self.bits // 8)].view(KINDS[self.bits])
        parts, pols, channels = (int(header.get(name, 1)) for name in ("NDIM", "NPOL", "NCHAN"))
        across = parts * pols * channels
        order = header.get("ORDER", "TFP")
        if header.get("INSTRUMENT") == "MKBF" and "ORDER" not in header:
            heaps = numbers[: len(numbers) // (256 * across) * 256 * across].reshape(-1, pols, channels, 256, parts)
            self.numbers = heaps.transpose(0, 3, 1, 2, 4).reshape(-1, pols, channels, parts)
        else:
            numbers = numbers[: len(numbers) // across * across]
            if order == "TPF":
                self.numbers = numbers.reshape(-1, pols, channels, parts)
            elif order == "TFP" or channels == 1:
                self.numbers = numbers.reshape(-1, channels, pols, parts).swapaxes(1, 2)
            else:
                raise NotOffered
        if parts == 1:
            self.numbers = self.numbers[..., 0]
        self.shape, self.step = list(self.numbers.shape), float(header["TSAMP"]) * 1e-6
        width = float(header["BW"]) / channels
        self.frequencies = float(header["FREQ"]) - float(header["BW"]) / 2 + width * (np.arange(channels) + 0.5)

    def window(self, start, n):
        return np.ascontiguousarray(self.numbers[start : start + n])


class Frames(Voltages):
    """VDIF, Mark 5B and Mark 4, as baseband has them. It gives the voltages, but not the numbers in the file."""

    has_numbers = False

    def __init__(self, path, kind):
        import baseband
        from astropy import units

        try:
            self.file = stream(path, kind)
            self.step = 1 / self.file.sample_rate.to_value("Hz")
            time = self.file.start_time.utc
            day = np.floor(time.mjd)
            self.begin = moment(day, ((time.jd1 - 2400000.5 - day) + time.jd2) * DAY)
        except EOFError:  # it has less than a second, and nothing says how much of one
            self.file = baseband.open(path, "rs", format=kind, squeeze=False, sample_rate=1 * units.MHz)
            self.step = None
        n, *across = self.file.shape
        self.bits = self.file.header0.bps if kind == "vdif" else self.file.bps
        self.shape = [n, *([1] if len(across) == 1 else []), *across, *([2] if self.file.complex_data else [])]
        self.frequencies = np.zeros(0)

    def window(self, start, n):
        raise NotOffered

    def scaled(self, start, n):
        self.file.seek(start)
        found = self.file.read(n)
        return found.reshape(n, 1, -1) if found.ndim == 2 else found


def _texts(content):
    lines = content.split(b"\0")[0].decode("latin1").splitlines()
    pairs = [line.split("#")[0].split(None, 1) for line in lines]
    return {pair[0]: pair[1].strip() for pair in pairs if len(pair) == 2}


def _value(text):
    text = text.strip()
    if text.startswith("'"):
        return text.strip("'").strip()
    try:
        return int(text)
    except ValueError:
        return float(text)
