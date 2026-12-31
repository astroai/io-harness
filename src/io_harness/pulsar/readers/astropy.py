"""astropy, with the few lines that people write themselves for PSRFITS with numbers of 8 bits and more."""

from astropy.io import fits

from io_harness.arrays import native
from io_harness.pulsar import contract


class Reader(contract.Reader):
    libraries = ("astropy", "numpy")

    def _opened(self, path):
        if path.endswith(".fil"):
            raise NotImplementedError("only PSRFITS")
        return fits.open(path, memmap=True)

    def samples(self, path):
        with self._opened(path) as file:
            found = _data(file)
            return native(found.reshape(-1, *found.shape[2:]) if _is_search(file) else found)

    def scaled(self, path, start, n, weighted):
        with self._opened(path) as file:
            return _scaled(file, start, n, weighted)

    def folded(self, paths):
        found = []
        for path in paths:
            with self._opened(path) as file:
                found.append(_pulses(file["SUBINT"].data))
        return found

    def column(self, path, name):
        with self._opened(path) as file:
            return native(file["SUBINT"].data[name])

    def distant(self, url, ask, given):
        if ask != "folded":
            raise NotImplementedError("it brings all of a table, or none of it")
        with fits.open(url, cache=False) as file:
            return [_pulses(file["SUBINT"].data)]


def _is_search(file):
    return file[0].header["OBS_MODE"].strip() == "SEARCH"


def _data(file):
    if _is_search(file) and int(file["SUBINT"].header["NBITS"]) < 8:
        raise NotImplementedError("only numbers of 8 bits and more")
    return file["SUBINT"].data["DATA"]


def _pulses(data):
    numbers = data["DATA"]
    shape = (len(numbers), *numbers.shape[1:3], 1)
    scales, offsets = data["DAT_SCL"].reshape(shape), data["DAT_OFFS"].reshape(shape)
    return (numbers * scales.astype("f8") + offsets).astype("f4")  # floats of 32 bits lose digits where both cancel


def _scaled(file, start, n, weighted):
    header, data = file["SUBINT"].header, file["SUBINT"].data
    size = _data(file).shape[1]
    first, last = start // size, -(-(start + n) // size)
    rows = data[first:last]
    shape = (last - first, 1, *rows["DATA"].shape[2:])
    found = rows["DATA"] - float(header.get("ZERO_OFF", 0))
    found *= rows["DAT_SCL"].reshape(shape)
    found += rows["DAT_OFFS"].reshape(shape)
    if weighted:
        found *= rows["DAT_WTS"].reshape(last - first, 1, 1, -1)
    start -= first * size
    return found.reshape(-1, *found.shape[2:])[start : start + n].astype("f4")
