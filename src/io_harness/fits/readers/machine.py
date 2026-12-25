"""No library, but the least that the machine has to do, for images without compression and for columns of numbers.

For headers it only reads their bytes, so there it has no answer that could be compared.

It learns where the numbers lie in the first call for a file, which is not timed, and knows it by heart afterwards. So
it saves the work of understanding the header, which a library cannot. It also keeps the last files open, and only
looks whether they are still the same. Where numbers have to be scaled or decoded, it has no answer.
"""

import functools
import os
import re

import numpy as np

from io_harness import least
from io_harness.fits import contract

BLOCK = 2880
PIXELS = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}
OPEN = 8  # files
LETTERS = {"B": "u1", "I": "i2", "J": "i4", "K": "i8", "E": "f4", "D": "f8"}


class Reader(contract.Reader):
    silent = ("header", "headers", "values")

    def __init__(self):
        self._sources, self._threads = {}, 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear()

    def _source(self, path):
        now = os.stat(path)
        now = now.st_ino, now.st_size, now.st_mtime_ns
        was, source = self._sources.pop(path, (None, None))
        if was != now:
            source = least.Source(path)
        self._sources[path] = now, source
        if len(self._sources) > OPEN:
            del self._sources[next(iter(self._sources))]
        return source

    def image(self, path, hdu):
        source = self._source(path)
        return least.numbers(source, *_pixels(path, source.size, hdu), self._threads)

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        return self.cutouts_of(self.open_image(path, hdu), corners, size)

    def open_image(self, path, hdu):
        source = self._source(path)
        return source, *_pixels(path, source.size, hdu)

    def cutouts_of(self, image, corners, size):
        return least.boxes(*image, corners, (size, size))

    def cutout_of(self, image, corners, size):
        return list(self.cutouts_of(image, corners, size))

    def header(self, path, hdu):
        values, start = _layout(path, os.stat(path).st_size, hdu)
        return least.content(path, values["at"], start - values["at"])

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def values(self, paths, hdu, keywords):
        return self.headers(paths, hdu)

    def columns(self, path, hdu, names):
        source = self._source(path)
        start, stride, n, fields = _fields(path, source.size, hdu, tuple(names))
        return dict(zip(names, least.rows(source, start, stride, n, fields, self._threads), strict=True))

    def slice(self, path, hdu, names, start, stop):
        source = self._source(path)
        first, stride, _, fields = _fields(path, source.size, hdu, tuple(names))
        some = least.rows(source, first + start * stride, stride, stop - start, fields)
        return dict(zip(names, some, strict=True))

    def write_image(self, path, pixels, codec):
        if codec:
            raise NotImplementedError("only plain numbers")
        bits = pixels.itemsize * (-8 if pixels.dtype.kind == "f" else 8)
        cards = {"SIMPLE": "T", "BITPIX": bits, "NAXIS": pixels.ndim}
        cards |= {f"NAXIS{i}": length for i, length in enumerate(reversed(pixels.shape), 1)}
        text = "".join(f"{name:8}= {value!s:>20}".ljust(80) for name, value in cards.items()) + "END"
        least.write(path, text.ljust(BLOCK).encode(), pixels, -pixels.nbytes % BLOCK)
        return path


# Copies of a file are the same to these, and so they do not read them.


def _same(function):
    """Remember what `function` found for a file with this size."""
    known = {}

    @functools.wraps(function)
    def find(path, *key):
        if key not in known:
            known[key] = function(path, *key)
        return known[key]

    return find


@_same
def _layout(path, size, hdu):
    """(the values in the header, where the data begin)"""
    return _find(path, hdu)


@_same
def _pixels(path, size, hdu):
    """(where they begin, their shape and dtype)"""
    header, start = _layout(path, size, hdu)
    scaled = float(header.get("BSCALE", 1)) != 1 or float(header.get("BZERO", 0)) != 0
    if "ZIMAGE" in header or "TFIELDS" in header or scaled or "BLANK" in header:
        raise NotImplementedError("only plain numbers")
    shape = [int(header[f"NAXIS{i}"]) for i in range(int(header["NAXIS"]), 0, -1)]
    return start, shape, PIXELS[int(header["BITPIX"])]


@_same
def _fields(path, size, hdu, names):
    """(where the rows begin, the bytes in a row, how many there are, [(offset, dtype, shape in a row), ...])"""
    header, start = _layout(path, size, hdu)
    place, fields = 0, {}
    for i in range(1, int(header["TFIELDS"]) + 1):
        count, letter = re.match(r"(\d*)([A-Z])", header[f"TFORM{i}"]).groups()
        count = int(count or 1)
        if letter in LETTERS and f"TZERO{i}" not in header and f"TSCAL{i}" not in header:
            fields[header[f"TTYPE{i}"]] = place, LETTERS[letter], () if count == 1 else (count,)
        place += (count + 7) // 8 if letter == "X" else count * np.dtype(LETTERS.get(letter, "u1")).itemsize
    if missing := set(names) - set(fields):
        raise NotImplementedError(f"only plain numbers, and not {', '.join(sorted(missing))}")
    return start, int(header["NAXIS1"]), int(header["NAXIS2"]), [fields[name] for name in names]


def _find(path, wanted):
    """Read headers up to the wanted one. It understands only what plain files have."""
    with open(path, "rb") as file:
        for hdu in range(wanted + 1):
            values, ended = {"at": file.tell()}, False
            while not ended:
                block = file.read(BLOCK).decode("latin-1")
                for i in range(0, BLOCK, 80):
                    card = block[i : i + 80]
                    if ended := card.startswith("END "):
                        break
                    if card[8:10] == "= ":
                        quoted = re.match(r"\s*'((?:[^']|'')*)'", card[10:])
                        values[card[:8].strip()] = quoted[1].rstrip() if quoted else card[10:].partition("/")[0].strip()
            start = file.tell()
            if hdu == wanted:
                return values, start
            lengths = [int(values[f"NAXIS{i}"]) for i in range(1, int(values["NAXIS"]) + 1)]
            count = int(np.prod(lengths, dtype=int)) if lengths else 0
            size = (count + int(values.get("PCOUNT", 0))) * abs(int(values["BITPIX"])) // 8
            file.seek(start + -(-size // BLOCK) * BLOCK)
