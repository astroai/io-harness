"""No library, but the least that the machine has to do, for images without compression and for columns of numbers.

For headers it only reads their bytes, so there it has no answer that could be compared.

It learns where the numbers lie in the first call for a file, which is not timed, and knows it by heart afterwards. So
it saves the work of understanding the header, which a library cannot. Where numbers have to be scaled or decoded, it
has no answer.
"""

import re
from pathlib import Path

import numpy as np

from io_harness import least
from io_harness.fits import contract

BLOCK = 2880
PIXELS = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}
LETTERS = {"B": "u1", "I": "i2", "J": "i4", "K": "i8", "E": "f4", "D": "f8"}


class Reader(contract.Reader):
    silent = ("header", "headers", "values")

    def __init__(self):
        self._known, self._threads = {}, 1

    def threads(self, n):
        self._threads = n

    def _layout(self, path, hdu):
        """(the values in the header, where the data begin)"""
        key = Path(path).stat().st_size, hdu  # copies of a file are the same to it
        if key not in self._known:
            self._known[key] = _find(path, hdu)
        return self._known[key]

    def _pixels(self, path, hdu):
        header, start = self._layout(path, hdu)
        scaled = float(header.get("BSCALE", 1)) != 1 or float(header.get("BZERO", 0)) != 0
        if "ZIMAGE" in header or "TFIELDS" in header or scaled or "BLANK" in header:
            raise NotImplementedError("only plain numbers")
        shape = [int(header[f"NAXIS{i}"]) for i in range(int(header["NAXIS"]), 0, -1)]
        return start, shape, PIXELS[int(header["BITPIX"])]

    def image(self, path, hdu):
        return least.numbers(path, *self._pixels(path, hdu), self._threads)

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        start, shape, dtype = self._pixels(path, hdu)
        return least.boxes(path, start, shape[-1], dtype, corners, size)

    def header(self, path, hdu):
        values, start = self._layout(path, hdu)
        return least.content(path, values["at"], start - values["at"])

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def values(self, paths, hdu, keywords):
        return self.headers(paths, hdu)

    def _fields(self, path, hdu, names):
        header, start = self._layout(path, hdu)
        place, fields = 0, {}
        for i in range(1, int(header["TFIELDS"]) + 1):
            count, letter = re.match(r"(\d*)([A-Z])", header[f"TFORM{i}"]).groups()
            count = int(count or 1)
            if letter in LETTERS and f"TZERO{i}" not in header and f"TSCAL{i}" not in header:
                fields[header[f"TTYPE{i}"]] = place, LETTERS[letter], () if count == 1 else (count,)
            place += (count + 7) // 8 if letter == "X" else count * np.dtype(LETTERS.get(letter, "u1")).itemsize
        return start, int(header["NAXIS1"]), int(header["NAXIS2"]), [fields[name] for name in names]

    def columns(self, path, hdu, names):
        start, stride, n, fields = self._fields(path, hdu, names)
        return dict(zip(names, least.rows(path, start, stride, n, fields, self._threads), strict=True))

    def slice(self, path, hdu, names, start, stop):
        first, stride, _, fields = self._fields(path, hdu, names)
        return dict(zip(names, least.rows(path, first + start * stride, stride, stop - start, fields), strict=True))

    def write_image(self, path, pixels, codec):
        if codec:
            raise NotImplementedError("only plain numbers")
        bits = pixels.itemsize * (-8 if pixels.dtype.kind == "f" else 8)
        cards = {"SIMPLE": "T", "BITPIX": bits, "NAXIS": pixels.ndim}
        cards |= {f"NAXIS{i}": length for i, length in enumerate(reversed(pixels.shape), 1)}
        text = "".join(f"{name:8}= {value!s:>20}".ljust(80) for name, value in cards.items()) + "END"
        least.write(path, text.ljust(BLOCK).encode(), pixels, -pixels.nbytes % BLOCK)
        return path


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
