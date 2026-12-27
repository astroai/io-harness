"""CFITSIO itself, called with ctypes as a program in C would do it: one function for a whole array, and tables in
pieces of as many rows as the library says are best. A call from Python takes about a microsecond more than one from C.
"""

import ctypes
import functools
import re
from contextlib import contextmanager

import fitsio  # only to take cards apart, after the clock has stopped
import numpy as np

from io_harness.fits import cfitsio, contract

NUMBERS = {  # the code for the type of a column or an image: the code for the numbers in memory, dtype
    11: (11, "u1"),
    12: (12, "i1"),
    14: (14, "?"),
    20: (20, "u2"),
    21: (21, "i2"),
    40: (30, "u4"),
    41: (31, "i4"),
    80: (80, "u8"),
    81: (81, "i8"),
    42: (42, "f4"),
    82: (82, "f8"),
}
PIXELS = {8: 11, 10: 12, 16: 21, 20: 20, 32: 41, 40: 40, 64: 81, 80: 80, -32: 42, -64: 82}  # by the equivalent BITPIX
WRITTEN = {"u1": (11, 8, "B"), "i2": (21, 16, "I"), "i4": (31, 32, "J"), "i8": (81, 64, "K")}
WRITTEN |= {"f4": (42, -32, "E"), "f8": (82, -64, "D"), "b1": (14, None, "L")}
TEXT = 16
CODECS = {"RICE_1": 11, "GZIP_1": 21, "GZIP_2": 22, "PLIO_1": 31, "HCOMPRESS_1": 41}

_file, _number, _long, _wide = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_longlong
_text, _array, _to = ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p
TAKES = {  # the last argument of all is the status
    "ffdkopn": (_to, _text, _number),
    "ffopen": (_to, _text, _number),
    "ffinit": (_to, _text),
    "ffclos": (_file,),
    "ffmahd": (_file, _number, _to),
    "ffthdu": (_file, _to),
    "ffgiet": (_file, _to),
    "ffgidm": (_file, _to),
    "ffgiszll": (_file, _number, _to),
    "ffgpv": (_file, _number, _wide, _wide, _array, _array, _to),
    "ffgsv": (_file, _number, _array, _array, _array, _array, _array, _to),
    "ffhdr2str": (_file, _number, _to, _number, _to, _to),
    "fffree": (_array,),
    "ffgky": (_file, _number, _text, _to, _to),
    "ffgkey": (_file, _text, _to, _to),
    "ffvcks": (_file, _to, _to),
    "ffpcks": (_file,),
    "ffgcno": (_file, _number, _text, _to),
    "ffeqtyll": (_file, _number, _to, _to, _to),
    "ffgtdmll": (_file, _number, _number, _to, _to),
    "ffgnrwll": (_file, _to),
    "ffgrsz": (_file, _to),
    "ffgcv": (_file, _number, _number, _wide, _wide, _wide, _array, _array, _to),
    "ffgdessll": (_file, _number, _wide, _wide, _array, _array),
    "fffrow": (_file, _text, _long, _long, _to, _array),
    "ffcrimll": (_file, _number, _number, _array),
    "fits_set_compression_type": (_file, _number),
    "fits_set_quantize_level": (_file, ctypes.c_float),
    "fits_set_dither_seed": (_file, _number),
    "ffppr": (_file, _number, _wide, _wide, _array),
    "ffcrtb": (_file, _number, _wide, _number, _to, _to, _to, _text),
    "ffpcl": (_file, _number, _number, _wide, _wide, _wide, _array),
    "ffdrow": (_file, _wide, _wide),
}


@functools.cache
def _function(name):
    function = getattr(cfitsio.library(), name)
    function.argtypes, function.restype = (*TAKES[name], ctypes.c_void_p), ctypes.c_int
    return function


def _call(name, *given):
    status = _number(0)
    if _function(name)(*given, ctypes.byref(status)):
        raise OSError(f"CFITSIO says {status.value} in {name}")


def _ask(name, *given, gives=(_number,)):
    """What a function writes to the places that are its last arguments."""
    found = [kind() for kind in gives]
    _call(name, *given, *map(ctypes.byref, found))
    return found[0].value if len(found) == 1 else [one.value for one in found]


@contextmanager
def _opened(path, hdu=0, changes=False):
    file = _file()
    _call("ffopen" if "://" in path else "ffdkopn", ctypes.byref(file), path.encode(), int(changes))
    try:
        if hdu:
            _call("ffmahd", file, hdu + 1, None)
        yield file
    finally:
        _call("ffclos", file)


@contextmanager
def _created(path):
    file = _file()
    _call("ffinit", ctypes.byref(file), str(path).encode())
    try:
        yield file
    finally:
        _call("ffclos", file)


class Image:
    def __init__(self, file):
        self.file = file
        n = _ask("ffgidm", file)
        lengths = np.empty(n, "i8")
        _call("ffgiszll", file, n, lengths.ctypes.data)
        self.shape = tuple(map(int, lengths[::-1]))
        self.kind, self.dtype = NUMBERS[PIXELS[_ask("ffgiet", file)]]
        marked = self.dtype[0] == "f" and any(_has(file, keyword) for keyword in (b"BLANK", b"ZBLANK"))
        self.missing = np.array([np.nan], self.dtype) if marked else None

    def read(self):
        pixels = np.empty(self.shape, self.dtype)
        _call("ffgpv", self.file, self.kind, 1, pixels.size, _place(self.missing), _place(pixels), None)
        return pixels

    def boxes(self, corners, size):
        found = np.empty((len(corners), size, size), self.dtype)
        step = np.ones(2, "i8")
        for (y, x), box in zip(corners, found, strict=True):
            first, last = np.array([x + 1, y + 1], "i8"), np.array([x + size, y + size], "i8")
            places = map(_place, (first, last, step, self.missing, box))
            _call("ffgsv", self.file, self.kind, *places, None)
        return found


class Table:
    """Some columns of a table, with numbers or truth values."""

    def __init__(self, file, names):
        self.file, self.names = file, names
        self.rows = _ask("ffgnrwll", file, gives=(_wide,))
        self.step = max(1, _ask("ffgrsz", file, gives=(_long,)))
        self.columns = [self._described(name) for name in names]

    def _described(self, name):
        number = _ask("ffgcno", self.file, 0, name.encode())
        kind, repeat, _ = _ask("ffeqtyll", self.file, number, gives=(_number, _wide, _wide))
        if kind not in NUMBERS:
            raise NotImplementedError("only numbers, and truth values")
        lengths = np.empty(9, "i8")
        n = _number()
        _call("ffgtdmll", self.file, number, len(lengths), ctypes.byref(n), lengths.ctypes.data)
        shape = tuple(map(int, lengths[: n.value][::-1]))
        return number, *NUMBERS[kind], repeat, () if shape == (1,) else shape

    def read(self, start=0, stop=None):
        stop = self.rows if stop is None else min(stop, self.rows)
        found = [np.empty((stop - start, *shape), dtype) for _, _, dtype, _, shape in self.columns]
        for at in range(start, stop, self.step):
            n = min(self.step, stop - at)
            for (number, kind, _, repeat, _), array in zip(self.columns, found, strict=True):
                to = array.ctypes.data + (at - start) * array.strides[0]
                _call("ffgcv", self.file, kind, number, at + 1, 1, n * repeat, None, to, None)
        return dict(zip(self.names, found, strict=True))

    def some(self, rows):
        """Rows in any order."""
        found = [np.empty((len(rows), *shape), dtype) for _, _, dtype, _, shape in self.columns]
        for to in np.argsort(rows).tolist():
            for (number, kind, _, repeat, _), array in zip(self.columns, found, strict=True):
                place = array.ctypes.data + to * array.strides[0]
                _call("ffgcv", self.file, kind, number, rows[to] + 1, 1, repeat, None, place, None)
        return dict(zip(self.names, found, strict=True))


def _pairs(text):
    """[(keyword, value), ...] of the text of all cards."""
    cards = [text[at : at + 80].decode("latin1") for at in range(0, len(text), 80)]
    found = []
    for card in cards:
        if card.startswith("CONTINUE") and found and str(found[-1][1]).endswith("&"):
            name, begun = found.pop()
            more = re.match(r" *'((?:[^']|'')*)'", card[8:])[1].replace("''", "'")
            found.append((name, begun[:-1] + more.rstrip()))
        else:
            one = fitsio.FITSRecord(card)
            value = one["value"]
            found.append((one["name"], value.rstrip() if isinstance(value, str) else value))
    return found


def _place(array):
    return None if array is None else array.ctypes.data


def _cards(file):
    text, n = ctypes.c_void_p(), _number()
    _call("ffhdr2str", file, 0, None, 0, ctypes.byref(text), ctypes.byref(n))
    cards = ctypes.string_at(text, 80 * n.value)
    _call("fffree", text)
    return cards


def _value(text):
    text = text.decode("latin1").strip()
    if text.startswith("'"):
        return text[1:-1].replace("''", "'").rstrip()
    if text in ("T", "F"):
        return text == "T"
    return int(text) if text.lstrip("+-").isdigit() else float(text)


def _has(file, keyword):
    value = ctypes.create_string_buffer(81)
    return not _function("ffgkey")(file, keyword, value, None, ctypes.byref(_number(0)))


class Reader(contract.OneByOne, contract.Reader):
    libraries = ("numpy",)

    def versions(self):
        return super().versions() | {"cfitsio": cfitsio.VERSION}

    def finish(self, ask, answer):
        if ask == "values":
            return [[_value(text) for text in texts] for texts in answer]
        if ask == "header":
            answer = _pairs(answer)
        return super().finish(ask, answer)

    # ---- images ----

    def image(self, path, hdu):
        with _opened(path, hdu) as file:
            return Image(file).read()

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        with _opened(path, hdu) as file:
            return Image(file).boxes(corners, size)

    def cutout_from(self, paths, hdu, corners, size):
        return [self.cutouts(path, hdu, [corner], size)[0] for path, corner in zip(paths, corners, strict=True)]

    def open_image(self, path, hdu):
        file = _file()
        _call("ffdkopn", ctypes.byref(file), str(path).encode(), 0)  # the process ends soon after the image is used
        _call("ffmahd", file, hdu + 1, None)
        return Image(file)

    def cutout_of(self, image, corners, size):
        return [image.boxes([corner], size)[0] for corner in corners]

    def cutouts_of(self, image, corners, size):
        return image.boxes(corners, size)

    def shape(self, path, hdu):
        with _opened(path, hdu) as file:
            return list(Image(file).shape)

    def distant(self, url, ask, given):
        if not url.startswith("http:"):
            raise NotImplementedError
        return ask, getattr(self, ask)(url, **given)

    # ---- headers: the text of all cards, and the text of a value ----

    def header(self, path, hdu):
        with _opened(path, hdu) as file:
            return _cards(file)

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def all_headers(self, path):
        with _opened(path) as file:
            found = []
            for hdu in range(_ask("ffthdu", file)):
                _call("ffmahd", file, hdu + 1, None)
                found.append(_cards(file))
            return found

    def values(self, paths, hdu, keywords):
        value, found = ctypes.create_string_buffer(81), []
        for path in paths:
            with _opened(path, hdu) as file:
                found.append([])
                for keyword in keywords:
                    _call("ffgkey", file, keyword.encode(), value, None)
                    found[-1].append(value.value)
        return found

    def count(self, path):
        with _opened(path) as file:
            return _ask("ffthdu", file)

    def verify(self, path, hdu):
        with _opened(path, hdu) as file:
            return _ask("ffvcks", file, gives=(_number, _number)) == [1, 1]

    # ---- tables ----

    def columns(self, path, hdu, names):
        with _opened(path, hdu) as file:
            return Table(file, names).read()

    def slice(self, path, hdu, names, start, stop):
        with _opened(path, hdu) as file:
            return Table(file, names).read(start, stop)

    def rows(self, path, hdu, names, rows):
        with _opened(path, hdu) as file:
            return Table(file, names).some(rows)

    def batches(self, path, hdu, names, size):
        with _opened(path, hdu) as file:
            table = Table(file, names)
            return [table.read(at, at + size) for at in range(0, table.rows, size)]

    def where(self, path, hdu, names, column, least):
        with _opened(path, hdu) as file:
            table = Table(file, names)
            match = np.empty(table.rows, "?")
            many = _long()
            _call(
                "fffrow", file, f"{column} > {least!r}".encode(), 1, table.rows, ctypes.byref(many), match.ctypes.data
            )
            return {name: array[match] for name, array in table.read().items()}

    def ragged_arrays(self, path, hdu, name):
        with _opened(path, hdu) as file:
            number = _ask("ffgcno", file, 0, name.encode())
            code, _, _ = _ask("ffeqtyll", file, number, gives=(_number, _wide, _wide))
            kind, dtype = NUMBERS[-code]
            n = _ask("ffgnrwll", file, gives=(_wide,))
            lengths, places = np.empty(n, "i8"), np.empty(n, "i8")
            _call("ffgdessll", file, number, 1, n, lengths.ctypes.data, places.ctypes.data)
            found = [np.empty(length, dtype) for length in lengths.tolist()]
            for row, array in enumerate(found, 1):
                if len(array):
                    _call("ffgcv", file, kind, number, row, 1, len(array), None, array.ctypes.data, None)
            return found

    ragged = ragged_arrays

    # ---- writing ----

    def write_image(self, path, pixels, codec):
        kind, bits, _ = WRITTEN[pixels.dtype.str[1:]]
        with _created(path) as file:
            if codec:
                _call("fits_set_compression_type", file, CODECS[codec])
                if codec.startswith("GZIP"):
                    _call("fits_set_quantize_level", file, 0.0)
                _call("fits_set_dither_seed", file, 1)
            lengths = np.array(pixels.shape[::-1], "i8")
            _call("ffcrimll", file, bits, len(lengths), lengths.ctypes.data)
            _call("ffppr", file, kind, 1, pixels.size, pixels.ctypes.data)
        return path

    def write_images(self, paths, pixels):
        for path in paths:
            self.write_image(path, pixels, None)
        return paths[0]

    def write_table(self, path, columns):
        names, forms = list(columns), [_form(array) for array in columns.values()]
        texts = [(ctypes.c_char_p * len(names))(*(text.encode() for text in some)) for some in (names, forms)]
        with _created(path) as file:
            _call("ffcrtb", file, 2, len(columns[names[0]]), len(names), *texts, None, None)
            _put(file, 0, columns)
        return path

    def write_batches(self, path, batches):
        first, *others = batches
        self.write_table(path, first)
        for batch in others:
            self.append(path, 1, batch)
        return path

    def append(self, path, hdu, columns):
        with _opened(path, hdu, changes=True) as file:
            _put(file, _ask("ffgnrwll", file, gives=(_wide,)), columns)
        return path

    def update_rows(self, path, hdu, start, columns):
        with _opened(path, hdu, changes=True) as file:
            _put(file, start, columns)
        return path

    def replace_column(self, path, hdu, name, values):
        return self.update_rows(path, hdu, 0, {name: values})

    def delete_rows(self, path, hdu, start, stop):
        with _opened(path, hdu, changes=True) as file:
            _call("ffdrow", file, start + 1, stop - start)
        return path

    def add_checksums(self, path, hdu):
        with _opened(path, hdu, changes=True) as file:
            _call("ffpcks", file)
        return path


def _form(array):
    across = int(np.prod(array.shape[1:], dtype=int))
    return f"{array.itemsize}A" if array.dtype.kind == "S" else f"{across}{WRITTEN[array.dtype.str[1:]][2]}"


def _put(file, start, columns):
    """Write rows in pieces of as many as the library says are best."""
    ready = []
    for name, array in columns.items():
        kind = TEXT if array.dtype.kind == "S" else WRITTEN[array.dtype.str[1:]][0]
        ready.append((_ask("ffgcno", file, 0, name.encode()), kind, np.ascontiguousarray(array)))
    n, step = len(ready[0][2]), max(1, _ask("ffgrsz", file, gives=(_long,)))
    for at in range(0, n, step):
        for number, kind, array in ready:
            piece = array[at : at + step]
            if kind == TEXT:  # as pointers to strings with a zero at the end
                ended = piece.astype(f"S{array.itemsize + 1}")
                piece = ended.ctypes.data + ended.itemsize * np.arange(len(ended))
            _call("ffpcl", file, kind, number, start + at + 1, 1, piece.size, piece.ctypes.data)
