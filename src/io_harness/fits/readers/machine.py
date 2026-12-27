"""No library, but the least that the machine has to do, for images without compression and for tables.

For headers it only reads their bytes, and so it does for compressed images on a cold disk. There it has no answer that
could be compared, but nobody can be quicker than that.

It learns where the numbers lie in the first call for a file, which is not timed, and knows it by heart afterwards. So
it saves the work of understanding the header, which a library cannot. It also keeps the last files open, and only
looks whether they are still the same. Where something has to be decoded, it has no answer. Nor has it one for a call
in which Python itself takes most of the time, such as a single small box.
"""

import functools
import http.client
import itertools
import math
import os
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from io_harness import least, server
from io_harness.arrays import without_blanks
from io_harness.fits import contract
from io_harness.question import Silent

BLOCK = 2880
PIXELS = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}
OPEN = 8  # files
LOOK = 1 << 16  # bytes that one asks a server for before one knows where anything is
LETTERS = {"B": "u1", "I": "i2", "J": "i4", "K": "i8", "E": "f4", "D": "f8"}
WIDTHS = {letter: np.dtype(dtype).itemsize for letter, dtype in LETTERS.items()} | {"P": 8, "Q": 16, "C": 8, "M": 16}
FIRST = {"SIMPLE": "T", "BITPIX": 8, "NAXIS": 0, "EXTEND": "T"}  # the header of an HDU without data
ONES = 0xFFFFFFFF  # the sum of all words of an HDU with a right checksum


class Reader(contract.Reader):
    def __init__(self):
        self._sources, self._seen, self._connections, self._threads = {}, {}, {}, 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear(), self._seen.clear()

    def _source(self, path):
        """The file, which stays open from the second request on. To hold one that nobody asks for again costs time when
        it lets go: by then somebody may have removed the file, and its pages have to go as well.
        """
        now = os.stat(path)
        now = now.st_ino, now.st_size, now.st_mtime_ns
        was, source = self._sources.pop(path, (None, None))
        if was != now:
            source = least.Source(path)
        if self._seen.get(path) == now:
            self._sources[path] = now, source
        self._seen[path] = now
        for known in self._sources, self._seen:
            if len(known) > OPEN:
                del known[next(iter(known))]
        return source

    def finish(self, ask, answer):
        if ask == "ragged":
            return _split(*answer)
        return without_blanks(answer) if ask == "table" else answer

    def image(self, path, hdu):
        source = self._source(path)
        if source.cold and (packed := _packed(path, source.size, hdu)):
            least.numbers(source, packed.start, (packed.size,), "u1", self._threads)
            return Silent()
        try:
            return least.numbers(source, *_pixels(path, source.size, hdu), self._threads)
        except NotImplementedError:
            start, shape, dtype, scale = _scaled(path, source.size, hdu)
            return least.numbers(source, start, shape, dtype, self._threads, scale=scale)

    def images(self, paths, hdu):
        return [one for some, place in _alike(paths, _pixels, hdu) for one in least.files(some, *place)]

    def labelled(self, paths, hdu, keyword, size):
        """The pixels of an image follow its header, so it takes one read from each file."""
        for some, (begin, _, _) in _alike(paths, _header_at, hdu):
            start, shape, dtype = _pixels(some[0], os.stat(some[0]).st_size, hdu)
            least.files(some, begin, (start - begin + math.prod(shape) * np.dtype(dtype).itemsize,), "u1")
        return Silent()

    def cutouts(self, path, hdu, corners, size):
        source = self._source(path)
        if source.cold and (packed := _packed(path, source.size, hdu)):
            # One has to read where the tiles lie before one can read them.
            tiles = packed.tiles(corners, size)
            with open(path, "rb", buffering=0) as file:
                os.pread(file.fileno(), packed.start - packed.header, packed.header)
                first, last = packed.row(tiles[0]), packed.row(tiles[-1] + 1)
                os.pread(file.fileno(), last - first, first)
            least.pieces(source, 0, packed.places[tiles], "u1")
            return Silent()
        return self.cutouts_of(self.open_image(path, hdu), corners, size)

    def cutout_from(self, paths, hdu, corners, size):
        found = [self.cutouts(path, hdu, [corner], size) for path, corner in zip(paths, corners, strict=True)]
        return Silent() if isinstance(found[0], Silent) else [one[0] for one in found]

    def open_image(self, path, hdu):
        source = self._source(path)
        return source, *_pixels(path, source.size, hdu)

    def cutouts_of(self, image, corners, size):
        return least.boxes(*image, corners, (size, size))

    def distant(self, url, ask, given):
        """One request for the beginning of the file, where one learns what lies where, and then no more than it takes,
        in one connection that stays open for the next file.
        """
        path = server.local(url)
        parts = urllib.parse.urlsplit(url if url.startswith("http:") else url.replace("s3:/", server.address(), 1))
        if parts.netloc not in self._connections:
            self._connections[parts.netloc] = http.client.HTTPConnection(parts.netloc)
        connection = self._connections[parts.netloc]
        for start, stop in [(0, LOOK), *_needed(path, ask, given)]:
            if not start or stop > LOOK:
                connection.request("GET", parts.path, headers={"Range": f"bytes={start}-{stop - 1}"})
                connection.getresponse().read()
        return Silent()

    def values(self, paths, hdu, keywords):
        for some, place in _alike(paths, _header_at, hdu):
            least.files(some, *place)
        return Silent()

    def columns(self, path, hdu, names):
        source = self._source(path)
        start, stride, n, fields = _fields(path, source.size, hdu, tuple(names))
        return dict(zip(names, least.rows(source, start, stride, n, fields, self._threads), strict=True))

    def slice(self, path, hdu, names, start, stop):
        source = self._source(path)
        first, stride, _, fields = _fields(path, source.size, hdu, tuple(names))
        some = least.rows(source, first + start * stride, stride, stop - start, fields)
        return dict(zip(names, some, strict=True))

    def batches(self, path, hdu, names, size):
        """Parts of whole columns, because these can go into memory that is there already."""
        whole = self.columns(path, hdu, names)
        n = len(whole[names[0]])
        return [{name: column[at : at + size] for name, column in whole.items()} for at in range(0, n, size)]

    def where(self, path, hdu, names, column, least):
        return _where(self._source(path), path, hdu, names, column, least)

    def ragged(self, path, hdu, name):
        source = self._source(path)
        start, stride, n, place, items = _ragged(path, source.size, hdu, name)
        (described,) = least.rows(source, start, stride, n, [place])
        lengths, places = described.T
        first, ends = places // np.dtype(items).itemsize, places // np.dtype(items).itemsize + lengths
        heap = _heap(path, source.size, hdu)
        if (first[1:] == ends[:-1]).all():
            return least.numbers(source, heap + int(places[0]), (int(ends[-1] - first[0]),), items), lengths
        return least.together(source, heap, np.stack([first, ends], axis=1), items), lengths

    def ragged_arrays(self, path, hdu, name):
        return _split(*self.ragged(path, hdu, name))

    def table(self, path, hdu):
        source = self._source(path)
        start, stride, n, columns = _table(path, source.size, hdu)
        if any(kind not in ("", "L", "A", "sign") for *_, kind in columns.values()):
            raise NotImplementedError("only numbers, truth values, and text")
        values = least.rows(source, start, stride, n, [column[:3] for column in columns.values()], self._threads)
        return {name: _finished(one, column[3]) for (name, column), one in zip(columns.items(), values, strict=True)}

    def verify(self, path, hdu):
        source = self._source(path)
        header, start = _layout(path, source.size, hdu)
        data = _folded(least.total(source, start, _bytes(header)))
        return data == int(header["DATASUM"]) and _folded(
            data + least.total(source, header["at"], start - header["at"])
        ) in (0, ONES)

    def write_image(self, path, pixels, codec):
        if codec or path.endswith(".gz"):
            raise NotImplementedError("only plain numbers")
        bits = pixels.itemsize * (-8 if pixels.dtype.kind == "f" else 8)
        cards = {"SIMPLE": "T", "BITPIX": bits, "NAXIS": pixels.ndim}
        cards |= {f"NAXIS{i}": length for i, length in enumerate(reversed(pixels.shape), 1)}
        least.write(path, _header(cards), pixels, -pixels.nbytes % BLOCK)
        return path

    def write_table(self, path, columns):
        if self._threads > 1:
            raise NotImplementedError("only with one thread")
        letters = {dtype: letter for letter, dtype in LETTERS.items() if letter != "B"}
        kinds = [letters.get(column.dtype.str[1:]) for column in columns.values()]
        if None in kinds or any(column.ndim > 1 for column in columns.values()):
            raise NotImplementedError("only one number in a cell")
        stride, n = sum(column.itemsize for column in columns.values()), len(next(iter(columns.values())))
        sizes = {"BITPIX": 8, "NAXIS": 2, "NAXIS1": stride, "NAXIS2": n, "PCOUNT": 0, "GCOUNT": 1}
        cards = {"XTENSION": "'BINTABLE'"} | sizes | {"TFIELDS": len(columns)}
        fields, place = [], 0
        for i, (name, kind, column) in enumerate(zip(columns, kinds, columns.values(), strict=True), 1):
            cards |= {f"TTYPE{i}": f"'{name:8}'", f"TFORM{i}": f"'{kind:8}'"}
            fields.append((place, column.dtype, ()))
            place += column.itemsize
        header = _header(FIRST) + _header(cards)
        Path(path).write_bytes(header)
        least.put(path, len(header), stride, list(columns.values()), fields)
        os.truncate(path, len(header) + _padded(n * stride))
        return path

    def write_batches(self, path, batches):
        first, *others = batches
        self.write_table(path, first)
        size = os.stat(path).st_size
        data, stride, n, fields = _fields(path, size, 1, tuple(first))
        for batch in others:
            least.put(path, data + n * stride, stride, list(batch.values()), fields)
            n += len(next(iter(batch.values())))
        with open(path, "r+b", buffering=0) as file:
            os.pwrite(file.fileno(), b"%20d" % n, _card(path, size, 1, b"NAXIS2") + 10)
            os.ftruncate(file.fileno(), data + _padded(n * stride))
        return path

    def take_rows(self, rows):
        return (rows.values, rows.lengths) if rows.arrow else super().take_rows(rows)

    def write_ragged(self, path, columns):
        """Only for one column of plain numbers and one with rows of different lengths, in this order."""
        if self._threads > 1:
            raise NotImplementedError("only with one thread")
        (plain, rows), (numbers, values) = columns, columns.values()
        values, places = _together(values)
        letters = {dtype: letter for letter, dtype in LETTERS.items()}
        fields = [(0, numbers.dtype, ()), (numbers.itemsize, "i4", (2,))]
        stride, n, longest = numbers.itemsize + 8, len(numbers), places[:, 0].max()
        sizes = {"BITPIX": 8, "NAXIS": 2, "NAXIS1": stride, "NAXIS2": n, "PCOUNT": values.nbytes, "GCOUNT": 1}
        cards = {"XTENSION": "'BINTABLE'"} | sizes | {"TFIELDS": 2}
        cards |= {"TTYPE1": f"'{plain:8}'", "TFORM1": f"'{letters[numbers.dtype.str[1:]]:8}'"}
        cards |= {"TTYPE2": f"'{rows:8}'", "TFORM2": f"'1P{letters[values.dtype.str[1:]]}({longest})'"}
        header = _header(FIRST) + _header(cards)
        Path(path).write_bytes(header)
        least.put(path, len(header), stride, [numbers, places], fields)
        least.put(path, len(header) + n * stride, values.itemsize, [values], [(0, values.dtype, ())])
        os.truncate(path, len(header) + _padded(n * stride + values.nbytes))
        return path

    write_arrow = write_ragged

    def append_ragged(self, path, hdu, columns):
        """The same limits. It does not care about checksums or the longest row in the header."""
        if self._threads > 1:
            raise NotImplementedError("only with one thread")
        size, ((plain, rows), (numbers, values)) = os.stat(path).st_size, (columns, columns.values())
        data, stride, n, (field,) = _fields(path, size, hdu, (plain,))
        *_, place, dtype = _ragged(path, size, hdu, rows)
        end, heap = data + n * stride, _bytes_of_heap(path, size, hdu)
        if _heap(path, size, hdu) != end or size != data + _padded(n * stride + heap) or place[1] != "i4":
            raise NotImplementedError("only a heap that follows the rows, at the end of a file")
        values, places = _together(values, heap)
        more = len(numbers) * stride
        least.shift(path, end, end + heap, more)
        least.put(path, end, stride, [numbers, places], [field, place])
        least.put(path, end + more + heap, values.itemsize, [values], [(0, dtype, ())])
        with open(path, "r+b", buffering=0) as file:
            for name, value in ((b"NAXIS2", n + len(numbers)), (b"PCOUNT", heap + values.nbytes)):
                os.pwrite(file.fileno(), b"%20d" % value, _card(path, size, hdu, name) + 10)
            os.ftruncate(file.fileno(), data + _padded(n * stride + more + heap + values.nbytes))
        return path

    def append(self, path, hdu, columns):
        return self.insert_rows(path, hdu, None, columns)

    def insert_rows(self, path, hdu, start, columns):
        """It does not care about checksums. It takes one thread, however many there are: Linux lets one at a time
        write to a file, and with four this was as fast, with 16 slower.
        """
        size = os.stat(path).st_size
        data, stride, n, fields = _fields(path, size, hdu, tuple(columns))
        if size != data + _padded(n * stride):
            raise NotImplementedError("only at the end of a file")
        more, place = len(next(iter(columns.values()))), data + (n if start is None else start) * stride
        least.shift(path, place, data + n * stride, more * stride)
        least.put(path, place, stride, list(columns.values()), fields)
        with open(path, "r+b", buffering=0) as file:
            os.pwrite(file.fileno(), b"%20d" % (n + more), _card(path, size, hdu, b"NAXIS2") + 10)
            os.ftruncate(file.fileno(), data + _padded((n + more) * stride))
        return path


def _together(rows, start=0):
    """Rows of different lengths, given as (values, lengths) or as a list, with what the table says about each: how
    many items it has, and where they begin in a heap that has `start` bytes.
    """
    if isinstance(rows, tuple):
        values, lengths = rows
    else:
        values, lengths = np.concatenate(rows), np.fromiter(map(len, rows), "i8", len(rows))
    return values, np.stack([lengths, start + (lengths.cumsum() - lengths) * values.itemsize], 1).astype("i4")


def _header(cards):
    text = "".join(f"{name:8}= {value!s:>20}".ljust(80) for name, value in cards.items()) + "END"
    return text.ljust(_padded(len(text))).encode()


def _padded(size):
    return size + -size % BLOCK


def _where(source, path, hdu, names, column, bound):
    start, stride, n, (*fields, compared) = _fields(path, source.size, hdu, (*names, column))
    if compared[1:] != ("f8", ()):
        raise NotImplementedError("only conditions on doubles")
    return dict(zip(names, least.where(source, start, stride, n, fields, compared[0], bound), strict=True))


def _split(values, lengths):
    """An array for each row."""
    ends = np.cumsum(lengths).tolist()
    return [values[first:end] for first, end in zip([0, *ends], ends, strict=False)]


def _folded(total):
    """The sum of words of 32 bits, in which a carry at the top comes back at the bottom."""
    while total > ONES:
        total = (total & ONES) + (total >> 32)
    return total


def _finished(values, kind):
    """A column as the caller wants it."""
    if kind == "L":
        return values == ord("T")
    if kind == "sign":  # FITS has no such integers, and stores them with another first bit
        values ^= np.array(1 << (8 * values.itemsize - 1), values.dtype)
    return values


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
def _header_at(path, size, hdu):
    """The same as `_pixels` for the bytes of a header."""
    values, start = _layout(path, size, hdu)
    return values["at"], (start - values["at"],), "u1"


def _alike(paths, where, hdu):
    """[(neighbours in `paths` with the same size, what `where` says about them), ...]"""
    groups = itertools.groupby(paths, lambda path: os.stat(path).st_size)
    return [(some, where(some[0], size, hdu)) for size, some in ((size, list(group)) for size, group in groups)]


@_same
def _card(path, size, hdu, name):
    """Where a card of a header begins."""
    header, start = _layout(path, size, hdu)
    with open(path, "rb") as file:
        file.seek(header["at"])
        cards = file.read(start - header["at"])
    return header["at"] + next(at for at in range(0, len(cards), 80) if cards[at : at + 8].rstrip() == name)


def _needed(path, ask, given):
    """[(first byte, end), ...] of what an answer takes, in the order in which one can know it."""
    size, hdu = os.stat(path).st_size, given["hdu"]
    if ask == "header":
        values, begin = _layout(path, size, hdu)
        return [(values["at"], begin)]
    if ask == "slice":
        begin, stride, _, _ = _fields(path, size, hdu, tuple(given["names"]))
        return [(begin + given["start"] * stride, begin + given["stop"] * stride)]
    packed = _packed(path, size, hdu)
    if ask == "image" and packed:
        return [(packed.start, packed.start + packed.size)]
    if ask == "image":
        begin, shape, dtype, _ = _scaled(path, size, hdu)
        return [(begin, begin + int(np.prod(shape)) * np.dtype(dtype).itemsize)]
    if ask == "cutouts" and packed:
        tiles = packed.tiles(given["corners"], given["size"])
        places = packed.places[tiles]
        return [(packed.row(tiles[0]), packed.row(tiles[-1] + 1)), (int(places.min()), int(places.max()))]
    raise NotImplementedError


@_same
def _pixels(path, size, hdu):
    """(where they begin, their shape and dtype)"""
    start, shape, dtype, scale = _scaled(path, size, hdu)
    if scale != (1, 0):
        raise NotImplementedError("only plain numbers")
    return start, shape, dtype


@_same
def _scaled(path, size, hdu):
    """The same and (times, plus)"""
    header, start = _layout(path, size, hdu)
    scale, dtype = (float(header.get("BSCALE", 1)), float(header.get("BZERO", 0))), PIXELS[int(header["BITPIX"])]
    if "ZIMAGE" in header or "TFIELDS" in header or "BLANK" in header or (scale != (1, 0) and dtype != "i2"):
        raise NotImplementedError("only plain numbers, or scaled ones of 16 bits")
    return start, [int(header[f"NAXIS{i}"]) for i in range(int(header["NAXIS"]), 0, -1)], dtype, scale


@dataclass(frozen=True)
class Packed:
    """Where a compressed image lies in its file."""

    header: int  # where that begins
    start: int  # of the table that has a row for each tile
    stride: int  # bytes in such a row
    size: int  # bytes of the table and of all tiles
    places: np.ndarray  # (first, last + 1) byte of each tile
    tile: tuple  # height, width
    across: int  # tiles in a row

    def row(self, tile):
        return self.start + tile * self.stride

    def tiles(self, corners, size):
        """The numbers of the tiles that boxes at `corners` (y, x) need, in their order."""
        spans = [
            [range(low // step, (low + size - 1) // step + 1) for low, step in zip(c, self.tile, strict=True)]
            for c in corners
        ]
        return sorted({y * self.across + x for down, right in spans for y in down for x in right})


@_same
def _packed(path, size, hdu):
    """A Packed, or None for other images."""
    header, start = _layout(path, size, hdu)
    if "ZIMAGE" not in header:
        return None
    _, stride, n, columns = _table(path, size, hdu)
    offset, _, _, kind = columns["COMPRESSED_DATA"]
    with open(path, "rb") as file:
        file.seek(start)
        rows = np.frombuffer(file.read(n * stride), "u1").reshape(n, stride)
    pairs = rows[:, offset : offset + WIDTHS[kind]].copy().view(">i4" if kind == "P" else ">i8").astype("i8")
    first = _heap(path, size, hdu) + pairs[:, 1]
    width, tile = int(header["ZNAXIS1"]), (int(header.get("ZTILE2", 1)), int(header.get("ZTILE1", header["ZNAXIS1"])))
    places = np.stack([first, first + pairs[:, 0]], axis=1)
    return Packed(header["at"], start, stride, _bytes(header), places, tile, -(-width // tile[1]))


@_same
def _table(path, size, hdu):
    """(where the rows begin, the bytes in a row, how many there are, {name: (offset, dtype, shape in a row, kind)}).
    The kind is empty for plain numbers.
    """
    header, start = _layout(path, size, hdu)
    if header["XTENSION"] != "BINTABLE":
        raise NotImplementedError("only binary tables")
    place, columns = 0, {}
    for i in range(1, int(header["TFIELDS"]) + 1):
        count, letter = re.match(r"(\d*)([A-Z])", header[f"TFORM{i}"]).groups()
        count, kind, dtype = int(count or 1), letter, LETTERS.get(letter, "u1")
        shape = () if count == 1 else (count,)
        if sizes := header.get(f"TDIM{i}"):
            shape = tuple(int(length) for length in reversed(sizes.strip("() ").split(",")))
        if letter in LETTERS:
            kind, zero = "", float(header.get(f"TZERO{i}", 0))
            if zero and zero == (-128 if letter == "B" else 1 << (8 * np.dtype(dtype).itemsize - 1)):
                kind, dtype = "sign", dtype.replace("i", "u") if letter != "B" else "i1"
            elif zero:
                kind = "scaled"
            if float(header.get(f"TSCAL{i}", 1)) != 1 or f"TNULL{i}" in header:
                kind = "scaled"
        elif letter == "A" and f"TDIM{i}" not in header:
            dtype, shape = f"S{count}", ()
        columns[header[f"TTYPE{i}"]] = place, dtype, shape, kind
        place += (count + 7) // 8 if letter == "X" else count * WIDTHS.get(letter, 1)
    return start, int(header["NAXIS1"]), int(header["NAXIS2"]), columns


@_same
def _fields(path, size, hdu, names):
    """The same with [(offset, dtype, shape in a row), ...] of some columns, which have to be plain numbers."""
    start, stride, n, columns = _table(path, size, hdu)
    if missing := [name for name in names if columns[name][3]]:
        raise NotImplementedError(f"only plain numbers, and not {', '.join(missing)}")
    return start, stride, n, [columns[name][:3] for name in names]


@_same
def _ragged(path, size, hdu, name):
    """(where the rows begin, the bytes in a row, how many there are, the field that says where the items of a row are,
    their dtype)"""
    start, stride, n, columns = _table(path, size, hdu)
    offset, _, _, kind = columns[name]
    header = _layout(path, size, hdu)[0]
    items = re.match(r"1?[PQ]([A-Z])", header[f"TFORM{list(columns).index(name) + 1}"])
    if not items or items[1] not in LETTERS:
        raise NotImplementedError("only rows of numbers")
    return start, stride, n, (offset, "i4" if kind == "P" else "i8", (2,)), LETTERS[items[1]]


@_same
def _heap(path, size, hdu):
    """Where the items of a table with rows of different lengths begin."""
    header, start = _layout(path, size, hdu)
    return start + int(header.get("THEAP", int(header["NAXIS1"]) * int(header["NAXIS2"])))


@_same
def _bytes_of_heap(path, size, hdu):
    return int(_layout(path, size, hdu)[0]["PCOUNT"])


def _bytes(header):
    """How long the data are, with what fills the last block."""
    lengths = [int(header[f"NAXIS{i}"]) for i in range(1, int(header["NAXIS"]) + 1)]
    count = int(np.prod(lengths, dtype=int)) if lengths else 0
    size = (count + int(header.get("PCOUNT", 0))) * abs(int(header["BITPIX"])) // 8
    return -(-size // BLOCK) * BLOCK


def _find(path, wanted):
    """Read headers up to the wanted one. It understands only what plain files have."""
    with open(path, "rb") as file:
        for hdu in range(wanted + 1):
            values, ended = {"at": file.tell()}, False
            while not ended:
                block = file.read(BLOCK).decode("latin-1")
                if len(values) == 1 and not block.startswith(("SIMPLE  ", "XTENSION")):
                    raise NotImplementedError("only plain files")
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
            file.seek(start + _bytes(values))
