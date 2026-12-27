"""Files that are right but unlike those of the archives: numbers of any kind, and each way to pack them."""

import math

import fitsio
import numpy as np

from io_harness.noise import deflated, varied

IMAGE, FIRST, GZ, TABLE, CUTOUTS = (
    "LS10: whole image",  # HDU 1
    "XDF: whole image",  # HDU 0
    "WISE-gz: whole image of a .fits.gz",  # HDU 0
    "LS10-catalogue: whole table, 9,051 rows of 207 columns",  # HDU 1
    "XDF-gzip: open, 200 cutouts",  # HDU 1, whose shape has to be BOXES
)
BOXES = 2048, 2048
INTEGERS, FLOATS = ("u1", "i2", "i4"), ("f4", "f8")
BITPIX = {"u1": 8, "i2": 16, "i4": 32, "f4": -32, "f8": -64}


def write(folder, chance):
    kinds = plain, plain_table, gzipped, gzipped, gzipped, own_tiles, own_tiles, long_tiles, tiles, tiles
    return chance.choice(kinds)(folder, chance)


def _shape(chance, largest=19, dimensions=(1, 2, 2, 2, 3)):
    """Any shape with up to 2**largest pixels."""
    left, shape = chance.uniform(2, largest), []
    for i in range(count := chance.choice(dimensions)):
        size = left if i == count - 1 else left * chance.uniform(0.2, 0.7)
        shape.append(max(1, round(2**size)))
        left -= size
    chance.shuffle(shape)
    return tuple(shape)


def _pixels(chance, shape, types):
    dtype = chance.choice(types)
    pixels, about = varied(chance, shape, dtype)
    if dtype in FLOATS and chance.random() < 0.2:
        pixels.flat[:: chance.randint(2, 1000)] = np.nan
        about += " with NaN"
    return pixels, f"{dtype} {'x'.join(map(str, shape))}, {about}"


def _plain(path, chance):
    pixels, about = _pixels(chance, _shape(chance), (*INTEGERS, *FLOATS, "i8", "i1", "u2", "u4"))
    with fitsio.FITS(str(path), "rw", clobber=True) as file:
        file.write(pixels)
    return about


def _table(path, chance):
    rows, columns = round(2 ** chance.uniform(0, 14)), {}
    for i in range(chance.randint(1, 12)):
        shape = (rows, *chance.choice(((), (), (), (chance.randint(2, 9),))))
        columns[f"c{i}"], _ = varied(chance, shape, chance.choice((*INTEGERS, *FLOATS, "i8", "u2", "u4")))
    columns["text"] = np.array([f"{chance.getrandbits(chance.randint(1, 60)):x}" for _ in range(rows)], "S15")
    with fitsio.FITS(str(path), "rw", clobber=True) as file:
        file.write(columns)
    return f"{rows} rows of {len(columns)} columns"


def plain(folder, chance):
    path = folder / "image.fits"
    return path, _plain(path, chance), [FIRST]


def plain_table(folder, chance):
    path = folder / "table.fits"
    return path, _table(path, chance), [TABLE]


def gzipped(folder, chance):
    make, question = chance.choice(((_plain, GZ), (_plain, GZ), (_table, TABLE)))
    path, source = folder / "packed.fits.gz", folder / "source.fits"
    about = make(source, chance)
    content, how = deflated(chance, source.read_bytes(), wrapper=16)
    path.write_bytes(content)
    return path, f"{about}, .fits.gz of {how}", [question]


def _split(chance, shape):
    """The shape of the tiles: rows, as by default, or any other."""
    if chance.random() < 0.4:
        return (*(1 for _ in shape[1:]), shape[-1])
    return tuple(max(1, min(size, round(size / 2 ** chance.uniform(0, 4)))) for size in shape)


def _hcompress(size, length):
    """The next size that this codec can take, which needs 4 pixels in each direction, also in the last tile."""
    size = max(size, 8)
    while size < length and 0 < length % size < 4:
        size += 1
    return min(size, length)


def long_tiles(folder, chance):
    """A few long tiles of the noise of a camera, which are blocks of thousands of literals for DEFLATE."""
    shape = chance.randint(4, 12), 1 << chance.randint(17, 20)
    pixels, about = varied(chance, shape, "u1", "echoes")
    about = f"u1 {'x'.join(map(str, shape))}, {about}"
    return _own(folder, chance, pixels, about, (1, shape[1]), [IMAGE])


def own_tiles(folder, chance):
    is_cut = chance.random() < 0.3
    shape = BOXES if is_cut else _shape(chance)
    pixels, about = _pixels(chance, shape, (*INTEGERS, *FLOATS))
    size = _split(chance, shape)
    while math.prod(-(-a // b) for a, b in zip(shape, size, strict=True)) > 3000:
        size = tuple(min(2 * b, a) for a, b in zip(shape, size, strict=True))
    return _own(folder, chance, pixels, about, size, [CUTOUTS, IMAGE] if is_cut else [IMAGE])


def _own(folder, chance, pixels, about, size, asked):
    """Tiles of GZIP_1 or GZIP_2 with any settings of DEFLATE, for which cfitsio has only one."""
    codec, big = chance.choice(("GZIP_1", "GZIP_2")), pixels.astype(pixels.dtype.newbyteorder(">"))
    streams, hows = [], []
    for corner in np.ndindex(*(-(-a // b) for a, b in zip(pixels.shape, size, strict=True))):
        content = big[tuple(slice(i * b, (i + 1) * b) for i, b in zip(corner, size, strict=True))].tobytes()
        if codec == "GZIP_2":
            content = np.frombuffer(content, "u1").reshape(-1, big.itemsize).T.tobytes()
        stream, how = deflated(chance, content, wrapper=16)
        streams.append(np.frombuffer(stream, "u1"))
        hows.append(how)
    rows = np.empty(len(streams), [("COMPRESSED_DATA", "O")])
    rows["COMPRESSED_DATA"][:] = streams
    path = folder / "tiles.fits"
    cards = {"ZIMAGE": True, "ZBITPIX": BITPIX[pixels.dtype.str[1:]], "ZNAXIS": pixels.ndim, "ZCMPTYPE": codec}
    cards |= {f"ZNAXIS{i + 1}": length for i, length in enumerate(pixels.shape[::-1])}
    if chance.random() < 0.2:  # a tile may go past the end of the image, and says so
        size = tuple(chance.choice((b, 2 * b, 2**20)) if a <= b else b for a, b in zip(pixels.shape, size, strict=True))
    cards |= {f"ZTILE{i + 1}": length for i, length in enumerate(size[::-1])}
    if pixels.dtype.kind == "f":
        cards["ZQUANTIZ"] = "NONE"
    with fitsio.FITS(str(path), "rw", clobber=True) as file:
        file.write_table(rows)
        for name, value in cards.items():
            file[-1].write_key(name, value)
    return path, f"{about}, {len(streams)} {codec} tiles of {'x'.join(map(str, size))}, {'; '.join(hows[:12])}", asked


def tiles(folder, chance):
    """Tiles as cfitsio makes them, with each of its codecs."""
    codec = chance.choice(("RICE_1", "RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "PLIO_1"))
    is_cut = chance.random() < 0.3
    shape = BOXES if is_cut else _shape(chance, dimensions=(2,) if codec == "HCOMPRESS_1" else (1, 2, 2, 2, 3))
    if codec == "HCOMPRESS_1":
        shape = tuple(max(size, 8) for size in shape)
    pixels, about = _pixels(chance, shape, INTEGERS if codec == "PLIO_1" else (*INTEGERS, *FLOATS, "u2"))
    more = {"compress": codec, "tile_dims": _split(chance, shape)}
    if codec == "PLIO_1":
        pixels = np.abs(pixels.astype("i8")) % 2**24
        pixels = pixels.astype("i4") if pixels.max() > 32767 else pixels.astype("i2")
    if codec == "HCOMPRESS_1":
        more["tile_dims"] = [_hcompress(size, length) for size, length in zip(more["tile_dims"], shape, strict=True)]
    if pixels.dtype.kind == "f":
        more["qlevel"] = chance.choice((0, 1, 4, 16, -abs(float(np.nanstd(pixels[:1]))) / 16 or 4))
        more["qmethod"] = chance.choice(("NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2"))
        more["dither_seed"] = chance.randint(1, 10_000)
        if codec in ("RICE_1", "HCOMPRESS_1") and not more["qlevel"]:
            more["qlevel"] = 4
    path = folder / "tiles.fits"
    with fitsio.FITS(str(path), "rw", clobber=True) as file:
        file.write(pixels, **more)
    settings = ", ".join(f"{name} {value}" for name, value in more.items())
    return path, f"{about}, {settings}", [CUTOUTS, IMAGE] if is_cut else [IMAGE]
