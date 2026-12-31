"""Stores that are right but unlike the real ones: numbers of any kind, and each way to store them that is common."""

import math
import zlib

import numcodecs
import numpy as np
import zarr
from zarr import codecs

from io_harness.noise import deflated, varied

ARRAY = "plain"  # the name that the two questions ask for
QUESTIONS = {2: f"Corners-2: {ARRAY}", 3: f"Corners-3: {ARRAY}"}
TYPES = ("u1", "u1", "i2", "i4", "i8", "u2", "u4", "u8", "i1", "f2", "f4", "f8", ">i2", ">u4", ">f4", ">f8")
BLOSC = ("lz4", "lz4hc", "blosclz", "zlib", "zstd")
LARGEST, MANY = 1 << 21, 1500  # numbers, and chunks


def write(folder, chance):
    shape = _shape(chance)
    dtype, version = np.dtype(chance.choice(TYPES)), chance.choice((2, 3, 3))
    numbers, about = varied(chance, shape, dtype.newbyteorder("="))
    chunks = _chunks(chance, shape)
    path = folder / "varied.zarr"
    fill = chance.choice((0, 0, 1, 100, None))
    how, said = (_second if version == 2 else _third)(chance, dtype, len(shape), chunks)
    group = zarr.create_group(path, zarr_format=version)
    array = group.create_array(ARRAY, shape=shape, chunks=chunks, fill_value=fill, **how)
    if missing := chance.random() < 0.2:
        part = tuple(slice(chance.randint(0, size // 2), chance.randint(size // 2, size)) for size in shape)
        array[part] = numbers[part]
    else:
        array[...] = numbers
    if said.startswith(("gzip", "zlib")) and "shards" not in how:
        said += f", {_own_streams(chance, path / ARRAY)}"
    said += f", fill {fill}{', only a part is written' * missing}"
    shape, chunks = ("x".join(map(str, sizes)) for sizes in (shape, chunks))
    return path, f"version {version}, {dtype.str} {shape} in {chunks}, {about}, {said}", [QUESTIONS[version]]


def _shape(chance):
    left, shape = chance.uniform(0, math.log2(LARGEST)), []
    for i in range(count := chance.choice((1, 1, 2, 2, 3, 4))):
        size = left if i == count - 1 else left * chance.uniform(0.1, 0.7)
        shape.append(max(1, int(2**size)))
        left -= size
    chance.shuffle(shape)
    return tuple(shape)


def _chunks(chance, shape):
    """Any shape, also one that goes past the end of the array."""
    chunks = [max(1, round(size / 2 ** chance.uniform(-0.5, 5))) for size in shape]
    while math.prod(-(-a // b) for a, b in zip(shape, chunks, strict=True)) > MANY:
        chunks = [2 * size for size in chunks]
    return tuple(chunks)


def _second(chance, dtype, axes, chunks):
    level = chance.randint(1, 9)
    known = {
        "none": None,
        "gzip": numcodecs.GZip(level),
        "zlib": numcodecs.Zlib(level),
        "lz4": numcodecs.LZ4(),
        "bz2": numcodecs.BZ2(level),
        "zstd": numcodecs.Zstd(level, checksum=chance.random() < 0.5),
        "blosc": numcodecs.Blosc(chance.choice(BLOSC), level, chance.randrange(3), chance.choice((0, 0, 1 << 14))),
    }
    name = chance.choice((*known, "gzip", "blosc", "blosc"))
    is_shuffled = name != "blosc" and chance.random() < 0.3
    more = {"order": chance.choice("CCF"), "filters": [numcodecs.Shuffle(dtype.itemsize)] if is_shuffled else None}
    more["chunk_key_encoding"] = {"name": "v2", "separator": chance.choice("./")}
    said = f"{name} {known[name]}, order {more['order']}{', shuffled' * is_shuffled}"
    return more | {"dtype": dtype, "compressors": known[name]}, said


def _third(chance, dtype, axes, chunks):
    level = chance.randint(1, 9)
    known = {
        "none": None,
        "gzip": codecs.GzipCodec(level=level),
        "zstd": codecs.ZstdCodec(level=level, checksum=chance.random() < 0.5),
        "blosc": codecs.BloscCodec(
            cname=chance.choice(BLOSC),
            clevel=level,
            shuffle=chance.choice(("noshuffle", "shuffle", "bitshuffle")),
            blocksize=chance.choice((0, 0, 1 << 14)),
        ),
    }
    name = chance.choice(tuple(known))
    order = chance.sample(range(axes), axes)
    is_turned = chance.random() < 0.3
    more = {"filters": [codecs.TransposeCodec(order=order)] if is_turned else None}
    more["chunk_key_encoding"] = {"name": "default", "separator": chance.choice("./")}
    if dtype.itemsize > 1:
        more["serializer"] = codecs.BytesCodec(endian="big" if dtype.byteorder == ">" else "little")
    said = f"{name} {known[name]}{f', axes {order}' * is_turned}"
    if chance.random() < 0.4:
        more["shards"] = tuple(size * chance.randint(1, 4) for size in chunks)
        said += f", in shards of {'x'.join(map(str, more['shards']))}"
    return more | {"dtype": dtype.newbyteorder("="), "compressors": known[name]}, said


def _own_streams(chance, folder):
    """Streams of DEFLATE with any settings, for which zarr-python has only the level."""
    hows = []
    for file in sorted(one for one in folder.rglob("*") if one.is_file() and one.name[-1].isdigit()):
        content = file.read_bytes()
        is_gzip = content.startswith(b"\x1f\x8b")
        stream, how = deflated(chance, zlib.decompress(content, 47), wrapper=16 * is_gzip)
        file.write_bytes(stream)
        hows.append(how)
    return f"own streams: {'; '.join(hows[:12])}"
