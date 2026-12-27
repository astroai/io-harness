"""Files that are right but unlike the real ones: numbers of any kind, and each way to store them that is common."""

import math

import h5py
import hdf5plugin
import numpy as np

from io_harness.noise import deflated, varied

DATASET, WHOLE = "train", "Fashion-MNIST: whole dataset"
ROWS, MANY = "Fashion-MNIST: 256 random rows", 60_000  # is about a dataset with so many
TYPES = ("u1", "u1", "i2", "i4", "i8", "u2", "u4", "u8", "i1", "f2", "f4", "f8", ">i2", ">u4", ">f4", ">f8")
LARGEST = 1 << 21  # numbers


def write(folder, chance):
    is_long, is_rows = chance.random() < 0.15, chance.random() < 0.3
    shape = (MANY, *_shape(chance, LARGEST // MANY)) if is_rows else _shape(chance, LARGEST)
    dtype = np.dtype(chance.choice(TYPES))
    is_nested = chance.random() < 0.08
    if is_nested:  # few elements, each of them an array, from some bytes to 32 MB
        size = 2 ** chance.uniform(*chance.choice(((4, 23), (4, 23), (23, 25))))
        height = max(1, int((size / dtype.itemsize) ** chance.uniform(0, 0.7)))
        element = height, max(1, int(size / dtype.itemsize / height))
        shape = (chance.randint(1, min(50, max(4, int(LARGEST / size)))), *element)
        is_long = is_rows = False
    if is_long:  # a few long chunks of the noise of a camera, which are blocks of thousands of literals for DEFLATE
        is_rows, shape, dtype = False, (chance.randint(4, 12), 1 << chance.randint(17, 20)), np.dtype("u1")
    numbers, about = varied(chance, shape, dtype.newbyteorder("="), "echoes" if is_long else None)
    numbers = numbers.astype(dtype)
    path = folder / "varied.h5"
    version = chance.choice(("earliest", "v110", "latest"))
    with h5py.File(path, "w", libver=(version, "latest")) as file:
        plain = _whole, *[_filtered] * 3, *[_own_chunks] * 2
        store = _nested if is_nested else _own_chunks if is_long else chance.choice(plain)
        how = store(file, numbers, chance, *([(1, shape[1])] if is_long else []))
    about = f"{dtype.str} {'x'.join(map(str, shape))}, {about}, from version {version} on, {how}"
    return path, about, [ROWS, WHOLE] if is_rows else [WHOLE]


def _shape(chance, largest):
    left, shape = chance.uniform(0, math.log2(largest)), []
    for i in range(count := chance.choice((1, 1, 2, 2, 3, 4))):
        size = left if i == count - 1 else left * chance.uniform(0.1, 0.7)
        shape.append(max(1, int(2**size)))
        left -= size
    chance.shuffle(shape)
    return tuple(shape)


def _chunks(chance, shape):
    """Any shape of the chunks, but not more than a few thousand of them."""
    chunks = [max(1, round(size / 2 ** chance.uniform(0, 5))) for size in shape]
    while math.prod(-(-a // b) for a, b in zip(shape, chunks, strict=True)) > 3000:
        chunks = [min(2 * b, a) for a, b in zip(shape, chunks, strict=True)]
    return tuple(chunks)


def _more(chance, shape):
    """What decides how the file finds its chunks, and what is there without a chunk."""
    more = {"chunks": _chunks(chance, shape)}
    if chance.random() < 0.4:
        more["maxshape"] = tuple(chance.choice((None, size, 3 * size)) for size in shape)
        sizes = zip(more["chunks"], shape, more["maxshape"], strict=True)
        more["chunks"] = tuple(  # a chunk may go past the end of what can grow
            chance.randint(size, 3 * size) if limit is None and chance.random() < 0.2 else length
            for length, size, limit in sizes
        )
    if chance.random() < 0.3:
        more["fillvalue"] = chance.randint(0, 100)
    return more


def _whole(file, numbers, chance):
    file.create_dataset(DATASET, data=numbers)
    return "without chunks"


def _nested(file, numbers, chance):
    """With a type whose elements are arrays."""
    more = {}
    if chance.random() < 0.5:
        more = {"chunks": (chance.randint(1, len(numbers)),), "shuffle": chance.random() < 0.5}
        more |= chance.choice(({}, {"compression": "gzip", "compression_opts": chance.randint(1, 9)}))
    dataset = file.create_dataset(DATASET, numbers.shape[:1], np.dtype((numbers.dtype, numbers.shape[1:])), **more)
    dataset[...] = numbers
    return f"elements that are arrays, {', '.join(f'{name} {value}' for name, value in more.items()) or 'plain'}"


def _filtered(file, numbers, chance):
    """With the filters of the HDF5 library and of its plugins. Some chunks may be missing."""
    more = _more(chance, numbers.shape)
    level = chance.randint(1, 9)
    codecs = {
        "none": {},
        "gzip": {"compression": "gzip", "compression_opts": level},
        "lzf": {"compression": "lzf"},
        "bitshuffle": hdf5plugin.Bitshuffle(cname=chance.choice(("none", "lz4", "zstd"))),
        "lz4": hdf5plugin.LZ4(),
        "zstd": hdf5plugin.Zstd(clevel=level),
        "blosc": hdf5plugin.Blosc(
            cname=chance.choice(("blosclz", "lz4", "lz4hc", "zlib", "zstd")), clevel=level, shuffle=chance.randrange(3)
        ),
    }
    codec = chance.choice(("none", "gzip", "gzip", "gzip", *codecs))
    if codec in ("none", "gzip", "lzf"):
        more |= {"shuffle": chance.random() < 0.5, "fletcher32": chance.random() < 0.3}
        if numbers.dtype.kind in "iu" and chance.random() < 0.2:
            more |= {"scaleoffset": 0, "fletcher32": False}
    dataset = file.create_dataset(DATASET, numbers.shape, numbers.dtype, **more, **codecs[codec])
    if missing := chance.random() < 0.2:
        part = tuple(slice(chance.randint(0, size // 2), chance.randint(size // 2, size)) for size in numbers.shape)
        dataset[part] = numbers[part]
    else:
        dataset[...] = numbers
    settings = ", ".join(f"{name} {value}" for name, value in more.items())
    return f"{codec} {level}, {settings}{', only a part is written' * missing}"


def _own_chunks(file, numbers, chance, chunks=None):
    """Streams of DEFLATE with any settings, for which the HDF5 library has only the level."""
    more = _more(chance, numbers.shape) | {"shuffle": chance.random() < 0.5}
    more["chunks"] = chunks or more["chunks"]
    dataset = file.create_dataset(DATASET, numbers.shape, numbers.dtype, compression="gzip", **more)
    hows = []
    for corner in np.ndindex(*(-(-a // b) for a, b in zip(numbers.shape, dataset.chunks, strict=True))):
        start = tuple(i * b for i, b in zip(corner, dataset.chunks, strict=True))
        part = numbers[tuple(slice(a, a + b) for a, b in zip(start, dataset.chunks, strict=True))]
        chunk = np.zeros(dataset.chunks, numbers.dtype)
        chunk[tuple(map(slice, part.shape))] = part
        content = chunk.tobytes()
        if more["shuffle"] and numbers.itemsize > 1:
            content = np.frombuffer(content, "u1").reshape(-1, numbers.itemsize).T.tobytes()
        stream, how = deflated(chance, content, wrapper=0)
        hows.append(how)
        dataset.id.write_direct_chunk(start, stream)
    settings = ", ".join(f"{name} {value}" for name, value in more.items())
    return f"own gzip, {settings}, {'; '.join(hows[:12])}"
