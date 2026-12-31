"""Files that asdf writes from those of the archive, and small ones with what those do not have."""

import datetime
import warnings
from pathlib import Path

import asdf
import numpy as np

SHAPE = (45, 61)
TYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64")
TYPES += ("complex64", "complex128")
CODECS = ("zlib", "bzp2", "lz4", "lz4f", "zstd", "blsc")  # the last three are those of the package asdf-compression
WORDS = ["", "a", "zwölf", "星", "a longer text, with a comma", "tab\tand\nline"]


def _image(source, names):
    with asdf.open(source, ignore_unrecognized_tag=True, ignore_missing_extensions=True) as file:
        return {name: np.asarray(file["roman"][name][...]) for name in names}


def plain(path, source):
    asdf.AsdfFile(_image(source, ("data", "dq"))).write_to(path)


def packed(path, source):
    part = _image(source, ("data",))["data"][:2048, :2048]
    file = asdf.AsdfFile()
    for codec in ("zlib", "bzp2", "lz4"):
        file[codec] = part.copy()  # the library writes the same array only once
        file.set_array_compression(file[codec], codec)
    file.write_to(path)


def numbers(path, source):
    with open(path, "wb") as file:
        np.save(file, _image(source, ("data",))["data"])


def _numbers(dtype, shape=SHAPE, more=0):
    """Numbers of the whole range of a type, and NaN and infinity where it has them."""
    chance = np.random.default_rng(sum(map(ord, dtype)) + more)
    kind = np.dtype(dtype)
    if kind.kind in "iu":
        limits = np.iinfo(kind)
        return chance.integers(limits.min, limits.max, shape, kind, endpoint=True)
    found = chance.normal(size=shape) * (1 + 1j * chance.normal(size=shape) if kind.kind == "c" else 1)
    found.flat[3], found.flat[70] = np.nan, np.inf
    return found.astype(kind)


def _records():
    fields = [("id", "i8"), ("flux", ">f4"), ("name", "S7"), ("word", "U5"), ("box", "i2", (2, 3)), ("good", "?")]
    rows = np.zeros(50, fields)
    rows["id"], rows["flux"] = np.arange(50) - 9, _numbers("float32", 50 * 2)[:50]
    rows["name"] = [f"n{i}" * (i % 3) for i in range(50)]
    rows["word"] = [WORDS[i % 4][:5] for i in range(50)]
    rows["box"], rows["good"] = np.arange(300).reshape(50, 2, 3), np.arange(50) % 3 == 0
    return rows


def corners(path):
    """All types, and arrays that lie in their blocks in another way than their items follow each other."""
    warnings.simplefilter("ignore")
    base = _numbers("float32", (100, 80))
    cube = _numbers("int16", (6, 7, 8))
    masked = _numbers("float32")
    holes = _numbers("int8") > 90
    tree = {name: _numbers(name) for name in TYPES} | {
        "bool": _numbers("int8") > 0,
        "big-endian": _numbers("float32").astype(">f4"),
        "big-endian-complex": _numbers("complex128").astype(">c16"),
        "no-axes": np.array(-1.5),
        "no-rows": np.empty((0, 7), "f4"),
        "one-axis": _numbers("float64", (1000,)),
        "five-axes": _numbers("uint8", (3, 2, 4, 5, 6)),
        "part-of-a-block": base[10:40, 5:60],
        "every-third": base[::3, ::2],
        "same-block": base,
        "other-order": np.asfortranarray(_numbers("float64")),
        "turned": cube.transpose(2, 0, 1),
        "backwards": _numbers("int32")[::-1],
        "words": np.array([WORDS[i % 6] + str(i) * (i % 3) for i in range(50)]),
        "letters": np.array([b"", b"a", b"longest", b"mid"] * 10),
        "word-grid": np.array([WORDS[i % 5] for i in range(42)]).reshape(6, 7),
        "records": _records(),
        "masked": np.ma.array(masked, mask=holes),
        "masked-by-a-number": np.ma.array(np.where(holes, 7, _numbers("int16")), mask=holes),
        "inline-integers": np.arange(-10, 14).reshape(4, 6) * 3,
        "inline-floats": np.array([[0.1, np.nan, -np.inf], [1e300, -0.0, 2.5e-7]]),
        "inline-booleans": np.array([True, False, True]),
        "inline-complex": np.array([1 + 2j, -0.5j]),
        "inline-words": np.array(["one", "zwei", "星"]),
        "in": {"a": [{"list": _numbers("uint16")}, 3]},
        "same-again": base,
    }
    file = asdf.AsdfFile(tree)
    for name in tree:
        if name.startswith("inline"):
            file.set_array_storage(file[name], "inline")
    file.write_to(path)


def blocks(path):
    """All ways to store the same blocks. The names of some arrays are those of `corners`, but they are not the same."""
    warnings.simplefilter("ignore")
    smooth = np.round(200 * np.sin(np.arange(300_000) / 900)).astype("i4").reshape(500, 600)
    file = asdf.AsdfFile({"float32": _numbers("float32", (30, 20), 1), "int16": _numbers("int16", more=1)})
    file.set_array_compression(file["int16"], "zlib")
    for codec in CODECS:
        for name, values in ((codec, smooth + 1), (f"{codec}-noise", _numbers("float32", (300, 500)))):
            file[name] = values.copy()
            file.set_array_compression(file[name], codec)
        file[f"{codec}-empty"] = np.empty((0, 3), "f8")
        file.set_array_compression(file[f"{codec}-empty"], codec)
    file["small-pieces"] = smooth.copy()  # of 64 KB each, where 4 MB is the usual size
    file.set_array_compression(file["small-pieces"], "lz4", compression_block_size=1 << 16)
    file.write_to(path, pad_blocks=True)


def objects(path):
    """What a tree can have beside arrays."""
    day = datetime.datetime(2026, 11, 9, 11, 58, 0, 517000)
    shared = {"a": 1, "b": [1, 2]}
    tree = {
        "whole": [0, -1, 2**62, -(2**62)],
        "floats": [0.1, -0.0, 1e300, 5e-324, 1.0, 1e22, float("inf"), float("-inf"), float("nan")],
        "others": [True, False, None],
        "words": ["", " ", "yes", "no", "null", "~", "1", "1.5", "0x10", "1e5", "2026-11-09", "a: b", "# c", "- d"],
        "letters": [*WORDS, "'", '"', "\\", "\u0085", "🚀", "x" * 5000, " before and after ", "two\n\nlines\n"],
        "days": [day, day.date(), day.replace(microsecond=0)],
        "empty": [{}, [], [[]], [{}]],
        "keys": {"a/b": 1, "with space": 2, "ü": 3, "1": 4, "": 5},
        "shared": [shared, shared],
        "deep": {"a": [[[[{"b": {"c": [1, [2, [3]]]}}]]]]},
    }
    asdf.AsdfFile(tree).write_to(path)


if __name__ == "__main__":
    import sys

    globals()[sys.argv[1]](*map(Path, sys.argv[2:]))
