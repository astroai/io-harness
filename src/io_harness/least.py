"""The least work for plain numbers, in C: what the machine needs when a library adds nothing. See least.c.

It is right about the numbers, so its answers are compared like all others. A reader that is about as fast has no way to
become much faster, unless it does without the copy.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from io_harness import data

SOURCE = Path(__file__).with_name("least.c")
FLAGS = ["-std=gnu17", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC", "-pthread"]


class Field(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("offset", "items", "size")] + [("to", ctypes.c_void_p)]


@functools.cache
def _library():
    version = hashlib.sha256(SOURCE.read_bytes() + repr(FLAGS).encode()).hexdigest()[:12]
    built = data.folder() / f"least-{version}.so"
    if not built.exists():
        built.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=built.parent) as folder:
            part = Path(folder) / "least.so"
            subprocess.run([os.environ.get("CC", "cc"), *FLAGS, "-o", part, SOURCE], check=True)
            part.replace(built)
    return ctypes.CDLL(str(built))


def _checked(failed, path):
    if failed:
        raise OSError(f"cannot read or write {path}")


def rows(path, start, stride, n, fields, threads=1, big_endian=True):
    """[array of n rows, ...] of fields (offset in the row, dtype, shape of a row) in `n` rows of `stride` bytes."""
    answer = [np.empty((n, *shape), dtype) for _, dtype, shape in fields]
    sign = 1 if big_endian else -1
    described = (Field * len(fields))(
        *(
            Field(offset, int(np.prod(shape, dtype=int)), sign * np.dtype(dtype).itemsize, out.ctypes.data)
            for (offset, dtype, shape), out in zip(fields, answer, strict=True)
        )
    )
    call = _library().least_rows
    call.argtypes = [ctypes.c_char_p, *[ctypes.c_int64] * 3, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    _checked(call(os.fsencode(path), start, stride, n, described, len(fields), threads), path)
    return answer


def numbers(path, start, shape, dtype, threads=1, big_endian=True):
    """One array of neighbouring numbers."""
    dtype = np.dtype(dtype)
    n = int(np.prod(shape, dtype=int))
    (answer,) = rows(path, start, dtype.itemsize, n, [(0, dtype, ())], threads, big_endian)
    return answer.reshape(shape)


def boxes(path, start, across, dtype, corners, size):
    """Boxes [n, size, size] at `corners` (y, x) from an image with `across` big-endian numbers in a row."""
    answer = np.empty((len(corners), size, size), dtype)
    corners = np.asarray(corners, "i8")
    call = _library().least_boxes
    call.argtypes = [
        *[ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p],
        *[ctypes.c_int64] * 3,
        ctypes.c_void_p,
    ]
    place = [corners.ctypes.data, len(corners), size, size, answer.ctypes.data]
    _checked(call(os.fsencode(path), start, across, answer.itemsize, *place), path)
    return answer


def content(path, start, n):
    """Some bytes of a file, as they are."""
    answer = np.empty(n, "u1")
    call = _library().least_bytes
    call.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    _checked(call(os.fsencode(path), start, n, answer.ctypes.data), path)
    return answer


def write(path, header, array, padding):
    """A new file with a header, big-endian numbers, and some zeros."""
    call = _library().least_write
    call.argtypes = [
        *[ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int],
        ctypes.c_int64,
    ]
    place = [array.ctypes.data, array.size, array.itemsize, padding]
    _checked(call(os.fsencode(path), header, len(header), *place), path)
