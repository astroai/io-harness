"""Small helpers for readers whose library returns arrays of NumPy."""

import zlib

import numpy as np


def native(array):
    """An array that the caller owns, with neighbouring items and the byte order of the machine, as tensors need it. It
    is a copy only if the library did not make such an array itself.
    """
    array = np.asarray(array)
    owner = array if array.base is None else array.base
    is_own = type(owner) is np.ndarray and owner.flags.owndata and owner.nbytes == array.nbytes
    if is_own and array.flags.c_contiguous and array.dtype.isnative:
        return array
    return array.astype(array.dtype.newbyteorder("="), order="C")


def native_columns(found):
    """The same for an array with fields, as {name: column}. An array without fields stays one."""
    return {name: native(found[name]) for name in found.dtype.names} if found.dtype.names else native(found)


def without_blanks(columns):
    """The same columns, and text without the blanks at its end."""
    return {
        name: np.char.rstrip(values) if getattr(values, "dtype", np.dtype("O")).kind in "SU" else values
        for name, values in columns.items()
    }


def as_rows(columns):
    """One array with the fields of all columns, as some libraries want a table."""
    columns = {name: np.asarray(values) for name, values in columns.items()}
    fields = [(name, values.dtype, values.shape[1:]) for name, values in columns.items()]
    rows = np.empty(len(next(iter(columns.values()))), fields)
    for name, values in columns.items():
        rows[name] = values
    return rows


def varied(chance, shape, dtype):
    """Numbers that pack well or badly, and what they are: noise of any width, few values, steps, or what repeats."""
    some, dtype, size = np.random.default_rng(chance.getrandbits(64)), np.dtype(dtype), int(np.prod(shape))
    kind = chance.choice(
        ("noise", "noise", "noise", "bytes", "sparse", "few", "steps", "repeated", "echoes", "echoes", "one value")
    )
    bits = 8 * dtype.itemsize if dtype.kind in "ui" else 24
    width = 2 ** chance.uniform(0, bits - 2)
    low, high = (np.iinfo(dtype).min, np.iinfo(dtype).max) if dtype.kind in "ui" else (-(2.0**60), 2.0**60)
    middle = chance.choice((0, 0, 100, 2 ** (bits - 3)))
    if kind == "bytes":
        if dtype.kind in "ui":
            return some.integers(low, high, size, dtype, endpoint=True).reshape(shape), "random bytes"
        kind = "noise"  # random bytes can be no number at all
    if kind == "noise":
        values = some.normal(middle, width, size)
    elif kind == "echoes":  # long blocks of literals, and now and then a match from far away
        width, middle = 2 ** chance.uniform(3, 5), 2 ** (min(bits, 16) - 2)
        values = some.normal(middle, width, size)
        for at in range(32_768, size - 8, chance.randint(50, 5000)):
            start, length = at - chance.randint(1, 32_768), chance.randint(1, 8)
            values[at : at + length] = values[start : start + length]
    elif kind == "sparse":
        values = np.where(some.random(size) < 0.02, some.normal(middle, width, size), middle)
    elif kind == "few":
        values = some.normal(middle, width, 6)[some.geometric(chance.uniform(0.2, 0.9), size) % 6]
    elif kind == "steps":
        values = middle + np.arange(size) * chance.uniform(0, 3) + some.normal(0, chance.uniform(0, 2), size)
    elif kind == "repeated":
        values = np.resize(some.normal(middle, width, chance.randint(1, 40_000)), size)
    else:
        values = np.full(size, float(middle))
    if dtype.kind in "ui":
        values = np.clip(np.rint(values), low, float(high) * (1 - 2**-50) if bits == 64 else high)
    return values.astype(dtype).reshape(shape), f"{kind} of width {width:.3g} around {middle}"


def deflated(chance, content, wrapper):
    """The same bytes as DEFLATE with any settings, and what those are. `wrapper` is 0 for zlib and 16 for gzip."""
    strategies = "DEFAULT_STRATEGY", "DEFAULT_STRATEGY", "DEFAULT_STRATEGY", "FILTERED", "HUFFMAN_ONLY", "RLE", "FIXED"
    strategy, level = chance.choice(strategies), chance.randint(1, 9)
    window, memory = chance.choice((15, 15, 15, chance.randint(9, 14))), chance.choice((8, 8, 9, chance.randint(1, 9)))
    packer = zlib.compressobj(level, zlib.DEFLATED, wrapper + window, memory, getattr(zlib, f"Z_{strategy}"))
    parts, at = [], 0
    while chance.random() < 0.2 and at < len(content):
        end = chance.randint(at, len(content))
        parts += [packer.compress(content[at:end]), packer.flush(chance.choice((zlib.Z_SYNC_FLUSH, zlib.Z_FULL_FLUSH)))]
        at = end
    parts += [packer.compress(content[at:]), packer.flush()]
    return b"".join(
        parts
    ), f"level {level}, {strategy}, window {window}, memory {memory}, {len(parts) // 2 - 1} flushes"
