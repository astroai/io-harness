"""Numbers, and streams of packed bytes, that the varied.py of a family can put into its files."""

import functools
import importlib.util
import zlib

import numpy as np


def varied(chance, shape, dtype, kind=None):
    """Numbers that pack well or badly, and what they are: noise of any width, few values, steps, or what repeats."""
    some, dtype, size = np.random.default_rng(chance.getrandbits(64)), np.dtype(dtype), int(np.prod(shape))
    kind = kind or chance.choice(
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
            start, length = at - chance.randint(chance.choice((1, 16_384)), 32_768), chance.randint(3, 8)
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
    """The same bytes as DEFLATE by one of several packers, and which with what settings. `wrapper` is 0 for zlib and 16
    for gzip. libdeflate makes blocks of any length and ISA-L short ones, which zlib never does.
    """
    packer = chance.choice(("zlib", "zlib", "zlib", "libdeflate", "libdeflate", "ISA-L"))
    if packer == "libdeflate" and _is_here("deflate"):
        import deflate

        level = chance.randint(1, 12)
        return bytes((deflate.gzip_compress if wrapper else deflate.zlib_compress)(content, level)), f"{packer} {level}"
    if packer == "ISA-L" and _is_here("isal"):
        from isal import isal_zlib

        level = chance.randint(0, 3)
        packer_ = isal_zlib.compressobj(level, zlib.DEFLATED, wrapper + 15)
        return packer_.compress(content) + packer_.flush(), f"{packer} {level}"
    return _zlib(chance, content, wrapper)


@functools.cache
def _is_here(name):
    return importlib.util.find_spec(name) is not None


def _zlib(chance, content, wrapper):
    strategies = "DEFAULT_STRATEGY", "DEFAULT_STRATEGY", "DEFAULT_STRATEGY", "FILTERED", "HUFFMAN_ONLY", "RLE", "FIXED"
    strategy, level = chance.choice(strategies), chance.randint(1, 9)
    window, memory = chance.choice((15, 15, 15, chance.randint(9, 14))), chance.choice((8, 8, 9, chance.randint(1, 9)))
    is_usual = chance.random() < 0.5
    if is_usual:
        strategy, window, memory = "DEFAULT_STRATEGY", 15, chance.choice((8, 9))
    packer = zlib.compressobj(level, zlib.DEFLATED, wrapper + window, memory, getattr(zlib, f"Z_{strategy}"))
    parts, at = [], 0
    while not is_usual and chance.random() < 0.2 and at < len(content):
        end = chance.randint(at, len(content))
        parts += [packer.compress(content[at:end]), packer.flush(chance.choice((zlib.Z_SYNC_FLUSH, zlib.Z_FULL_FLUSH)))]
        at = end
    parts += [packer.compress(content[at:]), packer.flush()]
    how = f"zlib {level}, {strategy}, window {window}, memory {memory}, {len(parts) // 2 - 1} flushes"
    return b"".join(parts), how
