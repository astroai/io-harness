"""Files that are right but unlike the real ones: numbers of any kind, and each way to store them that is common."""

import math
import warnings
from itertools import pairwise

import asdf
import numpy as np

from io_harness.noise import varied

QUESTION, ARRAY = "Plain: an image without compression", "data"
TYPES = ("u1", "u1", "i2", "i4", "i8", "u2", "u4", "u8", "i1", "f2", "f4", "f8", ">i2", ">u4", ">f4", ">f8")
CODECS = (None, "zlib", "zlib", "bzp2", "lz4", "lz4", "lz4f", "zstd", "blsc")
LARGEST, SMALL = 1 << 21, 500  # numbers, and how many fit into the tree


def write(folder, chance):
    warnings.simplefilter("ignore")
    is_inline = chance.random() < 0.1
    shape = _shape(chance, SMALL if is_inline else LARGEST)
    dtype = np.dtype(chance.choice(TYPES))
    if is_inline:  # the tree has decimals, and says no byte order of theirs
        dtype = np.dtype(chance.choice(("i4", "i8", "f8")))
    numbers, about = varied(chance, shape, dtype.newbyteorder("="))
    numbers, layout = (numbers, "in the tree") if is_inline else _laid(chance, numbers.astype(dtype))
    codec, more = None if is_inline else chance.choice(CODECS), {}
    if codec == "lz4" and chance.random() < 0.4:
        more = {"compression_block_size": 1 << chance.randint(12, 23)}
    beside = np.arange(chance.randint(1, 5000))  # a block before that of the array, or behind it
    tree = {"beside": beside, ARRAY: numbers} if chance.random() < 0.5 else {ARRAY: numbers, "beside": beside}
    file = asdf.AsdfFile(tree)
    if is_inline:
        file.set_array_storage(file[ARRAY], "inline")
    elif codec:
        file.set_array_compression(file[ARRAY], codec, **more)
    path = folder / "varied.asdf"
    is_padded, has_index = chance.random() < 0.3, chance.random() < 0.8
    file.write_to(path, pad_blocks=is_padded, include_block_index=has_index)
    more = "".join(f", {name} {value}" for name, value in more.items())
    more += ", padded" * is_padded + ", without an index" * (not has_index)
    return path, f"{dtype.str} {'x'.join(map(str, shape))}, {about}, {layout}, {codec}{more}", [QUESTION]


def _shape(chance, largest):
    ends = sorted(chance.uniform(0, 1) for _ in range(chance.choice((0, 1, 1, 2, 3))))
    size = chance.uniform(0, math.log2(largest))
    shape = [max(1, int(2 ** (size * (b - a)))) for a, b in pairwise((0, *ends, 1))]
    chance.shuffle(shape)
    return tuple(shape)


def _laid(chance, numbers):
    """The same numbers as a part of a larger array, or in another order, and how."""
    how = chance.choice(("whole", "whole", "whole", "part", "steps", "turned"))
    if how == "whole":
        return numbers, "whole"
    if how == "turned":
        order = chance.sample(range(numbers.ndim), numbers.ndim)
        return np.ascontiguousarray(numbers.transpose(order)).transpose(np.argsort(order)), f"axes in the order {order}"
    steps = [chance.randint(1, 3) if how == "steps" else 1 for _ in numbers.shape]
    if math.prod(steps) * numbers.size > 2 * LARGEST:
        steps = [1] * numbers.ndim
    before = [chance.randint(0, 5) for _ in steps]
    around = [a + step * size + 2 for a, step, size in zip(before, steps, numbers.shape, strict=True)]
    larger = np.zeros(around, numbers.dtype)
    part = tuple(slice(a, a + s * n, s) for a, s, n in zip(before, steps, numbers.shape, strict=True))
    larger[part] = numbers
    return larger[part], f"from {before} on in steps of {steps} of {'x'.join(map(str, around))}"
