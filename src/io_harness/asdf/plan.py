"""What can be asked about any file of ASDF, see io_harness/sweep.py: all that is in the tree, and of each kind of array
one or more, whole and in parts.
"""

import math

import numpy as np

from io_harness import plans
from io_harness.asdf.readers.asdf import _named
from io_harness.asdf.readers.truth import Reader

INLINE = 100_000  # bytes that are written as text
LOOK = {"look": ["look", {}], "rule": "named"}


def questions(path, chance):
    yield {"title": "all arrays", "ask": "about"}
    yield {"title": "the tree", "ask": "tree"}
    yield {"title": "all tags", "ask": "tags"}
    reader = Reader()
    with reader._opened(path) as file:
        found = [
            (name, one.dtype, one.shape, str(file.get_array_compression(one)))
            for name, one in reader._all(file).items()
        ]
        masked = {name for name, *_ in found if np.ma.isMaskedArray(reader._at(file, name)[...])}
    size = sum(map(_bytes, found))
    if 0 < size < plans.WHOLE:
        yield {"title": "all numbers", "ask": "everything"}
    if size < plans.WHOLE and not path.endswith(".fits"):
        codecs = ("input", None, "lz4", "lz4f", "zstd", "zlib", "bzp2", "blsc")
        given = {"codec": chance.choice(codecs), "is_inline": False}
        yield {"title": f"another file with all of it, {given['codec']}", "ask": "rewrite", "given": given} | LOOK
        if size < INLINE:
            given = {"codec": None, "is_inline": True}
            yield {"title": "another file with all of it as text", "ask": "rewrite", "given": given} | LOOK
    for one in plans.of_each_kind(chance, found, lambda one: _kind(one, masked)):
        yield from _about(*one, one[0] in masked, chance)


def _bytes(one):
    return math.prod(one[2]) * one[1].itemsize


def _kind(one, masked):
    _, dtype, shape, codec = one
    return str(dtype), codec, len(shape), one[0] in masked, _bytes(one) and int(math.log(_bytes(one), 1000))


def _about(name, dtype, shape, codec, is_masked, chance):
    kind, size = _named(dtype), dtype.itemsize
    if kind in ("text", "records"):
        if math.prod(shape) < 1_000_000:
            yield {"title": f"{kind} {name}", "ask": "texts" if kind == "text" else kind, "given": {"name": name}}
        return
    if is_masked:
        yield {"title": f"the mask of {name}", "ask": "mask", "given": {"name": name}}
    if math.prod(shape) < 2:
        return
    yield {"title": f"all of {name}", "ask": "arrays", "given": {"names": [name]}}
    given = {"name": name} | plans.box(chance, shape, size)
    yield {"title": f"a part of {name}", "ask": "part", "given": given}
    opened = {"opened": ["open", {"names": [name], "keep": 0}]}
    steps = plans.box(chance, shape, size, steps=True)
    yield {"title": f"a box with steps of {name}", "ask": "box", "given": steps} | opened
    yield {"title": f"8 boxes of {name}", "ask": "boxes", "given": plans.boxes(chance, shape, size)} | opened
    if some := plans.rows(chance, shape, size):
        yield {"title": f"16 rows of {name}", "ask": "rows", "given": {"rows": some}} | opened
