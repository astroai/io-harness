"""What can be asked about any store of Zarr, see io_harness/sweep.py: what is in it, and of each kind of array one or
more, whole and in parts. A store can be here without most of its chunks, which then have the fill value. So the parts
that are asked for touch a chunk that is here.
"""

import math
from pathlib import Path

import zarr

from io_harness import plans
from io_harness.zarr.readers.zarr import _named, store_of

ICE = 4_000_000  # bytes of an array in a store of Icechunk that is here in full. Of others, the middle chunk is here


def questions(path, chance):
    zarr.config.set({"array.rectilinear_chunks": True})
    yield {"title": "all arrays", "ask": "about"}
    yield {"title": "all attributes", "ask": "attributes"}
    members = zarr.open_group(store_of(path), mode="r").members(max_depth=None)
    found = [(name, one) for name, one in members if hasattr(one, "shape")]
    is_ice = (Path(path) / "snapshots").is_dir()
    for name, array in plans.of_each_kind(chance, sorted(found, key=lambda one: one[0]), _kind):
        if is_ice and array.nbytes > ICE and not _is_whole(array, chance):
            yield from _middle(name, array, chance)
        else:
            yield from _about(Path(path) / name, name, array, chance)


def _kind(thing):
    array, how = thing[1], thing[1].metadata.to_dict()
    codecs = str(how.get("codecs") or [how.get("compressor"), how.get("filters")])
    size = array.nbytes and int(math.log(array.nbytes, 1000))
    return str(array.dtype), codecs, array.ndim, how.get("order"), str(how["fill_value"]), size


def _about(folder, name, array, chance):
    given = {"name": name}
    if _named(array.dtype) == "text":
        if array.size < 1_000_000:
            yield {"title": f"texts {name}", "ask": "texts", "given": given}
        return
    if array.dtype.kind not in "biufcmM":
        return
    size, shape = array.dtype.itemsize, array.shape
    if array.nbytes < plans.WHOLE:
        yield {"title": f"all of {name}", "ask": "array", "given": given}
    if array.size < 2:
        return
    near = _chunk(folder, array, chance)
    yield {"title": f"a part of {name}", "ask": "part", "given": given | plans.box(chance, shape, size, near)}
    opened = {"opened": ["open", given | {"keep": 0}]}
    steps = plans.box(chance, shape, size, near, steps=True)
    yield {"title": f"a box with steps of {name}", "ask": "box", "given": steps} | opened
    yield {"title": f"8 boxes of {name}", "ask": "boxes", "given": plans.boxes(chance, shape, size, 8, near)} | opened
    if some := plans.rows(chance, shape, size, 8):
        if near:
            some[::2] = [near[0]] * 4
        yield {"title": f"8 rows of {name}", "ask": "rows", "given": {"rows": some}} | opened
    places = [[chance.randrange(length) for length in shape] for _ in range(50)]
    if array.nbytes < 4 * plans.WHOLE:  # the truth reads all that is between them
        yield {"title": f"50 points of {name}", "ask": "points", "given": {"places": places}} | opened


def _is_whole(array, chance):
    """Whether numbers at many random places can be read."""
    try:
        for _ in range(20):
            array[tuple(chance.randrange(length) for length in array.shape)]
    except Exception:  # each library has its own for a file that is not there
        return False
    return True


def _middle(name, array, chance):
    """About the chunk or shard in the middle."""
    first = [length // 2 // size * size for length, size in zip(array.shape, array.shards or array.chunks, strict=True)]
    ends = zip(first, array.shards or array.chunks, array.shape, strict=True)
    shape, size = [min(size, length - a) for a, size, length in ends], array.dtype.itemsize

    def moved(given):
        more = {key: [a + b for a, b in zip(given[key], first, strict=True)] for key in ("start", "stop")}
        return given | more

    given = {"name": name}
    yield {"title": f"a part of {name}", "ask": "part", "given": given | moved(plans.box(chance, shape, size))}
    opened = {"opened": ["open", given | {"keep": 0}]}
    steps = moved(plans.box(chance, shape, size, steps=True))
    yield {"title": f"a box with steps of {name}", "ask": "box", "given": steps} | opened
    boxes = plans.boxes(chance, shape, size)
    boxes["starts"] = [[a + b for a, b in zip(start, first, strict=True)] for start in boxes["starts"]]
    yield {"title": f"8 boxes of {name}", "ask": "boxes", "given": boxes} | opened
    places = [[a + chance.randrange(length) for a, length in zip(first, shape, strict=True)] for _ in range(50)]
    yield {"title": f"50 points of {name}", "ask": "points", "given": {"places": places}} | opened


def _chunk(folder, array, chance):
    """A place in one of the chunks, or shards, that are here. None if there is none, or if they have many sizes."""
    try:
        sizes = array.shards or array.chunks
    except NotImplementedError:
        return None
    places = []
    for file in folder.rglob("*"):
        numbers = str(file.relative_to(folder)).replace("/", ".").removeprefix("c.").split(".")
        if len(numbers) == len(sizes) and all(one.isdecimal() for one in numbers) and file.is_file():
            places.append([int(one) * size for one, size in zip(numbers, sizes, strict=True)])
    if not places:
        return None
    place = chance.choice(sorted(places))
    return [chance.randrange(a, max(a + 1, min(a + b, c))) for a, b, c in zip(place, sizes, array.shape, strict=True)]
