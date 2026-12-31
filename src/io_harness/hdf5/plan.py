"""What can be asked about any file of HDF5, see io_harness/sweep.py: what is in it, and of each kind of dataset one or
more, whole and in parts. The kind is the type, the filters, the layout and how many axes there are.
"""

import math
from pathlib import Path

import h5py

from io_harness import plans
from io_harness.hdf5 import changes
from io_harness.hdf5.readers.h5py import _is_number, _named, _number, datasets


def questions(path, chance):
    yield {"title": "all attributes", "ask": "attributes"}
    with h5py.File(path) as file:
        every = datasets(file)
        found = [one for one in every if _is_known(one[1])]
        if len(found) == len(every):
            yield {"title": "all datasets", "ask": "about"}
        small = sum(data.nbytes for _, data in found if _is_number(data)) < plans.WHOLE // 4
        if small and 1 < len(found) == len(every):
            yield {"title": "all numbers", "ask": "tree", "given": {"group": ""}}
        if Path(path).stat().st_size < changes.MOST and len(found) == len(every):
            some = [one for one in found if _is_number(one[1]) and one[1].shape and _can_change(one[1])]
            steps = changes.draw(chance, found, some)
            yield {"title": "after some changes", "ask": "change", "given": {"steps": steps}, "look": ["look", {}]}
        for name, data in plans.of_each_kind(chance, found, _kind):
            yield from _about(name, data, chance)


def _is_known(data):
    """h5py has no type for the times of HDF5 (H5T_TIME), which PyTables writes."""
    try:
        return data.dtype is not None
    except TypeError:
        return False


def _can_change(data):
    """Whether it has numbers, and in this file, which a copy of it would not share. Some writers, as netCDF, say that
    nobody has to fill a dataset. What the HDF5 library leaves around the first numbers in such a one can be anything.
    """
    return data.id.get_storage_size() > 0 and not data.is_virtual and not data.external


def _kind(thing):
    data = thing[1]
    make = data.id.get_create_plist()
    filters = tuple(make.get_filter(i)[:1] + make.get_filter(i)[2][:4] for i in range(make.get_nfilters()))
    size = data.nbytes and int(math.log(data.nbytes, 1000))
    return str(_named(data.dtype)), data.dtype.str, filters, make.get_layout(), data.ndim, size, data.is_virtual


def _about(name, data, chance):
    shape, dtype = data.shape, data.dtype
    if shape is None:
        return
    given = {"name": name}
    if h5py.check_string_dtype(dtype):
        if data.size < 1_000_000:
            yield {"title": f"texts {name}", "ask": "texts", "given": given}
    elif _number(dtype).names:
        plain = [one for one in dtype.names if dtype[one].base.kind in "biufc" and dtype[one].metadata is None]
        if data.ndim == 1 and data.nbytes < plans.WHOLE and plain:
            yield {"title": f"fields of {name}", "ask": "fields", "given": given | {"names": plain}}
            some = sorted(chance.sample(plain, min(len(plain), 3)), key=lambda one: chance.random())
            yield {"title": f"some fields of {name}", "ask": "fields", "given": given | {"names": some}}
    elif inner := h5py.check_vlen_dtype(dtype):
        if data.ndim == 1 and data.size < 100_000 and inner.kind in "biufc" and not _is_long(data):
            yield {"title": f"lists {name}", "ask": "lists", "given": given}
            if some := plans.rows(chance, shape, 1000):
                yield _part(f"some lists of {name}", "some_lists", {"rows": some}, given)
    elif _is_number(data) and not dtype.subdtype:
        size = dtype.itemsize
        if data.nbytes < plans.WHOLE:
            yield {"title": f"all of {name}", "ask": "array", "given": given}
        if shape and data.size > 1 and data.nbytes < 4 * plans.WHOLE:  # whose truth is read as a whole
            yield _part(f"a box of {name}", "box", plans.box(chance, shape, size), given)
            yield _part(f"a box with steps of {name}", "box", plans.box(chance, shape, size, steps=True), given)
            yield _part(f"8 boxes of {name}", "boxes", plans.boxes(chance, shape, size), given)
            if some := plans.rows(chance, shape, size):
                yield _part(f"16 rows of {name}", "rows", {"rows": some}, given)


def _is_long(data):
    """Whether the lists have too many numbers to ask for all of them, as far as the first ones tell."""
    some = [len(data[i]) for i in range(min(10, data.size))]
    return sum(some) * data.size > 1 << 28


def _part(title, ask, asked, given):
    return {"title": title, "ask": ask, "given": asked, "opened": ["open", given]}
