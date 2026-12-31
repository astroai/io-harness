"""Where damage hurts a store: in the metadata, at the beginning of a chunk, and in the index at the end of a shard."""


def places(content):
    if content[:1] == b"{":
        return [(0, len(content))]
    end = len(content)
    return [(0, 64), (0, 64), (max(0, end - 2048), end), (max(0, end - 64), end)]


def edit(path, chance):
    """Write other numbers over an array with zarr-python. Tells what is new, or None if there is nothing to change."""
    import numpy as np
    import zarr

    some = np.random.default_rng(chance.getrandbits(64))
    group = zarr.open_group(path, mode="r+", use_consolidated=False)
    found = [name for name, array in group.members(max_depth=None) if _is_plain(array)]
    if not found:
        return None
    name = max(chance.sample(sorted(found), min(3, len(found))), key=lambda one: group[one].size)
    array = group[name]
    first = chance.randrange(array.shape[0])
    most = min(array.shape[0] - first, max(1, (1 << 24) * array.shape[0] // array.size))
    length = chance.choice((1, min(10, most), most))
    rows = slice(first, first + length)
    values = array[rows]
    if chance.random() < 0.5:
        values = some.permutation(values.ravel()).reshape(values.shape)
    elif values.dtype.kind == "f":
        values = some.normal(size=values.shape)
    else:
        values = some.integers(0, 100, values.shape)
    array[rows] = values.astype(array.dtype)
    return f"{length} rows of {name} from {first} on written anew"


def _is_plain(array):
    return getattr(array, "ndim", 0) and array.size and array.dtype.kind in "iuf"
