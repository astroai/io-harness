"""How a file with visibilities changes while somebody has it open. Damage goes anywhere in it."""


def edit(path, chance):
    """Change numbers with the library of the format: casacore, which moves the values of some columns to other places,
    zarr or h5py. Tells what is new, or None if there is nothing to change.
    """
    if (path / "table.dat").exists():
        return _edit_table(path, chance)
    if path.is_dir():
        return _edit_zarr(path, chance)
    return (_edit_uvh5 if path.suffix == ".uvh5" else _edit_uvfits)(path, chance)


def _edit_table(path, chance):
    import numpy as np
    from casacore import tables

    some = np.random.default_rng(chance.getrandbits(64))
    with tables.table(str(path), readonly=False, ack=False) as table:
        names = ["DATA", "FLOAT_DATA", "CORRECTED_DATA", "FLAG", "UVW", "TIME", "ANTENNA1", "ANTENNA2", "FLAG_ROW"]
        names = [name for name in names if name in table.colnames() and table.iscelldefined(name, 0)]
        changed = chance.sample(names, min(len(names), chance.choice((1, 1, 3))))
        for name in changed:
            many = max(1, int(table.nrows() * chance.choice((0.01, 0.1, 0.5))))
            rows = np.sort(some.choice(table.nrows(), many, replace=False)).tolist()
            for row, other in zip(rows, rows[::-1], strict=True):
                value = table.getcell(name, other)
                if np.shape(value) == np.shape(table.getcell(name, row)):
                    table.putcell(name, row, value if np.ndim(value) else type(value)(value))
    return f"some rows of {', '.join(changed)} written anew"


def _edit_zarr(path, chance):
    import zarr

    arrays = [one for one in path.rglob("zarr.json") if '"array"' in one.read_text()]
    arrays += list(path.rglob(".zarray"))
    names = ("VISIBILITY", "SPECTRUM", "FLAG", "UVW", "WEIGHT")
    arrays = sorted(one.parent for one in arrays if one.parent.name in names)
    if not arrays:
        return None
    where = chance.choice(arrays)
    array = zarr.open_array(where, mode="r+")
    values = array[:]
    first = chance.randrange(len(values))
    values[first:] = values[first:][::-1]
    array[:] = values
    return f"{where.relative_to(path)} written anew"


def _edit_uvh5(path, chance):
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(path, "r+", locking=False) as file:
        name = chance.choice(("Data/visdata", "Data/flags", "Data/nsamples", "Header/uvw_array"))
        values = file[name][:]
        first = chance.randrange(len(values))
        values[first:] = values[first:][::-1]
        file[name][...] = values
    return f"{name} written anew"


def _edit_uvfits(path, chance):
    from astropy.io import fits

    with fits.open(path, mode="update", memmap=False) as file:
        rows = file[0].data
        first = chance.randrange(len(rows))
        rows[first:] = rows[first:][::-1].copy()
    return f"the rows from {first} on written anew"
