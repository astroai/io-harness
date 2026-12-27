"""Where damage hurts an HDF5 file: in what describes groups, types, spaces and chunks."""

import re

SIGNATURES = (
    b"TREE|HEAP|SNOD|OHDR|OCHK|FRHP|FHDB|FHIB|FSHD|FSSE|BTHD|BTIN|BTLF|GCOL|FAHD|FADB|EAHD|EAIB|EASB|EADB|SMTB|SMLI"
)


def places(content):
    found = [(0, 96), (96, 2048)]
    return found + [(one.start(), one.start() + 544) for one in re.finditer(SIGNATURES, content)][:2000]


def edit(path, chance):
    """Change a dataset with h5py: its numbers, which moves chunks that are packed, where it lies, or its name. Tells
    what is new, or None if there is nothing to change.
    """
    import h5py
    import hdf5plugin  # noqa: F401
    import numpy as np

    with h5py.File(path, "r+", locking=False) as file:
        found = []
        file.visititems(lambda name, thing: found.append(name) if _is_plain(thing) else None)
        if not found:
            return None
        name = max(chance.sample(found, min(3, len(found))), key=lambda one: file[one].nbytes)
        data, how = file[name], chance.choice(("some", "noise", "noise", "anew", "beside", "swapped"))
        values, some = data[()], np.random.default_rng(chance.getrandbits(64))
        if how == "swapped":  # what is open under a name is something else now
            other = chance.choice(found)
            file.move(name, "for a moment")
            if other != name:
                file.move(other, name)
            file.move("for a moment", other)
            return f"{name} and {other} have each other's name"
        if how == "beside":  # what describes the group has to make room
            for i in range(chance.choice((1, 40))):
                data.parent.create_dataset(f"new {i}", data=values.ravel()[:1000])
                data.attrs[f"new {i}"] = "x" * 100
            return f"new datasets beside {name}, and attributes"
        if how == "some":
            rows = sorted(chance.sample(range(len(values)), max(1, len(values) // 10)))
            values[rows] = values[rows][::-1] + values.dtype.type(1)
        elif values.dtype.kind == "f":
            values = some.normal(size=values.shape).astype(values.dtype)
        else:
            values = some.integers(0, 100, values.shape).astype(values.dtype)
        if how == "anew":
            kept = data.chunks and {"chunks": data.chunks, "compression": "gzip", "shuffle": True}
            attributes = dict(data.attrs)
            del file[name]
            file.create_dataset(name, data=values, **kept or {}).attrs.update(attributes)
        else:
            data[...] = values
    return f"{name} written {'in part' if how == 'some' else 'anew' if how == 'noise' else 'as another dataset'}"


def _is_plain(thing):
    return hasattr(thing, "dtype") and thing.dtype.kind in "iuf" and thing.ndim > 0 and thing.size > 0
