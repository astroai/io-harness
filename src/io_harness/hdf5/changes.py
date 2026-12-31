"""Changes of a file that is there, as h5py and torchhdf5 both write them."""

from io_harness import plans

MOST = 1 << 27  # bytes of a file that is changed
SMALL = 1 << 24  # bytes of a dataset that is copied
VALUES = 7, -2.5, "Ångström", [1, 2, 3], [0.5, 1.5], "x" * 300


def draw(chance, every, small):
    """Some changes of a file with these datasets, [(name, dataset), ...], and with those of them that have numbers."""
    steps, names = [], [name for name, _ in every]
    for i, (name, data) in enumerate(chance.sample(small, min(3, len(small)))):
        given = plans.box(chance, data.shape, data.dtype.itemsize)
        steps.append(["write", name, given["start"], given["stop"]])
        if data.chunks and data.maxshape[0] is None:
            steps.append(["append", name, chance.randint(1, min(100, len(data)))])
        if data.nbytes < SMALL:
            how = chance.choice(({}, {"compression": "gzip", "shuffle": True}, {"fletcher32": True}))
            how |= {"chunks": [max(1, length // 3) for length in data.shape]} if how else {}
            steps.append(["new", f"new-{i}/one", name, how])
    steps += [["attribute", chance.choice(["", *names]), f"new-{i}", one] for i, one in enumerate(VALUES)]
    if few := [name for name, data in small if data.nbytes < SMALL]:
        one, two = chance.choice(few), chance.choice(few)
        steps += [["copy", one, "new-copy"], ["move", two, "new-place/it"], ["remove", chance.choice(few)]]
    where = len(steps) - 1  # a dataset that was moved or removed is not there for what comes after it
    steps[:where] = chance.sample(steps[:where], where)
    return steps


def make(file, steps):
    """Make the changes, but for those of something that an earlier one has moved."""
    gone = set()
    for what, name, *more in steps:
        if (more[0] if what == "new" else name) in gone:
            continue
        if what == "write":
            start, stop = more
            first = tuple(slice(b - a) for a, b in zip(start, stop, strict=True))
            file[name][tuple(map(slice, start, stop))] = file[name][first]
        elif what == "append":
            data, length = file[name], len(file[name])
            data.resize(length + more[0], axis=0)
            data[length:] = data[: more[0]]
        elif what == "new":
            how = {key: tuple(one) if key == "chunks" else one for key, one in more[1].items()}
            file.create_dataset(name, data=file[more[0]][()], **how)
        elif what == "attribute":
            (file[name] if name else file).attrs[more[0]] = more[1]
        elif what == "copy":
            file.copy(name, more[0])
        elif what == "move":
            file.move(name, more[0])
            gone.add(name)
        else:
            del file[name]
            gone.add(name)
