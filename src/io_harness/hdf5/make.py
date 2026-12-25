"""Files that are made from the downloaded ones."""


def fashion(path, source):
    _save(path, source, "test")


def ncep(path, source):
    _save(path, source, "pres")


def _save(path, source, name):
    import h5py
    import numpy as np

    with h5py.File(source) as file, open(path, "wb") as out:
        np.save(out, file[name][()])
