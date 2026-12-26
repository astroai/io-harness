"""Small helpers for readers whose library returns arrays of NumPy."""

import numpy as np


def native(array):
    """An array that the caller owns, with neighbouring items and the byte order of the machine, as tensors need it. It
    is a copy only if the library did not make such an array itself.
    """
    array = np.asarray(array)
    owner = array if array.base is None else array.base
    is_own = type(owner) is np.ndarray and owner.flags.owndata and owner.nbytes == array.nbytes
    if is_own and array.flags.c_contiguous and array.dtype.isnative:
        return array
    return array.astype(array.dtype.newbyteorder("="), order="C")


def native_columns(found):
    """The same for an array with fields, as {name: column}. An array without fields stays one."""
    return {name: native(found[name]) for name in found.dtype.names} if found.dtype.names else native(found)


def without_blanks(columns):
    """The same columns, and text without the blanks at its end."""
    return {
        name: np.char.rstrip(values) if getattr(values, "dtype", np.dtype("O")).kind in "SU" else values
        for name, values in columns.items()
    }


def as_rows(columns):
    """One array with the fields of all columns, as some libraries want a table."""
    columns = {name: np.asarray(values) for name, values in columns.items()}
    fields = [(name, values.dtype, values.shape[1:]) for name, values in columns.items()]
    rows = np.empty(len(next(iter(columns.values()))), fields)
    for name, values in columns.items():
        rows[name] = values
    return rows
