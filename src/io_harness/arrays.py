"""Small helpers for readers whose library returns arrays of NumPy."""

import numpy as np


def native(array):
    """A copy that the caller owns, with neighbouring items and the byte order of the machine, as tensors need it."""
    return np.asarray(array).astype(array.dtype.newbyteorder("="))


def without_blanks(columns):
    """The same columns, and text without the blanks at its end."""
    return {
        name: np.char.rstrip(values) if getattr(values, "dtype", np.dtype("O")).kind in "SU" else values
        for name, values in columns.items()
    }
