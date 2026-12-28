"""mat-io, which knows the tables and other objects of MATLAB. It reads the newer files through h5py."""

import matio

from io_harness.hdf5 import contract


class Reader(contract.Reader):
    libraries = ("mat-io", "h5py", "numpy")

    def matlab_table(self, path, name, names):
        table = matio.load_from_mat(path, variable_names=[name])[name]
        return {name: table[name] for name in names}

    def finish(self, ask, answer):
        if ask != "matlab_table":
            return super().finish(ask, answer)
        return {name: column(one) for name, one in answer.items()}


def column(values):
    """A text in a cell comes as an array with one element."""
    if values.dtype != "O":
        return values.to_numpy()
    return [one.item() if one.dtype.kind in "UT" and one.size == 1 else one for one in values]
