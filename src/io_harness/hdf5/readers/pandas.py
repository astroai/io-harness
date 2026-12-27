"""pandas, which reads HDF5 through PyTables."""

import pandas

from io_harness.hdf5 import contract


class Reader(contract.Reader):
    libraries = ("pandas", "tables", "numpy")

    def frame(self, path, key):
        return pandas.read_hdf(path, key)

    def finish(self, ask, answer):
        if ask != "frame":
            return super().finish(ask, answer)
        levels = range(answer.index.nlevels)
        return {
            "columns": answer.columns.tolist(),
            "index": [answer.index.get_level_values(i).to_numpy() for i in levels],
            "values": answer.to_numpy(),
        }
