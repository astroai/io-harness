"""dask-ms, which gives the columns of a Measurement Set as arrays of Dask."""

import dask
import dask.array as da
from daskms import xds_from_ms

from io_harness.visibilities import contract

ROWS = 20_000  # in a chunk
ALL = ("vis", "flags", "weights", "uvw")


class Reader(contract.Reader):
    libraries = ("dask-ms", "dask", "python-casacore", "numpy")

    def __init__(self):
        self._threads = 1

    def threads(self, n):
        self._threads = n

    def open(self, path, part):
        if not path.endswith(".ms"):
            raise NotImplementedError("only Measurement Sets of version 2")
        return xds_from_ms(path, group_cols=["DATA_DESC_ID"], chunks={"row": ROWS})[part]

    def _compute(self, rows, quantities):
        return dask.compute(_lazy(rows, quantities), scheduler="threads", num_workers=self._threads)[0]

    def read(self, path, part, quantities):
        return self._compute(self.open(path, part), quantities)

    def channels(self, path, part, start, stop):
        some = self.open(path, part).DATA.data[:, start:stop]
        return some.compute(scheduler="threads", num_workers=self._threads)

    def block(self, part, start, stop):
        return self._compute(part.isel(row=slice(start, stop)), ALL)


def _lazy(rows, quantities):
    found = {}
    for quantity in quantities:
        if quantity == "vis":
            found[quantity] = rows.DATA.data
        elif quantity == "flags":
            found[quantity] = (rows.FLAG.data != 0) | (rows.FLAG_ROW.data[:, None, None] != 0)
        elif quantity == "weights":
            if "WEIGHT_SPECTRUM" in rows:
                found[quantity] = rows.WEIGHT_SPECTRUM.data
            else:
                found[quantity] = da.broadcast_to(
                    rows.WEIGHT.data[:, None], rows.DATA.shape, chunks=rows.DATA.data.chunks
                )
        else:
            found[quantity] = rows[quantity.upper()].data
    return found
