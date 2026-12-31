"""pyarrow, which knows Parquet and nothing of the sky: for who asks for rows, and not for places."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

from io_harness.hats import contract
from io_harness.hats.readers.truth import catalog, table


class Reader(contract.Reader):
    libraries = ("pyarrow", "numpy")

    def threads(self, n):
        pa.set_cpu_count(n)

    def _read(self, path, columns, where=None):
        root, _ = catalog(path)
        files = sorted(map(str, Path(root).glob("dataset/Norder=*/Dir=*/Npix=*")))
        wanted = {name: ds.field(*name.split(".")) for name in columns}
        return ds.dataset(files, format="parquet").to_table(columns=wanted, filter=where)

    def rows(self, path, columns, fill):
        return _plain(self._read(path, columns), columns, fill)

    def below(self, path, column, limit, columns):
        return _plain(self._read(path, columns, ds.field(column) < limit), columns)

    def with_ids(self, path, column, ids, columns):
        return _plain(self._read(path, columns, ds.field(column).isin(ids)), columns)

    def epoch(self, path, columns, size, seed, fill):
        found = self._read(path, columns).combine_chunks()
        order = np.random.default_rng(seed).permutation(len(found))
        starts = range(0, len(found), size)
        return [_plain(found.take(pa.array(order[start : start + size])), columns, fill) for start in starts]


def _plain(found, columns, fill=None):
    """The fields of what is nested are columns of their own here."""
    names = [f"c{i}" for i in range(len(columns))]
    fill = {short: (fill or {}).get(name) for short, name in zip(names, columns, strict=True)}
    return dict(zip(columns, table(found.rename_columns(names), names, fill).values(), strict=True))
