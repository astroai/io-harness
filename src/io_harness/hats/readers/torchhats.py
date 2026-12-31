"""torchhats, which gives tensors of PyTorch, and reads with pyarrow."""

import pyarrow as pa
import pyarrow.compute as pc
import torch  # noqa: F401  # its time to load is not that of a catalog
import torchhats as th

from io_harness.hats import contract
from io_harness.hats.tables import Lists


class Reader(contract.Reader):
    libraries = ("torchhats", "torch", "pyarrow")
    builds = ("torchhats",)

    def threads(self, n):
        pa.set_cpu_count(n)

    def about(self, path):
        found = th.open(path)
        return {"columns": found.schema.names, "pixels": [[part.order, part.pixel] for part in found.parts]}

    def rows(self, path, columns, fill):
        return th.open(path).read(columns, fill=fill)

    def below(self, path, column, limit, columns):
        return th.open(path).read(columns, where=pc.field(column) < limit)

    def with_ids(self, path, column, ids, columns):
        return th.open(path).read(columns, where=pc.field(column).isin(ids))

    def cone(self, path, ra, dec, radius, columns):
        return th.open(path).cone(ra=ra, dec=dec, radius=radius).read(columns)

    def box(self, path, ra, dec, columns):
        found = th.open(path)
        ras, decs = pc.field(found.properties["hats_col_ra"]), pc.field(found.properties["hats_col_dec"])
        where = (ras >= ra[0]) & (ras <= ra[1]) & (decs >= dec[0]) & (decs <= dec[1])
        return found.read(columns, where=where)

    def epoch(self, path, columns, size, seed, fill):
        return list(th.open(path).batches(size, columns, shuffle=True, seed=seed, fill=fill))

    def distant(self, url, ask, given):
        return getattr(self, ask)(url, **given)

    def columns(self, table):
        """Fields that are nested come in one object, and here they are columns of their own."""
        found = {}
        for name, column in table.items():
            if isinstance(column, th.Ragged):
                lengths = column.offsets.diff()
                found |= {f"{name}.{field}": Lists(values, lengths) for field, values in column.values.items()}
            else:
                found[name] = column
        return found
