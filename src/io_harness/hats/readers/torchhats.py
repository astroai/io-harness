"""torchhats, which gives tensors of PyTorch, and reads with pyarrow."""

import pyarrow as pa
import pyarrow.compute as pc
import torch  # noqa: F401  # its time to load is not that of a catalog
import torchhats as th

from io_harness.hats import contract
from io_harness.hats.tables import Lists
from io_harness.question import NotOffered

IS_NEW = hasattr(th.Catalog, "crossmatch")  # the first builds know no other region than a cone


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
        if IS_NEW:
            return found.box(ra, dec).read(columns)
        ras, decs = pc.field(found.properties["hats_col_ra"]), pc.field(found.properties["hats_col_dec"])
        where = (ras >= ra[0]) & (ras <= ra[1]) & (decs >= dec[0]) & (decs <= dec[1])
        return found.read(columns, where=where)

    def polygon(self, path, corners, columns):
        if not IS_NEW:
            raise NotOffered
        return th.open(path).polygon(corners).read(columns)

    def nearest(self, path, other, radius):
        if not IS_NEW:
            raise NotOffered
        one, two = th.open(path), th.open(other)
        ids = [catalog.properties["hats_cols_sort"].split()[0] for catalog in (one, two)]
        found = one.crossmatch(two, "other", radius).read([ids[0], f"other.{ids[1]}", "other._dist_arcsec"])
        return dict(zip(("id", "other", "distance"), found.values(), strict=True))

    def epoch(self, path, columns, size, seed, fill):
        return list(th.open(path).batches(size, columns, shuffle=True, seed=seed, fill=fill))

    def distant(self, url, ask, given):
        return getattr(self, ask)(url, **given)

    def columns(self, table):
        """Fields that are nested come in one object, and here they are columns of their own."""
        found = {}
        for name, column in table.items():
            if hasattr(column, "items"):
                found |= {f"{name}.{field}": one for field, one in column.items()}
            elif isinstance(column, th.Ragged):
                lengths, values = column.offsets.diff(), column.values
                if hasattr(values, "items"):
                    found |= {f"{name}.{field}": Lists(one, lengths) for field, one in values.items()}
                else:
                    found[name] = Lists(values, lengths)
            else:
                found[name] = column
        return found
