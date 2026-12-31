"""LSDB, the library of those who define HATS, which works with Dask and gives tables of pandas."""

import logging

import dask
import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
from lsdb.streams import CatalogStream

from io_harness.hats import contract
from io_harness.hats.tables import Lists

logging.disable(logging.WARNING)  # of how large all of a catalog is


class Reader(contract.Reader):
    libraries = ("lsdb", "hats", "nested-pandas", "pandas", "pyarrow")

    def threads(self, n):
        dask.config.set(num_workers=n)
        pa.set_cpu_count(n)

    def about(self, path):
        found = lsdb.open_catalog(path, columns="all")
        pixels = [[int(pixel.order), int(pixel.pixel)] for pixel in found.get_healpix_pixels()]
        return {"columns": found.all_columns, "pixels": pixels}

    def rows(self, path, columns, fill):
        return _plain(lsdb.open_catalog(path, columns=columns).compute(progress_bar=False), columns, fill)

    def below(self, path, column, limit, columns):
        found = lsdb.open_catalog(path, columns=columns, filters=[(column, "<", limit)])
        return _plain(found.compute(progress_bar=False), columns)

    def with_ids(self, path, column, ids, columns):
        found = lsdb.open_catalog(path, columns=columns)
        if not found.hc_collection or column not in (found.hc_collection.all_indexes or {}):
            found = lsdb.open_catalog(path, columns=columns, filters=[(column, "in", ids)])
        else:
            found = found.id_search(values={column: ids})
        return _plain(found.compute(progress_bar=False), columns)

    def cone(self, path, ra, dec, radius, columns):
        found = lsdb.open_catalog(path, columns=columns).cone_search(ra, dec, radius * 3600)
        return _plain(found.compute(progress_bar=False), columns)

    def box(self, path, ra, dec, columns):
        found = lsdb.open_catalog(path, columns=columns).box_search(tuple(ra), tuple(dec))
        return _plain(found.compute(progress_bar=False), columns)

    def polygon(self, path, corners, columns):
        found = lsdb.open_catalog(path, columns=columns).polygon_search([tuple(corner) for corner in corners])
        return _plain(found.compute(progress_bar=False), columns)

    def nearest(self, path, other, radius):
        one, two = lsdb.open_catalog(path, columns=[]), lsdb.open_catalog(other, columns=[])
        names = [catalog.hc_structure.catalog_info.extra_dict()["hats_cols_sort"] for catalog in (one, two)]
        one, two = lsdb.open_catalog(path, columns=names[:1]), lsdb.open_catalog(other, columns=names[1:])
        found = one.crossmatch(two, n_neighbors=1, radius_arcsec=radius, suffixes=("", "_other"))
        found = found.compute(progress_bar=False)
        other = names[1] if names[1] != names[0] and names[1] in found.columns else f"{names[1]}_other"
        wanted = {"id": names[0], "other": other, "distance": "_dist_arcsec"}
        return {name: found[column].to_numpy() for name, column in wanted.items()}

    def epoch(self, path, columns, size, seed, fill):
        batches, left = [], None
        for chunk in CatalogStream(lsdb.open_catalog(path, columns=columns), seed=seed):
            left = chunk if left is None else pd.concat([left, chunk])
            whole = len(left) // size * size
            batches += [_plain(left.iloc[at : at + size], columns, fill) for at in range(0, whole, size)]
            left = left.iloc[whole:]
        return [*batches, _plain(left, columns, fill)] if len(left) else batches

    def distant(self, url, ask, given):
        return getattr(self, ask)(url, **given)


def _plain(found, columns, fill=None):
    return {name: _column(found, name, (fill or {}).get(name)) for name in columns}


def _column(found, name, fill):
    outer, _, inner = name.partition(".")
    if inner:
        nested = found[outer].nest
        return Lists(np.asarray(nested[inner]), np.asarray(nested.len()))
    column = found[name]
    kind = getattr(column.dtype, "pyarrow_dtype", None)
    if kind is None or pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return (
            column.to_numpy()
            if kind is None and column.dtype.kind in "biuf"
            else column.astype(object).where(column.notna(), None).tolist()
        )
    if pa.types.is_fixed_size_list(kind):
        return np.stack(column.to_numpy())
    if pa.types.is_temporal(kind):
        return column.astype(f"int{kind.bit_width}[pyarrow]").to_numpy()
    if pa.types.is_floating(kind):
        return column.to_numpy(dtype=kind.to_pandas_dtype(), na_value=np.nan)
    return column.to_numpy() if fill is None else column.fillna(fill).to_numpy()
