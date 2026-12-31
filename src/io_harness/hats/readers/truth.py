"""All files of a catalog read whole with pyarrow, and from them the rows that somebody wants, with the geometry of
vectors in NumPy. Nothing is known of pixels, margins or indexes.
"""

import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from io_harness import server
from io_harness.hats import contract
from io_harness.hats.tables import Lists


class Reader(contract.Reader):
    libraries = ("pyarrow", "numpy", "scipy")

    def about(self, path):
        root, _ = catalog(path)
        schema = pq.read_schema(root / "dataset/_common_metadata")
        with open(root / "partition_info.csv") as file:
            pixels = [[int(row["Norder"]), int(row["Npix"])] for row in csv.DictReader(file)]
        return {"columns": schema.names, "pixels": pixels}

    def _read(self, path, columns, where=None):
        """The table of Arrow, or its rows for which `where` of their places is true."""
        root, about = catalog(path)
        places = [about["hats_col_ra"], about["hats_col_dec"]] if where else []
        wanted = list(dict.fromkeys(name.partition(".")[0] for name in [*columns, *places]))
        files = sorted(root.glob("dataset/Norder=*/Dir=*/Npix=*"))
        found = pa.concat_tables([pq.read_table(file, columns=wanted, partitioning=None) for file in files])
        return found.filter(where(*(found[place].to_numpy() for place in places))) if where else found

    def rows(self, path, columns, fill):
        return table(self._read(path, columns), columns, fill)

    def below(self, path, column, limit, columns):
        found = self._read(path, [*columns, column])
        return table(found.filter(pc.less(found[column], limit)), columns)

    def with_ids(self, path, column, ids, columns):
        found = self._read(path, [*columns, column])
        return table(found.filter(pc.is_in(found[column], pa.array(ids))), columns)

    def cone(self, path, ra, dec, radius, columns):
        def is_near(ras, decs):
            distance = np.linalg.norm(vectors(ras, decs) - vectors(ra, dec), axis=1)
            return 2 * np.arcsin(distance / 2) <= np.radians(radius)

        return table(self._read(path, columns, is_near), columns)

    def box(self, path, ra, dec, columns):
        def is_between(ras, decs):
            return (ras >= ra[0]) & (ras <= ra[1]) & (decs >= dec[0]) & (decs <= dec[1])

        return table(self._read(path, columns, is_between), columns)

    def polygon(self, path, corners, columns):
        points = np.stack([vectors(*corner) for corner in corners])
        sides = np.cross(points, np.roll(points, -1, axis=0))
        sides *= np.sign(points.sum(axis=0) @ sides[0])  # the corners can go round in either direction

        def is_inside(ras, decs):
            return (vectors(ras, decs) @ sides.T > 0).all(axis=1)

        return table(self._read(path, columns, is_inside), columns)

    def nearest(self, path, other, radius):
        from scipy.spatial import KDTree

        ids, points = [], []
        for one in (path, other):
            _, about = catalog(one)
            names = [about["hats_cols_sort"], about["hats_col_ra"], about["hats_col_dec"]]
            found = self._read(one, names)
            ids.append(found[names[0]].to_numpy())
            points.append(vectors(found[names[1]].to_numpy(), found[names[2]].to_numpy()))
        distance, which = KDTree(points[1]).query(points[0])
        distance = np.degrees(2 * np.arcsin(distance / 2)) * 3600
        is_near = distance <= radius
        return {"id": ids[0][is_near], "other": ids[1][which[is_near]], "distance": distance[is_near]}

    def distant(self, url, ask, given):
        return getattr(self, ask)(server.local(url), **given)

    def epoch(self, path, columns, size, seed, fill):
        return [self.rows(path, columns, fill)]


def catalog(path):
    """(the folder of a catalog, or of that of a collection, what its properties say)"""
    root = Path(path)
    if (root / "collection.properties").exists():
        root /= properties(root / "collection.properties")["hats_primary_table_url"]
    return root, properties(root / "hats.properties")


def properties(path):
    lines = [line.split("=", 1) for line in path.read_text().splitlines() if "=" in line and line[0] != "#"]
    return {name.strip(): value.strip() for name, value in lines}


def vectors(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def table(found, columns, fill=None):
    """The columns of a table of Arrow in the words of the contract."""
    return {name: _column(_field(found, name), (fill or {}).get(name)) for name in columns}


def _field(found, name):
    """A column, or a field of a nested one, as an array without chunks."""
    outer, _, inner = name.partition(".")
    column = found[outer].combine_chunks()
    if isinstance(column, pa.ChunkedArray):
        column = pa.concat_arrays(column.chunks) if column.num_chunks else pa.array([], column.type)
    return pc.struct_field(column, inner) if inner else column


def _column(array, fill):
    kind = array.type
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return array.to_pylist()
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        lengths = pc.fill_null(pc.list_value_length(array), 0).to_numpy(zero_copy_only=False)
        return Lists(_column(array.flatten(), fill), lengths)
    if pa.types.is_fixed_size_list(kind):
        return _column(array.flatten(), fill).reshape(len(array), kind.list_size)
    if pa.types.is_temporal(kind):
        array = array.view(pa.int32() if kind.bit_width == 32 else pa.int64())
    if array.null_count:
        array = pc.fill_null(array, np.nan if pa.types.is_floating(array.type) else fill)
    return array.to_numpy(zero_copy_only=False)
