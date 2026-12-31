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
from io_harness.hats.tables import Lists, in_order, together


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

    def _places(self, path, name):
        """The numbers in a column, and the places as vectors."""
        _, about = catalog(path)
        found = self._read(path, [name, about["hats_col_ra"], about["hats_col_dec"]])
        ra, dec = (found[about[name]].to_numpy() for name in ("hats_col_ra", "hats_col_dec"))
        return found[name].to_numpy(), vectors(ra, dec)

    def nearest(self, path, other, radius):
        from scipy.spatial import KDTree

        ids, points = zip(*(self._places(one, catalog(one)[1]["hats_cols_sort"]) for one in (path, other)), strict=True)
        distance, which = KDTree(points[1]).query(points[0])
        distance = arc_seconds(distance)
        is_near = distance <= radius
        return {"id": ids[0][is_near], "other": ids[1][which[is_near]], "distance": distance[is_near]}

    def _pairs(self, path, other, names, radius):
        from scipy.spatial import KDTree

        ids, points = zip(*map(self._places, (path, other), names), strict=True)
        lists = KDTree(points[1]).query_ball_point(points[0], 2 * np.sin(np.radians(radius / 3600) / 2) * (1 + 1e-9))
        first = np.repeat(np.arange(len(lists)), [len(one) for one in lists])
        second = np.concatenate([*lists, []]).astype("i8")
        distance = arc_seconds(np.linalg.norm(points[0][first] - points[1][second], axis=1))
        is_near = distance <= radius
        return ids, first[is_near], second[is_near], distance[is_near]

    def pairs(self, path, other, names, radius, how):
        ids, first, second, distance = self._pairs(path, other, names, radius)
        alone = [np.setdiff1d(np.arange(len(one)), rows) for one, rows in zip(ids, (first, second), strict=True)]
        left, right = alone[0] if how != "inner" else [], alone[1] if how == "outer" else []
        nothing = [np.zeros(len(rows), one.dtype) for one, rows in zip(ids, (right, left), strict=True)]
        return {
            "id": np.concatenate([ids[0][first], ids[0][left], nothing[0]]),
            "other": np.concatenate([ids[1][second], nothing[1], ids[1][right]]),
            "distance": np.concatenate([distance, np.full(len(left) + len(right), np.nan)]),
        }

    def neighbours(self, path, other, names, radius, count):
        ids, first, _, distance = self._pairs(path, other, names, radius)
        order = np.lexsort([distance, first])
        first, distance = first[order], distance[order]
        rank = np.arange(len(first)) - np.searchsorted(first, first)
        return {"id": ids[0][first[rank < count]], "distance": distance[rank < count]}

    def joined(self, path, other, names, columns, fill):
        ids, found = self._read(path, names[:1])[names[0]], self._read(other, [names[1], *columns])
        return table(found.filter(pc.is_in(found[names[1]], ids.combine_chunks())), columns, fill)

    def both(self, path, other, columns, fill):
        return together([self.rows(one, columns, fill) for one in (path, other)])

    def rewrite(self, path, new, size, margin, key):
        return path  # what is written has the same rows

    def look(self, path, columns, fill):
        """What is in a catalog that somebody has written, and how many rows are where they should not be."""
        from scipy.spatial import KDTree

        root, about = catalog(path)
        files = sorted(root.glob("dataset/Norder=*/Dir=*/Npix=*"))
        cells = [tuple(int(part.partition("=")[2]) for part in (one.parts[-3], one.stem)) for one in files]
        names = [columns[0], about["hats_col_ra"], about["hats_col_dec"]]
        parts = [
            [column.to_numpy() for column in pq.read_table(one, columns=names, partitioning=None)] for one in files
        ]
        points = [vectors(ra, dec) for _, ra, dec in parts]
        said = {"pixels": self.about(path)["pixels"], "rows": about.get("hats_nrows")}
        found = {
            "its own list of files is wrong": sorted(map(tuple, said["pixels"])) != sorted(cells),
            "its own number of rows is wrong": int(said["rows"]) != sum(len(one[0]) for one in parts),
            "rows in a wrong file": sum(
                int((pixels(order, one) != pixel).sum()) for (order, pixel), one in zip(cells, points, strict=True)
            ),
        }
        margins = catalog_margin(path)
        if not margins:
            return found | {"rows that the margin lacks": 0, "table": self._sorted(path, columns, fill)}
        ids, where = np.concatenate([one[0] for one in parts]), np.repeat(np.arange(len(parts)), [*map(len, points)])
        points = np.concatenate(points)
        folder, width = margins
        near = KDTree(points).query_pairs(2 * np.sin(np.radians(width / 3600) / 2) * (1 - 1e-6), output_type="ndarray")
        near = np.concatenate([near, near[:, ::-1]])
        near = near[where[near[:, 0]] != where[near[:, 1]]]  # the first of a pair belongs into the margin of the second
        lost = 0
        for i, (order, pixel) in enumerate(cells):
            wanted = np.unique(ids[near[where[near[:, 1]] == i, 0]])
            file = folder / f"dataset/Norder={order}/Dir={pixel // 10000 * 10000}/Npix={pixel}.parquet"
            there = pq.read_table(file, columns=names[:1], partitioning=None)[0].to_numpy() if file.exists() else []
            lost += int((~np.isin(wanted, there)).sum())
        return found | {"rows that the margin lacks": lost, "table": self._sorted(path, columns, fill)}

    def _sorted(self, path, columns, fill):
        return in_order(self.rows(path, columns, fill))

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


def catalog_margin(path):
    """(the folder of the margin of a collection, how wide it is in arc seconds), or None."""
    said = Path(path) / "collection.properties"
    name = said.exists() and properties(said).get("default_margin")
    if not name:
        return None
    return Path(path) / name, float(properties(Path(path) / name / "hats.properties")["hats_margin_threshold"])


def arc_seconds(chord):
    return np.degrees(2 * np.arcsin(chord / 2)) * 3600


def pixels(order, places):
    """The numbers of the pixels of HEALPix with some places in them, in the nested order. This is the usual way, from
    Gorski et al. 2005, and has nothing from the libraries that are compared.
    """
    side = 1 << order
    x, y, z = places.T
    around = np.arctan2(y, x) % (2 * np.pi) / (np.pi / 2) % 4  # 0 to 4
    # The belt, with faces 0 to 11
    up, down = side * (0.5 + around - 0.75 * z), side * (0.5 + around + 0.75 * z)
    i, j = np.floor(up).astype("i8"), np.floor(down).astype("i8")
    a, b = i // side, j // side
    face = np.where(a == b, a % 4 + 4, np.where(a < b, a % 4, b % 4 + 8))
    one, two = j % side, side - i % side - 1
    # The caps. 1 - |z| without what gets lost by the subtraction
    quarter = np.minimum(np.floor(around), 3).astype("i8")
    part, height = around - quarter, side * np.sqrt(3 * (x**2 + y**2) / (1 + np.abs(z)))
    i = np.minimum(np.floor(part * height).astype("i8"), side - 1)
    j = np.minimum(np.floor((1 - part) * height).astype("i8"), side - 1)
    is_north, is_cap = z > 0, np.abs(z) > 2 / 3
    face = np.where(is_cap, np.where(is_north, quarter, quarter + 8), face)
    one = np.where(is_cap, np.where(is_north, side - 1 - j, i), one)
    two = np.where(is_cap, np.where(is_north, side - 1 - i, j), two)
    found = face << (2 * order)
    for bit in range(order):
        found |= (one >> bit & 1) << (2 * bit) | (two >> bit & 1) << (2 * bit + 1)
    return found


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
