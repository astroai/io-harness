"""What a library for catalogs in HATS can be asked, and what its answers have to be.

A catalog is a folder, or a collection with one. A table is a dictionary of columns {name: column}. Numbers are arrays
in the type of the file, and days and times are whole numbers since 1970 in the unit of the file. Texts are lists, and a
missing text is None. The column "lightcurve.g_flux" has a list of numbers in each row, the field "g_flux" of what is
nested there, and is a pair of all of these numbers and of how many each row has. Missing floats are NaN. `fill` says
what other missing numbers are, {name: number}.

The rows can come in any order. The first column that a question asks for has a number that no other row has, and before
answers are compared, their rows are put into the order of these.
"""

from io_harness import reader
from io_harness.hats import tables

INDEX = "_healpix_29"  # the place of a row, for libraries: some of them show it as a column


class Reader(reader.Reader):
    # ---- what is in a catalog ----

    def about(self, path):
        """{"columns": [name, ...] without those within what is nested, "pixels": [[order, number], ...]}. It does
        not matter whether INDEX is one of the columns.
        """
        raise NotImplementedError

    # ---- rows, from a catalog that nobody has open ----

    def rows(self, path, columns, fill):
        """The table with all rows."""
        raise NotImplementedError

    def below(self, path, column, limit, columns):
        """The rows where the number in a column is smaller than `limit`."""
        raise NotImplementedError

    def with_ids(self, path, column, ids, columns):
        """The rows that have one of these numbers in a column. The catalog can have an index for it."""
        raise NotImplementedError

    def cone(self, path, ra, dec, radius, columns):
        """The rows at places not further than `radius` from one. All of them are in degrees."""
        raise NotImplementedError

    def box(self, path, ra, dec, columns):
        """The rows between two right ascensions and between two declinations, (least, largest) in degrees."""
        raise NotImplementedError

    def polygon(self, path, corners, columns):
        """The rows within a convex polygon of great circles, whose corners are [(ra, dec), ...]."""
        raise NotImplementedError

    def nearest(self, path, other, radius):
        """For each row of a catalog that has one, the nearest row of another catalog not further than `radius` arc
        seconds: {"id": of the row, "other": id of that of the other, "distance": in arc seconds}. The ids are the
        numbers in the columns that hats.properties names as those by which the rows are sorted.
        """
        raise NotImplementedError

    # ---- two catalogs, see plan.py ----

    def pairs(self, path, other, names, radius, how):
        """All rows of two catalogs that are not further than `radius` arc seconds from each other: {"id": the number in
        the column names[0] of the first, "other": that in names[1] of the other, "distance": in arc seconds}. `how` is
        "inner" for only those, "left" for also the rows of the first catalog that have no such neighbour, and "outer"
        for also those of the other. What such a row lacks is 0 for the numbers, and NaN for the distance.
        """
        raise NotImplementedError

    def neighbours(self, path, other, names, radius, count):
        """The same for the `count` nearest neighbours of each row, without "other": some are equally far."""
        raise NotImplementedError

    def joined(self, path, other, names, columns, fill):
        """The rows of the second catalog that have the same number in the column names[1] as some row of the first one
        has in names[0]. No two rows of a catalog have the same.
        """
        raise NotImplementedError

    def both(self, path, other, columns, fill):
        """The rows of two catalogs as one, those of the first one first."""
        raise NotImplementedError

    def rewrite(self, path, new, size, margin, key):
        """Write all of a catalog to a new place as another one, with at most `size` rows in a file, a margin of so many
        arc seconds, and an index for the column `key`. Returns the new place.
        """
        raise NotImplementedError

    # ---- servers ----

    def distant(self, url, ask, given):
        """The answer to `ask`, one of the methods, for a catalog at http:// or s3://. Nothing of it has been read
        before.
        """
        raise NotImplementedError

    # ---- training ----

    def epoch(self, path, columns, size, seed, fill):
        """All rows in an order that depends on `seed`, as [table, ...] with `size` rows each, and fewer in the last. A
        library may shuffle only the rows of some files at once. That is a matter of memory, and both are compared by
        what is there: each row once.
        """
        raise NotImplementedError

    def finish(self, ask, answer):
        if ask == "about":
            return answer | {"columns": [name for name in answer["columns"] if name != INDEX]}
        if ask in ("pairs", "neighbours"):
            return tables.in_order(self.columns(answer), all_of_it=True)
        found = tables.together([self.columns(one) for one in answer]) if ask == "epoch" else self.columns(answer)
        return tables.in_order(found)

    def columns(self, table):
        """The table of a library with columns as they are described above, if they are not so yet."""
        return table
