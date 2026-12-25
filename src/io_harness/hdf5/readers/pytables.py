"""PyTables, which is built on the HDF5 library too, but reads in a way of its own."""

import numpy as np
import tables

from io_harness.arrays import native
from io_harness.hdf5 import contract


class Reader(contract.Reader):
    libraries = ("tables", "numpy")

    def versions(self):
        return super().versions() | {"hdf5": tables.hdf5_version}

    def threads(self, n):
        tables.set_blosc_max_threads(n)

    def array(self, path, name):
        with tables.open_file(path) as file:
            return native(file.get_node(f"/{name}").read())

    def tree(self, path, group):
        with tables.open_file(path) as file:
            found = sorted(file.walk_nodes(f"/{group}", "Array"), key=lambda node: node._v_pathname)
            return {node._v_pathname[1:]: native(node.read()) for node in found if node.dtype.kind in "biufc"}

    def fields(self, path, name, names):
        with tables.open_file(path) as file:
            table = file.get_node(f"/{name}")
            return {name: native(table.read(field=name)) for name in names}

    def open(self, path, name):
        return tables.open_file(path).get_node(f"/{name}")

    def box(self, dataset, start, stop, step=None):
        return native(dataset[tuple(map(slice, start, stop, step or [None] * len(start)))])

    def boxes(self, dataset, starts, size):
        return np.stack([self.box(dataset, start, np.add(start, size)) for start in starts])

    def rows(self, dataset, rows):
        return np.stack([native(dataset[row]) for row in rows])

    def pieces(self, dataset, ranges):
        return [native(dataset[start:stop]) for start, stop in ranges]
