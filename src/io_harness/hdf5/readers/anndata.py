"""AnnData, the usual library for files of single cells, over h5py."""

import anndata
import h5py

from io_harness.hdf5 import contract


class Reader(contract.Reader):
    libraries = ("anndata", "h5py", "scipy", "numpy")

    def open_sparse(self, path, name):
        group = h5py.File(path)[name]
        if "encoding-type" not in group.attrs:
            raise NotImplementedError("scanpy reads files of 10x Genomics, but only as a whole")
        return anndata.io.sparse_dataset(group)

    def dense_rows(self, matrix, rows):
        return matrix[rows].astype("f4").toarray()
