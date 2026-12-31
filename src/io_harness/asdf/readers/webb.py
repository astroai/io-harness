"""stdatamodels, the library of the archive for the files of Webb, which are FITS files with ASDF in them. It reads them
with astropy and asdf.
"""

import numpy as np
from asdf.tags.core.ndarray import NDArrayType
from stdatamodels import asdf_in_fits

from io_harness.asdf import contract, trees
from io_harness.asdf.readers.asdf import Reader as Asdf


class Reader(Asdf):
    libraries = ("stdatamodels", "astropy", "asdf", "numpy")

    def _opened(self, path, is_mapped=False):
        if not path.endswith(".fits"):
            raise NotImplementedError("only files of Webb")
        return asdf_in_fits.open(path, ignore_unrecognized_tag=True, ignore_missing_extensions=True)

    def _at(self, file, name):
        try:
            return super()._at(file, name)
        except (KeyError, TypeError) as error:
            raise NotImplementedError("what it has made another object of") from error

    def _all(self, file):
        found = {name: one for name, one in trees.everything(file.tree) if isinstance(one, NDArrayType | np.ndarray)}
        return dict(sorted(found.items()))

    # The rest is a matter of asdf.
    about, tree, tags = contract.Reader.about, contract.Reader.tree, contract.Reader.tags
    everything, write = contract.Reader.everything, contract.Reader.write
