"""roman_datamodels, the library of the archive for the files of the Roman Space Telescope. It reads them with asdf."""

import warnings

import roman_datamodels.datamodels as models

from io_harness.asdf import contract, trees
from io_harness.asdf.readers.asdf import Reader as Asdf

ROOT = "roman/"


class Reader(Asdf):
    libraries = ("roman-datamodels", "asdf", "numpy")

    def __init__(self):
        warnings.filterwarnings("ignore", "meta.filename")  # the harness has names of its own for the files

    def _opened(self, path, is_mapped=False):
        try:
            return models.open(path, memmap=is_mapped)
        except (TypeError, ValueError) as error:
            raise NotImplementedError("only files of Roman") from error

    def _at(self, file, name):
        if not name.startswith(ROOT):
            raise NotImplementedError("only files of Roman")
        return trees.at(file, name.removeprefix(ROOT))

    # The rest is a matter of asdf.
    about, tree, tags = contract.Reader.about, contract.Reader.tree, contract.Reader.tags
    everything, write = contract.Reader.everything, contract.Reader.write
