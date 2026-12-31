"""blimpy, the library of Breakthrough Listen, for files of SIGPROC with numbers of 8 bits and more, and for
those of its own in HDF5.
"""

import logging

import numpy as np
from blimpy import Waterfall

from io_harness.arrays import native
from io_harness.pulsar import contract

logging.disable(logging.WARNING)


class Reader(contract.Reader):
    libraries = ("blimpy", "numpy")

    def _opened(self, path, **part):
        if not path.endswith((".fil", ".h5")):
            raise NotImplementedError("only files of SIGPROC, and its own in HDF5")
        try:
            return Waterfall(path, max_load=4, **part)
        except (KeyError, ValueError) as error:
            raise NotImplementedError("a header or numbers that it does not know") from error

    def about(self, path):
        file = self._opened(path, load_data=False)
        header, channels = file.header, np.arange(file.header["nchans"])
        frequencies = float(header["fch1"]) + float(header["foff"]) * channels
        shape = list(map(int, file.file_shape))
        return {"shape": shape, "bits": header["nbits"], "step": float(header["tsamp"]), "frequencies": frequencies}

    def samples(self, path):
        return native(self._opened(path).data)

    def window(self, path, start, n):
        return native(self._opened(path, t_start=start, t_stop=start + n).data)

    def scaled(self, path, start, n, weighted):
        return self.window(path, start, n).astype("f4")

    def write(self, path, numbers, bits, about):
        if bits != 8:
            raise NotImplementedError("only 8 bits")
        header = {"nchans": numbers.shape[1], "nbits": bits, "nifs": 1, "data_type": 1, "machine_id": 0}
        Waterfall(header_dict=header | about, data_array=numbers[:, None]).write_to_fil(path)
        return path
