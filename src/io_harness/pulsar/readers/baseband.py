"""baseband, which reads voltages of telescopes."""

import baseband

from io_harness.pulsar import contract, voltages


class Reader(contract.Reader):
    libraries = ("baseband", "numpy")

    def scaled(self, path, start, n, weighted):
        kind = voltages.kind(path)
        if not kind:
            raise NotImplementedError("only voltages")
        with baseband.open(path, "rs", format=kind, squeeze=False) as file:
            file.seek(start)
            return file.read(n)
