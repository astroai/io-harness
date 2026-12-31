"""PSRCHIVE, the usual programs for folded pulses. Not on PyPI, but conda-forge has it: `psrchive=psrchive@PYTHON`.

It counts with 32 bits, which costs digits where scale and offset cancel, and takes a scale of 0 for one of 1, as
channels without weight have it. Where it differs in other ways, one of the two is wrong.
"""

import psrchive

from io_harness.pulsar import contract


class Reader(contract.Reader):
    libraries = ("numpy",)

    def folded(self, paths):
        return [psrchive.Archive_load(path).get_data() for path in paths]
