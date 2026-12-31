"""PyPulse, for folded pulses in PSRFITS."""

import numpy as np
from pypulse.archive import Archive

from io_harness.arrays import native
from io_harness.pulsar import contract


class Reader(contract.Reader):
    libraries = ("pypulse", "astropy", "numpy")

    def folded(self, paths):
        as_it_is = {"prepare": False, "center_pulse": False, "baseline_removal": False, "wcfreq": False}
        files = (Archive(path, weight=False, verbose=False, **as_it_is) for path in paths)
        return [native(np.asarray(file.getData(squeeze=False, weight=False), "f4")) for file in files]
