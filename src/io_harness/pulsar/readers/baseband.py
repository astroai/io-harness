"""baseband, which reads voltages of telescopes."""

from pathlib import Path

import numpy as np

from io_harness.pulsar import contract, voltages


class Reader(contract.Reader):
    libraries = ("baseband", "numpy")

    def begin(self, path):
        with _opened(path) as file:
            time = file.start_time.utc
            day = np.floor(time.mjd)
            return voltages.moment(day, ((time.jd1 - 2400000.5 - day) + time.jd2) * voltages.DAY)

    def scaled(self, path, start, n, weighted):
        with _opened(path) as file:
            file.seek(start)
            found = file.read(n)
            return found.reshape(n, 1, -1) if found.ndim == 2 else found


def _opened(path):
    kind = None if Path(path).is_dir() else voltages.kind(path)
    if not kind:
        raise NotImplementedError("only voltages")
    return voltages.stream(path, kind)
