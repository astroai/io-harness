"""No library, but the least that the machine has to do, for files of SIGPROC with 8 bits, which only have to be copied.

It learns where the numbers are in the first call for a file, which is not timed.
"""

import functools

import numpy as np

from io_harness import least
from io_harness.pulsar import contract, sigproc
from io_harness.question import Silent


class Reader(contract.Reader):
    def __init__(self):
        self._sources, self._threads = least.Sources(), 1

    def threads(self, n):
        self._threads = n

    def forget(self):
        self._sources.clear()

    def samples(self, path):
        return self.window(path, 0, None)

    def window(self, path, start, n):
        begin, length, channels = _place(path, least.state(path))
        n = length - start if n is None else n
        place = begin + start * channels, (n, 1, channels)
        return least.numbers(self._sources[path], *place, "u1", self._threads)

    def open(self, path):
        return path, *_place(path, least.state(path))

    def windows(self, file, starts, n, scaled):
        if scaled:
            raise NotImplementedError("only the numbers of the file")
        path, begin, length, channels = file
        corners, size = [(start, 0) for start in starts], (n, channels)
        found = least.boxes(self._sources[path], begin, (length, channels), "u1", corners, size)
        return found.reshape(len(starts), n, 1, channels)

    def band(self, file, first, last):
        path, begin, length, channels = file
        size = (length, last - first)
        found = least.boxes(self._sources[path], begin, (length, channels), "u1", [(0, first)], size)
        return found.reshape(length, 1, last - first)

    def epoch(self, path, batches, n, scaled):
        file = self.open(path)
        return [self.windows(file, starts, n, scaled) for starts in batches]

    def write(self, path, numbers, bits, about):
        if bits != 8:
            raise NotImplementedError("only 8 bits")
        least.write(path, b"\0" * 300, numbers, 0)
        return Silent()


@functools.cache
def _place(path, state):
    """(where the numbers begin, samples, channels)"""
    try:
        header, begin = sigproc.header(path)
    except ValueError as error:
        raise NotImplementedError("only files of SIGPROC") from error
    if header["nbits"] != 8 or header.get("nifs", 1) != 1 or header.get("signed"):
        raise NotImplementedError("only one polarization with 8 bits")
    size = np.memmap(path, "u1", "r", begin).size
    return begin, size // header["nchans"], header["nchans"]
