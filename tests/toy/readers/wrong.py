import os
import time

import numpy as np
from toy.readers import right


class Reader(right.Reader):
    """It is off by a little in one place, crashes, hangs, and has no idea how to write."""

    write = right.contract.Reader.write

    def numbers(self, path):
        numbers = np.load(path)
        if "copies" in path:
            os.abort()
        numbers[7] = np.nextafter(numbers[7], 9)
        return numbers

    def rewrite(self, path, new):
        np.save(f"{new}.npy", np.sort(np.load(path)))
        return f"{new}.npy"

    def part(self, opened, start, stop):
        time.sleep(1000)
