import numpy as np
from toy import contract


class Reader(contract.Reader):
    libraries = ("numpy",)

    def numbers(self, path):
        return np.load(path)

    def open(self, path):
        return np.load(path)

    def part(self, opened, start, stop):
        return opened[start:stop]

    def write(self, path, numbers):
        np.save(path, numbers)
        return path

    def rewrite(self, path, new):
        return self.write(f"{new}.npy", self.numbers(path))

    def look(self, path, first):
        return {"numbers": self.numbers(path)[first:]}
