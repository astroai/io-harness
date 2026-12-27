import numpy as np


def edit(path, chance):
    np.save(path, np.load(path) + 1)
    return "one more everywhere"
