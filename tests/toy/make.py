import numpy as np


def few(path):
    with open(path, "wb") as file:
        np.save(file, np.random.default_rng(1).normal(size=1000))
