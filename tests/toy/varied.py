import numpy as np

from io_harness.arrays import varied


def write(folder, chance):
    numbers, about = varied(chance, (chance.randint(1, 1000),), "f8")
    if folder.name == "3":
        raise OSError("the library does not want to")
    np.save(folder / "varied.npy", numbers)
    return folder / "varied.npy", about, ["all"]
