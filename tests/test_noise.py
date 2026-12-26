import random
import zlib

import numpy as np

from io_harness.noise import deflated, varied


def test_varied_numbers_and_streams():
    abouts, settings = set(), set()
    for seed in range(300):
        chance = random.Random(seed)
        dtype = chance.choice(("u1", "i2", "i4", "i8", "u8", "f4", "f8"))
        numbers, about = varied(chance, (chance.randint(1, 50), 7), dtype)
        assert numbers.dtype == dtype and numbers.shape[1] == 7 and np.isfinite(numbers).all()
        abouts.add(about.split()[0])
        for wrapper in (0, 16):
            stream, how = deflated(chance, numbers.tobytes(), wrapper)
            assert zlib.decompress(stream, wrapper + 15) == numbers.tobytes()
            settings |= set(how.split(", ")) & {"FILTERED", "HUFFMAN_ONLY", "RLE", "FIXED"}
    assert abouts == {"noise", "random", "sparse", "few", "steps", "repeated", "echoes", "one"}
    assert settings == {"FILTERED", "HUFFMAN_ONLY", "RLE", "FIXED"}
