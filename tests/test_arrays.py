import random
import zlib

import numpy as np

from io_harness.arrays import deflated, native, varied


def test_copies_only_what_is_no_plain_array_of_its_own(tmp_path):
    own = np.arange(12.0)
    assert native(own) is own
    assert np.shares_memory(native(own.reshape(3, 4)), own)
    np.save(tmp_path / "file.npy", own)
    rows = np.zeros(5, [("a", "f4"), ("b", "i8")])
    for foreign in (own[2:5], own[::2], own.astype(">f8"), np.load(tmp_path / "file.npy", mmap_mode="r"), rows["b"]):
        copy = native(foreign)
        assert np.array_equal(copy, foreign) and not np.shares_memory(copy, foreign)
        assert copy.dtype.isnative and copy.flags.c_contiguous and copy.flags.writeable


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
            settings.add(how.split(", ")[1])
    assert abouts == {"noise", "random", "sparse", "few", "steps", "repeated", "echoes", "one"}
    assert settings == {"DEFAULT_STRATEGY", "FILTERED", "HUFFMAN_ONLY", "RLE", "FIXED"}
