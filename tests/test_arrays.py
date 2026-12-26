import numpy as np

from io_harness.arrays import native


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
