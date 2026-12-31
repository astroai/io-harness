import numpy as np
import pytest

from io_harness import least


@pytest.fixture
def image(tmp_path):
    pixels = np.random.default_rng(0).integers(-1000, 1000, (700, 900))
    return tmp_path / "image", pixels


@pytest.mark.parametrize("dtype", ["u1", "i2", "f4", "f8"])
def test_finds_the_numbers_in_every_way(image, dtype):
    path, pixels = image
    pixels = pixels.astype(dtype)
    path.write_bytes(b"xyz" + pixels.astype(pixels.dtype.newbyteorder(">")).tobytes())
    source = least.Source(path)
    for threads in (1, 3):
        for _ in range(3):  # also into the memory of the last answer
            assert np.array_equal(least.numbers(source, 3, pixels.shape, dtype, threads), pixels)
    corners = [(0, 0), (636, 836), (5, 7)]
    boxes = least.boxes(source, 3, pixels.shape, dtype, corners, (64, 64))
    assert all(np.array_equal(box, pixels[y : y + 64, x : x + 64]) for (y, x), box in zip(corners, boxes, strict=True))


@pytest.mark.parametrize("dtype", ["u1", "i2", "f8"])
def test_reads_the_same_place_in_many_files(image, dtype):
    folder, pixels = image[0].parent, image[1].astype(dtype)
    paths = [folder / f"{i}" for i in range(3)]
    for i, path in enumerate(paths):
        path.write_bytes(b"xyz" + (pixels + i).astype(pixels.dtype.newbyteorder(">")).tobytes())
    found = least.files(paths, 3, pixels.shape, dtype)
    assert all(np.array_equal(one, (pixels + i).astype(dtype)) for i, one in enumerate(found))
    with pytest.raises(OSError, match="cannot read"):
        least.files([*paths, folder / "none"], 3, pixels.shape, dtype)


@pytest.mark.parametrize("way", [stores | how for stores in (0, least.STREAM, least.BLOCKS) for how in (0, least.MAP)])
@pytest.mark.parametrize("shift", [0, 4, 6, 1])
def test_each_way_of_writing_to_memory(image, monkeypatch, way, shift):
    path, pixels = image
    pixels = pixels.astype("i2")
    path.write_bytes(b"xy" + pixels.astype(">i2").tobytes())
    monkeypatch.setattr(least, "_quickest", lambda source, kind, ways, work: work(way))

    def new(shape, dtype):
        room = np.empty(np.prod(shape) * np.dtype(dtype).itemsize + 128, "u1")
        first = -room.ctypes.data % 64 + shift
        return np.ndarray(shape, dtype, room, first)

    monkeypatch.setattr(least, "_new", new)
    source = least.Source(path)
    assert np.array_equal(least.numbers(source, 2, pixels.shape, "i2"), pixels)
    scaled = least.numbers(source, 2, pixels.shape, "i2", scale=(0.5, 100))
    assert scaled.dtype == "f4" and np.array_equal(scaled, pixels * np.float32(0.5) + 100)


@pytest.mark.parametrize("threads", [1, 3])
def test_large_reads_of_a_cold_file(tmp_path, monkeypatch, threads):
    kinds = [("a", ">i4"), ("b", "S3"), ("c", ">i2")]
    table = np.zeros(1_000_000, kinds)  # 9 MB, more than one such read
    table["a"], table["b"], table["c"] = np.arange(1_000_000), np.arange(1_000_000) % 999, np.arange(1_000_000) % 1009
    path = tmp_path / "table"
    path.write_bytes(b"xyz" + table.tobytes())
    monkeypatch.setattr(least, "_quickest", lambda source, kind, ways, work: work(ways[-1]))
    source = least.Source(path)
    source.cold = True
    fields = [(0, "i4", ()), (4, "S3", ()), (7, "i2", ())]
    found = least.rows(source, 3, table.itemsize, len(table), fields, threads)
    assert all(np.array_equal(one, table[name]) for one, name in zip(found, "abc", strict=True))
    assert np.array_equal(
        least.numbers(source, 3, (9_000_000 // 4,), "i4", threads), np.frombuffer(table.tobytes(), ">i4")
    )


def test_leaves_the_right_order_alone(image):
    path, pixels = image
    path.write_bytes(pixels.astype("<i4").tobytes())
    source = least.Source(path)
    assert np.array_equal(least.numbers(source, 0, pixels.shape, "i4", big_endian=False), pixels)
    rows = least.boxes(source, 0, pixels.shape, "i4", [(5, 0), (3, 0)], (1, 900), big_endian=False)
    assert np.array_equal(rows[:, 0], pixels[[5, 3]])


@pytest.mark.parametrize("big_endian", [True, False])
def test_pieces(image, big_endian):
    path, pixels = image
    pixels = pixels.ravel()
    path.write_bytes(b"xyz" + pixels.astype(">i4" if big_endian else "<i4").tobytes())
    ranges = [(5, 9), (0, 100_000), (629_999, 630_000), (7, 7)]
    found = least.pieces(least.Source(path), 3, ranges, "i4", big_endian)
    assert all(np.array_equal(one, pixels[slice(*piece)]) for one, piece in zip(found, ranges, strict=True))
    assert np.array_equal(least.together(least.Source(path), 3, ranges, "i4", big_endian), np.concatenate(found))


def test_answers_do_not_share_memory(image):
    path, pixels = image
    path.write_bytes(pixels.astype(">f8").tobytes())
    source = least.Source(path)
    first, second = (least.numbers(source, 0, pixels.shape, "f8") for _ in range(2))
    assert not np.shares_memory(first, second)


@pytest.mark.parametrize("order", "><")
def test_fields_of_rows(tmp_path, order):
    rows = np.zeros(5000, [("a", f"{order}i4"), ("b", f"{order}f8", (3,)), ("c", "S5"), ("d", f"{order}i2")])
    rows["a"], rows["b"], rows["d"] = np.arange(5000), np.arange(15000).reshape(-1, 3), np.arange(5000)
    (tmp_path / "rows").write_bytes(rows.tobytes())
    source = least.Source(tmp_path / "rows")
    fields = [(33, "i2", ()), (4, "f8", (3,)), (0, "i4", ())]
    d, b, a = least.rows(source, 0, rows.itemsize, 5000, fields, big_endian=order == ">")
    assert all(np.array_equal(got, rows[name]) for name, got in zip("abd", (a, b, d), strict=True))


def test_rows_into_a_file(tmp_path):
    rows = np.zeros(50_000, [("a", ">i4"), ("b", ">f8", (3,)), ("c", ">i2")])
    rows["a"], rows["b"], rows["c"] = np.arange(50_000), np.arange(150_000).reshape(-1, 3), np.arange(50_000) % 999
    path, columns = tmp_path / "rows", [rows[name].astype(rows[name].dtype.newbyteorder("=")) for name in "bca"]
    path.write_bytes(b"xyz")
    least.put(path, 3, rows.itemsize, columns, [(4, "f8", (3,)), (28, "i2", ()), (0, "i4", ())])
    assert path.read_bytes() == b"xyz" + rows.tobytes()
    least.shift(path, 1000, 3 + rows.nbytes, 77)
    found = path.read_bytes()
    assert found[1077:] == (b"xyz" + rows.tobytes())[1000:] and found[:1000] == (b"xyz" + rows.tobytes())[:1000]


def test_scaled_numbers_and_sums(image):
    path, pixels = image
    words = pixels.astype(">i2").tobytes()
    path.write_bytes(b"wxyz" + words)
    source = least.Source(path)
    for threads in (1, 3):
        found = least.numbers(source, 4, pixels.shape, "i2", threads, scale=(0.01, 3))
        assert np.array_equal(found, (pixels * 0.01 + 3).astype("f4")) and found.dtype == "f4"
    assert least.total(source, 4, len(words)) == np.frombuffer(words, ">u4").sum(dtype="u8")


def test_text_keeps_its_order(tmp_path):
    rows = np.array([(1, b"abc"), (2, b"de")], [("n", ">i4"), ("name", "S6")])
    (tmp_path / "rows").write_bytes(rows.tobytes())
    (names,) = least.rows(least.Source(tmp_path / "rows"), 0, 10, 2, [(4, "S6", ())])
    assert names.tolist() == [b"abc", b"de"]


def test_a_short_file_is_an_error(tmp_path):
    (tmp_path / "short").write_bytes(bytes(100))
    with pytest.raises(OSError, match="cannot read"):
        least.numbers(least.Source(tmp_path / "short"), 0, (1000,), "f8")


def test_a_file_in_the_place_of_another(tmp_path):
    path, other, sources = tmp_path / "a", tmp_path / "b", least.Sources(most=2)
    path.write_bytes(b"\x01" * 100)
    first = sources[path]
    assert sources[path] is first
    other.write_bytes(b"\x02" * 100)
    other.replace(path)
    assert least.numbers(sources[path], 0, (100,), "u1").tolist() == [2] * 100
    for name in ("c", "d"):
        (tmp_path / name).write_bytes(b"\x03")
        sources[tmp_path / name]
    assert len(sources._found) == 2
