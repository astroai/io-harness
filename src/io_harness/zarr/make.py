"""Stores that zarr-python writes from those of the archives, and small ones with what those do not have."""

import warnings
from pathlib import Path

import numcodecs
import numpy as np
import zarr
from zarr import codecs
from zarr.codecs import numcodecs as more

from io_harness.zarr.questions import ERA5, HOURS, WEATHER

TYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64")
TYPES += ("complex64", "complex128")
SHAPE, CHUNKS = (45, 61), (16, 17)
WORDS = ["", "a", "zwölf", "星", "a longer text, with a comma", "tab\tand\nline"]


def _maps(source):
    return zarr.open_group(source, mode="r")[WEATHER[0]][ERA5 : ERA5 + HOURS]


def plain(path, source):
    group = zarr.create_group(path)
    group.create_array(WEATHER[0], data=_maps(source), chunks=(1, 721, 1440), compressors=None)


def numbers(path, source):
    with open(path, "wb") as file:
        np.save(file, _maps(source))


def icechunk_1(path, source):
    _icechunk(path, source, 1)


def icechunk_2(path, source):
    _icechunk(path, source, 2)


def _icechunk(path, source, version):
    """The arrays of another store in one of Icechunk, whose main branch has a history: numbers that came later, a
    dataset that is gone, a tag, and a branch with other numbers.
    """
    import icechunk

    place, spec = icechunk.local_filesystem_storage(str(path)), getattr(icechunk.SpecVersion, f"v{version}")
    repository = icechunk.Repository.create(place, spec_version=spec)
    arrays = {name: one for name, one in zarr.open_group(source, mode="r").members(None) if hasattr(one, "shape")}
    names = sorted(name for name, one in arrays.items() if one.dtype.kind in "biufc")

    def commit(branch, message, change):
        session = repository.writable_session(branch)
        change(zarr.open_group(session.store, mode="a"))
        return session.commit(message)

    def begin(group):
        for name in names:
            one = arrays[name]
            group.create_array(name, data=one[...], chunks=one.chunks, attributes=dict(one.attrs))

    def turn(group):
        for name in names[::2]:
            if group[name].ndim:
                group[name][...] = group[name][...][::-1]

    first = commit("main", "all", begin)
    repository.create_tag("first", snapshot_id=first)
    repository.create_branch("other", snapshot_id=first)
    commit("main", "the other way round", turn)
    commit("other", "never seen", lambda group: group.create_array("other", data=np.arange(10)))
    if len(names) > 1:
        commit("main", "one less", lambda group: group.__delitem__(names[-1]))


def virtual_1(path, *sources):
    _virtual(path, sources, 1)


def virtual_2(path, *sources):
    _virtual(path, sources, 2)


def _virtual(path, sources, version):
    """The numbers of files in HDF5 as a store of Icechunk that only says where in these files the chunks lie, as
    VirtualiZarr makes them. It works as long as the files stay where they are.
    """
    import h5py
    import icechunk

    folder = f"{Path(sources[0]).resolve().parent}/"
    config = icechunk.RepositoryConfig.default()
    place = icechunk.local_filesystem_store(folder)
    config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(f"file://{folder}", place))
    place, spec = icechunk.local_filesystem_storage(str(path)), getattr(icechunk.SpecVersion, f"v{version}")
    repository = icechunk.Repository.create(place, config=config, spec_version=spec)
    repository.save_config()
    session = repository.writable_session("main")
    group = zarr.open_group(session.store, mode="a")
    for source in sources:
        with h5py.File(source) as file:
            found = {}
            file.visititems(lambda name, one, found=found: found.update({name: one}))
            for name, one in found.items():
                if isinstance(one, h5py.Dataset) and one.dtype.kind in "iuf" and one.size:
                    _point(session.store, group, f"{Path(source).stem}/{name}", one, Path(source).resolve())
    session.commit("where the chunks are")


def _point(store, group, name, one, file):
    """An array whose chunks are those of a dataset of HDF5, or that has its numbers itself if these are in no chunk."""
    settings = one.id.get_create_plist()
    filters = [settings.get_filter(i) for i in range(settings.get_nfilters())]
    known = {
        1: lambda values: more.Zlib(level=values[0]),
        2: lambda values: more.Shuffle(elementsize=values[0]),
        3: lambda values: more.Fletcher32(),
    }
    chunks = one.chunks or one.shape
    places = {}
    if one.chunks and all(number in known for number, *_ in filters):
        for i in range(one.id.get_num_chunks()):
            chunk = one.id.get_chunk_info(i)
            if chunk.filter_mask:  # one that did not get smaller
                places = {}
                break
            at = "/".join(str(first // size) for first, size in zip(chunk.chunk_offset, chunks, strict=True))
            places[f"c/{at}"] = chunk.byte_offset, chunk.size
    elif not one.chunks and one.id.get_offset() is not None:
        places["/".join(["c", *"0" * one.ndim])] = one.id.get_offset(), one.id.get_storage_size()
    if not places:
        group.create_array(name, data=one[...], chunks=chunks)
        return
    order = "big" if one.dtype.byteorder == ">" else "little"
    group.create_array(
        name,
        shape=one.shape,
        chunks=chunks,
        dtype=one.dtype.newbyteorder("="),
        serializer=codecs.BytesCodec(endian=order if one.dtype.itemsize > 1 else None),
        compressors=[known[number](values) for number, _, values, _ in filters] or None,
        fill_value=one.fillvalue,
        dimension_names=None,
    )
    for at, (offset, length) in places.items():
        store.set_virtual_ref(f"{name}/{at}", f"file://{file}", offset=offset, length=length)


def _numbers(dtype, shape=SHAPE):
    """Numbers of the whole range of a type, and NaN and infinity where it has them."""
    chance = np.random.default_rng(sum(map(ord, dtype)))
    kind = np.dtype(dtype)
    if kind.kind in "iu":
        limits = np.iinfo(kind)
        return chance.integers(limits.min, limits.max, shape, kind, endpoint=True)
    found = chance.normal(size=shape) * (1 + 1j * chance.normal(size=shape) if kind.kind == "c" else 1)
    found.flat[3], found.flat[70] = np.nan, np.inf
    return found.astype(kind)


def _smooth(shape=SHAPE):
    return np.round(20 * np.sin(np.arange(np.prod(shape)) / 90), 1).reshape(shape)


def corners_2(path):
    group = _start(path, 2)

    def add(name, values, chunks=CHUNKS, **how):
        how = {"compressors": numcodecs.Zstd(3)} | how
        group.create_array(name, shape=values.shape, dtype=values.dtype, chunks=chunks, **how)[...] = values

    _all_types(add)
    blosc = {name: numcodecs.Blosc(name, 5) for name in ("lz4", "lz4hc", "blosclz", "zlib", "zstd")}
    blosc["bits"] = numcodecs.Blosc("zstd", 3, numcodecs.Blosc.BITSHUFFLE)
    packed = {
        "plain": None,
        "gzip": numcodecs.GZip(6),
        "zlib": numcodecs.Zlib(6),
        "bz2": numcodecs.BZ2(6),
        "lz4": numcodecs.LZ4(),
        "lzma": numcodecs.LZMA(),
        "zstd": numcodecs.Zstd(9),
        "zstd-checksum": numcodecs.Zstd(3, checksum=True),
    }
    for name, codec in (packed | {f"blosc-{name}": codec for name, codec in blosc.items()}).items():
        add(name, _numbers("int16") // 100, compressors=codec)
    smooth = _smooth()
    for name, values, filters in (
        ("shuffle", _numbers("float32"), [numcodecs.Shuffle(4)]),
        ("delta", np.arange(np.prod(SHAPE), dtype="i4").reshape(SHAPE) * 7, [numcodecs.Delta("<i4")]),
        ("fixedscaleoffset", smooth, [numcodecs.FixedScaleOffset(2, 10, "<f8", "<i2")]),
        ("quantize", smooth, [numcodecs.Quantize(2, "<f8", "<f4")]),
        ("bitround", smooth.astype("f4"), [numcodecs.BitRound(7)]),
        ("packbits", smooth > 0, [numcodecs.PackBits()]),
        ("astype", np.round(smooth).astype("i8"), [numcodecs.AsType("<i2", "<i8")]),
        ("crc32", smooth, [numcodecs.CRC32()]),
        ("adler32", smooth, [numcodecs.Adler32()]),
        ("fletcher32", smooth, [numcodecs.Fletcher32()]),
        ("crc32c", smooth, [numcodecs.CRC32C()]),
    ):
        add(name, values, filters=filters)
    add("big-endian", _numbers("float32").astype(">f4"))
    add("other-order", _numbers("float32"), order="F")
    add("slashes", _numbers("float32"), chunk_key_encoding={"name": "v2", "separator": "/"})
    add("fill-nan", np.where(smooth > 0, smooth, np.nan), fill_value=np.nan)
    add("fill-none", smooth, fill_value=None)
    _layouts(group, add)
    words = _words()
    for name, values, how in (
        ("text-any-length", words, {"dtype": str}),
        ("text-same-length", words.astype("U"), {"dtype": words.astype("U").dtype}),
        ("bytes-same-length", _letters(), {"dtype": _letters().dtype}),
        ("text-grid", words[:42].reshape(6, 7), {"dtype": str}),
    ):
        chunks = (16,) if values.ndim == 1 else (4, 3)
        group.create_array(name, shape=values.shape, chunks=chunks, **how)[...] = values
    zarr.consolidate_metadata(path)


def corners_3(path):
    group = _start(path, 3)

    def add(name, values, chunks=CHUNKS, **how):
        how = {"compressors": codecs.ZstdCodec(level=3)} | how
        group.create_array(name, shape=values.shape, dtype=values.dtype, chunks=chunks, **how)[...] = values

    _all_types(add)
    packed = {
        "plain": None,
        "gzip": codecs.GzipCodec(level=6),
        "zlib": more.Zlib(level=6),
        "bz2": more.BZ2(level=6),
        "lz4": more.LZ4(),
        "lzma": more.LZMA(),
        "zstd": codecs.ZstdCodec(level=9),
        "zstd-checksum": codecs.ZstdCodec(level=3, checksum=True),
        "blosc-bits": codecs.BloscCodec(cname="zstd", shuffle="bitshuffle"),
    }
    names = "lz4", "lz4hc", "blosclz", "zlib", "zstd"
    packed |= {f"blosc-{name}": codecs.BloscCodec(cname=name, shuffle="shuffle") for name in names}
    for name, codec in packed.items():
        add(name, _numbers("int16") // 100, compressors=codec)
    smooth = _smooth()
    for name, values, filters in (
        ("delta", np.arange(np.prod(SHAPE), dtype="i4").reshape(SHAPE) * 7, [more.Delta(dtype="<i4")]),
        ("fixedscaleoffset", smooth, [more.FixedScaleOffset(offset=2, scale=10, dtype="<f8", astype="<i2")]),
        ("quantize", smooth.astype("f4"), [more.Quantize(digits=2, dtype="<f4")]),
        ("bitround", smooth.astype("f4"), [more.BitRound(keepbits=7)]),
        ("packbits", smooth > 0, [more.PackBits()]),
        ("astype", np.round(smooth).astype("i8"), [more.AsType(encode_dtype="<i2", decode_dtype="<i8")]),
        ("scale-offset", np.round(smooth), [codecs.ScaleOffset(offset=5.0, scale=2.0)]),
        ("cast", np.round(smooth), [codecs.CastValue(data_type="int16")]),
    ):
        add(name, values, filters=filters)
    for name, codec in (
        ("shuffle", more.Shuffle(elementsize=8)),
        ("crc32", more.CRC32()),
        ("adler32", more.Adler32()),
        ("fletcher32", more.Fletcher32()),
        ("crc32c", codecs.Crc32cCodec()),
    ):
        add(name, smooth, compressors=[codec])
    add("big-endian", _numbers("float32"), serializer=codecs.BytesCodec(endian="big"))
    add("other-order", _numbers("float32"), filters=[codecs.TransposeCodec(order=(1, 0))])
    add("dots", _numbers("float32"), chunk_key_encoding={"name": "default", "separator": "."})
    add("fill-nan", np.where(smooth > 0, smooth, np.nan), fill_value=np.nan)
    _layouts(group, add)
    _shards(group, add)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        add("uneven-chunks", _numbers("float32"), chunks=((5, 20, 20), (30, 1, 30)))
    words = _words()
    for name, values, dtype, how in (
        ("text-any-length", words, str, {}),
        ("text-same-length", words.astype("U"), words.astype("U").dtype, {}),
        ("bytes-same-length", _letters(), _letters().dtype, {}),
        ("text-grid", words[:42].reshape(6, 7), str, {}),
        ("text-shards", words, str, {"shards": (48,)}),
    ):
        chunks = (16,) if values.ndim == 1 else (4, 3)
        group.create_array(name, shape=values.shape, dtype=dtype, chunks=chunks, **how)[...] = values


def _start(path, version):
    warnings.simplefilter("ignore")  # that not everybody can read some of this is what it is for
    group = zarr.create_group(path, zarr_format=version)
    group.attrs.update({"title": "Corners", "numbers": [1, 2.5, -3], "nested": {"a": {"b": [True, None]}}, "ü": "ß"})
    return group


def _all_types(add):
    for dtype in TYPES:
        add(dtype, _numbers(dtype))
    add("bool", _numbers("int8") > 0)
    add("times", _numbers("int64").astype("M8[ns]"))
    add("durations", _numbers("int64").astype("m8[s]"))
    add("no-axes", np.array(-1.5), chunks=())
    add("no-rows", np.empty((0, 7), "f4"), chunks=(3, 4))


def _layouts(group, add):
    numbers = _numbers("float32")
    add("one-chunk", numbers, chunks=SHAPE)
    add("tiny-chunks", numbers, chunks=(3, 2))
    add("wide-chunks", numbers, chunks=(100, 200))
    group.create_group("in").create_group("a").create_array("group", data=numbers, chunks=CHUNKS)
    some = group.create_array("some-chunks", shape=SHAPE, dtype="i4", chunks=CHUNKS, fill_value=-7)
    some[20:30, 10:40] = 5
    some.attrs["units"] = "K"


def _shards(group, add):
    numbers, checksum = _numbers("float32"), codecs.Crc32cCodec()
    add("shards", numbers, chunks=(4, 5), shards=(20, 25))
    inner = [codecs.BytesCodec(), codecs.ZstdCodec()]
    for name, how in (
        ("shards-index-first", {"index_location": "start", "index_codecs": [codecs.BytesCodec()]}),
        ("shards-other-order", {"codecs": [codecs.TransposeCodec(order=(1, 0)), *inner, checksum]}),
        ("shards-in-shards", {"codecs": [codecs.ShardingCodec(chunk_shape=(2, 5), codecs=inner)]}),
    ):
        serializer = codecs.ShardingCodec(**{"chunk_shape": (4, 5), "codecs": inner} | how)
        add(name, numbers, chunks=(20, 25), serializer=serializer, compressors=None)
    some = group.create_array(
        "shards-some-chunks", shape=SHAPE, dtype="i4", chunks=(4, 5), shards=(20, 25), fill_value=-7
    )
    some[21:24, 10:40] = 5


def _words():
    return np.array([WORDS[i % 6] + str(i) * (i % 3) for i in range(50)], dtype=object)


def _letters():
    return np.array([b"", b"a", b"longest", b"mid"] * 10)


if __name__ == "__main__":
    import sys

    globals()[sys.argv[1]](*map(Path, sys.argv[2:]))
