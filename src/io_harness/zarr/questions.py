"""What people ask of arrays in Zarr. The names of the files are those of data.toml."""

from io_harness.question import Question, in_three_ways

ERA5, HOURS, MAP = 1_051_896, 32, (721, 1440)  # the first hour that is there, and how many
WEATHER = ("2m_temperature", "10m_u_component_of_wind")
SUN, IMAGES = "2010/171A", 120
HRRR = (48, 1059, 1799)
SNOW = (67_200, 1750, 1750), (67_424, 2450, 2450)
EMBRYO = (8978, 6510)
NUCLEI = (1000, 0, 0), (1030, 2048, 2048)
KEEP = 1 << 28  # bytes of unpacked chunks, for questions where a library may live on them
# The arrays that make.py writes. Each has one thing that a careless reader does not know.
KINDS = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
KINDS += ("float16", "float32", "float64", "complex64", "complex128", "times", "durations", "no-axes", "no-rows")
CODECS = ("plain", "gzip", "zlib", "bz2", "lz4", "lzma", "zstd", "zstd-checksum")
CODECS += ("blosc-lz4", "blosc-lz4hc", "blosc-blosclz", "blosc-zlib", "blosc-zstd", "blosc-bits")
FILTERS = ("shuffle", "delta", "fixedscaleoffset", "quantize", "bitround", "packbits", "astype")
FILTERS += ("crc32", "adler32", "fletcher32", "crc32c")
STORED = ("big-endian", "other-order", "some-chunks", "one-chunk", "tiny-chunks", "wide-chunks", "in/a/group")
SHARDS = ("shards", "shards-index-first", "shards-other-order", "shards-some-chunks", "shards-in-shards")
CORNERS = {
    "Corners-2": (*KINDS, *CODECS, *FILTERS, *STORED, "fill-nan", "fill-none", "slashes"),
    "Corners-3": (
        *KINDS,
        *CODECS,
        *FILTERS,
        *STORED,
        *SHARDS,
        "fill-nan",
        "dots",
        "scale-offset",
        "cast",
        "uneven-chunks",
    ),
}
TEXTS = {
    "Corners-2": ("text-any-length", "text-same-length", "bytes-same-length", "text-grid"),
    "Corners-3": ("text-any-length", "text-same-length", "bytes-same-length", "text-grid", "text-shards"),
}


def questions():
    return [*files(), *whole(), *some(), *training(), *corners(), *writes(), *distant(), *replaced()]


def _file(name):
    return lambda draw: {"path": draw.file(name)}


def files():
    for name in ("ERA5", "HRRR", "SDO", "Embryo", "Nuclei", "Water", "Corners-2", "Corners-3"):
        said = {"group": "files", "given": _file(name), "files": (name,)}
        is_timed = name in ("HRRR", "SDO", "Embryo")
        yield Question(f"{name}: list everything", ask="about", timed=is_timed, **said)
        yield Question(f"{name}: all attributes", ask="attributes", timed=is_timed, **said)


def _part(name, array, start, stop):
    return lambda draw: {"path": draw.file(name), "name": array, "start": list(start), "stop": list(stop)}


def whole():
    first, last = (ERA5, 0, 0), (ERA5 + HOURS, *MAP)
    for title, name, array, start, stop in (
        (f"ERA5: {HOURS} hours of a map", "ERA5", WEATHER[0], first, last),
        ("SDO: 120 images of the Sun", "SDO", SUN, (0, 0, 0), (IMAGES, 512, 512)),
        ("Water: snow for 224 times", "Water", "SNEQV", *SNOW),
        ("Nuclei: 30 layers in shards", "Nuclei", "0", *NUCLEI),
    ):
        given = _part(name, array, start, stop)
        yield from in_three_ways(title, "whole", "part", given=given, files=(name,))
    for title, name, array in (
        ("HRRR: a whole forecast", "HRRR", "surface/TMP"),
        ("Embryo: a whole image in shards", "Embryo", "0"),
        ("ERA5-plain: 32 hours without a codec", "ERA5-plain", "2m_temperature"),
    ):
        given = {"given": lambda draw, n=name, a=array: {"path": draw.file(n), "name": a}, "files": (name,)}
        yield from in_three_ways(title, "whole", "array", **given)
    for name, array in (("Embryo", "7"), ("HRRR", "projection_x_coordinate"), ("ERA5", "latitude")):
        yield Question(
            f"{name}: the small array {array}",
            "whole",
            "array",
            lambda draw, n=name, a=array: {"path": draw.file(n), "name": a},
            files=(name,),
        )


def _opened(name, array, keep=0):
    said = {"opened": ("open", lambda draw: {"path": draw.file(name), "name": array, "keep": keep})}
    return said | {"files": (name,), "group": "some"}


def _places(least, most, size, n):
    """`n` random boxes between two corners of an array."""

    def draw_some(draw):
        ranges = [(a, b - side + 1) for a, b, side in zip(least, most, size, strict=True)]
        return {"starts": [[draw.random.randrange(a, b) for a, b in ranges] for _ in range(n)], "size": list(size)}

    return draw_some


def some():
    first, last = (ERA5, 0, 0), (ERA5 + HOURS, *MAP)
    for title, name, array, least, most, size, n in (
        ("ERA5: 1 map", "ERA5", WEATHER[0], first, last, (1, *MAP), 1),
        ("ERA5: 64 crops of 128 x 128", "ERA5", WEATHER[0], first, last, (1, 128, 128), 64),
        ("SDO: 64 crops of 128 x 128", "SDO", SUN, (0, 0, 0), (IMAGES, 512, 512), (1, 128, 128), 64),
        ("HRRR: 48 hours at 1 place", "HRRR", "surface/TMP", (0, 0, 0), HRRR, (48, 1, 1), 1),
        ("HRRR: 48 hours in 16 boxes of 32 x 32", "HRRR", "surface/TMP", (0, 0, 0), HRRR, (48, 32, 32), 16),
        ("Embryo: 1 cutout of 256 x 256", "Embryo", "0", (0, 0), EMBRYO, (256, 256), 1),
        ("Embryo: 64 cutouts of 128 x 128", "Embryo", "0", (0, 0), EMBRYO, (128, 128), 64),
        ("Nuclei: 16 boxes of 8 x 64 x 64", "Nuclei", "0", *NUCLEI, (8, 64, 64), 16),
        ("Water: 64 boxes of 8 x 32 x 32", "Water", "SNEQV", *SNOW, (8, 32, 32), 64),
        ("ERA5-plain: 1 map", "ERA5-plain", WEATHER[0], (0, 0, 0), (HOURS, *MAP), (1, *MAP), 1),
    ):
        given = _places(least, most, size, n)
        yield Question(title, ask="boxes", given=given, draws=3, **_opened(name, array))
        if n == 64:
            title += ", again and again"
            yield Question(title, ask="boxes", given=given, **_opened(name, array, KEEP))
    yield Question(
        "Embryo: 1 cutout of 256 x 256, cold",
        ask="boxes",
        given=_places((0, 0), EMBRYO, (256, 256), 1),
        cold=True,
        **_opened("Embryo", "0"),
    )

    def points(draw):
        return {
            "places": [[draw.random.randrange(a, b) for a, b in zip(*SNOW, strict=True)] for _ in range(1000)],
        }

    def coarse(draw):
        start = [draw.random.randrange(HRRR[0]), draw.random.randrange(4), draw.random.randrange(4)]
        return {"start": start, "stop": [start[0] + 1, *HRRR[1:]], "step": [1, 4, 4]}

    def hours(draw):
        rows = [ERA5 + draw.random.randrange(HOURS) for _ in range(16)]
        return {"path": draw.file("ERA5"), "names": list(WEATHER), "rows": rows}

    def images(draw):
        return {"rows": [draw.random.randrange(IMAGES) for _ in range(8)]}

    yield Question("Water: 1000 random points", ask="points", given=points, **_opened("Water", "SNEQV"))
    yield Question("HRRR: every 4th pixel of a map", ask="box", given=coarse, **_opened("HRRR", "surface/TMP"))
    yield Question("SDO: 8 random images", ask="rows", given=images, **_opened("SDO", SUN))
    yield Question("ERA5: 16 random hours of 2 arrays", "some", "together", hours, files=("ERA5",))


def training():
    def shuffled(length, size):
        def draw_all(draw):
            order = draw.random.sample(range(length), length)
            return [order[at : at + size] for at in range(0, length, size)]

        return draw_all

    for title, name, array, length, size in (
        ("SDO: an epoch of 120 images in random order", "SDO", SUN, IMAGES, 8),
        ("ERA5-plain: an epoch of 32 maps in random order", "ERA5-plain", WEATHER[0], HOURS, 4),
    ):
        batches = shuffled(length, size)
        given = {
            "given": lambda draw, n=name, a=array, b=batches: {
                "path": draw.file(n),
                "name": a,
                "batches": b(draw),
                "keep": KEEP,
            },
            "files": (name,),
        }
        yield from in_three_ways(title, "training", "epoch", **given)


def corners():
    """Small arrays of all types, codecs and layouts. Only the answers are compared."""
    for file, names in CORNERS.items():
        for name in names:
            yield Question(f"{file}: {name}", "corners", "array", _named(file, name), files=(file,), timed=False)
    for file, names in TEXTS.items():
        for name in names:
            yield Question(f"{file}: {name}", "corners", "texts", _named(file, name), files=(file,), timed=False)


def _named(file, name):
    return lambda draw: {"path": draw.file(file), "name": name}


def writes():
    for title, chunks, shards, codec in (
        ("write 32 maps, plain", (1, *MAP), None, None),
        ("write 32 maps, Blosc", (1, *MAP), None, "blosc"),
        ("write 32 maps, Zstandard in shards", (1, 103, 144), (8, *MAP), "zstd"),
    ):
        yield from (
            Question(
                f"{title}{'' if threads == 1 else f', {threads} threads'}",
                "writes",
                "write",
                lambda draw, chunks=chunks, shards=shards, codec=codec: {
                    "path": draw.new("written.zarr"),
                    "arrays": {"t2m": draw.arrays("ERA5-array")},
                    "chunks": chunks,
                    "shards": shards,
                    "codec": codec,
                },
                files=("ERA5-array",),
                look=lambda truth, path: {"about": truth.about(path), "t2m": truth.array(path, "t2m")},
                threads=threads,
            )
            for threads in (1, 4)
        )

    def box(draw):
        start = [draw.random.randrange(HOURS - 4), draw.random.randrange(500), draw.random.randrange(1000)]
        numbers = draw.arrays("ERA5-array")[:4, :200, :300]
        return {"path": draw.copy("ERA5-plain"), "name": WEATHER[0], "start": start, "numbers": numbers}

    yield Question(
        "write 4 x 200 x 300 numbers over a part of an array",
        "writes",
        "update",
        box,
        files=("ERA5-plain", "ERA5-array"),
        look=lambda truth, path: truth.array(path, WEATHER[0]),
    )


def distant():
    """Stores on servers, where each chunk or shard is a file and a request of its own."""
    hours = {"start": [ERA5, 0, 0], "stop": [ERA5 + 8, *MAP]}

    def cutouts(draw):
        return _places((0, 0), EMBRYO, (128, 128), 16)(draw)

    for title, name, array, ask, given in (
        ("ERA5: 8 hours of a map", "ERA5", WEATHER[0], "box", lambda draw: hours),
        ("HRRR: a whole forecast", "HRRR", "surface/TMP", "array", lambda draw: {}),
        ("Embryo: 16 cutouts of 128 x 128 in shards", "Embryo", "0", "boxes", cutouts),
    ):
        for way, where in (("near", "a server nearby"), ("far", "a server far away")):
            yield _distant(f"{title} from {where}", name, way, array, ask, given)
    whole = "HRRR", "far", "surface/TMP", "array", lambda draw: {}
    yield _distant("HRRR: a whole forecast from S3 far away", *whole, "s3")
    for way, what in (
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "connections that break once"),
    ):
        for scheme, how in (("http", ""), ("s3", "S3, ")):
            asked = "HRRR", way, "surface/TMP", "array", lambda draw: {}
            yield _distant(f"HRRR: a whole forecast from {how}{what}", *asked, scheme, timed=False)


def _distant(title, name, way, array, ask, given, scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "name": array, "ask": ask, "given": given(draw)}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed)


def replaced():
    """Stores that another program puts into the place of others, one right after the other."""
    names = ("Corners-2", "Corners-3")
    for ask, more in (("about", {}), ("array", {"name": "float32"}), ("array", {"name": "blosc-lz4"})):
        yield Question(
            f"{' or '.join(names)} at the same path: {more.get('name', 'list everything')}",
            "replaced",
            ask,
            lambda draw, more=more: {"path": draw.one_of(*names), **more},
            files=names,
            draws=8,
            timed=False,
        )
