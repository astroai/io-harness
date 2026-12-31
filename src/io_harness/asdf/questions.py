"""What people ask of files of ASDF. The names of the files are those of data.toml."""

from io_harness.question import Question, corners, in_three_ways

IMAGE, SIDE = (4088, 4088), 128
SCIENCE = ("roman/data", "roman/err", "roman/dq")
KEEP = 1 << 28  # bytes of unpacked data, for questions where a library may live on them
CHOICE = tuple(f"roman/meta/{name}" for name in ("exposure/type", "exposure/exposure_time", "instrument/detector"))
REFERENCE = ("anchor", "ascii", "basic", "complex", "compressed", "endian", "exploded", "float", "int", "scalars")
REFERENCE += ("shared", "stream", "structured", "unicode_bmp", "unicode_spp")
# The arrays that make.py writes. Each has one thing that a careless reader does not know.
KINDS = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
KINDS += ("float16", "float32", "float64", "complex64", "complex128")
LAYOUTS = ("big-endian", "big-endian-complex", "no-axes", "no-rows", "one-axis", "five-axes", "part-of-a-block")
LAYOUTS += ("every-third", "same-block", "same-again", "other-order", "turned", "backwards", "in/a/0/list")
LAYOUTS += ("masked", "masked-by-a-number")
INLINE = ("inline-integers", "inline-floats", "inline-booleans", "inline-complex")
CODECS = tuple(
    f"{codec}{what}" for codec in ("zlib", "bzp2", "lz4", "lz4f", "zstd", "blsc") for what in ("", "-noise", "-empty")
)


def questions():
    return [*files(), *whole(), *some(), *training(), *small(), *writes(), *distant(), *replaced()]


def _file(file, **more):
    return lambda draw: {"path": draw.file(file), **more}


def _copy(file, **more):
    """For a cold disk, if nothing is packed: a library may map a file that is asked for often, and keep it so for a
    while. Nobody can drop its pages then. A new file has a price of its own, because a careful library looks twice.
    """
    return lambda draw: {"path": draw.copy(file), **more}


def files():
    for name in ("Roman", "Mosaic", "Segments", "WCS", "Corners", "Blocks", "Objects"):
        said = {"group": "files", "given": _file(name), "files": (name,)}
        is_timed = name in ("Roman", "Mosaic", "WCS")
        for title, ask in (("list all arrays", "about"), ("everything that it says", "tree"), ("all tags", "tags")):
            yield Question(f"{name}: {title}", ask=ask, timed=is_timed, **said)
    given = _file("Roman", names=list(CHOICE))
    yield Question("Roman: 3 values to choose an image by", "files", "values", given, files=("Roman",))


def whole():
    for title, name, names in (
        ("Roman: an image", "Roman", SCIENCE[:1]),
        ("Roman: an image, its errors and its flags", "Roman", SCIENCE),
        ("Mosaic: an image", "Mosaic", SCIENCE[:1]),
        ("Segments: which pixel belongs to what", "Segments", SCIENCE[:1]),
        ("Plain: an image without compression", "Plain", ("data",)),
        ("Packed: a quarter of an image in zlib", "Packed", ("zlib",)),
        ("Packed: a quarter of an image in bzip2", "Packed", ("bzp2",)),
    ):
        given = _file(name, names=list(names))
        yield from in_three_ways(title, "whole", "arrays", given=given, files=(name,))
    for name in ("Roman", "Mosaic", "WCS"):
        yield Question(f"{name}: all arrays", "whole", "everything", _file(name), files=(name,))
    given = _file("Segments", name="roman/skyvals")
    yield Question("Segments: a table of the sky", "whole", "records", given, files=("Segments",))


def _opened(name, names, keep=0, take=_file):
    said = {"opened": ("open", take(name, names=list(names), keep=keep))}
    return said | {"files": (name,), "group": "some"}


def _places(n, size=SIDE):
    return lambda draw: {"starts": [list(place) for place in corners(draw, IMAGE, size, n)], "size": [size, size]}


def some():
    for title, name, names, n, size in (
        ("Roman: 1 cutout of 256 x 256", "Roman", SCIENCE[:1], 1, 256),
        ("Roman: 64 cutouts of 128 x 128", "Roman", SCIENCE[:1], 64, SIDE),
        ("Roman: 64 cutouts of 128 x 128 with errors and flags", "Roman", SCIENCE, 64, SIDE),
        ("Segments: 64 cutouts of 128 x 128", "Segments", SCIENCE[:1], 64, SIDE),
        ("Plain: 1 cutout of 256 x 256", "Plain", ("data",), 1, 256),
        ("Plain: 64 cutouts of 128 x 128", "Plain", ("data",), 64, SIDE),
    ):
        given = _places(n, size)
        yield Question(title, ask="boxes", given=given, draws=3, **_opened(name, names))
        if n == 64:
            title += ", again and again"
            yield Question(title, ask="boxes", given=given, **_opened(name, names, KEEP))
        else:
            yield Question(
                f"{title}, cold",
                ask="boxes",
                given=given,
                cold=True,
                **_opened(name, names, take=_copy if name == "Plain" else _file),
            )

    def closed(draw):
        start = corners(draw, IMAGE, 256, 1)[0]
        stop = [place + 256 for place in start]
        return {"path": draw.file("Roman"), "name": SCIENCE[0], "start": list(start), "stop": stop}

    def coarse(draw):
        return {"start": [draw.random.randrange(4), draw.random.randrange(4)], "stop": list(IMAGE), "step": [4, 4]}

    def rows(draw):
        return {"rows": [draw.random.randrange(IMAGE[0]) for _ in range(100)]}

    title = "Roman: 1 cutout of 256 x 256 from a file that is not open"
    yield Question(title, "some", "part", closed, files=("Roman",))
    yield Question("Roman: every 4th pixel", ask="box", given=coarse, **_opened("Roman", SCIENCE[:1]))
    yield Question("Roman: 100 random rows", ask="rows", given=rows, **_opened("Roman", SCIENCE[:1]))


def training():
    for title, name, names in (
        ("Roman: 1024 random cutouts with errors and flags, 32 at a time", "Roman", SCIENCE),
        ("Plain: 1024 random cutouts, 32 at a time", "Plain", ("data",)),
    ):

        def given(draw, name=name, names=names):
            batches = [_places(32)(draw)["starts"] for _ in range(32)]
            size = [SIDE, SIDE]
            return {"path": draw.file(name), "names": list(names), "batches": batches, "size": size, "keep": KEEP}

        ways = in_three_ways(title, "training", "epoch", given=given, files=(name,))
        yield from (one for one in ways if not (one.cold and name == "Plain"))  # see _copy


def small():
    """Small arrays of all types, codecs and layouts. Only the answers are compared."""

    def ask(title, how, file, **more):
        return Question(title, "corners", how, _file(file, **more), files=(file,), timed=False)

    for name, names in (("Corners", (*KINDS, *LAYOUTS, *INLINE)), ("Blocks", (*CODECS, "small-pieces"))):
        for array in names:
            yield ask(f"{name}: {array}", "arrays", name, names=[array])
    for array in ("words", "letters", "word-grid", "inline-words"):
        yield ask(f"Corners: {array}", "texts", "Corners", name=array)
    yield ask("Corners: records", "records", "Corners", name="records")
    for array in ("masked", "masked-by-a-number"):
        yield ask(f"Corners: the mask of {array}", "mask", "Corners", name=array)
    for name in REFERENCE:
        for title, how in (("the tree", "tree"), ("list all arrays", "about"), ("all arrays", "everything")):

            def given(draw, name=name):
                return {"path": f"{draw.file('Reference')}/{name}.asdf"}

            title = f"Reference: {title} of {name}"
            yield Question(title, "corners", how, given, files=("Reference",), timed=False)


def writes():
    for codec in (None, "lz4", "zlib"):

        def given(draw, codec=codec):
            image = draw.arrays("Roman-array")
            tree = {"meta": {"telescope": "ROMAN", "exposure": 1.5}, "data": image}
            return {"path": draw.new("written.asdf"), "tree": tree, "codec": codec}

        yield Question(
            f"write an image, {codec or 'plain'}",
            "writes",
            "write",
            given,
            files=("Roman-array",),
            look=lambda truth, path: {"about": truth.about(path), "data": truth.arrays(path, ["data"])},
        )


def distant():
    def cutouts(draw):
        return {"names": [SCIENCE[0]], **_places(16)(draw)}

    for title, name, ask, given in (
        ("Roman: 3 values to choose an image by", "Roman", "values", lambda draw: {"names": list(CHOICE)}),
        ("Roman: 16 cutouts of 128 x 128", "Roman", "boxes", cutouts),
        ("Mosaic: an image", "Mosaic", "arrays", lambda draw: {"names": [SCIENCE[0]]}),
    ):
        for way, where in (("near", "a server nearby"), ("far", "a server far away")):
            yield _distant(f"{title} from {where}", name, way, ask, given)
    plain = "Plain", "far", "boxes", lambda draw: {"names": ["data"], **_places(16)(draw)}
    yield _distant("Plain: 16 cutouts of 128 x 128 from a server far away", *plain)
    yield _distant("Roman: 16 cutouts of 128 x 128 from S3 far away", "Roman", "far", "boxes", cutouts, "s3")
    for way, what in (
        ("whole", "a server that cannot send parts"),
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "connections that break once"),
    ):
        for scheme, how in (("http", ""), ("s3", "S3, ")):
            asked = "Segments", way, "boxes", cutouts
            if (way, scheme) != ("whole", "s3"):
                yield _distant(f"Segments: 16 cutouts from {how}{what}", *asked, scheme, timed=False)


def _distant(title, name, way, ask, given, scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "ask": ask, "given": given(draw)}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed)


def replaced():
    """Files that another program puts into the place of others, one right after the other."""
    names = ("Corners", "Blocks")
    for title, ask, more in (
        ("list everything", "about", {}),
        ("float32", "arrays", {"names": ["float32"]}),
        ("int16", "arrays", {"names": ["int16"]}),
    ):
        yield Question(
            f"{' or '.join(names)} at the same path: {title}",
            "replaced",
            ask,
            lambda draw, more=more: {"path": draw.one_of(*names), **more},
            files=names,
            draws=8,
            timed=False,
        )
