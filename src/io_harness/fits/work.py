"""Questions about what people do with FITS files beyond reading and writing them: give tables to other libraries, feed
a training, prepare images for a model, and make new files from old ones, often with commands.
"""

from io_harness.fits.contract import KINDS
from io_harness.question import THREADS, Question, corners

TEXTS = ["TARGETID", "Z", "ZERR", "ZWARN", "SPECTYPE", "SUBTYPE", "TARGET_RA", "OBJTYPE"]  # of DESI, HDU 1
SOURCES = ["brick_primary", "objid", "type", "ra", "dec", "maskbits", "flux_g", "flux_r"]  # of LS10-catalogue
WHERE = {"DESI": ("Z", 0.5), "DESI-numbers": ("TILEID", 20_000), "LS10-catalogue": ("flux_r", 5.0)}
BANDS = {"g": "LS10-image-g", "r": "LS10-image-r", "z": "LS10-image-z"}
STEPS = {  # of reference.py, and the numbers that differ from those there
    "arcsinh": {"a": 10.0},
    "log": {},
    "sqrt": {},
    "minmax": {},
    "percentiles": {},
    "robust": {},
    "sigma": {},
    "background": {},
    "contrast": {},
    "zscale": {},
    "quantiles": {},
    "clip": {},
    "clip_once": {},
    "rebin": {},
}


def questions():
    yield from frames()
    yield from opened()
    yield from exports()
    yield from epochs()
    yield from transforms()
    yield from files()


def frames():
    for name, hdu, names, what in (
        ("DESI-numbers", 1, None, "397,500 rows of 20 columns with numbers"),
        ("LS10-catalogue", 1, None, "9,051 rows of 207 columns"),
        ("DESI", 1, TEXTS, "8 of 117 columns, two with text"),
    ):
        for kind in KINDS:
            yield Question(
                f"{name}: {what} for {kind}",
                "frames",
                "frame",
                lambda draw, name=name, hdu=hdu, names=names, kind=kind: {
                    "path": draw.file(name),
                    "hdu": hdu,
                    "names": names,
                    "kind": kind,
                },
                files=(name,),
            )


def opened():
    def table(name):
        return "open_table", lambda draw: {"path": draw.file(name), "hdu": 1}

    for name in ("DESI", "DESI-numbers", "LS10-catalogue"):
        said = {"group": "open tables", "opened": table(name), "files": (name,)}
        for kind in KINDS:
            if (name, kind) == ("DESI", "astropy"):
                continue  # single letters cannot be told from numbers there, as long as torchfits has the table
            yield Question(
                f"{name}: an open table for {kind}",
                ask="frame_of",
                given=lambda draw, kind=kind: {"kind": kind},
                **said,
            )
        column, least = WHERE[name]
        yield Question(
            f"{name}: rows of an open table that match",
            ask="where_of",
            given=lambda draw, column=column, least=least: {"column": column, "least": least},
            **said,
        )
        yield Question(
            f"{name}: an open table, 10,000 rows at a time",
            ask="batches_of",
            given=lambda draw: {"size": 10_000},
            **said,
        )
        yield Question(
            f"{name}: write an open table",
            ask="write_opened",
            given=lambda draw: {"path": draw.new("opened.fits")},
            look=lambda reader, path: reader.table(path, 1),
            **said,
        )
    yield Question(
        "DESI: a column with text of an open table",
        "open tables",
        "texts_of",
        lambda draw: {"name": "SPECTYPE"},
        opened=table("DESI"),
        files=("DESI",),
    )


def exports():
    numbers = ["TARGETID", "NIGHT", "MJD", "EXPTIME", "PETAL_LOC", "FIBERASSIGN_X"]
    for name, names, what in (
        ("DESI-numbers", numbers, "6 columns with numbers"),
        ("LS10-catalogue", SOURCES, "8 columns with truth values, texts and numbers"),
        ("LS10-catalogue", None, "all 207 columns"),
    ):
        for to in ("csv", "parquet", "arrow"):
            if names or to != "csv":  # which has no place for vectors
                yield Question(
                    f"{name}: {what} to a .{to}",
                    "exports",
                    "export",
                    lambda draw, name=name, names=names, to=to: {
                        "path": draw.file(name),
                        "hdu": 1,
                        "names": names,
                        "to": to,
                        "out": draw.new(f"table.{to}"),
                    },
                    files=(name,),
                    look=_exported,
                )


def _exported(reader, path):
    """What Arrow finds in the file. A .csv does not say what type its numbers have, so all are float64 here."""
    import pyarrow as pa
    from pyarrow import csv, feather, parquet

    if path.endswith(".parquet"):
        return parquet.read_table(path)
    if path.endswith(".arrow"):
        return feather.read_table(path)
    found = csv.read_csv(path)
    types = {"flux_g": pa.float32(), "flux_r": pa.float32(), "FIBERASSIGN_X": pa.float32()}
    return csv.read_csv(
        path,
        convert_options=csv.ConvertOptions(
            column_types={n: types.get(n) or t for n, t in zip(found.column_names, found.schema.types, strict=True)}
        ),
    )


def epochs():
    said = {"group": "epochs", "ask": "epoch", "given": lambda draw: {}}
    for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
        yield Question(
            f"DESI-numbers: an epoch over 397,500 rows of 3 columns in batches of 4096{how}",
            opened=(
                "open_rows",
                lambda draw: {
                    "path": draw.file("DESI-numbers"),
                    "hdu": 1,
                    "names": ["MJD", "NIGHT", "TILEID"],
                    "size": 4096,
                },
            ),
            files=("DESI-numbers",),
            threads=threads,
            **said,
        )
        yield Question(
            f"SDSS-spectrum: an epoch over 200 spectra in batches of 16{how}",
            opened=(
                "open_spectra",
                lambda draw: {
                    "paths": draw.copies("SDSS-spectrum", 200),
                    "hdu": 1,
                    "names": ["flux", "ivar"],
                    "size": 16,
                },
            ),
            files=("SDSS-spectrum",),
            threads=threads,
            share=200,
            **said,
        )
        for name, hdu, shape in (("XDF", 0, (5250, 5250)), ("LS10-image-r", 1, (3600, 3600))):
            yield Question(
                f"{name}: an epoch over 256 cutouts in batches of 32{how}",
                opened=(
                    "open_boxes",
                    lambda draw, name=name, hdu=hdu, shape=shape: {
                        "path": draw.file(name),
                        "hdu": hdu,
                        "corners": corners(draw, shape, 64, 256),
                        "side": 64,
                        "size": 32,
                    },
                ),
                files=(name,),
                threads=threads,
                share=256,
                **said,
            )
        yield Question(
            f"LS10-image: an epoch over 2 places in 3 bands{how}",
            opened=(
                "open_bands",
                lambda draw: {
                    "bands": [{band: draw.file(name) for band, name in BANDS.items()}] * 2,
                    "hdu": 1,
                    "size": 2,
                },
            ),
            files=tuple(BANDS.values()),
            threads=threads,
            share=2,
            **said,
        )
    yield Question(
        "NICMOS: an epoch over 200 images with labels from their headers in batches of 32, cold",
        "epochs",
        "labelled",
        lambda draw: {"paths": _numbered(draw.copies("NICMOS", 200)), "hdu": 1, "keyword": "EXTVER", "size": 32},
        files=("NICMOS",),
        cold=True,
        share=200,
    )


def _numbered(paths):
    """The same files, after each got a number of its own under the first EXTVER, which is in the header of HDU 1."""
    for i, path in enumerate(paths):
        with open(path, "r+b") as file:
            place = file.read(1 << 17).index(b"EXTVER  =") + 10
            file.seek(place)
            file.write(b"%20d" % (7 * i))
    return paths


def transforms():
    """Steps between the file and the model. Statistics depend on the order of additions, hence the rule."""
    batch = {"group": "transforms", "files": ("LS10-boxes",), "share": 32}
    for kind, options in STEPS.items():
        yield Question(
            f"LS10-boxes: {kind.replace('_', ' ')}",
            ask="transform",
            given=lambda draw, kind=kind, options=options: {
                "pixels": draw.arrays("LS10-boxes"),
                "kind": kind,
                "options": options,
            },
            rule="near",
            **batch,
        )
    for kind in ("flip", "turn", "dihedral"):
        yield Question(
            f"LS10-boxes: {kind}, at random",
            ask="augment",
            given=lambda draw, kind=kind: {"pixels": draw.arrays("LS10-boxes"), "kind": kind},
            **batch,
        )
    for kind in ("arcsinh", "log", "robust", "contrast", "clip"):
        for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
            yield Question(
                f"XDF-pixels: {kind} of an image of 2048 x 2048{how}",
                "transforms",
                "transform",
                lambda draw, kind=kind: {"pixels": draw.arrays("XDF-pixels")[None, None], "kind": kind, "options": {}},
                files=("XDF-pixels",),
                rule="near",
                threads=threads,
            )
    yield Question(
        "LS10-boxes: 3 images as one with colours",
        "transforms",
        "transform",
        lambda draw: {"pixels": draw.arrays("LS10-boxes"), "kind": "rgb", "options": {}},
        files=("LS10-boxes",),
        rule="near",
    )


def files():
    said = {"group": "commands"}
    for name, hdu in (("CFHT-plain", 0), ("XDF", 0), ("LS10-image-r", 1)):
        yield Question(
            f"{name}: statistics of an image",
            ask="stats",
            given=lambda draw, name=name, hdu=hdu: {"path": draw.file(name), "hdu": hdu},
            files=(name,),
            rule="near",
            **said,
        )
    for name in ("CFHT-plain", "DESI-numbers", "LS10-catalogue", "LS10-image-r"):
        yield Question(
            f"{name}: compare a file with a copy",
            ask="same",
            given=lambda draw, name=name: {"path": draw.file(name), "other": draw.copy(name)},
            files=(name,),
            **said,
        )
    yield Question(
        "NICMOS or EUVE: compare them",
        ask="same",
        given=lambda draw: {"path": draw.file("NICMOS"), "other": draw.file("EUVE")},
        files=("NICMOS", "EUVE"),
        timed=False,
        **said,
    )

    def image(reader, path):
        return reader.image(path, 0)

    def table(reader, path):
        return reader.table(path, 1)

    yield Question(
        "DESI-numbers: copy an HDU to a new file",
        ask="copy_hdu",
        given=lambda draw: {"path": draw.file("DESI-numbers"), "hdu": 1, "out": draw.new("copy.fits")},
        files=("DESI-numbers",),
        look=table,
        **said,
    )
    yield Question(
        "XDF: an image times 2.5",
        ask="multiply",
        given=lambda draw: {"path": draw.file("XDF"), "hdu": 0, "by": 2.5, "out": draw.new("times.fits")},
        files=("XDF",),
        look=image,
        rule="close",
        **said,
    )
    yield Question(
        "LS10-image: the difference of two bands",
        ask="subtract",
        given=lambda draw: {
            "path": draw.file("LS10-image-r"),
            "other": draw.file("LS10-image-g"),
            "hdu": 1,
            "out": draw.new("difference.fits"),
        },
        files=("LS10-image-r", "LS10-image-g"),
        look=image,
        **said,
    )
    yield Question(
        "LS10-image-r: a box to a new file",
        ask="cut",
        given=lambda draw: {
            "path": draw.file("LS10-image-r"),
            "hdu": 1,
            "corner": corners(draw, (2600, 2600), 1000, 1)[0],
            "size": (1000, 900),
            "out": draw.new("box.fits"),
        },
        files=("LS10-image-r",),
        look=lambda reader, path: [reader.image(path, 0), *reader.values([path], 0, ["CRPIX1", "CRPIX2", "CRVAL1"])],
        **said,
    )
    for codec in ("RICE_1", "GZIP_1", "HCOMPRESS_1"):
        yield Question(
            f"CFHT-plain: compress a file with {codec}",
            ask="compress",
            given=lambda draw, codec=codec: {
                "path": draw.file("CFHT-plain"),
                "codec": codec,
                "out": draw.new("image.fits.fz"),
            },
            files=("CFHT-plain",),
            look=lambda reader, path: reader.image(path, 1),
            **said,
        )
    for name, look in (("LS10-image-r", image), ("DESI-packed", table)):
        yield Question(
            f"{name}: a file without its compression",
            ask="decompress",
            given=lambda draw, name=name: {"path": draw.file(name), "out": draw.new("plain.fits")},
            files=(name,),
            look=look,
            **said,
        )
