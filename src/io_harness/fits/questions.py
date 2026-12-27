"""The questions about FITS files. Each group stands for one kind of work, and most of them ask about several files that
differ in what makes that work hard.
"""

import functools
from dataclasses import replace
from pathlib import Path

from io_harness.fits import work
from io_harness.fits.cfitsio import errors
from io_harness.question import THREADS, Draw, Listed, Question, Rows, arrays, corners, in_three_ways

SIDE = 64
# name of the file: HDU, shape
SURVEYS = {
    "LS10": (1, (3600, 3600)),
    "DES": (1, (10000, 10000)),
    "CFHT": (3, (4644, 2112)),
    "PS1": (1, (6243, 6240)),
    "ZTF": (1, (3080, 3072)),
    "LCO": (1, (2042, 3054)),
    "LS10-maskbits": (1, (3600, 3600)),
    "HMI": (1, (1024, 1024)),
    "PS1-mask": (1, (6243, 6240)),  # GZIP_1
    "XDF-gzip": (1, (2048, 2048)),  # GZIP_2
}
PLAIN = {"XDF": (0, (5250, 5250)), "CFHT-plain": (0, (4644, 2112))}
OTHERS = {  # only the pixels are compared, because their codecs are among the ones above
    "DES": (2,),
    "LS10-invvar-g": (1,),
    "LS10-maskbits": (2,),
    "LS10-nexp": (1,),
    "LS10-depth": (1,),
    "LS10-edge": (1,),
    "LCO": (3,),
    "NICMOS": (1, 2, 3, 4, 5),
    "WFPC2": (0,),
    "EUVE": (1, 2, 3, 4),
}
MANY = {"ZTF": 20}  # cutouts in a long row of them. ZTF has a single tile, which takes most readers 10 ms each time
TRAINED, FILES = ("LS10", "PS1-mask", "XDF-gzip", "CFHT-plain"), 16  # a training takes a box here and a box there
CODECS = {
    "CFHT-pixels": (None, "RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1"),
    "XDF-pixels": (None, "RICE_1", "GZIP_2", "HCOMPRESS_1"),
}
# Codecs may move a pixel of XDF by 0.00025, which is what CFITSIO does, so two of them may be twice as far apart.
STEP = 0.0005
FEW = ("TARGETID", "PSF_TO_FIBER_SPECFLUX", "FIBER_RA")  # of the 29 columns of DESI, HDU 2, with 397,500 rows
ROWS = 397_500


def questions():
    asked = [
        *images(),
        *simplest(),
        *again(),
        *cutouts(),
        *headers(),
        *distant(),
        *tables(),
        *writes(),
        *changes(),
        *replaced(),
        *work.questions(),
        *large(),
    ]
    return [_and_verify(question) if question.look else question for question in asked]


def _and_verify(question):
    """In what a reader has written, fitsverify has to find the same errors as in what the truth reader has: none, or
    those that a real file had before it was changed.
    """
    look = question.look

    def both(reader, path):
        is_fits = Path(path).suffix in (".fits", ".fz", ".gz")
        return {"content": look(reader, path), "errors": errors(path) if is_fits else None}

    return replace(question, look=both)


def images():
    for name, (hdu, _) in (SURVEYS | PLAIN).items():
        given = dict(ask="image", files=(name,), given=lambda draw, n=name, h=hdu: {"path": draw.file(n), "hdu": h})
        yield from in_three_ways(f"{name}: whole image", "images", **given)
    for file, threads, what in (
        (Draw.file, 1, "a .fits.gz"),
        (Draw.copy, 1, "a new .fits.gz"),
        (Draw.copy, THREADS, f"a new .fits.gz, {THREADS} threads"),
    ):
        yield Question(
            f"WISE-gz: whole image of {what}",
            "images",
            "image",
            lambda draw, file=file: {"path": file(draw, "WISE-gz"), "hdu": 0},
            files=("WISE-gz",),
            threads=threads,
        )
    for name, hdus in OTHERS.items():
        for hdu in hdus:
            yield Question(
                f"{name}: HDU {hdu}",
                "images",
                "image",
                lambda draw, n=name, h=hdu: {"path": draw.file(n), "hdu": h},
                files=(name,),
                timed=False,
            )
    for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
        yield Question(  # nothing of it is mapped yet, which costs more the more threads there are
            f"CFHT-plain: whole image of a new file{how}",
            "images",
            "image",
            lambda draw: {"path": draw.copy("CFHT-plain"), "hdu": 0},
            files=("CFHT-plain",),
            threads=threads,
        )
    yield Question(
        "NICMOS: 100 new files",
        "images",
        "images",
        lambda draw: {"paths": draw.copies("NICMOS", 100), "hdu": 1},
        files=("NICMOS",),
        share=100,
    )
    for name, hdu, files, size in (("HMI", 1, 32, 8), ("CFHT-plain", 0, 8, 4)):  # to decode, and only to copy
        for threads, cold, how in ((1, False, ""), (THREADS, False, f", {THREADS} threads"), (1, True, ", cold")):
            yield Question(
                f"{name}: an epoch over {files} images in batches of {size}{how}",
                "images",
                "epoch",
                lambda draw: {},
                opened=(
                    "open_training",
                    lambda draw, n=name, h=hdu, many=files, size=size: {
                        "paths": draw.copies(n, many),
                        "hdu": h,
                        "size": size,
                    },
                ),
                files=(name,),
                threads=threads,
                cold=cold,
                share=files,
            )


def cutouts():
    """Boxes from images. Where a cold question reads a small part of a file, the file has to be new in each call: a
    disk or a server remembers what the calls before have read, for one library more of it than for another.
    """
    for name, (hdu, shape) in (SURVEYS | PLAIN).items():
        many = MANY.get(name, 200)

        def some(draw, n, hdu=hdu, shape=shape, **files):
            return {**files, "hdu": hdu, "corners": corners(draw, shape, SIDE, n), "size": SIDE}

        def places(draw, shape=shape, many=many):
            return {"corners": corners(draw, shape, SIDE, many), "size": SIDE}

        def opened(draw, name=name, hdu=hdu):
            return {"path": draw.file(name), "hdu": hdu}

        said = {"group": "cutouts", "files": (name,)}
        for n, cold, what, find in (
            (1, False, "open, 1 cutout", Draw.file),
            (1, True, "open a new file, 1 cutout, cold", Draw.copy),
            (many, False, f"open, {many} cutouts", Draw.file),
            (many, True, f"open, {many} cutouts, cold", Draw.file),
        ):
            yield Question(
                f"{name}: {what}",
                ask="cutouts",
                given=lambda draw, name=name, n=n, find=find, some=some: some(draw, n, path=find(draw, name)),
                cold=cold,
                draws=10 if n == 1 and not cold else 1,
                **said,
            )
        if name in TRAINED:
            yield Question(
                f"{name}: 1 cutout from each of {FILES} new files, cold",
                ask="cutout_from",
                given=lambda draw, name=name, some=some: some(draw, FILES, paths=draw.copies(name, FILES)),
                cold=True,
                share=FILES,
                **said,
            )
        image = {"opened": ("open_image", opened), "given": places, "share": many}
        yield Question(f"{name}: cutouts of an open image, one by one", ask="cutout_of", **image, **said)
        yield Question(f"{name}: cutouts of an open image, at once", ask="cutouts_of", **image, **said)


def simplest():
    """The one call that reads whatever there is, which is the first that people try."""
    for name, what, group in (("LS10", "whole image", "images"), ("LS10-catalogue", "whole table", "tables")):
        for file, which in ((Draw.copy, " of a new file"), (Draw.file, "")):
            yield Question(
                f"{name}: {what}{which}, by the simplest call",
                group,
                "read",
                lambda draw, n=name, file=file: {"path": file(draw, n), "hdu": 1},
                files=(name,),
            )


def again():
    """Second and third readings of files that were cold, as in the later rounds of a training."""
    for name, what, ask, given in (
        ("XDF", "whole image", "image", {"hdu": 0}),
        ("PS1", "whole image", "image", {"hdu": 1}),
        ("DESI", "3 of 29 columns", "columns", {"hdu": 2, "names": list(FEW)}),
        ("LS10-catalogue", "whole table", "table", {"hdu": 1}),
    ):
        for before, time in enumerate(("first", "second", "third")):
            if before or name == "LS10-catalogue":  # the others are among the questions of their groups
                yield Question(
                    f"{name}: {what}, the {time} time from a cold disk",
                    "again",
                    ask,
                    lambda draw, name=name, given=given: {"path": draw.file(name), **given},
                    files=(name,),
                    cold=True,
                    before=before,
                )


def distant():
    """Files on servers: near and far ones for the time, and unreliable ones for the answer."""
    box = {"hdu": 1, "corners": [[5000, 5000]], "size": SIDE}
    rows = {"hdu": 2, "names": list(FEW), "start": 200_000, "stop": 201_000}
    for name, what, ask, given in (
        ("LS10", "whole image", "image", {"hdu": 1}),
        ("CFHT-plain", "whole image", "image", {"hdu": 0}),
        ("DES", "1 cutout", "cutouts", box),
        ("DESI", "1000 neighbouring rows", "slice", rows),
        ("LS10", "header", "header", {"hdu": 1}),
    ):
        for way, where in (("near", "a server nearby"), ("far", "a server far away")):
            yield _distant(f"{name}: {what} from {where}", name, way, ask, given)
    yield _distant("DES: 1 cutout from S3 far away", "DES", "far", "cutouts", box, scheme="s3")
    for way, what in (
        ("whole", "a server that only sends whole files"),
        ("silent", "a server that does not say how long a file is"),
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "a connection that breaks once"),
    ):
        for ask, given in (("image", {"hdu": 1}), ("cutouts", {**box, "corners": [[500, 500]]})):
            yield _distant(f"HMI: {ask.rstrip('s')} from {what}", "HMI", way, ask, given, timed=False)
            if way not in ("whole", "silent"):
                yield _distant(f"HMI: {ask.rstrip('s')} from S3, {what}", "HMI", way, ask, given, "s3", timed=False)


def _distant(title, name, way, ask, given, scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "ask": ask, "given": given}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed)


def headers():
    for name, hdu in (("SDSS-spectrum", 0), ("Chandra", 1), ("DESI", 1), ("NICMOS", 0), ("WFPC2", 1), ("LS10", 1)):
        yield Question(
            f"{name}: header",
            "headers",
            "header",
            lambda draw, n=name, h=hdu: {"path": draw.file(n), "hdu": h},
            files=(name,),
        )
    new = {"group": "headers", "files": ("NICMOS",), "share": 100}
    yield Question(
        "NICMOS: headers of 100 new files",
        ask="headers",
        given=lambda draw: {"paths": draw.copies("NICMOS", 100), "hdu": 0},
        **new,
    )
    yield Question(
        "NICMOS: headers of 100 new files, cold",
        ask="headers",
        given=lambda draw: {"paths": draw.copies("NICMOS", 100), "hdu": 0},
        cold=True,
        **new,
    )
    yield Question(
        "NICMOS: 3 keywords of 100 new files",
        ask="values",
        given=lambda draw: {
            "paths": draw.copies("NICMOS", 100),
            "hdu": 0,
            "keywords": ["TELESCOP", "EXPTIME", "FILTER"],
        },
        **new,
    )
    for ask, what in (("all_headers", "all headers of a new file"), ("count", "number of HDUs of a new file")):
        yield Question(
            f"SDSS-spectrum: {what}",
            "headers",
            ask,
            lambda draw: {"path": draw.copy("SDSS-spectrum")},
            files=("SDSS-spectrum",),
        )

    for name, what in (("LS10", "a compressed image"), ("XDF", "an image")):
        hdu = (SURVEYS | PLAIN)[name][0]
        yield Question(
            f"{name}: shape of {what}",
            "headers",
            "shape",
            lambda draw, n=name, h=hdu: {"path": draw.file(n), "hdu": h},
            files=(name,),
        )


def tables():
    def desi(draw, **more):
        return {"path": draw.file("DESI"), "hdu": 2, "names": list(FEW), **more}

    def packed(draw, **more):
        return {"path": draw.file("DESI-packed"), "hdu": 1, "names": list(FEW), **more}

    said, compressed = ({"group": "tables", "files": (name,)} for name in ("DESI", "DESI-packed"))
    numbers = [*FEW, "NIGHT", "EXPID", "MJD", "TILEID", "EXPTIME", "PETAL_LOC", "DEVICE_LOC", "FIBERASSIGN_X"]
    for names, what in ((FEW, "3 of 29 columns"), (numbers, "11 of 29 columns")):
        for cold in False, True:
            yield Question(
                f"DESI: {what}{', cold' if cold else ''}",
                ask="columns",
                given=lambda draw, names=names: {"path": draw.file("DESI"), "hdu": 2, "names": list(names)},
                cold=cold,
                **said,
            )
    yield Question(f"DESI: 3 columns, {THREADS} threads", ask="columns", given=desi, threads=THREADS, **said)
    yield Question(
        "DESI: 1000 random rows",
        ask="rows",
        given=lambda draw: desi(draw, rows=draw.random.sample(range(ROWS), 1000)),
        **said,
    )

    def neighbours(draw):
        start = draw.random.randrange(ROWS - 1000)
        return {"start": start, "stop": start + 1000}

    yield Question(
        "DESI: 1000 neighbouring rows",
        ask="slice",
        given=lambda draw: desi(draw, **neighbours(draw)),
        draws=5,
        **said,
    )
    for least, share in ((60.27, "1 %"), (31.49, "half")):
        yield Question(
            f"DESI: 3 columns where {share} match",
            ask="where",
            given=lambda draw, least=least: desi(draw, column="FIBER_DEC", least=least),
            **said,
        )
    for name, hdu, what in (
        ("DESI", 1, "74,412 rows of 117 columns"),
        ("DESI", 2, "397,500 rows of 29 columns"),
        ("LS10-catalogue", 1, "9,051 rows of 207 columns"),
        ("Chandra", 1, "316,835 rows of 26 columns, one of 32 bits"),
        ("SDSS-spectrum", 2, "1 row of 126 columns"),
        ("WFPC2", 1, "ASCII table, 4 rows of 49 columns"),
        ("EUVE", 5, "3 rows with text"),
    ):
        yield Question(
            f"{name}: whole table, {what}",
            "tables",
            "table",
            lambda draw, n=name, h=hdu: {"path": draw.file(n), "hdu": h},
            files=(name,),
            timed=name not in ("WFPC2", "EUVE"),
            rule="close" if name == "WFPC2" else "exact",  # CFITSIO rounds decimal numbers more than once
        )
    yield Question(
        "LS10-catalogue: 5 of 207 columns, with truth values and vectors",
        ask="columns",
        given=lambda draw: {
            "path": draw.file("LS10-catalogue"),
            "hdu": 1,
            "names": ["brick_primary", "objid", "ra", "maskbits", "apflux_r"],
        },
        group="tables",
        files=("LS10-catalogue",),
    )
    for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
        yield Question(
            f"Chandra-gz: 3 of 26 columns of a new .fits.gz{how}",
            ask="columns",
            given=lambda draw: {"path": draw.copy("Chandra-gz"), "hdu": 1, "names": ["time", "energy", "pha"]},
            group="tables",
            files=("Chandra-gz",),
            threads=threads,
        )
    yield Question(
        "WFPC2: 4 of 49 columns of an ASCII table",
        ask="columns",
        given=lambda draw: {
            "path": draw.file("WFPC2"),
            "hdu": 1,
            "names": ["CRVAL1", "DETECTOR", "PHOTFLAM", "GPIXELS"],
        },
        group="tables",
        files=("WFPC2",),
        rule="close",
    )
    yield Question(
        "DESI: 3 columns of all rows, 10,000 at a time",
        ask="batches",
        given=lambda draw: desi(draw, size=10_000),
        **said,
    )
    for cold in False, True:
        yield Question(
            f"DESI-packed: 3 of 29 columns{', cold' if cold else ''}",
            ask="packed_columns",
            given=packed,
            cold=cold,
            **compressed,
        )
    # Some libraries unpack the file into a copy, and read that one from then on. With a new file they cannot.
    for file, what in ((Draw.file, ""), (Draw.copy, " of a new file")):
        yield Question(
            f"DESI-packed: whole table{what}",
            ask="packed_table",
            given=lambda draw, file=file: {"path": file(draw, "DESI-packed"), "hdu": 1},
            **compressed,
        )
    yield Question(
        "DESI-packed: 3 of 29 columns of a new file",
        ask="packed_columns",
        given=lambda draw: packed(draw) | {"path": draw.copy("DESI-packed")},
        **compressed,
    )
    yield Question(
        "DESI-packed: 1000 neighbouring rows",
        ask="packed_slice",
        given=lambda draw: packed(draw, **neighbours(draw)),
        draws=5,
        **compressed,
    )
    yield Question(
        "DESI-packed: 1000 random rows",
        ask="packed_rows",
        given=lambda draw: packed(draw, rows=draw.random.sample(range(ROWS), 1000)),
        **compressed,
    )
    yield Question(
        "DESI: check the checksums of a table",
        ask="verify",
        given=lambda draw: {"path": draw.file("DESI"), "hdu": 2},
        **said,
    )
    for ask, what in (("ragged", "rows of different lengths"), ("ragged_arrays", "the same, an array for each row")):
        yield Question(
            f"NICER: {what}",
            "tables",
            ask,
            lambda draw: {"path": draw.file("NICER"), "hdu": 2, "name": "MATRIX"},
            files=("NICER",),
        )


def writes():
    for name, codecs in CODECS.items():
        for codec in codecs:
            yield Question(
                f"write {name}, {codec or 'plain'}",
                "writes",
                "write_image",
                lambda draw, n=name, c=codec: {"path": draw.new("image.fits"), "pixels": draw.arrays(n), "codec": c},
                files=(name,),
                look=lambda reader, path, h=int(bool(codec)): reader.image(path, h),
                rule=STEP if name == "XDF-pixels" and codec in ("RICE_1", "HCOMPRESS_1") else "exact",
            )
    for name in CODECS:
        yield Question(
            f"write {name} as a .fits.gz",
            "writes",
            "write_image",
            lambda draw, n=name: {"path": draw.new("image.fits.gz"), "pixels": draw.arrays(n), "codec": None},
            files=(name,),
            look=lambda reader, path: [reader.image(path, 0), Path(path).read_bytes()[:2] == b"\x1f\x8b"],
            timed=name == "XDF-pixels",  # Python's zlib takes 14 seconds for the other
        )
    yield Question(
        "write 100 images of 64 x 64",
        "writes",
        "write_images",
        lambda draw: {
            "paths": [draw.new(f"small-{i}.fits") for i in range(100)],
            "pixels": draw.arrays("XDF-pixels")[:SIDE, :SIDE].copy(),
        },
        files=("XDF-pixels",),
        look=lambda reader, path: reader.image(path, 0),
        share=100,
    )
    for threads in (1, THREADS):
        yield Question(
            f"write DESI-columns, 397,500 rows of 20 columns{_and(threads)}",
            "writes",
            "write_table",
            lambda draw: {"path": draw.new("table.fits"), "columns": draw.arrays("DESI-columns")},
            files=("DESI-columns",),
            look=_look_at_table,
            threads=threads,
        )

    yield Question(
        "write DESI-columns, 100 rows of 20 columns",
        "writes",
        "write_table",
        lambda draw: {"path": draw.new("few.fits"), "columns": _part(draw, "DESI-columns", 0, 100)},
        files=("DESI-columns",),
        look=_look_at_table,
    )
    yield Question(
        "write DESI-columns, 397,500 rows of 20 columns, in batches of 1000",
        "writes",
        "write_batches",
        lambda draw: {
            "path": draw.new("batches.fits"),
            "batches": [_part(draw, "DESI-columns", start, start + 1000) for start in range(0, ROWS, 1000)],
        },
        files=("DESI-columns",),
        look=_look_at_table,
    )
    yield Question(
        "write LS10-columns, 9,051 rows with truth values and vectors",
        "writes",
        "write_table",
        lambda draw: {
            "path": draw.new("mixed.fits"),
            "columns": {name: one for name, one in draw.arrays("LS10-columns").items() if one.dtype.kind != "U"},
        },
        files=("LS10-columns",),
        look=_look_at_table,
    )
    yield Question(
        "write LS10-columns, 9,051 rows of numbers and texts from lists of Python",
        "writes",
        "write_lists",
        lambda draw: {"path": draw.new("lists.fits"), "columns": _lists(str(draw.find("LS10-columns")))},
        files=("LS10-columns",),
        look=_look_at_table,
    )
    for ask, what in (("write_ragged", "a list with an array for each"), ("write_arrow", "Arrow")):
        yield Question(
            f"write DESI-visits, 74,412 rows of different lengths from {what}",
            "writes",
            ask,
            lambda draw, ask=ask: {
                "path": draw.new("rows.fits"),
                "columns": _visits(str(draw.find("DESI-visits")), arrow=ask == "write_arrow"),
            },
            files=("DESI-visits",),
            look=_look_at_visits,
        )


def _part(draw, name, start, stop):
    return {column: values[start:stop] for column, values in draw.arrays(name).items()}


@functools.cache
def _lists(path):
    return {name: Listed(arrays(path)[name]) for name in ("objid", "brickname", "type", "ra", "dec", "flux_r")}


def _look_at_table(reader, path):
    return reader.table(path, 1)


@functools.cache
def _visits(path, n=None, arrow=False):
    """The first `n` rows of DESI-visits."""
    found = arrays(path)
    lengths = found["lengths"][:n]
    return {"TARGETID": found["TARGETID"][:n], "FIBERASSIGN_X": Rows(found["values"][: lengths.sum()], lengths, arrow)}


def _look_at_visits(reader, path):
    return [reader.columns(path, 1, ["TARGETID"]), reader.ragged(path, 1, "FIBERASSIGN_X")]


def _and(threads):
    return f", {threads} threads" if threads > 1 else ""


def replaced():
    """Files that another program puts into the place of others, one right after the other."""
    images, tables = ("NICMOS", "EUVE"), ("SDSS-spectrum", "LS10-catalogue")
    for ask, names, more in (
        ("count", images, {}),
        ("shape", images, {"hdu": 1}),
        ("header", images, {"hdu": 1}),
        ("all_headers", images, {}),
        ("image", images, {"hdu": 1}),
        ("cutouts", images, {"hdu": 1, "corners": [(0, 0), (99, 150)], "size": SIDE}),
        ("table", tables, {"hdu": 1}),
        ("read", images, {"hdu": 1}),
        ("read", tables, {"hdu": 1}),
    ):
        yield Question(
            f"{' or '.join(names)} at the same path: {ask}",
            "replaced",
            ask,
            lambda draw, names=names, more=more: {"path": draw.one_of(*names), **more},
            files=names,
            draws=8,
            timed=False,
        )


def large():
    """Files of several GB, which are not there unless somebody fetched them."""
    given = {"files": ("CANDELS",), "given": lambda draw: {"path": draw.file("CANDELS"), "hdu": 0}}
    yield from in_three_ways("CANDELS: whole image of 5.2 GB", "large", "image", **given)
    for cold in False, True:
        yield Question(
            f"CANDELS: open, 200 cutouts{', cold' if cold else ''}",
            "large",
            "cutouts",
            lambda draw: {
                "path": draw.file("CANDELS"),
                "hdu": 0,
                "corners": corners(draw, (40_500, 32_400), SIDE, 200),
                "size": SIDE,
            },
            files=("CANDELS",),
            cold=cold,
        )
    names = ["RA", "DEC", "FLUX_R", "FLUX_IVAR_R", "EBV"]
    given = {"files": ("LS10-sweep",)}

    def columns(draw):
        return {"path": draw.file("LS10-sweep"), "hdu": 1, "names": names}

    def bright(draw):
        return columns(draw) | {"column": "FLUX_R", "least": 100.5}

    what = "LS10-sweep, 3.7 million rows of 130 columns"
    yield from in_three_ways(f"{what}: 5 columns", "large", "columns", given=columns, **given)
    yield Question(f"{what}: 5 columns of the bright ones", "large", "where", bright, **given)


def changes():
    """What happens in a file that is there already. Each call gets a new copy."""

    def table(reader, path):
        return reader.table(path, 2)

    def columns(reader, path):
        return reader.columns(path, 2, list(FEW))

    yield Question(
        "NICMOS: set 1 value in a file",
        "changes",
        "set_values",
        lambda draw: {"path": draw.copy("NICMOS"), "hdu": 0, "values": {"EXPTIME": 12.5}},
        files=("NICMOS",),
        look=lambda reader, path: reader.header(path, 0),
    )
    yield Question(
        "NICMOS: add 40 values to a file",
        "changes",
        "set_values",
        lambda draw: {"path": draw.copy("NICMOS"), "hdu": 0, "values": {f"NEW{i}": i / 8 for i in range(40)}},
        files=("NICMOS",),
        look=lambda reader, path: [reader.header(path, 0), reader.image(path, 5)],
    )
    said = {"group": "changes", "files": ("DESI", "DESI-columns")}
    yield Question(
        "DESI: replace a column",
        ask="replace_column",
        given=lambda draw: {
            "path": draw.copy("DESI"),
            "hdu": 2,
            "name": "FIBER_RA",
            "values": draw.arrays("DESI-columns")["PLATE_RA"],
        },
        look=columns,
        **said,
    )
    yield Question(
        "DESI: delete 1000 rows",
        ask="delete_rows",
        given=lambda draw: {"path": draw.copy("DESI"), "hdu": 2, "start": 5000, "stop": 6000},
        look=table,
        **said,
    )

    def hdus(reader, path):
        return [reader.count(path), *(reader.image(path, i) for i in range(1, reader.count(path)))]

    def pixels(draw):
        return draw.arrays("XDF-pixels")[:500, :400].copy()

    said = {"group": "changes", "files": ("NICMOS", "XDF-pixels"), "look": hdus}
    yield Question(
        "NICMOS: insert an image before the others",
        ask="insert_image",
        given=lambda draw: {"path": draw.copy("NICMOS"), "hdu": 1, "pixels": pixels(draw)},
        **said,
    )
    yield Question(
        "NICMOS: put a larger image in the place of one",
        ask="replace_image",
        given=lambda draw: {"path": draw.copy("NICMOS"), "hdu": 2, "pixels": pixels(draw)},
        **said,
    )
    yield Question(
        "NICMOS: delete an image", ask="delete_hdu", given=lambda draw: {"path": draw.copy("NICMOS"), "hdu": 2}, **said
    )
    said = {"group": "changes", "files": ("XDF", "XDF-pixels")}
    yield Question(
        "XDF: new values for 500 x 400 pixels",
        ask="write_box",
        given=lambda draw: {"path": draw.copy("XDF"), "hdu": 0, "corner": (1000, 2000), "pixels": pixels(draw)},
        look=lambda reader, path: reader.image(path, 0),
        **said,
    )
    yield Question(
        "XDF: write the checksums",
        ask="add_checksums",
        given=lambda draw: {"path": draw.copy("XDF"), "hdu": 0},
        look=lambda reader, path: [reader.verify(path, 0), reader.image(path, 0)],
        **said,
    )

    def numbers(draw, **more):
        return {"path": draw.copy("DESI-numbers"), "hdu": 1, **more}

    def some(draw, n=1000):
        return {name: values[7 : 7 + n] for name, values in draw.arrays("DESI-columns").items()}

    yield Question(
        "DESI-visits: append 1000 rows of different lengths",
        "changes",
        "append_ragged",
        lambda draw: {
            "path": draw.copy("DESI-visits-table"),
            "hdu": 1,
            "columns": _visits(str(draw.find("DESI-visits")), 1000),
        },
        files=("DESI-visits", "DESI-visits-table"),
        look=_look_at_visits,
    )

    def one(draw):
        return draw.arrays("DESI-columns")["TARGETID"][::-1].copy()

    said = {
        "group": "changes",
        "files": ("DESI-numbers", "DESI-columns"),
        "look": lambda reader, path: reader.table(path, 1),
    }
    for what, ask, given in (
        ("append 1000 rows", "append", lambda draw: numbers(draw, columns=some(draw))),
        ("new values for 1000 rows", "update_rows", lambda draw: numbers(draw, start=5000, columns=some(draw))),
        ("insert 1000 rows", "insert_rows", lambda draw: numbers(draw, start=5000, columns=some(draw))),
        ("insert a column", "insert_column", lambda draw: numbers(draw, name="NEW", values=one(draw))),
        ("take out a column", "drop_column", lambda draw: numbers(draw, name="TARGETID")),
    ):
        for threads in (1, THREADS) if ask == "insert_rows" else (1,):
            yield Question(f"DESI-numbers: {what}{_and(threads)}", ask=ask, given=given, threads=threads, **said)
