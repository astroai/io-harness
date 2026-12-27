"""Questions about files of other fields of science, in the formats that programs and communities have built on HDF5."""

from io_harness.question import THREADS, Question

FILES = (
    "Nanopore",
    "Nanopore-gzip",
    "Eiger",
    "Jungfrau",
    "MATLAB-features",
    "MATLAB-sleep",
    "Corals",
    "Forecasts",
    "EEG-tables",
    "Mouse",
    "PatchCamelyon",
    "Heart",
)
MANY = "Nanopore", "Jungfrau", "MATLAB-features"  # hundreds or thousands of datasets
PACKED = "NCEP-zfp", "GOES-jpegls"


def questions():
    """Everything in each file first, which is only about the answer where one asks for less of it."""
    for name in (*FILES, *PACKED):
        for ask, what, more in (
            ("about", "list everything", {}),
            ("attributes", "all attributes", {}),
            ("tree", "all numbers in the file", {"group": ""}),
        ):
            yield _question(name, what, ask, more, timed=name in MANY)

    # The raw signal of each molecule that went through a pore, all of different lengths.
    for name, many, n in (("Nanopore", 1000, 200), ("Nanopore-gzip", 500, 20)):
        for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
            yield Question(
                f"{name}: the signals of {n} random molecules{how}",
                "fields",
                "each",
                lambda draw, n=n, many=many: {"numbers": [draw.random.randrange(many) for _ in range(n)]},
                opened=("open_each", lambda draw, name=name: {"path": draw.file(name), "inner": "Raw/Signal"}),
                files=(name,),
                threads=threads,
            )
    for name, dataset, what in (
        ("Eiger", "data", "3 frames of a detector"),
        ("Jungfrau", "entry/data/data", "4 images of a detector"),
        ("MATLAB-sleep", "C_soavg", "waves of sleep"),
        ("Mouse", "X", "12,640 cells of 2,000 genes"),
        ("NCEP-zfp", "accuracy", "a field packed with ZFP"),
        ("NCEP-zfp", "rate", "a field packed with ZFP at a rate"),
        ("NCEP-zfp", "reversible", "a field packed with ZFP that loses nothing"),
        ("GOES-jpegls", "CMI", "an image packed with JPEG-LS"),
    ):
        for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
            yield _question(name, f"{what}{how}", "array", {"name": dataset}, threads=threads)
    yield _question("Jungfrau", "where 256 parts of a detector are", "tree", {"group": "entry/instrument/ELE_D0"})
    yield _question("MATLAB-features", "all cells", "tree", {"group": "#refs#"})
    yield _question("Corals", "a table of pandas", "frame", {"key": "mortality_and_spectra"})
    yield _question("Forecasts", "a list of 71 MB", "lists", {"name": "df/block0_values"})
    yield _question("Heart", "577 lines of raw data", "lists", {"name": "dataset/data", "field": "data"})
    yield _question(
        "EEG-tables", "3 of 39 fields", "fields", {"name": "open/dblock_0", "names": ["MiPf", "LLPf", "HEOG"]}
    )
    yield _question("Mouse", "the names of 18,560 genes", "texts", {"name": "raw/var/_index"})
    for name, dataset, many, what in (("Mouse", "X", 12_640, "cells"), ("PatchCamelyon", "x", 1639, "images")):
        yield Question(
            f"{name}: 256 random {what}",
            "fields",
            "rows",
            lambda draw, many=many: {"rows": [draw.random.randrange(many) for _ in range(256)]},
            opened=("open", lambda draw, name=name, dataset=dataset: {"path": draw.file(name), "name": dataset}),
            files=(name,),
        )
    for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
        yield _question("Galaxy10-jpeg", f"21,785 images as JPEG{how}", "lists", {"name": "images"}, threads=threads)
    yield Question(
        "Galaxy10-jpeg: 64 random images as JPEG",
        "fields",
        "some_lists",
        lambda draw: {"rows": [draw.random.randrange(21_785) for _ in range(64)]},
        opened=("open", lambda draw: {"path": draw.file("Galaxy10-jpeg"), "name": "images"}),
        files=("Galaxy10-jpeg",),
    )
    yield Question(
        "PatchCamelyon: an epoch in random order, batches of 64",
        "fields",
        "epoch",
        lambda draw: {
            "path": draw.file("PatchCamelyon"),
            "names": ["x"],
            "size": 64,
            "seed": draw.random.randrange(1000),
        },
        files=("PatchCamelyon",),
        share=1639,
    )


def _question(name, what, ask, more, **how):
    return Question(
        f"{name}: {what}", "fields", ask, lambda draw: {"path": draw.file(name), **more}, files=(name,), **how
    )
