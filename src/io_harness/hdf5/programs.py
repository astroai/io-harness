"""Questions about what files of other programs mean, and about changes in files that are there."""

from io_harness.question import THREADS, Question


def questions():
    return [*meanings(), *cells(), *changes()]


def meanings():
    """Numbers with units, and tables, as the programs that wrote the file understand them."""
    for name, dataset, what, lengths in (
        ("GOES", "CMI", "brightness of a satellite image", (10848, 10848)),
        ("OISST", "sst", "temperature of the sea", (1, 1, 720, 1440)),
    ):
        for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
            yield _question(name, f"{what}{how}", "decoded", {"name": dataset}, rule="close", threads=threads)
        yield Question(
            f"{name}: {what} in 32 boxes",
            "programs",
            "decoded_boxes",
            lambda draw, lengths=lengths: {
                "starts": [[draw.random.randrange(max(1, n - 255)) for n in lengths] for _ in range(32)],
                "size": [min(n, 256) for n in lengths],
            },
            opened=("open_decoded", lambda draw, n=name, d=dataset: {"path": draw.file(n), "name": d}),
            files=(name,),
            rule="close",
        )
    columns = ["ID", "Name", "Length", "Data"]
    yield _question(
        "MATLAB-features", "a table with 500 series", "matlab_table", {"name": "TimeSeries", "names": columns}
    )


def cells():
    """Matrices of single cells and genes, of which the file has only what is not 0."""
    for name, matrix, cells, genes in (("Mouse", "raw/X", 12_640, 18_560), ("PBMC-1k", "matrix", 1222, 33_538)):
        for threads, how in ((1, ""), (THREADS, f", {THREADS} threads")):
            yield Question(
                f"{name}: 256 random cells of {genes:,} genes{how}",
                "programs",
                "dense_rows",
                lambda draw, cells=cells: {"rows": [draw.random.randrange(cells) for _ in range(256)]},
                opened=("open_sparse", lambda draw, n=name, m=matrix: {"path": draw.file(n), "name": m}),
                files=(name,),
                threads=threads,
            )


def changes():
    """What a program does to a file that is there. Each call gets a new copy of it."""

    def maps(draw, n):
        first = draw.random.randrange(1464 - n)
        return draw.arrays("NCEP-array")[first : first + n]

    def vectors(draw, n):
        import numpy as np

        return np.random.default_rng(draw.random.randrange(1 << 32)).random((n, 1024), "f4").astype("f2")

    def some(draw, n):
        return sorted(draw.random.sample(range(4403), n))

    ncep = {"files": ("NCEP", "NCEP-array"), "look": lambda truth, path: truth.array(path, "pres")}
    yield Question(
        "NCEP: 10 more maps, gzip",
        "changes",
        "append",
        lambda draw: {"path": draw.copy("NCEP"), "name": "pres", "piece": maps(draw, 10)},
        **ncep,
    )
    yield Question(
        "NCEP: 10 other maps in random places, gzip",
        "changes",
        "replace",
        lambda draw: {
            "path": draw.copy("NCEP"),
            "name": "pres",
            "rows": sorted(draw.random.sample(range(1464), 10)),
            "piece": maps(draw, 10),
        },
        **ncep,
    )
    seen = {"files": ("Proteins",), "look": lambda truth, path: truth.tree(path, "")}
    yield Question(
        "Proteins: 500 new datasets",
        "changes",
        "add",
        lambda draw: {
            "path": draw.copy("Proteins"),
            "arrays": {f"new{i:03}": one for i, one in enumerate(vectors(draw, 500))},
        },
        **seen,
    )
    yield Question(
        "Proteins: other numbers in 500 of 4,403 datasets",
        "changes",
        "overwrite",
        lambda draw: {"path": draw.copy("Proteins"), "numbers": some(draw, 500), "arrays": list(vectors(draw, 500))},
        **seen,
    )
    yield Question(
        "Proteins: without 500 of 4,403 datasets",
        "changes",
        "remove",
        lambda draw: {"path": draw.copy("Proteins"), "numbers": some(draw, 500)},
        **seen,
    )
    yield Question(
        "Proteins: 3 attributes for each of 500 datasets",
        "changes",
        "describe",
        lambda draw: {
            "path": draw.copy("Proteins"),
            "numbers": some(draw, 500),
            "attributes": [
                {"organism": "Escherichia coli", "length": 100 + i, "scores": [0.5, i / 7]} for i in range(500)
            ],
        },
        files=("Proteins",),
        look=lambda truth, path: truth.attributes(path),
    )


def _question(name, what, ask, more, **how):
    return Question(
        f"{name}: {what}", "programs", ask, lambda draw: {"path": draw.file(name), **more}, files=(name,), **how
    )
