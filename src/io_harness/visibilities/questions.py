"""What people ask of visibilities. The names of the files are those of data.toml."""

from io_harness.question import Question, in_three_ways

ALL = ["vis", "flags", "weights", "uvw"]
# A part of each observation that is large enough to time: its number, and its rows and channels.
LARGE = {"ALMA": (0, 75_895, 166), "VLASS": (1, 73_536, 3), "VLA": (0, 18_290, 64), "SKA-Mid": (0, 179_645, 3)}
SMALL = {"LOFAR": (0, 13_875, 15), "MeerKAT": (0, 2034, 50), "VLA": (1, 18_290, 57), "VLASS": (3, 73_536, 3)}
OTHERS = {"ALMA-v4": (5, 900, 166)}
IN_ONE_FILE = ("VLA-uvfits", "MWA-uvfits", "HERA-uvh5", "MWA-uvh5")


def questions():
    return [*whole(), *some(), *files(), *replaced(), *large()]


def whole():
    for name, (part, _, _) in (LARGE | OTHERS).items():
        given = dict(
            ask="read",
            given=lambda draw, n=name, p=part: {"path": draw.file(n), "part": p, "quantities": ALL},
            files=(name,),
        )
        yield from in_three_ways(f"{name}: a whole part", "whole", **given)
    for name, (part, _, _) in SMALL.items():
        yield Question(
            f"{name}: part {part}",
            "whole",
            "read",
            lambda draw, n=name, p=part: {"path": draw.file(n), "part": p, "quantities": ALL},
            files=(name,),
            timed=name == "LOFAR",
        )
    for quantity in ("vis", "uvw"):
        yield Question(
            f"ALMA: {quantity} alone",
            "whole",
            "read",
            lambda draw, q=quantity: {"path": draw.file("ALMA"), "part": 0, "quantities": [q]},
            files=("ALMA",),
        )


def some():
    for name, (part, rows, channels) in LARGE.items():
        opened = "open", lambda draw, n=name, p=part: {"path": draw.file(n), "part": p}

        def neighbours(draw, rows=rows):
            start = draw.random.randrange(rows - 4096)
            return {"start": start, "stop": start + 4096}

        def scattered(draw, rows=rows):
            return {"rows": [draw.random.randrange(rows) for _ in range(1024)]}

        yield Question(f"{name}: 4096 neighbouring rows", "some", "block", neighbours, opened=opened, files=(name,))
        yield Question(f"{name}: 1024 random rows", "some", "rows", scattered, opened=opened, files=(name,))
        if channels > 8:

            def few(draw, name=name, part=part, channels=channels):
                start = draw.random.randrange(channels - 8)
                return {"path": draw.file(name), "part": part, "start": start, "stop": start + 8}

            yield Question(f"{name}: 8 channels of all rows", "some", "channels", few, files=(name,))
    yield Question(
        "ALMA-v4: 8 channels of all rows",
        "some",
        "channels",
        lambda draw: {"path": draw.file("ALMA-v4"), "part": 5, "start": 80, "stop": 88},
        files=("ALMA-v4",),
    )


def files():
    for name in ("ALMA", "VLASS", "LOFAR", "MeerKAT"):
        yield Question(f"{name}: what is in it", "files", "about", _file(name), files=(name,))
    for name in IN_ONE_FILE:
        yield Question(f"{name}: what is in it", "files", "about", _file(name), files=(name,), timed=False)
        yield Question(
            f"{name}: everything",
            "files",
            "read",
            lambda draw, n=name: {"path": draw.file(n), "part": 0, "quantities": ALL},
            files=(name,),
            timed=name in ("VLA-uvfits", "MWA-uvfits", "HERA-uvh5"),
        )


def replaced():
    """Observations that another program puts into the place of others, one right after the other."""
    names = ("LOFAR", "MeerKAT", "SKA-Mid")
    for ask, more in (("about", {}), ("read", {"part": 0, "quantities": ALL})):
        yield Question(
            f"{' or '.join(names)} at the same path: {ask}",
            "replaced",
            ask,
            lambda draw, more=more: {"path": draw.one_of(*names), **more},
            files=names,
            draws=8,
            timed=False,
        )


def large():
    """An observation of several GB, which is not there unless somebody fetched it."""
    name, files = "HLTau", ("HLTau",)

    def part(draw, **more):
        return {"path": draw.file(name), "part": 0, **more}

    whole = {"files": files, "given": lambda draw: part(draw, quantities=ALL)}
    yield Question(f"{name}: what is in it", "large", "about", _file(name), files=files)
    yield from in_three_ways(f"{name}: a whole part", "large", "read", **whole)
    few = {"files": files, "given": lambda draw: part(draw, start=1, stop=3)}
    yield from in_three_ways(f"{name}: 2 of 4 channels of all rows", "large", "channels", **few)


def _file(name):
    return lambda draw: {"path": draw.file(name)}
