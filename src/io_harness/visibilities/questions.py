"""What people ask of visibilities. The names of the files are those of data.toml."""

from io_harness.question import Question, in_three_ways

ALL = ["vis", "flags", "weights", "uvw"]
# A part of each observation that is large enough to time: its number, and its rows and channels.
LARGE = {"ALMA": (0, 75_895, 166), "VLASS": (1, 73_536, 3), "VLA": (0, 18_290, 64), "SKA-Mid": (0, 179_645, 3)}
SMALL = {"LOFAR": (0, 13_875, 15), "MeerKAT": (0, 2034, 50), "VLA": (1, 18_290, 57), "VLASS": (3, 73_536, 3)}
OTHERS = {"ALMA-v4": (5, 900, 166)}
# Every telescope has its own habits. Only the answers are compared: how many parts there are in version 2 and in 4.
LAYOUTS = {
    "GBT-dish": (1, 1),
    "ALMA-dishes": (4, 20),
    "VLBA": (2, 2),
    "VLBI": (2, 2),
    "Venus": (1, 1),
    "SKA-Low": (1, 1),
    "GMRT": (1, 1),
    "ASKAP": (1, 1),
    "ngEHT": (2, 2),
    "VLA-SNR": (2, 4),
}
DISHES = ("GBT-dish", "ALMA-dishes")
ONLY_4 = {"3C286-v4": 1, "TWHya-v4": 1, "MeerKAT-v4": 1, "LOFAR-v4": 1}
ONLY_4 |= {"VLA-v4-shards": 2, "SKA-Mid-v4-shards": 1, "SKA-Mid-v4-unusual": 1, "GBT-dish-v4-unusual": 1}
BESIDE = {
    "VLBA-v4": ("antenna", "field_and_source_base", "gain_curve", "phase_calibration", "system_calibration", "weather"),
    "GBT-dish-v4": ("pointing", "system_calibration", "weather"),
    "SKA-Low-v4": ("antenna", "phased_array"),
    "Venus-v4": ("field_and_source_base",),
}
MOVING = ("Venus", "ALMA-dishes", "VLA-SNR")  # in version 2 only an ephemeris says where
IN_ONE_FILE = ("VLA-uvfits", "MWA-uvfits", "HERA-uvh5", "MWA-uvh5")


def questions():
    return [*whole(), *some(), *files(), *layouts(), *version_4(), *distant(), *replaced(), *large()]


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


def layouts():
    """Observations of many telescopes, in both versions of the Measurement Set. They are small."""
    found = {name: parts for name, (parts, _) in LAYOUTS.items()}
    found |= {f"{name}-v4": parts for name, (_, parts) in LAYOUTS.items()} | ONLY_4
    for name, parts in found.items():
        said = {"group": "layouts", "files": (name,), "timed": False}
        yield Question(f"{name}: what is in it", ask="about", given=_file(name), **said)
        wanted = [one for one in ALL if one != "uvw" or not name.startswith(DISHES)]
        for part in range(parts):
            given = _part(name, part)
            yield Question(f"{name}: all of part {part}", ask="read", given=given(quantities=wanted), **said)
        for part in sorted({0, parts - 1}):
            given = _part(name, part)
            if name.removesuffix("-v4") not in MOVING:
                yield Question(f"{name}: directions of part {part}", ask="directions", given=given(), **said)
            # A double has steps of a millionth of a second here, and version 4 counts from 1970.
            yield Question(f"{name}: times and antennas of part {part}", ask="pairs", given=given(), rule=2e-6, **said)
    for name in ("VLA", "VLA-v4", "3C286-v4", "GBT-dish", "GBT-dish-v4"):
        said = {"group": "layouts", "files": (name,), "timed": False}
        yield Question(f"{name}: which data it has", ask="kinds", given=_part(name, 0)(), **said)
    for name, datasets in BESIDE.items():
        for dataset in datasets:
            given = _part(name, 0)(name=f"{dataset}_xds")
            yield Question(
                f"{name}: {dataset.replace('_', ' ')}", "layouts", "beside", given, files=(name,), timed=False
            )


def version_4():
    """Observations in version 4 that are large enough to time."""
    for name in ("VLA-v4", "SKA-Mid-v4", "GBT-dish-v4", "VLA-v4-shards"):
        wanted = [one for one in ALL if one != "uvw" or not name.startswith(DISHES)]
        given = {"files": (name,), "given": _part(name, 0)(quantities=wanted)}
        yield from in_three_ways(f"{name}: a whole part", "version 4", "read", **given)
    for name, kind in (("VLA", "CORRECTED_DATA"), ("VLA-v4", "corrected"), ("3C286-v4", "CASA_R_0.5")):
        given = {"files": (name,), "given": _part(name, 0)(name=kind, quantities=ALL)}
        yield Question(f"{name}: a whole part of {kind}", "version 4", "kind", **given)
    for name in "VLA-v4", "VLA-v4-shards":
        yield from _some_of(name, *LARGE["VLA"][1:])


def distant():
    """Observations in version 4 on servers, where each piece is a file and a request of its own."""
    whole = {"part": 0, "quantities": ALL}
    for name, what, ask, given in (
        ("VLA-v4", "what is in it", "about", {}),
        ("VLA-v4", "a whole part", "read", whole),
        ("VLA-v4", "8 channels of all rows", "channels", {"part": 0, "start": 20, "stop": 28}),
        ("VLA-v4-shards", "a whole part", "read", whole),
        ("SKA-Mid-v4", "a whole part", "read", whole),
        ("HERA-uvh5", "everything", "read", whole),
    ):
        for way, where in (("near", "a server nearby"), ("far", "a server far away")):
            yield _distant(f"{name}: {what} from {where}", name, way, ask, given)
    yield _distant("VLA-v4: a whole part from S3 far away", "VLA-v4", "far", "read", whole, "s3")
    for way, what in (
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "connections that break once"),
    ):
        for scheme, how in (("http", ""), ("s3", "S3, ")):
            title = f"VLA-v4: a whole part from {how}{what}"
            yield _distant(title, "VLA-v4", way, "read", whole, scheme, timed=False)


def _distant(title, name, way, ask, given, scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "ask": ask, "given": given}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed)


def _some_of(name, rows, channels):
    said = {"group": "version 4", "files": (name,)}
    opened = {"opened": ("open", _part(name, 0)()), **said}

    def neighbours(draw):
        start = draw.random.randrange(rows - 4096)
        return {"start": start, "stop": start + 4096}

    def scattered(draw):
        return {"rows": [draw.random.randrange(rows) for _ in range(1024)]}

    def few(draw):
        start = draw.random.randrange(channels - 8)
        return {"path": draw.file(name), "part": 0, "start": start, "stop": start + 8}

    yield Question(f"{name}: 4096 neighbouring rows", ask="block", given=neighbours, **opened)
    yield Question(f"{name}: 1024 random rows", ask="rows", given=scattered, **opened)
    yield Question(f"{name}: 8 channels of all rows", ask="channels", given=few, **said)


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


def _part(name, part):
    """What makes the arguments for a part of a file, from the arguments besides these."""
    return lambda **more: lambda draw: {"path": draw.file(name), "part": part, **more}


def _file(name):
    return lambda draw: {"path": draw.file(name)}
