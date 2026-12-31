"""What people ask of recordings of pulsars. The names of the files are those of data.toml."""

from pathlib import Path

from io_harness.question import Question, in_three_ways

LENGTH = {"Parkes": 8_400_896, "One-bit": 1 << 20, "GreenBank": 25_115, "Two-bits": 25_115, "Scaled": 16_384}  # samples
RAW = {"rule": "values"}  # the numbers may come in any type
CLOSE, FLOATS = {"rule": "close"}, {"rule": "near"}  # libraries scale with floats of 32 or 64 bits
SOURCE = {"fch1": 1919.8828125, "foff": -0.234375, "tsamp": 0.000256, "tstart": 59440.34, "source_name": "J0358+5404"}
BITS = tuple(f"{bits}-bits" for bits in (1, 2, 4, 8, 16, 32))
SIGPROC = (*BITS, "2-polarizations", "4-polarizations", "4-polarizations-2-bits", "signed", "rising", "one-channel")
SIGPROC += ("no-samples", "long-header", "cut-off")
SEARCH = (*BITS, *(f"{name}-2-polarizations" for name in BITS))
SEARCH += (
    "zero-offset",
    "zero-offset-4-bits",
    "rising",
    "without-scales",
    "one-row",
    "4-polarizations",
    "signed",
    "4-bits-4-axes",
)
FOLDED = ("folded", "folded-1-polarization", "folded-8-bits", "folded-floats")


def questions():
    return [*files(), *whole(), *some(), *training(), *corners(), *writes(), *distant(), *replaced()]


def _file(file, **more):
    return lambda draw: {"path": draw.file(file), **more}


def files():
    for name in LENGTH:
        yield Question(f"{name}: what it is", "files", "about", _file(name), files=(name,), **CLOSE)
    for column in ("DAT_WTS", "DAT_SCL", "OFFS_SUB"):
        title = f"Parkes: the column {column}"
        yield Question(title, "files", "column", _file("Parkes", name=column), files=("Parkes",))


def whole():
    for title, name, ask, more, rule in (
        ("Parkes: 1 million samples with 1 bit", "Parkes", "window", {"start": 1_000_000, "n": 1 << 20}, RAW),
        ("One-bit: all samples", "One-bit", "samples", {}, RAW),
        ("GreenBank: all samples with 8 bits", "GreenBank", "samples", {}, RAW),
        ("Two-bits: all samples", "Two-bits", "samples", {}, RAW),
        ("Scaled: all samples, scaled", "Scaled", "scaled", {"start": 0, "n": 1 << 14, "weighted": False}, FLOATS),
        ("Scaled: all samples, weighted", "Scaled", "scaled", {"start": 0, "n": 1 << 14, "weighted": True}, FLOATS),
        ("GreenBank: all samples without dispersion", "GreenBank", "dedispersed", {"dm": 57.1}, FLOATS),
    ):
        yield from in_three_ways(title, "whole", ask, given=_file(name, **more), files=(name,), **rule)

    def pulses(draw):
        return {"paths": sorted(map(str, Path(draw.file("Pulses")).glob("*.fits")))}

    # Up to 6000 in floats of 32 bits, of which some libraries take them, and the others make them at the end.
    yield from in_three_ways("Pulses: 38 files, scaled", "whole", "folded", given=pulses, files=("Pulses",), rule=0.01)


def _starts(name, n, k):
    return lambda draw: [draw.random.randrange(LENGTH[name] - n + 1) for _ in range(k)]


def some():
    for title, name, n, k, scaled in (
        ("Parkes: 1 window of 4096 samples", "Parkes", 4096, 1, False),
        ("Parkes: 64 windows of 1024 samples", "Parkes", 1024, 64, False),
        ("Parkes: 64 windows of 1024 samples, scaled", "Parkes", 1024, 64, True),
        ("One-bit: 64 windows of 1024 samples", "One-bit", 1024, 64, False),
        ("GreenBank: 64 windows of 128 samples", "GreenBank", 128, 64, False),
        ("GreenBank: 64 windows of 128 samples as floats", "GreenBank", 128, 64, True),
        ("Two-bits: 64 windows of 128 samples", "Two-bits", 128, 64, False),
        ("Scaled: 64 windows of 128 samples, scaled", "Scaled", 128, 64, True),
    ):

        def given(draw, name=name, n=n, k=k, scaled=scaled):
            return {"starts": _starts(name, n, k)(draw), "n": n, "scaled": scaled}

        said = {"opened": ("open", _file(name)), "files": (name,), "draws": 3} | (FLOATS if scaled else RAW)
        yield Question(title, "some", "windows", given, **said)
        if k == 1:
            said |= {"opened": ("open", lambda draw, name=name: {"path": draw.copy(name)}), "cold": True}
            yield Question(f"{title}, cold", "some", "windows", given, **said)

    def closed(draw):
        return {"path": draw.file("GreenBank"), "start": _starts("GreenBank", 256, 1)(draw)[0], "n": 256}

    title = "GreenBank: 1 window of 256 samples from a file that is not open"
    yield Question(title, "some", "window", closed, files=("GreenBank",), **RAW)
    for name, width in (("GreenBank", 128), ("Two-bits", 128)):

        def band(draw, width=width):
            first = draw.random.randrange(4096 - width)
            return {"first": first, "last": first + width}

        said = {"opened": ("open", _file(name)), "files": (name,), "draws": 3} | RAW
        yield Question(f"{name}: all samples of {width} channels", "some", "band", band, **said)


def training():
    for title, name, n, batches, size in (
        ("Parkes: 512 random windows of 1024 samples, 32 at a time", "Parkes", 1024, 16, 32),
        ("One-bit: 512 random windows of 1024 samples, 32 at a time", "One-bit", 1024, 16, 32),
        ("Two-bits: 64 random windows of 128 samples, 8 at a time", "Two-bits", 128, 8, 8),
        ("Scaled: 128 random windows of 128 samples, 16 at a time", "Scaled", 128, 8, 16),
    ):

        def given(draw, name=name, n=n, batches=batches, size=size):
            some = [_starts(name, n, size)(draw) for _ in range(batches)]
            return {"path": draw.file(name), "batches": some, "n": n, "scaled": True}

        yield from in_three_ways(title, "training", "epoch", given=given, files=(name,), **FLOATS)
    after = [[start] for start in range(0, 1 << 20, 1 << 14)]
    given = _file("Parkes", batches=after, n=1 << 14, scaled=False)
    title = "Parkes: 64 windows of 16384 samples, one after the other"
    yield from in_three_ways(title, "training", "epoch", given=given, files=("Parkes",), **RAW)


def corners():
    """Small files of all kinds. Only the answers are compared."""

    def ask(title, how, name, rule, **more):
        def given(draw):
            path = f"{draw.file('Corners')}/{name}"
            return {"paths": [path]} if how == "folded" else {"path": path, **more}

        said = {"files": ("Corners",), "timed": False}
        return Question(f"Corners: {name}: {title}", "corners", how, given, **said, **rule)

    for name in SIGPROC:
        yield ask("what it is", "about", f"{name}.fil", CLOSE)
        yield ask("all samples", "samples", f"{name}.fil", RAW)
    for name in SEARCH:
        yield ask("what it is", "about", f"{name}.sf", CLOSE)
        yield ask("all samples", "samples", f"{name}.sf", RAW)
        yield ask("scaled", "scaled", f"{name}.sf", FLOATS, start=50, n=100, weighted=False)
        yield ask("weighted", "scaled", f"{name}.sf", FLOATS, start=50, n=100, weighted=True)
    for name in FOLDED:
        yield ask("what it is", "about", f"{name}.fits", CLOSE)
        yield ask("the numbers of the file", "samples", f"{name}.fits", RAW)
        yield ask("scaled", "folded", f"{name}.fits", FLOATS)


def writes():
    for title, bits, prepare in (("8 bits", 8, lambda some: some), ("2 bits", 2, lambda some: some & 3)):

        def given(draw, bits=bits, prepare=prepare):
            numbers = prepare(draw.arrays("GreenBank-array"))
            return {"path": draw.new("written.fil"), "numbers": numbers, "bits": bits, "about": SOURCE}

        yield Question(
            f"write 25115 samples of 1024 channels with {title}",
            "writes",
            "write",
            given,
            files=("GreenBank-array",),
            look=lambda truth, path: {"about": truth.about(path), "samples": truth.samples(path)},
        )


def distant():
    def windows(name, n, k, scaled=False):
        return lambda draw: {"starts": _starts(name, n, k)(draw), "n": n, "scaled": scaled}

    for way, where in (("near", "a server nearby"), ("far", "a server far away")):
        yield _distant(f"GreenBank: 16 windows of 128 samples from {where}", way, windows("GreenBank", 128, 16))
        given = windows("Parkes", 1024, 16)
        yield _distant(f"Parkes: 16 windows of 1024 samples from {where}", way, given, "Parkes")
    title = "GreenBank: 16 windows of 128 samples from S3 far away"
    yield _distant(title, "far", windows("GreenBank", 128, 16), scheme="s3")
    for way, what in (
        ("whole", "a server that cannot send parts"),
        ("busy", "a server that says 503 once"),
        ("limited", "a server that says 429 once"),
        ("failing", "a server that says 500 once"),
        ("breaking", "connections that break once"),
    ):
        for scheme, how in (("http", ""), ("s3", "S3, ")):
            if (way, scheme) != ("whole", "s3"):
                title = f"GreenBank: 4 windows of 128 samples from {how}{what}"
                yield _distant(title, way, windows("GreenBank", 128, 4), scheme=scheme, timed=False)


def _distant(title, way, given, name="GreenBank", ask="windows", scheme="http", timed=True):
    def asked(draw):
        return {"url": draw.served(name, way, scheme), "ask": ask, "given": given(draw)}

    return Question(title, "distant", "distant", asked, files=(name,), timed=timed, **RAW)


def replaced():
    """Files that another program puts into the place of others, one right after the other."""
    names = ("One", "Other")
    for title, ask, rule in (("what it is", "about", CLOSE), ("all samples", "samples", RAW)):
        yield Question(
            f"{' or '.join(names)} at the same path: {title}",
            "replaced",
            ask,
            lambda draw: {"path": draw.one_of(*names)},
            files=names,
            draws=8,
            timed=False,
            **rule,
        )
