"""What can be asked about any visibilities, see io_harness/sweep.py: all quantities of some parts, all kinds of data
that they have, and some rows and channels.
"""

import math

from io_harness import plans
from io_harness.visibilities.readers.truth import ALL, Reader

PARTS = 4  # that are asked for, of those with the same number of polarizations
TIMES = 2e-6  # seconds since 1858: a double has steps of about a millionth of a second there


def questions(path, chance):
    yield {"title": "what is in it", "ask": "about", "rule": "values"}
    reader = Reader()
    found = [
        (i, one["rows"], len(one["frequencies"]), len(one["polarizations"]))
        for i, one in enumerate(reader.about(path)["parts"])
    ]
    for one in plans.of_each_kind(chance, found, lambda one: one[3], PARTS):
        yield from _about(reader, path, *one, chance)


def _about(reader, path, part, rows, channels, across, chance):
    named = {"part": part}
    size = rows * channels * across * 8
    if size < plans.WHOLE:
        for quantity in ALL:
            given = named | {"quantities": [quantity]}
            yield {"title": f"{quantity} of part {part}", "ask": "read", "given": given}
        yield {"title": f"all of part {part}", "ask": "read", "given": named | {"quantities": list(ALL)}}
    yield {"title": f"times and antennas of part {part}", "ask": "pairs", "given": named, "rule": TIMES}
    is_set = path.endswith((".ms", ".zarr"))  # other formats have one kind of data
    if is_set:
        yield {"title": f"directions of part {part}", "ask": "directions", "given": named}
        yield {"title": f"which data part {part} has", "ask": "kinds", "given": named}
    for name in reader.kinds(path, part) if is_set else ():
        if size < plans.WHOLE:
            given = named | {"name": name, "quantities": ["vis"]}
            yield {"title": f"{name} of part {part}", "ask": "kind", "given": given}
    start = chance.randrange(channels)
    given = named | {"start": start, "stop": chance.randint(start + 1, channels)}
    yield {"title": f"some channels of part {part}", "ask": "channels", "given": given}
    opened = {"opened": ["open", named]}
    most = max(1, min(rows, plans.SOME // math.ceil(size / rows)))
    start = chance.randrange(rows)
    given = {"start": start, "stop": min(rows, start + chance.randint(1, most))}
    yield {"title": f"a block of rows of part {part}", "ask": "block", "given": given} | opened
    given = {"rows": [chance.randrange(rows) for _ in range(min(most, 200))]}
    yield {"title": f"some rows of part {part}", "ask": "rows", "given": given} | opened
