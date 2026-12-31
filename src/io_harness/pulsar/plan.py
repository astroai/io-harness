"""What can be asked about any recording of a pulsar or of a radio burst, see io_harness/sweep.py."""

import math

from io_harness import plans
from io_harness.pulsar import sigproc
from io_harness.pulsar.readers.truth import Reader, Table

RAW, SCALED = "values", "near"


def questions(path, chance):
    yield {"title": "what it is", "ask": "about", "rule": "near"}
    about = Reader().about(path)
    shape = about["shape"]
    across = math.prod(shape[1:]) * max(1, about["bits"] // 8)
    if not sigproc.is_one(path):
        for name in Table(path).rows.dtype.names:
            if name != "DATA":
                yield {"title": f"the column {name}", "ask": "column", "given": {"name": name}, "rule": RAW}
    if shape[0] * across < plans.WHOLE:
        yield {"title": "all numbers", "ask": "samples", "rule": RAW}
    if about["step"] is None:
        yield {"title": "all pulses, scaled", "ask": "folded", "several": True, "rule": SCALED}
        return
    for i in range(3):
        n = chance.randint(1, max(1, min(shape[0], 4 * plans.SOME // across)))
        given = {"start": chance.randint(0, shape[0] - n), "n": n}
        yield {"title": f"{n} samples from {given['start']}", "ask": "window", "given": given, "rule": RAW}
        title = f"{n} samples from {given['start']}, scaled"
        given |= {"weighted": i % 2 == 0}
        yield {"title": title + ", weighted" * given["weighted"], "ask": "scaled", "given": given, "rule": SCALED}
    n = chance.randint(1, max(1, min(shape[0], plans.SOME // across // 8)))
    starts = [chance.randint(0, shape[0] - n) for _ in range(16)]
    for scaled in False, True:
        title = f"16 windows of {n} samples{', scaled' * scaled}"
        given, rule = {"starts": starts, "n": n, "scaled": scaled}, SCALED if scaled else RAW
        yield {"title": title, "ask": "windows", "given": given, "opened": ["open", {}], "rule": rule}
    if shape[0] * across < 4 * plans.WHOLE:
        first = chance.randrange(shape[2])
        given = {"first": first, "last": chance.randint(first + 1, shape[2])}
        title = f"channels {first} to {given['last']}"
        yield {"title": title, "ask": "band", "given": given, "opened": ["open", {}], "rule": RAW}
