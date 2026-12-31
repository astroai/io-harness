"""What can be asked about any recording of a pulsar or of a radio burst, see io_harness/sweep.py."""

import math

from io_harness import plans
from io_harness.pulsar.readers.truth import Reader, Table, plain
from io_harness.pulsar.sigproc import is_one

RAW, SCALED = "values", "near"
TIMES = 1e-7  # seconds, and MHz
ABOUT = 2e-6  # the same for a new file: a day with all its digits in 64 bits, as SIGPROC has it, is not better


def questions(path, chance):
    yield {"title": "what it is", "ask": "about", "rule": TIMES}
    if Reader().begin(path) is not None:
        yield {"title": "when it begins", "ask": "begin", "rule": TIMES}
    about, other = Reader().about(path), plain(path)
    shape, bits = about["shape"], about["bits"]
    across = math.prod(shape[1:]) * max(1, bits // 8)
    if not other and not is_one(path):
        for name in Table(path).rows.dtype.names:
            if name != "DATA":
                yield {"title": f"the column {name}", "ask": "column", "given": {"name": name}, "rule": RAW}
    has_numbers = not other or other.has_numbers
    if has_numbers and shape[0] * across < plans.WHOLE:
        yield {"title": "all numbers", "ask": "samples", "rule": RAW}
    if about["step"] is None and not other:
        yield {"title": "all pulses, scaled", "ask": "folded", "several": True, "rule": SCALED}
        return
    if not shape[0]:
        return
    for i in range(3):
        n = chance.randint(1, max(1, min(shape[0], 4 * plans.SOME // across)))
        given = {"start": chance.randint(0, shape[0] - n), "n": n}
        title = f"{n} samples from {given['start']}"
        if has_numbers:
            yield {"title": title, "ask": "window", "given": given, "rule": RAW}
        is_weighted = i % 2 == 0 and not other
        given = given | {"weighted": is_weighted}
        yield {"title": f"{title}, scaled{', weighted' * is_weighted}", "ask": "scaled", "given": given, "rule": SCALED}
    n = chance.randint(1, max(1, min(shape[0], plans.SOME // across // 8)))
    starts = [chance.randint(0, shape[0] - n) for _ in range(min(16, max(1, plans.WHOLE // across)))]
    for scaled in (False, True) if has_numbers else (True,):
        title = f"{len(starts)} windows of {n} samples{', scaled' * scaled}"
        given, rule = {"starts": starts, "n": n, "scaled": scaled}, SCALED if scaled else RAW
        yield {"title": title, "ask": "windows", "given": given, "opened": ["open", {}], "rule": rule}
    if has_numbers:
        endings = (
            (".raw", ".dada") if len(shape) == 4 else (".fil", ".sf", ".h5", ".dat")[: 4 if shape[1:] == [1, 1] else 3]
        )
        for ending in endings:
            n = chance.randint(1, max(1, min(shape[0], plans.SOME // across)))
            given = {"start": chance.randint(0, shape[0] - n), "n": n}
            more = {"given": {"ending": ending} | given, "look": ["look", given], "rule": ABOUT}
            yield {"title": f"{n} samples from {given['start']} as {ending}", "ask": "rewrite"} | more
    if has_numbers and shape[0] * across < 4 * plans.WHOLE:
        first = chance.randrange(shape[2])
        given = {"first": first, "last": chance.randint(first + 1, shape[2])}
        title = f"channels {first} to {given['last']}"
        yield {"title": title, "ask": "band", "given": given, "opened": ["open", {}], "rule": RAW}
