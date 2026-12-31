"""What the plan.py of several families need: random parts of arrays, and one of each kind out of many."""

import math

WHOLE = 1 << 28  # bytes of an array that is asked for as a whole
SOME = 1 << 24  # bytes of a part of it


def box(chance, shape, size, near=None, steps=False):
    """A random part with at most SOME bytes, as {"start", "stop"} and sometimes {"step"}. If it is `near` a place, that
    is in it.
    """
    left, lengths = max(1, SOME // max(1, size)), []
    for length in reversed(shape):  # the last axes are those that lie together
        lengths.append(chance.randint(1, max(1, min(length, left))))
        left = max(1, left // lengths[-1])
    start = []
    for axis, (length, whole) in enumerate(zip(reversed(lengths), shape, strict=True)):
        first, last = 0, whole - length
        if near:
            first, last = max(first, near[axis] - length + 1), min(last, near[axis])
        start.append(chance.randint(first, last))
    given = {"start": start, "stop": [a + b for a, b in zip(start, reversed(lengths), strict=True)]}
    if steps:
        given["step"] = [chance.choice((1, 1, 2, 3, 7)) for _ in shape]
    return given


def boxes(chance, shape, size, n=8, near=None):
    """Some boxes of the same size, as {"starts", "size"}, of which `n` have at most SOME bytes."""
    first = box(chance, shape, size * n, near)
    lengths = [b - a for a, b in zip(first["start"], first["stop"], strict=True)]

    def place(axis, length):
        low, high = 0, shape[axis] - length
        if near:
            low, high = max(low, near[axis] - length + 1), min(high, near[axis])
        return chance.randint(low, high)

    return {"starts": [[place(*one) for one in enumerate(lengths)] for _ in range(n)], "size": lengths}


def rows(chance, shape, size, n=16):
    """Random items of the first axis, some of them twice, or None if they have too many bytes."""
    if not shape or shape[0] < 2 or math.prod(shape[1:]) * size * n > 4 * SOME:
        return None
    return [chance.randrange(shape[0]) for _ in range(n)]


def of_each_kind(chance, things, kind, more=2, most=60):
    """One of the things for each different `kind(thing)`, and `more` of any. At most `most` of them, in their order."""
    order, kinds = list(range(len(things))), {}
    chance.shuffle(order)
    for number in order:
        kinds.setdefault(kind(things[number]), number)
    chosen = set(list(kinds.values())[:most])
    chosen |= set([number for number in order if number not in chosen][:more])
    return [things[number] for number in sorted(chosen)]
