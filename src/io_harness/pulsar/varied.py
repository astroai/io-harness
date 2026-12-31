"""Recordings that are right but unlike the real ones: any size, any number of bits, any scale."""

import math

from io_harness.noise import varied
from io_harness.pulsar import sigproc

SAMPLES, SCALED, WEIGHTED = "One-bit: all samples", "Scaled: all samples, scaled", "Scaled: all samples, weighted"
LONG = 1 << 14  # samples, for which two of the questions ask
LARGEST = 1 << 21  # numbers
KINDS = {1: "u1", 2: "u1", 4: "u1", 8: "u1", 16: "u2", 32: "f4"}
NAMES = {1: "AA+BB", 2: "AABB", 4: "IQUV"}


def write(folder, chance):
    bits = chance.choice((1, 1, 2, 2, 4, 4, 8, 8, 16, 32))
    pols = chance.choice((1, 1, 1, 2, 4))
    return (_sigproc if chance.random() < 0.4 else _psrfits)(folder, chance, bits, pols)


def _numbers(chance, bits, shape):
    numbers, about = varied(chance, shape, KINDS[bits])
    return numbers & (1 << bits) - 1 if bits < 8 else numbers, about


def _sigproc(folder, chance, bits, pols):
    size = 2 ** chance.uniform(0, math.log2(LARGEST))
    channels = max(1, int(size ** chance.uniform(0, 0.8)))
    channels = max(1, channels * bits // 8) * 8 // bits if bits < 8 else channels  # whole bytes
    shape = max(1, int(size / channels / pols)), pols, channels
    numbers, about = _numbers(chance, bits, shape)
    step = chance.choice((-1, 1)) * 2 ** chance.uniform(-8, 2)
    header = {"fch1": chance.uniform(300, 2000), "foff": step, "tsamp": 2 ** chance.uniform(-16, -8), "tstart": 59000.5}
    header |= {"source_name": "J" * chance.randint(1, 60)}  # so that the numbers begin anywhere
    path = folder / "varied.fil"
    sigproc.write(path, numbers, bits, header)
    return path, f"SIGPROC, {'x'.join(map(str, shape))} with {bits} bits, {about}", [SAMPLES]


def _psrfits(folder, chance, bits, pols):
    from io_harness.pulsar import make

    is_long = chance.random() < 0.5
    size = 8 * chance.randint(1, 300)  # of a row
    rows = -(-LONG // size) + chance.randint(0, 3) if is_long else chance.randint(1, 40)
    channels = 8 * max(1, int(LARGEST / (rows * size * pols * 8) * chance.random() ** 3))
    numbers, about = _numbers(chance, bits, (rows * size, pols, channels))
    how = {
        "zero": chance.choice((0.0, 0.0, 0.5, 127.5)),
        "rising": chance.random() < 0.3,
        "plain": chance.random() < 0.2,
        "more_axes": bits <= 8 and chance.random() < 0.3,
    }
    path = folder / "varied.sf"
    make.psrfits(path, numbers, bits, size, names=NAMES[pols], **how)
    said = f"PSRFITS, {rows} rows of {size}x{pols}x{channels} with {bits} bits, {about}, {how}"
    return path, said, [SAMPLES, SCALED, WEIGHTED] if is_long else [SAMPLES]
