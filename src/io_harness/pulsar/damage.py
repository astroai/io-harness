"""Where damage hurts a recording: in its headers."""

from io_harness.fits import damage as fits

SIGPROC = b"HEADER_START"


def places(content):
    if content[4:16] == SIGPROC:
        return [(0, content.find(b"HEADER_END", 0, 1 << 16) + 10)]
    return fits.places(content)


def edit(path, chance):
    """Write some of the samples anew, where they lie. Tells what is new."""
    import numpy as np

    from io_harness.pulsar import sigproc
    from io_harness.pulsar.readers.truth import Table

    some = np.random.default_rng(chance.getrandbits(64))
    if sigproc.is_one(path):
        header, start = sigproc.header(path)
        rows = np.memmap(path, "u1", "r+", offset=start)
        across = header["nchans"] * header["nbits"] // 8
        rows = rows[: len(rows) // across * across].reshape(-1, across)
    else:
        rows = Table(path, "r+").rows["DATA"]
    first = chance.randrange(len(rows))
    many = min(len(rows) - first, chance.choice((1, 10, len(rows))))
    rows[first : first + many] = some.permutation(np.array(rows[first : first + many]), axis=-1)
    rows.flush()
    return f"{many} rows from {first} on written anew"
