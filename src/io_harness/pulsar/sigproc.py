"""Files of SIGPROC: names and values one after the other, and then the numbers. Of several numbers in a byte, the first
is in the lowest bits.
"""

import struct

import numpy as np

WHOLE = ("telescope_id", "machine_id", "data_type", "barycentric", "pulsarcentric", "nbits", "nsamples", "nchans")
WHOLE += ("nifs", "nbeams", "ibeam", "nbins")
TEXTS = ("rawdatafile", "source_name")


def is_one(path):
    with open(path, "rb") as file:
        return file.read(16)[4:] == b"HEADER_START"


def header(path):
    """(the header, where the numbers begin)"""
    if not is_one(path):
        raise ValueError(f"{path} is no file of SIGPROC")
    with open(path, "rb") as file:

        def take(kind):
            return struct.unpack(kind, file.read(struct.calcsize(kind)))[0]

        def text():
            return file.read(take("<i")).decode()

        found, _ = {}, text()
        while (name := text()) != "HEADER_END":
            found[name] = text() if name in TEXTS else take(_kind(name))
        return found, file.tell()


def _kind(name):
    return "b" if name == "signed" else "<i" if name in WHOLE else "<d"


def _text(value):
    return struct.pack("<i", len(value.encode())) + value.encode()


def write(path, numbers, bits, header):
    """The numbers are [samples, channels] or [samples, polarizations, channels]. The header says what is not there."""
    pols = numbers.shape[1] if numbers.ndim == 3 else 1
    content = _text("HEADER_START")
    for name, value in ({"nchans": numbers.shape[-1], "nbits": bits, "nifs": pols} | header).items():
        content += _text(name) + (_text(value) if name in TEXTS else struct.pack(_kind(name), value))
    if bits < 8:
        numbers = packed(numbers, bits, "little")
    with open(path, "wb") as file:
        file.write(content + _text("HEADER_END"))
        numbers.astype(numbers.dtype.newbyteorder("<"), copy=False).tofile(file)


def packed(numbers, bits, order):
    """Small numbers as bytes. In the order "little", which is that of SIGPROC, the first is in the lowest bits."""
    places = np.arange(bits, dtype="u1")
    found = (numbers.astype("u1").reshape(-1, 1) >> (places if order == "little" else places[::-1])) & 1
    return np.packbits(found.reshape(-1), bitorder=order)
