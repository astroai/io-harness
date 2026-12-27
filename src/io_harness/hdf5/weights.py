"""The weights of a model from a file of safetensors: a header in JSON, and the numbers one after the other. They are
taken apart here and not by that library, because it is one of those that compete.
"""

import json

import numpy as np

KINDS = {"BOOL": "?", "U8": "u1", "I32": "<i4", "I64": "<i8", "F16": "<f2", "F32": "<f4", "F64": "<f8"}


def read(path):
    """{name: array}, each with memory of its own. NumPy has no BF16, so of those it is the bits, as ("BF16", array)."""
    with open(path, "rb") as file:
        about = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        content = np.fromfile(file, "u1")
    about.pop("__metadata__", None)
    found = {}
    for name, one in about.items():
        start, stop = one["data_offsets"]
        kind = one["dtype"]
        array = np.frombuffer(content[start:stop].tobytes(), KINDS.get(kind, "<i2")).reshape(one["shape"]).copy()
        found[name] = array if kind in KINDS else (kind, array)
    return found
