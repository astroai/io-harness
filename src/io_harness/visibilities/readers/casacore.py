"""python-casacore, the library that CASA itself is built on. It works on one thread."""

import casacore.tables
import numpy as np

from io_harness.visibilities import contract

CODES = {1: "I", 2: "Q", 3: "U", 4: "V", 5: "RR", 6: "RL", 7: "LR", 8: "LL", 9: "XX", 10: "XY", 11: "YX", 12: "YY"}
ALL = ("vis", "flags", "weights", "uvw")
KINDS = ("DATA", "CORRECTED_DATA", "MODEL_DATA", "FLOAT_DATA")


def table(path):
    if ".ms" not in str(path):
        raise NotImplementedError("only Measurement Sets of version 2")
    return casacore.tables.table(str(path), ack=False)


class Reader(contract.Reader):
    libraries = ("python-casacore", "numpy")

    def about(self, path):
        main = table(path)
        described, windows, setups = (
            table(f"{path}/{name}") for name in ("DATA_DESCRIPTION", "SPECTRAL_WINDOW", "POLARIZATION")
        )
        kinds, counts = np.unique(main.getcol("DATA_DESC_ID"), return_counts=True)
        parts = []
        for kind, count in zip(kinds.tolist(), counts.tolist(), strict=True):
            window, setup = (described.getcell(name, kind) for name in ("SPECTRAL_WINDOW_ID", "POLARIZATION_ID"))
            names = [CODES[code] for code in setups.getcell("CORR_TYPE", setup).tolist()]
            parts.append({"rows": count, "frequencies": windows.getcell("CHAN_FREQ", window), "polarizations": names})
        return {"antennas": table(f"{path}/ANTENNA").getcol("NAME"), "parts": parts}

    def open(self, path, part):
        main = table(path)
        kinds = np.unique(main.getcol("DATA_DESC_ID"))
        return main if len(kinds) == 1 else main.query(f"DATA_DESC_ID == {kinds[part]}")

    def read(self, path, part, quantities):
        return _read(self.open(path, part), quantities)

    def pairs(self, path, part):
        rows, names = self.open(path, part), np.array(table(f"{path}/ANTENNA").getcol("NAME"))
        found = {name.lower(): names[rows.getcol(name.upper())].tolist() for name in ("antenna1", "antenna2")}
        return {"time": rows.getcol("TIME"), **found}

    def kinds(self, path, part):
        return sorted(set(KINDS) & set(self.open(path, part).colnames()))

    def kind(self, path, part, name, quantities):
        return _read(self.open(path, part), quantities, kind=name)

    def directions(self, path, part):
        """For fields that do not move."""
        fields = table(f"{path}/FIELD")
        if fields.getcol("NUM_POLY").any() or "EPHEMERIS_ID" in fields.colnames():
            raise NotImplementedError("fields that move")
        return fields.getcol("PHASE_DIR")[self.open(path, part).getcol("FIELD_ID"), 0]

    def channels(self, path, part, start, stop):
        rows = self.open(path, part)
        kind = _first(rows)
        across = rows.getcell(kind, 0).shape[1]
        return rows.getcolslice(kind, [start, 0], [stop - 1, across - 1])

    def block(self, part, start, stop):
        return _read(part, ALL, start, stop - start)

    def rows(self, part, rows):
        # A selection of rows is a table too. It keeps the order of the numbers, and repeats of them.
        return _read(part.selectrows(rows), ALL)


def _first(rows):
    """The name of the first kind of data."""
    return next(name for name in KINDS if name in rows.colnames())


def _read(rows, quantities, start=0, count=-1, kind=None):
    found = {}
    kind = kind or _first(rows)
    for quantity in quantities:
        if quantity == "vis":
            found[quantity] = rows.getcol(kind, start, count)
        elif quantity == "flags":
            whole = rows.getcol("FLAG_ROW", start, count)
            found[quantity] = rows.getcol("FLAG", start, count) | whole[:, None, None]
        elif quantity == "weights":
            if "WEIGHT_SPECTRUM" in rows.colnames() and rows.iscelldefined("WEIGHT_SPECTRUM", 0):
                found[quantity] = rows.getcol("WEIGHT_SPECTRUM", start, count)
            else:
                channels = rows.getcell(kind, 0).shape[0]
                found[quantity] = np.repeat(rows.getcol("WEIGHT", start, count)[:, None], channels, axis=1)
        else:
            found[quantity] = rows.getcol(quantity.upper(), start, count)
    return found
