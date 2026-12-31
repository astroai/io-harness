"""Astropy with the words of AIPS Memo 117, for the random groups of UVFITS. It is the truth for them, because pyuvdata
cannot open those with several arrays, or without a table of antennas.
"""

import numpy as np
from astropy.io import fits

from io_harness.visibilities import contract
from io_harness.visibilities.readers.pyuvdata import NAMES

LIGHT = 299_792_458.0  # metres in a second
JULIAN = 2_400_000.5  # the Modified Julian Day 0


class Reader(contract.Reader):
    libraries = ("astropy", "numpy")

    def about(self, path):
        with fits.open(path) as hdus:
            names = [name for table in _antennas(hdus).values() for name in table.values()]
            if not names:  # then the numbers are all that there is
                names = map(str, sorted({int(one) for ones in _numbers(hdus[0].data)[1:] for one in ones}))
            stokes = _axis(hdus[0].header, "STOKES").astype(int).tolist()
            rows, crossed = len(hdus[0].data), [NAMES[number] for number in stokes]
            parts = [{"rows": rows, "frequencies": band, "polarizations": crossed} for band in _frequencies(hdus)]
            return {"antennas": list(dict.fromkeys(names)), "parts": parts}

    def read(self, path, part, quantities):
        with fits.open(path) as hdus:
            header, groups = hdus[0].header, hdus[0].data
            # Of FITS the last axis is the first: groups, places in the sky, bands, channels, polarizations, three
            shape = [_length(header, name) for name in ("IF", "FREQ", "STOKES", "COMPLEX")]
            numbers = groups.data.reshape(len(groups), *shape)[:, part]
            weights = numbers[..., 2] if numbers.shape[-1] > 2 else np.ones(numbers.shape[:-1], "f4")
            found = {
                "vis": lambda: np.ascontiguousarray(numbers[..., :2], "f4").view("c8")[..., 0],
                "flags": lambda: weights <= 0,
                "weights": lambda: np.abs(weights).astype("f4"),
                "uvw": lambda: LIGHT * np.stack([_parameter(groups, name) for name in ("UU", "VV", "WW")], axis=1),
            }
            return {quantity: found[quantity]() for quantity in quantities}

    def pairs(self, path, part):
        with fits.open(path) as hdus:
            groups, tables = hdus[0].data, _antennas(hdus)
            array, one, two = _numbers(groups)
            days = [groups.par(i) for i, name in enumerate(groups.parnames) if name.strip().startswith("DATE")]
            days = sum((day.astype("f8") for day in days[1:]), days[0].astype("f8") - JULIAN)

            def named(numbers):
                pairs = zip(array.tolist(), numbers.tolist(), strict=True)
                return [tables[a].get(number, str(number)) if a in tables else str(number) for a, number in pairs]

            return {"time": days * 86_400, "antenna1": named(one), "antenna2": named(two)}

    def channels(self, path, part, start, stop):
        return self.read(path, part, ["vis"])["vis"][:, start:stop]


def _place(header, name):
    for i in range(1, header["NAXIS"] + 1):
        if header.get(f"CTYPE{i}", "").strip() == name:
            return i
    return None


def _length(header, name):
    place = _place(header, name)
    return header[f"NAXIS{place}"] if place else 1


def _axis(header, name):
    i = _place(header, name)
    return header[f"CRVAL{i}"] + (np.arange(header[f"NAXIS{i}"]) + 1 - header[f"CRPIX{i}"]) * header[f"CDELT{i}"]


def _frequencies(hdus):
    """[those of a band, ...]"""
    found = _axis(hdus[0].header, "FREQ")
    if "AIPS FQ" not in hdus:
        return [found]
    return [found + band for band in np.atleast_1d(hdus["AIPS FQ"].data["IF FREQ"][0])]


def _parameter(groups, name):
    """A parameter of all groups. Those with the same name are added."""
    found = [i for i, one in enumerate(groups.parnames) if one.strip().split("-")[0] == name]
    return sum(groups.par(i).astype("f8") for i in found)


def _numbers(groups):
    """The number of the array, and those of the two antennas, for each group."""
    names = [name.strip() for name in groups.parnames]
    if "BASELINE" not in names:
        array = _parameter(groups, "SUBARRAY") if "SUBARRAY" in names else np.ones(len(groups))
        return [one.astype(int) for one in (array, _parameter(groups, "ANTENNA1"), _parameter(groups, "ANTENNA2"))]
    baseline = _parameter(groups, "BASELINE")
    whole = np.floor(baseline + 1e-4).astype(int)
    array = np.rint((baseline - whole) * 100).astype(int) + 1
    is_large = whole >= 65_536  # as MIRIAD counts, for more than 255 antennas
    one = np.where(is_large, (whole - 65_536) // 2048, whole // 256)
    two = np.where(is_large, (whole - 65_536) % 2048, whole % 256)
    return array, one, two


def _antennas(hdus):
    """{number of the array: {number of the antenna: name}}"""
    tables = [hdu for hdu in hdus if hdu.name == "AIPS AN"]
    return {
        table.ver: {
            number: name.split("\0")[0].strip()
            for number, name in zip(table.data["NOSTA"].tolist(), table.data["ANNAME"].tolist(), strict=True)
        }
        for table in tables
    }
