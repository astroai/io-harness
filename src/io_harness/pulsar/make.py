"""Files from those of the archives, and small ones with what those do not have."""

import io
import tarfile
import zlib
from pathlib import Path

import numpy as np
from astropy.io import fits

from io_harness.pulsar import sigproc
from io_harness.pulsar.readers.truth import Table

SKY = {"fch1": 1500.0, "foff": -1.5, "tsamp": 0.000256, "tstart": 59000.25, "source_name": "J0000+0000"}


def green_bank(path, source):
    """All samples that the beginning of the archive's file has."""
    content = zlib.decompressobj(wbits=31).decompress(Path(source).read_bytes())
    with tarfile.open(fileobj=io.BytesIO(content)) as file:
        member = next(one for one in file if one.isfile())
    Path(path).write_bytes(content[member.offset_data :])
    header, start = sigproc.header(path)
    size = Path(path).stat().st_size
    with open(path, "r+b") as file:
        file.truncate(size - (size - start) % header["nchans"])


def _numbers(source):
    header, start = sigproc.header(source)
    return header, np.fromfile(source, "u1", offset=start).reshape(-1, header["nchans"])


def two_bits(path, source):
    header, numbers = _numbers(source)
    keep = {name: header[name] for name in ("fch1", "foff", "tsamp", "tstart")}
    sigproc.write(path, np.clip(numbers, 1, 4) - 1, 2, keep | {"source_name": "J0358"})


def one_bit(path, source):
    """A million samples in the other format, for programs that do not read a column of bits."""
    table = Table(source)
    keep = {"fch1": 1516.5, "foff": -3.0, "tsamp": 0.00025, "tstart": 51000.0, "source_name": "PM0063"}
    sigproc.write(path, table.window(1_000_000, 1 << 20, table.numbers)[:, 0], 1, keep)


def scaled(path, source):
    """Four polarizations of 512 channels, with scales, offsets and weights in each row."""
    _, numbers = _numbers(source)
    psrfits(path, numbers[: 4096 * 4, :2048].reshape(4096 * 4, 4, 512), 8, 1024, zero=3.5, names="AABBCRCI")


def numbers(path, source):
    with open(path, "wb") as file:
        np.save(file, _numbers(source)[1][:, :1024])


def psrfits(path, numbers, bits, size, zero=0.0, names="AA+BB", rising=False, plain=False, more_axes=False):
    """A recording [samples, polarizations, channels] in rows of `size` samples."""
    chance = np.random.default_rng(numbers.size + bits)
    n, pols, channels = numbers.shape
    rows = n // size
    data = numbers.reshape(rows, -1)
    signed = numbers.dtype.kind == "i" and bits <= 8
    if bits < 8:
        data = sigproc.packed(numbers, bits, "big").reshape(rows, -1)
    elif bits == 8:
        data = data.view("u1")
    kind = {16: "I", 32: "E"}.get(bits, "B")
    across = (channels, pols, size * min(bits, 8) // 8)  # most programs write it so, and the format has four axes
    across = (1, channels * bits // 8, pols, size) if more_axes else across
    frequencies = 1500 + (1.5 if rising else -1.5) * np.arange(channels)
    scales, offsets = np.ones((rows, pols * channels)), np.zeros((rows, pols * channels))
    weights = np.ones((rows, channels))
    if not plain:
        scales, offsets = chance.uniform(0.5, 2, scales.shape), chance.normal(size=scales.shape) * 10
        weights = chance.choice([0, 0.5, 1], weights.shape)
    table = _table(rows, SKY["tsamp"] * size, frequencies, scales, offsets, weights)
    table += [fits.Column("DATA", f"{data.shape[1]}{kind}", dim=str(across).replace(" ", ""), array=data)]
    about = {"NBITS": bits, "NSBLK": size, "TBIN": SKY["tsamp"], "NBIN": 1, "ZERO_OFF": zero, "SIGNINT": int(signed)}
    _save(path, table, about | {"NPOL": pols, "NCHAN": channels, "POL_TYPE": names}, "SEARCH")


def pulses(path, numbers, kind="I", last=",1"):
    """Folded pulses [rows, polarizations, channels, bins]."""
    rows, pols, channels, bins = numbers.shape
    chance = np.random.default_rng(numbers.size)
    scales, offsets = chance.uniform(0.001, 2, (rows, pols * channels)), chance.normal(size=(rows, pols * channels))
    frequencies = 1500 - 1.5 * np.arange(channels)
    table = _table(rows, 10.0, frequencies, scales, offsets, chance.uniform(0, 3, (rows, channels)))
    data = numbers.reshape(rows, -1)
    table += [fits.Column("DATA", f"{data.shape[1]}{kind}", dim=f"({bins},{channels},{pols}{last})", array=data)]
    about = {"NBITS": 1, "NSBLK": 1, "TBIN": 0.0, "NBIN": bins, "ZERO_OFF": 0.0, "SIGNINT": 0}
    _save(path, table, about | {"NPOL": pols, "NCHAN": channels, "POL_TYPE": "AABB"[: 2 * pols]}, "PSR")


def _table(rows, seconds, frequencies, scales, offsets, weights):
    """The columns before the numbers, in the order that some programs expect."""
    places = ("LST_SUB", "s"), ("RA_SUB", "deg"), ("DEC_SUB", "deg"), ("GLON_SUB", "deg"), ("GLAT_SUB", "deg")
    angles = "FD_ANG", "POS_ANG", "PAR_ANG", "TEL_AZ", "TEL_ZEN"
    return [
        fits.Column("TSUBINT", "1D", "s", array=np.full(rows, seconds)),
        fits.Column("OFFS_SUB", "1D", "s", array=seconds * (np.arange(rows) + 0.5)),
        *(fits.Column(name, "1D", unit, array=np.arange(rows) + 0.25) for name, unit in places),
        *(fits.Column(name, "1E", "deg", array=np.arange(rows) + 0.5) for name in angles),
        fits.Column("DAT_FREQ", f"{len(frequencies)}D", "MHz", array=np.tile(frequencies, (rows, 1))),
        fits.Column("DAT_WTS", f"{weights.shape[1]}E", array=weights),
        fits.Column("DAT_OFFS", f"{offsets.shape[1]}E", array=offsets),
        fits.Column("DAT_SCL", f"{scales.shape[1]}E", array=scales),
    ]


def _save(path, columns, about, mode):
    first = fits.PrimaryHDU()
    frequencies = next(one for one in columns if one.name == "DAT_FREQ").array[0]
    middle = float(np.mean(frequencies))
    first.header.update(
        {"FITSTYPE": "PSRFITS", "HDRVER": "6.1", "TELESCOP": "GBT", "FRONTEND": "none", "BACKEND": "none"}
        | {"FD_POLN": "LIN", "FD_HAND": 1, "FD_SANG": 0.0, "FD_XYPH": 0.0, "BE_PHASE": 1, "BE_DCC": 0, "BE_DELAY": 0.0}
        | {"OBS_MODE": mode, "SRC_NAME": SKY["source_name"], "RA": "03:58:00.0", "DEC": "+54:00:00.0", "NRCVR": 2}
        | {"OBSFREQ": middle, "OBSBW": 1.5 * about["NCHAN"], "OBSNCHAN": about["NCHAN"], "TRK_MODE": "TRACK"}
        | {
            "STT_IMJD": 59000,
            "STT_SMJD": 21600,
            "STT_OFFS": 0.0,
            "BMIN": 0.1,
            "BMAJ": 0.1,
            "FD_MODE": "FA",
            "FA_REQ": 0.0,
        }
        | {"COORD_MD": "J2000", "EQUINOX": 2000.0, "STT_CRD1": "03:58:00.0", "STT_CRD2": "+54:00:00.0"}
        | {"ANT_X": 882589.65, "ANT_Y": -4924872.32, "ANT_Z": 3943729.348, "TCYCLE": 0.0, "BECONFIG": "none"}
        | {"DATE-OBS": "2020-05-31T06:00:00", "IBEAM": "1", "OBSERVER": "none", "PROJID": "none", "CHAN_DM": 0.0}
    )
    table = fits.BinTableHDU.from_columns(columns, name="SUBINT")
    table.header.update(about | {"CHAN_BW": frequencies[1] - frequencies[0], "NCHNOFFS": 0, "NSUBOFFS": 0})
    table.header.update({"POL_TYPE": about["POL_TYPE"], "INT_TYPE": "TIME", "INT_UNIT": "SEC", "SCALE": "FluxDen"})
    fits.HDUList([first, table]).writeto(path)


def _some(bits, shape, signed=False):
    chance = np.random.default_rng(bits)
    if bits == 32:
        found = chance.normal(size=shape).astype("f4") * 1000
        found.flat[5] = np.nan
        return found
    least, end = (-(1 << bits - 1), 1 << bits - 1) if signed else (0, 1 << bits)
    kind = "i2" if signed and bits == 16 else "i1" if signed else "u2" if bits == 16 else "u1"
    return chance.integers(least, end, shape).astype(kind)


def one(path):
    sigproc.write(path, _some(8, (300, 40)), 8, SKY)


def other(path):
    """As many samples and channels, so that the files have the same length, but other numbers and another step."""
    sigproc.write(path, 255 - _some(8, (300, 40)), 8, SKY | {"tsamp": 0.000512})


def corners(path):
    path = Path(path)
    path.mkdir()
    for bits in (1, 2, 4, 8, 16, 32):
        sigproc.write(path / f"{bits}-bits.fil", _some(bits, (333, 24)), bits, SKY)
        numbers = _some(bits, (512, 1, 24), signed=bits == 16)
        psrfits(path / f"{bits}-bits.sf", numbers, bits, 64)
        psrfits(path / f"{bits}-bits-2-polarizations.sf", _some(bits, (256, 2, 16), bits == 16), bits, 64, names="AABB")
    for pols in (2, 4):
        sigproc.write(path / f"{pols}-polarizations.fil", _some(8, (100, pols, 24)), 8, SKY)
    sigproc.write(path / "4-polarizations-2-bits.fil", _some(2, (100, 4, 24)), 2, SKY)
    sigproc.write(path / "signed.fil", _some(8, (100, 24), signed=True), 8, SKY | {"signed": 1})
    sigproc.write(path / "rising.fil", _some(8, (100, 24)), 8, SKY | {"foff": 1.5, "fch1": 400.0})
    sigproc.write(path / "one-channel.fil", _some(8, (1000, 1)), 8, SKY)
    sigproc.write(path / "no-samples.fil", _some(8, (0, 24)), 8, SKY)
    whole = {"telescope_id": 6, "machine_id": 0, "data_type": 1, "barycentric": 0, "pulsarcentric": 0, "ibeam": 3}
    more = whole | {"rawdatafile": "a file.fits", "src_raj": 35800.0, "src_dej": 540000.0, "refdm": 57.1, "nbeams": 7}
    sigproc.write(path / "long-header.fil", _some(8, (100, 24)), 8, SKY | more)
    sigproc.write(path / "cut-off.fil", _some(8, (100, 24)), 8, SKY)
    with open(path / "cut-off.fil", "r+b") as file:
        file.truncate(file.seek(0, 2) - 30)
    for name, bits, size, more in (
        ("zero-offset.sf", 8, 64, {"zero": 127.5}),
        ("zero-offset-4-bits.sf", 4, 64, {"zero": 7.5}),
        ("rising.sf", 8, 64, {"rising": True}),
        ("without-scales.sf", 8, 64, {"plain": True}),
        ("one-row.sf", 8, 256, {}),
        ("4-bits-4-axes.sf", 4, 64, {"more_axes": True}),
    ):
        psrfits(path / name, _some(bits, (256, 1, 24)), bits, size, **more)
    psrfits(path / "4-polarizations.sf", _some(8, (256, 4, 24)), 8, 64, names="IQUV")
    psrfits(path / "signed.sf", _some(8, (256, 1, 24), signed=True), 8, 64)
    pulses(path / "folded.fits", _some(16, (5, 2, 24, 64), signed=True))
    pulses(path / "folded-1-polarization.fits", _some(16, (5, 1, 24, 64), signed=True))
    pulses(path / "folded-8-bits.fits", _some(8, (5, 2, 24, 64)), "B")
    pulses(path / "folded-floats.fits", _some(32, (5, 2, 24, 64)), "E", last="")  # an axis of 1 left out


if __name__ == "__main__":
    import sys

    globals()[sys.argv[1]](*sys.argv[2:])
