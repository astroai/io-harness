"""Files that are made from those of the archives."""

import gzip
import shutil

import numpy as np

CFHT_HDU, SIDE = 3, 2048
TILE = 10_000_000  # bytes of a table that "fpack" packs together


def gunzip(path, source):
    with gzip.open(source) as packed, open(path, "wb") as file:
        shutil.copyfileobj(packed, file, 1 << 20)


def _integers(source):
    import fitsio

    with fitsio.FITS(source) as file:
        image = file[CFHT_HDU]
        image.ignore_scaling = True
        return image.read(), image.read_header()


def without_compression(path, source):
    import fitsio

    pixels, header = _integers(source)
    with fitsio.FITS(path, "rw", clobber=True) as file:
        file.write(pixels, header={key: header[key] for key in ("BSCALE", "BZERO") if key in header})


def integers(path, source):
    with open(path, "wb") as file:
        np.save(file, _integers(source)[0])


def floats(path, source):
    import fitsio

    with fitsio.FITS(source) as image, open(path, "wb") as file:
        low = [(length - SIDE) // 2 for length in image[0].get_dims()]
        np.save(file, image[0][low[0] : low[0] + SIDE, low[1] : low[1] + SIDE])


def columns(path, source):
    import fitsio

    with fitsio.FITS(source) as file:
        rows = file[2].read()
    names = [name for name in rows.dtype.names if rows.dtype[name].kind in "iuf"][:20]
    with open(path, "wb") as file:
        np.savez(file, **{name: rows[name].astype(rows.dtype[name].newbyteorder("=")) for name in names})


def packed(path, source):
    """A table with compressed columns, as "fpack -table" makes them."""
    import fitsio
    import rustfits

    rows = fitsio.read(source, ext=2)
    rows = rows.astype(rows.dtype.newbyteorder("="))  # rustfits takes others as if they were in this order
    with rustfits.FITS(path, "w+") as file:
        file.write_table(rows, compress=True, ztilelen=max(1, TILE // rows.itemsize))


def table(path, source):
    import fitsio

    with np.load(source) as columns, fitsio.FITS(path, "rw", clobber=True) as file:
        file.write(dict(columns))


def gzip_2(path, source):
    import fitsio

    with fitsio.FITS(path, "rw", clobber=True) as file:
        file.write(np.load(source), compress="GZIP_2", qlevel=0)


def sources(path, source):
    import fitsio

    names = ["objid", "brickname", "brick_primary", "maskbits", "type", "ra", "dec", "flux_r", "apflux_r", "nobs_r"]
    rows = fitsio.read(source, columns=names, trim_strings=True)
    found = {name: rows[name].astype(rows[name].dtype.newbyteorder("=")) for name in names}
    with open(path, "wb") as file:
        np.savez(file, **{name: one.astype("U") if one.dtype.kind == "S" else one for name, one in found.items()})


def visits(path, source):
    """The rows of the DESI table that belong to the same target, as one row."""
    with np.load(source) as columns:
        targets, places = columns["TARGETID"], columns["FIBERASSIGN_X"]
    ids, lengths = np.unique(targets, return_counts=True)
    with open(path, "wb") as file:
        np.savez(file, TARGETID=ids, lengths=lengths, values=places[np.argsort(targets, kind="stable")])


def visits_table(path, source):
    import fitsio

    with np.load(source) as found, fitsio.FITS(path, "rw", clobber=True) as file:
        rows = np.empty(len(found["lengths"]), object)
        rows[:] = np.split(found["values"], np.cumsum(found["lengths"])[:-1])
        file.write({"TARGETID": found["TARGETID"], "FIBERASSIGN_X": rows})


def boxes(path, source):
    """32 boxes of 224 x 224 from an image, as a batch for a model has them."""
    import fitsio

    side, chance = 224, np.random.default_rng(1)
    with fitsio.FITS(source) as file, open(path, "wb") as out:
        image = file[1].read()
        corners = [chance.integers(0, length - side, 32) for length in image.shape]
        np.save(out, np.stack([image[None, y : y + side, x : x + side] for y, x in zip(*corners, strict=True)]))
