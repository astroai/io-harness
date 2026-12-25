"""Files that are made from those of the archives. This runs in an environment that has fitsio, the truth reader."""

import gzip
import shutil

import numpy as np

CFHT_HDU, SIDE = 3, 2048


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


def table(path, source):
    import fitsio

    with np.load(source) as columns, fitsio.FITS(path, "rw", clobber=True) as file:
        file.write(dict(columns))
