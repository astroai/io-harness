"""CFITSIO through fitsio, with two things added that fitsio leaves out: integers that BLANK (images) or TNULL (tables)
marks as missing. fitsio returns them as if they were numbers. Changes that fitsio does not offer come from Astropy.
"""

import filecmp

import fitsio
import numpy as np

from io_harness import data, server
from io_harness.fits.readers.astropy import Reader as Astropy
from io_harness.fits.readers.fitsio import Reader as Fitsio


class Image:
    """An image of fitsio in which missing pixels are NaN. They can be told apart only before they are scaled, so the
    file is open a second time for that.
    """

    def __init__(self, path, hdu):
        self._files = fitsio.FITS(path), fitsio.FITS(path)
        self._scaled, self._stored = (file[hdu] for file in self._files)
        header = self._scaled.read_header()
        integers = header.get("ZBITPIX", header["BITPIX"]) > 0
        self._blank = header.get("ZBLANK", header.get("BLANK")) if integers else None
        self._stored.ignore_scaling = True

    def __getitem__(self, box):
        pixels = self._scaled[box] if box else self._scaled.read()
        if self._blank is None:
            return pixels
        missing = (self._stored[box] if box else self._stored.read()) == self._blank
        if missing.any():
            pixels = pixels.astype(np.result_type(pixels.dtype, "f4"))
            pixels[missing] = np.nan
        return pixels


def _before(path):
    """The table that data.toml says was packed into this file or into the one that it is a copy of, as (path, HDU)."""
    if not filecmp.cmp(path, data.path("fits", "DESI-packed"), shallow=False):
        raise NotImplementedError("only for the packed file")
    return str(data.path("fits", "DESI")), 2


class Reader(Fitsio):
    libraries = ("fitsio", "numpy", "astropy")

    def distant(self, url, ask, given):
        return ask, getattr(self, ask)(server.local(url), **given)

    # CFITSIO cannot read tables with compressed columns, but it can read the same table from before.

    def packed_columns(self, path, hdu, names):
        return self.columns(*_before(path), names)

    def packed_table(self, path, hdu):
        return self.table(*_before(path))

    def packed_slice(self, path, hdu, names, start, stop):
        return self.slice(*_before(path), names, start, stop)

    def packed_rows(self, path, hdu, names, rows):
        return self.rows(*_before(path), names, rows)

    insert_image, replace_image, delete_hdu = Astropy.insert_image, Astropy.replace_image, Astropy.delete_hdu
    insert_rows, drop_column = Astropy.insert_rows, Astropy.drop_column
    write_arrow = Fitsio.write_ragged  # it gets the same as there

    def read(self, path, hdu):
        with fitsio.FITS(path) as file:
            is_image = file[hdu].get_exttype() == "IMAGE_HDU"
        return self.image(path, hdu) if is_image else self.table(path, hdu)

    def image(self, path, hdu):
        return Image(path, hdu)[()]

    def open_image(self, path, hdu):
        return Image(path, hdu)

    def cutouts(self, path, hdu, corners, size):
        return self.cutouts_of(Image(path, hdu), corners, size)

    def table(self, path, hdu):
        columns, header = super().table(path, hdu), fitsio.read_header(path, hdu)
        for i, (name, values) in enumerate(columns.items(), 1):
            if (null := header.get(f"TNULL{i}")) is not None and values.dtype.kind in "iu":
                stored = null * header.get(f"TSCAL{i}", 1) + header.get(f"TZERO{i}", 0)
                columns[name] = np.ma.masked_equal(values, stored)
        return columns
