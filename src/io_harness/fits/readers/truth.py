"""CFITSIO through fitsio, with two things added that fitsio leaves out: integers that BLANK (images) or TNULL (tables)
marks as missing. fitsio returns them as if they were numbers. Changes that fitsio does not offer come from Astropy.
"""

import filecmp

import fitsio
import numpy as np
from astropy.io import fits

from io_harness import data, server
from io_harness.fits import reference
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

    # Tables for other libraries, and work in memory

    def frame(self, path, hdu, names, kind):
        columns = self.table(path, hdu)
        return {"kind": kind, "columns": {name: columns[name] for name in names or columns}}

    def open_table(self, path, hdu):
        return self.table(path, hdu)

    def frame_of(self, table, kind):
        return {"kind": kind, "columns": table}

    def where_of(self, table, column, least):
        rows = table[column] > least
        return {name: values[rows] for name, values in table.items()}

    def batches_of(self, table, size):
        starts = range(0, len(next(iter(table.values()))), size)
        return [{name: values[at : at + size] for name, values in table.items()} for at in starts]

    def texts_of(self, table, name):
        return [text.decode() if isinstance(text, bytes) else text for text in table[name].tolist()]

    def write_opened(self, table, path):
        return self.write_table(path, table)

    def export(self, path, hdu, names, to, out):
        import pyarrow as pa
        from pyarrow import csv, feather, parquet

        columns = {name: _arrow(values) for name, values in self.frame(path, hdu, names, to)["columns"].items()}
        {"csv": csv.write_csv, "parquet": parquet.write_table, "arrow": feather.write_feather}[to](
            pa.table(columns), out
        )
        return out

    def transform(self, pixels, kind, options):
        return reference.transform(pixels, kind, options)

    def augment(self, pixels, kind):
        return pixels

    # From files to files

    def stats(self, path, hdu):
        pixels = self.image(path, hdu).astype("f8")
        found = pixels[np.isfinite(pixels)]
        numbers = {name: float(getattr(np, name)(found)) for name in ("min", "max", "mean", "median", "std")}
        return numbers | {"missing": pixels.size - found.size}

    def same(self, path, other):
        return filecmp.cmp(path, other, shallow=False)

    def copy_hdu(self, path, hdu, out):
        with fits.open(path, disable_image_compression=True) as file:
            fits.HDUList([fits.PrimaryHDU(), file[hdu]]).writeto(out)
        return out

    def multiply(self, path, hdu, by, out):
        pixels = (self.image(path, hdu).astype("f8") * by).astype("f4")
        fits.PrimaryHDU(pixels, fits.getheader(path, hdu)).writeto(out)
        return out

    def subtract(self, path, other, hdu, out):
        return self.write_image(out, self.image(path, hdu) - self.image(other, hdu), None)

    def cut(self, path, hdu, corner, size, out):
        header = fits.getheader(path, hdu)
        for axis, start in zip((2, 1), corner, strict=True):
            header[f"CRPIX{axis}"] -= start
        (y, x), (height, width) = corner, size
        pixels = self.image(path, hdu)[y : y + height, x : x + width]
        fits.PrimaryHDU(pixels, header).writeto(out)
        return out

    def compress(self, path, codec, out):
        """The integers as they are in the file, because codecs would lose digits of the scaled ones."""
        with fitsio.FITS(path) as file, fitsio.FITS(out, "rw") as packed:
            image, header = file[0], file[0].read_header()
            image.ignore_scaling = True
            scale = {name: header[name] for name in ("BSCALE", "BZERO") if name in header}
            packed.write(image.read(), header=scale, compress=codec)
        return out

    def decompress(self, path, out):
        if not filecmp.cmp(path, data.path("fits", "DESI-packed"), shallow=False):
            return self.write_image(out, self.image(path, 1), None)
        return self.write_table(out, self.packed_table(path, 1))


def _arrow(values):
    import pyarrow as pa

    if values.ndim > 1:
        return pa.FixedSizeListArray.from_arrays(values.reshape(-1), values.shape[1])
    return pa.array(np.char.decode(values) if values.dtype.kind == "S" else values)
