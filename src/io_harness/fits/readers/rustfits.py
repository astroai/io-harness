"""rustfits, a FITS library in Rust. It decodes with one thread."""

import os

import numpy as np
import rustfits

from io_harness.arrays import native
from io_harness.fits import contract

NO_VALUE = ("COMMENT", "HISTORY", "CONTINUE", "")


class Reader(contract.Reader):
    libraries = ("rustfits", "numpy")

    def finish(self, ask, answer):
        if ask in ("headers", "all_headers"):
            return [self.finish("header", header) for header in answer]
        return [card for card in answer if card[0] not in NO_VALUE] if ask == "header" else answer

    def image(self, path, hdu):
        with rustfits.FITS(path) as file:
            pixels = file[hdu].read(mask_blank=file[hdu].bitpix > 0)
        return np.ma.filled(pixels, np.nan) if np.ma.is_masked(pixels) else np.ma.getdata(pixels)

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        return self.cutouts_of(self.open_image(path, hdu), corners, size)

    def open_image(self, path, hdu):
        self._open = rustfits.FITS(path)
        image = self._open[hdu]
        if isinstance(image, rustfits.CompressedImageHDU):
            # For scattered reads the documentation advises a cache as large as the compressed data.
            image.set_tile_cache_size(max(image.tile_cache_size, os.path.getsize(path)))
        return image

    def cutout_of(self, image, corners, size):
        return [image[y : y + size, x : x + size] for y, x in corners]

    def cutouts_of(self, image, corners, size):
        return np.stack(self.cutout_of(image, corners, size))

    def header(self, path, hdu):
        return [list(card) for card in rustfits.read_header(path, hdu).items()]

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def all_headers(self, path):
        with rustfits.FITS(path) as file:
            return [[list(card) for card in hdu.header.items()] for hdu in file]

    def values(self, paths, hdu, keywords):
        def some(path):
            header = rustfits.read_header(path, hdu)
            return [header[keyword] for keyword in keywords]

        return [some(path) for path in paths]

    def count(self, path):
        with rustfits.FITS(path) as file:
            return len(file)

    def _columns(self, path, hdu, **some):
        with rustfits.FITS(path) as file:
            rows = file[hdu].read(**some)
        return {name: native(rows[name]) for name in rows.dtype.names}

    def columns(self, path, hdu, names):
        return self._columns(path, hdu, columns=names)

    def table(self, path, hdu):
        return self._columns(path, hdu, mask_null=True)

    def rows(self, path, hdu, names, rows):
        return self._columns(path, hdu, columns=names, rows=rows)

    def slice(self, path, hdu, names, start, stop):
        return self._columns(path, hdu, columns=names, rows=slice(start, stop))

    packed_columns, packed_table, packed_slice, packed_rows = columns, table, slice, rows

    def ragged(self, path, hdu, name):
        with rustfits.FITS(path) as file:
            return list(file[hdu].read_column(name))

    ragged_arrays = ragged

    def write_table(self, path, columns):
        rows = np.rec.fromarrays(list(columns.values()), names=list(columns))
        with rustfits.FITS(path, "w+") as file:
            file.write_table(rows)
        return path
