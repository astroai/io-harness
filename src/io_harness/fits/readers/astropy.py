"""astropy.io.fits, with memory maps where it offers them."""

import numpy as np
from astropy.io import fits

from io_harness.arrays import native, without_blanks
from io_harness.fits import contract


class Reader(contract.Reader):
    libraries = ("astropy", "numpy")

    def finish(self, ask, answer):
        return without_blanks(answer) if ask == "table" else answer

    def image(self, path, hdu):
        with fits.open(path) as file:
            return native(file[hdu].data)

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        with fits.open(path) as file:
            return self.cutouts_of(file[hdu], corners, size)

    def open_image(self, path, hdu):
        return fits.open(path)[hdu]

    def cutout_of(self, image, corners, size):
        return [native(image.section[y : y + size, x : x + size]) for y, x in corners]

    def cutouts_of(self, image, corners, size):
        return np.stack(self.cutout_of(image, corners, size))

    def header(self, path, hdu):
        return self._cards(fits.getheader(path, hdu))

    def _cards(self, header):
        absent = (fits.card.Undefined, type(None))
        skip = ("COMMENT", "HISTORY", "")
        return [
            [card.keyword, None if isinstance(card.value, absent) else card.value]
            for card in header.cards
            if card.keyword not in skip
        ]

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def all_headers(self, path):
        with fits.open(path) as file:
            return [self._cards(hdu.header) for hdu in file]

    def values(self, paths, hdu, keywords):
        def some(path):
            header = fits.getheader(path, hdu)
            return [header[keyword] for keyword in keywords]

        return [some(path) for path in paths]

    def count(self, path):
        with fits.open(path) as file:
            return len(file)

    def columns(self, path, hdu, names):
        with fits.open(path) as file:
            return {name: native(file[hdu].data[name]) for name in names}

    def table(self, path, hdu):
        with fits.open(path) as file:
            data = file[hdu].data
            return {name: native(np.asarray(data[name])) for name in data.names}

    def rows(self, path, hdu, names, rows):
        with fits.open(path) as file:
            found = file[hdu].data[np.asarray(rows)]
            return {name: native(found[name]) for name in names}

    def slice(self, path, hdu, names, start, stop):
        with fits.open(path) as file:
            found = file[hdu].data[start:stop]
            return {name: native(found[name]) for name in names}

    def where(self, path, hdu, names, column, least):
        with fits.open(path) as file:
            data = file[hdu].data
            found = data[data[column] > least]
            return {name: native(found[name]) for name in names}

    def ragged(self, path, hdu, name):
        with fits.open(path) as file:
            return [native(row) for row in file[hdu].data[name]]

    ragged_arrays = ragged

    def write_image(self, path, pixels, codec):
        if codec:
            exact = {"quantize_level": 0} if codec.startswith("GZIP") else {}
            image = fits.CompImageHDU(pixels, compression_type=codec, dither_seed=1, **exact)
            image.writeto(path, overwrite=True)
        else:
            fits.PrimaryHDU(pixels).writeto(path, overwrite=True)
        return path

    def write_table(self, path, columns):
        rows = np.rec.fromarrays(list(columns.values()), names=list(columns))
        fits.BinTableHDU(rows).writeto(path, overwrite=True)
        return path

    def set_values(self, path, hdu, values):
        with fits.open(path, mode="update") as file:
            file[hdu].header.update(values)
        return path
