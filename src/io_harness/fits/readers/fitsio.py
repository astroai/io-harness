"""CFITSIO through fitsio. It decides what is right."""

import fitsio
import numpy as np

from io_harness.arrays import native, native_columns
from io_harness.fits import contract


class Reader(contract.OneByOne, contract.Reader):
    libraries = ("fitsio", "numpy")

    def finish(self, ask, answer):
        if ask == "header":
            answer = [(card["name"], card["value"]) for card in answer]
        return super().finish(ask, answer)

    def versions(self):
        return super().versions() | {"cfitsio": fitsio.cfitsio_version(asfloat=False)}

    def read(self, path, hdu):
        return native_columns(fitsio.read(path, hdu, trim_strings=True))

    def image(self, path, hdu):
        with fitsio.FITS(path) as file:
            return file[hdu].read()

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        with fitsio.FITS(path) as file:
            return self.cutouts_of(file[hdu], corners, size)

    def cutout_from(self, paths, hdu, corners, size):
        return [self.cutouts(path, hdu, [corner], size)[0] for path, corner in zip(paths, corners, strict=True)]

    def open_image(self, path, hdu):
        self._open = fitsio.FITS(path)  # has to live as long as the image
        return self._open[hdu]

    def cutout_of(self, image, corners, size):
        return [image[y : y + size, x : x + size] for y, x in corners]

    def cutouts_of(self, image, corners, size):
        return np.stack(self.cutout_of(image, corners, size))

    def distant(self, url, ask, given):
        if not url.startswith("http:"):
            raise NotImplementedError
        return ask, getattr(self, ask)(url, **given)

    def header(self, path, hdu):
        with fitsio.FITS(path) as file:
            return file[hdu].read_header().records()

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def all_headers(self, path):
        with fitsio.FITS(path) as file:
            return [hdu.read_header().records() for hdu in file]

    def values(self, paths, hdu, keywords):
        def some(path):
            header = fitsio.read_header(path, hdu)
            return [header[keyword] for keyword in keywords]

        return [some(path) for path in paths]

    def count(self, path):
        with fitsio.FITS(path) as file:
            return len(file)

    def shape(self, path, hdu):
        with fitsio.FITS(path) as file:
            return list(map(int, file[hdu].get_dims()))

    def verify(self, path, hdu):
        with fitsio.FITS(path, "rw") as file:  # it refuses to look otherwise
            file[hdu].verify_checksum()  # raises if one is wrong
        return True

    def columns(self, path, hdu, names):
        with fitsio.FITS(path) as file:
            rows = file[hdu].read_columns(names)
        return {name: native(rows[name]) for name in names}

    def table(self, path, hdu):
        with fitsio.FITS(path, trim_strings=True) as file:
            rows = file[hdu].read()
        return {name: native(rows[name]) for name in rows.dtype.names}

    def rows(self, path, hdu, names, rows):
        order = np.argsort(rows)  # fitsio answers in the order of the file
        with fitsio.FITS(path) as file:
            found = file[hdu].read(columns=names, rows=np.asarray(rows)[order])
        back = np.argsort(order)
        return {name: native(found[name])[back] for name in names}

    def slice(self, path, hdu, names, start, stop):
        with fitsio.FITS(path) as file:
            rows = file[hdu][names][start:stop]
        return {name: native(rows[name]) for name in names}

    def where(self, path, hdu, names, column, least):
        with fitsio.FITS(path) as file:
            found = file[hdu].where(f"{column} > {least!r}")
            rows = file[hdu].read(columns=names, rows=found)
        return {name: native(rows[name]) for name in names}

    def batches(self, path, hdu, names, size):
        with fitsio.FITS(path) as file:
            table, found = file[hdu], []
            for start in range(0, table.get_nrows(), size):
                rows = table[names][start : start + size]
                found.append({name: native(rows[name]) for name in names})
        return found

    def ragged(self, path, hdu, name):
        with fitsio.FITS(path, vstorage="object") as file:
            return list(file[hdu].read_column(name))

    ragged_arrays = ragged

    def write_image(self, path, pixels, codec):
        with fitsio.FITS(path, "rw", clobber=True) as file:
            exact = {"qlevel": 0} if codec and codec.startswith("GZIP") else {}
            file.write(pixels, compress=codec, dither_seed=1, **exact)
        return path

    def write_images(self, paths, pixels):
        for path in paths:
            fitsio.write(path, pixels)
        return paths[0]

    def write_table(self, path, columns):
        with fitsio.FITS(path, "rw", clobber=True) as file:
            file.write(columns)
        return path

    write_ragged = write_table

    def write_lists(self, path, columns):
        return self.write_table(path, {name: np.array(values) for name, values in columns.items()})

    def write_batches(self, path, batches):
        first, *others = batches
        with fitsio.FITS(path, "rw", clobber=True) as file:
            file.write(first)
            for batch in others:
                file[1].append(batch)
        return path

    def take_rows(self, rows):
        found = np.empty(len(rows.lengths), object)
        found[:] = np.split(rows.values, np.cumsum(rows.lengths)[:-1])
        return found

    def set_values(self, path, hdu, values):
        with fitsio.FITS(path, "rw") as file:
            for keyword, value in values.items():
                file[hdu].write_key(keyword, value)
        return path

    def append(self, path, hdu, columns):
        with fitsio.FITS(path, "rw") as file:
            file[hdu].append(columns)
        return path

    append_ragged = append

    def replace_column(self, path, hdu, name, values):
        with fitsio.FITS(path, "rw") as file:
            file[hdu].write_column(name, values)
        return path

    def delete_rows(self, path, hdu, start, stop):
        with fitsio.FITS(path, "rw") as file:
            file[hdu].delete_rows(slice(start, stop))
        return path

    def write_box(self, path, hdu, corner, pixels):
        with fitsio.FITS(path, "rw") as file:
            file[hdu].write(pixels, start=corner)
        return path

    def add_checksums(self, path, hdu):
        with fitsio.FITS(path, "rw") as file:
            file[hdu].write_checksum()
        return path

    def update_rows(self, path, hdu, start, columns):
        with fitsio.FITS(path, "rw") as file:
            for name, values in columns.items():
                file[hdu].write_column(name, values, firstrow=start)
        return path

    def insert_column(self, path, hdu, name, values):
        with fitsio.FITS(path, "rw") as file:
            file[hdu].insert_column(name, values)
        return path
