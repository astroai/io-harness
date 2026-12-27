"""astropy.io.fits, with memory maps where it offers them."""

import numpy as np
from astropy import visualization
from astropy.io import fits
from astropy.nddata import Cutout2D, block_reduce
from astropy.stats import sigma_clip
from astropy.table import Table
from astropy.wcs import WCS

from io_harness.arrays import as_rows, native, without_blanks
from io_harness.fits import contract
from io_harness.question import NotOffered


def _clipped(x):
    kept = sigma_clip(x, sigma=3, maxiters=5, cenfunc="mean", stdfunc="std")
    return kept.filled(kept.mean())


# The steps of reference.py that Astropy has too. What it calls `a` of the arcsinh is one over the one there.
STEPS = {
    "arcsinh": lambda x, a=1: visualization.AsinhStretch(1 / a)(x, clip=False),
    "log": lambda x: visualization.LogStretch(1000)(np.maximum(x, 0), clip=False),
    "sqrt": lambda x: visualization.SqrtStretch()(np.maximum(x, 0), clip=False),
    "minmax": visualization.MinMaxInterval(),
    "percentiles": visualization.AsymmetricPercentileInterval(1, 99),
    "zscale": lambda x: visualization.ZScaleInterval()(x, clip=False),
    "clip": _clipped,
    "rebin": lambda x: block_reduce(x, 2),
}


class Reader(contract.OneByOne, contract.Reader):
    libraries = ("astropy", "numpy")

    def finish(self, ask, answer):
        if ask == "frame":
            found = super().finish(ask, answer)
            return found | {"columns": without_blanks(found["columns"])}
        return (
            without_blanks(answer)
            if ask == "table" or (ask == "read" and isinstance(answer, dict))
            else super().finish(ask, answer)
        )

    def read(self, path, hdu):
        found = fits.getdata(path, hdu)
        if found.dtype.names:
            return {name: native(np.asarray(found[name])) for name in found.names}
        return native(found)

    def image(self, path, hdu):
        with fits.open(path) as file:
            return native(file[hdu].data)

    def images(self, paths, hdu):
        return [self.image(path, hdu) for path in paths]

    def cutouts(self, path, hdu, corners, size):
        with fits.open(path) as file:
            return self.cutouts_of(file[hdu], corners, size)

    def cutout_from(self, paths, hdu, corners, size):
        return [self.cutouts(path, hdu, [corner], size)[0] for path, corner in zip(paths, corners, strict=True)]

    def open_image(self, path, hdu):
        return fits.open(path)[hdu]

    def cutout_of(self, image, corners, size):
        return [native(image.section[y : y + size, x : x + size]) for y, x in corners]

    def cutouts_of(self, image, corners, size):
        return np.stack(self.cutout_of(image, corners, size))

    def distant(self, url, ask, given):
        """The manual says that the file has to be opened with fsspec for that."""
        with fits.open(url, use_fsspec=True, fsspec_kwargs={"anon": True} if url.startswith("s3") else {}) as file:
            found = file[given["hdu"]]
            if ask == "image":
                return ask, native(found.data)
            if ask == "cutouts":
                return ask, self.cutouts_of(found, given["corners"], given["size"])
            if ask == "header":
                return ask, list(found.header.items())
            rows = found.data[given["start"] : given["stop"]]
            return ask, {name: native(np.asarray(rows[name])) for name in given["names"]}

    def header(self, path, hdu):
        return list(fits.getheader(path, hdu).items())

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def all_headers(self, path):
        with fits.open(path) as file:
            return [list(hdu.header.items()) for hdu in file]

    def values(self, paths, hdu, keywords):
        def some(path):
            header = fits.getheader(path, hdu)
            return [header[keyword] for keyword in keywords]

        return [some(path) for path in paths]

    def count(self, path):
        with fits.open(path) as file:
            return len(file)

    def shape(self, path, hdu):
        with fits.open(path) as file:
            return list(file[hdu].shape)

    def verify(self, path, hdu):
        with fits.open(path) as file:
            return file[hdu].verify_datasum() == file[hdu].verify_checksum() == 1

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

    def batches(self, path, hdu, names, size):
        with fits.open(path) as file:
            rows = file[hdu].data
            return [
                {name: native(rows[name][start : start + size]) for name in names}
                for start in range(0, len(rows), size)
            ]

    def ragged(self, path, hdu, name):
        with fits.open(path) as file:
            return [native(row) for row in file[hdu].data[name]]

    ragged_arrays = ragged

    def frame(self, path, hdu, names, kind):
        """All columns are there in any case, as a memory map."""
        if kind not in ("astropy", "pandas"):
            raise NotOffered
        table = Table.read(path, hdu, memmap=True)
        table = table[names] if names else table
        if kind == "pandas" and any(table[name].ndim > 1 for name in table.colnames):
            raise NotOffered
        return table.copy() if kind == "astropy" else table.to_pandas()

    def transform(self, pixels, kind, options):
        if kind not in STEPS:
            raise NotOffered
        return np.stack([np.asarray(STEPS[kind](image[0], **options), "f4")[None] for image in pixels])

    def stats(self, path, hdu):
        pixels = self.image(path, hdu)
        missing = int(np.isnan(pixels).sum())
        return {
            "min": np.nanmin(pixels),
            "max": np.nanmax(pixels),
            "mean": np.nanmean(pixels, dtype="f8"),
            "median": np.nanmedian(pixels),
            "std": np.nanstd(pixels, dtype="f8"),
            "missing": missing,
        }

    def same(self, path, other):
        return fits.FITSDiff(path, other).identical

    def multiply(self, path, hdu, by, out):
        with fits.open(path) as file:
            fits.PrimaryHDU(file[hdu].data * np.float32(by), file[hdu].header).writeto(out)
        return out

    def subtract(self, path, other, hdu, out):
        with fits.open(path) as one, fits.open(other) as two:
            fits.PrimaryHDU(one[hdu].data - two[hdu].data, one[hdu].header).writeto(out)
        return out

    def cut(self, path, hdu, corner, size, out):
        with fits.open(path) as file:
            header = file[hdu].header
            middle = [start + (length - 1) / 2 for start, length in zip(corner, size, strict=True)]
            box = Cutout2D(file[hdu].section, middle[::-1], size, WCS(header))
            header.update(box.wcs.to_header())
            fits.PrimaryHDU(box.data, header).writeto(out)
        return out

    def write_image(self, path, pixels, codec):
        if codec:
            exact = {"quantize_level": 0} if codec.startswith("GZIP") else {}
            image = fits.CompImageHDU(pixels, compression_type=codec, dither_seed=1, **exact)
            image.writeto(path, overwrite=True)
        else:
            fits.PrimaryHDU(pixels).writeto(path, overwrite=True)
        return path

    def write_images(self, paths, pixels):
        for path in paths:
            fits.PrimaryHDU(pixels).writeto(path)
        return paths[0]

    def write_table(self, path, columns):
        _table(columns).writeto(path, overwrite=True)
        return path

    write_lists = write_table

    def write_ragged(self, path, columns):
        found = []
        for name, values in columns.items():
            code = fits.column.NUMPY2FITS[(values[0] if isinstance(values, list) else values).dtype.str[1:]]
            if isinstance(values, list):
                rows = np.empty(len(values), object)
                rows[:] = values
                code, values = f"P{code}()", rows
            found.append(fits.Column(name, code, array=values))
        fits.BinTableHDU.from_columns(found).writeto(path, overwrite=True)
        return path

    def set_values(self, path, hdu, values):
        with fits.open(path, mode="update") as file:
            file[hdu].header.update(values)
        return path

    def write_box(self, path, hdu, corner, pixels):
        (y, x), (height, width) = corner, pixels.shape
        with fits.open(path, mode="update") as file:
            file[hdu].data[y : y + height, x : x + width] = pixels
        return path

    def insert_image(self, path, hdu, pixels):
        with fits.open(path, mode="update") as file:
            file.insert(hdu, fits.ImageHDU(pixels))
        return path

    def replace_image(self, path, hdu, pixels):
        with fits.open(path, mode="update") as file:
            file[hdu] = fits.ImageHDU(pixels)
        return path

    def delete_hdu(self, path, hdu):
        with fits.open(path, mode="update") as file:
            del file[hdu]
        return path

    def add_checksums(self, path, hdu):
        with fits.open(path, mode="update") as file:
            file[hdu].add_checksum()
        return path

    def update_rows(self, path, hdu, start, columns):
        with fits.open(path, mode="update") as file:
            for name, values in columns.items():
                file[hdu].data[name][start : start + len(values)] = values
        return path

    def insert_rows(self, path, hdu, start, columns):
        with fits.open(path, mode="update") as file:
            rows = {name: file[hdu].data[name] for name in columns}
            file[hdu] = _table({name: np.insert(rows[name], start, columns[name], axis=0) for name in columns})
        return path

    def append(self, path, hdu, columns):
        with fits.open(path, mode="update") as file:
            rows = {name: file[hdu].data[name] for name in columns}
            file[hdu] = _table({name: np.concatenate([rows[name], columns[name]]) for name in columns})
        return path

    def insert_column(self, path, hdu, name, values):
        with fits.open(path, mode="update") as file:
            more = _table({name: values}).columns
            file[hdu] = fits.BinTableHDU.from_columns(file[hdu].columns + more)
        return path

    def drop_column(self, path, hdu, name):
        with fits.open(path, mode="update") as file:
            columns = file[hdu].columns
            file[hdu] = fits.BinTableHDU.from_columns([one for one in columns if one.name != name])
        return path


def _table(columns):
    return fits.BinTableHDU(as_rows(columns))
