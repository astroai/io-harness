"""torchfits, all versions from 1.4 on."""

import os
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import torch
import torchfits
from torchfits import table
from torchfits.data import FitsImageDataset, make_loader

from io_harness.fits import contract

DISTANT = f"{tempfile.gettempdir()}/io-harness-torchfits-{os.getpid()}"  # for copies of files from servers


class Reader(contract.Reader):
    libraries = ("torchfits", "torch", "pyarrow")
    builds = ("torchfits", "bolide")

    def threads(self, n):
        torch.set_num_threads(n)
        torchfits.set_num_threads(n)

    def forget(self):
        torchfits.clear_all_caches()
        shutil.rmtree(DISTANT, ignore_errors=True)

    def distant(self, url, ask, given):
        os.environ |= {"TORCHFITS_CACHE_DIR": DISTANT, "TORCHFITS_ALLOW_PRIVATE_HOSTS": "1"}  # as our server is
        return ask, getattr(self, ask)(url, **given)

    def take(self, array):
        return torch.from_numpy(array)

    def finish(self, ask, answer):
        if ask == "read" and isinstance(answer, dict):
            return {name: _text(one) if _is_text(one) else one for name, one in answer.items()}
        return super().finish(ask, answer)

    def read(self, path, hdu):
        return torchfits.read(path, hdu)

    def image(self, path, hdu):
        return torchfits.read_tensor(path, hdu=hdu)

    def images(self, paths, hdu):
        return torchfits.read_batch(paths, hdu)

    def open_training(self, paths, hdu, size):
        images = FitsImageDataset(paths, hdu, add_channel_dim=False)
        return make_loader(images, batch_size=size, shuffle=False, num_workers=0)

    def epoch(self, training):
        return [images for images, _ in training]  # the others are the labels

    def cutouts(self, path, hdu, corners, size):
        if hasattr(torchfits, "read_cutouts"):  # from 2.0 on
            return torchfits.read_cutouts(path, hdu, [(x, y) for y, x in corners], size)
        with torchfits.open_subset_reader(path, hdu) as image:
            return self.cutouts_of(image, corners, size)

    def cutout_from(self, paths, hdu, corners, size):
        return [self.cutouts(path, hdu, [corner], size)[0] for path, corner in zip(paths, corners, strict=True)]

    def open_image(self, path, hdu):
        return torchfits.open_subset_reader(path, hdu)

    def cutout_of(self, image, corners, size):
        return [image.read_subset(x, y, x + size, y + size) for y, x in corners]

    def cutouts_of(self, image, corners, size):
        if hasattr(image, "read_cutouts"):  # from 2.0 on
            return image.read_cutouts([(x, y) for y, x in corners], size)
        return torch.stack(self.cutout_of(image, corners, size))

    def header(self, path, hdu):
        return list(torchfits.read_header(path, hdu).items())

    def headers(self, paths, hdu):
        return [self.header(path, hdu) for path in paths]

    def all_headers(self, path):
        with torchfits.open(path) as file:
            return [list(hdu.header.items()) for hdu in file]

    def values(self, paths, hdu, keywords):
        def some(path):
            found = torchfits.read_keys(path, keywords, hdu)
            return [found[keyword] for keyword in keywords]

        return [some(path) for path in paths]

    def count(self, path):
        return torchfits.read_num_hdus(path)

    def shape(self, path, hdu):
        return list(torchfits.read_shape(path, hdu)[1])

    def verify(self, path, hdu):
        return torchfits.verify_checksums(path, hdu)["ok"]

    def columns(self, path, hdu, names):
        return table.read_torch(path, hdu, columns=names)

    def table(self, path, hdu):
        return table.read(path, hdu)

    def rows(self, path, hdu, names, rows):
        return table.read(path, hdu, columns=names, rows=rows)

    def slice(self, path, hdu, names, start, stop):
        return table.read_torch(path, hdu, columns=names, row_slice=(start, stop))

    def where(self, path, hdu, names, column, least):
        return table.read_torch(path, hdu, columns=names, where=f"{column} > {least!r}")

    packed_columns, packed_table, packed_slice, packed_rows = columns, table, slice, rows

    def batches(self, path, hdu, names, size):
        return list(table.scan_torch(path, hdu, columns=names, batch_size=size))

    def ragged(self, path, hdu, name):
        return table.read(path, hdu, columns=[name])[name]

    def ragged_arrays(self, path, hdu, name):
        return table.read_torch(path, hdu, columns=[name])[name]

    def write_image(self, path, pixels, codec):
        options = {}
        if codec and pixels.is_floating_point():
            options = {"quantize_level": 0} if codec.startswith("GZIP") else {"dither_seed": 1}
        torchfits.write(path, pixels, compress=codec or False, overwrite=True, **options)
        return path

    def write_images(self, paths, pixels):
        for path in paths:
            torchfits.write(path, pixels)
        return paths[0]

    def write_table(self, path, columns):
        table.write(path, columns, overwrite=True)
        return path

    write_ragged = write_lists = write_table

    def write_batches(self, path, batches):
        with table.writer(path, overwrite=True) as out:
            for batch in batches:
                out.write(batch)
        return path

    def write_arrow(self, path, columns):
        arrays = {name: pa.array(one.numpy()) if torch.is_tensor(one) else one for name, one in columns.items()}
        return self.write_table(path, pa.table(arrays))

    def set_values(self, path, hdu, values):
        torchfits.update_header(path, values, hdu=hdu)
        return path

    def append(self, path, hdu, columns):
        table.append_rows(path, columns, hdu)
        return path

    append_ragged = append

    def replace_column(self, path, hdu, name, values):
        table.replace_column(path, name, values, hdu=hdu)
        return path

    def delete_rows(self, path, hdu, start, stop):
        table.delete_rows(path, slice(start, stop), hdu=hdu)
        return path

    def write_box(self, path, hdu, corner, pixels):
        torchfits.write_subset(path, pixels, corner, hdu)
        return path

    def insert_image(self, path, hdu, pixels):
        torchfits.insert_hdu(path, pixels, hdu)
        return path

    def replace_image(self, path, hdu, pixels):
        torchfits.replace_hdu(path, hdu, pixels)
        return path

    def delete_hdu(self, path, hdu):
        torchfits.delete_hdu(path, hdu)
        return path

    def add_checksums(self, path, hdu):
        torchfits.write_checksums(path, hdu)
        return path

    def update_rows(self, path, hdu, start, columns):
        stop = start + len(next(iter(columns.values())))
        table.update_rows(path, columns, slice(start, stop), hdu)
        return path

    def insert_rows(self, path, hdu, start, columns):
        table.insert_rows(path, columns, row=start, hdu=hdu)
        return path

    def insert_column(self, path, hdu, name, values):
        table.insert_column(path, name, values, hdu=hdu)
        return path

    def drop_column(self, path, hdu, name):
        table.drop_columns(path, [name], hdu)
        return path


def _is_text(column):
    return torch.is_tensor(column) and column.dtype == torch.uint8 and column.ndim == 2


def _text(column):
    return np.char.rstrip(column.numpy().view(f"S{column.shape[1]}")[:, 0])
