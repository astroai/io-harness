"""torchfits, all versions from 1.4 on."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import threading

import numpy as np
import pyarrow as pa
import torch
import torchfits
from torchfits import data, table, transforms
from torchfits.cli.main import main

from io_harness.fits import contract

DISTANT = f"{tempfile.gettempdir()}/io-harness-torchfits-{os.getpid()}"  # for copies of files from servers
# For the steps in reference.py: the class, and what makes it use every pixel of large images too.
EXACT = {"exact": True}
STEPS = {
    "arcsinh": ("ArcsinhStretch", {}),
    "log": ("LogStretch", {}),
    "sqrt": ("SqrtStretch", {}),
    "minmax": ("MinMaxNormalize", {}),
    "percentiles": ("PercentileClipNormalize", EXACT),
    "robust": ("RobustNormalize", EXACT),
    "sigma": ("SigmaNormalize", EXACT),
    "background": ("BackgroundSubtract", EXACT),
    "contrast": ("ZScaleNormalize", EXACT),
    "zscale": ("ZScaleNormalize", {"algorithm": "iraf"}),
    "quantiles": ("InterquantileScale", EXACT),
    "clip": ("SigmaClip", {}),
    "clip_once": ("AsymmetricSigmaClip", EXACT),
    "rebin": ("Rebin", {}),
}


def _pixels(batch):
    """What the contract asks for of a batch, which can have labels, and names even if there is only one thing."""
    if isinstance(batch, (tuple, list)):
        return batch[0]
    return batch["flux"] if set(batch) == {"flux"} else batch


def _loader(images, size):
    return data.make_loader(images, batch_size=size, shuffle=False, num_workers=0)


_PRINTING = threading.Lock()  # because a process has only one standard output


def _command(*words, may_fail=False):
    """What the command `torchfits` prints, or None if it says no."""
    out = io.StringIO()
    with _PRINTING, contextlib.redirect_stdout(out):
        code = main([str(word) for word in words])
    if code and not may_fail:
        raise RuntimeError(f"torchfits {words[0]} returned {code}")
    return None if code else out.getvalue()


def _made(out, *words):
    _command(*words)
    return out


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
        if ask in ("batches_of", "where_of"):
            many = answer if isinstance(answer, list) else [answer]
            many = [{name: _text(one) if _is_text(one) else one for name, one in some.items()} for some in many]
            return many if isinstance(answer, list) else many[0]
        found = super().finish(ask, answer)
        if ask == "frame_of":  # texts are matrices of letters as long as torchfits has them, and it cannot know better
            found["columns"] = {name: _letters(one) for name, one in found["columns"].items()}
        return found

    def read(self, path, hdu):
        return torchfits.read(path, hdu)

    def image(self, path, hdu):
        return torchfits.read_tensor(path, hdu=hdu)

    def images(self, paths, hdu):
        return torchfits.read_batch(paths, hdu)

    def open_training(self, paths, hdu, size):
        return _loader(data.FitsImageDataset(paths, hdu, add_channel_dim=False), size)

    def open_rows(self, path, hdu, names, size):
        return _loader(data.FitsTableDataset(path, hdu, columns=names), size)

    def open_spectra(self, paths, hdu, names, size):
        flux, ivar = names
        return _loader(data.FitsSpectrumDataset(paths, hdu, column=flux, ivar_column=ivar), size)

    def open_boxes(self, path, hdu, corners, side, size):
        return _loader(data.FitsCutoutDataset([(path, hdu, x, y, side) for y, x in corners]), size)

    def open_bands(self, bands, hdu, size):
        return _loader(
            data.FitsMultiBandDataset(bands, bands=[data.Band(name, hdu, file=name) for name in bands[0]]), size
        )

    def epoch(self, training):
        return [_pixels(batch) for batch in training]

    def labelled(self, paths, hdu, keyword, size):
        images = data.FitsImageDataset(paths, hdu, add_channel_dim=False, label_key=keyword)
        return [list(batch) for batch in _loader(images, size)]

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
        # The cards as they are in the file. From 2.0 on, a compressed image has the header that funpack restores.
        return list(torchfits.read_header(path, hdu, decompress=False).items())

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

    def frame(self, path, hdu, names, kind):
        if kind == "pandas":  # which takes a path, or a table of Arrow
            return table.to_pandas(path if names is None and hdu == 1 else table.read(path, hdu, columns=names))
        if kind == "polars":
            return table.read_polars(path, hdu=hdu, columns=names).frame  # beside it are the words of the header
        return {"astropy": table.read_astropy, "arrow": table.read}[kind](path, hdu=hdu, columns=names)

    def open_table(self, path, hdu):
        opened = torchfits.TableHDU.from_fits(path, hdu)
        return opened, opened.to_tensor_dict()

    def frame_of(self, table, kind):
        return getattr(torchfits, f"to_{kind}")(table[1])

    def where_of(self, table, column, least):
        return table[0].filter(f"{column} > {least!r}").to_tensor_dict()

    def batches_of(self, table, size):
        return list(table[0].iter_rows(size))

    def texts_of(self, table, name):
        return table[0].get_string_column(name)

    def write_opened(self, table, path):
        table[0].to_fits(path)
        return path

    def export(self, path, hdu, names, to, out):
        write = {"csv": table.write_csv, "parquet": table.write_parquet, "arrow": table.write_ipc}[to]
        write(out, path, hdu=hdu, columns=names)
        return out

    def transform(self, pixels, kind, options):
        if kind == "rgb":
            return transforms.lupton_rgb(*pixels[:3, 0], **options)
        name, more = STEPS[kind]
        return getattr(transforms, name)(**more, **options)(pixels)

    def augment(self, pixels, kind):
        return {"flip": transforms.RandomFlip, "turn": transforms.RandomRot90, "dihedral": transforms.RandomDihedral}[
            kind
        ]()(pixels)

    # The next ones are commands.

    def stats(self, path, hdu):
        (found,) = json.loads(_command("stats", path, "-e", hdu, "--json"))
        return {name: found[name] for name in ("min", "max", "mean", "median", "std")} | {"missing": found["nbad"]}

    def same(self, path, other):
        return _command("diff", path, other, may_fail=True) is not None

    def copy_hdu(self, path, hdu, out):
        return _made(out, "copy", path, out, "-e", hdu)

    def multiply(self, path, hdu, by, out):
        return _made(out, "arith", "--op", "mul", "--value", by, path, "-e", hdu, "-o", out)

    def subtract(self, path, other, hdu, out):
        return _made(out, "arith", "--op", "sub", path, other, "-e", hdu, "-o", out)

    def cut(self, path, hdu, corner, size, out):
        (y, x), (height, width) = corner, size
        return _made(out, "cutout", path, "-e", hdu, "--box", f"{x},{y},{x + width},{y + height}", "-o", out)

    def compress(self, path, codec, out):
        return _made(out, "compress", path, "--algorithm", codec, "-o", out)

    def decompress(self, path, out):
        return _made(out, "decompress", path, "-o", out)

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
    return np.char.rstrip(np.asarray(column).view(f"S{column.shape[1]}")[:, 0])


def _letters(column):
    """The same for a column of another library, if it is a matrix of letters."""
    if isinstance(column, (pa.Array, pa.ChunkedArray)):
        kind = column.type
        if not pa.types.is_fixed_size_list(kind) or kind.value_type != pa.uint8():
            return column
        column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
        column = column.flatten().to_numpy().reshape(-1, kind.list_size)
    return _text(column) if getattr(column, "dtype", None) == np.uint8 and column.ndim == 2 else column
