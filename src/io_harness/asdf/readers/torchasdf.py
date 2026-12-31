"""torchasdf, which reads ASDF in Rust, straight into tensors of PyTorch."""

import torch
import torchasdf as ta

from io_harness.asdf import contract, trees
from io_harness.question import NotOffered


class Reader(contract.Reader):
    libraries = ("torchasdf", "torch")
    builds = ("torchasdf",)

    def threads(self, n):
        torch.set_num_threads(n)

    def about(self, path):
        arrays = ta.open(path).arrays()
        return {name: [list(one.shape), _named(one), one.compression] for name, one in sorted(arrays.items())}

    def tree(self, path):
        return ta.open(path).tree

    def tags(self, path):
        file = ta.open(path)
        places = sorted(trees.everything(file.tree), key=lambda pair: pair[0])
        return {name: tag for name, one in places if not isinstance(one, ta.Dataset) and (tag := file.tag(name))}

    def values(self, path, names):
        file = ta.open(path)
        return {name: file[name] for name in names}

    def arrays(self, path, names):
        ta.keep_unpacked(0)  # this is for all of the process
        return ta.open(path).read(names)

    def everything(self, path):
        ta.keep_unpacked(0)
        file = ta.open(path)
        return file.read(sorted(file.arrays()))

    def texts(self, path, name):
        return ta.open(path)[name][...]

    records = texts

    def mask(self, path, name):
        array = ta.open(path)[name]
        if isinstance(array.mask, ta.Dataset):
            return array.mask[...]
        numbers = array[...]
        return numbers.isnan() if array.mask != array.mask else numbers == array.mask

    def part(self, path, name, start, stop):
        ta.keep_unpacked(0)
        return ta.open(path)[name][tuple(map(slice, start, stop))]

    def open(self, path, names, keep):
        ta.keep_unpacked(keep)
        return ta.open(path), names

    def box(self, arrays, start, stop, step=None):
        file, names = arrays
        return file.read(names, tuple(map(slice, start, stop, step or [None] * len(start))))

    def boxes(self, arrays, starts, size):
        file, names = arrays
        return file.crops(names, starts, size)

    def rows(self, arrays, rows):
        file, names = arrays
        return file.read(names, rows)

    def epoch(self, path, names, batches, size, keep):
        ta.keep_unpacked(0)  # what is left of the last epoch
        arrays = self.open(path, names, keep)
        return [self.boxes(arrays, starts, size) for starts in batches]

    def write(self, path, tree, codec):
        if not hasattr(ta, "write"):  # as in the first builds
            raise NotOffered
        ta.write(path, tree, compression=codec, overwrite=True)
        return path

    def rewrite(self, path, new, codec, is_inline):
        ta.write(new, ta.open(path).tree, compression=codec, inline=is_inline or None)
        return new

    def distant(self, url, ask, given):
        if ask in contract.OPENED:
            given = dict(given)
            return getattr(self, ask)(self.open(url, given.pop("names"), 0), **given)
        return getattr(self, ask)(url, **given)

    def finish(self, ask, answer):
        """The tree has arrays that nothing was read of, and days as those of Python."""
        return trees.plain(answer, lambda thing: isinstance(thing, ta.Dataset)) if ask == "tree" else answer


def _named(array):
    return "records" if isinstance(array.dtype, dict) else "text" if array.dtype == "str" else array.dtype
