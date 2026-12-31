"""torchpulsar, which unpacks SIGPROC and PSRFITS in Rust, straight into tensors of PyTorch."""

import torch
import torchpulsar as tp

from io_harness.pulsar import contract


class Reader(contract.Reader):
    libraries = ("torchpulsar", "torch")
    builds = ("torchpulsar",)

    def threads(self, n):
        torch.set_num_threads(n)

    def about(self, path):
        file = tp.open(path)
        frequencies = torch.tensor(file.frequencies, dtype=torch.float64)
        return {"shape": list(file.shape), "bits": file.bits, "step": file.step, "frequencies": frequencies}

    def samples(self, path):
        return tp.open(path).read()

    def window(self, path, start, n):
        return tp.open(path)[start : start + n]

    def scaled(self, path, start, n, weighted):
        return tp.open(path).read(slice(start, start + n), scaled=True, weighted=weighted)

    def folded(self, paths):
        return [tp.open(path).read(scaled=True) for path in paths]

    def column(self, path, name):
        found = tp.open(path).column(name)
        return found[:, 0] if found.shape[1] == 1 else found

    def open(self, path):
        return tp.open(path)

    def windows(self, file, starts, n, scaled):
        return file.crops(starts, (n,), scaled=scaled)

    def band(self, file, first, last):
        return file[:, :, first:last]

    def epoch(self, path, batches, n, scaled):
        file = tp.open(path)
        return [file.crops(starts, (n,), scaled=scaled) for starts in batches]

    def distant(self, url, ask, given):
        place = [url] if ask == "folded" else self.open(url) if ask in contract.OPENED else url
        return getattr(self, ask)(place, **given)
