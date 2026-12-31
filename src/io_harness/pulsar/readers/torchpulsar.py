"""torchpulsar, which unpacks SIGPROC and PSRFITS in Rust, straight into tensors of PyTorch."""

import torch
import torchpulsar as tp

from io_harness.pulsar import contract
from io_harness.question import NotOffered

try:
    from torchpulsar import ops
except ImportError:  # the first builds can neither take out the dispersion nor write
    ops = None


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

    def dedispersed(self, path, dm):
        if not ops:
            raise NotOffered
        file = tp.open(path)
        given = {"constant": 4148.808, "reference": file.frequencies[0]}
        delays = (ops.delays(dm, file.frequencies, **given) / file.step).round().long()
        first, behind = max(-delays.min().item(), 0), max(delays.max().item(), 0)
        without = ops.DMTransform([dm], file.frequencies, file.step, **given)(file.read(scaled=True))
        return without[first : len(file) - behind, 0, 0]

    def write(self, path, numbers, bits, about):
        if not ops:
            raise NotOffered
        said = {"step": about["tsamp"], "start": about["tstart"], "header": {"source_name": about["source_name"]}}
        said["frequencies"] = [about["fch1"] + i * about["foff"] for i in range(numbers.shape[1])]
        tp.write(path, numbers[:, None], bits=bits, **said)
        return path

    def distant(self, url, ask, given):
        place = [url] if ask == "folded" else self.open(url) if ask in contract.OPENED else url
        return getattr(self, ask)(place, **given)
